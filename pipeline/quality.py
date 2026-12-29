"""Quality job: check the silver table with Great Expectations.

This is a gate. If any check fails the job exits with an error, the Airflow
task fails, and the gold job never runs. Bad data stops here and cannot
reach labeling or training.

Usage: python -m pipeline.quality
"""

import great_expectations as gx
import great_expectations.expectations as gxe

from pipeline import config
from pipeline.dates import write_report
from pipeline.spark import get_spark


def build_expectations() -> list:
    """The rules every row in silver must follow."""
    return [
        gxe.ExpectTableRowCountToBeBetween(min_value=1),
        gxe.ExpectColumnValuesToNotBeNull(column="issue_id"),
        gxe.ExpectColumnValuesToBeUnique(column="issue_id"),
        gxe.ExpectColumnValuesToNotBeNull(column="created_at"),
        gxe.ExpectColumnValuesToMatchRegex(column="repo", regex=r"^[^/]+/[^/]+$"),
        gxe.ExpectColumnValuesToMatchRegex(column="url", regex=r"^https://github\.com/"),
        gxe.ExpectColumnValueLengthsToBeBetween(column="title", min_value=1),
        gxe.ExpectColumnValueLengthsToBeBetween(
            column="body",
            min_value=config.MIN_BODY_CHARS,
            max_value=config.MAX_BODY_CHARS,
        ),
    ]


def run_checks(silver) -> list[dict]:
    """Run every expectation on a Spark DataFrame and return one row per check."""
    # An ephemeral context keeps everything in memory. The rules live in this
    # file under version control, so no Great Expectations project folder is needed.
    context = gx.get_context(mode="ephemeral")
    batch = (
        context.data_sources.add_spark(name="lake")
        .add_dataframe_asset(name="silver_issues")
        .add_batch_definition_whole_dataframe("all_rows")
        .get_batch(batch_parameters={"dataframe": silver})
    )

    results = []
    for expectation in build_expectations():
        result = batch.validate(expectation)
        results.append(
            {
                "check": type(expectation).__name__,
                "column": getattr(expectation, "column", None),
                "passed": bool(result.success),
                "failed_rows": result.result.get("unexpected_count", 0),
            }
        )
    return results


def main() -> None:
    spark = get_spark("quality")
    silver = spark.read.format("delta").load(config.SILVER_TABLE)

    results = run_checks(silver)
    failed = [r for r in results if not r["passed"]]
    write_report(
        "quality",
        {"checks_run": len(results), "checks_failed": len(failed), "results": results},
    )
    spark.stop()

    if failed:
        raise SystemExit(f"{len(failed)} data quality checks failed: {failed}")


if __name__ == "__main__":
    main()
