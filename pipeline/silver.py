"""Silver job: clean the bronze issues so they are fit for labeling.

Each cleaning step is its own small function, and the job records how many
rows are left after each step. The table is rebuilt in full on every run:
the data is small, and a full rebuild is the simplest way to stay correct
when a cleaning rule changes.

Usage: python -m pipeline.silver
"""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from pipeline import config
from pipeline.dates import write_report
from pipeline.spark import get_spark


def drop_duplicate_issues(issues: DataFrame) -> DataFrame:
    """One row per issue, even if the same event was loaded twice."""
    return issues.dropDuplicates(["issue_id"])


def drop_bots(issues: DataFrame) -> DataFrame:
    """Issues opened by bots are templates, not something a person triages."""
    is_bot = (F.col("author_type") == "Bot") | F.col("author_login").endswith("[bot]")
    return issues.filter(~is_bot)


def clean_text(issues: DataFrame) -> DataFrame:
    """Trim spaces and cut very long bodies so the prompt size stays bounded."""
    body = F.trim(F.coalesce(F.col("body"), F.lit("")))
    return issues.withColumn("title", F.trim("title")).withColumn(
        "body", F.substring(body, 1, config.MAX_BODY_CHARS)
    )


def drop_short_issues(issues: DataFrame) -> DataFrame:
    """Without a title and some body text there is nothing to triage."""
    return issues.filter((F.length("title") > 0) & (F.length("body") >= config.MIN_BODY_CHARS))


def drop_non_ascii_text(issues: DataFrame) -> DataFrame:
    """Keep issues whose text is mostly plain ASCII.

    This is a cheap first pass at "written in English". It removes text in
    scripts such as Chinese, Japanese or Cyrillic. It does not remove French
    or Spanish, which are mostly ASCII too. It uses only built in Spark
    functions, so there is no Python UDF and no extra library.
    """
    text = F.concat_ws(" ", "title", "body")
    ascii_only = F.regexp_replace(text, r"[^\x00-\x7F]", "")
    ascii_ratio = F.length(ascii_only) / F.length(text)
    return issues.filter(ascii_ratio >= config.MIN_ASCII_RATIO)


def drop_duplicate_text(issues: DataFrame) -> DataFrame:
    """The same text posted as several issues would be counted several times."""
    return issues.dropDuplicates(["title", "body"])


def limit_issues_per_repo(issues: DataFrame) -> DataFrame:
    """Keep the first few issues of each repo so no single repo dominates."""
    by_repo = Window.partitionBy("repo").orderBy("created_at", "issue_id")
    return (
        issues.withColumn("position_in_repo", F.row_number().over(by_repo))
        .filter(F.col("position_in_repo") <= config.MAX_ISSUES_PER_REPO)
        .drop("position_in_repo")
    )


def select_silver_columns(issues: DataFrame) -> DataFrame:
    """Drop the author columns. They were only needed to find bots."""
    return issues.select(
        "issue_id",
        "repo",
        "issue_number",
        "title",
        "body",
        "url",
        "labels",
        "created_at",
    )


CLEANING_STEPS = [
    drop_duplicate_issues,
    drop_bots,
    clean_text,
    drop_short_issues,
    drop_non_ascii_text,
    drop_duplicate_text,
    limit_issues_per_repo,
]


def main() -> None:
    spark = get_spark("silver")
    issues = spark.read.format("delta").load(config.BRONZE_TABLE)

    report = {"bronze_rows": issues.count()}
    for step in CLEANING_STEPS:
        issues = step(issues)
        report[f"rows_after_{step.__name__}"] = issues.count()

    silver = select_silver_columns(issues)
    (
        silver.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(config.SILVER_TABLE)
    )

    report["silver_rows"] = spark.read.format("delta").load(config.SILVER_TABLE).count()
    write_report("silver", report)
    spark.stop()


if __name__ == "__main__":
    main()
