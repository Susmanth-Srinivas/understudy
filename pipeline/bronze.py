"""Bronze job: raw GH Archive files -> Delta table of opened issues.

Bronze keeps the data as close to the source as possible. The only filter is
"an issue was opened", because the other 95% of events are never needed.

Usage: python -m pipeline.bronze --start 2026-12-01 --days 7
"""

import os

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from pipeline import config
from pipeline.dates import parse_date_args, write_report
from pipeline.spark import get_spark

# Only the fields we need. Giving Spark the schema up front means it does not
# have to scan every file once just to guess the types, and a change in the
# other GitHub fields cannot break the job.
EVENT_SCHEMA = """
    id STRING,
    type STRING,
    created_at STRING,
    repo STRUCT<name: STRING>,
    payload STRUCT<
        action: STRING,
        issue: STRUCT<
            id: LONG,
            number: LONG,
            title: STRING,
            body: STRING,
            html_url: STRING,
            user: STRUCT<login: STRING, type: STRING>,
            labels: ARRAY<STRUCT<name: STRING>>
        >
    >
"""


def read_raw_events(spark: SparkSession, days: list[str]) -> DataFrame:
    paths = [os.path.join(config.RAW_DIR, day, "*.json.gz") for day in days]
    return spark.read.schema(EVENT_SCHEMA).json(paths)


def select_opened_issues(events: DataFrame) -> DataFrame:
    """Keep 'issue opened' events and flatten the nested JSON into columns."""
    opened = events.filter((F.col("type") == "IssuesEvent") & (F.col("payload.action") == "opened"))
    created_at = F.to_timestamp("created_at")
    return opened.select(
        F.col("id").alias("event_id"),
        F.col("payload.issue.id").alias("issue_id"),
        F.col("repo.name").alias("repo"),
        F.col("payload.issue.number").alias("issue_number"),
        F.col("payload.issue.title").alias("title"),
        F.col("payload.issue.body").alias("body"),
        F.col("payload.issue.html_url").alias("url"),
        F.col("payload.issue.user.login").alias("author_login"),
        F.col("payload.issue.user.type").alias("author_type"),
        F.col("payload.issue.labels.name").alias("labels"),
        created_at.alias("created_at"),
        F.to_date(created_at).alias("event_date"),
    )


def write_bronze(issues: DataFrame, days: list[str], table_path: str) -> None:
    """Overwrite only the days being loaded and leave every other day alone.

    Running the job twice for the same days gives the same table, with no
    duplicates. That makes a rerun after a failure safe.
    """
    first_day, last_day = days[0], days[-1]
    # An hourly file can hold a few events from the minutes around midnight.
    # Keep only the requested days, because replaceWhere rejects other rows.
    issues = issues.filter(F.col("event_date").between(first_day, last_day))
    (
        issues.write.format("delta")
        .mode("overwrite")
        .partitionBy("event_date")
        .option(
            "replaceWhere",
            f"event_date >= '{first_day}' AND event_date <= '{last_day}'",
        )
        .save(table_path)
    )


def main() -> None:
    days = parse_date_args()
    spark = get_spark("bronze")

    raw_events = read_raw_events(spark, days)
    write_bronze(select_opened_issues(raw_events), days, config.BRONZE_TABLE)

    bronze = spark.read.format("delta").load(config.BRONZE_TABLE)
    loaded = bronze.filter(F.col("event_date").between(days[0], days[-1]))
    write_report(
        "bronze",
        {
            "days": days,
            "raw_events": raw_events.count(),
            "opened_issues_loaded": loaded.count(),
            "bronze_table_rows": bronze.count(),
        },
    )
    spark.stop()


if __name__ == "__main__":
    main()
