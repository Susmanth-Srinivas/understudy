"""Gold job: split the clean issues into an eval holdout and a train pool.

eval_holdout: 300 issues that will be labeled by hand. Written once and never
              changed, so every model version is scored on the same issues.
train_pool:   the issues the big model will label for fine tuning. No repo
              from the holdout is allowed in here.

Usage: python -m pipeline.gold
"""

from delta.tables import DeltaTable
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from pipeline import config
from pipeline.dates import write_report
from pipeline.spark import get_spark


def shuffle(issues: DataFrame) -> DataFrame:
    """Put the rows in a random order that is the same on every run.

    Sorting by a hash of the issue id gives a repeatable shuffle. rand() would
    depend on how Spark happened to partition the data.
    """
    return issues.orderBy(F.xxhash64("issue_id", F.lit(config.SPLIT_SEED)), "issue_id")


def pick_eval_holdout(silver: DataFrame, size: int) -> DataFrame:
    return shuffle(silver).limit(size)


def pick_train_pool(silver: DataFrame, eval_holdout: DataFrame, size: int) -> DataFrame:
    """Take training issues only from repos that are not in the holdout.

    If a repo had issues on both sides, the model could score well just by
    remembering that repo's wording. This keeps the eval honest.
    """
    eval_repos = eval_holdout.select("repo").distinct()
    other_repos = silver.join(eval_repos, on="repo", how="left_anti")
    return shuffle(other_repos).limit(size)


def main() -> None:
    spark = get_spark("gold")
    silver = spark.read.format("delta").load(config.SILVER_TABLE)

    # The holdout is frozen. If it exists, reuse it and never rewrite it.
    holdout_is_new = not DeltaTable.isDeltaTable(spark, config.EVAL_TABLE)
    if holdout_is_new:
        holdout = pick_eval_holdout(silver, config.EVAL_ISSUES)
        holdout.write.format("delta").mode("errorifexists").save(config.EVAL_TABLE)
    eval_holdout = spark.read.format("delta").load(config.EVAL_TABLE)

    train_size = config.TOTAL_ISSUES - config.EVAL_ISSUES
    train_pool = pick_train_pool(silver, eval_holdout, train_size)
    train_pool.write.format("delta").mode("overwrite").save(config.TRAIN_TABLE)

    train_pool = spark.read.format("delta").load(config.TRAIN_TABLE)
    shared_repos = train_pool.join(eval_holdout, on="repo", how="left_semi").count()
    write_report(
        "gold",
        {
            "silver_rows": silver.count(),
            "eval_holdout_rows": eval_holdout.count(),
            "eval_holdout_created_this_run": holdout_is_new,
            "train_pool_rows": train_pool.count(),
            "train_rows_sharing_a_repo_with_eval": shared_repos,
        },
    )
    spark.stop()


if __name__ == "__main__":
    main()
