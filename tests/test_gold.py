from pipeline import gold


def make_silver(spark, repos=50, issues_per_repo=2):
    rows = []
    for repo in range(repos):
        for n in range(issues_per_repo):
            rows.append((repo * 10 + n, f"owner/repo{repo}"))
    return spark.createDataFrame(rows, "issue_id long, repo string")


def test_holdout_has_the_requested_size_and_is_repeatable(spark):
    silver = make_silver(spark)
    first = [r.issue_id for r in gold.pick_eval_holdout(silver, 10).collect()]
    second = [r.issue_id for r in gold.pick_eval_holdout(silver, 10).collect()]
    assert len(first) == 10
    assert first == second


def test_train_pool_shares_no_repo_with_holdout(spark):
    silver = make_silver(spark)
    holdout = gold.pick_eval_holdout(silver, 10)
    train = gold.pick_train_pool(silver, holdout, 1000)

    holdout_repos = {r.repo for r in holdout.collect()}
    train_repos = {r.repo for r in train.collect()}
    assert holdout_repos.isdisjoint(train_repos)
    # Every repo outside the holdout is still available for training.
    assert train.count() == (50 - len(holdout_repos)) * 2


def test_train_pool_respects_the_size_limit(spark):
    silver = make_silver(spark)
    holdout = gold.pick_eval_holdout(silver, 10)
    assert gold.pick_train_pool(silver, holdout, 20).count() == 20
