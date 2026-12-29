from datetime import datetime

from pipeline import config, silver

COLUMNS = "issue_id long, repo string, title string, body string, author_login string, author_type string, created_at timestamp"
LONG_BODY = "The app crashes every time I open the settings page on my laptop."


def make_issues(spark, rows):
    """rows: list of dicts. Missing columns get a sensible default."""
    defaults = {
        "repo": "octo/demo",
        "title": "App crashes",
        "body": LONG_BODY,
        "author_login": "ann",
        "author_type": "User",
        "created_at": datetime(2026, 12, 1),
    }
    full_rows = [{**defaults, **row} for row in rows]
    return spark.createDataFrame(full_rows, schema=COLUMNS)


def ids(df):
    return sorted(row.issue_id for row in df.collect())


def test_drop_duplicate_issues(spark):
    issues = make_issues(spark, [{"issue_id": 1}, {"issue_id": 1}, {"issue_id": 2}])
    assert ids(silver.drop_duplicate_issues(issues)) == [1, 2]


def test_drop_bots(spark):
    issues = make_issues(
        spark,
        [
            {"issue_id": 1},
            {"issue_id": 2, "author_type": "Bot"},
            {"issue_id": 3, "author_login": "renovate[bot]"},
        ],
    )
    assert ids(silver.drop_bots(issues)) == [1]


def test_clean_text_trims_and_cuts_long_bodies(spark):
    long_body = "x" * (config.MAX_BODY_CHARS + 100)
    issues = make_issues(
        spark,
        [
            {"issue_id": 1, "title": "  Hello  ", "body": long_body},
            {"issue_id": 2, "body": None},
        ],
    )
    rows = {row.issue_id: row for row in silver.clean_text(issues).collect()}
    assert rows[1].title == "Hello"
    assert len(rows[1].body) == config.MAX_BODY_CHARS
    assert rows[2].body == ""


def test_drop_short_issues(spark):
    issues = make_issues(
        spark,
        [
            {"issue_id": 1},
            {"issue_id": 2, "body": "too short"},
            {"issue_id": 3, "title": ""},
        ],
    )
    assert ids(silver.drop_short_issues(issues)) == [1]


def test_drop_non_ascii_text(spark):
    issues = make_issues(
        spark,
        [
            {"issue_id": 1},
            {
                "issue_id": 2,
                "title": "应用崩溃",
                "body": "每次打开设置页面时应用都会崩溃" * 5,
            },
        ],
    )
    assert ids(silver.drop_non_ascii_text(issues)) == [1]


def test_drop_duplicate_text(spark):
    issues = make_issues(
        spark, [{"issue_id": 1}, {"issue_id": 2}, {"issue_id": 3, "title": "Other"}]
    )
    assert len(ids(silver.drop_duplicate_text(issues))) == 2


def test_limit_issues_per_repo_keeps_the_earliest(spark):
    rows = [
        {"issue_id": i, "repo": "busy/repo", "created_at": datetime(2026, 12, i)}
        for i in range(1, 6)
    ]
    rows.append({"issue_id": 99, "repo": "quiet/repo"})
    kept = ids(silver.limit_issues_per_repo(make_issues(spark, rows)))
    assert kept == [1, 2, 3, 99]
    assert config.MAX_ISSUES_PER_REPO == 3
