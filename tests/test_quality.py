from datetime import datetime

from pipeline.quality import run_checks

COLUMNS = "issue_id long, repo string, title string, body string, url string, created_at timestamp"
GOOD_BODY = "The app crashes every time I open the settings page on my laptop."


def make_row(issue_id, repo="octo/demo", body=GOOD_BODY):
    url = f"https://github.com/octo/demo/issues/{issue_id}"
    return (issue_id, repo, "App crashes", body, url, datetime(2026, 12, 1))


def failed_checks(results):
    return {(r["check"], r["column"]) for r in results if not r["passed"]}


def test_clean_data_passes_every_check(spark):
    silver = spark.createDataFrame([make_row(1), make_row(2)], COLUMNS)
    assert failed_checks(run_checks(silver)) == set()


def test_bad_data_fails_the_matching_checks(spark):
    rows = [
        make_row(1),
        make_row(1),  # duplicate id
        make_row(2, repo="not-a-repo"),
        make_row(3, body="short"),
    ]
    silver = spark.createDataFrame(rows, COLUMNS)
    assert failed_checks(run_checks(silver)) == {
        ("ExpectColumnValuesToBeUnique", "issue_id"),
        ("ExpectColumnValuesToMatchRegex", "repo"),
        ("ExpectColumnValueLengthsToBeBetween", "body"),
    }
