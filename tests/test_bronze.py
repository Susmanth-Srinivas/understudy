import json

from pipeline.bronze import EVENT_SCHEMA, select_opened_issues, write_bronze


def make_event(event_type, action, issue_id):
    return {
        "id": str(issue_id),
        "type": event_type,
        "created_at": "2026-12-01T10:30:00Z",
        "repo": {"name": "octo/demo"},
        "payload": {
            "action": action,
            "issue": {
                "id": issue_id,
                "number": 7,
                "title": "App crashes",
                "body": "It crashes on start.",
                "html_url": "https://github.com/octo/demo/issues/7",
                "user": {"login": "ann", "type": "User"},
                "labels": [{"name": "bug"}, {"name": "ui"}],
            },
        },
    }


def test_only_opened_issue_events_are_kept(spark, tmp_path):
    events = [
        make_event("IssuesEvent", "opened", 1),
        make_event("IssuesEvent", "closed", 2),
        make_event("PushEvent", "opened", 3),
    ]
    path = tmp_path / "events.json"
    path.write_text("\n".join(json.dumps(e) for e in events))

    raw = spark.read.schema(EVENT_SCHEMA).json(str(path))
    rows = select_opened_issues(raw).collect()

    assert len(rows) == 1
    row = rows[0]
    assert row.issue_id == 1
    assert row.repo == "octo/demo"
    assert row.labels == ["bug", "ui"]
    assert str(row.event_date) == "2026-12-01"


def test_loading_the_same_days_twice_does_not_duplicate_rows(spark, tmp_path):
    table = str(tmp_path / "bronze")
    rows = [(1, "2026-12-01"), (2, "2026-12-02"), (3, "2026-12-03")]
    issues = spark.createDataFrame(rows, "issue_id long, day string").selectExpr(
        "issue_id", "to_date(day) AS event_date"
    )

    write_bronze(issues, ["2026-12-01", "2026-12-02", "2026-12-03"], table)
    # Load the first two days again. Day three must stay as it is.
    write_bronze(issues, ["2026-12-01", "2026-12-02"], table)

    loaded = spark.read.format("delta").load(table)
    assert sorted(r.issue_id for r in loaded.collect()) == [1, 2, 3]
