from pipeline.dates import date_range


def test_date_range_crosses_month_end():
    assert date_range("2026-11-29", 3) == ["2026-11-29", "2026-11-30", "2026-12-01"]
