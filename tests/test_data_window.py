from datetime import date, datetime, timezone

import pytest

from advisor.data.window import DataWindow


def test_prototype_window_allows_dates_before_test_start() -> None:
    window = DataWindow("prototype", date(2019, 8, 1))

    window.ensure_allowed(
        [date(2019, 7, 31), datetime(2019, 7, 31, 23, tzinfo=timezone.utc)]
    )


def test_prototype_window_rejects_test_start_and_later() -> None:
    window = DataWindow("prototype", date(2019, 8, 1))

    with pytest.raises(ValueError, match="on or after the test boundary"):
        window.ensure_allowed("2019-08-01")
    with pytest.raises(ValueError, match="on or after the test boundary"):
        window.ensure_allowed("2019-08-02T00:00:00Z")


def test_full_evaluation_window_does_not_apply_prototype_boundary() -> None:
    window = DataWindow("full_evaluation", date(2019, 8, 1))

    window.ensure_allowed(date(2020, 1, 1))


def test_naive_datetime_is_rejected() -> None:
    window = DataWindow("prototype", date(2019, 8, 1))

    with pytest.raises(ValueError, match="must include a timezone"):
        window.ensure_allowed(datetime(2019, 7, 31))
