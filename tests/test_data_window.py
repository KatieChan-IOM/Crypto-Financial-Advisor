from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from advisor.data.window import DataWindow

TEST_START = date(2019, 8, 1)
SHANGHAI = timezone(timedelta(hours=8))
WEST = timezone(timedelta(hours=-2))


def test_prototype_window_allows_dates_before_test_start() -> None:
    window = DataWindow("prototype", TEST_START)

    window.ensure_allowed(
        [date(2019, 7, 31), datetime(2019, 7, 31, 23, tzinfo=UTC)]
    )


def test_prototype_window_rejects_test_start_and_later() -> None:
    window = DataWindow("prototype", TEST_START)

    with pytest.raises(ValueError, match="on or after the test boundary"):
        window.ensure_allowed("2019-08-01")
    with pytest.raises(ValueError, match="on or after the test boundary"):
        window.ensure_allowed("2019-08-02T00:00:00Z")


@pytest.mark.parametrize(
    "allowed",
    [
        "2019-07-31",
        "2019-07-31T23:59:59Z",
        "2019-07-31T23:59:59+00:00",
        # 05:00+08:00 is 21:00 UTC on the previous day.
        "2019-08-01T05:00:00+08:00",
        datetime(2019, 8, 1, 5, tzinfo=SHANGHAI),
    ],
)
def test_requests_before_the_boundary_are_allowed(allowed) -> None:
    DataWindow("prototype", TEST_START).ensure_allowed(allowed)


@pytest.mark.parametrize(
    "refused",
    [
        "2019-08-01T00:00:00Z",
        "2019-08-01T00:00:00+00:00",
        # 23:00-02:00 is 01:00 UTC on the boundary day itself.
        "2019-07-31T23:00:00-02:00",
        datetime(2019, 7, 31, 23, tzinfo=WEST),
        datetime(2019, 8, 1, tzinfo=UTC),
        date(2019, 8, 1),
    ],
)
def test_requests_are_compared_as_utc_dates(refused) -> None:
    window = DataWindow("prototype", TEST_START)

    with pytest.raises(ValueError, match="on or after the test boundary"):
        window.ensure_allowed(refused)


def test_one_test_block_date_in_a_collection_is_enough_to_refuse() -> None:
    window = DataWindow("prototype", TEST_START)
    requested = (day for day in ("2019-07-30", "2019-08-02", "2019-07-31"))

    with pytest.raises(ValueError, match="2019-08-02"):
        window.ensure_allowed(requested)


@pytest.mark.parametrize(
    "requested",
    [
        date(2020, 1, 1),
        "2020-01-01",
        "2020-01-01T00:00:00Z",
        datetime(2020, 1, 1, tzinfo=UTC),
        # Nothing is validated in this phase, so bad values are not errors.
        "not-a-date",
        datetime(2020, 1, 1),
    ],
)
def test_full_evaluation_window_does_not_apply_prototype_boundary(
    requested,
) -> None:
    DataWindow("full_evaluation", TEST_START).ensure_allowed(requested)


@pytest.mark.parametrize(
    "naive", [datetime(2019, 7, 31), "2019-07-31T00:00:00"]
)
def test_naive_datetime_is_rejected(naive) -> None:
    window = DataWindow("prototype", TEST_START)

    with pytest.raises(ValueError, match="must include a timezone"):
        window.ensure_allowed(naive)


@pytest.mark.parametrize("text", ["not-a-date", "2019-13-45", ""])
def test_unparseable_strings_are_rejected(text: str) -> None:
    window = DataWindow("prototype", TEST_START)

    with pytest.raises(ValueError, match="invalid requested date"):
        window.ensure_allowed(text)


@pytest.mark.parametrize("bad", [[5], [None], [1.5], [("2019-07-31",)]])
def test_unsupported_element_types_are_rejected(bad) -> None:
    window = DataWindow("prototype", TEST_START)

    with pytest.raises(TypeError, match="dates, datetimes, or ISO strings"):
        window.ensure_allowed(bad)


@pytest.mark.parametrize("bad", [5, None])
def test_unsupported_scalar_is_rejected_rather_than_allowed(bad) -> None:
    window = DataWindow("prototype", TEST_START)

    with pytest.raises(TypeError):
        window.ensure_allowed(bad)


def test_unsupported_phase_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported data-access phase"):
        DataWindow("production", TEST_START)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "test_start", [datetime(2019, 8, 1), "2019-08-01", None]
)
def test_test_start_must_be_a_plain_date(test_start) -> None:
    with pytest.raises(TypeError, match="test_start must be a date"):
        DataWindow("prototype", test_start)
