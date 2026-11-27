"""Behaviour of DataWindow, the guard that keeps the test block closed.

In the prototype phase every loader and fetcher asks the guard before it
touches data, and it refuses any request whose UTC date is on or after the
test start. These tests pin the boundary (inclusive on the refused side), the
UTC normalisation of timezone-aware values, fail-closed handling of
malformed requests, and the one phase that switches the guard off.
"""

from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from advisor.data.window import SEALED_PATH_START, DataWindow

# An arbitrary boundary: the guard's behaviour must not depend on the
# configured test start.
TEST_START = date(2019, 8, 1)
# One zone east and one west of UTC, so a local date can be later or earlier
# than the UTC date it falls on.
SHANGHAI = timezone(timedelta(hours=8))
WEST = timezone(timedelta(hours=-2))


def test_prototype_window_allows_dates_before_test_start() -> None:
    """Dates before the test start pass, as dates and as aware datetimes.

    Development data up to the day before the boundary must stay usable.
    """
    window = DataWindow("prototype", TEST_START)

    # 23:00 UTC is late on the last allowed day, so the comparison is by
    # calendar date and not by a time-of-day cut.
    window.ensure_allowed(
        [date(2019, 7, 31), datetime(2019, 7, 31, 23, tzinfo=UTC)]
    )


def test_prototype_window_rejects_test_start_and_later() -> None:
    """The test start itself is refused, not just later dates.

    An off-by-one here would open the first day of the test block.
    """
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
    """Values whose UTC date precedes the test start are accepted.

    The parameter axis is the representation (ISO date, UTC string, offset
    string, aware datetime). The last two have a local date on the boundary
    but a UTC date before it, so the comparison must use the UTC date.
    """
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
    """Values whose UTC date is the test start are refused in any form.

    The parameter axis is the representation. The -02:00 cases show a
    local date before the boundary does not excuse a UTC date on it; a
    guard that read local dates would open the test block.
    """
    window = DataWindow("prototype", TEST_START)

    with pytest.raises(ValueError, match="on or after the test boundary"):
        window.ensure_allowed(refused)


def test_one_test_block_date_in_a_collection_is_enough_to_refuse() -> None:
    """A single test-block date refuses a whole collection and is named.

    A bulk request must not pass because most of its dates are fine.
    """
    window = DataWindow("prototype", TEST_START)
    # A one-shot generator, with the offender between two allowed dates, so
    # the guard cannot rely on indexing, len or the first/last element.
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
    """The full-evaluation phase turns the guard off, bad values included.

    The parameter axis is a request after the boundary in each form, then
    values that would be errors in the prototype phase. This is the only
    phase that may read the test block, so it must not refuse anything.
    """
    DataWindow("full_evaluation", TEST_START).ensure_allowed(requested)


@pytest.mark.parametrize(
    "naive", [datetime(2019, 7, 31), "2019-07-31T00:00:00"]
)
def test_naive_datetime_is_rejected(naive) -> None:
    """A datetime without a timezone is refused rather than assumed UTC.

    Near midnight its date could fall either side of the boundary depending
    on a zone nobody stated. The parameter axis is object versus string.
    """
    window = DataWindow("prototype", TEST_START)

    with pytest.raises(ValueError, match="must include a timezone"):
        window.ensure_allowed(naive)


@pytest.mark.parametrize("text", ["not-a-date", "2019-13-45", ""])
def test_unparseable_strings_are_rejected(text: str) -> None:
    """Strings that are not ISO dates raise instead of passing unchecked.

    The parameter axis is the kind of bad string: words, an impossible
    calendar date and an empty string. A guard that could not read a
    request must fail closed, not treat it as outside the test block.
    """
    window = DataWindow("prototype", TEST_START)

    with pytest.raises(ValueError, match="invalid requested date"):
        window.ensure_allowed(text)


@pytest.mark.parametrize("bad", [[5], [None], [1.5], [("2019-07-31",)]])
def test_unsupported_element_types_are_rejected(bad) -> None:
    """A collection element that is not a date, datetime or string raises.

    The parameter axis is the offending element type, including a nested
    tuple. Skipping an unrecognised element would let it through unchecked.
    """
    window = DataWindow("prototype", TEST_START)

    with pytest.raises(TypeError, match="dates, datetimes, or ISO strings"):
        window.ensure_allowed(bad)


@pytest.mark.parametrize("bad", [5, None])
def test_unsupported_scalar_is_rejected_rather_than_allowed(bad) -> None:
    """A bare non-date scalar raises instead of passing as an empty request.

    The parameter axis is the scalar type.
    """
    window = DataWindow("prototype", TEST_START)

    # No match: the TypeError comes from trying to iterate the
    # scalar, not from the guard's own message.
    with pytest.raises(TypeError):
        window.ensure_allowed(bad)


def test_unsupported_phase_is_rejected() -> None:
    """A phase other than the three known ones cannot be constructed.

    Any phase that is not prototype skips the check, so a typo such as
    production would silently switch the guard off.
    """
    with pytest.raises(ValueError, match="unsupported data-access phase"):
        DataWindow("production", TEST_START)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "test_start", [datetime(2019, 8, 1), "2019-08-01", None]
)
def test_test_start_must_be_a_plain_date(test_start) -> None:
    """The boundary must be an exact date, not a datetime or a string.

    The parameter axis is the wrong type. A datetime is listed on
    purpose: it subclasses date but carries a time of day, which would
    make the boundary ambiguous.
    """
    with pytest.raises(TypeError, match="test_start must be a date"):
        DataWindow("prototype", test_start)


def test_development_window_reads_folds_1_to_4_but_not_the_sealed_path() -> (
    None
):
    """The development phase opens folds 1-4 and nothing after them.

    Its boundary is the sealed path's first day whatever test_start says,
    so the development folds' own test blocks stay usable while the sealed
    out-of-sample path cannot be read before the single final run.
    """
    window = DataWindow("development", TEST_START)

    window.ensure_allowed(["2019-08-01", "2020-08-16", date(2020, 8, 16)])
    assert window.boundary == SEALED_PATH_START
    with pytest.raises(ValueError, match="on or after the test boundary"):
        window.ensure_allowed(SEALED_PATH_START)
    with pytest.raises(ValueError, match="development data request"):
        window.ensure_allowed("2024-01-01")
