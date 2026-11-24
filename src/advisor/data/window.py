"""Date guard that keeps prototype-phase code out of the test block."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Literal

Phase = Literal["prototype", "full_evaluation"]


def _as_utc_date(value: date | datetime | str) -> date:
    """Return the UTC calendar date that a requested value falls on.

    A plain date is taken to be a UTC date already. A datetime must
    be timezone-aware and is converted to UTC. A string is read as an ISO
    date first and otherwise as an ISO datetime with a UTC offset (a
    trailing Z means UTC).

    Raises:
        ValueError: For a naive datetime or an unparseable string.
        TypeError: For any other type.
    """
    # A naive datetime near midnight could lie on either side of the
    # boundary depending on an unstated zone, so it is rejected rather than
    # guessed. datetime is tested first because it subclasses date.
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("requested datetimes must include a timezone")
        return value.astimezone(UTC).date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(f"invalid requested date: {value}") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("requested datetimes must include a timezone")
        return parsed.astimezone(UTC).date()
    raise TypeError("requested dates must be dates, datetimes, or ISO strings")


@dataclass(frozen=True)
class DataWindow:
    """Reject prototype data access at or beyond the frozen test boundary.

    Every loader and fetcher asks this guard before it touches data, so the
    test block cannot be opened by accident while the model is still being
    developed. The dataclass is frozen so the boundary cannot be moved after
    the guard has been handed out.

    * phase: "prototype" enforces the boundary. "full_evaluation"
      is the only phase that may read the test block; it turns the guard
      off entirely, including the validation of the requested values.
    * test_start: first UTC date of the test block, as an exact
      date. Dates before it are allowed and it, and everything after, is
      refused.
    """

    phase: Phase
    test_start: date

    def __post_init__(self) -> None:
        """Raise ValueError for an unknown phase, TypeError for a
        test_start that is not exactly a date.
        """
        if self.phase not in ("prototype", "full_evaluation"):
            raise ValueError(f"unsupported data-access phase: {self.phase}")
        # type(...) is date also rejects datetimes, which subclass date.
        if type(self.test_start) is not date:
            raise TypeError("test_start must be a date")

    def ensure_allowed(
        self,
        requested_dates: date
        | datetime
        | str
        | Iterable[date | datetime | str],
    ) -> None:
        """Raise if a prototype loader requests any test-block date.

        requested_dates is one value or an iterable of values; each is
        reduced to its UTC calendar date (see _as_utc_date) and compared
        with test_start. An empty iterable requests nothing and passes.
        In the "full_evaluation" phase the call returns without checking
        anything.

        Raises:
            ValueError: If any date is on or after test_start, a
                datetime is naive, or a string cannot be parsed.
            TypeError: If an element is not a date, datetime or string.
        """
        if self.phase != "prototype":
            return
        # A string is itself iterable, so without this branch a single ISO
        # string would be checked one character at a time.
        values = (
            [requested_dates]
            if isinstance(requested_dates, (date, datetime, str))
            else requested_dates
        )
        for value in values:
            requested_date = _as_utc_date(value)
            if requested_date >= self.test_start:
                raise ValueError(
                    f"prototype data request {requested_date.isoformat()} "
                    f"is on or after the test boundary "
                    f"{self.test_start.isoformat()}"
                )
