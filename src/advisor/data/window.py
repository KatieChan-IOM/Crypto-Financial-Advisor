"""Date guard that keeps development code out of the test blocks.

Three phases share one guard:

* prototype: refuses test_start (fold 1's test block) and every later date.
* development: refuses SEALED_PATH_START and every later date, so folds 1
  to 4 may read their own validation and test blocks (they are the
  development period) but nothing on the sealed out-of-sample path.
* full_evaluation: the single sealed run; the guard is off.

The development boundary is a constant rather than a setting, so no
config can move it: the sealed path stays closed until the one phase that
is meant to read it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Literal

Phase = Literal["prototype", "development", "full_evaluation"]
PHASES: tuple[Phase, ...] = ("prototype", "development", "full_evaluation")
# First day of the sealed out-of-sample path: the test block of fold 5
# (Preliminary Report, Section 3.4). Only full_evaluation may read it.
SEALED_PATH_START = date(2020, 8, 17)


def _as_utc_date(value: date | datetime | str) -> date:
    """Return the UTC date a requested value falls on.

    A date is taken as UTC already; a datetime must be timezone-aware; a
    string is read as an ISO date, otherwise as an ISO datetime with an
    offset (Z means UTC).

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
    """Reject data access at or beyond the phase's boundary.

    Every loader and fetcher asks this guard first, so a test block
    cannot be opened by accident during development. Frozen, so the
    boundary cannot move once the guard is handed out.

    Attributes:
        phase: "prototype" refuses test_start onwards; "development"
            refuses SEALED_PATH_START onwards; "full_evaluation" turns the
            guard off entirely.
        test_start: First UTC date of the configured test block. In the
            prototype phase it and every later date are refused; the
            development phase ignores it.
    """

    phase: Phase
    test_start: date

    def __post_init__(self) -> None:
        """Raise ValueError for an unknown phase, TypeError for a
        test_start that is not exactly a date.
        """
        if self.phase not in PHASES:
            raise ValueError(f"unsupported data-access phase: {self.phase}")
        # type(...) is date also rejects datetimes, which subclass date.
        if type(self.test_start) is not date:
            raise TypeError("test_start must be a date")

    @property
    def boundary(self) -> date:
        """Return the first refused date (meaningless in full_evaluation).

        The prototype phase stops at test_start, the development phase at
        SEALED_PATH_START.
        """
        if self.phase == "prototype":
            return self.test_start
        return SEALED_PATH_START

    def ensure_allowed(
        self,
        requested_dates: date
        | datetime
        | str
        | Iterable[date | datetime | str],
    ) -> None:
        """Raise if a loader requests a date the phase may not read.

        Args:
            requested_dates: One value or an iterable; each is reduced to its
                UTC date (see _as_utc_date). An empty iterable passes. In the
                full_evaluation phase nothing is checked.

        Raises:
            ValueError: If a date is on or after boundary, a datetime is
                naive, or a string cannot be parsed.
            TypeError: If an element is not a date, datetime or string.
        """
        if self.phase == "full_evaluation":
            return
        boundary = self.boundary
        # A string is itself iterable, so without this branch a single ISO
        # string would be checked one character at a time.
        values = (
            [requested_dates]
            if isinstance(requested_dates, (date, datetime, str))
            else requested_dates
        )
        for value in values:
            requested_date = _as_utc_date(value)
            if requested_date >= boundary:
                raise ValueError(
                    f"{self.phase} data request {requested_date.isoformat()} "
                    f"is on or after the test boundary "
                    f"{boundary.isoformat()}"
                )
