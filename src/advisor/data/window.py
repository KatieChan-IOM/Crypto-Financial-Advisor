"""Date guard for research data requests."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Literal

Phase = Literal["prototype", "full_evaluation"]


def _as_utc_date(value: date | datetime | str) -> date:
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
    """Reject prototype data access at or beyond the frozen test boundary."""

    phase: Phase
    test_start: date

    def __post_init__(self) -> None:
        if self.phase not in ("prototype", "full_evaluation"):
            raise ValueError(f"unsupported data-access phase: {self.phase}")
        if type(self.test_start) is not date:
            raise TypeError("test_start must be a date")

    def ensure_allowed(
        self,
        requested_dates: date
        | datetime
        | str
        | Iterable[date | datetime | str],
    ) -> None:
        """Raise if a prototype loader requests any test-block date."""
        if self.phase != "prototype":
            return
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
