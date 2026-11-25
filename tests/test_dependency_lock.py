"""Keep requirements-lock.txt in step with the pins in pyproject.toml.

The lock file records the full environment the results were produced with.
A direct dependency bumped in pyproject.toml but not in the lock would leave
the lock describing an environment nobody ran.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_pins(lines: list[str]) -> dict[str, str]:
    pins = {}
    for line in lines:
        # Drop environment markers and skip comments and pip options.
        requirement = line.split(";")[0].strip()
        if not requirement or requirement.startswith(("#", "-")):
            continue
        name, version = requirement.split("==")
        pins[_normalise(name)] = version
    return pins


def _direct_pins() -> dict[str, str]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))[
        "project"
    ]
    requirements = list(project["dependencies"])
    for extra in project["optional-dependencies"].values():
        requirements.extend(extra)
    return _parse_pins(requirements)


def test_lock_pins_every_direct_dependency_at_the_same_version() -> None:
    lock = _parse_pins(
        (ROOT / "requirements-lock.txt").read_text("utf-8").splitlines()
    )

    mismatched = {
        name: (version, lock.get(name))
        for name, version in _direct_pins().items()
        if lock.get(name) != version
    }

    assert mismatched == {}


def test_every_lock_entry_is_pinned_exactly() -> None:
    lines = (ROOT / "requirements-lock.txt").read_text("utf-8").splitlines()
    requirements = [
        line.split(";")[0].strip()
        for line in lines
        if line.strip() and not line.startswith(("#", "-"))
    ]

    unpinned = [line for line in requirements if "==" not in line]

    assert unpinned == []
