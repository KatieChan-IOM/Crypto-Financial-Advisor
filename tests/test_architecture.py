"""Guard the package layering described in docs/architecture.md.

A module may import only from its own layer or an earlier one. Keeping the
graph acyclic and directed stops low-level code (costs, features, the ledger)
from depending on training or the environment stack, which keeps those modules
cheap to import and easy to test in isolation.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "src" / "advisor"

# Keep in step with the "Dependency direction" list in docs/architecture.md.
LAYERS = {
    "config": 1,
    "_validation": 1,
    "reproducibility": 1,
    "data": 2,
    "costs": 2,
    "features": 3,
    "execution": 3,
    "env": 4,
    "baselines": 4,
    "eval": 4,
    "ledger": 5,
    "synthetic": 5,
    "crosscheck": 5,
    "training": 6,
    "analysis": 6,
    "advice": 6,
}
MODULES = sorted(
    path
    for path in SRC.rglob("*.py")
    # The root __init__.py is the package itself and belongs to no layer.
    if path.relative_to(SRC).parts != ("__init__.py",)
)


def _top_level(path: Path) -> str:
    """Name of the advisor module or package that contains path."""
    return path.relative_to(SRC).parts[0].removesuffix(".py")


def _imported_top_levels(path: Path) -> Iterator[tuple[str, int]]:
    """Yield (advisor module, line) for every advisor import in a file.

    Walks the whole tree, so imports under TYPE_CHECKING and inside
    functions count too: a lazy import still couples the modules.
    """
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            if parts[0] != "advisor":
                continue
            if len(parts) > 1:
                yield parts[1], node.lineno
            else:  # from advisor import data
                for alias in node.names:
                    yield alias.name, node.lineno
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "advisor" and len(parts) > 1:
                    yield parts[1], node.lineno


def test_every_package_is_assigned_a_layer() -> None:
    """The set of top-level modules matches the LAYERS table exactly.

    A new module cannot escape the layering rules unassigned, and a removed
    one cannot leave a stale entry behind.
    """
    packages = {_top_level(path) for path in MODULES}

    assert packages == set(LAYERS), (
        "assign new top-level modules a layer in this test and in "
        "docs/architecture.md"
    )


@pytest.mark.parametrize(
    "path", MODULES, ids=lambda path: path.relative_to(SRC).as_posix()
)
def test_modules_import_only_from_their_own_or_earlier_layers(
    path: Path,
) -> None:
    """No source file imports from a later layer, lazy imports included.

    The parameter axis is each file under src/advisor (ids are POSIX
    paths so they match on Windows and CI). An upward import would drag
    heavy dependencies into low-level modules such as the ledger and risk
    import cycles.
    """
    layer = LAYERS[_top_level(path)]

    violations = [
        f"line {line}: advisor.{target} (layer {LAYERS[target]})"
        for target, line in _imported_top_levels(path)
        if LAYERS[target] > layer
    ]

    assert not violations, f"layer {layer} module imports upward: {violations}"
