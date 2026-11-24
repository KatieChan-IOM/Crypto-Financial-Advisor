"""Shared validation for values used at public boundaries."""

MAX_SEED = 2**32 - 1


def validate_seed(seed: object) -> None:
    """Raise ``ValueError`` unless ``seed`` is an int from 0 to ``MAX_SEED``.

    The upper bound is the range NumPy's legacy ``seed`` accepts. Booleans
    (``True`` would pass as 1) and NumPy integers are rejected, so a seed is
    always a plain ``int`` wherever it is recorded.
    """
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_SEED}")
