"""Shared validation for values used at public boundaries."""

MAX_SEED = 2**32 - 1


def validate_seed(seed: object) -> None:
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_SEED}")
