"""Typed experiment configuration and stable configuration hashing.

A YAML file is loaded into frozen dataclasses that validate themselves on
creation. The SHA-256 of the result (config_hash) identifies a run, so
every setting that changes results must be a field of ExperimentConfig.

Design notes
    * The environment fields sit flat in ExperimentConfig, not nested as
      EnvSettings, so the YAML layout, and with it every recorded hash,
      stays unchanged; ExperimentConfig.env_settings builds the nested
      object, so a config cannot hold a value the environment rejects.
    * dsr_burn_in exists because the differential Sharpe reward divides
      by variance ** 1.5: with a handful of returns it is noise (rewards
      reached 1e8 on training data before it was added). 20 matches the
      20-day volatility feature.
    * dsr_variance_floor: B - A ** 2 is only rounding noise when returns
      hardly vary. The default 1e-8 is a daily standard deviation of
      0.01%.
    * fill_delay is capped (MAX_FILL_DELAY) because the policy cannot see
      an order waiting to fill; that matters little at 1 day and more as
      the delay grows. 1 is the sensitivity test for the next-open fill.
    * episode_sampling: full_length visits the first and last days of the
      training window much less than the middle (the last 60 training
      days about 7% against 45%); uniform_coverage evens this out at the
      price of shorter edge episodes.
    * checkpoint_milestones are declared in advance so a checkpoint
      cannot be picked after seeing results.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal, get_args

import yaml

from advisor._validation import validate_seed

RewardType = Literal[
    "differential_sharpe", "volatility_penalized_return", "net_log_return"
]
EpisodeSampling = Literal["full_length", "uniform_coverage"]
SlippageModel = Literal["none", "fixed_bps", "corwin_schultz"]
REWARD_TYPES = get_args(RewardType)
EPISODE_SAMPLINGS = get_args(EpisodeSampling)
SLIPPAGE_MODELS = get_args(SlippageModel)
# Leading bars dropped by the features; covers the longest feature look-back
# (60-day return) and the longest allowed slippage window.
WARMUP_DAYS = 60
# Longest fill delay allowed. The policy cannot see the order waiting to
# fill, so a long delay would make its observation misleading.
MAX_FILL_DELAY = 5


@dataclass(frozen=True)
class EnvSettings:
    """Run-affecting settings of CryptoAllocEnv, validated on creation.

    The only way to configure the environment. Rates are fractions (0.001
    is 10 basis points) except slippage_bps.

    Attributes:
        fee_rate: Fee per unit of turnover, in [0, 1).
        slippage_model: none, fixed_bps or corwin_schultz.
        slippage_bps: Constant half-spread in basis points, finite and
            non-negative (fixed_bps only).
        slippage_window: Trailing days averaged by corwin_schultz, 1 to
            WARMUP_DAYS.
        fill_delay: Extra days between a decision at close t and its fill:
            0 fills at open t+1, 1 at open t+2. At most MAX_FILL_DELAY.
        reward: differential_sharpe, volatility_penalized_return or
            net_log_return.
        dsr_eta: Minimum update rate of the reward's running moments, in
            (0, 1].
        dsr_burn_in: Returns observed before the differential Sharpe reward
            switches on (zero until then), a non-negative int.
        dsr_variance_floor: Variance at or below which the differential
            Sharpe reward is zero; finite and non-negative.
        vol_penalty: Weight on running volatility for
            volatility_penalized_return; finite and non-negative.
        episode_length: Steps per episode, a positive int that must also
            fit the data.
        episode_sampling: full_length or uniform_coverage (see the module
            docstring).
    """

    fee_rate: float = 0.001
    slippage_model: SlippageModel = "none"
    slippage_bps: float = 5.0
    slippage_window: int = 30
    fill_delay: int = 0
    reward: RewardType = "differential_sharpe"
    dsr_eta: float = 0.01
    dsr_burn_in: int = 20
    dsr_variance_floor: float = 1e-8
    vol_penalty: float = 0.01
    episode_length: int = 180
    episode_sampling: EpisodeSampling = "full_length"

    def __post_init__(self) -> None:
        """Raise TypeError or ValueError for any invalid setting.

        Runs on every construction, including dataclasses.replace, so no
        EnvSettings can exist with a value the environment would reject.
        """
        # bool is a subclass of int, so every numeric field rejects it
        # explicitly; integer fields also reject NumPy integers.
        if self.slippage_model not in SLIPPAGE_MODELS:
            raise ValueError(
                f"unsupported slippage model: {self.slippage_model}"
            )
        if isinstance(self.slippage_bps, bool) or not isinstance(
            self.slippage_bps, (int, float)
        ):
            raise TypeError("slippage_bps must be numeric")
        if not math.isfinite(self.slippage_bps) or self.slippage_bps < 0:
            raise ValueError("slippage_bps must be non-negative and finite")
        if (
            type(self.slippage_window) is not int
            or not 1 <= self.slippage_window <= WARMUP_DAYS
        ):
            raise ValueError(
                f"slippage_window must be an integer from 1 to {WARMUP_DAYS} "
                "so its estimate is defined after the feature warm-up"
            )
        if (
            type(self.fill_delay) is not int
            or not 0 <= self.fill_delay <= MAX_FILL_DELAY
        ):
            raise ValueError(
                f"fill_delay must be an integer from 0 to {MAX_FILL_DELAY}"
            )
        if isinstance(self.fee_rate, bool) or not isinstance(
            self.fee_rate, (int, float)
        ):
            raise TypeError("fee_rate must be numeric")
        if not math.isfinite(self.fee_rate) or not 0 <= self.fee_rate < 1:
            raise ValueError("fee_rate must be in [0, 1)")
        if self.reward not in REWARD_TYPES:
            raise ValueError(f"unsupported reward type: {self.reward}")
        if isinstance(self.dsr_eta, bool) or not isinstance(
            self.dsr_eta, (int, float)
        ):
            raise TypeError("dsr_eta must be numeric")
        if not math.isfinite(self.dsr_eta) or not 0 < self.dsr_eta <= 1:
            raise ValueError("dsr_eta must be in (0, 1]")
        if type(self.dsr_burn_in) is not int or self.dsr_burn_in < 0:
            raise ValueError("dsr_burn_in must be a non-negative integer")
        if isinstance(self.dsr_variance_floor, bool) or not isinstance(
            self.dsr_variance_floor, (int, float)
        ):
            raise TypeError("dsr_variance_floor must be numeric")
        if (
            not math.isfinite(self.dsr_variance_floor)
            or self.dsr_variance_floor < 0
        ):
            raise ValueError(
                "dsr_variance_floor must be non-negative and finite"
            )
        if isinstance(self.vol_penalty, bool) or not isinstance(
            self.vol_penalty, (int, float)
        ):
            raise TypeError("vol_penalty must be numeric")
        if not math.isfinite(self.vol_penalty) or self.vol_penalty < 0:
            raise ValueError("vol_penalty must be non-negative and finite")
        if type(self.episode_length) is not int or self.episode_length < 1:
            raise ValueError("episode_length must be a positive integer")
        if self.episode_sampling not in EPISODE_SAMPLINGS:
            raise ValueError(
                f"unsupported episode sampling: {self.episode_sampling}"
            )


@dataclass(frozen=True)
class WindowConfig:
    """Date bounds of the data and of the training, validation and test blocks.

    All bounds are UTC dates and every interval is half-open, [start, end),
    so adjacent blocks share a boundary without overlap.

    Attributes:
        data_start: First day of market data; the first WARMUP_DAYS bars
            only feed the features.
        train_start: First training feature row.
        train_end: No day from here on is read for training.
        validation_start: First validation fill (its decision is at the
            close before).
        validation_end: End of the validation block.
        test_start: First day of the sealed test block; the data guard
            rejects every prototype request on or after it.
    """

    data_start: date
    train_start: date
    train_end: date
    validation_start: date
    validation_end: date
    test_start: date

    def __post_init__(self) -> None:
        """Raise unless the dates are ordered, without overlap, and warmed up.

        Requires data_start <= train_start < train_end <= validation_start <
        validation_end <= test_start, with train_start at least WARMUP_DAYS
        after data_start.

        Raises:
            TypeError: For values that are not dates.
            ValueError: For an invalid order or too short a warm-up.
        """
        # Types come first: comparing non-dates fails obscurely, and
        # type(...) is date also rejects datetimes (a subclass of date).
        # The warm-up check comes last because its message only makes sense
        # for a window that is already correctly ordered.
        dates = (
            self.data_start,
            self.train_start,
            self.train_end,
            self.validation_start,
            self.validation_end,
            self.test_start,
        )
        if any(type(value) is not date for value in dates):
            raise TypeError("window boundaries must be dates")
        if not (
            self.data_start
            <= self.train_start
            < self.train_end
            <= self.validation_start
            < self.validation_end
            <= self.test_start
        ):
            raise ValueError("window dates must be ordered without overlap")
        first_usable = self.data_start + timedelta(days=WARMUP_DAYS)
        if self.train_start < first_usable:
            raise ValueError(
                f"train_start must be at least {WARMUP_DAYS} days after "
                f"data_start ({first_usable.isoformat()}) to cover the "
                "feature warm-up"
            )


@dataclass(frozen=True)
class PPOConfig:
    """Stable-Baselines3 PPO hyper-parameters, validated on creation.

    One update uses n_envs * n_steps samples in minibatches of batch_size
    for n_epochs passes. net_arch lists the hidden layer widths shared by
    the policy and value networks (a tuple, so the config stays immutable).
    """

    learning_rate: float
    n_steps: int
    batch_size: int
    n_epochs: int
    gamma: float
    clip_range: float
    ent_coef: float
    n_envs: int
    net_arch: tuple[int, ...]

    def __post_init__(self) -> None:
        """Raise unless every hyper-parameter has a usable type and range.

        gamma is in (0, 1]; clip_range and learning_rate are positive;
        ent_coef is non-negative; counts are positive ints; net_arch is a
        non-empty tuple of positive ints. All numbers must be finite.

        Raises:
            TypeError: For values that are not numbers.
            ValueError: For out-of-range values.
        """
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in (
                self.learning_rate,
                self.gamma,
                self.clip_range,
                self.ent_coef,
            )
        ):
            raise TypeError("PPO hyperparameters must be numeric")
        if any(
            type(value) is not int
            for value in (
                self.n_steps,
                self.batch_size,
                self.n_epochs,
                self.n_envs,
            )
        ):
            raise TypeError(
                "PPO step, batch, epoch and environment counts must be "
                "integers"
            )
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("ppo.learning_rate must be positive and finite")
        if min(self.n_steps, self.batch_size, self.n_epochs, self.n_envs) <= 0:
            raise ValueError(
                "PPO step, batch, epoch and environment counts must be "
                "positive"
            )
        if (
            not isinstance(self.net_arch, tuple)
            or not self.net_arch
            or any(type(size) is not int or size < 1 for size in self.net_arch)
        ):
            raise ValueError(
                "ppo.net_arch must be a non-empty list of positive integers"
            )
        if not 0 < self.gamma <= 1:
            raise ValueError("ppo.gamma must be in (0, 1]")
        if not math.isfinite(self.clip_range) or self.clip_range <= 0:
            raise ValueError("ppo.clip_range must be positive and finite")
        if not math.isfinite(self.ent_coef) or self.ent_coef < 0:
            raise ValueError("ppo.ent_coef must be non-negative and finite")


def _stable_hash(payload: dict[str, Any]) -> str:
    """Return the SHA-256 of payload as canonical JSON.

    Keys are sorted and whitespace removed, so the digest ignores field order.
    Dates are written as ISO strings; tuples become JSON lists.
    """
    encoded = json.dumps(
        payload,
        default=lambda value: value.isoformat(),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything that defines one run; its hash identifies the run.

    Frozen and validated on creation, so a config_hash read later still
    describes the values that were checked.

    Attributes:
        phase: Only prototype, which never reads the test block.
        seed: 0 to 2**32 - 1; the only field left out of experiment_hash.
        snapshot_file: Bare .parquet name of the frozen data; hashed, so a
            hash pins the exact data.
        fee_rate ... episode_sampling: Environment settings; see
            EnvSettings.
        device: Must be cpu; GPU runs are not reproducible here.
        total_timesteps: PPO budget in environment steps, summed over the
            parallel environments.
        checkpoint_milestones: Strictly increasing step counts, each at most
            total_timesteps, at which checkpoints are saved.
        window: Date bounds; see WindowConfig.
        ppo: Hyper-parameters; see PPOConfig.
    """

    phase: Literal["prototype"]
    seed: int
    snapshot_file: str
    fee_rate: float
    slippage_model: SlippageModel
    slippage_bps: float
    slippage_window: int
    fill_delay: int
    reward: RewardType
    dsr_eta: float
    dsr_burn_in: int
    dsr_variance_floor: float
    vol_penalty: float
    episode_length: int
    episode_sampling: EpisodeSampling
    device: Literal["cpu"]
    total_timesteps: int
    checkpoint_milestones: tuple[int, ...]
    window: WindowConfig
    ppo: PPOConfig

    def __post_init__(self) -> None:
        """Raise unless the whole experiment config is valid and consistent.

        Checks the phase, seed, snapshot file name, device, step budget and
        checkpoint milestones, and builds env_settings so the environment
        fields are validated by the same code the environment uses. Nested
        window and ppo validate themselves on their own construction.
        """
        if self.phase != "prototype":
            raise ValueError("phase must be 'prototype'")
        validate_seed(self.seed)
        # A bare name: the directory is the caller's choice, so a path here
        # could point outside it.
        if (
            not isinstance(self.snapshot_file, str)
            or Path(self.snapshot_file).name != self.snapshot_file
            or not self.snapshot_file.endswith(".parquet")
        ):
            raise ValueError("snapshot_file must be a .parquet file name")
        # Building the settings validates every environment field with the
        # same code the environment uses, so the two cannot disagree.
        self.env_settings()
        if self.device != "cpu":
            raise ValueError("device must be 'cpu' for reproducibility")
        if type(self.total_timesteps) is not int or self.total_timesteps <= 0:
            raise ValueError("total_timesteps must be positive")
        # Comparing with the sorted set rejects duplicates and wrong order.
        if (
            not isinstance(self.checkpoint_milestones, tuple)
            or any(
                type(step) is not int for step in self.checkpoint_milestones
            )
            or list(self.checkpoint_milestones)
            != sorted(set(self.checkpoint_milestones))
            or any(
                not 1 <= step <= self.total_timesteps
                for step in self.checkpoint_milestones
            )
        ):
            raise ValueError(
                "checkpoint_milestones must be a list of increasing positive "
                "integers, none above total_timesteps"
            )

    def env_settings(
        self, *, episode_length: int | None = None
    ) -> EnvSettings:
        """Return the validated environment settings of this run.

        episode_length overrides the configured value for evaluation
        slices, which are shorter than a training episode. The override does
        not change the config or its hash.
        """
        return EnvSettings(
            fee_rate=self.fee_rate,
            slippage_model=self.slippage_model,
            slippage_bps=self.slippage_bps,
            slippage_window=self.slippage_window,
            fill_delay=self.fill_delay,
            reward=self.reward,
            dsr_eta=self.dsr_eta,
            dsr_burn_in=self.dsr_burn_in,
            dsr_variance_floor=self.dsr_variance_floor,
            vol_penalty=self.vol_penalty,
            episode_sampling=self.episode_sampling,
            episode_length=(
                self.episode_length
                if episode_length is None
                else episode_length
            ),
        )

    @property
    def config_hash(self) -> str:
        """SHA-256 of the sorted-key JSON of every field, seed included.

        Numbers hash as written, so 5 and 5.0 give different hashes.
        """
        return _stable_hash(asdict(self))

    @property
    def experiment_hash(self) -> str:
        """Hash of every setting except the seed.

        Runs that differ only in their seed share this value, so seeds of one
        experiment can be grouped.
        """
        settings = asdict(self)
        del settings["seed"]
        return _stable_hash(settings)


def _field_names(cls: type) -> set[str]:
    """Return the constructor field names of a config dataclass.

    These are exactly the keys its YAML section must have.
    """
    return {field.name for field in fields(cls) if field.init}


def _require_keys(
    value: object, expected: set[str], section: str
) -> dict[str, Any]:
    """Return the mapping if it has exactly the expected keys.

    Values stay untyped here; each dataclass validates its own fields.
    """
    if not isinstance(value, dict):
        raise ValueError(f"{section} must be a mapping")
    actual = set(value)
    missing = expected - actual
    unknown = actual - expected
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing: {', '.join(sorted(missing))}")
        if unknown:
            details.append(f"unknown: {', '.join(sorted(unknown))}")
        raise ValueError(f"invalid {section} keys ({'; '.join(details)})")
    return value


def _parse_date(value: object, field: str) -> date:
    """Return value as a date; accepts a date or YYYY-MM-DD string.

    YAML turns an unquoted 2017-08-17 into a date and a quoted one into
    a string, so both forms are valid. field names the key in errors.
    """
    if type(value) is date:
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                f"{field} must be an ISO date (YYYY-MM-DD)"
            ) from exc
    raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD)")


def _as_tuple(value: Any) -> Any:
    """YAML lists become tuples; other values are left for validation."""
    return tuple(value) if isinstance(value, list) else value


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a YAML experiment config.

    The root, window and ppo mappings must have exactly the dataclass
    fields as keys, so a misspelt key fails loudly rather than falling back
    to a default. Dates may be ISO strings or YAML dates; lists become
    tuples.

    Raises:
        ValueError: For wrong keys or invalid values.
        TypeError: For values of the wrong type.
    """
    # safe_load builds plain data only, so a config file can never run
    # code. The key sets are exact in both directions: a misspelt key must
    # fail loudly rather than silently fall back to a default, because every
    # field here changes config_hash.
    with Path(path).open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)

    root = _require_keys(raw, _field_names(ExperimentConfig), "config")
    window_raw = _require_keys(
        root["window"], _field_names(WindowConfig), "window"
    )
    ppo_raw = _require_keys(root["ppo"], _field_names(PPOConfig), "ppo")

    window = WindowConfig(
        **{
            field: _parse_date(value, f"window.{field}")
            for field, value in window_raw.items()
        }
    )
    # YAML lists become tuples so the frozen dataclasses really are
    # immutable. Tuples and lists give the same JSON, so this does not
    # change the config hash.
    ppo = PPOConfig(**{**ppo_raw, "net_arch": _as_tuple(ppo_raw["net_arch"])})
    return ExperimentConfig(
        **{
            **root,
            "checkpoint_milestones": _as_tuple(root["checkpoint_milestones"]),
            "window": window,
            "ppo": ppo,
        }
    )
