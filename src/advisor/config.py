"""Typed experiment configuration and stable configuration hashing."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import yaml

RewardType = Literal["differential_sharpe", "volatility_penalized_return"]
SlippageModel = Literal["none", "fixed_bps", "corwin_schultz"]
SLIPPAGE_MODELS = ("none", "fixed_bps", "corwin_schultz")
# Leading bars dropped by the features; covers the longest feature look-back
# (60-day return) and the longest allowed slippage window.
WARMUP_DAYS = 60


@dataclass(frozen=True)
class WindowConfig:
    data_start: date
    train_start: date
    train_end: date
    validation_start: date
    validation_end: date
    test_start: date

    def __post_init__(self) -> None:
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
    learning_rate: float
    n_steps: int
    batch_size: int
    n_epochs: int
    gamma: float
    clip_range: float
    ent_coef: float

    def __post_init__(self) -> None:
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
            for value in (self.n_steps, self.batch_size, self.n_epochs)
        ):
            raise TypeError(
                "PPO step, batch, and epoch counts must be integers"
            )
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("ppo.learning_rate must be positive and finite")
        if min(self.n_steps, self.batch_size, self.n_epochs) <= 0:
            raise ValueError(
                "PPO step, batch, and epoch counts must be positive"
            )
        if not 0 < self.gamma <= 1:
            raise ValueError("ppo.gamma must be in (0, 1]")
        if not math.isfinite(self.clip_range) or self.clip_range <= 0:
            raise ValueError("ppo.clip_range must be positive and finite")
        if not math.isfinite(self.ent_coef) or self.ent_coef < 0:
            raise ValueError("ppo.ent_coef must be non-negative and finite")


@dataclass(frozen=True)
class ExperimentConfig:
    phase: Literal["prototype"]
    seed: int
    snapshot_file: str
    fee_rate: float
    slippage_model: SlippageModel
    slippage_bps: float
    slippage_window: int
    reward: RewardType
    dsr_eta: float
    vol_penalty: float
    episode_length: int
    device: Literal["cpu"]
    total_timesteps: int
    window: WindowConfig
    ppo: PPOConfig

    def __post_init__(self) -> None:
        if self.phase != "prototype":
            raise ValueError("phase must be 'prototype'")
        if type(self.seed) is not int or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be between 0 and 2**32 - 1")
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
        if isinstance(self.fee_rate, bool) or not isinstance(
            self.fee_rate, (int, float)
        ):
            raise TypeError("fee_rate must be numeric")
        if (
            not isinstance(self.snapshot_file, str)
            or Path(self.snapshot_file).name != self.snapshot_file
            or not self.snapshot_file.endswith(".parquet")
        ):
            raise ValueError("snapshot_file must be a .parquet file name")
        if not math.isfinite(self.fee_rate) or not 0 <= self.fee_rate < 1:
            raise ValueError("fee_rate must be in [0, 1)")
        if self.reward not in (
            "differential_sharpe",
            "volatility_penalized_return",
        ):
            raise ValueError(f"unsupported reward type: {self.reward}")
        if isinstance(self.dsr_eta, bool) or not isinstance(
            self.dsr_eta, (int, float)
        ):
            raise TypeError("dsr_eta must be numeric")
        if not math.isfinite(self.dsr_eta) or not 0 < self.dsr_eta <= 1:
            raise ValueError("dsr_eta must be in (0, 1]")
        if isinstance(self.vol_penalty, bool) or not isinstance(
            self.vol_penalty, (int, float)
        ):
            raise TypeError("vol_penalty must be numeric")
        if not math.isfinite(self.vol_penalty) or self.vol_penalty < 0:
            raise ValueError("vol_penalty must be non-negative and finite")
        if type(self.episode_length) is not int or self.episode_length < 1:
            raise ValueError("episode_length must be a positive integer")
        if self.device != "cpu":
            raise ValueError("device must be 'cpu' for reproducibility")
        if type(self.total_timesteps) is not int or self.total_timesteps <= 0:
            raise ValueError("total_timesteps must be positive")

    @property
    def config_hash(self) -> str:
        payload = json.dumps(
            asdict(self),
            default=lambda value: value.isoformat(),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a YAML experiment config, rejecting unknown fields."""
    with Path(path).open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)

    root_keys = {
        "phase",
        "seed",
        "snapshot_file",
        "fee_rate",
        "slippage_model",
        "slippage_bps",
        "slippage_window",
        "reward",
        "dsr_eta",
        "vol_penalty",
        "episode_length",
        "device",
        "total_timesteps",
        "window",
        "ppo",
    }
    root = _require_keys(raw, root_keys, "config")
    window_raw = _require_keys(
        root["window"],
        {
            "data_start",
            "train_start",
            "train_end",
            "validation_start",
            "validation_end",
            "test_start",
        },
        "window",
    )
    ppo_raw = _require_keys(
        root["ppo"],
        {
            "learning_rate",
            "n_steps",
            "batch_size",
            "n_epochs",
            "gamma",
            "clip_range",
            "ent_coef",
        },
        "ppo",
    )

    window = WindowConfig(
        **{
            field: _parse_date(value, f"window.{field}")
            for field, value in window_raw.items()
        }
    )
    ppo = PPOConfig(**ppo_raw)
    return ExperimentConfig(
        phase=root["phase"],
        seed=root["seed"],
        snapshot_file=root["snapshot_file"],
        fee_rate=root["fee_rate"],
        slippage_model=root["slippage_model"],
        slippage_bps=root["slippage_bps"],
        slippage_window=root["slippage_window"],
        reward=root["reward"],
        dsr_eta=root["dsr_eta"],
        vol_penalty=root["vol_penalty"],
        episode_length=root["episode_length"],
        device=root["device"],
        total_timesteps=root["total_timesteps"],
        window=window,
        ppo=ppo,
    )
