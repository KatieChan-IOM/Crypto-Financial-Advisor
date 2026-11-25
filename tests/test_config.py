"""Config loading, validation and hashing.

Covers load_config (YAML parsing and its error messages), the checks
that EnvSettings, WindowConfig, PPOConfig and
ExperimentConfig make when they are built, and the hashes that identify a
run. Tests of the loader edit a copy of configs/proto.yaml, either as
text (_variant_factory) or as a parsed mapping (_raw_config and
_write_raw). Tests of the dataclasses start from _config or
_window and use dataclasses.replace, so each case changes one field
of a known-good value and a failure points at that field.
"""

from dataclasses import asdict, fields, replace
from datetime import date, datetime
from pathlib import Path

import pytest
import yaml

from advisor.config import (
    MAX_FILL_DELAY,
    EnvSettings,
    ExperimentConfig,
    PPOConfig,
    WindowConfig,
    load_config,
)

CONFIG = Path(__file__).parents[1] / "configs" / "proto.yaml"
# Non-finite numbers need their own cases: NaN compares false with every
# bound, so a naive 0 <= x < 1 style check can let it through.
NAN = float("nan")
INF = float("inf")


def _variant_factory(tmp_path: Path):
    """Return variant(old, new): a copy of the config with one edit."""

    def variant(old: str, new: str) -> Path:
        """Return the path of the config with old replaced by new."""
        text = CONFIG.read_text(encoding="utf-8")
        # A missing old would make the replace a silent no-op and the
        # test below it vacuous, so a stale YAML snippet fails loudly here.
        assert old in text
        # One file per replacement, so a test can write several variants.
        path = tmp_path / f"{abs(hash(new))}.yaml"
        path.write_text(text.replace(old, new), encoding="utf-8")
        return path

    return variant


def _raw_config() -> dict:
    """Return the prototype config as a mutable mapping, ready for edits."""
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _write_raw(tmp_path: Path, raw: object) -> Path:
    """Write raw as YAML under tmp_path and return the file's path."""
    path = tmp_path / "raw.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_loads_typed_config_and_stable_hash() -> None:
    """The prototype YAML loads with a 64-character, repeatable hash.

    The validation block starts where training ends and the test block where
    validation ends (half-open intervals), so no day is shared or skipped.
    """
    config = load_config(CONFIG)

    assert config.phase == "prototype"
    assert config.device == "cpu"
    assert config.window.train_end.isoformat() == "2019-05-17"
    assert config.window.validation_start == config.window.train_end
    assert config.window.validation_end.isoformat() == "2019-08-17"
    assert config.window.test_start == config.window.validation_end
    assert len(config.config_hash) == 64
    assert config.config_hash == load_config(CONFIG).config_hash


def test_slippage_model_is_validated_and_part_of_the_hash(
    tmp_path: Path,
) -> None:
    """The slippage settings are validated on load and change the hash.

    They change the costs a run pays, so two configs that differ in them must
    never share a config_hash.
    """
    variant = _variant_factory(tmp_path)

    config = load_config(CONFIG)
    assert config.slippage_model == "fixed_bps"
    assert config.slippage_bps == 3
    assert config.slippage_window == 30
    stress = load_config(
        variant("slippage_model: fixed_bps", "slippage_model: corwin_schultz")
    )
    assert stress.config_hash != config.config_hash
    with pytest.raises(ValueError, match="unsupported slippage model"):
        load_config(
            variant("slippage_model: fixed_bps", "slippage_model: bogus")
        )
    with pytest.raises(ValueError, match="slippage_window"):
        load_config(variant("slippage_window: 30", "slippage_window: 0"))
    with pytest.raises(ValueError, match="slippage_bps"):
        load_config(variant("slippage_bps: 3", "slippage_bps: -1"))


def test_inconsistent_windows_and_inputs_are_rejected(tmp_path: Path) -> None:
    """Settings that would corrupt a run are refused when the file loads.

    The cases are a slippage window beyond the warm-up, a training start
    inside the warm-up, a fee of 100% and a snapshot name that is a path.
    """
    variant = _variant_factory(tmp_path)

    # A slippage window longer than the warm-up leaves NaN rates in training.
    with pytest.raises(ValueError, match="from 1 to 60"):
        load_config(variant("slippage_window: 30", "slippage_window: 61"))
    # Training may not start before the 60-day feature warm-up has finished.
    with pytest.raises(ValueError, match="at least 60 days after"):
        load_config(
            variant('train_start: "2017-10-16"', 'train_start: "2017-10-15"')
        )
    with pytest.raises(ValueError, match="fee_rate"):
        load_config(variant("fee_rate: 0.001", "fee_rate: 1.0"))
    with pytest.raises(ValueError, match="snapshot_file"):
        load_config(
            variant(
                "snapshot_file: binance_1d_20261113_2.parquet",
                "snapshot_file: ../other.parquet",
            )
        )


def test_environment_settings_are_validated_and_part_of_the_hash(
    tmp_path: Path,
) -> None:
    """episode_length, fill_delay, reward settings and vol_penalty are hashed.

    They change training, so they are config fields: a different value must
    give a different run identity, including the differential Sharpe
    burn-in and variance floor, which used to be constants outside the hash.
    """
    variant = _variant_factory(tmp_path)

    config = load_config(CONFIG)
    assert config.episode_length == 180
    assert config.vol_penalty == 0.01
    assert config.dsr_burn_in == 20
    assert config.dsr_variance_floor == 1e-8
    for old, new in (
        ("episode_length: 180", "episode_length: 90"),
        ("fill_delay: 0", "fill_delay: 1"),
        (
            "episode_sampling: uniform_coverage",
            "episode_sampling: full_length",
        ),
        ("vol_penalty: 0.01", "vol_penalty: 0.5"),
        ("dsr_burn_in: 20", "dsr_burn_in: 10"),
        ("dsr_variance_floor: 1.0e-8", "dsr_variance_floor: 1.0e-6"),
    ):
        assert load_config(variant(old, new)).config_hash != config.config_hash
    with pytest.raises(ValueError, match="episode_length"):
        load_config(variant("episode_length: 180", "episode_length: 0"))
    with pytest.raises(ValueError, match="vol_penalty"):
        load_config(variant("vol_penalty: 0.01", "vol_penalty: -0.1"))
    with pytest.raises(ValueError, match="dsr_burn_in"):
        load_config(variant("dsr_burn_in: 20", "dsr_burn_in: -1"))


def test_training_setup_is_validated_and_part_of_the_hash(
    tmp_path: Path,
) -> None:
    """Parallelism, network shape and checkpoints are validated and hashed.

    Each shapes training, so changing one without changing config_hash
    would let two different runs share an identity. Milestones must also be
    increasing and fit inside total_timesteps.
    """
    variant = _variant_factory(tmp_path)

    config = load_config(CONFIG)
    assert config.ppo.n_envs == 4
    assert config.ppo.net_arch == (64, 64)
    assert config.checkpoint_milestones == (25_000, 50_000)
    for old, new in (
        ("n_envs: 4", "n_envs: 2"),
        ("net_arch: [64, 64]", "net_arch: [32, 32]"),
        ("[25000, 50000]", "[50000]"),
    ):
        assert load_config(variant(old, new)).config_hash != config.config_hash
    with pytest.raises(ValueError, match="environment counts"):
        load_config(variant("n_envs: 4", "n_envs: 0"))
    with pytest.raises(ValueError, match="net_arch"):
        load_config(variant("net_arch: [64, 64]", "net_arch: []"))
    with pytest.raises(ValueError, match="net_arch"):
        load_config(variant("net_arch: [64, 64]", "net_arch: 64"))
    for milestones in ("[50000, 25000]", "[25000, 60000]", "[0, 50000]"):
        with pytest.raises(ValueError, match="checkpoint_milestones"):
            load_config(variant("[25000, 50000]", milestones))


def test_experiment_hash_ignores_only_the_seed() -> None:
    """experiment_hash drops the seed and nothing else.

    That groups the seeds of one experiment without merging experiments that
    differ in any other setting.
    """
    config = load_config(CONFIG)
    other_seed = replace(config, seed=config.seed + 1)

    assert other_seed.config_hash != config.config_hash
    assert other_seed.experiment_hash == config.experiment_hash
    assert replace(config, fee_rate=0.002).experiment_hash != (
        config.experiment_hash
    )


def test_snapshot_file_is_part_of_the_hash(tmp_path: Path) -> None:
    """Naming a different snapshot changes config_hash.

    A hash therefore pins the exact frozen data a run read.
    """
    text = CONFIG.read_text(encoding="utf-8")
    other = tmp_path / "other.yaml"
    other.write_text(
        text.replace("binance_1d_20261113_2", "binance_1d_20261113"),
        encoding="utf-8",
    )

    assert load_config(other).config_hash != load_config(CONFIG).config_hash


def test_rejects_unknown_config_fields(tmp_path: Path) -> None:
    """An unrecognised top-level key is an error, not silently ignored.

    Otherwise a misspelt setting would run with its default while looking
    configured.
    """
    text = CONFIG.read_text(encoding="utf-8").replace(
        "seed: 7", "seed: 7\nunexpected: true"
    )
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="unknown: unexpected"):
        load_config(path)


@pytest.mark.parametrize("config_text", ["", "- a\n- b\n"])
def test_rejects_a_config_that_is_not_a_mapping(
    tmp_path: Path, config_text: str
) -> None:
    """A file that is empty or a YAML list is not a config.

    The parameter is the file's text: an empty file parses to None and a
    sequence to a list, and both need a clear error.
    """
    path = tmp_path / "bad.yaml"
    path.write_text(config_text, encoding="utf-8")

    with pytest.raises(ValueError, match="config must be a mapping"):
        load_config(path)


@pytest.mark.parametrize(
    ("section", "value"),
    [("window", "2017-08-17"), ("ppo", [1, 2]), ("ppo", None)],
)
def test_rejects_a_section_that_is_not_a_mapping(
    tmp_path: Path, section: str, value: object
) -> None:
    """The window and ppo sections must each be a mapping.

    The parameters are the section and a wrong value for it: a scalar, a list
    or None (what an empty YAML section parses to).
    """
    raw = _raw_config()
    raw[section] = value

    with pytest.raises(ValueError, match=f"{section} must be a mapping"):
        load_config(_write_raw(tmp_path, raw))


def test_key_errors_name_the_section_and_every_problem(
    tmp_path: Path,
) -> None:
    """Key errors name the section and list every missing and unknown key.

    One message with all the problems saves a fix-and-rerun cycle per key.
    """
    raw = _raw_config()
    del raw["seed"]
    raw["extra"] = 1
    with pytest.raises(ValueError, match="missing: seed; unknown: extra"):
        load_config(_write_raw(tmp_path, raw))

    raw = _raw_config()
    del raw["window"]["test_start"]
    with pytest.raises(ValueError, match=r"window keys \(missing: test_start"):
        load_config(_write_raw(tmp_path, raw))

    raw = _raw_config()
    raw["ppo"]["momentum"] = 0.9
    with pytest.raises(ValueError, match=r"ppo keys \(unknown: momentum\)"):
        load_config(_write_raw(tmp_path, raw))


def test_window_dates_may_be_yaml_dates_or_iso_strings(
    tmp_path: Path,
) -> None:
    """Native YAML dates and quoted ISO strings load to the same config.

    The hash is equal, so how a date is written cannot change a run's
    identity.
    """
    raw = _raw_config()
    raw["window"] = {
        key: date.fromisoformat(value) for key, value in raw["window"].items()
    }
    text = yaml.safe_dump(raw)
    assert "'2017-08-17'" not in text  # written as YAML dates, not strings
    path = tmp_path / "dates.yaml"
    path.write_text(text, encoding="utf-8")

    assert load_config(path).config_hash == load_config(CONFIG).config_hash


@pytest.mark.parametrize(
    "value",
    ["2017-13-01", "not a date", 20170817, datetime(2017, 8, 17, 10), None],
)
def test_rejects_window_values_that_are_not_iso_dates(
    tmp_path: Path, value: object
) -> None:
    """A window value that is not an ISO date is rejected, naming the key.

    The parameters are an impossible month, free text, an integer, a datetime
    (a date plus a time of day, which must not pass as a date) and None.
    """
    raw = _raw_config()
    raw["window"]["data_start"] = value

    with pytest.raises(ValueError, match="window.data_start must be an ISO"):
        load_config(_write_raw(tmp_path, raw))


def _config() -> ExperimentConfig:
    """Return the prototype config: the known-good base for one-field edits."""
    return load_config(CONFIG)


def _window(**changes: object) -> WindowConfig:
    """Return the prototype window with changes applied (and validated)."""
    return replace(_config().window, **changes)


@pytest.mark.parametrize(
    ("field", "value", "error", "match"),
    [
        ("slippage_model", "bogus", ValueError, "unsupported slippage model"),
        ("reward", "bogus", ValueError, "unsupported reward type"),
        ("slippage_bps", "5", TypeError, "slippage_bps must be numeric"),
        ("slippage_bps", True, TypeError, "slippage_bps must be numeric"),
        ("slippage_bps", -0.1, ValueError, "slippage_bps must be non-neg"),
        ("slippage_bps", NAN, ValueError, "slippage_bps must be non-neg"),
        ("slippage_bps", INF, ValueError, "slippage_bps must be non-neg"),
        ("slippage_window", True, ValueError, "slippage_window must be"),
        ("slippage_window", 5.0, ValueError, "slippage_window must be"),
        ("slippage_window", 0, ValueError, "slippage_window must be"),
        ("slippage_window", 61, ValueError, "slippage_window must be"),
        ("fill_delay", True, ValueError, "fill_delay must be an integer"),
        ("fill_delay", 1.0, ValueError, "fill_delay must be an integer"),
        ("fill_delay", -1, ValueError, "fill_delay must be an integer"),
        ("fill_delay", 6, ValueError, "fill_delay must be an integer"),
        ("fee_rate", "0.1", TypeError, "fee_rate must be numeric"),
        ("fee_rate", False, TypeError, "fee_rate must be numeric"),
        ("fee_rate", -0.001, ValueError, r"fee_rate must be in \[0, 1\)"),
        ("fee_rate", 1.0, ValueError, r"fee_rate must be in \[0, 1\)"),
        ("fee_rate", NAN, ValueError, r"fee_rate must be in \[0, 1\)"),
        ("dsr_eta", "0.1", TypeError, "dsr_eta must be numeric"),
        ("dsr_eta", True, TypeError, "dsr_eta must be numeric"),
        ("dsr_eta", 0.0, ValueError, r"dsr_eta must be in \(0, 1\]"),
        ("dsr_eta", 1.5, ValueError, r"dsr_eta must be in \(0, 1\]"),
        ("dsr_eta", NAN, ValueError, r"dsr_eta must be in \(0, 1\]"),
        ("dsr_burn_in", True, ValueError, "dsr_burn_in must be a non-neg"),
        ("dsr_burn_in", 2.5, ValueError, "dsr_burn_in must be a non-neg"),
        ("dsr_burn_in", -1, ValueError, "dsr_burn_in must be a non-neg"),
        ("dsr_variance_floor", "0", TypeError, "dsr_variance_floor must be"),
        ("dsr_variance_floor", True, TypeError, "dsr_variance_floor must be"),
        ("dsr_variance_floor", -1.0, ValueError, "dsr_variance_floor must"),
        ("dsr_variance_floor", INF, ValueError, "dsr_variance_floor must"),
        ("dsr_variance_floor", NAN, ValueError, "dsr_variance_floor must"),
        ("vol_penalty", "1", TypeError, "vol_penalty must be numeric"),
        ("vol_penalty", True, TypeError, "vol_penalty must be numeric"),
        ("vol_penalty", -1.0, ValueError, "vol_penalty must be non-neg"),
        ("vol_penalty", INF, ValueError, "vol_penalty must be non-neg"),
        ("vol_penalty", NAN, ValueError, "vol_penalty must be non-neg"),
        ("episode_length", True, ValueError, "episode_length must be a pos"),
        ("episode_length", 1.5, ValueError, "episode_length must be a pos"),
        ("episode_length", 0, ValueError, "episode_length must be a pos"),
        ("episode_sampling", "random", ValueError, "unsupported episode sam"),
        ("episode_sampling", 1, ValueError, "unsupported episode sam"),
    ],
)
def test_env_settings_reject_invalid_values(
    field: str, value: object, error: type[Exception], match: str
) -> None:
    """Every EnvSettings field refuses wrong types and out-of-range values.

    Parameters are (field, bad value, exception type, message fragment).
    Strings and bools raise TypeError (True would pass as 1), and
    out-of-range, NaN and infinite numbers raise ValueError.
    """
    with pytest.raises(error, match=match):
        EnvSettings(**{field: value})
    # An experiment config enforces the same rules through env_settings().
    with pytest.raises(error, match=match):
        replace(_config(), **{field: value})


def test_env_settings_accept_the_boundary_values() -> None:
    """The inclusive edges of every range are valid settings.

    A zero fee, dsr_eta of 1, a one-step episode, no burn-in, a zero variance
    floor, the longest fill delay and slippage windows of 1 and 60 (the
    warm-up) must be accepted, so the checks are no stricter than the
    documented ranges.
    """
    settings = EnvSettings(
        fee_rate=0,
        slippage_bps=0,
        slippage_window=60,
        fill_delay=MAX_FILL_DELAY,
        dsr_eta=1,
        dsr_burn_in=0,
        dsr_variance_floor=0,
        vol_penalty=0,
        episode_length=1,
    )

    assert settings.slippage_window == 60
    assert EnvSettings(slippage_window=1).slippage_window == 1


def test_every_env_setting_is_stored_and_passed_on_by_the_config() -> None:
    """env_settings() forwards every config field to EnvSettings.

    A field the config forgot to forward would run with the environment's
    default while the hash claims the configured value.
    """
    changes = {
        "fee_rate": 0.002,
        "slippage_model": "fixed_bps",
        "slippage_bps": 7.0,
        "slippage_window": 10,
        "fill_delay": 1,
        "reward": "volatility_penalized_return",
        "dsr_eta": 0.05,
        "dsr_burn_in": 5,
        "dsr_variance_floor": 1e-6,
        "vol_penalty": 2.0,
        "episode_length": 25,
        "episode_sampling": "uniform_coverage",
    }
    config = replace(_config(), **changes)

    settings = config.env_settings()

    # Every field changed, so a field the config forgets to pass on shows.
    assert set(changes) == {field.name for field in fields(EnvSettings)}
    assert asdict(settings) == changes
    assert all(
        getattr(settings, name) != getattr(EnvSettings(), name)
        for name in changes
    )


def test_episode_length_override_keeps_the_config_hash() -> None:
    """An episode_length override changes the settings, not the config.

    Evaluation slices are shorter than a training episode, and the run's hash
    must not change because of them. The override is still validated.
    """
    config = _config()
    before = config.config_hash

    assert config.env_settings(episode_length=7).episode_length == 7
    assert config.env_settings().episode_length == config.episode_length
    assert config.config_hash == before
    with pytest.raises(ValueError, match="episode_length"):
        config.env_settings(episode_length=0)


@pytest.mark.parametrize(
    "value", [datetime(2018, 1, 1), "2018-01-01", None, 20180101]
)
def test_window_rejects_values_that_are_not_dates(value: object) -> None:
    """Window bounds must be date objects.

    The parameters are a datetime (a date subclass that an isinstance
    check would let through), an ISO string, None and an integer.
    """
    with pytest.raises(TypeError, match="window boundaries must be dates"):
        _window(validation_end=value)


@pytest.mark.parametrize(
    "changes",
    [
        {"train_start": date(2017, 8, 16)},  # before data_start
        {"train_end": date(2017, 10, 16)},  # empty training block
        {"validation_start": date(2019, 5, 16)},  # overlaps training
        {"validation_end": date(2019, 5, 17)},  # empty validation block
        {"test_start": date(2019, 8, 16)},  # overlaps validation
    ],
)
def test_window_rejects_unordered_or_overlapping_blocks(
    changes: dict[str, date],
) -> None:
    """Training, validation and test blocks must be non-empty and in order.

    Each parameter moves one boundary of the prototype window the wrong way,
    so the blocks overlap, are empty or start before the data. An overlap
    between training and validation would leak the future into training.
    """
    with pytest.raises(ValueError, match="ordered without overlap"):
        _window(**changes)


def test_window_allows_blocks_that_share_a_boundary() -> None:
    """Adjacent half-open blocks may touch: one ends where the next starts.

    Together with the overlap test this pins the intervals as [start, end)
    rather than blocks that need a gap between them.
    """
    window = _window()

    assert window.train_end == window.validation_start
    assert window.validation_end == window.test_start


@pytest.mark.parametrize(
    ("field", "value", "error", "match"),
    [
        ("learning_rate", "0.1", TypeError, "hyperparameters must be numeric"),
        ("gamma", True, TypeError, "hyperparameters must be numeric"),
        ("clip_range", None, TypeError, "hyperparameters must be numeric"),
        ("ent_coef", "0", TypeError, "hyperparameters must be numeric"),
        ("n_steps", 2.0, TypeError, "counts must be integers"),
        ("batch_size", True, TypeError, "counts must be integers"),
        ("n_epochs", "10", TypeError, "counts must be integers"),
        ("n_envs", 1.5, TypeError, "counts must be integers"),
        ("learning_rate", 0.0, ValueError, "learning_rate must be positive"),
        ("learning_rate", NAN, ValueError, "learning_rate must be positive"),
        ("learning_rate", INF, ValueError, "learning_rate must be positive"),
        ("n_steps", 0, ValueError, "counts must be positive"),
        ("batch_size", -64, ValueError, "counts must be positive"),
        ("n_epochs", 0, ValueError, "counts must be positive"),
        ("net_arch", (), ValueError, "net_arch must be a non-empty"),
        ("net_arch", [64, 64], ValueError, "net_arch must be a non-empty"),
        ("net_arch", (64, 0), ValueError, "net_arch must be a non-empty"),
        ("net_arch", (64, True), ValueError, "net_arch must be a non-empty"),
        ("net_arch", (64.0,), ValueError, "net_arch must be a non-empty"),
        ("gamma", 0.0, ValueError, r"gamma must be in \(0, 1\]"),
        ("gamma", 1.01, ValueError, r"gamma must be in \(0, 1\]"),
        ("gamma", NAN, ValueError, r"gamma must be in \(0, 1\]"),
        ("clip_range", 0.0, ValueError, "clip_range must be positive"),
        ("clip_range", INF, ValueError, "clip_range must be positive"),
        ("ent_coef", -0.01, ValueError, "ent_coef must be non-negative"),
        ("ent_coef", NAN, ValueError, "ent_coef must be non-negative"),
    ],
)
def test_ppo_config_rejects_invalid_values(
    field: str, value: object, error: type[Exception], match: str
) -> None:
    """Every PPOConfig field refuses wrong types and invalid ranges.

    Parameters are (field, bad value, exception type, message fragment).
    net_arch must be a tuple of positive ints, so a list (which would
    make the config mutable) and a bool or float width are refused.
    """
    with pytest.raises(error, match=match):
        replace(_config().ppo, **{field: value})


def test_ppo_config_accepts_its_boundary_values() -> None:
    """Undiscounted returns, no entropy bonus and a one-unit network are valid.

    These are the inclusive edges of the ranges, so the checks are not
    stricter than documented.
    """
    ppo = replace(_config().ppo, gamma=1.0, ent_coef=0.0, net_arch=(1,))

    assert (ppo.gamma, ppo.ent_coef, ppo.net_arch) == (1.0, 0.0, (1,))


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("phase", "full_evaluation", "phase must be 'prototype'"),
        ("seed", -1, "seed must be between"),
        ("seed", True, "seed must be between"),
        ("snapshot_file", "", "snapshot_file must be a .parquet"),
        ("snapshot_file", "prices.csv", "snapshot_file must be a .parquet"),
        ("snapshot_file", "sub/prices.parquet", "snapshot_file must be a"),
        ("snapshot_file", 7, "snapshot_file must be a .parquet"),
        ("device", "cuda", "device must be 'cpu'"),
        ("total_timesteps", 0, "total_timesteps must be positive"),
        ("total_timesteps", True, "total_timesteps must be positive"),
        ("total_timesteps", 5e4, "total_timesteps must be positive"),
        ("checkpoint_milestones", [25_000], "checkpoint_milestones"),
        ("checkpoint_milestones", (25_000, 25_000), "checkpoint_milestones"),
        ("checkpoint_milestones", (25_000.0,), "checkpoint_milestones"),
        ("checkpoint_milestones", (True,), "checkpoint_milestones"),
    ],
)
def test_experiment_config_rejects_invalid_values(
    field: str, value: object, match: str
) -> None:
    """Top-level fields that would break reproducibility are refused.

    Parameters are (field, bad value, message fragment): a phase other than
    prototype (which never touches the test block), an invalid seed, a
    snapshot that is not a bare .parquet name, a non-CPU device, a bad
    step budget, and milestones that are not strictly increasing int
    tuples.
    """
    with pytest.raises(ValueError, match=match):
        replace(_config(), **{field: value})


def test_config_hashes_are_pinned_to_the_field_layout() -> None:
    """The hashes of a fixed config are pinned to recorded values.

    The pin detects an accidental change to a field's name, type or hashed
    form, which would silently orphan the hashes already in the ledger.
    """
    # Renaming, adding or retyping a field changes every recorded hash, so
    # this must only change on purpose. The config is built literally rather
    # than loaded, so editing proto.yaml cannot move the pinned values.
    config = ExperimentConfig(
        phase="prototype",
        seed=7,
        snapshot_file="snapshot.parquet",
        fee_rate=0.001,
        slippage_model="corwin_schultz",
        slippage_bps=5,
        slippage_window=30,
        fill_delay=0,
        reward="differential_sharpe",
        dsr_eta=0.01,
        dsr_burn_in=20,
        dsr_variance_floor=1e-8,
        vol_penalty=0.01,
        episode_length=180,
        episode_sampling="uniform_coverage",
        device="cpu",
        total_timesteps=50_000,
        checkpoint_milestones=(25_000, 50_000),
        window=WindowConfig(
            data_start=date(2017, 8, 17),
            train_start=date(2017, 10, 16),
            train_end=date(2019, 5, 17),
            validation_start=date(2019, 5, 17),
            validation_end=date(2019, 8, 17),
            test_start=date(2019, 8, 17),
        ),
        ppo=PPOConfig(
            learning_rate=0.0003,
            n_steps=256,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            clip_range=0.2,
            ent_coef=0.01,
            n_envs=4,
            net_arch=(64, 64),
        ),
    )

    assert config.config_hash == (
        "35bfe622f4e717aaa0483c82de6ff663ff98951f3815c20c95e27d69a994c903"
    )
    assert config.experiment_hash == (
        "a4910231bbc96b88c20381c76dc61f6e08f679c12ade7f9ed506c20872c62480"
    )


def test_the_fill_delay_config_differs_from_proto_only_in_fill_delay():
    """The sensitivity config is proto.yaml with a one-day fill delay.

    It must not drift: if any other field differed, the sensitivity would
    change more than the fill timing. Its hash differs from the primary
    config's, so its seeds are separate ledger trials.
    """
    primary = load_config(CONFIG)
    sensitivity = load_config(CONFIG.with_name("proto_fill_delay1.yaml"))

    assert sensitivity == replace(primary, fill_delay=1)
    assert primary.fill_delay == 0
    assert sensitivity.config_hash != primary.config_hash
    assert sensitivity.experiment_hash != primary.experiment_hash
