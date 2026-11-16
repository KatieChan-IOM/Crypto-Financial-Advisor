from dataclasses import replace
from pathlib import Path

import pytest

from advisor.config import load_config

CONFIG = Path(__file__).parents[1] / "configs" / "proto.yaml"


def _variant_factory(tmp_path: Path):
    """Return ``variant(old, new)``: a copy of the config with one edit."""

    def variant(old: str, new: str) -> Path:
        text = CONFIG.read_text(encoding="utf-8")
        assert old in text
        path = tmp_path / f"{abs(hash(new))}.yaml"
        path.write_text(text.replace(old, new), encoding="utf-8")
        return path

    return variant


def test_loads_typed_config_and_stable_hash() -> None:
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
    variant = _variant_factory(tmp_path)

    config = load_config(CONFIG)
    assert config.slippage_model == "corwin_schultz"
    assert config.slippage_window == 30
    fixed = load_config(
        variant("slippage_model: corwin_schultz", "slippage_model: fixed_bps")
    )
    assert fixed.config_hash != config.config_hash
    with pytest.raises(ValueError, match="unsupported slippage model"):
        load_config(
            variant("slippage_model: corwin_schultz", "slippage_model: bogus")
        )
    with pytest.raises(ValueError, match="slippage_window"):
        load_config(variant("slippage_window: 30", "slippage_window: 0"))
    with pytest.raises(ValueError, match="slippage_bps"):
        load_config(variant("slippage_bps: 5", "slippage_bps: -1"))


def test_inconsistent_windows_and_inputs_are_rejected(tmp_path: Path) -> None:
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
    variant = _variant_factory(tmp_path)

    config = load_config(CONFIG)
    assert config.episode_length == 180
    assert config.vol_penalty == 0.01
    for old, new in (
        ("episode_length: 180", "episode_length: 90"),
        ("vol_penalty: 0.01", "vol_penalty: 0.5"),
    ):
        assert load_config(variant(old, new)).config_hash != config.config_hash
    with pytest.raises(ValueError, match="episode_length"):
        load_config(variant("episode_length: 180", "episode_length: 0"))
    with pytest.raises(ValueError, match="vol_penalty"):
        load_config(variant("vol_penalty: 0.01", "vol_penalty: -0.1"))


def test_training_setup_is_validated_and_part_of_the_hash(
    tmp_path: Path,
) -> None:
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
    config = load_config(CONFIG)
    other_seed = replace(config, seed=config.seed + 1)

    assert other_seed.config_hash != config.config_hash
    assert other_seed.experiment_hash == config.experiment_hash
    assert replace(config, fee_rate=0.002).experiment_hash != (
        config.experiment_hash
    )


def test_snapshot_file_is_part_of_the_hash(tmp_path: Path) -> None:
    text = CONFIG.read_text(encoding="utf-8")
    other = tmp_path / "other.yaml"
    other.write_text(
        text.replace("binance_1d_20261113_2", "binance_1d_20261113"),
        encoding="utf-8",
    )

    assert load_config(other).config_hash != load_config(CONFIG).config_hash


def test_rejects_unknown_config_fields(tmp_path: Path) -> None:
    text = CONFIG.read_text(encoding="utf-8").replace(
        "seed: 7", "seed: 7\nunexpected: true"
    )
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="unknown: unexpected"):
        load_config(path)
