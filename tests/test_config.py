from pathlib import Path

import pytest

from advisor.config import load_config

CONFIG = Path(__file__).parents[1] / "configs" / "proto.yaml"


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
    def variant(old: str, new: str) -> Path:
        text = CONFIG.read_text(encoding="utf-8")
        assert old in text
        path = tmp_path / f"{abs(hash(new))}.yaml"
        path.write_text(text.replace(old, new), encoding="utf-8")
        return path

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


def test_rejects_unknown_config_fields(tmp_path: Path) -> None:
    text = CONFIG.read_text(encoding="utf-8").replace(
        "seed: 7", "seed: 7\nunexpected: true"
    )
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="unknown: unexpected"):
        load_config(path)
