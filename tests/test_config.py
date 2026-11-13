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


def test_rejects_unknown_config_fields(tmp_path: Path) -> None:
    text = CONFIG.read_text(encoding="utf-8").replace(
        "seed: 7", "seed: 7\nunexpected: true"
    )
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="unknown: unexpected"):
        load_config(path)
