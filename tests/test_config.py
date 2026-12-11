"""Test that the app can find the See-through inference script."""

from pathlib import Path

import pytest

import src.config as config


def test_validate_origin_succeeds_when_inference_script_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = tmp_path / "inference_psd.py"
    script.write_text("# test script", encoding="utf-8")

    monkeypatch.setattr(config, "INFERENCE_SCRIPT", script)

    config.validate_origin()


def test_validate_origin_raises_when_inference_script_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_script = tmp_path / "missing" / "inference_psd.py"
    monkeypatch.setattr(config, "INFERENCE_SCRIPT", missing_script)

    with pytest.raises(FileNotFoundError, match="Could not find"):
        config.validate_origin()