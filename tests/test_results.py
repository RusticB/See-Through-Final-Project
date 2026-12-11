# test that generated layers and depth maps are identified correctly

from pathlib import Path

import pytest
from PIL import Image

from src.results import load_result

# create a simple test image
def save_image(path: Path, mode: str = "RGBA") -> None:
    Image.new(mode, (8, 8)).save(path)

# test that layer images are found and depth + reconstruction imagers are ignored
def test_load_result_finds_layers_and_ignores_depth_and_reconstruction(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    layer_dir = output_root / "character"
    layer_dir.mkdir(parents=True)

    source_image = tmp_path / "character.png"
    save_image(source_image)

    save_image(layer_dir / "hair.png")
    save_image(layer_dir / "face.png")
    save_image(layer_dir / "hair_depth.png", mode="L")
    save_image(layer_dir / "reconstruction.png")

    result = load_result(output_root, "character", source_image)

    # only actual layers are included and hair layer has correct depth 
    assert {layer.name for layer in result.layers} == {"face", "hair"}
    hair = next(layer for layer in result.layers if layer.name == "hair")
    assert hair.depth_path == layer_dir / "hair_depth.png"

# test that error is raised when no layer images are found
def test_load_result_errors_when_no_layer_images_exist(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    (output_root / "character").mkdir(parents=True)

    source_image = tmp_path / "character.png"
    save_image(source_image)

    with pytest.raises(ValueError, match="No generated layer PNGs found"):
        load_result(output_root, "character", source_image)