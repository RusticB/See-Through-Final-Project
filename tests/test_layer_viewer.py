"""Test layer visibility, stacking order, compositing, and the 2.5D preview."""

import pytest
from PIL import Image, ImageChops, ImageDraw

from src.layer_viewer import composite_layers, parallax_preview
from src.results import load_result


def make_layer(
    root,
    name,
    color,
    *,
    order,
    visible=True,
):
    """Create a test PNG and load it as a layer using the app's result loader."""
    output_dir = root / "sample"
    output_dir.mkdir(parents=True, exist_ok=True)

    source_image = root / "sample.png"
    if not source_image.exists():
        Image.new("RGBA", (12, 12), (255, 255, 255, 255)).save(source_image)

    image = Image.new("RGBA", (12, 12), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((3, 3, 8, 8), fill=color)
    image.save(output_dir / f"{name}.png")

    result = load_result(root, "sample", source_image)
    layer = next(layer for layer in result.layers if layer.name == name)
    layer.order = order
    layer.visible = visible
    return layer


def test_composite_respects_visibility_and_front_to_back_order(tmp_path):
    back = make_layer(
        tmp_path, "back", (255, 0, 0, 255), order=0
    )
    front = make_layer(
        tmp_path, "front", (0, 0, 255, 255), order=1
    )

    combined = composite_layers([front, back])
    assert combined.getpixel((5, 5)) == (0, 0, 255, 255)

    front.visible = False
    combined_without_front = composite_layers([front, back])
    assert combined_without_front.getpixel((5, 5)) == (255, 0, 0, 255)


def test_parallax_preview_zero_separation_matches_composite(tmp_path):
    back = make_layer(
        tmp_path, "back", (255, 0, 0, 255), order=0
    )
    front = make_layer(
        tmp_path, "front", (0, 0, 255, 255), order=1
    )

    composite = composite_layers([back, front])
    preview = parallax_preview([back, front], separation=0)

    assert ImageChops.difference(composite, preview).getbbox() is None


def test_parallax_preview_separates_layers(tmp_path):
    back = make_layer(
        tmp_path, "back", (255, 0, 0, 255), order=0
    )
    front = make_layer(
        tmp_path, "front", (0, 0, 255, 255), order=1
    )

    still = parallax_preview([back, front], separation=0)
    separated = parallax_preview([back, front], separation=8)

    assert still.tobytes() != separated.tobytes()


def test_composite_requires_a_visible_layer(tmp_path):
    hidden = make_layer(
        tmp_path,
        "hidden",
        (255, 0, 0, 255),
        order=0,
        visible=False,
    )

    with pytest.raises(ValueError, match="visible layer"):
        composite_layers([hidden])


def test_parallax_preview_requires_a_visible_layer(tmp_path):
    hidden = make_layer(
        tmp_path,
        "hidden",
        (255, 0, 0, 255),
        order=0,
        visible=False,
    )

    with pytest.raises(ValueError, match="visible layer"):
        parallax_preview([hidden])