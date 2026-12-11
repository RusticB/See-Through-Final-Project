"""Composite, preview, and export See-through layers."""

from pathlib import Path

from PIL import Image

from src.results import LayerFile


def _visible_layers(layers: list[LayerFile]) -> list[LayerFile]:
    """Return visible layers in back-to-front order."""
    return sorted(
        (layer for layer in layers if layer.visible),
        key=lambda layer: (layer.order, layer.name.casefold()),
    )


def composite_layers(
    layers: list[LayerFile],
    canvas_size: tuple[int, int] | None = None,
) -> Image.Image:
    """Combine visible layers into one transparent RGBA image."""
    ordered = _visible_layers(layers)

    if not ordered:
        raise ValueError("There are no visible layers to composite.")

    if canvas_size is None:
        with Image.open(ordered[0].image_path) as first_image:
            canvas_size = first_image.size

    canvas = Image.new("RGBA", canvas_size, (0, 0, 0, 0))

    for layer in ordered:
        with Image.open(layer.image_path) as opened_image:
            image = opened_image.convert("RGBA")

        if image.size != canvas_size:
            image = image.resize(canvas_size, Image.Resampling.LANCZOS)

        canvas.alpha_composite(image)

    return canvas


def parallax_preview(
    layers: list[LayerFile],
    separation: int = 8,
) -> Image.Image:
    """Create a simple offset preview of the layer stack, not a 3D model."""
    ordered = _visible_layers(layers)

    if not ordered:
        raise ValueError("There are no visible layers to preview.")

    if separation < 0:
        raise ValueError("Separation must be zero or greater.")

    with Image.open(ordered[0].image_path) as first_image:
        canvas_size = first_image.size

    canvas = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    last_index = max(1, len(ordered) - 1)

    for index, layer in enumerate(ordered):
        with Image.open(layer.image_path) as opened_image:
            image = opened_image.convert("RGBA")

        if image.size != canvas_size:
            image = image.resize(canvas_size, Image.Resampling.LANCZOS)

        x_offset = round(index / last_index * separation)
        y_offset = separation - x_offset

        canvas.alpha_composite(image, dest=(x_offset, y_offset))

    return canvas


def create_layered_psd(
    layers: list[LayerFile],
    destination: str | Path,
) -> Path:
    """Export visible layers in their current back-to-front order to a PSD."""
    ordered = _visible_layers(layers)

    if not ordered:
        raise ValueError("There are no visible layers to export.")

    try:
        from psd_tools import PSDImage
    except ImportError as error:
        raise ImportError(
            "PSD export requires psd-tools. Install the app requirements first."
        ) from error

    with Image.open(ordered[0].image_path) as first_image:
        canvas_size = first_image.size

    psd = PSDImage.new(mode="RGB", size=canvas_size, depth=8)

    for layer in ordered:
        with Image.open(layer.image_path) as opened_image:
            image = opened_image.convert("RGBA")

        if image.size != canvas_size:
            image = image.resize(canvas_size, Image.Resampling.LANCZOS)

        psd.create_pixel_layer(
            image,
            name=layer.name,
            top=0,
            left=0,
            opacity=255,
        )

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    psd.save(destination)

    return destination