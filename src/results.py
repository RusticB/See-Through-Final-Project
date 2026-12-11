"""Describe the files produced by See-through."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image


_NON_LAYER_NAMES = {
    "src_img",
    "src_head",
    "reconstruction",
    "composite",
    "preview",
}


@dataclass
class LayerFile:
    """One generated character layer and its optional depth map."""

    name: str
    image_path: Path
    depth_path: Path | None
    order: int = 0
    visible: bool = True
    needs_review: bool = False


@dataclass
class InferenceResult:
    """Generated files for one input image."""

    output_dir: Path
    image_stem: str
    source_image: Path
    layers: list[LayerFile]
    psd_path: Path | None
    reconstruction_path: Path | None


def load_result(
    output_root: str | Path,
    image_stem: str,
    source_image: str | Path,
) -> InferenceResult:
    """Find the layer PNGs, depth maps, and PSD for one image."""
    output_root = Path(output_root).expanduser().resolve()
    source_image = Path(source_image).expanduser().resolve()
    result_dir = output_root / image_stem

    if not source_image.is_file():
        raise FileNotFoundError(f"Input image not found: {source_image}")

    if not result_dir.is_dir():
        raise FileNotFoundError(
            f"See-through output folder not found: {result_dir}"
        )

    depth_paths = {
        path.stem.removesuffix("_depth"): path
        for path in result_dir.glob("*_depth.png")
    }

    layer_paths = []

    for path in result_dir.glob("*.png"):
        name = path.stem.lower()

        if name in _NON_LAYER_NAMES:
            continue

        if name.endswith(("_depth", "_mask", "_segmentation")):
            continue

        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, Image.UnidentifiedImageError):
            continue

        layer_paths.append(path)

    layer_paths.sort(key=lambda path: path.name.casefold())

    if not layer_paths:
        raise ValueError(f"No generated layer PNGs found in {result_dir}")

    layers = [
        LayerFile(
            name=path.stem,
            image_path=path,
            depth_path=depth_paths.get(path.stem),
            order=index,
        )
        for index, path in enumerate(layer_paths)
    ]

    psd_paths = sorted(
        result_dir.glob("*.psd"),
        key=lambda path: path.name.casefold(),
    )
    reconstruction = result_dir / "reconstruction.png"

    return InferenceResult(
        output_dir=result_dir,
        image_stem=image_stem,
        source_image=source_image,
        layers=layers,
        psd_path=psd_paths[0] if psd_paths else None,
        reconstruction_path=(
            reconstruction if reconstruction.is_file() else None
        ),
    )