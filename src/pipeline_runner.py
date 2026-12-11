# running the original see-through inference pipeline
import subprocess
from pathlib import Path

from src.config import (
    PYTHON_EXECUTABLE,
    INFERENCE_SCRIPT,
    PIPELINE_ROOT,
    validate_origin,
)


# run pretrained model on input image
def start_inference(
    image_path,
    output,
    mode="Standard",
    resolution=None,
    depth_resolution=None,
    steps=None,
    seed=None,
    split_parts=False,
):
    validate_origin()

    image_path = Path(image_path).resolve()
    output = Path(output).resolve()
    log_file = output / "pipeline.log"

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}\n")

    # Select the upstream script for this run mode
    script = INFERENCE_SCRIPT

    if mode == "NF4 quantized":
        script = PIPELINE_ROOT / "inference" / "scripts" / "inference_psd_quantized.py"
        if not script.is_file():
            raise FileNotFoundError(f"NF4 inference script not found: {script}")

    elif mode not in {
        "Standard",
        "Group offload",
        "CPU (experimental)",
    }:
        raise ValueError(f"Unknown inference mode: {mode}")

    # CPU mode needs the optional CPU patch in the separate See-through clone.
    if mode == "CPU (experimental)":
        script_text = script.read_text(encoding="utf-8")
        if "--device" not in script_text:
            raise RuntimeError(
                "CPU mode requires the See-through CPU patch. "
                "Apply it to the separate See-through repository first."
            )

        # Use smaller settings by default for CPU. These can be overridden.
        resolution = resolution if resolution is not None else 384
        depth_resolution = depth_resolution if depth_resolution is not None else 384
        steps = steps if steps is not None else 4

    output.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    command = [
        PYTHON_EXECUTABLE,
        "-u",
        str(script),
        "--srcp",
        str(image_path),
        "--save_dir",
        str(output),
        "--save_to_psd",
    ]

    if mode == "Group offload":
        command.append("--group_offload")

    if mode == "CPU (experimental)":
        command.extend(["--device", "cpu"])

    if resolution is not None:
        command.extend(["--resolution", str(resolution)])

    if depth_resolution is not None:
        command.extend(["--resolution_depth", str(depth_resolution)])

    if steps is not None:
        # The NF4 script uses a different option name.
        step_option = (
            "--num_inference_steps"
            if mode == "NF4 quantized"
            else "--inference_steps"
        )
        command.extend([step_option, str(steps)])

    if seed is not None:
        command.extend(["--seed", str(seed)])

    if split_parts:
        command.append("--tblr_split")

    # save console output to log
    with log_file.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=PIPELINE_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    return process


# originally in app.py
# read the most recent section of log file
def tail_text(path, limit=5000):
    try:
        path = Path(path)
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - limit))
            return stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


# originally in app.py
# identifies current pipeline stage
def progress_label(log_text: str) -> str:
    lowered = log_text.lower()

    if "running layerdiff" in lowered:
        return "Generating transparent layers (LayerDiff 3D)…"

    if "running marigold" in lowered:
        return "Estimating pseudo-depth (Marigold)…"

    if "running" in lowered:
        return "Separating semantic parts and assembling the PSD…"

    return "Starting the pretrained pipeline…"