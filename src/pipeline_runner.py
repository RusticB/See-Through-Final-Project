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
def start_inference(image_path, output):
    validate_origin()
    image_path = Path(image_path).resolve()
    output = Path(output).resolve()
    log_file = output / "pipeline.log"

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}\n")

    output.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    command = [
            PYTHON_EXECUTABLE,
            "-u",
            str(INFERENCE_SCRIPT),
            "--srcp", str(image_path),
            "--save_dir", str(output),
            "--save_to_psd",
    ]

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

