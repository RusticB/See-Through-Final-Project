# Configuration and pathing - Jia
import sys
from pathlib import Path

# directories of project, origin, and output
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_ROOT = PROJECT_ROOT.parent / "see-through"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

# allowed files upload types and their size
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

# python executable and script handling trained model
PYTHON_EXECUTABLE = sys.executable
INFERENCE_SCRIPT = (PIPELINE_ROOT / "inference" / "scripts" / "inference_psd.py")


# validate that original repo exist and is available
def validate_origin():
    if not INFERENCE_SCRIPT.is_file():
        raise FileNotFoundError(f"Could not find See-through inference script: {INFERENCE_SCRIPT} -- make sure both repositories are cloned into the same parent.")
