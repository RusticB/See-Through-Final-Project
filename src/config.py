# Configuration and pathing - Jia
import os
import sys
from pathlib import Path

from dotenv import load_dotenv


# directories of project, origin, and output
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load optional local paths from .env in the class project
load_dotenv(PROJECT_ROOT / ".env")

# Use SEE_THROUGH_DIR from .env if set; otherwise expect both repositories
# to be next to each other.
PIPELINE_ROOT = Path(
    os.environ.get(
        "SEE_THROUGH_DIR",
        str(PROJECT_ROOT.parent / "see-through"),
    )
).expanduser().resolve()

OUTPUT_ROOT = PROJECT_ROOT / "outputs"

# allowed files upload types and their size
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

# python executable and script handling trained model
PYTHON_EXECUTABLE = (
    os.environ.get("SEE_THROUGH_PYTHON", "").strip() or sys.executable
)
INFERENCE_SCRIPT = PIPELINE_ROOT / "inference" / "scripts" / "inference_psd.py"


# validate that original repo exist and is available
def validate_origin():
    if not INFERENCE_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Could not find See-through inference script: {INFERENCE_SCRIPT} "
            "-- make sure both repositories are cloned into the same parent "
            "or set SEE_THROUGH_DIR in your .env file."
        )


# create the app output directory when needed
def initialize_output_dir():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)