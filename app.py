"""Small Streamlit front end for the upstream See-through inference pipeline."""
# from __future__ import annotations
# import os
# import subprocess
# import sys

import re
import tempfile
import time
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.config import (
        PROJECT_ROOT,
        OUTPUT_ROOT,
        ALLOWED_SUFFIXES,
        MAX_UPLOAD_BYTES,
)

from src.pipeline_runner import (
        start_inference,
        tail_text,
        progress_label,
)

# PROJECT_ROOT = Path(__file__).resolve().parent
# OUTPUT_ROOT = PROJECT_ROOT / "outputs"
# ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
# MAX_UPLOAD_BYTES = 20 * 1024 * 1024

st.set_page_config(
        page_title="See-through Layer Export",
        page_icon="🖼️",
        layout="wide",
)

st.title("See-through Layer Export")
st.write(
    "Upload one anime character illustration, run the pretrained See-through pipeline, "
    "and download the layered PSD with its intermediate previews."
)
st.caption(
    "This project wraps the published See-through pipeline. It exports layered PSDs; "
    "it does not rig or render an animation."
)


# def configured_pipeline() -> tuple[Path, str]:
#     root_value = os.environ.get("SEE_THROUGH_ROOT", "").strip()
#     if not root_value:
#         raise RuntimeError(
#             "Set SEE_THROUGH_ROOT to the local path of the cloned "
#             "shitagaki-lab/see-through repository."
#         )
# 
#     root = Path(root_value).expanduser().resolve()
#     script = root / "inference" / "scripts" / "inference_psd.py"
# 
#     if not script.is_file():
#         raise RuntimeError(f"Could not find the See-through inference script: {script}")
# 
#     python = os.environ.get("SEE_THROUGH_PYTHON", sys.executable)
#     return root, python


# def tail_text(path: Path, limit: int = 5000) -> str:
#     try:
#         with path.open("rb") as stream:
#             stream.seek(max(0, path.stat().st_size - limit))
#             return stream.read().decode("utf-8", errors="replace")
#     except OSError:
#         return ""

# def progress_label(log_text: str) -> str:
#     lowered = log_text.lower()
# 
#     if "running layerdiff" in lowered:
#         return "Generating transparent layers (LayerDiff 3D)…"
# 
#     if "running marigold" in lowered:
#         return "Estimating pseudo-depth (Marigold)…"
# 
#     if "running" in lowered:
#         return "Separating semantic parts and assembling the PSD…"
# 
#     return "Starting the pretrained pipeline…"


def find_outputs(job_dir: Path) -> tuple[list[Path], list[Path]]:
    psds = sorted(
        job_dir.rglob("*.psd"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    images: list[Path] = []

    for path in sorted(job_dir.rglob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue

        if path.name == "input" + path.suffix:
            continue

        try:
            with Image.open(path) as image:
                image.verify()
            images.append(path)
        except (OSError, UnidentifiedImageError):
            continue

    # Show a few representative intermediate outputs, if the pipeline created them.
    images.sort(
        key=lambda path: (
            not any(
                key in path.name.lower()
                for key in ("depth", "mask", "seg", "preview")
            ),
            path.name,
        )
    )

    return psds, images[:4]


uploaded = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=False,
)

if uploaded is not None:
    if Path(uploaded.name).suffix.lower() not in ALLOWED_SUFFIXES:
        st.error("Use a PNG, JPEG, or WEBP image.")
        st.stop()

    data = uploaded.getvalue()

    if len(data) > MAX_UPLOAD_BYTES:
        st.error("The image is larger than the 20 MB project limit.")
        st.stop()

    try:
        with Image.open(uploaded) as image:
            image.verify()

        uploaded.seek(0)
        st.image(uploaded, caption="Input image", width=700)

    except (OSError, UnidentifiedImageError):
        st.error("This file is not a readable image.")
        st.stop()

    run = st.button(
        "Run decomposition",
        type="primary",
        disabled=uploaded is None,
    )

    if run:
        # try:
        #     pipeline_root, python = configured_pipeline()
        # except RuntimeError as error:
        #     st.error(str(error))
        #     st.stop()

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        job_dir = Path(tempfile.mkdtemp(prefix="job-", dir=OUTPUT_ROOT))

        safe_name = re.sub(
            r"[^A-Za-z0-9._-]+",
            "_",
            Path(uploaded.name).name,
        )
        suffix = Path(safe_name).suffix.lower()
        input_path = job_dir / ("input" + suffix)
        input_path.write_bytes(data)

        # added path for results - Jia
        results_dir = job_dir / "results"
        log_path = results_dir / "pipeline.log"

        # let pipeline_runner handle starting inferenece - Jia
        try:
            process = start_inference(
                    input_path,
                    results_dir,
            )
        except (RuntimeError, FileNotFoundError, OSError) as error:
            st.error(f"Could not start inference: {error}")
            st.stop()


        # command = [
        #     python,
        #     "-u",
        #     str(pipeline_root / "inference" / "scripts" / "inference_psd.py"),
        #     "--srcp",
        #     str(input_path),
        #     "--save_dir",
        #     str(job_dir / "results"),
        #     "--save_to_psd",
        #     "--disable_progressbar",
        # ]

        status = st.status("Starting the pretrained pipeline…", expanded=True)
        log_view = st.empty()

        # with log_path.open("w", encoding="utf-8") as log:
        #     process = subprocess.Popen(
        #        command,
        #        cwd=pipeline_root,
        #        stdout=log,
        #        stderr=subprocess.STDOUT,
        #        text=True,
        #         env=os.environ.copy(),
        #     )

        while process.poll() is None:
            current_log = tail_text(log_path)
            status.update(
                label=progress_label(current_log),
                state="running",
            )
            log_view.code(
                current_log[-2500:] or "Waiting for model output…",
                language="text",
            )
            time.sleep(1.0)

        exit_code = process.returncode

        final_log = tail_text(log_path)
        log_view.code(
            final_log[-5000:] or "The pipeline produced no console output.",
            language="text",
        )

        if exit_code != 0:
            status.update(label="Pipeline failed", state="error")
            st.error(
                "See the log above. Confirm that the See-through environment "
                "and model downloads are set up."
            )
        else:
            psds, previews = find_outputs(job_dir / "results")

            if not psds:
                status.update(
                    label="Pipeline finished, but no PSD was found",
                    state="error",
                )
                st.error(
                    "The process exited successfully but did not produce a PSD "
                    "in its output folder."
                )
            else:
                status.update(label="PSD export complete", state="complete")
                st.success("The image was processed.")

                for preview in previews:
                    st.image(
                        str(preview),
                        caption=preview.name,
                        width=700,
                    )

                for index, psd_path in enumerate(psds):
                    suffix = "" if index == 0 else f" ({index + 1})"

                    st.download_button(
                        label=f"Download layered PSD{suffix}",
                        data=psd_path.read_bytes(),
                        file_name=psd_path.name,
                        mime="image/vnd.adobe.photoshop",
                        key=f"download-{index}",
                    )

                relative_job_dir = job_dir.relative_to(PROJECT_ROOT)
                st.caption(
                    f"Run files and intermediates are stored locally in: "
                    f"{relative_job_dir}"
                )
