"""Streamlit front end for See-through inference and layer review."""

import json
import re
import tempfile
import time
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.config import (
    ALLOWED_SUFFIXES,
    MAX_UPLOAD_BYTES,
    OUTPUT_ROOT,
    PROJECT_ROOT,
)
from src.pipeline_runner import (
    progress_label,
    start_inference,
    tail_text,
)

from src.results import load_result
from src.layer_viewer import (
    composite_layers,
    create_layered_psd,
    parallax_preview,
)

st.set_page_config(
    page_title="See-through Layer Export",
    page_icon="🖼️",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --page-bg: #101010;
        --panel-bg: #252525;
        --panel-border: #363636;
        --text-main: #f2f2f2;
        --text-muted: #b5b5b5;
        --accent: #e96824;
        --accent-hover: #f47a35;
    }

    .stApp {
        background: var(--page-bg);
        color: var(--text-main);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1480px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 0.5rem 0 1.2rem;
        margin-bottom: 1rem;
        border: 0;
        background: transparent;
    }

    .hero-eyebrow {
        color: var(--text-muted);
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-bottom: 0.4rem;
    }

    .hero-title {
        color: var(--text-main);
        font-size: clamp(1.8rem, 4vw, 2.5rem);
        font-weight: 700;
        line-height: 1.15;
        margin: 0;
    }

    .hero-description {
        color: var(--text-muted);
        font-size: 1rem;
        line-height: 1.5;
        margin: 0.6rem 0 0;
        max-width: 850px;
    }

    h2, h3 {
        color: var(--text-main);
        letter-spacing: -0.01em;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--panel-bg);
        border: 1px solid var(--panel-border);
        border-radius: 6px;
    }

    div.stButton > button[kind="primary"] {
        background: var(--accent);
        border: 0;
        border-radius: 5px;
        color: white;
        font-weight: 700;
        min-height: 2.8rem;
    }

    div.stButton > button[kind="primary"]:hover {
        background: var(--accent-hover);
        color: white;
    }

    div.stButton > button,
    div.stDownloadButton > button {
        border-radius: 5px;
    }

    [data-testid="stFileUploader"] section {
        border: 1px solid var(--panel-border);
        border-radius: 5px;
        background: var(--panel-bg);
    }

    [data-testid="stCaptionContainer"] {
        color: var(--text-muted);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
        <title class="hero-title">Final Project</title>
        <h2 class="hero-title">See-through: Single-image Layer Decomposition for Anime Characters</h2>
        <p class="hero-description">
            Turn a character illustration into editable semantic layers.
            Review different layer stacks, Preview character depth, and export a layered PSD.
            Inspired by the See-through project by Jia-Bin Huang et al. (2026). 
        </p>
    </section>
    """,
    unsafe_allow_html=True,
)

def find_outputs(job_dir: Path) -> tuple[list[Path], list[Path]]:
    """Find generated PSD files and a few preview images."""
    psds = sorted(
        job_dir.rglob("*.psd"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    images: list[Path] = []

    for path in sorted(job_dir.rglob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue

        if path.name.lower() == f"input{path.suffix.lower()}":
            continue

        try:
            with Image.open(path) as image:
                image.verify()
            images.append(path)
        except (OSError, UnidentifiedImageError):
            continue

    images.sort(
        key=lambda path: (
            not any(
                word in path.name.lower()
                for word in ("depth", "mask", "seg", "preview")
            ),
            path.name.casefold(),
        )
    )

    return psds, images[:4]


image_col, settings_col = st.columns([1, 1], gap="large")

uploaded = None
image_data = None

with image_col:
    st.header("1. Choose an image")

    uploaded = st.file_uploader(
        "Upload a character image",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=False,
    )

    if uploaded is not None:
        suffix = Path(uploaded.name).suffix.lower()

        if suffix not in ALLOWED_SUFFIXES:
            st.error("Use a PNG, JPEG, or WEBP image.")
            st.stop()

        image_data = uploaded.getvalue()

        if len(image_data) > MAX_UPLOAD_BYTES:
            st.error("The image is larger than the 20 MB project limit.")
            st.stop()

        try:
            with Image.open(uploaded) as image:
                image.verify()

            uploaded.seek(0)

            with Image.open(uploaded) as image:
                image_preview = image.convert("RGBA")

            st.image(
                image_preview,
                caption=f"Input image · {image_preview.width} × {image_preview.height}",
                use_container_width=True,
            )
        except (OSError, UnidentifiedImageError):
            st.error("This file is not a readable image.")
            st.stop()

with settings_col:
    st.header("2. Choose inference mode")

    mode = st.selectbox(
        "Inference mode",
        [
            "Standard",
            "Group offload",
            "NF4 quantized",
            "CPU (experimental)",
        ],
    )

    is_cpu_mode = mode == "CPU (experimental)"

    if is_cpu_mode:
        st.warning(
            "CPU mode requires the CPU patch in the separate See-through clone "
            "and can be very slow."
        )
    elif mode == "Group offload":
        st.info("Group offload requires a compatible GPU setup.")
    elif mode == "NF4 quantized":
        st.info(
            "NF4 requires See-through's optional quantization dependencies "
            "in its environment."
        )

    resolution = st.number_input(
        "Layer resolution",
        min_value=128,
        max_value=1536,
        value=384 if is_cpu_mode else 1280,
        step=64,
        key=f"resolution-{mode}",
    )

    depth_resolution = st.number_input(
        "Depth resolution",
        min_value=128,
        max_value=1024,
        value=384 if is_cpu_mode else 768,
        step=64,
        key=f"depth-resolution-{mode}",
    )

    steps = st.number_input(
        "Inference steps",
        min_value=1,
        max_value=50,
        value=4 if is_cpu_mode else 30,
        step=1,
        key=f"inference-steps-{mode}",
    )

    seed = st.number_input(
        "Seed",
        min_value=0,
        max_value=2_147_483_647,
        value=42,
        step=1,
    )

    split_parts = st.checkbox(
        "Try supported left/right part splitting",
        help=(
            "Separates supported parts, such as arms, eyes, and ears, "
            "into left and right layers when possible. Legs are not split, "
            "and touching sides may stay combined."
        ),
    )

    if st.button(
        "Run decomposition",
        type="primary",
        use_container_width=True,
        disabled=uploaded is None,
    ):
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        job_dir = Path(tempfile.mkdtemp(prefix="job-", dir=OUTPUT_ROOT))

        safe_name = re.sub(
            r"[^A-Za-z0-9._-]+",
            "_",
            Path(uploaded.name).name,
        )
        input_path = job_dir / f"input{Path(safe_name).suffix.lower()}"
        input_path.write_bytes(image_data)

        # Jia: store paths so the results remain available after a rerun.
        results_dir = job_dir / "results"
        log_path = results_dir / "pipeline.log"

        st.session_state["last_results_dir"] = str(results_dir)
        st.session_state["last_source_image"] = str(input_path)
        st.session_state["last_run_ready"] = False

        # Jia: let pipeline_runner handle starting inference.
        try:
            process = start_inference(
                input_path,
                results_dir,
                mode=mode,
                resolution=int(resolution),
                depth_resolution=int(depth_resolution),
                steps=int(steps),
                seed=int(seed),
                split_parts=split_parts,
            )
        except (RuntimeError, FileNotFoundError, OSError, ValueError) as error:
            st.error(f"Could not start inference: {error}")
            st.stop()

        status = st.status(
            "Starting the pretrained pipeline…",
            expanded=True,
        )
        log_view = st.empty()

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
            time.sleep(1)

        final_log = tail_text(log_path)
        log_view.code(
            final_log[-5000:] or "The pipeline produced no console output.",
            language="text",
        )

        if process.returncode != 0:
            status.update(label="Pipeline failed", state="error")
            st.error(
                "See the log above. Check the See-through environment, "
                "selected inference mode, and model downloads."
            )
        else:
            psds, _ = find_outputs(results_dir)

            if not psds:
                status.update(
                    label="Pipeline finished, but no PSD was found",
                    state="error",
                )
                st.error(
                    "The process exited successfully but did not produce "
                    "a PSD in its output folder."
                )
            else:
                status.update(label="PSD export complete", state="complete")
                st.success("The image was processed.")
                st.session_state["last_run_ready"] = True

                relative_job_dir = job_dir.relative_to(PROJECT_ROOT)
                st.caption(f"Run files are stored locally in: {relative_job_dir}")

# Render the last successful result after Streamlit reruns.
if st.session_state.get("last_run_ready"):
    results_dir = Path(st.session_state["last_results_dir"])
    source_path = Path(st.session_state["last_source_image"])

    try:
        result = load_result(
            results_dir,
            source_path.stem,
            source_path,
        )
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Could not load the generated layers: {error}")
    else:
        st.header("2. Review generated layers")
        st.caption(
            "Adjust visibility and front-to-back order. The preview updates "
            "to show the currently visible layers."
        )

        job_key = results_dir.parent.name
        layer_count = len(result.layers)

        review_col, preview_col = st.columns([1.15, 1], gap="large")

        with review_col:
            st.subheader("Layer controls")

            with st.container(height=560, border=True):
                for index, layer in enumerate(result.layers):
                    name_col, visible_col, order_col, review_col_inner = st.columns(
                        [2.5, 0.8, 1.4, 0.8]
                    )

                    name_col.write(layer.name)

                    layer.visible = visible_col.checkbox(
                        "Show",
                        value=layer.visible,
                        key=f"show-{job_key}-{index}",
                    )

                    layer.order = int(
                        order_col.number_input(
                            "Order",
                            min_value=0,
                            max_value=max(0, layer_count - 1),
                            value=layer.order,
                            step=1,
                            key=f"order-{job_key}-{index}",
                        )
                    )

                    layer.needs_review = review_col_inner.checkbox(
                        "Review",
                        value=layer.needs_review,
                        key=f"review-{job_key}-{index}",
                    )

        with preview_col:
            st.subheader("Image and layer preview")

            original = Image.open(result.source_image).convert("RGBA")
            visible_layers = [layer for layer in result.layers if layer.visible]

            original_col, layer_preview_col = st.columns(2)

            original_col.image(
                original,
                caption="Original image",
                use_container_width=True,
            )

            if visible_layers:
                separation = st.slider(
                    "Layer separation",
                    min_value=0,
                    max_value=24,
                    value=8,
                    key=f"separation-{job_key}",
                )

                # The app has one Simple 2.5D layer preview.
                layer_preview_col.image(
                    parallax_preview(visible_layers, separation),
                    caption="Simple 2.5D layer preview",
                    use_container_width=True,
                )
            else:
                layer_preview_col.info(
                    "Turn on at least one layer to see the preview."
                )

        depth_layers = [
            layer
            for layer in result.layers
            if layer.depth_path is not None and layer.depth_path.is_file()
        ]

        st.subheader("Depth maps")

        if not depth_layers:
            st.caption("No per-layer depth maps were found in this output.")
        else:
            depth_cols = st.columns(min(4, len(depth_layers)))

            for index, layer in enumerate(depth_layers):
                depth_cols[index % len(depth_cols)].image(
                    str(layer.depth_path),
                    caption=f"{layer.name} depth",
                    use_container_width=True,
                )

        review_path = result.output_dir / "layer_review.json"

        if st.button("Save layer review", key=f"save-review-{job_key}"):
            review_data = {
                "layers": [
                    {
                        "name": layer.name,
                        "visible": layer.visible,
                        "order": layer.order,
                        "needs_review": layer.needs_review,
                    }
                    for layer in result.layers
                ]
            }
            review_path.write_text(
                json.dumps(review_data, indent=2),
                encoding="utf-8",
            )
            st.success("Layer review saved.")

        export_path = (
            result.output_dir / f"{result.image_stem}_edited.psd"
        )

        if st.button("Build edited PSD", key=f"build-psd-{job_key}"):
            try:
                create_layered_psd(result.layers, export_path)
                st.success("Edited PSD created.")
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                st.error(f"Could not create the edited PSD: {error}")

        if export_path.is_file():
            st.download_button(
                "Download edited PSD",
                data=export_path.read_bytes(),
                file_name=export_path.name,
                mime="image/vnd.adobe.photoshop",
                key=f"download-edited-{job_key}",
            )

        if result.psd_path is not None and result.psd_path.is_file():
            st.download_button(
                "Download original See-through PSD",
                data=result.psd_path.read_bytes(),
                file_name=result.psd_path.name,
                mime="image/vnd.adobe.photoshop",
                key=f"download-original-{job_key}",
            )

        if review_path.is_file():
            st.download_button(
                "Download layer review",
                data=review_path.read_bytes(),
                file_name=review_path.name,
                mime="application/json",
                key=f"download-review-{job_key}",
            )