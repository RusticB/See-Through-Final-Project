# test log reading and progress messages without running model inference

from src.pipeline_runner import progress_label, tail_text


def test_tail_text_returns_last_part_of_log(tmp_path):
    log_file = tmp_path / "pipeline.log"
    log_file.write_bytes(b"first line\nsecond line\n")

    assert tail_text(log_file, limit=12) == "second line\n"


def test_tail_text_returns_empty_for_missing_file(tmp_path):
    missing_log = tmp_path / "missing.log"

    assert tail_text(missing_log) == ""


def test_progress_label_reports_layerdiff():
    assert progress_label("running layerdiff...") == (
        "Generating transparent layers (LayerDiff 3D)…"
    )


def test_progress_label_reports_marigold():
    assert progress_label("running marigold...") == (
        "Estimating pseudo-depth (Marigold)…"
    )


def test_progress_label_reports_other_pipeline_stage():
    assert progress_label("running extraction") == (
        "Separating semantic parts and assembling the PSD…"
    )


def test_progress_label_uses_starting_message_when_log_is_empty():
    assert progress_label("") == "Starting the pretrained pipeline…"