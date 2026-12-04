import json
import os

from process_trace import archive_process_trace, safe_run_label


def test_safe_run_label_keeps_a_dashboard_name():
    assert safe_run_label("Voronoi canvas") == "Voronoi-canvas"
    assert safe_run_label("...") == "process"


def test_archive_process_trace_writes_named_run(tmp_path, monkeypatch):
    monkeypatch.setenv("DECODING_RUN_LABEL", "crop-5000")
    monkeypatch.setattr("process_trace.git_revision", lambda cwd=None: "abc1234")
    path = archive_process_trace(
        {"total_duration_s": 12.5, "status": "success", "step_durations": []},
        root=str(tmp_path),
    )
    saved = json.loads(open(path, encoding="utf-8").read())
    assert saved["run_label"] == "crop-5000"
    assert saved["git_commit"] == "abc1234"
    assert os.path.basename(os.path.dirname(path)).endswith("_crop-5000")
    assert os.path.basename(path) == "process.json"
