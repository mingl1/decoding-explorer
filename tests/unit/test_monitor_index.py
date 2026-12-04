import importlib.util
import json
from pathlib import Path


def _server():
    path = Path(__file__).resolve().parents[2] / "monitor" / "server.py"
    spec = importlib.util.spec_from_file_location("monitor_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_index_runs_reads_labeling_and_process_traces(tmp_path):
    server = _server()
    run_dir = tmp_path / "runs" / "20260401_120000_voronoi"
    run_dir.mkdir(parents=True)
    (run_dir / "trace.json").write_text(
        json.dumps(
            {
                "timestamp": "2026-04-01T12:00:00",
                "config": {"crop_size": 1000, "num_beads": 20, "num_cycles": 3},
                "methods": {
                    "voronoi_median": {
                        "elapsed_s": 12.5,
                        "final_stats": {"valid_pct": 80.0, "invalid_pct": 10.0, "filtered_pct": 10.0},
                        "pipeline": [{"stage": "margin_sweep", "counts": {}}],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "t.json").write_text(
        json.dumps(
            {
                "started_at": "2026-04-02T12:00:00",
                "total_duration_s": 40.0,
                "status": "success",
                "max_size": 500,
                "use_stardist": True,
                "git_commit": "abc1234",
                "step_durations": [
                    {"message": "Initial bead detection", "duration_s": 1.0},
                    {"message": "Initial bead detection (tile 1/2)", "duration_s": 3.0},
                    {"message": "Processing fluorescence channels (1/2)", "duration_s": 5.0},
                ],
                "counts": {"beads": 20},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "runs" / "notes.json").write_text("{", encoding="utf-8")

    indexed = server.index_runs(tmp_path)
    kinds = [run["kind"] for run in indexed["runs"]]

    assert kinds == ["labeling", "process"]
    labeling = indexed["runs"][0]
    assert labeling["num_cycles"] == 3
    assert labeling["methods"][0]["valid_pct"] == 80.0
    assert labeling["methods"][0]["has_sweep"] is True
    process = indexed["runs"][1]
    assert process["total_duration_s"] == 40.0
    assert process["git_commit"] == "abc1234"
    assert process["stages"] == [
        {"message": "bead detection", "duration_s": 4.0},
        {"message": "fluorescence", "duration_s": 5.0},
    ]
    assert indexed["skipped"][0]["path"] == "runs/notes.json"

    detail = server.load_trace(tmp_path, labeling["id"])
    assert detail["trace"]["methods"]["voronoi_median"]["elapsed_s"] == 12.5
    assert server.load_trace(tmp_path, "../secrets.json") is None


def test_demo_runs_cover_both_kinds_and_later_cycles():
    server = _server()
    runs = server.demo_runs()
    labeling = [run for run in runs if run["kind"] == "labeling"]
    process = [run for run in runs if run["kind"] == "process"]

    assert len(labeling) >= 2
    assert labeling[-1]["methods"][0]["valid_pct"] > labeling[0]["methods"][0]["valid_pct"]
    assert "cy2" in labeling[0]["trace"]["methods"]["voronoi_median"]["voronoi_analysis"]["per_cycle_stats"]
    assert process[-1]["total_duration_s"] < process[0]["total_duration_s"]
