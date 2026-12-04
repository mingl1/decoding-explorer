#!/usr/bin/env python3
"""Local monitor for labeling traces and bead-processing traces.

    python monitor/server.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
HOST = "127.0.0.1"
PORT = 8765
INDEX = Path(__file__).resolve().parent / "index.html"
TRACE_NAMES = {"trace.json", "process.json", "t.json"}
MAX_BYTES = 30_000_000


def index_runs(root: Path, demo: bool = False) -> dict:
    if demo:
        runs = [{k: v for k, v in run.items() if k != "trace"} for run in demo_runs()]
        return {"demo": True, "runs": runs, "skipped": []}
    runs: list[dict] = []
    skipped: list[dict] = []
    seen: set[Path] = set()
    for path in _candidate_files(root):
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            if resolved.stat().st_size > MAX_BYTES:
                skipped.append({"path": _rel(root, resolved), "error": "file is larger than 30 MB"})
                continue
            data = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            skipped.append({"path": _rel(root, resolved), "error": str(exc)})
            continue
        summary = summarize(data, _rel(root, resolved), resolved.stat().st_mtime)
        if summary is None:
            continue
        runs.append(summary)
    runs.sort(key=lambda item: item.get("started_at") or "")
    return {"demo": False, "runs": runs, "skipped": skipped}


def load_trace(root: Path, run_id: str, demo: bool = False) -> Optional[dict]:
    if demo or run_id.startswith("demo:"):
        for run in demo_runs():
            if run["id"] == run_id:
                return {"summary": {k: v for k, v in run.items() if k != "trace"}, "trace": run["trace"]}
        return None
    path = (root / run_id).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return None
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    summary = summarize(data, _rel(root, path), path.stat().st_mtime)
    if summary is None:
        return None
    return {"summary": summary, "trace": data}


def summarize(data: object, run_id: str, mtime: float) -> Optional[dict]:
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("methods"), dict):
        return _summarize_labeling(data, run_id, mtime)
    if "step_durations" in data and "total_duration_s" in data:
        return _summarize_process(data, run_id, mtime)
    return None


def _summarize_labeling(data: dict, run_id: str, mtime: float) -> dict:
    config = data.get("config") if isinstance(data.get("config"), dict) else {}
    methods = []
    for name, method in data["methods"].items():
        if not isinstance(method, dict):
            continue
        stats = method.get("final_stats") if isinstance(method.get("final_stats"), dict) else {}
        pipeline = method.get("pipeline") if isinstance(method.get("pipeline"), list) else []
        methods.append(
            {
                "name": str(name),
                "elapsed_s": _num(method.get("elapsed_s")),
                "valid_pct": _num(stats.get("valid_pct")),
                "invalid_pct": _num(stats.get("invalid_pct")),
                "filtered_pct": _num(stats.get("filtered_pct")),
                "has_sweep": any(
                    isinstance(stage, dict) and stage.get("stage") in {"margin_sweep", "percentile_sweep"}
                    for stage in pipeline
                ),
                "has_voronoi": isinstance(method.get("voronoi_analysis"), dict),
            }
        )
    started = data.get("timestamp") or _from_mtime(mtime)
    folder = Path(run_id).parent.name
    name = folder if folder not in {"", "."} else Path(run_id).name
    return {
        "id": run_id,
        "kind": "labeling",
        "name": name,
        "started_at": str(started),
        "crop_size": _num(config.get("crop_size")),
        "num_beads": _num(config.get("num_beads")),
        "num_cycles": _num(config.get("num_cycles")),
        "methods": methods,
    }


def _summarize_process(data: dict, run_id: str, mtime: float) -> dict:
    steps = []
    for step in data.get("step_durations") or []:
        if not isinstance(step, dict):
            continue
        steps.append(
            {
                "message": str(step.get("message") or "step"),
                "duration_s": _num(step.get("duration_s")) or 0.0,
            }
        )
    started = data.get("started_at") or _from_mtime(mtime)
    parent = Path(run_id).parent.name
    label = data.get("run_label")
    if parent not in {"", ".", "runs", "results"}:
        name = parent
    elif isinstance(label, str) and label.strip():
        name = label.strip()
    else:
        name = Path(run_id).name
    commit = data.get("git_commit")
    return {
        "id": run_id,
        "kind": "process",
        "name": name,
        "started_at": str(started),
        "status": str(data.get("status") or "unknown"),
        "total_duration_s": _num(data.get("total_duration_s")) or 0.0,
        "max_size": _num(data.get("max_size")),
        "use_stardist": bool(data.get("use_stardist")),
        "model_name": data.get("model_name"),
        "git_commit": str(commit) if commit else None,
        "counts": data.get("counts") if isinstance(data.get("counts"), dict) else {},
        "stages": _stage_durations(steps),
        "steps": steps,
        "error": data.get("error"),
    }


def _stage_bucket(message: str) -> str:
    if message.startswith("Initial bead detection"):
        return "bead detection"
    if message.startswith("Processing fluorescence"):
        return "fluorescence"
    if (
        message.startswith("Assigning")
        or message.startswith("Running Voronoi")
        or "Voronoi" in message
    ):
        return "assign and voronoi"
    if message.startswith("Preprocessing"):
        return "preprocess"
    return "other"


def _stage_durations(steps: list[dict]) -> list[dict]:
    order: list[str] = []
    totals: dict[str, float] = {}
    for step in steps:
        name = _stage_bucket(step["message"])
        if name == "other":
            continue
        if name not in totals:
            order.append(name)
            totals[name] = 0.0
        totals[name] += float(step["duration_s"])
    return [{"message": name, "duration_s": round(totals[name], 6)} for name in order]


def _candidate_files(root: Path) -> list[Path]:
    found: list[Path] = []
    direct = root / "t.json"
    if direct.is_file():
        found.append(direct)
    for folder in (root / "runs", root / "data" / "results"):
        if not folder.is_dir():
            continue
        for path in folder.rglob("*.json"):
            if path.name in TRACE_NAMES or path.parent == folder:
                found.append(path)
    return found


def _rel(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _num(value: object) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _from_mtime(mtime: float) -> str:
    return datetime.fromtimestamp(mtime).isoformat(timespec="seconds")


def demo_runs() -> list[dict]:
    labeling_specs = [
        ("20260302_090000", "2026-03-02T09:00:00", 71.4, 88.2, 64.0, 186, 240, 310),
        ("20260308_101500", "2026-03-08T10:15:00", 74.1, 87.6, 66.4, 172, 228, 290),
        ("20260315_143000", "2026-03-15T14:30:00", 79.6, 86.9, 70.2, 160, 233, 275),
        ("20260322_111000", "2026-03-22T11:10:00", 83.2, 87.1, 73.8, 151, 221, 260),
        ("20260328_163500", "2026-03-28T16:35:00", 86.4, 85.4, 74.1, 142, 236, 248),
        ("20260404_093000", "2026-04-04T09:30:00", 88.7, 86.0, 76.5, 131, 219, 241),
    ]
    runs = []
    for name, started, voronoi, stardist, watershed, t_v, t_s, t_w in labeling_specs:
        trace = {
            "timestamp": started,
            "config": {
                "crop_size": 2000,
                "num_beads": 18420,
                "num_cycles": 3,
            },
            "methods": {
                "voronoi_median": _demo_method(voronoi, 100 - voronoi - 6.2, 6.2, t_v, sweep=True),
                "stardist_raw": _demo_method(stardist, 100 - stardist - 4.1, 4.1, t_s, sweep=False),
                "watershed_optimized": _demo_method(watershed, 100 - watershed - 8.0, 8.0, t_w, sweep=False),
            },
        }
        summary = _summarize_labeling(trace, f"demo:{name}", 0)
        summary["name"] = name
        summary["trace"] = trace
        runs.append(summary)
    process_specs = [
        ("20260410_120000", "2026-04-10T12:00:00", "success", 612.4, None),
        ("20260418_120000", "2026-04-18T12:00:00", "success", 540.1, None),
        ("20260425_120000", "2026-04-25T12:00:00", "error", 188.0, "MemoryError during activation NMS"),
        ("20260502_120000", "2026-05-02T12:00:00", "success", 246.5, None),
    ]
    for name, started, status, total, error in process_specs:
        scale = total / 612.4
        steps = [
            ("Initial bead detection", 42 * scale),
            ("Processing fluorescence channels", 390 * scale),
            ("Assigning beads labels", 28 * scale),
            ("Voronoi median: building ensemble cache", 110 * scale),
            ("Voronoi median: sweeping ensemble ratios", 18 * scale),
        ]
        if status == "error":
            steps = steps[:2]
        trace = {
            "started_at": started,
            "ended_at": started,
            "total_duration_s": total,
            "status": status,
            "error": error,
            "use_stardist": True,
            "model_name": "model_5_400epoch",
            "max_size": 5000,
            "counts": {"beads": 18420, "pre_ensemble_beads": 12110},
            "step_durations": [
                {"message": message, "duration_s": round(duration, 3)} for message, duration in steps
            ],
            "events": [
                {"progress": 10, "message": message, "offset_s": round(sum(item[1] for item in steps[:i]), 3), "duration_s": round(duration, 3)}
                for i, (message, duration) in enumerate(steps)
            ],
        }
        summary = _summarize_process(trace, f"demo:{name}", 0)
        summary["name"] = name
        summary["trace"] = trace
        runs.append(summary)
    return runs


def _demo_method(valid: float, invalid: float, filtered: float, elapsed: float, sweep: bool) -> dict:
    method = {
        "elapsed_s": elapsed,
        "final_stats": {
            "valid_pct": valid,
            "invalid_pct": round(invalid, 2),
            "filtered_pct": filtered,
        },
        "pipeline": [],
        "voronoi_analysis": {
            "n_beads_total": 18420,
            "n_beads_after_filter": int(18420 * valid / 100),
            "min_assigned_value": 0.1,
            "per_cycle_stats": {
                "cy0": {"mean_assigned": 0.62, "median_assigned": 0.58, "n_surviving": 15000},
                "cy1": {"mean_assigned": 0.55, "median_assigned": 0.51, "n_surviving": 15000},
                "cy2": {"mean_assigned": 0.48, "median_assigned": 0.44, "n_surviving": 15000},
            },
        },
    }
    if sweep:
        method["pipeline"].append(
            {
                "stage": "margin_sweep",
                "counts": {
                    "1.0": {"min_margin_ratio": 1.0, "valid_pct": valid + 3, "invalid_pct": invalid + 4, "filtered_pct": max(filtered - 7, 1), "n_valid": 14000, "n_invalid": 3000},
                    "1.2": {"min_margin_ratio": 1.2, "valid_pct": valid + 1, "invalid_pct": invalid + 1, "filtered_pct": filtered - 2, "n_valid": 13200, "n_invalid": 2200},
                    "1.4": {"min_margin_ratio": 1.4, "valid_pct": valid, "invalid_pct": invalid, "filtered_pct": filtered, "n_valid": 12400, "n_invalid": 1800},
                    "1.6": {"min_margin_ratio": 1.6, "valid_pct": valid - 4, "invalid_pct": max(invalid - 2, 0.4), "filtered_pct": filtered + 6, "n_valid": 11000, "n_invalid": 1400},
                },
            }
        )
    return method


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = INDEX.read_bytes()
            self._send(200, "text/html; charset=utf-8", body)
            return
        if parsed.path == "/api/runs":
            demo = parse_qs(parsed.query).get("demo", ["0"])[0] == "1"
            payload = json.dumps(index_runs(ROOT, demo=demo)).encode()
            self._send(200, "application/json; charset=utf-8", payload)
            return
        if parsed.path == "/api/run":
            query = parse_qs(parsed.query)
            run_id = query.get("id", [""])[0]
            demo = query.get("demo", ["0"])[0] == "1"
            payload = load_trace(ROOT, run_id, demo=demo)
            if payload is None:
                self._send(404, "application/json; charset=utf-8", b'{"error":"run not found"}')
                return
            self._send(200, "application/json; charset=utf-8", json.dumps(payload).encode())
            return
        self._send(404, "text/plain; charset=utf-8", b"not found")

    def _send(self, status: int, content_type: str, body: bytes):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args):
        return


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    server = ThreadingHTTPServer((HOST, port), Handler)
    print(f"Serving at http://{HOST}:{port}/")
    print("Reads runs/*/trace.json, runs/*/process.json, t.json, and data/results/*.json")
    server.serve_forever()


if __name__ == "__main__":
    main()
