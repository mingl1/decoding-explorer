import json
import os
import subprocess
from datetime import datetime


def git_revision(cwd: str | None = None) -> str | None:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd or os.getcwd(),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return revision or None


def safe_run_label(label: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in label.strip())
    cleaned = cleaned.strip("-.")[:80]
    return cleaned or "process"


def archive_process_trace(payload: dict, root: str | None = None) -> str:
    base = root or os.getcwd()
    label = safe_run_label(os.environ.get("DECODING_RUN_LABEL", "") or "process")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = os.path.join(base, "runs", f"{stamp}_{label}")
    os.makedirs(folder, exist_ok=True)
    archived = dict(payload)
    archived["run_label"] = label
    archived["git_commit"] = git_revision(base)
    path = os.path.join(folder, "process.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(archived, handle, indent=2)
    return path
