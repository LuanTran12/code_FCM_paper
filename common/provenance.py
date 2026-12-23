"""Run records: which code, packages, configuration and input files produced an output folder.

write_run_info(results, script, inputs, configs) writes run_info.json next to a script's tables. It records the time,
Python and package versions, the git commit (and whether the working tree had uncommitted changes) and the SHA-256 of
every input file and configuration, so an output table can be traced back to exactly what made it.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "flowkit", "epicl", "torch", "flowpcn")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(code_root: Path, *args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=code_root, capture_output=True, text=True, check=True,
                              timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def write_run_info(results_tables: Path, script: str, inputs=(), configs=(), **settings) -> Path:
    """Write <results_tables>/run_info.json and return its path. ``settings``: extra values worth recording."""
    code_root = Path(__file__).resolve().parents[1]
    commit = _git(code_root, "rev-parse", "HEAD")
    dirty = _git(code_root, "status", "--porcelain", "--untracked-files=no")
    record = {
        "script": script,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {name: v for name in PACKAGES if (v := _version(name))},
        "git_commit": commit,
        "git_uncommitted_changes": bool(dirty) if dirty is not None else None,
        "inputs": {Path(p).name: sha256(Path(p)) for p in inputs},
        "configs": {Path(p).name: sha256(Path(p)) for p in configs},
        "settings": settings,
    }
    path = Path(results_tables) / "run_info.json"
    path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return path
