"""Compare two results/ folders (e.g. before and after a refactor): tables numerically, figures pixel by pixel.

Usage: python tests/tools/compare_results.py OLD_RESULTS NEW_RESULTS [--rtol 1e-12] [--epicl-rtol 1e-5] [--ignore NAME]

CSV: same rows and columns; numeric columns within rtol (EpICL folders: --epicl-rtol, because batching changes EpICL
predictions by ~1e-5); other columns identical. PNG: identical pixel arrays. SVG/PDF are skipped (they embed dates); run-time columns (seconds) are ignored.
Prints one line per differing or missing file and exits with 1 if anything differs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TIMING_COLUMNS = {"seconds"}  # run times, not results


def compare_csv(old: Path, new: Path, rtol: float) -> str | None:
    a, b = pd.read_csv(old), pd.read_csv(new)
    if list(a.columns) != list(b.columns):
        return f"columns differ: {sorted(set(a.columns) ^ set(b.columns))}"
    if a.shape != b.shape:
        return f"shape {a.shape} -> {b.shape}"
    worst, problems = 0.0, []
    for column in a.columns:
        if column in TIMING_COLUMNS:
            continue
        x, y = a[column], b[column]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            same_nan = np.isnan(xv) == np.isnan(yv)
            if not same_nan.all():
                problems.append(f"{column}: NaN pattern")
                continue
            ok = ~np.isnan(xv)
            diff = np.abs(xv[ok] - yv[ok])
            scale = np.maximum(np.abs(xv[ok]), 1e-12)
            rel = float(np.max(diff / scale)) if diff.size else 0.0
            if diff.size and not np.allclose(xv[ok], yv[ok], rtol=rtol, atol=1e-12):
                problems.append(f"{column}: max rel diff {rel:.2e}")
            worst = max(worst, rel)
        elif not x.astype(str).equals(y.astype(str)):
            problems.append(f"{column}: {int((x.astype(str) != y.astype(str)).sum())} values differ")
    return "; ".join(problems) if problems else None


def compare_png(old: Path, new: Path) -> str | None:
    import matplotlib.image as image

    a, b = image.imread(old), image.imread(new)
    if a.shape != b.shape:
        return f"image size {a.shape} -> {b.shape}"
    diff = float(np.max(np.abs(a.astype(float) - b.astype(float))))
    return None if diff == 0 else f"pixels differ (max {diff:.3g}, {(a != b).any(axis=-1).mean():.2%} of pixels)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--rtol", type=float, default=1e-12)
    parser.add_argument("--epicl-rtol", type=float, default=1e-5)
    parser.add_argument("--ignore", action="append", default=[], help="file name to ignore (repeatable)")
    args = parser.parse_args()

    def files(root):
        return {p.relative_to(root).as_posix() for p in root.rglob("*")
                if p.is_file() and p.suffix in {".csv", ".png"} and p.name not in args.ignore}

    old_files, new_files = files(args.old), files(args.new)
    differences = 0
    for name in sorted(old_files - new_files):
        print(f"MISSING in new: {name}")
        differences += 1
    for name in sorted(new_files - old_files):
        print(f"NEW file:       {name}")
    compared = 0
    for name in sorted(old_files & new_files):
        epicl = any(key in name for key in ("EpICL", "epicl", "09_", "13_", "16_", "18_", "19_"))
        rtol = args.epicl_rtol if epicl else args.rtol
        result = (compare_csv if name.endswith(".csv") else lambda a, b, _: compare_png(a, b))(
            args.old / name, args.new / name, rtol)
        compared += 1
        if result:
            print(f"DIFFERS:        {name}: {result}")
            differences += 1
    print(f"{compared} files compared, {differences} differ or are missing "
          f"(rtol {args.rtol:g}; EpICL folders {args.epicl_rtol:g})")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
