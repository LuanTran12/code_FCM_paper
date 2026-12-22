"""Fit and save a chromosome-equivalent calibration from run-out FCS files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flowpcn.extraction import fit_and_save_calibration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fcs", nargs="+", type=Path, help="Run-out standard FCS files")
    parser.add_argument("--output", required=True, type=Path, help="Calibration JSON")
    args = parser.parse_args()
    calibration = fit_and_save_calibration(args.fcs, args.output)
    print(f"Saved {args.output}")
    print(f"Complete profiles: {calibration['valid_profile_count']}/{calibration['total_file_count']}")
    print(f"Slope: {calibration['slope']:.6g}")
    print(f"Intercept: {calibration['intercept']:.6g}")


if __name__ == "__main__":
    main()

