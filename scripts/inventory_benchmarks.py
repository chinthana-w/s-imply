"""Inventory expected vs present ISCAS85, ISCAS89, and ITC99 .bench files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.download_benchmarks import ISCAS85, ISCAS89, ITC99

SUITES = {
    "ISCAS85": ("data/bench/ISCAS85", ISCAS85),
    "ISCAS89": ("data/bench/iscas89", ISCAS89),
    "ITC99": ("data/bench/ITC99", ITC99),
}


def inventory(root: Path | None = None) -> dict:
    report = {}
    for suite, (directory, names) in SUITES.items():
        folder = Path(directory) if root is None else root / Path(directory).name
        present = []
        missing = []
        for name in names:
            path = folder / f"{name}.bench"
            if path.is_file():
                present.append(name)
            else:
                missing.append(name)
        report[suite] = {
            "directory": str(folder),
            "expected": names,
            "present": present,
            "missing": missing,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = inventory()
    if args.json:
        print(json.dumps(report, indent=2))
        return
    for suite, item in report.items():
        print(
            f"{suite}: {len(item['present'])}/{len(item['expected'])} present; "
            f"missing={item['missing']}"
        )


if __name__ == "__main__":
    main()
