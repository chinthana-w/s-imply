"""Per-fault and summary metric writers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

PER_FAULT_FIELDS = [
    "mode",
    "seed",
    "bench",
    "gate_id",
    "fault_val",
    "ok",
    "result_code",
    "time_s",
    "backtracks",
    "aborted",
    "hard_subset",
    "classic_ok",
    "classic_result_code",
    "ai_attempted",
    "ai_ok",
    "rescued",
]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_FAULT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def summarize_rows(rows: list[dict[str, Any]], available: bool = True) -> dict[str, Any]:
    attempted = len(rows)
    solved = sum(1 for row in rows if row.get("ok"))
    aborted = sum(1 for row in rows if row.get("aborted"))
    hard = [row for row in rows if row.get("hard_subset")]
    rescued = sum(1 for row in hard if row.get("rescued"))
    wall = sum(float(row.get("time_s") or 0.0) for row in rows)
    backtracks = sum(int(row.get("backtracks") or 0) for row in rows)
    return {
        "available": available,
        "attempted": attempted,
        "solved": solved,
        "coverage": (solved / attempted) if attempted else 0.0,
        "wall_runtime_s": round(wall, 6),
        "backtracks": backtracks,
        "aborts": aborted,
        "hard_subset_size": len(hard),
        "rescued": rescued,
        "rescue_rate": (rescued / len(hard)) if hard else 0.0,
    }
