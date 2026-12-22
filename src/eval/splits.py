"""Leakage-free train/test circuit split helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_split_config(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    train = [str(item) for item in payload.get("train_circuits", [])]
    test = [str(item) for item in payload.get("test_circuits", [])]
    return {"train_circuits": train, "test_circuits": test}


def assert_leakage_free(split: dict[str, Any]) -> None:
    train = set(split.get("train_circuits", []))
    test = set(split.get("test_circuits", []))
    overlap = sorted(train & test)
    if overlap:
        raise ValueError(f"train/test circuit leakage: {overlap}")
