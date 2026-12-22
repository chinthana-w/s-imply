"""Clean rescue-heuristic evaluation harness.

Modes share one full-circuit stuck-at fault list:
- classic: simple-backtrace PODEM
- atalanta: external Atalanta binary when present
- ai_only: AI-PODEM on every fault
- rescue / tandem: classic up to budget T1, then AI only on a priori
  classic TIMEOUT or BACKTRACK_LIMIT faults
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.atpg.ai_podem import AiPodemConfig, HierarchicalReconvSolver, ModelPairPredictor
from src.atpg.logic_sim_three import reset_gates
from src.atpg.podem import (
    BACKTRACK_LIMIT,
    SUCCESS,
    TIMEOUT,
    get_all_faults,
    get_statistics,
    initialize,
    podem,
    reset_statistics,
    simple_backtrace,
)
from src.eval.metrics import summarize_rows, write_csv, write_json
from src.eval.splits import assert_leakage_free, load_split_config
from src.util.io import parse_bench_file
from src.util.struct import Fault

HARD_CODES = {TIMEOUT, BACKTRACK_LIMIT}


@dataclass
class EvalConfig:
    benches: list[str]
    modes: list[str]
    out_dir: str
    classic_timeout_s: float = 10.0
    ai_timeout_s: float = 5.0
    max_backtracks: int = 5000
    max_faults: int | None = None
    seeds: list[int] = field(default_factory=lambda: [0])
    model_path: str = "checkpoints/reconv_solver_fix_20260511/best_model.pth"
    random_init: bool = False
    device: str = "cpu"
    use_deepgate: bool = False
    enable_rl: bool = False
    multi_path: bool = True
    sat_head: bool = True
    split_config: str | None = None
    atalanta_bin: str | None = None


def _fault_rows(bench: str, max_faults: int | None) -> list[tuple[str, Fault]]:
    circuit, total_gates = parse_bench_file(bench)
    faults = get_all_faults(circuit, total_gates)
    if max_faults is not None:
        faults = faults[: max(0, max_faults)]
    return [(bench, fault) for fault in faults]


def _run_classic(circuit, total_gates: int, fault: Fault, timeout: float, cap: int) -> dict:
    reset_gates(circuit, total_gates)
    reset_statistics()
    started = time.monotonic()
    result = int(
        podem(
            circuit,
            fault,
            total_gates,
            backtrace_func=simple_backtrace,
            timeout=timeout,
            max_backtracks=cap,
        )
    )
    stats = get_statistics()
    return {
        "ok": result == SUCCESS,
        "result_code": result,
        "backtracks": int(stats.get("backtrack_count", 0)),
        "time_s": time.monotonic() - started,
        "aborted": result in HARD_CODES,
    }


def _atalanta_path(explicit: str | None) -> str | None:
    candidate = explicit or os.environ.get("S_IMPLY_ATALANTA") or "bin/atalanta"
    if candidate and Path(candidate).exists() and os.access(candidate, os.X_OK):
        # Wrapper exists even when the real binary is missing; probe --help.
        try:
            probe = subprocess.run(
                [candidate],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        combined = (probe.stdout or "") + (probe.stderr or "")
        if "Atalanta is not built" in combined:
            return None
        return candidate
    which = shutil.which("atalanta")
    return which


def _run_atalanta(binary: str, bench: str, fault: Fault, timeout: float) -> dict:
    started = time.monotonic()
    try:
        proc = subprocess.run(
            [binary, bench],
            check=False,
            capture_output=True,
            text=True,
            timeout=max(timeout, 1.0),
        )
        elapsed = time.monotonic() - started
        text = (proc.stdout or "") + (proc.stderr or "")
        aborted = "abort" in text.lower()
        # Atalanta reports circuit-level ATPG; per-fault detection is not
        # available from a bare invocation. Record abort/runtime only.
        return {
            "ok": False,
            "result_code": BACKTRACK_LIMIT if aborted else TIMEOUT,
            "backtracks": 0,
            "time_s": elapsed,
            "aborted": aborted or proc.returncode != 0,
            "note": (
                "circuit-level Atalanta invocation; "
                "per-fault detect requires fault list support"
            ),
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "result_code": TIMEOUT,
            "backtracks": 0,
            "time_s": time.monotonic() - started,
            "aborted": True,
        }


def _build_ai(circuit, bench: str, config: EvalConfig, seed: int):
    if not config.use_deepgate:
        os.environ.pop("DEEPGATE_PATH", None)
        os.environ.pop("DEEPGATE_ROOT", None)
    ai_cfg = AiPodemConfig(
        model_path=config.model_path,
        device=config.device,
        enable_ai_activation=True,
        enable_ai_propagation=bool(config.multi_path),
        verbose=False,
        no_fallback=False,
        candidate_seed_base=seed,
        max_confidence_retries=3 if config.multi_path else 0,
    )
    predictor = ModelPairPredictor(circuit, bench, ai_cfg)
    if not config.sat_head and getattr(predictor, "model", None) is not None:
        # Keep the head present for shape compatibility, but freeze it at zero
        # so solvability scores cannot affect ranking when the ablation is off.
        for param in predictor.model.solvability_head.parameters():
            param.requires_grad = False
            param.data.zero_()
    solver = HierarchicalReconvSolver(circuit, predictor, circuit_path=bench)
    return predictor, solver


def _run_ai(circuit, total_gates: int, fault: Fault, solver, timeout: float, cap: int) -> dict:
    from src.atpg.ai_podem import ai_podem

    reset_gates(circuit, total_gates)
    reset_statistics()
    started = time.monotonic()
    try:
        ok = bool(
            ai_podem(
                circuit,
                fault,
                total_gates,
                circuit_path=solver.circuit_path or "",
                solver=solver,
                predictor=solver.predictor,
                verbose=False,
                max_backtracks=cap,
            )
        )
        result = SUCCESS if ok else TIMEOUT
    except Exception:
        ok = False
        result = TIMEOUT
    stats = get_statistics()
    elapsed = time.monotonic() - started
    if elapsed > timeout and not ok:
        result = TIMEOUT
    return {
        "ok": ok,
        "result_code": result,
        "backtracks": int(stats.get("backtrack_count", 0)),
        "time_s": elapsed,
        "aborted": (not ok) and (result in HARD_CODES or elapsed >= timeout),
    }


def _row(
    mode: str,
    seed: int,
    bench: str,
    fault: Fault,
    outcome: dict,
    **extra,
) -> dict[str, Any]:
    payload = {
        "mode": mode,
        "seed": seed,
        "bench": bench,
        "gate_id": int(fault.gate_id),
        "fault_val": int(fault.value),
        "ok": bool(outcome.get("ok")),
        "result_code": int(outcome.get("result_code", 0)),
        "time_s": round(float(outcome.get("time_s", 0.0)), 6),
        "backtracks": int(outcome.get("backtracks", 0)),
        "aborted": bool(outcome.get("aborted")),
        "hard_subset": bool(extra.get("hard_subset", False)),
        "classic_ok": extra.get("classic_ok", ""),
        "classic_result_code": extra.get("classic_result_code", ""),
        "ai_attempted": extra.get("ai_attempted", ""),
        "ai_ok": extra.get("ai_ok", ""),
        "rescued": extra.get("rescued", ""),
    }
    return payload


def run_evaluation(config: EvalConfig) -> dict[str, Any]:
    if config.split_config:
        assert_leakage_free(load_split_config(config.split_config))

    if not config.use_deepgate:
        os.environ["DEEPGATE_PATH"] = ""
        os.environ["DEEPGATE_ROOT"] = ""

    model_exists = Path(config.model_path).is_file()
    random_init = bool(config.random_init or not model_exists)

    fault_list: list[tuple[str, Fault]] = []
    for bench in config.benches:
        fault_list.extend(_fault_rows(bench, config.max_faults))

    per_fault: dict[str, list[dict[str, Any]]] = {mode: [] for mode in config.modes}
    summaries: dict[str, Any] = {}

    parsed: dict[str, tuple[Any, int]] = {}

    def circuit_for(bench: str):
        if bench not in parsed:
            circuit, total = parse_bench_file(bench)
            initialize(circuit, total)
            parsed[bench] = (circuit, total)
        return parsed[bench]

    if "classic" in config.modes or "rescue" in config.modes or "tandem" in config.modes:
        classic_rows = []
        for seed in config.seeds:
            for bench, fault in fault_list:
                circuit, total = circuit_for(bench)
                outcome = _run_classic(
                    circuit, total, fault, config.classic_timeout_s, config.max_backtracks
                )
                classic_rows.append(_row("classic", seed, bench, fault, outcome))
        if "classic" in config.modes:
            per_fault["classic"] = classic_rows
            summaries["classic"] = summarize_rows(classic_rows)

    if "ai_only" in config.modes:
        ai_rows = []
        for seed in config.seeds:
            solvers = {}
            for bench, fault in fault_list:
                circuit, total = circuit_for(bench)
                if bench not in solvers:
                    solvers[bench] = _build_ai(circuit, bench, config, seed)
                outcome = _run_ai(
                    circuit,
                    total,
                    fault,
                    solvers[bench][1],
                    config.ai_timeout_s,
                    config.max_backtracks,
                )
                ai_rows.append(_row("ai_only", seed, bench, fault, outcome, ai_attempted=True))
        per_fault["ai_only"] = ai_rows
        summaries["ai_only"] = summarize_rows(ai_rows)

    rescue_modes = [mode for mode in config.modes if mode in {"rescue", "tandem"}]
    if rescue_modes:
        rescue_rows = []
        for seed in config.seeds:
            solvers = {}
            for bench, fault in fault_list:
                circuit, total = circuit_for(bench)
                classic = _run_classic(
                    circuit, total, fault, config.classic_timeout_s, config.max_backtracks
                )
                hard = classic["result_code"] in HARD_CODES
                ai_outcome = {
                    "ok": False,
                    "result_code": classic["result_code"],
                    "backtracks": 0,
                    "time_s": 0.0,
                    "aborted": False,
                }
                if hard:
                    if bench not in solvers:
                        solvers[bench] = _build_ai(circuit, bench, config, seed)
                    ai_outcome = _run_ai(
                        circuit,
                        total,
                        fault,
                        solvers[bench][1],
                        config.ai_timeout_s,
                        config.max_backtracks,
                    )
                rescued = bool(hard and ai_outcome["ok"])
                union_ok = bool(classic["ok"] or rescued)
                outcome = {
                    "ok": union_ok,
                    "result_code": SUCCESS if union_ok else classic["result_code"],
                    "backtracks": classic["backtracks"] + int(ai_outcome.get("backtracks", 0)),
                    "time_s": classic["time_s"] + float(ai_outcome.get("time_s", 0.0)),
                    "aborted": (not union_ok) and (classic["aborted"] or ai_outcome.get("aborted")),
                }
                rescue_rows.append(
                    _row(
                        "rescue",
                        seed,
                        bench,
                        fault,
                        outcome,
                        hard_subset=hard,
                        classic_ok=classic["ok"],
                        classic_result_code=classic["result_code"],
                        ai_attempted=hard,
                        ai_ok=ai_outcome["ok"] if hard else "",
                        rescued=rescued,
                    )
                )
        for mode in rescue_modes:
            per_fault[mode] = rescue_rows
            summaries[mode] = summarize_rows(rescue_rows)

    if "atalanta" in config.modes:
        binary = _atalanta_path(config.atalanta_bin)
        if not binary:
            per_fault["atalanta"] = []
            summaries["atalanta"] = summarize_rows([], available=False)
        else:
            ata_rows = []
            for seed in config.seeds:
                for bench, fault in fault_list:
                    outcome = _run_atalanta(binary, bench, fault, config.classic_timeout_s)
                    ata_rows.append(_row("atalanta", seed, bench, fault, outcome))
            per_fault["atalanta"] = ata_rows
            summaries["atalanta"] = summarize_rows(ata_rows, available=True)

    payload = {
        "random_init": random_init,
        "model_path": config.model_path,
        "model_exists": model_exists,
        "device": config.device,
        "seeds": list(config.seeds),
        "modes": list(config.modes),
        "benches": list(config.benches),
        "fault_count": len(fault_list),
        "classic_timeout_s": config.classic_timeout_s,
        "ai_timeout_s": config.ai_timeout_s,
        "ablation": {
            "use_deepgate": config.use_deepgate,
            "enable_rl": config.enable_rl,
            "multi_path": config.multi_path,
            "sat_head": config.sat_head,
        },
        "summaries": summaries,
        "per_fault": per_fault,
        "config": asdict(config),
    }

    out = Path(config.out_dir)
    write_json(out / "summary.json", {k: v for k, v in payload.items() if k != "per_fault"})
    for mode, rows in per_fault.items():
        write_csv(out / f"{mode}_per_fault.csv", rows)
        write_json(out / f"{mode}_per_fault.json", {"rows": rows})
    return payload
