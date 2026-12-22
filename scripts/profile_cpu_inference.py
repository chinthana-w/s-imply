"""CPU end-to-end AI-PODEM inference profile.

If no trained checkpoint is supplied, a default-size random-init model is
written and every timing is labeled RANDOM-INIT.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

import torch

from src.atpg.ai_podem import AiPodemConfig, HierarchicalReconvSolver, ModelPairPredictor, ai_podem
from src.atpg.podem import get_all_faults, initialize
from src.ml.core.model import MultiPathTransformer
from src.util.io import parse_bench_file


def _rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes.
    return usage / 1024.0


def _save_random_checkpoint(path: Path) -> None:
    model = MultiPathTransformer(
        input_dim=132,
        model_dim=512,
        nhead=4,
        num_encoder_layers=3,
        num_interaction_layers=3,
        dim_feedforward=512,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "input_dim": 132,
                "model_dim": 512,
                "nhead": 4,
                "num_encoder_layers": 3,
                "num_interaction_layers": 3,
                "dim_feedforward": 512,
            },
            "random_init": True,
        },
        path,
    )


def _time_forward(model: MultiPathTransformer, repeats: int = 20) -> float:
    batch = 1
    paths = 2
    length = 16
    feats = torch.zeros(batch, paths, length, 132)
    mask = torch.ones(batch, paths, length, dtype=torch.bool)
    types = torch.zeros(batch, paths, length, dtype=torch.long)
    if hasattr(model, "eval"):
        model.eval()
    with torch.no_grad():
        for _ in range(3):
            model(feats, mask, types)
        started = time.perf_counter()
        for _ in range(repeats):
            model(feats, mask, types)
        elapsed = time.perf_counter() - started
    return (elapsed / repeats) * 1000.0


def _profile_circuit(bench: str, model_path: str, max_faults: int, threads: int) -> dict:
    torch.set_num_threads(threads)
    circuit, total = parse_bench_file(bench)
    initialize(circuit, total)
    all_faults = get_all_faults(circuit, total)
    faults = all_faults[:max_faults]
    config = AiPodemConfig(model_path=model_path, device="cpu", verbose=False)
    rss_before = _rss_mb()
    started = time.perf_counter()
    predictor = ModelPairPredictor(circuit, bench, config)
    solver = HierarchicalReconvSolver(circuit, predictor, circuit_path=bench)
    setup_s = time.perf_counter() - started
    forward_ms = _time_forward(predictor.model)

    feature_ms = []
    pair_counts = []
    e2e_ms = []
    detected = 0
    timed_faults = list(faults)
    # Prefer faults whose fan-in actually contains a reconvergent pair so the
    # model forward path is exercised rather than the classic fallback.
    if len(timed_faults) < max_faults or all(
        not solver._collect_and_sort_pairs(int(f.gate_id)) for f in timed_faults
    ):
        timed_faults = []
        for fault in all_faults:
            if solver._collect_and_sort_pairs(int(fault.gate_id)):
                timed_faults.append(fault)
            if len(timed_faults) >= max_faults:
                break
        if not timed_faults:
            timed_faults = list(faults)
    for fault in timed_faults:
        t0 = time.perf_counter()
        pairs = solver._collect_and_sort_pairs(int(fault.gate_id))
        if pairs:
            predictor.predict(pairs[0], {}, seed=0)
        feature_ms.append((time.perf_counter() - t0) * 1000.0)
        pair_counts.append(len(pairs))

        t1 = time.perf_counter()
        ok = ai_podem(
            circuit,
            fault,
            total,
            model_path=model_path,
            circuit_path=bench,
            predictor=predictor,
            solver=solver,
            verbose=False,
        )
        e2e_ms.append((time.perf_counter() - t1) * 1000.0)
        detected += int(bool(ok))

    mean_e2e = sum(e2e_ms) / max(1, len(e2e_ms))
    mean_feat = sum(feature_ms) / max(1, len(feature_ms))
    faults_per_hour = 3600.0 / (mean_e2e / 1000.0) if mean_e2e else 0.0
    return {
        "bench": bench,
        "gates": total,
        "faults_timed": len(timed_faults),
        "detected": detected,
        "setup_s": round(setup_s, 4),
        "forward_ms": round(forward_ms, 3),
        "feature_predict_ms_mean": round(mean_feat, 3),
        "mean_reconv_pairs": round(sum(pair_counts) / max(1, len(pair_counts)), 2),
        "e2e_ms_mean": round(mean_e2e, 3),
        "forward_share_pct": (
            round(min(100.0, 100.0 * forward_ms / mean_e2e), 2) if mean_e2e else 0.0
        ),
        "overhead_share_pct": round(max(0.0, 100.0 - (100.0 * forward_ms / mean_e2e)), 2)
        if mean_e2e
        else 0.0,
        "faults_per_hour": round(faults_per_hour, 1),
        "peak_rss_mb": round(max(rss_before, _rss_mb()), 1),
        "threads": threads,
    }


def _maybe_quantize(model: MultiPathTransformer) -> MultiPathTransformer:
    quantized = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    return quantized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="append", required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--max-faults", type=int, default=8)
    parser.add_argument("--out", default="docs/cpu_inference_profile.json")
    parser.add_argument("--optimize", action="store_true")
    args = parser.parse_args()

    random_init = False
    model_path = args.model
    if not model_path or not Path(model_path).is_file():
        model_path = "checkpoints/random_init_cpu_profile/best_model.pth"
        _save_random_checkpoint(Path(model_path))
        random_init = True

    os.environ["DEEPGATE_PATH"] = ""
    os.environ["DEEPGATE_ROOT"] = ""

    results = {
        "host": os.uname().nodename,
        "device": "cpu",
        "random_init": random_init,
        "label": "RANDOM-INIT" if random_init else "CHECKPOINT",
        "model_path": model_path,
        "model": {
            "model_dim": 512,
            "encoder_layers": 3,
            "interaction_layers": 3,
            "heads": 4,
        },
        "circuits": [],
        "optimizations": [],
    }

    for bench in args.bench:
        results["circuits"].append(
            _profile_circuit(bench, model_path, args.max_faults, threads=torch.get_num_threads())
        )

    if args.optimize:
        model = MultiPathTransformer(
            input_dim=132,
            model_dim=512,
            nhead=4,
            num_encoder_layers=3,
            num_interaction_layers=3,
            dim_feedforward=512,
        )
        baseline = _time_forward(model)
        thread_rows = []
        for threads in (1, 2, 4):
            torch.set_num_threads(threads)
            thread_rows.append({"threads": threads, "forward_ms": round(_time_forward(model), 3)})
        torch.set_num_threads(4)
        quant_ms = None
        quant_error = None
        try:
            qmodel = _maybe_quantize(model)
            quant_ms = round(_time_forward(qmodel), 3)
        except Exception as exc:  # noqa: BLE001
            quant_error = (
                "int8 dynamic quantization of Linear layers is incompatible with "
                f"MultiPathTransformer nested-tensor encoder forward: {exc}"
            )
        # Region batching: two independent dummy regions vs sequential.
        feats = torch.zeros(1, 2, 16, 132)
        mask = torch.ones(1, 2, 16, dtype=torch.bool)
        types = torch.zeros(1, 2, 16, dtype=torch.long)
        model.eval()
        with torch.no_grad():
            t0 = time.perf_counter()
            for _ in range(10):
                model(feats, mask, types)
                model(feats, mask, types)
            sequential_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
            batched = torch.cat([feats, feats], dim=0)
            bmask = torch.cat([mask, mask], dim=0)
            btypes = torch.cat([types, types], dim=0)
            t1 = time.perf_counter()
            for _ in range(10):
                model(batched, bmask, btypes)
            batched_ms = (time.perf_counter() - t1) * 1000.0 / 10.0
        results["optimizations"] = {
            "baseline_forward_ms": round(baseline, 3),
            "threads": thread_rows,
            "int8_dynamic_linear_ms": quant_ms,
            "int8_error": quant_error,
            "two_region_sequential_ms": round(sequential_ms, 3),
            "two_region_batched_ms": round(batched_ms, 3),
        }

    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
