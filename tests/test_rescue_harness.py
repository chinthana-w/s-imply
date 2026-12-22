import json
from pathlib import Path

from src.eval.harness import EvalConfig, run_evaluation
from src.eval.splits import assert_leakage_free, load_split_config

C17 = Path("examples/c17.bench")


def _config(tmp_path: Path, **overrides) -> EvalConfig:
    payload = dict(
        benches=[str(C17)],
        modes=["classic", "ai_only", "rescue"],
        out_dir=str(tmp_path / "eval"),
        classic_timeout_s=1.0,
        ai_timeout_s=1.0,
        max_backtracks=200,
        max_faults=6,
        seeds=[0, 1],
        model_path=str(tmp_path / "missing_random.pth"),
        random_init=True,
        device="cpu",
        use_deepgate=False,
        enable_rl=False,
        multi_path=True,
        sat_head=True,
    )
    payload.update(overrides)
    return EvalConfig(**payload)


def test_identical_fault_lists_across_modes(tmp_path: Path):
    result = run_evaluation(_config(tmp_path, seeds=[0]))
    keys = {}
    for mode, rows in result["per_fault"].items():
        keys[mode] = [(row["bench"], row["gate_id"], row["fault_val"]) for row in rows]
    assert keys["classic"] == keys["ai_only"] == keys["rescue"]
    assert len(keys["classic"]) == 6


def test_rescue_uses_a_priori_classic_timeouts_or_aborts(tmp_path: Path):
    result = run_evaluation(_config(tmp_path, seeds=[0], classic_timeout_s=0.0))
    rescue_rows = result["per_fault"]["rescue"]
    hard = [row for row in rescue_rows if row["hard_subset"]]
    easy = [row for row in rescue_rows if not row["hard_subset"]]
    assert hard, "zero classic budget should mark every fault as a priori hard"
    assert all(row["classic_result_code"] in {2, 3} for row in hard)
    assert all(row["ai_attempted"] for row in hard)
    assert all(not row["ai_attempted"] for row in easy)
    summary = result["summaries"]["rescue"]
    assert summary["hard_subset_size"] == len(hard)
    assert "rescue_rate" in summary


def test_atalanta_mode_is_pluggable_when_binary_absent(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("S_IMPLY_ATALANTA", str(tmp_path / "no-atalanta"))
    result = run_evaluation(_config(tmp_path, modes=["atalanta"], seeds=[0]))
    summary = result["summaries"]["atalanta"]
    assert summary["available"] is False
    assert summary["attempted"] == 0
    assert result["per_fault"]["atalanta"] == []


def test_metrics_json_and_csv_are_written(tmp_path: Path):
    config = _config(tmp_path, seeds=[0], modes=["classic"])
    run_evaluation(config)
    out = Path(config.out_dir)
    assert (out / "summary.json").is_file()
    assert (out / "classic_per_fault.csv").is_file()
    payload = json.loads((out / "summary.json").read_text())
    assert payload["random_init"] is True
    assert payload["summaries"]["classic"]["attempted"] == 6


def test_multi_seed_and_ablation_flags_are_recorded(tmp_path: Path):
    result = run_evaluation(
        _config(
            tmp_path,
            modes=["ai_only"],
            seeds=[7, 8],
            multi_path=False,
            sat_head=False,
            enable_rl=False,
            use_deepgate=False,
        )
    )
    assert result["seeds"] == [7, 8]
    assert result["ablation"]["multi_path"] is False
    assert result["ablation"]["sat_head"] is False
    assert result["ablation"]["use_deepgate"] is False
    assert len(result["per_fault"]["ai_only"]) == 12


def test_split_config_rejects_circuit_leakage(tmp_path: Path):
    split = tmp_path / "split.json"
    split.write_text(
        json.dumps({"train_circuits": ["c17", "c432"], "test_circuits": ["c432", "b17"]})
    )
    loaded = load_split_config(split)
    try:
        assert_leakage_free(loaded)
    except ValueError as exc:
        assert "c432" in str(exc)
    else:
        raise AssertionError("expected leakage error")


def test_split_config_accepts_disjoint_circuits(tmp_path: Path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_circuits": ["c17"], "test_circuits": ["b17"]}))
    loaded = load_split_config(split)
    assert_leakage_free(loaded)
    assert loaded["test_circuits"] == ["b17"]
