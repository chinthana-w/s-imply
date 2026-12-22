# Development notes

Internal run notes moved out of the README. Paths below are relative to the
repository root, or environment variables. They replace machine-local defaults
that used to be hard-coded.

## Environment

Python 3.10+. The lab used a conda env named `deepgate`:

```bash
conda activate deepgate
```

That env is not required. `requirements.txt` and `requirements-dev.txt` are
enough for CPU training, lint, and tests. Install PyTorch separately so a CPU
machine does not download a CUDA wheel. See the README.

### Environment variables

| Variable | Role |
| --- | --- |
| `DEEPGATE_PATH` or `DEEPGATE_ROOT` | Checkout of [python-deepgate](https://github.com/zshi0616/python-deepgate). Also accepted: `third_party/python-deepgate`. |
| `S_IMPLY_EMBED_DEVICE` | `cpu`, `cuda`, `mps`, or `auto` for DeepGate inference. Default/`auto`: CUDA, then MPS, then CPU. |
| `S_IMPLY_SHARD_DIR` | Default directory for `scripts/patch_shard_anchors.py`. Falls back to `data/processed_reconv`. |
| `CACHE_ROOT` | Root for `scripts/train_test_session.sh` chunks and shards. Default: `.cache/simply_sessions/<run id>` inside the repo. |
| `S_IMPLY_AGENT_CMD` | Shell command the orchestration runner uses for an external coding agent. |
| `S_IMPLY_AGENT` | Agent name for that runner (`codex` by default). |
| `S_IMPLY_ORCHESTRATION_ROOTS` | Extra roots for orchestration tools. |

The lab checkout of DeepGate lived at `/home/local1/vicky/python-deepgate`.
Large generated datasets lived under `/home/local1/cache-cw/`. Set
`DEEPGATE_PATH` and `CACHE_ROOT` (or `S_IMPLY_SHARD_DIR`) to those locations if
you still use that machine. Do not commit them back as defaults.

`src/ml/data/embedding.py` was not in git before this cleanup. A `.gitignore`
rule of `data/` also ignored the package directory `src/ml/data/`. The module
in the tree implements the call sites (`extract_embeddings` returns structural
embeddings, functional embeddings, a gate-id map, and the circuit;
`bench_to_embed` returns the two tensors) and the public DeepGate bench API.
Existing `.full.pt` caches are loaded as-is. If DeepGate is missing, the
extractor prints a line and returns zeros. If you have an older local copy of
`src/ml/data/embedding.py`, compare it with this one before pulling: that path
used to be gitignored, so git did not have your copy.

## Data and training commands

Chunked fault samples, then shards:

```bash
python -m scripts.build_fault_dataset \
    --bench_dirs data/bench/ISCAS85 data/bench/iscas89 \
    --output data/iscas85_89_fault_chunks \
    --max_faults 0 \
    --patterns-per-fault 1 \
    --sim_attempts 50 \
    --unsat-ratio 0.10 \
    --max-samples-per-circuit 0 \
    --seed 42

python -m src.ml.core.dataset preprocess \
    --input data/iscas85_89_fault_chunks \
    --out data/iscas85_89_shards \
    --max_len 50 \
    --shard_size 5000 \
    --dtype float16 \
    --resume
```

Supervised train:

```bash
python -m src.ml.train train \
    --dataset data/datasets/reconv_dataset.pkl \
    --processed-dir data/iscas85_89_shards \
    --output checkpoints/reconv_topology_3val_v1 \
    --epochs 50 \
    --batch-size 3000 \
    --grad-accum 1 \
    --max-paths 256 \
    --shard-cache-size 25 \
    --checkpointing \
    --num-workers 4 \
    --amp --verbose \
    --lambda-logic 1.0 \
    --lambda-supervised-node 2.0 \
    --lambda-solvability 0.5 \
    --ffn-dim 2048 \
    --model-dim 512 \
    --enc-layers 3 \
    --int-layers 3
```

Patch anchor fields on shards that were built before anchor supervision.
In-place unless `--output-dir` is set:

```bash
python scripts/patch_shard_anchors.py \
    --shard-dir data/processed_reconv \
    --prefer-value 1
```

Experience collection shares one loaded model across circuits:

```bash
python -m scripts.collect_experience \
    --bench_dirs data/bench/ISCAS85 data/bench/iscas89 \
    --model checkpoints/unlinked_candidate/best_model.pth \
    --max_faults 50 \
    --exploration 5
```

REINFORCE fine-tune, then the collect/train/benchmark wrapper. On multi-GPU
hosts the wrapper spreads collection across GPUs and caps processes using
available RAM (about 5 GB per process in that script):

```bash
python -m scripts.train_rl \
    --model checkpoints/unlinked_candidate/best_model.pth \
    --output checkpoints/reconv_rl_model.pt \
    --epochs 10 \
    --batch_size 256 \
    --max_paths 200 \
    --amp

python -m scripts.run_rl_pipeline --all \
    --bench_dirs data/bench/ISCAS85 data/bench/iscas89 \
    --max_faults 100 \
    --exploration 5 \
    --epochs 20
```

Loss weights, Gumbel temperature, and the constraint curriculum are documented
in `docs/training_metrics_and_hyperparameters.md` and `docs/project_summary.md`.

## Held-out ITC99 gate

ITC99 was not used for training or validation in the lab protocol. The
deterministic 10% gate subset is built once:

```bash
python -m scripts.select_itc99_gate_faults \
    --bench data/bench/ITC99/b17.bench \
    --output data/bench/ITC99/b17_gate_10pct_faults.json \
    --fraction 0.10 \
    --seed 20260504
```

Benchmark a checkpoint against that list:

```bash
python -m scripts.benchmark_itc99_gate \
    --model checkpoints/reconv_topology_3val_v1/best_model.pth \
    --fault-list data/bench/ITC99/b17_gate_10pct_faults.json \
    --out docs/itc99_gate_report.json \
    --csv-out docs/itc99_gate_per_fault.csv \
    --manifest-out docs/itc99_gate_run_manifest.json \
    --candidate-count 8 \
    --ai-attempts 2 \
    --max-backtracks 5000 \
    --coverage-target 0.8 \
    --compare-classic \
    --backtrack-target
```

The promotion target used in the lab was 80% AI/system-mode coverage over the
faults classic PODEM covers. Example from the old notes: if classic detects
7,000 of 10,000 faults, AI/system mode must detect 5,600. Faults with no
reconvergent pair stay on the standard PODEM path inside AI mode. That path is
part of the design, not a fallback retry.

`--limit-faults` is a smoke test of the benchmark driver. It is not evidence
about the full 6,445-fault 10% gate.

Strict no-fallback runs are narrower. In that mode `ai_podem()` does not retry
clean PODEM, the model does not add internal fallback candidates, strict hint
backtrace raises when hints cannot finish a primary-input path, and a failed
propagation backtrace returns `UNTESTABLE`. Some gate benchmarks also set
`max_backtracks=0`, so a pass means the hint path solved the fault with no
classic backtracking. Until a full 6,445-fault artifact says otherwise, treat
no-fallback coverage as limited to faults classic PODEM solves with zero
backtracks. The 2026-03-31 ISCAS85 table in `docs/benchmark_report.md` matches
that reading (71 / 20,804).

As of the 2026-05-12 notes that used to sit in the README, no new training run,
checkpoint-compatibility improvement, ITC99 gate benchmark, or model-quality
promotion had been produced. The recorded check then was
`conda run -n deepgate python -m pytest tests/ -x -q` with 57 tests. The suite
has grown since; CI runs `python -m pytest tests/ -q` on CPU.

## Train/test session wrapper

`scripts/train_test_session.sh` builds ISCAS85/89 data, trains, and writes ITC99
gate artifacts under `docs/session_reports/$RUN_ID/`. It checks free disk and
RAM before each stage.

```bash
CACHE_ROOT="$PWD/.cache/simply_sessions/manual" \
COVERAGE_TARGET=0.8 COMPARE_CLASSIC=1 AI_ATTEMPTS=2 \
bash scripts/train_test_session.sh
```

`COMPARE_CLASSIC=1` is required for the coverage target, because the
denominator is the number of faults classic PODEM covers. `STAGES=...` resumes
selected stages. `FULL=1` switches the fault and epoch defaults from the short
run to the long one. Override `CACHE_ROOT` if the repo disk is small. The old
default was `/home/local1/cache-cw/simply_sessions/<run id>`.

## Atalanta

```bash
./scripts/setup_atalanta.sh
./bin/atalanta examples/c17.bench
```

The script clones `https://github.com/hsluoyz/Atalanta.git` at commit
`a8e07fe4af80c55b0d4ca77e382731b03ad731dc` into `tools/atalanta/` (gitignored)
and builds it. The wrapper exports `ATALANTA_MAN` so the binary can find its
manual.

## Orchestration

`src/orchestration/` is a local multi-agent runner. It is not part of the ATPG
model. Agent commands are whatever `S_IMPLY_AGENT_CMD` contains, for example:

```bash
export S_IMPLY_AGENT_CMD="codex exec --cd . --sandbox workspace-write -"
python -m src.orchestration.cli launch <run_id>
```

See `docs/multi_agent_orchestration.md`.

## Reports that disagree

Prefer the JSON summary next to a session when a markdown file in the same
folder prints different totals. Known cases:

- `docs/session_reports/20260716_atalanta_aborted_ai/summary.json` records
  12,787 / 19,755 AI detections. `comp_report.md` now matches that JSON.
- `docs/session_reports/20260706_classic10_timeout_ai_on_timeouts/` CSV/JSON
  record 149 / 2,544 AI rescues. The older markdown headline of 649 is not
  used.
- `docs/session_reports/20260713_itc99_all_tandem/summary.json` matches
  `detailed_report.md` (9,669 / 10,000 tandem union, 5 s / 5 s).
  `docs/tandem_coverage_report.md` describes a different budget (20 s / 10 s)
  and a different union (89.57%). It is not that JSON.

Session manifests such as
`docs/session_reports/20260713_itc99_all_tandem/manifest.json`,
`docs/itc99_gate_report.json`, and `baseline_itc99.json` still contain the
absolute Python path and working directory of the machine that launched them.
Those strings are the recorded command, not configuration the code reads.

## Lint

Ruff is configured in `ruff.toml` (line length 100, target Python 3.10, rules
`E`, `F`, `I`).

```bash
ruff check .
ruff format .
```
