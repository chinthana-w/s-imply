# S-Imply

S-Imply predicts back-implication assignments on reconvergent fanout in gate-level
netlists. A multi-path transformer reads the paths that leave a fanout stem and
meet again, and proposes a consistent 0/1 labeling of those nodes. Classic PODEM
still activates the fault, simulates the netlist, and accepts or rejects the
pattern. The model is a justification heuristic inside ATPG, not a replacement
for the search.

## Motivation

ATPG (automatic test pattern generation) searches for input vectors that make a
stuck-at fault visible at a circuit output. PODEM does that by picking an
objective, backtracing it to a primary input, assigning a value, and simulating.
The expensive cases are reconvergent fanout: one stem splits into several
branches that join again. A value that looks legal on one branch can contradict
another, and the solver only finds out after backtracking. S-Imply treats those
local reconvergent regions as a structure the model can score before PODEM
spends that search.

## Approach

The circuit is a `.bench` netlist. Logic uses five values: `0`, `1`, `X`, `D`
(good 1 / faulty 0), and `D-bar` (good 0 / faulty 1), defined in
`src/util/struct.py`.

Reconvergent regions follow the local reconvergent region (LRR) and exit-line
ideas from Maamari and Rajski. `src/atpg/reconv_podem.py` finds stem/rejoin path
pairs. `HierarchicalReconvSolver` (`src/atpg/recursive_reconv_solver.py`) walks
those pairs from short to long and asks a predictor for node values.
`AIBacktracer` (`src/atpg/ai_podem.py`) plugs that predictor into PODEM's
backtrace. If a region has no reconvergent pair, backtrace stays the classic
SCOAP heuristic.

`MultiPathTransformer` (`src/ml/core/model.py`) takes a batch of path sets shaped
`[batch, paths, length, features]`:

1. Each node vector is concatenated with a learned gate-type embedding and
   projected to the model dimension.
2. A shared transformer encoder runs on each path alone.
3. A second transformer mixes the paths using one summary token per path.
4. Cross-attention lets every node read those path summaries.
5. A per-node head emits 0/1 logits. A second head emits SAT/UNSAT logits for
   the whole region.

Training (`src/ml/train.py`, loss in `src/ml/core/loss.py`) uses Gumbel-Softmax
so a discrete assignment still has a gradient. The loss penalizes gate-truth-table
violations, disagreement at the reconvergence node, and (on solvable samples)
error against anchor labels. Node features are 128-d structural embeddings from
DeepGate when that library is configured; otherwise they are zeros. See
`src/ml/data/embedding.py`.

An optional offline REINFORCE pass (`scripts/collect_experience.py`,
`scripts/train_rl.py`) fine-tunes the same model on AI-PODEM episodes.

```mermaid
flowchart LR
    A[".bench netlist"] --> B["PODEM objective"]
    B --> C["Reconvergent path pairs"]
    C --> D["Multi-path transformer"]
    D --> E["Suggested node values"]
    E --> B
    B --> F["Logic simulation"]
    F --> G["Detect, backtrack, or stop"]
```

Longer design notes: `docs/architecture_summary.md` and `docs/project_summary.md`.

## Repository layout

| Path | What it is |
| --- | --- |
| `src/atpg/` | PODEM, 5-valued simulation, SCOAP, reconvergence analysis, AI backtrace |
| `src/ml/core/` | Transformer, loss, sharded dataset |
| `src/ml/data/embedding.py` | DeepGate embeddings, with a zero-vector fallback |
| `src/ml/train.py` | Supervised training |
| `src/ml/evaluate.py` | Checkpoint evaluation on a dataset |
| `scripts/` | Dataset build, RL, and benchmark drivers |
| `examples/c17.bench` | ISCAS85 c17, small enough to parse immediately |
| `tests/` | Unit tests. CPU, no checkpoint, no full benchmark suite |
| `docs/` | Design notes, session reports, and an unpublished draft |
| `docs/DEVELOPMENT.md` | Lab-oriented run notes that used to live in this README |

`data/` (benchmarks and generated shards) and `checkpoints/` are gitignored.
Session reports under `docs/session_reports/` are checked in. The weights those
reports used are not.

## Setup

Python 3.10 or newer. A virtual environment is enough. The lab conda env named
`deepgate` is optional; see `docs/DEVELOPMENT.md`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

For a GPU build, install the matching PyTorch wheel from
[pytorch.org](https://pytorch.org/get-started/locally/) before the requirements
file. `requirements.txt` lists numpy, pandas, tqdm, and psutil.
`requirements-dev.txt` adds pytest and ruff. `gymnasium` is imported only by
`src/ml/rl/env.py` and is not required for training, tests, or PODEM.

DeepGate is optional. Without it, embedding extraction returns zeros and the
model still runs:

```bash
git clone https://github.com/zshi0616/python-deepgate.git third_party/python-deepgate
export DEEPGATE_PATH="$PWD/third_party/python-deepgate"
```

`DEEPGATE_ROOT` is accepted as an alias. `S_IMPLY_EMBED_DEVICE` overrides the
inference device (`cpu`, `cuda`, `mps`, or `auto`). When unset or `auto`,
S-Imply prefers CUDA, then Apple Metal (MPS), then CPU. Embeddings are cached
beside each circuit in `.deepgate_cache/<name>.full.pt`. Training and AI-PODEM
use the same preference order. Pass `--device cpu|cuda|mps|auto` where a script
exposes that flag.

Atalanta, a separate combinational ATPG binary used by some benchmark scripts,
is not vendored. `scripts/setup_atalanta.sh` clones and builds a pinned
revision into `tools/atalanta/`, and `bin/atalanta` runs that binary.

## Data

`examples/c17.bench` is the public ISCAS85 c17 netlist. The same file is at
`data/bench/ISCAS85/c17.bench`, which is the path the tests use. Other files
under `data/` stay gitignored. Parse the example with no download:

```bash
python -c "from src.util.io import parse_bench_file; c, n = parse_bench_file('examples/c17.bench'); print(n, 'max id')"
```

Full ISCAS85, ISCAS89, and ITC99 suites are not in this repository. Place
`.bench` files in:

| Suite | Directory |
| --- | --- |
| ISCAS85 | `data/bench/ISCAS85/` |
| ISCAS89 | `data/bench/iscas89/` |
| ITC99 | `data/bench/ITC99/` |

`python -m scripts.download_benchmarks` fetches public ISCAS85/ISCAS89
`.bench` files from the Apache-2.0 ISPRAS mirror and ITC99 combinational
`_C` benches from the EUPL-1.2 I99T release, then writes numeric netlists
under `data/bench/`. Checksums are recorded in `docs/benchmark_checksums.json`.
The files themselves stay gitignored except `c17.bench`.
Generated datasets and checkpoints stay on local disk. `checkpoints/` is
gitignored, and so is `data/` except the c17 netlist above.

## Training and evaluation

Commands below use paths inside the repo. Point `--dataset`, `--processed-dir`,
and `--output` at any local directory you have space for. Nothing here downloads
a trained checkpoint.

Build fault-driven samples from benches you have downloaded, then pack them into
shards. Sample count grows with faults, patterns, and path pairs, so start with
a small `--max_faults`.

```bash
python -m scripts.build_fault_dataset \
    --bench_dirs data/bench/ISCAS85 data/bench/iscas89 \
    --output data/iscas85_89_fault_chunks \
    --max_faults 20 \
    --patterns-per-fault 1 \
    --sim_attempts 50 \
    --unsat-ratio 0.10 \
    --seed 42

python -m src.ml.core.dataset preprocess \
    --input data/iscas85_89_fault_chunks \
    --out data/iscas85_89_shards \
    --max_len 50 \
    --shard_size 5000 \
    --dtype float16
```

Supervised training. `--dataset` defaults to `data/datasets/reconv_dataset.pkl`
when you pass `--processed-dir`.

```bash
python -m src.ml.train train \
    --dataset data/datasets/reconv_dataset.pkl \
    --processed-dir data/iscas85_89_shards \
    --output checkpoints/reconv_run \
    --epochs 50 \
    --batch-size 3000 \
    --max-paths 256 \
    --num-workers 4 \
    --amp \
    --checkpointing
```

Evaluate a checkpoint on a dataset file. `--cpu` forces CPU:

```bash
python -m src.ml.evaluate \
    --checkpoint checkpoints/reconv_run/best_model.pth \
    --dataset data/datasets/reconv_dataset.pkl \
    --cpu
```

Compare classic PODEM and AI-PODEM on one fault. If the checkpoint path does
not exist, AI-PODEM keeps running with randomly initialized weights, which is
only useful as a smoke test:

```bash
python -m scripts.benchmark_podem \
    --bench examples/c17.bench \
    --model checkpoints/reconv_run/best_model.pth \
    --gate 10 --sa 1 --repeats 1
```

Trace one fault:

```bash
python -m scripts.debug_ai_podem_execution \
    examples/c17.bench "10-1" \
    --model checkpoints/reconv_run/best_model.pth
```

RL collection and fine-tuning need benches plus a supervised checkpoint. The
orchestrator is `python -m scripts.run_rl_pipeline --help`.

Unit tests do not need a GPU, a checkpoint, or the benchmark suites:

```bash
ruff check .
python -m pytest tests/ -q
```

GitHub Actions runs that same pair on CPU (`.github/workflows/ci.yml`).

## Results

These figures are copied from files in the repo. Checkpoints are not included,
so this is a record of past runs, not a result you can regenerate from a clone
alone. Where a markdown writeup and a JSON summary disagree, the JSON is the
one to quote.

**ITC99 tandem, 10,000 faults.** Source:
`docs/session_reports/20260713_itc99_all_tandem/summary.json`
(the same totals are in `detailed_report.md` in that directory).
Classic baseline budget 10 s; tandem classic 5 s and AI 5 s.

| Configuration | Solved | Coverage |
| --- | ---: | ---: |
| Classic baseline (10 s) | 1,933 | 19.33% |
| Classic equal-budget (5 s) | 9,669 | 96.69% |
| AI equal-budget (5 s) | 9,527 | 95.27% |
| Tandem union | 9,669 | 96.69% |

AI-only solves in that file: 0. The 10 s classic column is far below the 5 s
classic column in the same summary. That inversion is a parser fanout bug,
documented in `docs/discrepancy_reconciliation.md`. It is not a budget
comparison.

**ITC99 reconvergent pool, 10,000 faults.** Source:
`docs/session_reports/20260629_itc99_reconv_pool_10000/merged_summary.json`.
AI detected 5,251 faults (52.51%) with a 5 s timeout and a 5,000-backtrack cap.
Classic comparison was off for that run. 4,177 of the detections were
activation prechecks.

**Atalanta-aborted pool, 19,755 faults.** Source:
`docs/session_reports/20260716_atalanta_aborted_ai/summary.json`.
AI solved 12,787 (coverage 0.647) at a 5 s timeout.
`comp_report.md` now matches that JSON.

**Classic 10 s timeout rescue, 2,544 faults.** Source:
`docs/session_reports/20260706_classic10_timeout_ai_on_timeouts/ai_on_classic_timeouts_per_fault.csv`.
AI solved 149 / 2,544 (5.86%). The older markdown headline of 649 / 25.51%
does not match the CSV.

**ISCAS85, no-fallback AI-PODEM.** Source: `docs/benchmark_report.md`
(dated 2026-03-31). 71 of 20,804 reconvergent faults detected (0.3%). That
note says the successes were faults classic PODEM also solves with zero
backtracks.

**Partial ITC99 b17 10% gate.** Source: `docs/ai_podem_results_analysis.md`.
On the finished 546-fault slice (indices 5,899–6,444 of a 6,445-fault list),
AI detected 444 (81.3%) and classic PODEM detected 457 (83.7%). The file says
the full list did not finish.

**Checkpoint spot check, 1% ITC99 gate, CPU.** Source:
`docs/checkpoint_compatibility_summary.md` (2026-05-04).
`supervised_v4` 16.30%, `supervised_v5` 17.70%, `unlinked_candidate` 18.17%.

`docs/tandem_coverage_report.md` is a separate writeup (20 s / 10 s budgets,
89.57% tandem union). Those numbers are not the 2026-07-13 JSON above.

Other lab notes, including how the held-out ITC99 gate was defined, are in
`docs/DEVELOPMENT.md`.
