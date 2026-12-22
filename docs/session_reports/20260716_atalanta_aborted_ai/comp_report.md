# AI-PODEM on Atalanta-Aborted Faults
## Executive summary

The pool contains **19,755 unique faults** that Atalanta marked `aborted` in at least one source run. AI-guided PODEM detects **12,787 of 19,755 attempted faults (64.73%)**. These counts are taken from `ai_per_fault.csv` and `summary.json`. An earlier hand-edited headline of 13,573 detections is not reproducible from those files.

On the **12,787 AI successes**, Atalanta accumulated **1,287,452,787 representative abort backtracks**, while AI-guided PODEM recorded **41 total search backtracks**. Of those successes, **12,778** used zero recorded AI search backtracks.

## Aggregate results

| Metric | Value |
| --- | --- |
| Faults processed | 19,755 / 19,755 |
| AI detected | 12,787 (64.73%) |
| AI failed/timed out | 6,968 (35.27%) |
| Direct AI precheck successes | 157 (0.79%) |
| AI successes with fewer backtracks | 12,787 (100.00%) |
| Zero-backtrack AI successes | 12,778 (99.93% of successes) |
| Atalanta representative backtracks on AI successes | 1,287,452,787 |
| AI search backtracks on AI successes | 41 |
| Backtrack reduction on AI successes | 1,287,452,746 |

```mermaid
pie showData
    title AI outcomes on 19755 total pool faults
    "Detected by AI" : 12787
    "Not detected within budget" : 6968

```

## Per fault breakdown

| Benchmark | Faults | AI detected | AI coverage |
| :--- | ---: | ---: | ---: |
| b14 | 43 | 42 | 97.67% |
| b15 | 649 | 632 | 97.38% |
| b17 | 1718 | 1607 | 93.54% |
| b18 | 1776 | 1310 | 73.76% |
| b19 | 14630 | 8529 | 58.30% |
| b20 | 218 | 214 | 98.17% |
| b21 | 120 | 120 | 100.00% |
| b22 | 312 | 303 | 97.12% |
| c432 | 3 | 0 | 0.00% |
| c6288 | 284 | 28 | 9.86% |
| s13207 | 1 | 1 | 100.00% |
| s38584 | 1 | 1 | 100.00% |
| **Total** | **19755** | **12787** | **64.73%** |

## Backtrack interpretation

The Atalanta number is an abort-bound observation: it establishes that Atalanta reached the configured ceiling without detecting the fault in that run. The AI number is the internal PODEM search backtrack counter for the executed AI-guided path. Therefore, the strongest apples-to-apples claim is conditional: **for faults that AI detected, how much search backtracking did AI require relative to the recorded Atalanta abort effort?** It is not a claim that the two implementations have identical per-backtrack computational cost.

Source files used abort ceiling `100001`. The per-fault CSV preserves minimum and maximum source observations so analyses can be restricted to the dominant cohorts if desired.

## Failure and error profile

| AI error/status text | Count |
| --- | --- |
| AI mode exceeded its 5.000s total budget | 6,966 |
| Result code 3, no timeout text | 2 |

## Reproducibility

* Fault pool: `data/atalanta_hdf/aborted_fault_pool_20260716.json`
* Per-fault results: `docs/session_reports/20260716_atalanta_aborted_ai/ai_per_fault.csv`
* Machine-readable summary: `docs/session_reports/20260716_atalanta_aborted_ai/summary.json`
* Model: `checkpoints/reconv_solver_fix_20260511/best_model.pth`
* AI timeout: **5.0 seconds per fault**
* AI maximum backtracks: **100,000**
* Device setting: `cuda`