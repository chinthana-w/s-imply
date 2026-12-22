# Discrepancy reconciliation

Raw JSON/CSV files were not edited. Markdown and the paper draft were corrected
to match those sources.

## (a) ITC99 tandem classic 10 s vs classic 5 s coverage inversion

Sources:

- `docs/session_reports/20260713_itc99_all_tandem/summary.json`
- `docs/session_reports/20260713_itc99_all_tandem/classic10_per_fault.csv`
- `docs/session_reports/20260713_itc99_all_tandem/classic5_ai5_tandem_per_fault.csv`

Recorded coverages on the same 10,000-fault pool:

| Column | Solved | Coverage |
| --- | ---: | ---: |
| Classic baseline, 10 s | 1,933 | 19.33% |
| Classic equal-budget, 5 s | 9,669 | 96.69% |

A longer classic budget cannot honestly lose 77 coverage points. The CSV
result codes show the 10 s column is not a timeout story: 5,914 of 10,000
baseline faults returned `UNTESTABLE` (code 0), and every baseline success had
zero backtracks.

Root cause: `parse_bench_file` rebuilt each gate object after earlier
consumers had already appended fanout edges. When a consumer was listed before
its producer, those fanout edges were discarded. Kahn topological order then
omitted reachable gates, single-pass simulation left them at X, and PODEM
returned `UNTESTABLE` on detectable faults.

Reproduction on a numeric conversion of the public ITC99 `b01_C` netlist
(94 collapsed stuck-at faults, matching the tandem pool size for `b01`):

- Historical classic-10 s CSV: 68/94, fault-by-fault agreement with the
  unrepaired parser.
- After the parser rebuilds fanouts from fanins: 94/94.

The tandem phase constructed `HierarchicalReconvSolver` before the 5 s classic
pass. That constructor calls `_populate_fanouts()`, which restores the missing
edges. The 5 s "classic" column is therefore classic PODEM on a repaired
graph, not a shorter-budget rerun of the 10 s baseline.

The 19.33% / 96.69% pair is not a valid equal-budget comparison and is not
used as a paper result.

## (b) Atalanta-aborted `comp_report.md` vs `summary.json`

Sources:

- `docs/session_reports/20260716_atalanta_aborted_ai/ai_per_fault.csv`
- `docs/session_reports/20260716_atalanta_aborted_ai/summary.json`

CSV recount: 12,787 / 19,755 detections (64.73%). Result codes: 12,787
success, 6,966 timeout, 2 other. `summary.json` matches the CSV.

`comp_report.md` printed 13,573 / 19,755 (68.71%). That integer is not
present as a detection count in the CSV or JSON. The same markdown file's
per-circuit table sums to 13,473, not 13,573. The quoted Atalanta backtrack
total 1,357,313,573 equals `13573 * 100001`, so the headline detections and
the backtrack product were written together and are not recoverable from the
retained per-fault outcomes.

Use 12,787 / 19,755.

## (c) Paper / analysis AI wall times vs `docs/itc99_gate_report.csv`

Sources:

- `docs/itc99_gate_report.csv` (546 rows, fault indices 5,899-6,444)
- `docs/itc99_gate_report.json`

CSV/JSON:

| Metric | AI-PODEM | Classic PODEM |
| --- | ---: | ---: |
| Detected | 444 / 546 | 457 / 546 |
| Mean time, success | 4.12 s | 1.21 s |
| Mean time, failure | 40.39 s | 30.03 s |
| Total wall time | 5,950.13 s | 3,227.52 s |
| Backtracks on both-solved (n=442) | 619 | 1,208 |

JSON records `ai_timeout=5.0` and `classic_timeout=30.0`, `total_time_s=5950.13`,
`classic_time_s=3227.52`.

`docs/ai_podem_results_analysis.md` and the previous paper table copied
0.97 s / 8.76 s / 1,322 s. Those three AI times do not appear in the CSV or
JSON. Coverage and both-solved backtrack counts in the analysis note do match
the CSV. The paper now quotes the CSV/JSON times.

## Additional source mismatch: classic-timeout rescue rate

`docs/session_reports/20260706_classic10_timeout_ai_on_timeouts/detailed_ai_on_classic_timeouts_report.md`
stated 649 / 2,544 (25.51%). The per-fault CSV and `merged_summary.json`
record 149 / 2,544 (5.86%), combined coverage 7,597 / 10,000. The markdown
report was corrected to the CSV/JSON counts.
