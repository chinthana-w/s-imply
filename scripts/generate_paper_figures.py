"""Generate publication figures for docs/paper_draft.tex.

Rescue-rate bars are computed only from checked-in CSV/JSON source files.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"


def _bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def rescue_counts() -> dict:
    classic_csv = (
        ROOT
        / "docs/session_reports/20260706_classic10_timeout_ai_on_timeouts"
        / "ai_on_classic_timeouts_per_fault.csv"
    )
    classic_rows = list(csv.DictReader(classic_csv.open()))
    classic_rescued = sum(_bool(row["ok"]) for row in classic_rows)
    atalanta_csv = (
        ROOT / "docs/session_reports/20260716_atalanta_aborted_ai/ai_per_fault.csv"
    )
    atalanta_rows = list(csv.DictReader(atalanta_csv.open()))
    atalanta_rescued = sum(_bool(row["ai_ok"]) for row in atalanta_rows)
    gate_csv = ROOT / "docs/itc99_gate_report.csv"
    gate_rows = list(csv.DictReader(gate_csv.open()))
    both = [row for row in gate_rows if _bool(row["ok"]) and _bool(row["classic_ok"])]
    return {
        "classic_timeouts": len(classic_rows),
        "classic_rescued": classic_rescued,
        "classic_source": str(classic_csv.relative_to(ROOT)),
        "atalanta_aborted": len(atalanta_rows),
        "atalanta_rescued": atalanta_rescued,
        "atalanta_source": str(atalanta_csv.relative_to(ROOT)),
        "both_solved": len(both),
        "ai_backtracks_both": sum(
            int(float(row["search_backtracks_diagnostic"] or 0)) for row in both
        ),
        "classic_backtracks_both": sum(
            int(float(row["classic_backtracks"] or 0)) for row in both
        ),
        "gate_source": str(gate_csv.relative_to(ROOT)),
    }


def _save(fig, stem: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    boxes = [
        (0.2, 2.4, 1.8, 1.1, "Classic PODEM\nbudget T1"),
        (2.4, 2.4, 1.9, 1.1, "Timeout / abort\nhard-fault subset"),
        (4.7, 2.4, 2.1, 1.1, "LRR path pairs\n+ Multi-Path\nAttention"),
        (7.2, 2.4, 1.5, 1.1, "AI-PODEM\nrescue"),
        (8.9, 2.4, 1.4, 1.1, "Simulator\naccept / reject"),
        (4.7, 0.4, 2.1, 1.1, "Shared path encoder\npath interaction\ncross-attention"),
    ]
    for x, y, w, h, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                facecolor="#eef3f8", edgecolor="#1f3b57", linewidth=1.2,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)
    arrows = [
        ((2.0, 2.95), (2.4, 2.95)),
        ((4.3, 2.95), (4.7, 2.95)),
        ((6.8, 2.95), (7.2, 2.95)),
        ((8.7, 2.95), (8.9, 2.95)),
        ((5.75, 2.4), (5.75, 1.5)),
    ]
    for start, end in arrows:
        ax.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=12, color="#1f3b57"
            )
        )
    ax.set_title("S-Imply rescue flow: classic ATPG first, AI-PODEM on a priori hard faults")
    _save(fig, "architecture_rescue_flow")


def draw_lrr() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    nodes = {
        "stem": (1.5, 3.0),
        "a1": (3.5, 4.5),
        "a2": (5.5, 4.5),
        "b1": (3.5, 1.5),
        "b2": (5.5, 1.5),
        "reconv": (7.6, 3.0),
        "exit": (5.5, 3.0),
    }
    for name, (x, y) in nodes.items():
        color = "#f4d7a1" if name in {"stem", "reconv"} else "#d9e8f5"
        ax.add_patch(Circle((x, y), 0.38, facecolor=color, edgecolor="#1f3b57", lw=1.2))
        ax.text(x, y, name, ha="center", va="center", fontsize=8)
    edges = [
        ("stem", "a1"),
        ("a1", "a2"),
        ("a2", "reconv"),
        ("stem", "b1"),
        ("b1", "b2"),
        ("b2", "reconv"),
        ("a1", "exit"),
    ]
    for src, dst in edges:
        x1, y1 = nodes[src]
        x2, y2 = nodes[dst]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#1f3b57", lw=1.1),
        )
    ax.add_patch(Rectangle((2.9, 0.9), 3.3, 4.2, fill=False, ls="--", ec="#8a4b08", lw=1.2))
    ax.text(4.55, 5.3, "Local reconvergent region", ha="center", fontsize=9, color="#8a4b08")
    ax.text(5.5, 2.45, "exit line", ha="center", fontsize=8, color="#8a4b08")
    ax.set_title("LRR example: stem fanout, two reconvergent paths, one exit line")
    _save(fig, "lrr_example")


def draw_rescue_chart(counts: dict) -> None:
    labels = [
        "Classic 10 s\ntimeouts rescued",
        "Atalanta-aborted\nfaults rescued",
    ]
    rates = [
        100.0 * counts["classic_rescued"] / counts["classic_timeouts"],
        100.0 * counts["atalanta_rescued"] / counts["atalanta_aborted"],
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(labels, rates, color=["#3b6d99", "#c47b2b"])
    ax.set_ylabel("Rescue rate (%)")
    ax.set_ylim(0, 100)
    for bar, rate, num, den in (
        (bars[0], rates[0], counts["classic_rescued"], counts["classic_timeouts"]),
        (bars[1], rates[1], counts["atalanta_rescued"], counts["atalanta_aborted"]),
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 2,
            f"{num}/{den}\n{rate:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Verified rescue rates from session CSV files")
    caption = (
        f"Sources: {counts['classic_source']}; {counts['atalanta_source']}"
    )
    fig.text(0.5, -0.02, caption, ha="center", fontsize=7)
    _save(fig, "rescue_rates")


def main() -> None:
    counts = rescue_counts()
    (FIG / "rescue_rate_sources.json").write_text(json.dumps(counts, indent=2) + "\n")
    draw_architecture()
    draw_lrr()
    draw_rescue_chart(counts)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
