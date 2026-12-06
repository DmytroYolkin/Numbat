"""CSV, JSON summary, markdown success table (Wilson 95 % CI from numbat_bench, #7) and plots."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]


def _stats():
    try:
        from numbat_bench import stats
    except ImportError:  # bench/ not pip-installed: use the repo copy (pure Python)
        sys.path.insert(0, str(ROOT / "bench"))
        from numbat_bench import stats
    return stats


def write_csv(rows: Sequence[dict], path: Path) -> Path:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return path


def success(rows_for_table: list[tuple[str, int, int]]) -> tuple[list[dict], str]:
    stats = _stats()
    table = stats.success_table([r for r in rows_for_table if r[2] > 0])
    return table, stats.success_table_markdown(table) if table else "(no counted trials)"


def write_summary(out: Path, test: str, requirement: str, rows: Sequence[dict], tables: dict[str, list],
                  extra: dict | None = None) -> Path:
    md = [f"# Fit test {test} ({requirement})", ""]
    summary = {"test": test, "requirement": requirement, "rows": len(rows), "success": {}, **(extra or {})}
    for name, rows_for_table in tables.items():
        table, text = success(rows_for_table)
        summary["success"][name] = table
        md += [f"## {name}", "", text, ""]
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    (out / "summary.md").write_text("\n".join(md))
    return out / "summary.md"


def plot_errors(rows: Sequence[dict], out: Path, *, x: str, y: str, limit: float, title: str,
                label: str = "target") -> Path | None:
    """Bar chart of one error column with the pass limit; skipped (None) without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    pts = [r for r in rows if r.get(y) is not None and r.get("pass", True) is not None]
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(max(4, 0.5 * len(pts) + 2), 3))
    # Red = the row failed (also on the other criterion, e.g. yaw), not only this column's limit.
    ok = [r["pass"] if isinstance(r.get("pass"), bool) else r[y] <= limit for r in pts]
    ax.bar(range(len(pts)), [r[y] for r in pts], color=["#4c78a8" if g else "#e45756" for g in ok])
    ax.axhline(limit, color="black", linestyle="--", linewidth=1, label=f"limit {limit:g}")
    ax.set_xticks(range(len(pts)), [str(r.get(label, i)) for i, r in enumerate(pts, 1)], rotation=45, fontsize=7)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title + "  (red = failed)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = out / f"{y}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
