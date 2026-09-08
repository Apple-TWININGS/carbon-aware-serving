#!/usr/bin/env python3
"""把 Pareto 数据渲染成论文命根子图（真实 gCO2e 轴 + 尽力真实的 quality_loss 轴）。

输入：pareto.py 产出的 CSV（baseline, quality_loss_pct, gco2e_window）。
  - gco2e_window：真实（来自回放）。
  - quality_loss_pct：真实（来自 run_quality_bench）或空（"待测"，未接 H2O）。

输出：PNG 图，横轴 quality_loss%，纵轴 gCO2e 窗口（归一化到 Always-Full）。
  quality_loss 为空（待测）的策略，在图上标在 x 轴"待测"区并如实注记，绝不编造数值。

用法：
  python eval/plot_pareto.py --csv data/results/uk_pareto.csv --out figures/pareto_uk.png
"""
from __future__ import annotations

import argparse
import csv
import os
import sys


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="渲染真实 Pareto 图")
    ap.add_argument("--csv", required=True, help="pareto.py 输出 CSV")
    ap.add_argument("--out", default="figures/pareto.png")
    ap.add_argument("--title", default="CASB Pareto frontier (real data)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    with open(args.csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)

    # 参考 gCO2e = Always-Full（用于归一化百分比）
    full_g = next((float(r["gco2e_window"]) for r in rows if r["baseline"] == "Always-Full"), 0.0)

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = {"Always-Full": "#d62728", "Always-Bridge": "#2ca02c",
              "CASB": "#1f77b4", "Oracle": "#9467bd"}
    markers = {"Always-Full": "o", "Always-Bridge": "s", "CASB": "^", "Oracle": "D"}

    measured, pending = [], []
    for r in rows:
        name = r["baseline"]
        gco2e = float(r["gco2e_window"]) if r["gco2e_window"] else None
        q = float(r["quality_loss_pct"]) if r["quality_loss_pct"] not in ("", None) else None
        # 归一化 gCO2e 到相对 Always-Full 的百分比（越小越绿）
        rel = (gco2e / full_g * 100) if (gco2e is not None and full_g) else None
        if q is None:
            pending.append((name, rel))
        else:
            measured.append((name, q, rel))

    # 已测策略：真实点
    for name, q, rel in measured:
        ax.scatter(q, rel, color=colors.get(name, "#333"), marker=markers.get(name, "o"),
                   s=110, label=f"{name} (measured)")
    # 待测策略：在 x=0 附近标"待测"，避免编造
    for name, rel in pending:
        ax.scatter(0.05, rel, color=colors.get(name, "#888"), marker=markers.get(name, "x"),
                   s=110, alpha=0.6, label=f"{name} (quality TBD)")

    ax.set_xlabel("Semantic quality loss (%) - lower is better")
    ax.set_ylabel("gCO2e window (rel to Always-Full, %) - lower is better")
    ax.set_title(args.title)
    ax.grid(alpha=0.3)
    ax.legend(framealpha=0.8)
    ax.invert_yaxis()  # 让"更好"在右上/左下清晰
    fig.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)

    print(f"[write] {args.out}")
    print("注：gCO2e 轴真实（来自回放）；quality_loss 轴仅已测点真实，待测点标'待测'不编造。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
