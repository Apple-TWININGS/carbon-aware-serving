#!/usr/bin/env python3
"""绘制「稀疏度 vs 质量」的 Pareto 前沿图（双子图），展示稀疏注意力的质量塌陷。

数据来源（真检测量）：
  A. DSA-DiT 稀疏↔保真 sweep（A800 实测）：(block, window, cos, FLOPs省%)。
  B. LLM 质量塌陷点：Qwen2-7B 上 DSA-bridge PPL 从 11.28 崩到 141,978（window 16-128）。
"""
from __future__ import annotations

import os
import sys

# DSA-DiT sweep (A800 实测): (block, window, cos, flops_save_pct)
DSWEEP = [
    (16, 1, 0.2080, 95.4), (16, 2, 0.2694, 92.3), (16, 4, 0.3608, 86.4),
    (16, 8, 0.4868, 75.2), (16, 16, 0.6527, 55.1), (16, 32, 0.8516, 24.2),
    (32, 1, 0.2950, 90.8), (32, 2, 0.3790, 85.0), (32, 4, 0.5001, 73.8),
    (32, 8, 0.6611, 53.9), (32, 16, 0.8564, 23.4), (32, 32, 1.0000, 0.0),
    (64, 1, 0.4157, 82.0), (64, 2, 0.5252, 71.1), (64, 4, 0.6774, 51.6),
    (64, 8, 0.8654, 21.9), (64, 16, 1.0000, 0.0), (64, 32, 1.0000, 0.0),
]

LLM_FULL_PPL = 11.28
LLM_COLLAPSE_PPL = 141978
LLM_SPARSITY = 73.8  # window=32 时 DSA 的 FLOPs 省%


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(os.path.dirname(here), "figures", "ppl_frontier.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # --- 左图: DiT cos（保真度 0-1） vs 稀疏度 ---
    ax = axes[0]
    colors = {"16": "#1f77b4", "32": "#2ca02c", "64": "#d62728"}
    for block in sorted({b for b, _, _, _ in DSWEEP}):
        pts = [(c, f) for b, _, c, f in DSWEEP if b == block]
        ax.scatter([f for _, f in pts], [c for _, c in pts], s=120, alpha=0.9,
                   color=colors[str(block)], edgecolors="k", linewidths=0.5,
                   label=f"DiT block={block}")
        # 连成曲线，看清"陡峭下降"趋势
        order = sorted(pts, key=lambda p: -p[1])  # 按 flops 降序
        ax.plot([f for _, f in order], [c for _, c in order], color=colors[str(block)],
                alpha=0.4, linewidth=1.5)
    ax.set_xlabel("Sparsity (FLOPs saved %)")
    ax.set_ylabel("Fidelity — cos(DSA, dense)")
    ax.set_title("(a) DiT: power savings vs semantic fidelity")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(framealpha=0.8, fontsize=8)
    # 标注"陡峭下降"区
    ax.annotate("fidelity drops fast\nas we save more FLOPs",
                xy=(80, 0.35), xytext=(40, 0.15), fontsize=8, color="#555",
                arrowprops=dict(arrowstyle="->", color="#555"))

    # --- 右图: LLM PPL vs 稀疏度（log 轴）---
    ax = axes[1]
    ax.scatter([0], [LLM_FULL_PPL], s=140, color="#1f77b4", marker="o",
               label="full (PPL 11.28)")
    ax.scatter([LLM_SPARSITY], [LLM_COLLAPSE_PPL], s=220, color="#d62728", marker="X",
               label="sparse bridge (PPL 141,978)")
    ax.plot([0, LLM_SPARSITY], [LLM_FULL_PPL, LLM_COLLAPSE_PPL], "--", color="#d62728", alpha=0.6)
    ax.set_xlabel("Sparsity (FLOPs saved %, window=32)")
    ax.set_ylabel("LLM PPL (log scale)")
    ax.set_title("(b) LLM: semantic collapse at the sparse frontier")
    ax.set_yscale("log")
    ax.set_xlim(-5, LLM_SPARSITY + 15)
    ax.grid(alpha=0.3, which="both")
    ax.legend(framealpha=0.8, fontsize=8)
    ax.annotate("PPL collapses -> 141,978\n(semantic modeling breaks)",
                xy=(LLM_SPARSITY, LLM_COLLAPSE_PPL), xytext=(15, 900),
                fontsize=8, color="#d62728", arrowprops=dict(arrowstyle="->", color="#d62728"))

    fig.suptitle("Sparse-Attention Pareto Frontier: power savings vs semantic quality", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[write] {out}")
    print("左: DiT 保真度(cos) vs 稀疏度；右: LLM PPL vs 稀疏度（log轴, 陡峭塌陷）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
