#!/usr/bin/env python3
"""绘制「稀疏度 vs 质量」的 Pareto 前沿图（双子图）。

======================================================================
重要更正（2026-09）
======================================================================
本脚本此前把 Qwen2-7B 上 **PPL = 141,978** 作为「稀疏 attention 导致语义塌陷」
的证据画进右图。**那个数字是一个数值 bug，不是真实的质量塌陷。**

证据：
  · `eval/probe_dsa.py:87` 已明确报警：
      "DSA logits 含 NaN/Inf => 141,978 极可能是数值溢出 bug，不是真实质量崩！"
  · 后续修复（`Nk<=window` 走全连接、expand 用 Nq、父层 mask 显式对齐到
    (B,H,Nq,Nk)、-65504 下限、use_cache=False）之后，PPL 回到可用区间。

修正后的真实曲线见 `DSA_BASELINE.md`（max_len=2048, full=13.4550）：

    window=128   PPL 14,629   ratio 1087x   ❌ 窗口过小仍崩（边界 bug）
    window=256   PPL 32.10    ratio 2.385x  ✅ 唯一真正稀疏的工作点
    window=300   PPL 13.45    ratio 1.000x  —— 覆盖率已≈全连接，不省算力
    window>=350  PPL 13.45    ratio 1.000x  —— 同上
    window=2048  PPL 13.45    ratio 1.000x  —— window>=Nk，退化为 full

因此真实结论**不再是**「稀疏 attention 对 LLM 语义建模不够」，而是：

    **window 近邻稀疏没有可用的工作点。**
    window 小到能省算力时质量明显下降（256 → 2.385× PPL）；
    window 大到质量无损时覆盖率已经≈全连接，既不省算力，还因 mask 开销慢 9%。

这是**关于「纯 window 近邻」这一具体稀疏形式的负结果**，
不是关于稀疏 attention 的普遍结论。
======================================================================
"""
from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------- 数据
# DiT 稀疏↔保真 sweep（A800 实测）：(block, window, cos, flops_save_pct)
DSWEEP = [
    (16, 1, 0.2080, 95.4), (16, 2, 0.2694, 92.3), (16, 4, 0.3608, 86.4),
    (16, 8, 0.4868, 75.2), (16, 16, 0.6527, 55.1), (16, 32, 0.8516, 24.2),
    (32, 1, 0.2950, 90.8), (32, 2, 0.3790, 85.0), (32, 4, 0.5001, 73.8),
    (32, 8, 0.6611, 53.9), (32, 16, 0.8564, 23.4), (32, 32, 1.0000, 0.0),
    (64, 1, 0.4157, 82.0), (64, 2, 0.5252, 71.1), (64, 4, 0.6774, 51.6),
    (64, 8, 0.8654, 21.9), (64, 16, 1.0000, 0.0), (64, 32, 1.0000, 0.0),
]

# LLM window 曲线（DSA_BASELINE.md，max_len=2048，full=13.4550）
# (window, PPL, 该点是否真的省算力)
LLM_CURVE = [
    (128, 14629.0, True, "boundary bug"),
    (256, 32.10, True, "only genuinely sparse point"),
    (300, 13.45, False, "coverage ~= full"),
    (350, 13.45, False, "coverage ~= full"),
    (512, 13.45, False, "coverage ~= full (9% SLOWER)"),
    (2048, 13.45, False, "window >= Nk -> degenerates to full"),
]
LLM_FULL_PPL = 13.4550          # 本设置下的 full 基线（max_len=2048）
LLM_FULL_PPL_WIKITEXT = 11.2829  # 另一设置（wikitext-103, 24756 tokens），供对照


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

    # ---------------- 左图：DiT 保真度 vs 稀疏度 ----------------
    ax = axes[0]
    colors = {"16": "#1f77b4", "32": "#2ca02c", "64": "#d62728"}
    for block in sorted({b for b, _, _, _ in DSWEEP}):
        pts = [(c, f) for b, _, c, f in DSWEEP if b == block]
        ax.scatter([f for _, f in pts], [c for _, c in pts], s=120, alpha=0.9,
                   color=colors[str(block)], edgecolors="k", linewidths=0.5,
                   label=f"DiT block={block}")
        order = sorted(pts, key=lambda p: -p[1])
        ax.plot([f for _, f in order], [c for _, c in order],
                color=colors[str(block)], alpha=0.4, linewidth=1.5)
    ax.set_xlabel("Sparsity (FLOPs saved %)")
    ax.set_ylabel("Fidelity — cos(DSA, dense)")
    ax.set_title("(a) DiT: power savings vs semantic fidelity")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(framealpha=0.8, fontsize=8)
    ax.annotate("fidelity drops fast\nas we save more FLOPs",
                xy=(80, 0.35), xytext=(40, 0.15), fontsize=8, color="#555",
                arrowprops=dict(arrowstyle="->", color="#555"))

    # ---------------- 右图：LLM PPL vs window（修正后）----------------
    ax = axes[1]
    ws = [w for w, _, _, _ in LLM_CURVE]
    pp = [p for _, p, _, _ in LLM_CURVE]

    ax.axhline(LLM_FULL_PPL, color="#1f77b4", ls=":", lw=1.4,
               label=f"full baseline (PPL {LLM_FULL_PPL:.2f})")

    for w, p, sparse, note in LLM_CURVE:
        if w == 256:                       # 唯一真正稀疏的工作点
            ax.scatter([w], [p], s=230, color="#d62728", marker="o", zorder=5,
                       edgecolors="k", linewidths=0.6,
                       label="window=256 — only genuinely sparse point")
        elif w == 128:                     # 边界 bug
            ax.scatter([w], [p], s=170, color="#ff7f0e", marker="X", zorder=5,
                       label="window=128 — boundary bug (unusable)")
        else:                              # 覆盖率≈full，不省算力
            ax.scatter([w], [p], s=120, color="#7f7f7f", marker="s", zorder=5,
                       label="window>=300 — no FLOPs saved" if w == 300 else None)

    ax.plot(ws[:2], pp[:2], "--", color="#d62728", alpha=0.6)
    ax.plot(ws[1:], pp[1:], "--", color="#7f7f7f", alpha=0.6)

    ax.set_xlabel("Attention window (tokens);  Nk ~= 1999")
    ax.set_ylabel("LLM PPL (log scale)")
    ax.set_title("(b) LLM: no window both saves compute and preserves quality")
    ax.set_yscale("log")
    # x 也用对数轴：128~512 才是关键区间，线性轴会把它挤到最左边看不见
    ax.set_xscale("log")
    ax.set_xlim(100, 2600)
    ax.set_xticks([128, 256, 512, 1024, 2048])
    ax.set_xticklabels(["128", "256", "512", "1024", "2048"])
    ax.grid(alpha=0.3, which="both")
    ax.legend(framealpha=0.85, fontsize=7.5, loc="upper right")

    ax.annotate("only sparse point:\nPPL 32.10 (2.385x)",
                xy=(256, 32.10), xytext=(300, 95),
                fontsize=8, color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728"))
    ax.annotate("quality recovered, but sparse mask\ncovers ~everything -> no FLOPs saved\n"
                "(and 9% SLOWER at 512)",
                xy=(430, LLM_FULL_PPL), xytext=(700, 17.5),
                fontsize=7.5, color="#555", va="bottom",
                arrowprops=dict(arrowstyle="->", color="#555",
                                connectionstyle="arc3,rad=-0.25"))

    fig.suptitle("Sparse-Attention Pareto Frontier: compute savings vs semantic quality "
                 "(corrected; the earlier PPL=141,978 was a numerical bug)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[write] {out}")
    print("左: DiT 保真度(cos) vs 稀疏度。")
    print("右: LLM PPL vs window（修正后）。此前的 141,978 是数值 bug，已从图中移除。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
