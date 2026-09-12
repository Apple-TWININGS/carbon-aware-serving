#!/usr/bin/env python3
"""出图：杠杆裁决 + 灵活性–碳曲线。

图 1（fig_levverdict）—— 旋钮动态范围对比，对数轴。回答「除了 batch 还有谁动得了」。
图 2（fig_flexcurve） —— 核心图。横轴是单请求延迟预算 D（对数），纵轴是每百万 token
    的碳，每条线一个到达率 λ，并用竖直虚线标出 batch→duty 的机制切换点。

所有数字来自实测 JSON，不做任何平滑或外推。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def lever_verdict_fig(doc: dict, out: Path) -> None:
    idle = doc["idle_W"]

    def de(r):
        return (r["load_W"] - idle) / r["tok_per_s"]

    bt = sorted([r for r in doc["rows"]
                 if r["kind"] == "batch" and r["dtype"] == "bfloat16"],
                key=lambda r: r["batch"])
    pl = sorted([r for r in doc["rows"]
                 if r["kind"] == "prompt_len" and r["dtype"] == "bfloat16"],
                key=lambda r: r["prompt_chars"])
    ol = sorted([r for r in doc["rows"]
                 if r["kind"] == "out_len" and r["dtype"] == "bfloat16"],
                key=lambda r: r["new_tokens"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.loglog([r["batch"] for r in bt], [de(r) for r in bt],
               "o-", color="#1f77b4", lw=2, ms=6)
    ax1.set_xlabel("batch size")
    ax1.set_ylabel(r"incremental energy  $\Delta$J / token")
    ax1.set_title("(a) batch: the only first-order lever")
    ax1.grid(True, which="both", alpha=0.25)
    f = de(bt[0]) / de(bt[-1])
    ax1.annotate(f"{f:.0f}$\\times$", xy=(bt[-1]["batch"], de(bt[-1])),
                 xytext=(bt[len(bt) // 2]["batch"], de(bt[-1]) * 3),
                 arrowprops=dict(arrowstyle="->", color="#1f77b4"), color="#1f77b4")

    names, factors = [], []
    names.append("batch 1$\\to$256")
    factors.append(f)
    if pl:
        names.append(f"prompt len\n{pl[0]['prompt_chars']}$\\to${pl[-1]['prompt_chars']} ch")
        factors.append(de(pl[-1]) / de(pl[0]))
    fp = []
    for b in sorted({r["batch"] for r in doc["rows"] if r["kind"] == "batch"}):
        a = [r for r in doc["rows"] if r["kind"] == "batch"
             and r["dtype"] == "bfloat16" and r["batch"] == b]
        c = [r for r in doc["rows"] if r["kind"] == "batch"
             and r["dtype"] == "float16" and r["batch"] == b]
        if a and c:
            fp.append(de(c[0]) / de(a[0]))
    if fp:
        names.append("dtype fp16 vs bf16")
        factors.append(sum(fp) / len(fp))
    if ol:
        names.append(f"out len\n{ol[0]['new_tokens']}$\\to${ol[-1]['new_tokens']} tok")
        factors.append(de(ol[-1]) / de(ol[0]))

    order = sorted(range(len(factors)), key=lambda i: factors[i])
    colors = ["#d62728" if factors[i] > 3 else "#7f7f7f" for i in order]
    ax2.barh([names[i] for i in order], [factors[i] for i in order], color=colors)
    ax2.set_xscale("log")
    ax2.axvline(1.0, color="k", lw=1, ls="--", alpha=0.6)
    ax2.set_xlabel("dynamic range of $\\Delta$J/token")
    ax2.set_title("(b) everything else is flat")
    ax2.grid(True, axis="x", which="both", alpha=0.25)
    for i, idx in enumerate(order):
        ax2.text(factors[idx] * 1.08, i, f"{factors[idx]:.2f}$\\times$",
                 va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[fig] {out}")


def flex_curve_fig(rows: list[dict], out: Path, wake_s: float,
                   switch_s: float) -> None:
    lams = sorted({r["lam"] for r in rows})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))

    cmap = plt.get_cmap("viridis")
    for i, lam in enumerate(lams):
        sub = [r for r in rows if r["lam"] == lam]
        sub.sort(key=lambda r: r["budget_s"])
        xs = [max(r["budget_s"], 0.3) for r in sub]
        ax.plot(xs, [r["base_gco2_per_mtok"] for r in sub], "--", lw=1.2,
                color=cmap(i / max(1, len(lams) - 1)), alpha=0.4)
        ax.plot(xs, [r["full_gco2_per_mtok"] for r in sub], "o-", lw=2, ms=4,
                color=cmap(i / max(1, len(lams) - 1)),
                label=f"$\\lambda$={lam:.0f} tok/s")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(wake_s * 3, color="k", ls=":", lw=1.2, alpha=0.7)
    ax.text(wake_s * 3 * 1.15, ax.get_ylim()[1] * 0.55,
            f"duty cycling\navailable\n($3T_{{wake}}$={wake_s * 3:.0f}s)",
            fontsize=8, va="top")
    ax.axvline(switch_s, color="#d62728", ls="-.", lw=1.2, alpha=0.8)
    ax.text(switch_s * 1.15, ax.get_ylim()[0] * 1.4,
            f"batch$\\to$duty\nswitch", fontsize=8, color="#d62728")
    ax.set_xlabel("flexibility budget  $D$  (s, max delay per request)")
    ax.set_ylabel("gCO$_2$ / 1M tokens")
    ax.set_title("(a) flexibility–carbon curve\n(dashed = no flexibility used)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)

    sub = [r for r in rows if r["lam"] == 4.0]
    sub.sort(key=lambda r: r["budget_s"])
    xs = [max(r["budget_s"], 0.3) for r in sub]
    ax2.plot(xs, [r["batch_saving"] * 100 for r in sub], "o-", lw=2,
             color="#1f77b4", label="batch channel")
    ax2.plot(xs, [r["duty_saving"] * 100 for r in sub], "s-", lw=2,
             color="#2ca02c", label="duty-cycle channel")
    ax2.plot(xs, [r["total_saving"] * 100 for r in sub], "^-", lw=2,
             color="#d62728", label="total")
    tmp = [100 * (1 - r["c_star"] / r["c_mean"]) for r in sub]
    ax2.plot(xs, tmp, ":", lw=2.4, color="#9467bd",
             label="temporal headroom ($c^*$)")
    ax2.set_xscale("log")
    ax2.axvline(switch_s, color="#d62728", ls="-.", lw=1.2, alpha=0.8)
    ax2.set_xlabel("flexibility budget  $D$  (s)")
    ax2.set_ylabel("carbon saving vs no-flexibility (\\%)")
    ax2.set_title("(b) channel attribution at $\\lambda$=4 tok/s")
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(fontsize=8, loc="upper left", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[fig] {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default=str(ROOT / "data/results/sweep_ext_a800.json"))
    ap.add_argument("--curve", default=str(ROOT / "data/results/flexibility_curve.csv"))
    ap.add_argument("--outdir", default=str(ROOT / "figures"))
    ap.add_argument("--wake-s", type=float, default=8.72)
    ap.add_argument("--switch-s", type=float, default=45.0)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    doc = json.loads(Path(args.sweep).read_text(encoding="utf-8"))
    lever_verdict_fig(doc, outdir / "fig1_lever_verdict.png")

    with Path(args.curve).open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("lam", "budget_s", "base_gco2_per_mtok", "full_gco2_per_mtok",
                  "batch_saving", "duty_saving", "total_saving", "c_star", "c_mean"):
            r[k] = float(r[k])
    flex_curve_fig(rows, outdir / "fig2_flexibility_curve.png",
                   args.wake_s, args.switch_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
