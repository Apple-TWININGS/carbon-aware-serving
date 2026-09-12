"""为闭环对照挑选一个**有判别力**的轨迹段。

问题
----
第一次对照退化了：`always_on_duty`（碳盲）与 `scale_to_zero`（碳感知）跑出了完全
相同的 5 个周期。原因是选的段（轨迹开头 12h）碳强度恰好全在阈值以下，
两个策略没有可区分的余地。

一个有用的对照段必须满足：
  1. 碳强度**上下穿越**阈值多次（否则碳感知无从选择）
  2. 高碳段足够长，使碳感知策略愿意**跳过**它
  3. 段内均值与阈值有足够间距

本脚本扫描所有起点，按「穿越次数」与「高低分位差」挑出最佳段。
"""
from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "data/carbon/uk_2024_full.csv"
POINT_S = 1800.0


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon-h", type=float, default=12.0)
    ap.add_argument("--q", type=float, default=0.35)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-crossings", type=int, default=4,
                    help="低碳段必须**分散**在窗口内，否则碳感知没有可选的余地。"
                         "只有 4 次穿越时，低碳段往往集中在窗口一端，"
                         "第二批量必然落进高碳段（实测踩过）。")
    args = ap.parse_args()

    with TRACE.open(encoding="utf-8-sig", newline="") as fh:
        vals = [float(r["carbon_intensity_gco2_kwh"]) for r in csv.DictReader(fh)]
    print(f"轨迹 n={len(vals)}  mean={statistics.fmean(vals):.1f}  "
          f"min={min(vals):.1f}  max={max(vals):.1f}")

    horizon_h = args.horizon_h
    n_pts = int(horizon_h * 3600 / POINT_S)
    q = args.q
    thr_all = statistics.quantiles(vals, n=100)[int(q * 100) - 1]

    rows = []
    for start in range(0, len(vals) - n_pts):
        seg = vals[start:start + n_pts]
        thr = statistics.quantiles(seg, n=100)[int(q * 100) - 1] if len(seg) > 3 else thr_all
        above = [v > thr for v in seg]
        crossings = sum(1 for a, b in zip(above, above[1:]) if a != b)
        mean = statistics.fmean(seg)
        hi = statistics.fmean(v for v in seg if v > thr) if any(above) else 0.0
        lo = statistics.fmean(v for v in seg if v <= thr) if not all(above) else 0.0
        rows.append({"start": start, "hour": start * POINT_S / 3600,
                     "mean": mean, "min": min(seg), "max": max(seg),
                     "thr": thr, "crossings": crossings,
                     "above_frac": sum(above) / len(above),
                     "hi": hi, "lo": lo, "spread": hi - lo})

    print(f"\n阈值(q={q:.2f}) 全轨迹 = {thr_all:.1f} gCO2/kWh")
    print(f"扫描 {len(rows)} 个 {horizon_h:.0f}h 起点\n")

    # 判别力评分。
    #
    # ⚠️ 第一版把「穿越次数」当主项，挑出穿越 13 次但高低差只有 9.1 gCO2/kWh 的段——
    # 碳感知策略依然无从选择。真正决定「碳信号值多少」的是**可实现的碳强度差**：
    # 低碳段的均值相对窗口均值的下降幅度。
    # 因此主项改为相对降幅，穿越次数只作为「有足够机会行使选择权」的门槛。
    def score(r: dict) -> float:
        if r["crossings"] < 4:
            return -1.0                       # 选择权行使得太少
        rel = (r["mean"] - r["lo"]) / max(r["mean"], 1e-9)
        bal = 1.0 - abs(r["above_frac"] - 0.5) * 2
        return rel * 100.0 + bal * 5.0 + min(r["crossings"], 12) * 0.5

    rows.sort(key=score, reverse=True)
    print(f"  {'起点h':>8}{'均值':>8}{'最小':>8}{'最大':>8}{'阈值':>8}"
          f"{'穿越':>6}{'高于阈占比':>11}{'可降幅':>9}{'评分':>8}")
    print("  " + "-" * 76)
    for r in rows[:10]:
        rel = (r["mean"] - r["lo"]) / max(r["mean"], 1e-9)
        print(f"  {r['hour']:>8.1f}{r['mean']:>8.1f}{r['min']:>8.1f}{r['max']:>8.1f}"
              f"{r['thr']:>8.1f}{r['crossings']:>6}{r['above_frac']:>11.1%}"
              f"{rel:>9.1%}{score(r):>8.1f}")

    best = rows[0]
    print(f"\n推荐起点 {best['hour']:.1f}h（index {best['start']}）："
          f"穿越 {best['crossings']} 次，均 {best['mean']:.1f}，"
          f"阈 {best['thr']:.1f}，高碳段均 {best['hi']:.1f}，低碳段均 {best['lo']:.1f}")
    print(f"\n闭环命令加：--trace-offset-h {best['hour']:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
