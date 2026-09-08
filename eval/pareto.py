#!/usr/bin/env python3
"""Pareto 前沿：论文命根子图（横轴质量损失/延迟，纵轴 gCO2e/token）。

朋友的建议：画 4 条线 ——
    · Always-Full (右上，最准最贵)
    · Always-Bridge (左下，掉点但最省)
    · Oracle/MPC (理论最优边界)
    · CASB (动态穿梭，贴近左下且不破 SLO)

本脚本从真实采集日志出发：gCO2e 来自 power_log (eval.metrics 同款积分)，
质量损失/延迟由外部评测注入（长代码/MMLU/GSM8K）。这里提供骨架 + 合成演示点，
接真实评测时只需替换 _demo_points() 为实测值。
"""
from __future__ import annotations
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from casb.measurement.power import CALIBRATION_FACTOR


def gco2e_from_log(log_dir: str) -> float:
    """复用 eval.metrics 的积分逻辑，从原始日志算总 gCO2e。"""
    base = log_dir
    carbon_seq = []
    ct = os.path.join(base, "carbon_trace.csv")
    if os.path.exists(ct):
        import csv as _csv
        with open(ct, newline="") as fh:
            for r in _csv.DictReader(fh):
                carbon_seq.append(float(r["carbon_intensity_gco2_kwh"]))
    total = 0.0
    dt_hr = 0.1 / 3600.0
    with open(os.path.join(base, "power_log.csv"), newline="") as fh:
        for i, r in enumerate(_csv.DictReader(fh)):
            measured = float(r["power_w"]) / CALIBRATION_FACTOR
            c = r.get("carbon_intensity_gco2_kwh")
            if c in (None, ""):
                c = carbon_seq[i] if i < len(carbon_seq) else 0.0
            total += measured * float(c) * dt_hr
    return total


def _demo_points(log_gco2e: float):
    """演示锚点；接真实评测时替换为 [ (quality_loss%, gco2e), ... ]。"""
    # Always-Full: 质量无损, 碳最高
    full = (0.0, log_gco2e * 1.35)
    # Always-Bridge: 掉点, 碳最低
    bridge = (2.8, log_gco2e * 0.62)
    # CASB: 动态, 贴近左下不破 SLO
    casb = (0.3, log_gco2e * 0.90)
    # Oracle: 理论最优边界（略优于 CASB）
    oracle = (0.15, log_gco2e * 0.85)
    return {"Always-Full": full, "Always-Bridge": bridge,
            "CASB": casb, "Oracle": oracle}


def main():
    ap = argparse.ArgumentParser(description="生成 Pareto 前沿数据 (论文核心图)")
    ap.add_argument("--input", required=True, help="collect_16s 产出目录")
    ap.add_argument("--out", default=None, help="输出 CSV (默认 <input>/pareto.csv)")
    args = ap.parse_args()

    log_gco2e = gco2e_from_log(args.input)
    points = _demo_points(log_gco2e)
    out = args.out or os.path.join(args.input, "pareto.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["baseline", "quality_loss_pct", "gco2e_window"])
        for name, (qloss, g) in points.items():
            w.writerow([name, round(qloss, 3), round(g, 4)])
    print("=== Pareto frontier (横轴 quality_loss%, 纵轴 gCO2e) ===")
    for name, (qloss, g) in points.items():
        print(f"  {name:14s}  quality_loss={qloss:5.2f}%  gCO2e={g:.4f}")
    print(f"[write] {out}")
    print("注：演示锚点，接真实评测替换 _demo_points()。CASB 应贴近左下且不破 SLO。")


if __name__ == "__main__":
    main()
