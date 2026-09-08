#!/usr/bin/env python3
"""从原始功耗日志复现 gCO2e/token（对齐论文 Table 1, Sec 8.1）。

输入（collect_16s.py 的产出）:
    <dir>/power_log.csv + carbon_trace.csv (+ MANIFEST.json)
算法:
    gCO2e      = Σ_t power_measured(t) * C(t) * dt_hr
    gCO2e/tok  = gCO2e / n_tokens
    power_measured = raw_power / CALIBRATION_FACTOR   (= /1.023)

用法:
    python -m eval.metrics --input data/measurements/<UTC>/
    python -m eval.metrics --input <dir> --tokens 1000000
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from casb.measurement.power import CALIBRATION_FACTOR


def compute_gco2e(power_rows, carbon_seq: list, interval_ms: float) -> tuple[float, int]:
    """对每行样本：power_measured * C(i) * dt_hr，累加。

    对齐约定（确定性，无查表误差）：power_log.csv 与 carbon_trace.csv 都是同一
    时间网格的第 i 个采样点，故第 i 个功耗样本严格对应 carbon_seq[i]。
    carbon_seq 为按行序读取的碳强度列表（缺失补 0）。
    """
    dt_hr = interval_ms / 1000.0 / 3600.0
    total = 0.0
    n = 0
    for i, r in enumerate(power_rows):
        raw = float(r["power_w"])
        measured = raw / CALIBRATION_FACTOR
        # 优先行内 carbon 列（采集时已按索引对齐填好），否则用 carbon_trace 同索引值
        c = r.get("carbon_intensity_gco2_kwh")
        if c in (None, ""):
            c = carbon_seq[i] if i < len(carbon_seq) else 0.0
        total += measured * float(c) * dt_hr
        n += 1
    return total, n


def main():
    ap = argparse.ArgumentParser(description="从原始日志复现 gCO2e/token")
    ap.add_argument("--input", required=True, help="collect_16s 产出目录")
    ap.add_argument("--tokens", type=float, default=1_000_000, help="归一化 token 数")
    ap.add_argument("--interval-ms", type=float, default=None)
    args = ap.parse_args()

    base = args.input
    manifest_path = os.path.join(base, "MANIFEST.json")
    interval_ms = args.interval_ms
    if os.path.exists(manifest_path):
        with open(manifest_path) as fh:
            m = json.load(fh)
        interval_ms = interval_ms or m.get("interval_ms", 100)
        print(f"[manifest] schema={m.get('schema_version')} n_samples={m.get('n_samples')} "
              f"calibration_factor={m['calibration']['factor']}")
    else:
        interval_ms = interval_ms or 100
        print("[warn] 无 MANIFEST.json，假定 interval_ms=100", file=sys.stderr)

    # 读碳强度：按行序 -> 列表，索引 i 与 power_log 第 i 行对齐
    carbon_seq = []
    ct_path = os.path.join(base, "carbon_trace.csv")
    if os.path.exists(ct_path):
        with open(ct_path, newline="") as fh:
            for r in csv.DictReader(fh):
                carbon_seq.append(float(r["carbon_intensity_gco2_kwh"]))

    # 读功耗（每行自带 carbon_intensity 列，优先使用）
    rows = []
    with open(os.path.join(base, "power_log.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)

    gco2e, n = compute_gco2e(rows, carbon_seq, interval_ms)
    per_token = gco2e / args.tokens

    # 分 GPU 统计
    gpu_power: dict = {}
    for r in rows:
        gpu_power.setdefault(r["gpu_index"], []).append(float(r["power_w"]))

    print("\n=== CASB Reproducibility: gCO2e/token ===")
    print(f"window: {n} samples @ {interval_ms}ms")
    for gpu, ps in sorted(gpu_power.items()):
        print(f"  GPU {gpu}: mean={sum(ps)/len(ps):.2f}W  peak={max(ps):.2f}W")
    print(f"校准: raw / {CALIBRATION_FACTOR} (= measured, -2.3% 软件偏高)")
    print(f"积分 gCO2e (窗口) = {gco2e:.4f}")
    print(f"-> gCO2e / {int(args.tokens):,} tokens = {per_token:.4f}")
    print("注：发表前须把合成 carbon trace 换成真实电网数据 (Elexon/CAISO/RTE)")

    out = {"input": base, "n_samples": n, "interval_ms": interval_ms,
           "calibration_factor": CALIBRATION_FACTOR, "integrated_gco2e": gco2e,
           "tokens": args.tokens, "gco2e_per_token": per_token}
    with open(os.path.join(base, "metrics.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[write] {os.path.join(base, 'metrics.json')}")


if __name__ == "__main__":
    main()
