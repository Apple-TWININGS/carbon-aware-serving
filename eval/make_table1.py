#!/usr/bin/env python3
"""把多个区域的真实回放结果聚合成论文 Table 1（真实版）。

输入：每个区域一个 replay_policy 的 CSV（--carbon 用该区真实碳强度）。
输出：
  - stdout：Table 1 形式（策略 × 区域 的 gCO2e 与 vs-Full%）
  - <out>.csv：可复现表格

诚实边界（刻意与论文幻觉区分）：
  - gCO2e 为**窗口积分**（功率×碳×dt 累加），不是论文的"每 1M token"口径。
    归一化不同，但**相对减排%**是真实且可比的。
  - quality_loss 需真实 bridge 评测（A800）；无则标"待测"，不伪造。
  - CAISO 用 eGRID 年度常数（非时序）；UK 用真实 30min 时序。

用法：
  python eval/make_table1.py --region uk:data/results/uk_replay_final.csv \
      --region caiso:data/results/caiso_replay_final.csv --out data/results/table1.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys


def load_replay(path: str) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[r["policy"]] = {
                "gco2e": float(r["gco2e_window"]),
                "reduction": float(r["reduction_vs_full_pct"]),
                "bridge_ratio": float(r["bridge_ratio_pct"] or 0),
                "switches": r["switches"],
            }
    return out


POLICIES = ["Always-Full", "Always-Bridge", "CASB", "Oracle"]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="聚合多区真实回放 -> Table 1")
    ap.add_argument("--region", action="append", required=True,
                    help="'name:path'，如 uk:data/results/uk_replay.csv（可多个）")
    ap.add_argument("--out", default="data/results/table1.csv")
    args = ap.parse_args()

    regions = {}
    for spec in args.region:
        name, path = spec.split(":", 1)
        regions[name] = load_replay(path)

    # 表头：策略 | 每区 gCO2e | 每区 vsFull%
    print("=== CAST·Table 1（真实数据）=== ")
    print("gCO2e 为窗口积分；vsFull% 为相对 Always-Full 减排（真实可复现）")
    print("-" * 78)
    header = f"{'policy':<14}" + "".join(f"{r+':gCO2e':>20}{r+':vsFull':>12}" for r in regions)
    print(header)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    rows_out = []
    for pol in POLICIES:
        line = f"{pol:<14}"
        row = {"policy": pol}
        for name, data in regions.items():
            d = data.get(pol)
            if d is None:
                line += f"{'n/a':>20}{'n/a':>12}"
                row[name + "_gco2e"] = ""
                row[name + "_vsfull"] = ""
                continue
            line += f"{d['gco2e']:>20,.1f}{d['reduction']:>12.2f}"
            row[name + "_gco2e"] = round(d["gco2e"], 1)
            row[name + "_vsfull"] = d["reduction"]
        print(line)
        rows_out.append(row)

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    print("-" * 78)
    print(f"[write] {args.out}")
    print("注：gCO2e 为窗口积分（非每1M token）；quality_loss 需真实 bridge 评测(A800)。")
    print("      CAISO 用 eGRID 年度常数；UK 用真实 30min 时序。RTE 需凭据，未纳入。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
