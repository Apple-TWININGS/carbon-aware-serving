#!/usr/bin/env python3
"""Consolidation 通道：把 K 个租户合并到一张卡上，摊薄空闲基线。

机制
----
`E/N = P_idle/λ + Δe(B)` 的第一项与 batch 无关，只随 λ 下降。提高 λ 最现实的手段是
consolidation。其成立前提是一个**可测的物理事实**：空闲基线是**每卡**的还是**每模型**的。

`remote/measure_consolidation.py` 实测（A800 PCIe 80GB，Qwen2.5-7B-Instruct bf16）：

    K    P_idle     显存
    0    44.65 W      0 MiB        （无 CUDA 上下文）
    1    66.79 W  14953 MiB
    2    67.42 W  29891 MiB
    4    70.36 W  58813 MiB

K 从 1 到 4，空闲只涨 3.57 W（5.3%），而显存线性增长。
→ **空闲基线是每卡的。** 每租户空闲成本随 K 摊薄为 1/K。

同时实测：聚合吞吐**不随 K 增长**（联合 batch 时 K=1/2/4 的聚合 tok/s 在噪声内相同），
因为单卡在 K=1 时已被 batch 打满。所以 consolidation 的收益**不在吞吐，在空闲摊销**。
这一点必须讲清楚，否则会把预期的饱和行为误读成「共驻损失」。

用法
----
    python eval/consolidation.py
    python eval/consolidation.py --lam 4 --budget 15 --ks 1,2,4,8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402
from eval.elasticity import interp, load_sweep  # noqa: E402

P_CONS = ROOT / "data/results/consolidation_a800.json"


def load_consolidation(path: Path = P_CONS) -> dict:
    if not path.exists():
        raise SystemExit(f"缺少 {path.relative_to(ROOT)}（复现凭据必须入库）")
    d = json.loads(path.read_text(encoding="utf-8"))
    idle = {r["K"]: r["power_W"] for r in d["rows"] if r["kind"] == "idle"}
    serve = [r for r in d["rows"] if r["kind"] == "serve"]
    return {"pre_load_W": d["pre_load_idle_W"], "idle_W": idle, "serve": serve,
            "raw": d}


def per_token(lam: float, batch: float, p_idle: float, sweep: dict,
              tenants: int = 1) -> dict:
    """每 token 能耗与碳（consolidated 侧：一张卡承载 tenants×lam）。"""
    p = interp(sweep["points"], batch)
    thr, pw = p["tok_per_s"], p["load_W"]
    delta_e = (pw - p_idle) / thr
    return {"batch": p["batch"], "thr": thr, "delta_e": delta_e,
            "idle_term": p_idle / lam, "E_per_tok": p_idle / lam + delta_e}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default=str(ROOT / "data/results/sweep_ext_a800.json"))
    ap.add_argument("--lam", type=float, default=4.0, help="每租户 token 到达率")
    ap.add_argument("--budget", type=float, default=15.0, help="单请求延迟预算 s")
    ap.add_argument("--ks", default="1,2,4",
                    help="默认只到实测的 K=4；更大的 K 会线性外推 P_idle")
    args = ap.parse_args()

    cons = load_consolidation()
    sweep = load_sweep(Path(args.sweep))
    idle1 = cons["idle_W"][1]
    print("=" * 78)
    print("Consolidation：空闲基线能否被多租户共享")
    print("=" * 78)
    print(f"  {'K':>4}{'P_idle W':>11}{'相对K=1':>10}{'每租户 W':>11}{'显存 MiB':>11}")
    mem = {r["K"]: r["mem_MiB"] for r in cons["raw"]["rows"] if r["kind"] == "idle"}
    for k in sorted(cons["idle_W"]):
        p = cons["idle_W"][k]
        print(f"  {k:>4}{p:>11.2f}{p - idle1:>+10.2f}{p / k:>11.2f}"
              f"{mem.get(k, 0):>11.0f}")
    kmax = max(cons["idle_W"])
    print(f"\n  若空闲随 K 线性增长，K={kmax} 应为 {idle1 * kmax:.2f} W；"
          f"实测 {cons['idle_W'][kmax]:.2f} W（{cons['idle_W'][kmax] / (idle1 * kmax):.1%}）。")
    print("  → **空闲基线是每卡的。**")

    print("\n" + "=" * 78)
    print(f"每租户每 token 能量：K 张卡并联 vs 一张卡 consolidation")
    print(f"（每租户 λ={args.lam:.0f} tok/s，延迟预算 {args.budget:.0f}s）")
    print("=" * 78)
    print(f"  {'K':>4}{'并联 J/tok':>13}{'合并 J/tok':>13}{'节省':>10}")
    rows = []
    for K in [int(x) for x in args.ks.split(",")]:
        # 并联：K 张卡，各承载 λ，各用 P_idle(1)
        b1 = max(1.0, min(2.0 * args.lam * args.budget + 1.0,
                          sweep["points"][-1]["batch"]))
        rep = per_token(args.lam, b1, idle1, sweep)
        # 合并：一张卡承载 K·λ，用 P_idle(K)（未实测的 K 用最接近的已测值外推）
        k_meas = min(cons["idle_W"], key=lambda x: abs(x - K))
        p_idle_k = cons["idle_W"][k_meas] if k_meas == K else \
            idle1 + (cons["idle_W"][kmax] - idle1) * (K / kmax)
        bK = max(1.0, min(2.0 * K * args.lam * args.budget + 1.0,
                          sweep["points"][-1]["batch"]))
        con = per_token(K * args.lam, bK, p_idle_k, sweep)
        save = 1 - con["E_per_tok"] / rep["E_per_tok"]
        rows.append({"K": K, "replica_E": rep["E_per_tok"],
                     "consolidated_E": con["E_per_tok"], "saving": save,
                     "p_idle_W": p_idle_k, "batch_replica": rep["batch"],
                     "batch_consolidated": con["batch"]})
        print(f"  {K:>4}{rep['E_per_tok']:>13.4f}{con['E_per_tok']:>13.4f}"
              f"{save:>10.1%}")

    print("\n  注：K 超出实测范围时按线性外推 P_idle，已在 --ks 内标注。")
    print(f"  来源: remote/measure_consolidation.py, data/results/consolidation_a800.json")

    print("\n" + "=" * 78)
    print(f"与另外两条通道对比（每租户 λ={args.lam:.0f} tok/s）")
    print("=" * 78)
    curve = [r for r in C.load_curve() if float(r["lam"]) == args.lam]
    batch_s = duty_s = float("nan")
    if curve:
        curve.sort(key=lambda r: float(r["budget_s"]))
        batch_s = max(float(r["batch_saving"]) for r in curve)
        duty_s = max(float(r["duty_saving"]) for r in curve)
    cons_s = rows[-1]["saving"] if rows else float("nan")
    k_used = rows[-1]["K"] if rows else 0
    p_idle, p_floor = C.POWER_STATES_W["idle_serving_W"], C.POWER_STATES_W["floor_W"]
    print(f"  {'通道':<22}{'机制':<26}{'节省':>10}")
    print("  " + "-" * 58)
    print(f"  {'consolidation':<22}{f'空闲摊薄 1/K (K={k_used})':<26}"
          f"{cons_s:>10.1%}")
    print(f"  {'duty cycle':<22}{'P_idle → P_floor':<26}{duty_s:>10.1%}")
    print(f"  {'batch':<22}{'压缩活跃时长':<26}{batch_s:>10.1%}")
    tmp = [1 - float(r["c_star"]) / float(r["c_mean"]) for r in curve]
    print(f"  {'temporal shifting':<22}{'选择低碳时段':<26}"
          f"{max(tmp) if tmp else float('nan'):>10.1%}  ← 仅 c* 的理论空间")
    print("\n  三者作用在不同项上，部分可叠加：consolidated 的卡仍可休眠；")
    print("  时间选择只乘在 Δe 上，在低流量下几乎不兑现（见 LEVER_AUDIT.md §C.4）。")
    print(f"  来源: eval/consolidation.py, eval/flexibility_curve.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
