"""能量口径修正后的碳回放：按「每单位工作的能量」计，而不是按功率。

为什么需要这个脚本
------------------
`eval/replay_policy.py` 的能量模型是

    casb_g = sum(power[mode] * carbon[t] * dt_hr)

它隐含假设：**每个 30 分钟槽里，两种模式做同样多的活、花同样多的时间**，
只是功率不同。但实测 bridge 慢 12.8%（43.5 vs 49.9 tok/s），
要做**同样多的工作**就必须占用 1.128 倍的槽。

因此原模型**系统性低估 bridge 的能量消耗**，从而高估它的省碳。

正确口径：按每单位工作（1 token）的能量计

    E_mode = P_mode / throughput_mode        [J / token]

    gCO2 = Σ_t  carbon(t) × E_mode(t) × W_tokens_per_slot / 3.6e6

其中 W（每槽要产出的 token 数，即工作量）对所有策略相同，
因此在比较中可以约掉——但 E_mode 的差异不能约掉。

数据来源（全部经负载段校正，见 `eval/audit_power_loadphase.py`）
----------------------------------------------------------------
    full        : 189.36 W (load-phase, calibrated) / 49.9 tok/s = 3.7947 J/tok
    DSA-Triton  : 181.18 W (load-phase, calibrated) / 43.5 tok/s = 4.1651 J/tok
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from casb.policy import CarbonAwarePolicy, PolicyConfig  # noqa: E402

CARBON = ROOT / "data" / "carbon" / "uk_2024_full.csv"
DT_HR = 0.5

# 负载段校正后的实测（calibrated）
P_FULL_W, TPS_FULL = 189.36, 49.9
P_BRIDGE_W, TPS_BRIDGE = 181.18, 43.5
E_FULL = P_FULL_W / TPS_FULL          # 3.7947 J/token
E_BRIDGE = P_BRIDGE_W / TPS_BRIDGE    # 4.1651 J/token

# 对照：若按「功率」计（原模型口径），bridge 显得更便宜
P_FULL_EST, P_BRIDGE_EST = 182.23, 120.0


def load_carbon() -> list:
    with CARBON.open(encoding="utf-8") as f:
        return [float(r["carbon_intensity_gco2_kwh"]) for r in csv.DictReader(f)]


def carbon_per_token(carbon: list, modes: list, p_full: float, p_bridge: float,
                     tps_full: float, tps_bridge: float) -> float:
    """**每产出 1 token 的碳**（正确口径）。

    推导：一槽内消耗能量 P_m·Δt、产出 token 数 thr_m·Δt。
        总碳   = Σ_t carbon(t) · P_{m(t)} · Δt
        总token = Σ_t thr_{m(t)} · Δt
    Δt 约掉，故

        C/token = Σ_t carbon(t)·P_{m(t)}  /  Σ_t thr_{m(t)}

    关键：分母**依赖模式组合**（bridge 慢，同样时间里产出的 token 更少）。
    早先版本写成 Σ carbon(t)·(P/thr)，漏掉了这个归一化，
    对模式混用的策略（CASB/Oracle/FixedPeriod）会算错。
    """
    num = sum(c * (p_full if m == "full" else p_bridge)
              for c, m in zip(carbon, modes))
    den = sum((tps_full if m == "full" else tps_bridge) for m in modes)
    return num / den


def replay_energy(carbon: list, p_full: float, p_bridge: float,
                  tps_full: float, tps_bridge: float,
                  fixed_every: int = 0) -> dict:
    """返回各策略的「每 token 碳」（任意单位，仅用于相对比较）。"""
    pol = CarbonAwarePolicy(PolicyConfig(th_low=99.0, th_high=212.0, ema_alpha=0.3))
    modes = [pol.update(c).mode for c in carbon]
    n = len(carbon)

    seqs = {
        "Always-Full": ["full"] * n,
        "Always-Bridge": ["bridge"] * n,
        "CASB": modes,
        # Oracle：每槽选当前碳强度下更省碳的模式
        "Oracle": ["bridge" if c <= 99.0 else "full" for c in carbon],
    }
    if fixed_every > 0:
        seqs[f"FixedPeriod-{fixed_every}"] = [
            "bridge" if (i % fixed_every) < fixed_every // 2 else "full"
            for i in range(n)]
    return {k: carbon_per_token(carbon, v, p_full, p_bridge, tps_full, tps_bridge)
            for k, v in seqs.items()}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    carbon = load_carbon()
    print(f"真实 UK 碳强度: n={len(carbon)}  mean={sum(carbon)/len(carbon):.1f}  "
          f"min={min(carbon):.1f}  max={max(carbon):.1f}")
    print()

    print("=" * 84)
    print("A. 每 token 能量（负载段校正后）")
    print("=" * 84)
    print(f"  full        : {P_FULL_W:7.2f} W / {TPS_FULL:5.1f} tok/s = "
          f"{E_FULL:.4f} J/token")
    print(f"  DSA-Triton  : {P_BRIDGE_W:7.2f} W / {TPS_BRIDGE:5.1f} tok/s = "
          f"{E_BRIDGE:.4f} J/token")
    print(f"  → bridge 每 token 能量 **高 {(E_BRIDGE/E_FULL-1)*100:+.1f}%**")
    print()

    for tag, pf, pb in (("能量口径（正确：按每 token 碳，含吞吐归一）", P_FULL_W, P_BRIDGE_W),
                        ("功率口径（原模型：忽略吞吐差与占空比）", P_FULL_EST, P_BRIDGE_EST)):
        r = replay_energy(carbon, pf, pb, TPS_FULL, TPS_BRIDGE, fixed_every=4)
        base = r["Always-Full"]
        print("=" * 84)
        print(f"{tag}")
        print("=" * 84)
        print(f"  {'policy':<16}{'vsFull%':>12}")
        print("  " + "-" * 28)
        for name, v in r.items():
            print(f"  {name:<16}{(1 - v / base) * 100:>11.2f}%")
        print()

    print("=" * 84)
    print("结论")
    print("=" * 84)
    print("  · 负载段校正 + 吞吐归一后，**所有用 bridge 的策略都比 Always-Full 更差**")
    print("    （负值 = 碳排放更高）。符号与原论文相反。")
    print("  · 三重误差叠加导致原来的 +3.08%：")
    print("      ① bridge 功耗用估算 120W（实测负载段 181.2W）")
    print("      ② 「省电 10.9%」本身是占空比差异，不是效率差异")
    print("      ③ 回放模型按功率计而非按每 token 能量计，漏掉 12.8% 吞吐惩罚")


if __name__ == "__main__":
    main()
