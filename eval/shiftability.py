"""可搬移份额 σ：把「时间灵活性的碳价值」写成一个可测量的量。

问题
----
前面测出：24h 灵活性下 c* 比均值低 35%，但实际只兑现 0.1 个百分点。为什么？

答案不是一个常数，而是一个结构：**时间平移只作用于「可搬移的那部分能量」**。

    C/N = c̄·(1−σ)·E_immovable + c*·(E_shiftable)

    σ = 可搬移能量 / 总能量

于是**时间灵活性的碳价值 = 碳强度空间 × 可搬移份额**：

    saving = (1 − c*/c̄) · σ

这是一个乘法关系。c* 那 35% 是「天花板」，σ 是「能碰到天花板的比例」。
本领域（以及本仓库早期版本）隐含假设 σ≈1，于是把 35% 的天花板当成了实际收益。

本脚本对每一种功率态配置算出 σ，并给出让时间平移变得有意义所需的 σ。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402
from eval.elasticity import interp, load_sweep  # noqa: E402

LAM = 4.0
BATCH = 256


def main() -> int:
    sweep = load_sweep(ROOT / "data/results/sweep_ext_a800.json")
    vals = C.load_carbon()["values"]
    c_bar = sum(vals) / len(vals)

    p_idle = C.POWER_STATES_W["idle_serving_W"]
    p_floor = C.POWER_STATES_W["floor_W"]
    p_active = interp(sweep["points"], BATCH)["load_W"]
    thr = interp(sweep["points"], BATCH)["tok_per_s"]
    wake_J = C.WAKE["extra_J"]

    # 24h 灵活性下的 c*
    from eval.elasticity import c_star
    from eval.flexibility_curve import load_states, load_wake
    states = load_states(ROOT / "data/results/power_states_a800.json")
    wake = load_wake(ROOT / "data/results/wake_cost_a800.json")

    print("=" * 78)
    print(f"可搬移份额 σ 与时间灵活性的实际价值（λ={LAM:.0f} tok/s, B={BATCH}）")
    print("=" * 78)

    configs = []

    # --- 配置 1：常开、不凑批 ---
    b1 = interp(sweep["points"], 1)
    de1 = (b1["load_W"] - p_idle) / b1["tok_per_s"]
    e_on1 = p_idle / LAM + de1
    configs.append(("常开 + 不凑批 (B=1)", e_on1, de1, p_idle / LAM))

    # --- 配置 2：常开 + 最大批 ---
    de = (p_active - p_idle) / thr
    e_on = p_idle / LAM + de
    configs.append((f"常开 + B={BATCH}", e_on, de, p_idle / LAM))

    # --- 配置 3：GPU 空闲占空比（P_idle -> P_floor）---
    # 周期内：睡眠 P_floor、突发 P_active；每 token
    sleep_frac = 1.0 - LAM / thr
    e_duty = p_floor * sleep_frac / LAM + p_active / thr
    shift_duty = p_active / thr
    configs.append(("GPU 空闲占空比", e_duty, shift_duty, e_duty - shift_duty))

    # --- 配置 4：完全断电（假设 standby -> 0）---
    e_off = p_active / thr + wake_J / (LAM * 3600.0)
    configs.append(("完全断电（假设 standby=0）", e_off, e_off, 0.0))

    t_act = 1.0 / thr
    c_s = c_star(vals, 1800.0, t_act, 86400.0)

    print(f"\n  c̄（全轨迹均值） = {c_bar:.1f} gCO2/kWh")
    print(f"  c*（24h 灵活性） = {c_s:.1f} gCO2/kWh  "
          f"→ 碳强度空间 (1−c*/c̄) = {1 - c_s / c_bar:.1%}\n")
    print(f"  {'配置':<26}{'E/N J/tok':>12}{'可搬移 J/tok':>14}"
          f"{'σ':>9}{'实际节省':>11}")
    print("  " + "-" * 72)
    for name, e_total, e_shift, e_imm in configs:
        sigma = e_shift / e_total if e_total > 0 else 0.0
        realised = (1 - c_s / c_bar) * sigma
        print(f"  {name:<26}{e_total:>12.4f}{e_shift:>14.4f}"
              f"{sigma:>8.2%}{realised:>11.2%}")

    print("\n  **实际节省 = 碳强度空间 × σ。** 这是乘法关系，不是加法。")
    print("  本领域隐含假设 σ≈1，于是把 35% 的天花板当成了实际收益。")

    print("\n" + "=" * 78)
    print("要让时间平移变得有意义，σ 需要多大？")
    print("=" * 78)
    print(f"  {'目标节省':>10}{'所需 σ':>12}{'含义':>40}")
    print("  " + "-" * 66)
    for target in (0.05, 0.10, 0.20, 0.35):
        need = target / (1 - c_s / c_bar)
        meaning = ("当前常开" if need <= 0.006 else
                   "GPU 空闲占空比" if need <= 0.02 else
                   "需门控 standby 本体" if need <= 0.5 else
                   "几乎全部能量可搬移")
        print(f"  {target:>9.0%}{need:>12.1%}{meaning:>40}")

    print("\n  → 要拿到 10% 以上，σ 必须 >28%；而当前所有配置的 σ 都 <0.4%。")
    print("     差距不在调度算法，在**standby 能不能被门控**。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
