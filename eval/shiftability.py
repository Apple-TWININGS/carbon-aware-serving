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
# σ 的单一事实来源。**三元组（配置, 基线, 实际吞吐）是 σ 定义域的一部分。**
# 本文件此前直接写 e_shift/e_total，而 sigma_curve.py 用另一套点自己的 Δe，
# 于是同一个符号 σ 在仓库里同时意味着 0.198% 与 9.7%（差 50×）。
# 见 eval/sigma.py 的模块 docstring 与 CITATION_RULE。
from eval.sigma import (  # noqa: E402
    BASE_FLOOR, BASE_SERVING, CONFIG_B1, CONFIG_B256, CONFIG_GATED,
    CROSS_CONFIG_WARNING, sigma as sigma_triplet,
)

LAM = 4.0
BATCH = 256


def main() -> int:
    # --- 控制台编码守卫（Windows GBK）---
    # Windows 控制台默认 GBK，而下面的汇总里有 GBK 编不出的字符（✓ ✗ ⚠️ ⇒ − Δ̄ 之类），
    # 直接写 stdout 会抛 UnicodeEncodeError —— **算完了却打不出来**，且只在本地复现
    # （远端是 UTF-8）。见 tests/test_console_encoding.py。
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sweep = load_sweep(ROOT / "data/results/sweep_ext_a800.json")
    vals = C.load_carbon()["values"]
    c_bar = sum(vals) / len(vals)

    p_idle = C.POWER_STATES_W["idle_serving_W"]
    p_floor = C.POWER_STATES_W["floor_W"]
    p_active = interp(sweep["points"], BATCH)["load_W"]
    thr = interp(sweep["points"], BATCH)["tok_per_s"]
    # 注意：这里不再从 C.WAKE 取唤醒代价。"完全断电"必须用 L0_fresh 的层级，
    # 详见配置 4 处的说明。

    # 24h 灵活性下的 c*
    from eval.elasticity import c_star
    from eval.flexibility_curve import load_states, load_wake
    states = load_states(ROOT / "data/results/power_states_a800.json")
    wake = load_wake(ROOT / "data/results/wake_cost_a800.json")

    print("=" * 78)
    print(f"可搬移份额 σ 与时间灵活性的实际价值（λ={LAM:.0f} tok/s, B={BATCH}）")
    print("=" * 78)

    configs = []   # (名称, E/N J/tok, 可搬移 J/tok, 不可搬移 J/tok, 该配置的吞吐 tok/s)

    # --- 配置 1：常开、不凑批 ---
    b1 = interp(sweep["points"], 1)
    de1 = (b1["load_W"] - p_idle) / b1["tok_per_s"]
    e_on1 = p_idle / LAM + de1
    configs.append(("常开 + 不凑批 (B=1)", e_on1, de1, p_idle / LAM, b1["tok_per_s"]))

    # --- 配置 2：常开 + 最大批 ---
    de = (p_active - p_idle) / thr
    e_on = p_idle / LAM + de
    configs.append((f"常开 + B={BATCH}", e_on, de, p_idle / LAM, thr))

    # --- 配置 3：GPU 空闲占空比（P_idle -> P_floor）---
    # 周期内：睡眠 P_floor、突发 P_active；每 token
    sleep_frac = 1.0 - LAM / thr
    e_duty = p_floor * sleep_frac / LAM + p_active / thr
    shift_duty = p_active / thr
    configs.append(("GPU 空闲占空比", e_duty, shift_duty, e_duty - shift_duty, thr))

    # --- 配置 4：完全断电（假设 standby -> 0）---
    #
    # ⚠️ 这里此前有两个口径错误，均已修正（见 scripts/formula_audit.py 的 C2/C3）：
    #
    #  (1) 唤醒摊薄周期。原来写 `wake_J / (LAM * 3600.0)`，隐含「每小时唤醒一次」，
    #      即每次摊到 14400 token = **56.25 个 B=256 的批**。而同一张表里的占空比配置
    #      用的周期是 B/LAM = 256/4 = 64 s，也就是每 256 token 唤醒一次。两者必须同口径，
    #      否则唤醒代价被低估 56.2×（0.00745 vs 0.4191 J/tok）。
    #
    #  (2) 唤醒层级。「完全断电」只能经**进程退出**才能回地板 —— 这一点由
    #      measure_context_residual 实测确认（持 CUDA 上下文残留 20.98 W，进程内无法回收）。
    #      那对应 L0_fresh 的 165.9 J，而不是 C.WAKE（= L1_inproc，进程内重建上下文）的 107.3 J。
    #      用错层级会再低估 55%。
    e_off = p_active / thr + C.WAKE_TIERS["L0_fresh"]["E_extra_J"] / BATCH
    configs.append((f"完全断电(standby=0,每B={BATCH}唤醒)", e_off, e_off, 0.0, thr))

    t_act = 1.0 / thr
    c_s = c_star(vals, 1800.0, t_act, 86400.0)

    print(f"\n  c̄（全轨迹均值） = {c_bar:.1f} gCO2/kWh")
    print(f"  c*（24h 灵活性） = {c_s:.1f} gCO2/kWh  "
          f"→ 碳强度空间 (1−c*/c̄) = {1 - c_s / c_bar:.1%}\n")
    print(f"  {'配置':<26}{'E/N J/tok':>12}{'可搬移 J/tok':>14}"
          f"{'σ':>9}{'实际节省':>11}")
    print("  " + "-" * 72)
    sigma_by_name: dict[str, float] = {}
    triplets: list = []
    for name, e_total, e_shift, e_imm, cfg_thr in configs:
        # 三元组口径：配置名从 configs 的 name 映射回登记值；基线统一为服务态
        # （本仓库 σ<0.4% 系列结论一律指服务态口径，见文件末的口径段）。
        cfg = (CONFIG_B1 if "B=1" in name
               else CONFIG_B256 if f"B={BATCH}" in name
               else CONFIG_GATED)
        t = sigma_triplet(config=cfg, baseline=BASE_SERVING,
                          lam_real=LAM, delta_e=e_shift, source="shiftability.py")
        triplets.append((name, t))
        sigma = t.sigma
        sigma_by_name[name] = sigma
        realised = (1 - c_s / c_bar) * sigma
        print(f"  {name:<26}{e_total:>12.4f}{e_shift:>14.4f}"
              f"{sigma:>8.2%}{realised:>11.2%}")
    print("\n  σ 的三元组（**引用时必须带上这一行**：配置 / 基线 / 实际吞吐）")
    for name, t in triplets:
        print(f"    {name:<26}{t.label()}")

    # ------------------------------------------------------------------
    # σ 的基线口径：同一个物理量，两种定义都成立，数值差约 2 倍
    #
    # σ = 可搬移能量 / 总能量。"可搬移"**相对哪条基线**算，决定 σ 的值：
    #
    #   服务态口径（上表）：可搬移 = Δe = (P_act − P_idle)/thr，
    #       不可搬移 = P_idle/λ。含义 =「服务一直开着时，调度能动多少」。
    #   硬地板口径：可搬移 = (P_act − P_floor)/thr，不可搬移 = P_floor/λ。
    #       含义 =「把待机也门控到地板之后，还剩多少能动」。
    #
    # 两者都是实测、都不错——但**引用时必须写明是哪一种**，否则同一句话能差 2 倍。
    # 这一条来自外部评审的追问（"你的 σ 是相对哪个基线定义的？"），确实该答。
    # 本仓库 σ<0.4% 系列结论一律指**服务态口径**。
    # ------------------------------------------------------------------
    print(f"\n{'=' * 78}")
    print("σ 的基线口径（同一个量、两种定义；引用时必须写明是哪一种）")
    print("=" * 78)
    print(f"  {'配置':<26}{'σ(服务态 P_idle)':>18}{'σ(硬地板 P_floor)':>20}{'比值':>8}")
    print("  " + "-" * 76)
    sigma_dual: dict[str, tuple[float, float]] = {}
    for name, e_total, e_shift, e_imm, cfg_thr in configs:
        cfg = (CONFIG_B1 if "B=1" in name
               else CONFIG_B256 if f"B={BATCH}" in name
               else CONFIG_GATED)
        t_serving = sigma_triplet(config=cfg, baseline=BASE_SERVING,
                                  lam_real=LAM, delta_e=e_shift,
                                  source="shiftability.py")
        # 地板口径：把"服务态空闲里高于地板的那一段"也算进可搬移
        e_shift_floor = e_shift + max(p_idle - p_floor, 0.0) / max(cfg_thr, 1e-9)
        t_floor = sigma_triplet(config=cfg, baseline=BASE_FLOOR,
                                lam_real=LAM, delta_e=e_shift_floor,
                                source="shiftability.py")
        s_idle, s_floor = t_serving.sigma, t_floor.sigma
        sigma_dual[name] = (s_idle, s_floor)
        ratio = (s_floor / s_idle) if s_idle > 0 else float("nan")
        print(f"  {name:<26}{s_idle:>17.2%}{s_floor:>19.2%}{ratio:>8.2f}")
    batched_name = f"常开 + B={BATCH}"
    if batched_name in sigma_dual:
        si, sf = sigma_dual[batched_name]
        print(f"\n  例：凑批后的常开配置 —— 服务态口径 σ={si:.2%}，硬地板口径 σ={sf:.2%}"
              f"（相差 {sf / si:.1f} 倍）")
    print("  ⚠️ 论文/README 里的 σ<0.4% 一律指**服务态口径**；换成硬地板口径会变成 ~0.7%，")
    print("     两者对「时间平移值不值得做」的结论方向一致，但数值不能混用。")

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

    # ⚠️ 这两句此前**写死**为「当前所有配置的 σ 都 <0.4%」，但与上面的表矛盾：
    #     「常开 + 不凑批 (B=1)」实测 12.29%，「完全断电」按构造就是 100%。
    #     真正成立、也正是本仓库论点所需的，是「**凑批之后**的常开配置 σ <0.4%」——
    #     那是能效最好的常开配置，也正是需要被撬动的那个。
    #     结论文本不能说得比表更满，故改为按实测值生成（scripts/formula_audit.py
    #     的 C1 检查专门守这一点）。
    batched = sigma_by_name[f"常开 + B={BATCH}"]
    duty = sigma_by_name["GPU 空闲占空比"]
    unb = sigma_by_name["常开 + 不凑批 (B=1)"]
    print(f"\n  → 要拿到 10% 以上，σ 必须 >{0.10 / (1 - c_s / c_bar):.0%}；"
          f"而**凑批后的常开** σ 只有 {batched:.2%}，GPU 空闲占空比也只有 {duty:.2%}。")
    print(f"     （不凑批 (B=1) 时 σ 是 {unb:.2%}，看着大得多，但那是**分母被撑大**的假象："
          f"其吞吐只有 B={BATCH} 的 {b1['tok_per_s'] / thr:.1%}，")
    print(f"       E/N 涨到 {configs[0][1]:.4f} J/tok。可搬移的绝对量并没有变多。）")
    print("     差距不在调度算法，在**standby 能不能被门控**。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
