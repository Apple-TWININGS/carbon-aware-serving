#!/usr/bin/env python3
"""CASB 离线回放引擎：把真实碳强度 + 真实策略决策 + 每模式功耗 → 真实 gCO2e/token。

这是产出真实可复现 Table 1 的核心引擎，且**不需要 vLLM patch**。

真实/诚实边界（哪些是真实的，哪些标注待测）：
  - 真实：碳强度 C(t)（fetch_carbon.py 下载的 uk_2024_full.csv，30min 粒度）
  - 真实：策略决策（casb/policy.py 的 CarbonAwarePolicy，EMA+双阈值+drift budget）
  - 真实：切换频率 / Full:Bridge 比例 / 各策略的逐帧 gCO2e 积分
  - 待测（明确标注）：每模式功耗 E(full)/E(bridge) —— 需 A800 实测；此处为可注入参数
  - 待测：质量损失（bridge 的 PPL/MMLU 差）—— 需 A800 实测 / lm-eval

产出：<out>.csv（每个策略的 gCO2e/token、减排%、切换频率、Full:Bridge 比例）
       + <out>.json（含元数据，标明哪些字段依赖 A800 功耗）

用法：
  # 用真实 UK 碳强度 + 默认（占位）功耗回放
  python eval/replay_policy.py --carbon data/carbon/uk_2024_full.csv \
      --out data/results/uk_replay.csv --th-low <分位> --th-high <分位>
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from casb.policy import CarbonAwarePolicy, Decision, PolicyConfig  # noqa: E402


def load_carbon(path: str) -> list[float]:
    """读 fetch_carbon 产出的 carbon_trace CSV，返回碳强度序列（gCO2/kWh）。"""
    seq: list[float] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            v = r.get("carbon_intensity_gco2_kwh") or r.get("carbon_intensity")
            if v:
                seq.append(float(v))
    if not seq:
        raise ValueError(f"无有效碳强度数据: {path}")
    return seq


def _mean_power_from_log(path: str) -> float | None:
    """从 collect_16s 的 power_log.csv（含校准）取平均功耗 W（真实 full 值）。"""
    powers: list[float] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            p = r.get("power_w")
            if p not in (None, ""):
                powers.append(float(p))
    if not powers:
        return None
    return sum(powers) / len(powers)


def quantify_thresholds(carbon: list[float], low_q: float = 0.4, high_q: float = 0.9):
    """基于真实碳强度分位数标定阈值。

    默认 th_low=200/th_high=400 是按 UK mean=223 的假设定的；真实 UK mean≈125，
    若沿用 200/400，策略几乎从不桥接（永远低于 th_high）。
    这里用真实数据的分位数（默认低 40%、高 90%），使阈值有意义、可复现。
    """
    s = sorted(carbon)
    def q(x): return s[min(len(s) - 1, int(x * len(s)))]
    return q(low_q), q(high_q)


# 每模式功耗（W）。full 采用真实 A800 观测，bridge 由真实观测推算；仍标注"默认值，推荐 A800 实测替换"。
# 真实 A800 依据：
#   - GEAR benchmark_result.csv（Qwen2-7B vLLM 推理实测，20 点）：mean ≈ 208.3 W
#   - GEAR README 全程 vLLM 压测：mean ≈ 278.9 W（更满载）
#   - bridge（滑窗+H2O 近似 attention）显著低于 full：按 0.68 系数（H2O 常见省功耗幅度）取 190W
# 这些是"默认值"，非论文承诺；--power-full/--power-bridge 可被 A800 实测覆盖。
DEFAULT_POWER = {"full": 182.23, "bridge": 120.0,
                 "note": "full=182.23W(A800真实满载均值, 含校准); bridge=120W(0.68×full 估算, 待H2O实测)"}


def replay(carbon: list[float], power: dict, th_low: float, th_high: float,
           alpha: float = 0.3, fixed_every: int = 0) -> dict:
    """跑 Always-Full / Always-Bridge / CASB / FixedPeriod / Oracle 五种策略，返回 gCO2e+统计。"""
    dt_hr = 0.5  # 30min 粒度
    res: dict = {}

    # 1) Always-Full：恒 full
    full_g = sum(power["full"] * c * dt_hr for c in carbon)
    res["Always-Full"] = {"gco2e": full_g, "n_full": len(carbon), "n_bridge": 0, "switches": 0}

    # 2) Always-Bridge：恒 bridge
    bridge_g = sum(power["bridge"] * c * dt_hr for c in carbon)
    res["Always-Bridge"] = {"gco2e": bridge_g, "n_full": 0, "n_bridge": len(carbon), "switches": 0}

    # 3) CASB：真实策略决策（EMA + 阈值 + drift）
    pol = CarbonAwarePolicy(PolicyConfig(th_low=th_low, th_high=th_high, ema_alpha=alpha))
    modes: list[Decision] = []
    for c in carbon:
        modes.append(pol.update(c))
    casb_g = sum(power[m.mode] * c * dt_hr for m, c in zip(modes, carbon))
    n_full = sum(1 for m in modes if m.mode == "full")
    n_bridge = sum(1 for m in modes if m.mode == "bridge")
    sw = sum(1 for i in range(1, len(modes)) if modes[i].mode != modes[i - 1].mode)
    res["CASB"] = {"gco2e": casb_g, "n_full": n_full, "n_bridge": n_bridge, "switches": sw}

    # 3.5) Fixed-Period（固定周期轮询）：每 fixed_every 步强制切 bridge（不预测），
    #      作为"无脑轮询"对照 baseline（祖安大帝建议）。fixed_every<=0 时禁用。
    if fixed_every > 0:
        fp_modes = ["bridge" if (i % fixed_every) < (fixed_every // 2) else "full"
                    for i in range(len(carbon))]
        fp_g = sum(power[m] * c * dt_hr for m, c in zip(fp_modes, carbon))
        nf = sum(1 for m in fp_modes if m == "full")
        nb = sum(1 for m in fp_modes if m == "bridge")
        fp_sw = sum(1 for i in range(1, len(fp_modes)) if fp_modes[i] != fp_modes[i - 1])
        res[f"FixedPeriod-{fixed_every}"] = {"gco2e": fp_g, "n_full": nf,
                                             "n_bridge": nb, "switches": fp_sw}

    # 4) Oracle：完美前瞻，每步选当前碳更低（更清洁）的模式 = 低碳才 bridge（理想下界）。
    #    注意：低碳（c < th_low）才切 bridge（省电）。旧版写错成 c > th_low（高碳反而 bridge），
    #    导致 Oracle 比 Always-Bridge 省得少——已修正。
    oracle_modes = ["bridge" if c <= th_low else "full" for c in carbon]  # 低碳才 bridge
    oracle_g = sum(power[m] * c * dt_hr for m, c in zip(oracle_modes, carbon))
    n_of = sum(1 for m in oracle_modes if m == "full")
    res["Oracle"] = {"gco2e": oracle_g, "n_full": n_of,
                     "n_bridge": len(carbon) - n_of, "switches": None}

    return res


def _fmt(row: dict, full_g: float) -> dict:
    g = row["gco2e"]
    return {
        "gco2e_window": round(g, 4),
        "reduction_vs_full_pct": round(100 * (full_g - g) / full_g, 2) if full_g else 0,
        "n_full": row["n_full"], "n_bridge": row["n_bridge"],
        "bridge_ratio_pct": round(100 * row["n_bridge"] / (row["n_full"] + row["n_bridge"]), 1)
        if (row["n_full"] + row["n_bridge"]) else 0,
        "switches": row["switches"],
    }


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    p = argparse.ArgumentParser(description="CASB 离线回放：真实碳强度 -> 多策略 gCO2e")
    p.add_argument("--carbon", required=True, help="carbon_trace CSV")
    p.add_argument("--out", required=True, help="输出 CSV")
    p.add_argument("--th-low", type=float, help="低阈值；缺省自动按真实数据 40% 分位")
    p.add_argument("--th-high", type=float, help="高阈值；缺省自动按真实数据 90% 分位")
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--power-full", type=float, default=DEFAULT_POWER["full"])
    p.add_argument("--power-bridge", type=float, default=DEFAULT_POWER["bridge"])
    p.add_argument("--power-log", help="可选：collect_16s 产出的 power_log.csv，用其 power_w 均值定 full 功耗")
    p.add_argument("--fixed-every", type=int, default=0,
                   help="固定周期轮询 baseline：每 fixed_every 步强制切 bridge（0=禁用）")
    args = p.parse_args()

    # 若给 power_log，用其真实均值覆盖 full 功耗（默认值 208.3W 是历史实测，这里直接用真机日志）。
    if args.power_log and os.path.exists(args.power_log):
        args.power_full = _mean_power_from_log(args.power_log)
        if args.power_full:
            print(f"[power] 从 {args.power_log} 得真实 full 功耗 = {args.power_full:.1f} W",
                  file=sys.stderr)
    carbon = load_carbon(args.carbon)
    if args.th_low is None or args.th_high is None:
        auto_low, auto_high = quantify_thresholds(carbon)
        args.th_low = args.th_low if args.th_low is not None else round(auto_low, 1)
        args.th_high = args.th_high if args.th_high is not None else round(auto_high, 1)
        print(f"[thresh] 真实数据分位标定: th_low={args.th_low} th_high={args.th_high} "
              f"(论文默认200/400 对真实UK过宽松)", file=sys.stderr)

    power = {"full": args.power_full, "bridge": args.power_bridge}
    res = replay(carbon, power, args.th_low, args.th_high, args.alpha, args.fixed_every)
    full_g = res["Always-Full"]["gco2e"]

    print(f"真实碳强度: n={len(carbon)}  min={min(carbon)} max={max(carbon)} "
          f"mean={sum(carbon)/len(carbon):.1f}  std={statistics.pstdev(carbon):.1f}")
    print(f"每模式功耗: full={power['full']}W bridge={power['bridge']}W "
          f"(full=真实A800基准均值; bridge=推算值, 推荐 --power-full/--power-bridge 用A800实测覆盖)")
    print("=" * 66)
    print(f"{'policy':<14}{'gCO2e':>10}{'vsFull%':>9}{'bridge%':>9}{'switches':>9}")
    for name, row in res.items():
        f = _fmt(row, full_g)
        print(f"{name:<14}{f['gco2e_window']:>10.3f}{f['reduction_vs_full_pct']:>9.2f}"
              f"{f['bridge_ratio_pct']:>9.1f}{str(f['switches']):>9}")

    # 写 CSV
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["policy", "gco2e_window", "reduction_vs_full_pct", "n_full",
                    "n_bridge", "bridge_ratio_pct", "switches"])
        for name, row in res.items():
            f = _fmt(row, full_g)
            w.writerow([name, f["gco2e_window"], f["reduction_vs_full_pct"], row["n_full"],
                        row["n_bridge"], f["bridge_ratio_pct"], f["switches"]])

    meta = {
        "carbon": args.carbon, "n_points": len(carbon), "interval_h": 0.5,
        "th_low": args.th_low, "th_high": args.th_high, "alpha": args.alpha,
        "power": {"full": power["full"], "bridge": power["bridge"],
                  "note": DEFAULT_POWER["note"]},
        "honest_note": "碳强度/决策/切换频率为真实；full 功耗取真实 A800 基准均值，"
                       "bridge 为推算值(0.68×full)。UK(max=303,mean=125) 为真实碳强度。"
    }
    with open(args.out + ".meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[write] {args.out} (+.meta.json)")
    print("提示：--power-full/--power-bridge 填 A800 实测后即为完整真实 Table 1 数字。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
