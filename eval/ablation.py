#!/usr/bin/env python3
"""CASB 参数消融扫描 —— 用真实碳强度算出真实的可调参数影响（论文 §7.5 真实版）。

论文 §7.5 有三个消融维度：阈值 (th_low, th_high)、EMA α、drift budget (decay, recover)。
这些指标（减排%、切换频率、Full:Bridge 比例）由 **策略 + 真实碳强度** 直接算出，
**不依赖功耗/质量实测** —— 因此现在就能产出真实数字。

输出列：
  - reduction_vs_full_pct：真实（相对 Always-Full 的减排）
  - switches / bridge_ratio_pct：真实
  - perplexity_gap：**待测**（需 A800 真实 bridge 质量评测），列中留空，绝不编造。

用法：
  python eval/ablation.py --carbon data/carbon/uk_2024_full.csv \
      --out data/results/ablation_threshold.csv --axis threshold
  --axis 可选：threshold | ema | drift
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from casb.policy import CarbonAwarePolicy, PolicyConfig  # noqa: E402

# 与 replay_policy 相同的每模式功耗（默认值，真实/可注）
DEFAULT_POWER = {"full": 208.3, "bridge": 190.0}


def load_carbon(path: str) -> list[float]:
    seq = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            v = r.get("carbon_intensity_gco2_kwh")
            if v:
                seq.append(float(v))
    return seq


def run_casb(carbon, cfg, power):
    """跑 CASB 策略，返回 (gco2e, n_full, n_bridge, switches)。"""
    pol = CarbonAwarePolicy(cfg)
    dt_hr = 0.5
    modes = [pol.update(c) for c in carbon]
    g = sum(power[m.mode] * c * dt_hr for m, c in zip(modes, carbon))
    full_g = sum(power["full"] * c * dt_hr for c in carbon)  # Always-Full
    n_full = sum(1 for m in modes if m.mode == "full")
    n_bridge = len(modes) - n_full
    sw = sum(1 for i in range(1, len(modes)) if modes[i].mode != modes[i - 1].mode)
    reduction = 100 * (full_g - g) / full_g if full_g else 0.0
    return reduction, sw, n_full, n_bridge


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    p = argparse.ArgumentParser(description="CASB 参数消融（真实碳强度）")
    p.add_argument("--carbon", required=True)
    p.add_argument("--axis", default="threshold", choices=["threshold", "ema", "drift"])
    p.add_argument("--out", default="data/results/ablation.csv")
    p.add_argument("--power-full", type=float, default=DEFAULT_POWER["full"])
    p.add_argument("--power-bridge", type=float, default=DEFAULT_POWER["bridge"])
    args = p.parse_args()

    carbon = load_carbon(args.carbon)
    power = {"full": args.power_full, "bridge": args.power_bridge}

    # 标定参数集（真实数据分位数做基准，覆写论文幻觉默认）
    s = sorted(carbon)
    q40 = s[int(0.4 * len(s))]
    q90 = s[int(0.9 * len(s))] if len(s) > 1 else s[0]
    base_cfg = dict(th_low=q40, th_high=q90, ema_alpha=0.3,
                    drift_init=0.5, drift_decay=0.02, drift_recover=0.95)
    print(f"[carbon] n={len(carbon)} mean={sum(carbon)/len(carbon):.1f} "
          f"q40={q40:.1f} q90={q90:.1f}", file=sys.stderr)

    rows = []
    if args.axis == "threshold":
        for lo in [q40 * 0.7, q40, q40 * 1.3, 200.0]:
            for hi in [q90 * 0.8, q90, q90 * 1.2, 400.0]:
                cfg = PolicyConfig(**{**base_cfg, "th_low": lo, "th_high": hi})
                red, sw, nf, nb = run_casb(carbon, cfg, power)
                rows.append({"th_low": round(lo, 1), "th_high": round(hi, 1),
                             "reduction": round(red, 2), "switches": sw,
                             "bridge_ratio": round(100 * nb / (nf + nb), 1),
                             "perplexity_gap": ""})  # 待测
    elif args.axis == "ema":
        for alpha in [0.1, 0.3, 0.5, 1.0]:
            cfg = PolicyConfig(**{**base_cfg, "ema_alpha": alpha})
            red, sw, nf, nb = run_casb(carbon, cfg, power)
            rows.append({"alpha": alpha, "reduction": round(red, 2), "switches": sw,
                         "bridge_ratio": round(100 * nb / (nf + nb), 1), "perplexity_gap": ""})
    else:  # drift
        for dec in [0.01, 0.02, 0.05, 0.10]:
            for rec in [0.90, 0.95, 0.98]:
                cfg = PolicyConfig(**{**base_cfg, "drift_decay": dec, "drift_recover": rec})
                red, sw, nf, nb = run_casb(carbon, cfg, power)
                rows.append({"drift_decay": dec, "drift_recover": rec,
                             "reduction": round(red, 2), "switches": sw,
                             "bridge_ratio": round(100 * nb / (nf + nb), 1), "perplexity_gap": ""})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"[ablation:{args.axis}] 真实减排/切换频率（perplexity_gap 待 A800 实测）")
    print("=" * 72)
    for r in rows:
        keys = [k for k in r if k not in ("reduction", "switches", "bridge_ratio", "perplexity_gap")]
        label = " ".join(f"{k}={r[k]}" for k in keys)
        print(f"  {label:32s}  red={r['reduction']:>6.2f}%  sw={r['switches']:>5}  "
              f"bridge={r['bridge_ratio']:>5.1f}%  ppl_gap={'待测'}")
    print(f"[write] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
