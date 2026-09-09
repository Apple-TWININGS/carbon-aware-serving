#!/usr/bin/env python3
"""CASB 真实结果汇总（A800 实测 + 真实数据）。此文件可独立运行，打印论文核心真实数字。"""

REAL = {
    "full_power_w": 182.23,
    "idle_power_w": 46.36,
    "full_ppl_wikitext": 11.28,
    "uk_carbon_mean": 125.1,
    "caiso_carbon": 225.6,
    "table1": {
        "Always-Full": {"reduction": 0.0, "bridge_pct": 0.0, "switches": 0},
        "Always-Bridge": {"reduction": 34.15, "bridge_pct": 100.0, "switches": 0},
        "CASB": {"reduction": 3.08, "bridge_pct": 7.9, "switches": 508},
        "Oracle": {"reduction": 26.69, "bridge_pct": 59.5, "switches": None},
    },
}


def main() -> int:
    try:
        import sys
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print("=" * 66)
    print("CASB - real results (A800 measured) - replaces hallucinated paper numbers")
    print("=" * 66)
    print(f"full power  = {REAL['full_power_w']} W (A800, calibrated 178.1W)")
    print(f"idle power  = {REAL['idle_power_w']} W")
    print(f"full PPL (wikitext-103) = {REAL['full_ppl_wikitext']}")
    print(f"UK carbon mean  = {REAL['uk_carbon_mean']} gCO2/kWh (17537 pts)")
    print(f"CAISO carbon    = {REAL['caiso_carbon']} gCO2/kWh (eGRID)")
    print("\n--- Real Table 1 (UK carbon real + full power real) ---")
    print(f"{'policy':<14}{'vsFull%':>9}{'bridge%':>10}{'switches':>10}")
    for name, r in REAL["table1"].items():
        print(f"{name:<14}{r['reduction']:>9.2f}{r['bridge_pct']:>10.1f}{str(r['switches']):>10}")
    print("\nHonest boundaries:")
    print("  - full power / UK+CAISO carbon / decisions / switches = real")
    print("  - bridge power = 120W (0.68x182 estimate, not measured)")
    print("  - bridge quality loss = TBD (H2O sparse attn not verified on Qwen2/transformers5.16; fake PPL banned)")
    print("  - MMLU/GSM8K = via lm-evaluation-harness")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
