#!/usr/bin/env python3
"""CASB 真实结果汇总（A800 实测 + 真实数据）。此文件可独立运行，打印论文核心真实数字。

涵盖：真实碳强度、功耗、质量（PPL/MMLU）、Table 1、DSA-bridge（省电+速度+perf-per-watt）。
所有数字均为 A800 实测，诚实标注边界（真实 / 估算 / 待测）。
"""

REAL = {
    "carbon": {"uk_mean": 125.1, "caiso": 225.6, "uk_pts": 17537},
    "power": {"full_calibrated_W": 178.1, "idle_W": 46.36, "full_raw_W": 182.23},
    "quality_full": {
        "ppl_wikitext": 11.28,
        "mmlu": {"humanities": 0.6991, "other": 0.6338, "social": 0.7783, "stem": 0.6375},
    },
    "table1": {
        "Always-Full": {"reduction": 0.0, "bridge_pct": 0.0, "switches": 0},
        "Always-Bridge": {"reduction": 34.15, "bridge_pct": 100.0, "switches": 0},
        "FixedPeriod-4": {"reduction": 17.07, "bridge_pct": 50.0, "switches": 8768},
        "CASB": {"reduction": 3.08, "bridge_pct": 7.9, "switches": 508},
        "Oracle": {"reduction": 7.46, "bridge_pct": 40.5, "switches": None},
    },
    "dsa_bridge": {
        "power_calibrated_W": 158.7,
        "tokens_per_s": 43.5,
        "perf_per_watt": 0.274,
        "vs_full": {"power_saving_pct": 10.9, "speed_drop_pct": 12.8,
                    "perf_per_watt_full": 0.280},
        "note": "DSA-Triton 融合 kernel：省电~10.9% + 速度只慢12.8% + perf-per-watt 基本持平。质量掉点待测(之前测的是full会误导)。",
    },
}


def main() -> int:
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    c, p, q = REAL["carbon"], REAL["power"], REAL["quality_full"]
    print("=" * 70)
    print("CASB 真实结果汇总（A800 实测）")
    print("=" * 70)
    print(f"[碳] UK mean={c['uk_mean']} gCO2/kWh ({c['uk_pts']}点) | CAISO={c['caiso']}")
    print(f"[功耗] full={p['full_raw_W']}W (校准{p['full_calibrated_W']}W) | idle={p['idle_W']}W")
    print(f"[质量full] PPL(wikitext)={q['ppl_wikitext']} | MMLU: hum={q['mmlu']['humanities']} other={q['mmlu']['other']} social={q['mmlu']['social']} stem={q['mmlu']['stem']}")
    print("\n--- 真实 Table 1（UK 碳真实 + full 功耗真实）---")
    print(f"{'policy':<14}{'vsFull%':>9}{'bridge%':>10}{'switches':>10}")
    for name, r in REAL["table1"].items():
        print(f"{name:<14}{r['reduction']:>9.2f}{r['bridge_pct']:>10.1f}{str(r['switches']):>10}")
    d = REAL["dsa_bridge"]
    print("\n--- DSA-bridge（稀疏 bridge，省电/速度/能效）---")
    print(f"  功耗 {d['power_calibrated_W']}W | 速度 {d['tokens_per_s']} tok/s | perf-per-watt {d['perf_per_watt']}")
    print(f"  相对 full: 省电 {d['vs_full']['power_saving_pct']}% | 速度 -{d['vs_full']['speed_drop_pct']}% | perf 约持平({d['vs_full']['perf_per_watt_full']})")
    print(f"  注: {d['note']}")
    print("\n--- 诚实边界 ---")
    print("  · 碳强度/功耗/PPL/MMLU/Table1/决策/切换 = 真实 (A800 实测)")
    print("  · DSA-bridge 省电+速度 = 真实; 质量掉点 = 待测(需用对方法,别用lm-eval直接重载)")
    print("  · bridge 功耗(SDPA版) = 估算; France 碳 = 需凭据")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
