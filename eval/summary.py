#!/usr/bin/env python3
"""CASB 真实结果汇总（A800 实测 + 真实数据）。此文件可独立运行，打印论文核心真实数字。

涵盖：真实碳强度、功耗、质量（PPL/MMLU）、Table 1（含功耗假设与复算）、
DSA-bridge（省功率/速度/**每 token 能量**）。

诚实标注边界（真实 / 估算 / 已更正 / 待测）。
"""

REAL = {
    "carbon": {"uk_mean": 125.1, "caiso": 225.6, "uk_pts": 17537},
    "power": {"full_calibrated_W": 178.1, "idle_W": 46.36, "full_raw_W": 182.23},

    # Table 1 由 eval/replay_policy.py 产出。其默认 bridge 功耗是**估算值**，
    # 因此这里的 reduction 是"估算口径"；下面另给实测口径的复算结果。
    "table1_power_assumption": {"full_W": 182.23, "bridge_W": 120.0,
                                "bridge_is_measured": False},
    "table1": {
        "Always-Full": {"reduction": 0.0, "bridge_pct": 0.0, "switches": 0},
        "Always-Bridge": {"reduction": 34.15, "bridge_pct": 100.0, "switches": 0},
        "FixedPeriod-4": {"reduction": 17.07, "bridge_pct": 50.0, "switches": 8768},
        "CASB": {"reduction": 3.08, "bridge_pct": 7.9, "switches": 508},
        "Oracle": {"reduction": 7.46, "bridge_pct": 40.5, "switches": None},
    },
    # 用**实测** bridge 功耗重跑同一条真实 UK 碳曲线（--power-bridge 158.7）
    "table1_measured_power": {
        "full_182.23_bridge_158.7": {"Always-Bridge": 12.91, "CASB": 1.17, "Oracle": 2.82},
        "full_178.1_calibrated": {"Always-Bridge": 10.89, "CASB": 0.98, "Oracle": 2.38},
    },

    "quality_full": {
        "ppl_wikitext": 11.28,
        "mmlu": {"humanities": 0.6991, "other": 0.6338, "social": 0.7783, "stem": 0.6375},
    },

    "dsa_bridge": {
        "power_calibrated_W": 158.7,
        "tokens_per_s": 43.5,
        "perf_per_watt": 0.274,
        "energy_per_token_J": 3.6483,          # 158.7 / 43.5
        "vs_full": {"power_saving_pct": 10.9, "speed_drop_pct": 12.8,
                    "perf_per_watt_full": 0.280,
                    "energy_per_token_full_J": 3.5698,   # 178.1 / 49.9
                    "energy_per_token_change_pct": +2.2},
        "note": ("DSA-Triton 融合 kernel：省**功率** 10.9%，但慢 12.8%，"
                 "因此**每 token 能量反而高 2.2%**。对固定工作量不省能量 —— "
                 "这才是 CASB 省碳只有 ~1% 的原因。"),
    },

    # 已撤回的结论（务必保留，避免再次被当成科学发现引用）
    "retracted": {
        "claim": "窗口化稀疏 attention 在 Qwen2 上 PPL 崩到 141,978，"
                 "说明其对 LLM 语义建模不够",
        "status": "撤回：141,978 是数值 bug（logits 含 NaN/Inf），非质量测量结果",
        "evidence": "eval/probe_dsa.py 已报警；修复后 PPL 回到可用区间",
        "corrected_curve": {
            "window=128": "PPL 14,629（边界 bug）",
            "window=256": "PPL 32.10（2.385×）—— 唯一真正稀疏的工作点",
            "window>=300": "PPL 13.45（1.000×）—— 覆盖率≈全连接，不省算力",
        },
    },
}


def main() -> int:
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    c, p, q = REAL["carbon"], REAL["power"], REAL["quality_full"]
    print("=" * 74)
    print("CASB 真实结果汇总（A800 实测）")
    print("=" * 74)
    print(f"[碳] UK mean={c['uk_mean']} gCO2/kWh ({c['uk_pts']}点) | CAISO={c['caiso']}")
    print(f"[功耗] full={p['full_raw_W']}W (校准{p['full_calibrated_W']}W) | idle={p['idle_W']}W")
    print(f"[质量full] PPL(wikitext)={q['ppl_wikitext']} | "
          f"MMLU: hum={q['mmlu']['humanities']} other={q['mmlu']['other']} "
          f"social={q['mmlu']['social']} stem={q['mmlu']['stem']}")

    a = REAL["table1_power_assumption"]
    print(f"\n--- Table 1（⚠️ 使用**估算**的 bridge 功耗 {a['bridge_W']}W，非实测）---")
    print(f"{'policy':<14}{'vsFull%':>9}{'bridge%':>10}{'switches':>10}")
    for name, r in REAL["table1"].items():
        print(f"{name:<14}{r['reduction']:>9.2f}{r['bridge_pct']:>10.1f}"
              f"{str(r['switches']):>10}")
    print("\n--- Table 1 复算：换用**实测** bridge 功耗 158.7W（同一真实 UK 曲线）---")
    for k, v in REAL["table1_measured_power"].items():
        print(f"  {k:<28} Always-Bridge {v['Always-Bridge']:>5.2f}%  "
              f"CASB {v['CASB']:>5.2f}%  Oracle {v['Oracle']:>5.2f}%")
    print("  → 摘要里的 3.08% 应改为 ≈1%（实测功耗口径）")

    d = REAL["dsa_bridge"]
    v = d["vs_full"]
    print("\n--- DSA-bridge（稀疏 bridge）---")
    print(f"  功耗 {d['power_calibrated_W']}W | 速度 {d['tokens_per_s']} tok/s | "
          f"perf-per-watt {d['perf_per_watt']}")
    print(f"  相对 full: 省功率 {v['power_saving_pct']}% | 速度 -{v['speed_drop_pct']}%")
    print(f"  ⚠️ 每 token 能量: full {v['energy_per_token_full_J']} J/token "
          f"vs bridge {d['energy_per_token_J']} J/token → "
          f"**+{v['energy_per_token_change_pct']}%（更高）**")
    print(f"  注: {d['note']}")

    r = REAL["retracted"]
    print("\n--- 已撤回的结论（勿再引用为科学发现）---")
    print(f"  · {r['claim']}")
    print(f"  · {r['status']}")
    print(f"  · 依据: {r['evidence']}")
    print("  · 修正后曲线:")
    for k, val in r["corrected_curve"].items():
        print(f"      {k:<14} {val}")

    print("\n--- 诚实边界 ---")
    print("  · 真实: 碳强度(UK 17537点) / 功耗(含 MANIFEST) / full 质量基线 / "
          "DSA-Triton 省功率与吞吐")
    print("  · 估算: Table 1 的 bridge 功耗(120W) —— 已给出实测口径复算")
    print("  · 已更正: 「PPL 崩到 141,978」是数值 bug，相关断言已撤回")
    print("  · 待测: DSA-SDPA 的 157.5W 无原始日志 / bridge 在同负载下的每 token 能量 / "
          "France 碳(需凭据)")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
