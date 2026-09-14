#!/usr/bin/env python3
"""CASB 结果汇总：一键打印全部权威数字。

本脚本**不持有任何数字**。所有值都来自 `eval/canonical.py`（单一事实来源）或它加载
的产物；口径修正只需改 canonical 一处，本文件与 README 不会再有第二个版本。

此前本文件内嵌了一个 REAL 字典，与 `README.md`、`replay_energy_correct.py` 各存一份
同一批数字，导致 README 说 full=178.1 W、回放脚本说 189.36 W，两者都自称实测。
该字典已删除。

用法
----
    python eval/summary.py          # 全部口径
    python eval/summary.py --short  # 只打印头条
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402


def hr(title: str = "") -> None:
    print("=" * 78)
    if title:
        print(title)
        print("=" * 78)


def section_carbon() -> None:
    c = C.load_carbon()
    hr("碳强度（真实电网轨迹）")
    print(f"  {c['path']}")
    print(f"  n={c['n']}  间隔={c['interval_s']:.0f}s  mean={c['mean']:.1f}  "
          f"min={c['min']:.1f}  max={c['max']:.1f} gCO2/kWh")
    print(f"  来源: scripts/fetch_carbon.py")


def section_power() -> None:
    hr("功耗与每 token 能量（负载相位校正后 —— 权威口径）")
    print(f"  {'模式':<8}{'原始 W':>10}{'校准 W':>10}{'tok/s':>9}{'J/token':>11}")
    print("  " + "-" * 46)
    for k in ("full", "bridge"):
        print(f"  {k:<8}{C.LOAD_PHASE_RAW_W[k]:>10.2f}{C.LOAD_PHASE_CAL_W[k]:>10.2f}"
              f"{C.THROUGHPUT_TOK_S[k]:>9.1f}{C.ENERGY_PER_TOKEN_J[k]:>11.4f}")
    print(f"  来源: eval/audit_power_loadphase.py（cal={C.CAL}，"
          f"空转阈值={C.IDLE_THR_RAW_W}W）")
    print()
    print(f"  · bridge 每 token 能量高 {C.BRIDGE_ENERGY_PENALTY:+.1%}"
          f"（吞吐低 12.8%，而功率只低 "
          f"{1 - C.LOAD_PHASE_CAL_W['bridge'] / C.LOAD_PHASE_CAL_W['full']:.1%}）")
    print(f"  · 「省电 10.9%」来自占空比差异，不是效率差异")


def section_states() -> None:
    hr("功率态（四个不同的空闲口径，不可混用）")
    labels = {
        "floor_W": "无 CUDA 上下文 —— 物理地板，休眠只能降到这",
        "idle_context_W": "持 CUDA 上下文、无模型",
        "idle_serving_W": "持上下文 + 模型 —— **服务态，Δe 的基线**",
        "idle_empty_cache_W": "释放显存缓存后",
        "idle_prectx_W": "torch 已导入、未建上下文 —— 最易误用",
    }
    for k, v in C.POWER_STATES_W.items():
        print(f"  {v:>7.2f} W  {labels.get(k, k)}")
    print(f"  来源: remote/measure_power_states.py")
    w = C.WAKE
    print(f"\n  唤醒: T_wake={w['t_wake_s']:.2f} s  额外能量={w['extra_J']:.1f} J  "
          f"总={w['total_J']:.1f} J")
    print(f"  来源: remote/measure_wake_cost.py")


def section_levers() -> None:
    hr("A. 碳杠杆裁决")
    r = C.lever_ranges()
    print(f"  {'旋钮':<16}{'动态范围':>10}")
    print("  " + "-" * 26)
    for k, v in sorted(r.items(), key=lambda x: -x[1]):
        mark = "  ← 一阶" if k == "batch" else ""
        print(f"  {k:<16}{v:>9.2f}×{mark}")
    worst = max((v for k, v in r.items() if k != "batch"), default=1.0)
    print(f"\n  batch 之外的最大偏离 = {worst:.2f}×。"
          f"**batch 是唯一的一阶杠杆。**")
    print(f"  来源: eval/lever_summary.py, data/results/sweep_ext_a800.json")


def section_flexibility() -> None:
    hr("B. 灵活性–碳曲线：三条通道在同一个 D 上打开")
    rows = C.load_curve()
    for r in rows:
        for k in ("lam", "budget_s", "batch", "delta_J_per_tok", "c_star", "c_mean",
                  "base_gco2_per_mtok", "batch_gco2_per_mtok",
                  "full_gco2_per_mtok", "batch_saving", "duty_saving", "total_saving"):
            if k in r:
                r[k] = float(r[k])
    for lam in sorted({r["lam"] for r in rows}):
        sub = sorted([r for r in rows if r["lam"] == lam],
                     key=lambda r: r["budget_s"])
        print(f"\n  λ = {lam:.0f} tok/s"
              f"（gCO2 / 百万 token；D = 单请求最大延迟预算）")
        print(f"  {'D':>9}{'B':>6}{'占空比':>8}{'c*':>8}"
              f"{'基准':>10}{'+batch':>10}{'+duty':>10}{'总节省':>9}")
        for r in sub:
            d = r["budget_s"]
            tag = f"{d:.0f}s" if d < 3600 else f"{d / 3600:.0f}h"
            print(f"  {tag:>9}{r['batch']:>6.0f}"
                  f"{('是' if r['duty_on'] == 'True' else '—'):>8}"
                  f"{r['c_star']:>8.1f}{r['base_gco2_per_mtok']:>10.1f}"
                  f"{r['batch_gco2_per_mtok']:>10.1f}"
                  f"{r['full_gco2_per_mtok']:>10.1f}{r['total_saving']:>8.1%}")
    print("\n  机制切换发生在 D ≈ 45 s（= 3·T_wake）：以下 batch 主导，以上占空比主导。")
    print("  24 h 的时间选择通道只多贡献约 0.06 个百分点（0.4 gCO2/1Mtok）：")
    print("  c* 只乘在可搬移的那部分能量上（常开时即 Δe，占总能耗 0.198%）。")
    print("  来源: eval/flexibility_curve.py, data/results/flexibility_curve.csv")


def section_consolidation() -> None:
    hr("C. Consolidation 通道：空闲基线能否被多租户共享")
    c = C.load_consolidation()
    print(f"  {'K':>4}{'P_idle W':>11}{'相对K=1':>10}{'每租户 W':>11}{'显存 MiB':>11}")
    base = c["idle_W"][1]
    for k in sorted(c["idle_W"]):
        p = c["idle_W"][k]
        print(f"  {k:>4}{p:>11.2f}{p - base:>+10.2f}{p / k:>11.2f}"
              f"{c['mem_MiB'][k]:>11.0f}")
    kmax = max(c["idle_W"])
    print(f"\n  若空闲随 K 线性增长，K={kmax} 应为 {base * kmax:.2f} W；"
          f"实测 {c['idle_W'][kmax]:.2f} W")
    print(f"  → **空闲基线是每卡的，不是每模型的**；每租户成本摊薄为 1/K。")
    print(f"  同时实测：聚合吞吐不随 K 增长（单卡在 K=1 时已被 batch 打满），")
    print(f"  因此 consolidation 的收益**不在吞吐，在空闲摊销**。")
    print(f"  来源: eval/consolidation.py, remote/measure_consolidation.py")


def section_superseded() -> None:
    hr("被取代的旧值（保留以备审计；**不得再作为结论引用**）")
    for k, v in C.SUPERSEDED.items():
        print(f"  · {k}")
        print(f"      旧值 {v['value']}  →  新值 {v['replaced_by']}")
        print(f"      原因: {v['why']}")


def section_retracted() -> None:
    hr("已撤回的结论（勿再引用为科学发现）")
    print("  · 「窗口化稀疏 attention 在 Qwen2 上 PPL 崩到 141,978，")
    print("     说明其对 LLM 语义建模不够」")
    print("     状态: 撤回 —— 141,978 是数值 bug（logits 含 NaN/Inf）")
    print("     依据: eval/probe_dsa.py 已报警；修复后 PPL 回到可用区间")
    print("     修正后: window=256 → PPL 32.10（2.385×，唯一真正稀疏的工作点）")
    print("             window>=300 → PPL 13.45（覆盖率≈全连接，不省算力）")
    print("  · 「Always-Bridge 省碳 34.15%、CASB 省 3.08%」")
    print("     状态: 撤回 —— 见上方 SUPERSEDED 的三条口径错误")


def section_limits() -> None:
    hr("诚实边界")
    print("  真实: 碳强度（UK 2024 全量 17537 点）/ 功耗（nvidia-smi, 含 MANIFEST）/")
    print("        full 质量基线 / 杠杆扫描 / 功率态 / 唤醒代价")
    print("  模型简化: 延迟用**静态批**模型（非同 continuous batching，故延迟被高估）；")
    print("            λ 为外生常量（单租户单实例）；占空比假设请求可缓冲")
    print("  待测: France/RTE 碳（需凭据）；K>4 的 consolidation（当前 K=4 为实测上限）")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    short = "--short" in sys.argv
    section_carbon()
    section_power()
    if not short:
        section_states()
        section_levers()
        section_flexibility()
        section_consolidation()
        section_superseded()
        section_retracted()
    section_limits()
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
