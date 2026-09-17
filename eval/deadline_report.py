#!/usr/bin/env python3
"""截止期扫描的读数表：把「选择真的发生了、但兑现不了」拆成可核对的数字。

存在理由
--------
`PAPER.md` §5.5 的表此前引用的是**修复前阈值**那一轮（碳阈值取在偏移口径的视界均值上，
修正记录见 `eval/canonical.py` 的 `DEADLINE_SWEEP`），因此论文里必须挂一条 caveat 说明「它会改变哪些
窗口打开」。现在同一窗口（偏移 746 h、6 模拟小时、240×、λ=4）已在**修复后**的口径上
重跑（`deadline_sweep_fixed.json`），本脚本就是它的读数表。

两件必须同时看的事
------------------
1. **选择是真的**：各臂在唤醒时刻选到的碳强度（token 加权）确实不同。
2. **兑现不了**：把各臂折算到**同一个 token 目标**之后，总能量与总碳几乎不动。

⚠️ 第 2 条必须用「总量 ÷ 目标 token」，**不能**用「总量 ÷ 已服务 token」：D 紧的臂
服务不完（完成率 <100%），分母变小会把「活儿没干完」记成「每 token 更贵」。
这是本仓库 §6.3 的自查项（看总量，不看每 token 均值）——它在这里第二次生效。

用法
----
    python eval/deadline_report.py
    python eval/deadline_report.py data/results/deadline_sweep_fixed.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = ROOT / "data/results/deadline_sweep_fixed.json"


def load(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"产物不存在：{path}\n（先跑 remote/sweep_deadlines.py 并取回；"
                         f"本脚本**不编数字**）")
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(doc.get("runs"), list) or not doc["runs"]:
        raise SystemExit(f"{path} 里没有 runs（schema 变了？）；本脚本不猜")
    return doc


def wake_carbon(run: dict) -> float:
    """token 加权的唤醒碳强度（与远端正表同口径）。"""
    tot = sum(c["tokens"] for c in run["cycle_detail"])
    if not tot:
        return float("nan")
    return sum(c["tokens"] * c["carbon_at_wake"] for c in run["cycle_detail"]) / tot


def rows(doc: dict) -> list[dict]:
    out = []
    for r in doc["runs"]:
        p = r["projected"]
        served, target = r["tokens_served"], r["tokens_target"]
        out.append({
            "name": r["_name"], "D_h": r["_deadline_h"],
            "windows": r.get("cycles"), "served": served, "target": target,
            "completion": served / target if target else float("nan"),
            "J_per_tok": p["J_per_token"], "gco2_per_mtok": p["gco2_per_mtok"],
            "wake_carbon": wake_carbon(r),
            "E_total_J": p["E_total_J"], "E_active_J": p["E_active_J"],
            "E_idle_J": p["E_idle_J"], "on_real_s": p["on_real_s"],
            # 折算到**同一 token 目标**：这才是可比的量（见模块 docstring）
            "J_per_target_tok": p["E_total_J"] / target if target else float("nan"),
            "gco2_per_target_tok": (p["gco2_per_mtok"] * served / target
                                    if target else float("nan")),
            "active_share": (p["E_active_J"] / p["E_total_J"]
                             if p["E_total_J"] else float("nan")),
        })
    out.sort(key=lambda x: (x["D_h"], x["name"]))
    return out


def spread(vals: list[float]) -> float:
    v = [x for x in vals if x == x]
    return (max(v) / min(v) - 1.0) if len(v) > 1 and min(v) > 0 else float("nan")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ARTIFACT
    doc = load(path)
    rs = rows(doc)

    print("=" * 108)
    print("截止期扫描（修复后碳阈值口径）—— 选择是真的，兑现不了")
    print("=" * 108)
    print(f"产物       {path}")
    print(f"配置       偏移 {doc.get('trace_offset_h')} h，视界 {doc.get('horizon_h')} h，"
          f"压缩 {doc.get('compression')}×，λ={doc.get('lam')} tok/s")
    print(f"碳口径     {rs[0]['name'] and doc['runs'][0].get('carbon_basis')}"
          f"；阈值 q={doc['runs'][0].get('carbon_q')}"
          f" → {doc['runs'][0].get('carbon_threshold'):.1f} gCO2/kWh"
          f"（视界均值 {doc['runs'][0].get('carbon_mean'):.1f}）")

    print("\n[表] 每条臂的实测（按已服务 token 的均值 **不可比**，见右侧两列归一化值）")
    hdr = (f"  {'配置':>10}{'D(h)':>6}{'窗口':>6}{'token':>9}{'完成率':>9}"
           f"{'ON(s)':>8}{'J/tok':>10}{'gCO2/Mtok':>11}{'唤醒碳':>9}"
           f"{'J/目标tok':>11}{'gCO2/目标tok':>13}{'活跃占比':>10}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in rs:
        print(f"  {r['name']:>10}{r['D_h']:>6g}{r['windows']:>6}{r['served']:>9}"
              f"{r['completion']:>9.1%}{r['on_real_s']:>8.1f}"
              f"{r['J_per_tok']:>10.4f}{r['gco2_per_mtok']:>11.2f}"
              f"{r['wake_carbon']:>9.1f}{r['J_per_target_tok']:>11.4f}"
              f"{r['gco2_per_target_tok']:>13.2f}{r['active_share']:>10.2%}")

    print("\n[不变量] 折算到同一 token 目标之后（这才是可比的量）")
    print(f"  总能量    {min(r['J_per_target_tok'] for r in rs):.4f} … "
          f"{max(r['J_per_target_tok'] for r in rs):.4f} J/token "
          f"→ 散布 **{spread([r['J_per_target_tok'] for r in rs]):.2%}**")
    print(f"  总碳      {min(r['gco2_per_target_tok'] for r in rs):.2f} … "
          f"{max(r['gco2_per_target_tok'] for r in rs):.2f} gCO2/1Mtok "
          f"→ 散布 **{spread([r['gco2_per_target_tok'] for r in rs]):.2%}**")
    print(f"  唤醒碳    {min(r['wake_carbon'] for r in rs):.1f} … "
          f"{max(r['wake_carbon'] for r in rs):.1f} gCO2/kWh "
          f"→ 散布 **{spread([r['wake_carbon'] for r in rs]):.2%}**（选择确实发生了）")
    print(f"  窗口数    {min(r['windows'] for r in rs)} … {max(r['windows'] for r in rs)}"
          f"（{max(r['windows'] for r in rs) / max(min(r['windows'] for r in rs), 1):.1f}×）"
          f"   ON 时长 {min(r['on_real_s'] for r in rs):.1f} … "
          f"{max(r['on_real_s'] for r in rs):.1f} s")

    idles = {round(r["E_idle_J"], 3) for r in rs}
    print(f"\n[结构性事实] 各臂的地板能量："
          + ("**逐条完全相同**" if len(idles) == 1 else f"**不相同**（{sorted(idles)}）")
          + f" —— {sorted(idles)[0] / 3.6e6:.4f} kWh，按视界计费，与策略无关。")
    print(f"  可搬移的活跃能量占比："
          f"{min(r['active_share'] for r in rs):.2%} … "
          f"{max(r['active_share'] for r in rs):.2%}"
          f" —— 这就是 σ 在这一工作点上的大小。")

    tight = [r for r in rs if r["D_h"] <= 1.0]
    if tight:
        print("\n[代价] 把截止期收紧确实让选择变强，但它买到的是**别的**东西：")
        for r in tight:
            base = min(rs, key=lambda x: x["wake_carbon"])
            print(f"  D={r['D_h']:g}h：窗口 {r['windows']}，ON {r['on_real_s']:.1f} s，"
                  f"唤醒碳 {r['wake_carbon']:.1f}"
                  f"（比碳盲低 {(1 - r['wake_carbon'] / max(x['wake_carbon'] for x in rs if x['name'] == 'duty')):.2%}），"
                  f"但完成率 {r['completion']:.1%}"
                  + ("（**活儿没干完**，选择优势有一部分是未付的工作）"
                     if r["completion"] < 0.995 else ""))
            del base
    print("\n⚠️ 本表只含 GPU 卡功率（主机功耗未测，E2 的题目）；"
          "「活跃占比」是 E_active/E_total 的实测比，即该工作点上的 σ。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
