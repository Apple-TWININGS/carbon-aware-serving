#!/usr/bin/env python3
"""异质 deadline 对照：急/慢分流的策略是否解耦了「等低碳」与「摊薄冷启动」？

假设来源
--------
第 3 轮的截止期扫描发现「碳选择与总账反向」：D 越小，唤醒碳强度选得越好，
但总 gCO2/token 更差。机制是**同一批工作既要等低碳、又要摊薄冷启动**。

若把到达分成急件（deadline 短）与慢件（deadline 长），并在急件驱动的唤醒上
**只放急件**、把慢件留在队列里继续攒，两者就有机会解耦。

本脚本把三档配置的账目并排。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAGS = ["homog", "hetero30", "hetero50"]
LABEL = {"homog": "均质(基线)", "hetero30": "30% 急件", "hetero50": "50% 急件"}


def main() -> int:
    print("=" * 84)
    print("异质 deadline 对照（同轨迹窗口：偏移 746h，6 模拟小时，λ=4）")
    print("=" * 84)
    print(f"  {'配置':<12}{'窗口':>6}{'token':>9}{'完成率':>8}"
          f"{'J/token':>10}{'gCO2/1Mtok':>12}{'加权唤醒碳':>11}{'最大批':>9}")
    print("  " + "-" * 78)

    rows = {}
    for tag in TAGS:
        p = ROOT / f"data/results/hetero_{tag}.json"
        if not p.exists():
            print(f"  {LABEL[tag]:<12} (缺凭据)")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        cyc = d["cycle_detail"]
        wakes = [c["carbon_at_wake"] for c in cyc]
        toks = [c["tokens"] for c in cyc]
        wt = sum(a * b for a, b in zip(wakes, toks)) / sum(toks)
        proj = d["projected"]
        rows[tag] = {"d": d, "wt": wt, "max_batch": max(toks),
                     "wakes": wakes, "toks": toks}
        print(f"  {LABEL[tag]:<12}{len(cyc):>6}{d['tokens_served']:>9}"
              f"{d['tokens_served'] / d['tokens_target']:>8.1%}"
              f"{proj['J_per_token']:>10.4f}{proj['gco2_per_mtok']:>12.2f}"
              f"{wt:>11.1f}{max(toks):>9}")

    if "homog" not in rows:
        raise SystemExit("缺少均质基线")
    base = rows["homog"]

    print("\n" + "=" * 84)
    print("急/慢分流是否解耦了「等低碳」与「摊薄冷启动」？")
    print("=" * 84)
    for tag in ("hetero30", "hetero50"):
        if tag not in rows:
            continue
        r = rows[tag]
        print(f"\n  {LABEL[tag]}")
        small = sorted(r["toks"])[:-1]
        med_small = small[len(small) // 2]
        print(f"    急件批（中位）：{med_small:>7} token —— 小批、频繁")
        print(f"    最大批：      {r['max_batch']:>7} token"
              f"（均质基线 {base['max_batch']}）")
        print(f"    **注意**：均质基线的「最大批」也是同一次排空批，"
              f"所以两者最大批相当并不说明慢件攒得更好；")
        print(f"    真正的差别在**窗口数**：{len(r['toks'])} vs {len(base['toks'])}"
              f"（急件流多出 {len(r['toks']) - len(base['toks'])} 次唤醒）")
        print(f"    唤醒序列：{r['wakes']}")
        print(f"    加权唤醒碳：{r['wt']:.1f} vs 均质 {base['wt']:.1f}"
              f"（{r['wt'] / base['wt'] - 1:+.1%}）")
        print(f"    gCO2/1Mtok：{r['d']['projected']['gco2_per_mtok']:.2f} vs "
              f"{base['d']['projected']['gco2_per_mtok']:.2f}"
              f"（{r['d']['projected']['gco2_per_mtok'] / base['d']['projected']['gco2_per_mtok'] - 1:+.1%}）")
        # 慢件批次是在什么条件下放出去的？
        big = max(range(len(r["toks"])), key=lambda i: r["toks"][i])
        c = r["d"]["cycle_detail"][big]
        over = c["sim_start"] / 3600.0
        jud = ("**已过视界 → 被排空逼出，不是被低碳选中**"
               if over >= 6.0 else "视界内")
        print(f"    最大批释放于 t_sim={over:.2f}h，碳 {c['carbon_at_wake']:.0f}（视界 6h，{jud}）")

    print("\n" + "=" * 84)
    print("判读")
    print("=" * 84)
    print("  机制层面：分块消费修好后，慢件确实能攒成大批（53k / 43k token vs 均质 53k）。")
    print("  但**释放时机不由碳决定**——本窗口后半段碳强度持续偏高，慢件攒到视界结束")
    print("  就被强制排出，落点反而是全窗口最脏的时刻之一。")
    print("  → 结论：分流解决了「能不能攒」，没解决「攒完能不能等到低碳」。")
    print("     后者需要视界远长于慢件 deadline，否则 deadline 一到照样被逼出来。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
