#!/usr/bin/env python3
"""长视界异质 deadline 对照：把 long_*.json 摆成一张可判读的表。

设计要点（为什么这么比）
------------------------
1. **必须要有「全 urgent」基线**。`urgent_frac=0` 的 homog 里所有请求都是 patient
   （D=6h），拿它和 hetero30 比会把「deadline 组合不同」混进「分流有没有用」。
   要隔离分流本身，对照必须是 `urgent_frac=1`（全 urgent，D=0.5h）——
   即「不做分流、所有请求都按最紧的 deadline 处理」。

2. **完成度会污染 J/token**。三个配置服务到的 token 不同（100.0% / 98.8% / 98.9%），
   而待机能耗按**整个视界**固定支付，所以完成度高的配置天然摊得更薄。
   本表同时给出「按统一目标 token 折算」的一列，把这一项分离出来。

3. **唤醒时刻的碳强度**才是策略有没有「挑干净时段」的直接证据。
   token 加权唤醒碳强度 < 视界均值 ⇒ 确实挑到了干净的时段。

只读。
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

DT_SIM = 1800.0
P_FLOOR = C.POWER_STATES_W["floor_W"]

# 展示顺序：先基线与对照，再异质配置。
ORDER = ["long_homog.json", "long_homog_urgent.json",
         "long_hetero30.json", "long_hetero50.json"]


def load(p: Path) -> dict:
    d = json.loads(p.read_text(encoding="utf-8"))
    cd = d.get("cycle_detail") or []
    tok_sum = sum(c.get("tokens", 0) for c in cd)
    wake_c = (sum(c.get("tokens", 0) * c.get("carbon_at_wake", 0) for c in cd) / tok_sum
              if tok_sum else float("nan"))
    proj, meas = d.get("projected", {}), d.get("measured", {})
    tgt = d.get("tokens_target", 0) or 1
    served = d.get("tokens_served", 0) or 1
    return {
        "name": p.stem.replace("long_", ""),
        "completion": served / tgt,
        "cycles": d.get("cycles"),
        "duty": meas.get("duty", float("nan")),
        "active_s": meas.get("active_s", float("nan")),
        "on_real_s": proj.get("on_real_s", float("nan")),
        "E_active_J": proj.get("E_active_J", float("nan")),
        "E_idle_J": proj.get("E_idle_J", float("nan")),
        "E_total_J": proj.get("E_total_J", float("nan")),
        "J_per_token": proj.get("J_per_token", float("nan")),
        # 按统一目标 token 折算：把「完成度差异」从能效里剥出来
        "J_per_token_fixed": proj.get("E_total_J", float("nan")) / tgt,
        "gco2_per_mtok": proj.get("gco2_per_mtok", float("nan")),
        "wake_carbon": wake_c,
        "c_mean": d.get("carbon_mean"),
        "c_lo": d.get("carbon_threshold"),
        "served": d.get("tokens_served"),
        "target": d.get("tokens_target"),
    }


def window_mean(d: dict) -> float:
    vals = C.load_carbon()["values"]
    off = int(d["trace_offset_h"] * 3600.0 / DT_SIM)
    n = int(d["horizon_h"] * 3600.0 / DT_SIM)
    return statistics.fmean(vals[off: off + n])


def main() -> int:
    resdir = ROOT / "data/results"
    files = [resdir / n for n in ORDER]
    files += [p for p in sorted(resdir.glob("long_*.json")) if p not in files]
    rows = []
    for p in files:
        if p.is_file():
            rows.append((p, load(p)))
    if not rows:
        print("没有找到 long_*.json")
        return 1

    win_mean = window_mean(json.loads(rows[0][0].read_text(encoding="utf-8")))
    vals = C.load_carbon()["values"]
    d0 = json.loads(rows[0][0].read_text(encoding="utf-8"))
    off = int(d0["trace_offset_h"] * 3600.0 / DT_SIM)
    n = int(d0["horizon_h"] * 3600.0 / DT_SIM)
    w = vals[off: off + n]
    print("=" * 100)
    print(f"长视界对照  偏移 {d0['trace_offset_h']:.0f}h / 视界 {d0['horizon_h']:.0f}h / "
          f"λ={d0['lam']:.0f} tok/s / 压缩 {d0['compression']:.0f}×")
    print(f"窗口碳强度：mean={win_mean:.1f}  min={min(w):.0f}  max={max(w):.0f}  "
          f"q35(策略阈值)={statistics.quantiles(w, n=100)[34]:.1f} gCO2/kWh")
    print("=" * 100)

    hdr = (f"  {'配置':<14}{'完成度':>8}{'周期':>6}{'占空比':>8}{'ON_real':>9}"
           f"{'E_active':>11}{'J/tok':>9}{'J/tok*':>9}{'gCO2/Mtok':>11}"
           f"{'唤醒碳':>9}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for _, r in rows:
        print(f"  {r['name']:<14}{r['completion']:>7.1%}{r['cycles']:>6}"
              f"{r['duty']:>8.1%}{r['on_real_s']:>9.1f}"
              f"{r['E_active_J']:>11.0f}{r['J_per_token']:>9.3f}"
              f"{r['J_per_token_fixed']:>9.3f}{r['gco2_per_mtok']:>11.1f}"
              f"{r['wake_carbon']:>9.1f}")
    print(f"\n  J/tok* = 按统一目标 token（{rows[0][1]['target']:.0f}）折算，"
          f"剥离完成度差异；「唤醒碳」= token 加权的唤醒时刻碳强度")
    print(f"  「唤醒碳」与视界均值 {win_mean:.1f} 比较：低于它 = 策略确实挑到了干净的时段")

    print()
    print("=" * 100)
    print("判读")
    print("=" * 100)
    by = {r["name"]: r for _, r in rows}
    homog, urg = by.get("homog"), by.get("homog_urgent")
    if homog and urg:
        print(f"  全 patient（不做分流，D=6h）  : 周期 {homog['cycles']:>3}  "
              f"占空比 {homog['duty']:.1%}  唤醒碳 {homog['wake_carbon']:.1f}")
        print(f"  全 urgent （不做分流，D=0.5h） : 周期 {urg['cycles']:>3}  "
              f"占空比 {urg['duty']:.1%}  唤醒碳 {urg['wake_carbon']:.1f}")
    for nm in ("hetero30", "hetero50"):
        r = by.get(nm)
        if not r:
            continue
        line = (f"  {nm:<26}: 周期 {r['cycles']:>3}  占空比 {r['duty']:.1%}  "
                f"唤醒碳 {r['wake_carbon']:.1f}")
        if urg:
            d = r["duty"] - urg["duty"]
            line += (f"   vs 全 urgent 占空比 {d:+.1%}"
                     f"{'（分流有收益）' if d < 0 else '（分流无收益）'}")
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
