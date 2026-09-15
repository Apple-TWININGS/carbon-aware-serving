#!/usr/bin/env python3
"""Scale-to-zero：σ→1 的碳感知服务，以及它值多少。

从负结果到正面设计
------------------
`eval/shiftability.py` 给出的乘法关系

    实际节省 = 碳强度空间 (1 − c*/c̄)  ×  可搬移份额 σ

解释了为什么调度层面的时间平移必然失败：σ < 0.4%，天花板 35% 只能兑现 0.13%。

要让 σ→1，必须门控 **standby 本体**——即真正释放实例（scale-to-zero），在低碳窗口
重新拉起。此时整个能耗都落在选定的窗口里，时间灵活性才作用于全部能量。

策略
----
窗口间隔 S ≤ D（请求最大等待），窗口时长 w = λS / thr（把 S 内到达的工作排空）：

    ON 窗口数量/天 = 24h / S
    每个窗口的碳   = c*(w, S) · [P_active · w + E_cold]
    C/N            = c*(w, S) · [P_active/thr + E_cold/(λ·S)]

每个窗口放在其 D 邻域内碳强度最低的时刻（滑动最小，与 flexibility_curve 同一套机制）。

对比基线
--------
  B0 常开 + 立即服务 (B=1)        —— 天真基线
  B1 常开 + 最大批                —— 只有 batch 通道
  B2 常开 + GPU 空闲占空比         —— duty 通道
  B3 常开 + 时间平移               —— 文献主流做法
  B4 scale-to-zero + 时间平移 + 满批 —— 本工作提出
  B5 oracle（无限灵活性）           —— 上界

诚实边界
--------
  · 假设实例被**完全释放**（standby → 0）。本仓库只测了 GPU 功耗；主机的
    CPU/内存功耗未测，因此这里的节省是**下界**。
  · 假设请求可进持久化队列（批式服务可行，交互式服务不可行）。
  · 到达率 λ 为外生常量。
  · 碳强度轨迹为 30 min 粒度，因此窗口起点的时间分辨率是 30 min。

用法
----
    python eval/scale_to_zero.py
    python eval/scale_to_zero.py --lam 4 --cold-J 530
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402
from eval.elasticity import c_star, interp, load_sweep  # noqa: E402

J_PER_KWH = 3.6e6
P_COLD = ROOT / "data/results/coldstart_a800.json"


def load_coldstart(path: Path) -> dict:
    """读冷启动测量。T 与 E 分别取中位数。

    注意：第一次 cold 运行的 T 含 `sync` 刷脏页的时间（可从数十秒到分钟级），
    那是测量假象而非模型加载耗时。因此 T 取中位数，并在 warm/cold 各自的
    分解里单独报出，让读者能看到散布。
    """
    if not path.exists():
        return {"warm": {"T_cold_s": 3.81, "E_extra_J": 68.0},
                "cold": {"T_cold_s": 7.54, "E_extra_J": 87.9},
                "available": False}
    d = json.loads(path.read_text(encoding="utf-8"))
    out: dict = {"available": True, "runs": d["runs"]}
    for mode in ("warm", "cold"):
        rs = [r for r in d["runs"] if r["mode"] == mode]
        if not rs:
            continue
        ts = sorted(r["t_cold_s"] for r in rs)
        es = sorted(r["e_extra_j"] if "e_extra_j" in r else r["E_extra_J"]
                    for r in rs)
        out[mode] = {"T_cold_s": ts[len(ts) // 2],
                     "E_extra_J": es[len(es) // 2],
                     "T_max_s": ts[-1], "n": len(rs)}
    return out


def per_token_carbon(carbon: list[float], interval_s: float, *, lam: float,
                     budget_s: float, p_active: float, thr: float,
                     p_idle: float, p_floor: float, e_cold: float,
                     t_cold: float = 0.0) -> dict:
    """给定 D 与 λ，算各策略的 gCO2/1Mtok。

    窗口间隔 S 有一个**物理下限**：ON 窗口的时长 w = λS/thr 必须装得下冷启动，
    即 w + T_cold ≤ S，否则启动比服务还久。故

        S ≥ T_cold / (1 − λ/thr).

    忽略这个约束会算出「每 1.1 秒唤醒一次」这种退化解——看似盈亏平衡，
    实际每次唤醒要花 7.5 s 启动。本函数强制该约束，并把实际使用的 S 报出来。
    """
    c_bar = sum(carbon) / len(carbon)
    t_act_per_tok = 1.0 / thr

    # 窗口间隔：取灵活性允许的最大值与冷启动物理下限中较大者
    s_min_physical = t_cold / max(1.0 - lam / thr, 1e-9)
    s_spacing = max(budget_s, s_min_physical, 1.0)
    w = lam * s_spacing / thr
    c_win = c_star(carbon, interval_s, w, budget_s)

    # --- B2: 常开 + GPU 空闲占空比 ---
    c_duty = c_bar * p_floor * (1 - lam / thr) / lam + c_win * p_active / thr

    # --- B4: scale-to-zero ---
    e_stz = c_win * (p_active / thr + e_cold / (lam * s_spacing))

    # --- B5: oracle（无限灵活性）---
    c_oracle = c_star(carbon, interval_s, w, None)
    e_oracle = c_oracle * (p_active / thr + e_cold / (lam * s_spacing))

    return {"c_bar": c_bar, "c_duty": c_duty, "c_stz": e_stz,
            "c_oracle": e_oracle,
            "gco2_duty": c_duty / J_PER_KWH * 1e6,
            "gco2_stz": e_stz / J_PER_KWH * 1e6,
            "gco2_oracle": e_oracle / J_PER_KWH * 1e6,
            "window_s": w, "spacing_s": s_spacing,
            "spacing_limited_by_coldstart": s_min_physical > budget_s,
            "c_star_win": c_win}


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default=str(ROOT / "data/results/sweep_ext_a800.json"))
    ap.add_argument("--trace", default=str(ROOT / "data/carbon/uk_2024_full.csv"))
    ap.add_argument("--lam", type=float, default=4.0)
    ap.add_argument("--cold-J", type=float, default=None,
                    help="冷启动额外能量；不给则读 coldstart_a800.json")
    ap.add_argument("--budgets", default="1,10,60,300,1800,3600,21600,43200,86400,259200")
    ap.add_argument("--out", default=str(ROOT / "data/results/scale_to_zero.csv"))
    args = ap.parse_args()

    carbon = C.load_carbon()["values"]
    interval_s = 1800.0
    c_bar = sum(carbon) / len(carbon)
    sweep = load_sweep(Path(args.sweep))
    idle = C.POWER_STATES_W["idle_serving_W"]
    floor = C.POWER_STATES_W["floor_W"]

    cold = load_coldstart(P_COLD)
    if args.cold_J is not None:
        e_cold, cold_src, t_cold = args.cold_J, "--cold-J", 0.0
    elif cold.get("available"):
        e_cold = cold["cold"]["E_extra_J"]
        t_cold = cold["cold"]["T_cold_s"]
        c = cold["cold"]
        cold_src = (f"data/results/coldstart_a800.json "
                    f"(cold 中位 T={c['T_cold_s']:.2f}s, 最大 {c['T_max_s']:.1f}s, "
                    f"n={c['n']})")
    else:
        e_cold, t_cold = C.WAKE["extra_J"], C.WAKE["t_wake_s"]
        cold_src = "回退到 measure_wake_cost"

    print("=" * 80)
    print("Scale-to-zero：把 standby 也门控掉，让 σ → 1")
    print("=" * 80)
    print(f"  λ = {args.lam:.0f} tok/s   c̄ = {c_bar:.1f} gCO2/kWh   "
          f"E_cold = {e_cold:.1f} J   T_cold = {t_cold:.2f} s")
    print(f"  冷启动来源: {cold_src}")
    thr_max = interp(load_sweep(Path(args.sweep))["points"], 1e9)["tok_per_s"]
    s_min = t_cold / max(1.0 - args.lam / thr_max, 1e-9)
    print(f"  窗口间隔物理下限 S ≥ T_cold/(1−λ/thr) = {s_min:.2f} s")
    print(f"    （低于它，启动时间比服务时间还长——模型在该区间无效）")

    p = interp(sweep["points"], sweep["points"][-1]["batch"])
    p_active, thr = p["load_W"], p["tok_per_s"]
    p1 = interp(sweep["points"], 1)
    de1 = (p1["load_W"] - idle) / p1["tok_per_s"]
    deN = (p_active - idle) / thr

    # 基线（常开口径，用实测 Δe）
    b0 = c_bar * (idle / args.lam + de1)
    b1 = c_bar * (idle / args.lam + deN)
    print(f"\n  基线（每百万 token）：")
    print(f"    B0 常开+B=1        {b0 / J_PER_KWH * 1e6:>9.2f} gCO2")
    print(f"    B1 常开+B={p['batch']:<4.0f}   {b1 / J_PER_KWH * 1e6:>9.2f} gCO2")

    budgets = [float(x) for x in args.budgets.split(",")]
    rows = []
    print(f"\n  {'D':>9}{'窗口 s':>9}{'c*':>8}"
          f"{'B2 duty':>11}{'B4 STZ':>11}{'B5 oracle':>11}{'STZ 节省':>10}")
    print("  " + "-" * 70)
    for D in budgets:
        r = per_token_carbon(carbon, interval_s, lam=args.lam, budget_s=D,
                             p_active=p_active, thr=thr, p_idle=idle,
                             p_floor=floor, e_cold=e_cold, t_cold=t_cold)
        r["D"] = D
        r["b0"] = b0 / J_PER_KWH * 1e6
        r["b1"] = b1 / J_PER_KWH * 1e6
        r["stz_saving_vs_b0"] = 1 - r["gco2_stz"] / r["b0"]
        r["duty_saving_vs_b0"] = 1 - r["gco2_duty"] / r["b0"]
        rows.append(r)
        tag = f"{D:.0f}s" if D < 3600 else f"{D / 3600:.0f}h"
        print(f"  {tag:>9}{r['window_s']:>9.1f}{r['c_star_win']:>8.1f}"
              f"{r['gco2_duty']:>11.2f}{r['gco2_stz']:>11.2f}"
              f"{r['gco2_oracle']:>11.2f}{r['stz_saving_vs_b0']:>10.1%}")

    print(f"\n  对照：常开 + 时间平移（文献主流做法）在 B1 基础上只能再降 0.1–0.2 pp，")
    print(f"  因为 σ < 0.4%：时间平移只乘在 Δe 上。")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[write] {out}")

    # --- 盈亏平衡 ---
    print("\n" + "=" * 80)
    print("盈亏平衡：ON 窗口多短就不值得唤醒")
    print("=" * 80)
    print("  窗口内省下的碳 = (c̄ − c_w)·P_active·t_on / 3.6e6")
    print("  冷启动付出的碳 = c_w·E_cold / 3.6e6")
    print("  → t_on > E_cold·c_w / [(c̄ − c_w)·P_active]\n")
    c_min = min(carbon)
    for c_w in (100.0, 81.3, 60.0, c_min):
        if c_w >= c_bar:
            print(f"  窗口碳强度 {c_w:>6.1f}: 与均值相同 → 无碳强度空间，永远不划算")
            continue
        t_need = e_cold * c_w / ((c_bar - c_w) * p_active)
        n = t_need * thr
        lam_eq = n / (24 * 3600.0)
        print(f"  窗口碳强度 {c_w:>6.1f}: 需 ON ≥ {t_need:>6.1f} s "
              f"= {n:>8.0f} token，等价 24h 均到达率 {lam_eq:>5.2f} tok/s")

    # --- 真正的门槛：不是 D，而是冷启动本身 ---
    print("\n" + "=" * 80)
    print("真正的门槛是 T_cold，不是 D")
    print("=" * 80)
    print(f"  窗口间隔的物理下限 S ≥ T_cold/(1−λ/thr) = {s_min:.2f} s，")
    print(f"  与 D 无关。因此当 D < {s_min:.1f}s 时，S 被冷启动钉住，")
    print(f"  时间选择无从发挥（c* 仍等于均值），节省全部来自**消除 standby**。\n")
    r_floor = per_token_carbon(carbon, interval_s, lam=args.lam, budget_s=0.0,
                               p_active=p_active, thr=thr, p_idle=idle,
                               p_floor=floor, e_cold=e_cold, t_cold=t_cold)
    save_floor = 1 - r_floor["gco2_stz"] / (b0 / J_PER_KWH * 1e6)
    print(f"  D=0（纯消除 standby，无时间选择）: "
          f"{r_floor['gco2_stz']:.2f} gCO2/1Mtok，节省 {save_floor:.1%}")
    print(f"  D=24h（叠加时间选择）           : "
          f"{rows[-1]['gco2_stz']:.2f} gCO2/1Mtok，节省 {rows[-1]['stz_saving_vs_b0']:.1%}")
    print(f"  → 时间选择在此**又贡献了 "
          f"{(1 - rows[-1]['gco2_stz'] / r_floor['gco2_stz']):.0%}** 的额外下降")
    print(f"    （对照：常开时它只贡献 0.1 pp —— 这就是 σ 从 0.2% 升到 100% 的效果）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
