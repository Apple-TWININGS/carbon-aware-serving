#!/usr/bin/env python3
"""灵活性–碳曲线：论文的核心图。

论点
----
碳感知 LLM 服务里的「灵活性」通常被当成一个模糊的调度自由度。本模块把它化成单一
标量 D —— **一个请求最多可被延迟的秒数** —— 并测量三条通道各自在 D 上打开：

    通道          需要的 D 量级        机制
    凑批 batch    秒  (B/λ)          Δe(B) = (P_act−P_idle)/thr(B) 下降
    占空比 duty   分钟 (≫ T_wake)    空闲功率 P_idle → 物理地板 P_floor
    时间选择 temp 小时 (c* 下降)     活跃窗口落在低碳时段

三条通道共用同一个 D，因此**不是三个独立的优化，而是同一个决策在三个时间尺度上的
表现**。这解释了为什么先前的工作各自只看到一个通道，也解释了为什么在低负载实例上
测到的「省碳」常常是测量假象。

全部输入都是实测的
------------------
  Δe(B)     来自 lever audit（A 部分）
  P_idle / P_floor   来自 measure_power_states
  T_wake / E_wake    来自 measure_wake_cost
  c(t)      来自真实电网轨迹
没有任何一步用仿真替代物理测量。

用法
----
    python eval/flexibility_curve.py --sweep data/results/sweep_ext_a800.json \
        --states data/results/power_states_a800.json \
        --wake data/results/wake_cost_a800.json \
        --out data/results/flexibility_curve.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

try:
    from eval.elasticity import c_star, interp, load_sweep, load_trace
except ImportError:  # 直接以脚本运行
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval.elasticity import c_star, interp, load_sweep, load_trace

ROOT = Path(__file__).resolve().parents[1]
J_PER_KWH = 3.6e6

# 回退用的功率态 / 唤醒代价（正常路径会从 data/results/*_a800.json 读取）。
#
# ⚠️ DEFAULT_PSLEEP 曾长期写成 48.53 —— 那是另一次测量会话的值，canonical 已定为
# 45.67（进程退出后实测），两者相差 2.86 W。同**一个物理量在仓库里有两个值**，
# 正是本会话反复出事故的根源。由 tests/test_canonical.py::test_physical_duplicates_
# match_canonical 守卫，任何一处再漂移都会立刻变红。
DEFAULT_PSLEEP = 45.67
DEFAULT_IDLE = 68.98
DEFAULT_TWAKE = 8.72
DEFAULT_EWAKE = 107.3


def load_states(path: Path | None) -> dict:
    """功率态：**地板一律取 canonical**，不再让产物里的旧会话值覆盖它。

    存在理由：`power_states_a800.json` 的 `S_process_start` 是**另一次会话**的进程启动值
    48.53 W，而 canonical 采用进程退出后的 45.67 W。本函数此前优先读产物，于是
    flexibility_curve 的占空比行全部建在旧地板上（比正确值高 5.9%），
    与 `eval/shiftability.py`（用 canonical）**互不一致**，论文里不得不为此写一段道歉。
    现在地板只认一处：`eval/canonical.py`。产物里的值仍如实带回（`raw`），
    并在 `floor_source` 里标明用了哪个。
    """
    from eval import canonical as C

    idle = float(C.POWER_STATES_W["idle_serving_W"])
    floor = float(C.POWER_STATES_W["floor_W"])
    out = {"idle_W": idle, "floor_W": floor, "floor_source": "canonical"}
    if path is None or not path.exists():
        return out
    d = json.loads(path.read_text(encoding="utf-8"))
    st = d.get("states", {})
    out["raw"] = d
    art_floor = st.get("S_process_start", {}).get("power_W_median")
    if art_floor is not None:
        out["artifact_floor_W"] = float(art_floor)
        if abs(float(art_floor) - floor) > 0.5:
            out["floor_note"] = (f"产物里的 S_process_start={art_floor:.2f} W 属另一会话，"
                                 f"已按 canonical 的 {floor:.2f} W 计算")
    return out


def load_wake(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {"t_wake_s": DEFAULT_TWAKE, "extra_J": DEFAULT_EWAKE}
    d = json.loads(path.read_text(encoding="utf-8"))
    return {"t_wake_s": float(d.get("t_wake_s", DEFAULT_TWAKE)),
            "extra_J": float(d.get("energy_extra_over_floor_J", DEFAULT_EWAKE))}


def evaluate(sweep: dict, vals: list[float], interval_s: float, states: dict,
             wake: dict, *, lam: float, budget_s: float, tokens_per_req: int,
             duty_min_factor: float = 3.0) -> dict:
    """在到达率 lam、单请求延迟预算 budget_s 下求各策略的每 token 碳账目。"""
    pts = sweep["points"]
    b_hw = float(pts[-1]["batch"])
    c_bar = sum(vals) / len(vals)
    idle, floor = states["idle_W"], states["floor_W"]
    t_wake, e_wake = wake["t_wake_s"], wake["extra_J"]

    # ---- 凑批上限：等待 (B−1)/(2λ) ≤ budget ----
    b_batch = max(1.0, min(2.0 * lam * budget_s + 1.0, b_hw))
    p = interp(pts, b_batch)
    thr, p_act = p["tok_per_s"], p["load_W"]
    b_used = p["batch"]
    delta_e = (p_act - idle) / thr

    # 基准是 **B=1、不凑批**；否则基准里已经含了凑批收益，通道归因会全归零
    p0 = interp(pts, 1.0)
    delta_e_base = (p0["load_W"] - idle) / p0["tok_per_s"]

    # ---- 占空比：周期 T = 2·budget（平均等待 = T/2）----
    duty_on = budget_s >= duty_min_factor * t_wake
    t_cycle = 2.0 * budget_s
    n_cycle = lam * t_cycle
    t_burst = n_cycle / thr
    sleep_s = max(0.0, t_cycle - t_burst) if duty_on else 0.0
    p_sleep = floor if duty_on else idle

    # ---- 时间选择：在预算内为活跃窗口选最低碳时段 ----
    flex = budget_s if budget_s > 0 else 0.0
    c_s = c_star(vals, interval_s, max(t_burst, 1.0 / thr), flex)

    # ---- 每 token 账目 ----
    # 基准：B=1、常开、不做时间选择
    base_e = idle / lam + delta_e_base
    base_c = c_bar * base_e / J_PER_KWH * 1e6

    # +batch：把 B 提到预算允许的上限
    e_batch = idle / lam + delta_e
    c_batch = (c_bar * (idle / lam) + c_s * delta_e) / J_PER_KWH * 1e6

    if duty_on:
        e_duty = (p_sleep * sleep_s + p_act * t_burst + e_wake) / n_cycle
        c_duty = (c_bar * p_sleep * sleep_s + c_s * p_act * t_burst
                  + c_s * e_wake) / n_cycle / J_PER_KWH * 1e6
    else:
        e_duty, c_duty = e_batch, c_batch

    return {
        "lam": lam, "budget_s": budget_s, "batch": b_used,
        "utilization": lam / thr, "thr": thr, "p_act": p_act,
        "duty_on": duty_on, "t_cycle_s": t_cycle, "t_burst_s": t_burst,
        "sleep_s": sleep_s, "c_star": c_s, "c_mean": c_bar,
        "delta_J_per_tok": delta_e,
        "delta_J_per_tok_base": delta_e_base,
        "base_gco2_per_mtok": base_c,
        "batch_gco2_per_mtok": c_batch,
        "full_gco2_per_mtok": c_duty,
        "batch_saving": 1 - c_batch / base_c,
        "duty_saving": 1 - c_duty / c_batch,
        "total_saving": 1 - c_duty / base_c,
        "E_full": e_duty,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default=str(ROOT / "data/results/sweep_ext_a800.json"))
    ap.add_argument("--trace", default=str(ROOT / "data/carbon/uk_2024_full.csv"))
    ap.add_argument("--states", default=str(ROOT / "data/results/power_states_a800.json"))
    ap.add_argument("--wake", default=str(ROOT / "data/results/wake_cost_a800.json"))
    ap.add_argument("--out", default=str(ROOT / "data/results/flexibility_curve.csv"))
    ap.add_argument("--lams", default="1,4,16,64")
    ap.add_argument("--budgets", default="0,1,5,15,60,300,1800,7200,43200,86400")
    ap.add_argument("--tokens-per-req", type=int, default=128)
    args = ap.parse_args()

    vals, interval_s = load_trace(Path(args.trace))
    c_bar = sum(vals) / len(vals)
    sweep = load_sweep(Path(args.sweep))
    states = load_states(Path(args.states) if args.states else None)
    wake = load_wake(Path(args.wake) if args.wake else None)

    print(f"[trace ] 均值={c_bar:.1f} 最小={min(vals):.1f} 最大={max(vals):.1f} "
          f"gCO2/kWh, 间隔={interval_s:.0f}s")
    print(f"[states] P_idle={states['idle_W']:.2f} W  P_floor="
          f"{states['floor_W']:.2f} W")
    print(f"[wake  ] T_wake={wake['t_wake_s']:.2f} s  E_wake={wake['extra_J']:.1f} J")
    print(f"[sweep ] B_max={sweep['points'][-1]['batch']} "
          f"thr={sweep['points'][-1]['tok_per_s']:.0f} tok/s")

    budgets = [float(x) for x in args.budgets.split(",")]
    rows: list[dict] = []
    for lam in [float(x) for x in args.lams.split(",")]:
        for d in budgets:
            rows.append(evaluate(sweep, vals, interval_s, states, wake, lam=lam,
                                 budget_s=d, tokens_per_req=args.tokens_per_req))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[write] {out}  ({len(rows)} 行)")

    for lam in [float(x) for x in args.lams.split(",")]:
        print("\n" + "=" * 78)
        print(f"λ = {lam:.0f} tok/s —— 灵活性预算 D 打开的三条通道")
        print("=" * 78)
        print(f"{'D':>9}{'B':>6}{'占空比':>7}{'c*':>8}"
              f"{'基准':>10}{'+batch':>10}{'+duty':>10}{'总节省':>9}")
        for r in rows:
            if r["lam"] != lam:
                continue
            tag = (f"{r['budget_s']:.0f}s" if r["budget_s"] < 3600
                   else f"{r['budget_s'] / 3600:.0f}h")
            print(f"{tag:>9}{r['batch']:>6.0f}"
                  f"{('是' if r['duty_on'] else '—'):>7}{r['c_star']:>8.1f}"
                  f"{r['base_gco2_per_mtok']:>10.1f}"
                  f"{r['batch_gco2_per_mtok']:>10.1f}"
                  f"{r['full_gco2_per_mtok']:>10.1f}"
                  f"{r['total_saving']:>8.1%}")

    # ---- 哪个通道在哪个 D 段占主导 ----
    print("\n" + "=" * 78)
    print("通道主导权切换（λ=4 tok/s，按该段贡献的节省归因）")
    print("=" * 78)
    sub = [r for r in rows if r["lam"] == 4.0]
    print(f"{'D':>9}{'batch 贡献':>13}{'duty 贡献':>13}{'主导':>12}")
    for a, b in zip(sub, sub[1:]):
        print(f"{(a['budget_s'] + b['budget_s']) / 2:>8.0f}s"
              f"{a['batch_saving']:>13.1%}{a['duty_saving']:>13.1%}"
              f"{('batch' if a['batch_saving'] > a['duty_saving'] else 'duty'):>12}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
