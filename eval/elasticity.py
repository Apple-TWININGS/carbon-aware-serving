#!/usr/bin/env python3
"""延迟–碳 弹性与碳杠杆层级（latency–carbon elasticity & the lever hierarchy）。

论文核心分析模块。它把「灵活性换碳」写成可在真实电网轨迹上求值的账目，并回答一个
本领域此前只在仿真里回答过的问题：**哪些杠杆真的动得了系统碳？**

能量与碳的平行分解
------------------
设 token 到达率 λ（tok/s，外生）。时间跨度被 λ 锁死：H = N/λ。于是

    E/N = P_idle/λ                     +  Δe(B)
    C/N = c̄·P_idle/λ                   +  c*(B)·Δe(B)
          └─ 搬不动的空闲基线 ─┘          └─ 唯一可优化的部分 ─┘

    Δe(B) = (P_active(B) − P_idle)/throughput(B)          实测，J/token
    c*(B) = 给定时间灵活性 D 下、长度为 t_active 的窗口所能取到的最低平均碳强度

第二项是**两条正交通道的乘积**：
  · Δe(B) —— 压缩活跃时长（batch 通道）
  · c*    —— 选择活跃时刻（时间通道）

关键推论：可优化占比 share = c*Δe(B) / (c*Δe(B) + c̄·P_idle/λ)。λ 越低，空闲基线
越是压倒性的，**两个通道同时失效**。这就是为什么在低负载实例上测到的「省碳」多半
是测量假象。

休眠（占空比）
--------------
若空闲期能把卡置入 P_sleep < P_idle 的状态，则

    C/N ≈ c̄·(P_sleep/λ)·(1 − λ/thr) + c*·P_active/thr

与常开相比的净收益为 (P_idle − P_sleep)/λ − P_idle/thr(B)，只要 thr(B) > λ·P_idle/
(P_idle − P_sleep) 即为正——**在低流量下这往往是唯一还起作用的杠杆**。

用法
----
    python eval/elasticity.py --sweep data/results/sweep_batch_a800.json \
        --out data/results/elasticity.csv --policies
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
J_PER_KWH = 3.6e6

# ----------------------------------------------------------------------------
# 真实碳强度轨迹
# ----------------------------------------------------------------------------


def load_trace(path: Path) -> tuple[list[float], float]:
    """读 (elapsed_ms, carbon_intensity_gco2_kwh)，返回 (强度序列, 间隔秒)。"""
    vals: list[float] = []
    ts: list[float] = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                ts.append(float(row["elapsed_ms"]) / 1000.0)
                vals.append(float(row["carbon_intensity_gco2_kwh"]))
            except (KeyError, TypeError, ValueError):
                continue
    if len(vals) < 2:
        raise SystemExit(f"{path}: 轨迹点数不足 ({len(vals)})")
    gaps = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    interval = sorted(gaps)[len(gaps) // 2] if gaps else 1800.0
    return vals, interval


def window_means(vals: list[float], w: int) -> list[float]:
    """长度 w 的滑动均值，起点 0..n-w。"""
    n = len(vals)
    if w <= 0 or w > n:
        return []
    pref = [0.0] * (n + 1)
    for i, v in enumerate(vals):
        pref[i + 1] = pref[i] + v
    return [(pref[i + w] - pref[i]) / w for i in range(n - w + 1)]


def sliding_min(a: list[float], k: int) -> list[float]:
    """长度 k 的滑动最小值，返回长度 len(a)-k+1。"""
    if k <= 0 or not a:
        return []
    k = min(k, len(a))
    out: list[float] = []
    dq: deque[int] = deque()
    for i, v in enumerate(a):
        while dq and a[dq[-1]] >= v:
            dq.pop()
        dq.append(i)
        while dq[0] <= i - k:
            dq.popleft()
        if i >= k - 1:
            out.append(a[dq[0]])
    return out


def c_star(vals: list[float], interval_s: float, t_active_s: float,
           flex_s: float | None) -> float:
    """时间灵活性 D 下，完成 t_active 秒工作所能达到的最低平均碳强度。

    flex_s=None 无限灵活性；flex_s=0 必须立刻开始（到达时刻在时间上均匀，
    退化为全轨迹均值）。
    """
    w = max(1, min(len(vals), math.ceil(max(t_active_s, 1e-9) / interval_s)))
    means = window_means(vals, w)
    if not means:
        return sum(vals) / len(vals)
    if flex_s is None:
        return min(means)
    d_pts = int(flex_s / interval_s)
    span = d_pts - w + 1
    if span <= 0:
        return sum(means) / len(means)
    if span >= len(means):
        return min(means)
    mins = sliding_min(means, span)
    return sum(mins) / len(mins)


# ----------------------------------------------------------------------------
# 实测 lever 曲线
# ----------------------------------------------------------------------------


def load_sweep(path: Path) -> dict:
    """从 lever audit JSON 抽 (batch -> 吞吐, 负载功率, dtype) 与空闲功率。

    兼容两代 schema。同一 batch 只保留首次出现，避免 dtype 扫描互相覆盖。

    **空闲基线**优先取 canonical 的服务态值（持 CUDA 上下文 + 模型）。审计 JSON 自带的
    `idle_W` 是在建立上下文之前测的（45.18 W vs 服务态 68.98 W），用它会把 Δe 系统性
    高估约 17%。
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    idle = None
    basis = None
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from eval import canonical as _C
        idle = _C.POWER_STATES_W["idle_serving_W"]
        basis = "canonical.POWER_STATES_W['idle_serving_W']"
    except Exception as exc:  # noqa: BLE001
        # 回退必须**响亮**：账目路径上的静默回退正是本仓库口径漂移的成因。
        print(f"[warn] 无法载入 canonical（{type(exc).__name__}: {exc}）；"
              f"回退到审计 JSON 的 idle_W，口径可能与服务态不一致",
              file=sys.stderr, flush=True)
    if idle is None:
        idle = float(raw.get("idle_W") or float("nan"))
    pts: dict[int, dict] = {}
    for r in raw.get("rows", []):
        if r.get("kind") not in (None, "batch"):
            continue
        try:
            b = int(r["batch"])
            tps = float(r["tok_per_s"])
            pw = float(r.get("loaded_only_mean_W", r.get("load_W")))
        except (KeyError, TypeError, ValueError):
            continue
        if not (tps > 0 and pw > 0):
            continue
        pts.setdefault(b, {"batch": b, "tok_per_s": tps, "load_W": pw,
                           "dtype": r.get("dtype", ""), "source": path.name})
    if not pts:
        raise SystemExit(f"{path}: 没有可用 batch 行")
    return {"idle_W": idle, "idle_basis": basis,
            "points": [pts[k] for k in sorted(pts)],
            "path": str(path), "raw": raw}


def interp(points: list[dict], b: float) -> dict:
    """在实测点上按 batch 对数插值（吞吐随 batch 近似对数增长）。"""
    if b <= points[0]["batch"]:
        return points[0]
    if b >= points[-1]["batch"]:
        return points[-1]
    for lo, hi in zip(points, points[1:]):
        if lo["batch"] <= b <= hi["batch"]:
            if hi["batch"] == lo["batch"]:
                return lo
            f = (math.log(b) - math.log(lo["batch"])) / (
                math.log(hi["batch"]) - math.log(lo["batch"]))
            return {"batch": b,
                    "tok_per_s": math.exp(math.log(lo["tok_per_s"]) * (1 - f)
                                          + math.log(hi["tok_per_s"]) * f),
                    "load_W": lo["load_W"] * (1 - f) + hi["load_W"] * f}
    return points[-1]


# ----------------------------------------------------------------------------
# 账目
# ----------------------------------------------------------------------------


def accounting(sweep: dict, vals: list[float], interval_s: float, *, lam: float,
               batch: float, flex_s: float | None = None,
               tokens_per_req: int = 128, p_sleep: float | None = None,
               wake_energy_J: float = 0.0) -> dict:
    """在到达率 lam 下，对指定 batch 求完整的能量/碳账目（每 token）。

    lam 为 **token** 到达率（tok/s）。请求级参数只用于延迟计算。
    """
    idle = sweep["idle_W"]
    c_bar = sum(vals) / len(vals)
    p = interp(sweep["points"], batch)
    thr, pw = p["tok_per_s"], p["load_W"]
    b = p["batch"]

    if thr <= lam:
        return {"lam": lam, "batch": b, "stable": False}

    delta_e = (pw - idle) / thr                          # 增量 J/token
    t_active = 1.0 / thr                                 # 每 token 的活跃秒数
    c = c_star(vals, interval_s, t_active, flex_s)

    fixed_e = idle / lam                                 # 空闲基线 J/token
    fixed_c = c_bar * fixed_e / J_PER_KWH                # gCO2/token
    opt_c = c * delta_e / J_PER_KWH                      # gCO2/token
    total_c = fixed_c + opt_c
    share = opt_c / total_c if total_c > 0 else float("nan")

    row = {
        "lam_tok_per_s": lam, "batch": b, "stable": True,
        "tok_per_s": thr, "load_W": pw, "idle_W": idle,
        "flex_s": flex_s, "c_mean": c_bar, "c_star": c,
        "delta_J_per_tok": delta_e, "fixed_J_per_tok": idle / lam,
        "E_per_tok": idle / lam + delta_e,
        "fixed_gco2_per_mtok": fixed_c * 1e6,
        "opt_gco2_per_mtok": opt_c * 1e6,
        "gco2_per_mtok": total_c * 1e6,
        "optimizable_share": share,
        "utilization": lam / thr,
    }

    # 请求级延迟（静态批模型：凑批等待 + 整批生成）
    req_rate = lam / tokens_per_req
    row["req_rate"] = req_rate
    row["wait_s"] = (b - 1.0) / (2.0 * req_rate)
    row["svc_s"] = tokens_per_req * b / thr
    row["latency_s"] = row["wait_s"] + row["svc_s"]

    # 占空比 / 休眠
    if p_sleep is not None:
        ps = p_sleep
        # 周期 T 内：睡眠 T−t_act、突发 t_act；每 token 账目
        sleep_frac = 1.0 - lam / thr
        sleep_e = ps * sleep_frac / lam + pw / thr
        sleep_c = (c_bar * ps * sleep_frac / lam + c * pw / thr) / J_PER_KWH
        row["sleep_W"] = ps
        row["E_per_tok_sleep"] = sleep_e
        row["gco2_per_mtok_sleep"] = sleep_c * 1e6
        row["sleep_saving_vs_on"] = 1.0 - row["gco2_per_mtok_sleep"] / row["gco2_per_mtok"]
    return row


def crossover_lambda(idle: float, delta_e: float) -> float:
    """可优化部分与空闲基线相等的到达率 (tok/s)。低于它，空闲基线主导。"""
    return idle / delta_e if delta_e > 0 else float("inf")


# ----------------------------------------------------------------------------
# 输出
# ----------------------------------------------------------------------------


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
    ap.add_argument("--sweep", action="append", required=True)
    ap.add_argument("--trace", default=str(ROOT / "data/carbon/uk_2024_full.csv"))
    ap.add_argument("--out", default=str(ROOT / "data/results/elasticity.csv"))
    ap.add_argument("--lams", default="1,4,16,64,256,1024,4096",
                    help="token 到达率 tok/s")
    ap.add_argument("--flex", default="0,600,3600,21600,86400,inf")
    ap.add_argument("--tokens-per-req", type=int, default=128)
    ap.add_argument("--p-sleep", type=float, default=None,
                    help="空闲期可达到的低功率 (W)；不给则不做占空比分析")
    ap.add_argument("--top-k", type=int, default=6, help="杠杆表里取前 k 个 batch")
    args = ap.parse_args()

    vals, interval_s = load_trace(Path(args.trace))
    c_bar = sum(vals) / len(vals)
    print(f"[trace] {Path(args.trace).name}  n={len(vals)} 间隔={interval_s:.0f}s "
          f"均值={c_bar:.1f} 最小={min(vals):.1f} 最大={max(vals):.1f} gCO2/kWh")

    flexes: list[float | None] = []
    for tok in args.flex.split(","):
        tok = tok.strip()
        flexes.append(None if tok.lower() in ("inf", "none") else float(tok))

    all_rows: list[dict] = []
    for sp in args.sweep:
        sw = load_sweep(Path(sp))
        idle = sw["idle_W"]
        print(f"\n[sweep] {Path(sp).name}  {len(sw['points'])} 点  idle={idle:.2f} W")
        bs = [r["batch"] for r in sw["points"]]
        keep = sorted(set(bs[:1] + bs[-args.top_k:] + [bs[len(bs) // 2]]))

        for r in sw["points"]:
            de = (r["load_W"] - idle) / r["tok_per_s"]
            print(f"   B={r['batch']:>4}  {r['tok_per_s']:>8.1f} tok/s  "
                  f"{r['load_W']:>7.2f} W   Δ={de:.4f} J/tok")

        de_b1 = (sw["points"][0]["load_W"] - idle) / sw["points"][0]["tok_per_s"]
        de_bm = (sw["points"][-1]["load_W"] - idle) / sw["points"][-1]["tok_per_s"]
        print(f"   增量能量跨度 batch {bs[0]}→{bs[-1]}: "
              f"{de_b1:.4f} → {de_bm:.4f} J/tok = {de_b1 / de_bm:.1f}×")
        print(f"   空闲项等于增量的临界到达率: B={bs[0]} → "
              f"{crossover_lambda(idle, de_b1):.1f} tok/s, "
              f"B={bs[-1]} → {crossover_lambda(idle, de_bm):.1f} tok/s")

        for lam in [float(x) for x in args.lams.split(",")]:
            for b in keep:
                for fl in flexes:
                    row = accounting(sw, vals, interval_s, lam=lam, batch=b,
                                     flex_s=fl,
                                     tokens_per_req=args.tokens_per_req,
                                     p_sleep=args.p_sleep)
                    row["sweep"] = Path(sp).name
                    if row.get("stable"):
                        all_rows.append(row)
                    else:
                        print(f"   [skip] λ={lam:.0f} < 该 batch 吞吐 "
                              f"({interp(sw['points'], b)['tok_per_s']:.1f})：积压不稳定")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(all_rows[0].keys())
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n[write] {out}  ({len(all_rows)} 行)")

    first = Path(args.sweep[0]).name
    sel = [r for r in all_rows if r["sweep"] == first and r.get("stable")]

    print("\n" + "=" * 74)
    print("碳杠杆层级：不同到达率下，可优化部分能占到系统碳的多大比例")
    print("（flex=0，即不做时间选择；此时 c*=c̄）")
    print("=" * 74)
    print(f"{'λ tok/s':>9}{'B':>6}{'利用率':>9}{'ΔJ/tok':>10}{'空闲J/tok':>11}"
          f"{'gCO2/1Mtok':>12}{'可优化':>9}")
    for r in sel:
        if r["flex_s"] != 0.0:
            continue
        print(f"{r['lam_tok_per_s']:>9.0f}{r['batch']:>6.0f}"
              f"{r['utilization']:>8.1%}{r['delta_J_per_tok']:>10.4f}"
              f"{r['fixed_J_per_tok']:>11.2f}{r['gco2_per_mtok']:>12.2f}"
              f"{r['optimizable_share']:>8.2%}")

    print("\n" + "=" * 74)
    print("两条正交通道各自的值（λ=1024 tok/s, B=B_max）")
    print("=" * 74)
    bmax = max(r["batch"] for r in sel)
    print(f"{'灵活性':>12}{'c*':>9}{'比均值低':>11}{'Δe贡献':>11}"
          f"{'gCO2/1Mtok':>13}{'相对即时':>10}")
    base = None
    for r in sel:
        if r["batch"] != bmax or r["lam_tok_per_s"] != 1024.0:
            continue
        if r["flex_s"] == 0.0:
            base = r["gco2_per_mtok"]
        break
    for r in sel:
        if r["batch"] != bmax or r["lam_tok_per_s"] != 1024.0:
            continue
        tag = "inf" if r["flex_s"] is None else f"{r['flex_s']:.0f}s"
        rel = r["gco2_per_mtok"] / base if base else float("nan")
        print(f"{tag:>12}{r['c_star']:>9.2f}"
              f"{(1 - r['c_star'] / c_bar):>10.1%}{r['delta_J_per_tok']:>11.4f}"
              f"{r['gco2_per_mtok']:>13.2f}{rel:>9.3f}×")

    if args.p_sleep is not None:
        print("\n" + "=" * 74)
        print(f"休眠通道（P_sleep={args.p_sleep:.1f} W vs P_idle="
              f"{load_sweep(Path(args.sweep[0]))['idle_W']:.1f} W），λ=4 tok/s")
        print("=" * 74)
        print(f"{'B':>6}{'常开 gCO2/1Mtok':>17}{'占空比 gCO2/1Mtok':>19}{'节省':>9}")
        for r in sel:
            if r["lam_tok_per_s"] != 4.0 or r["flex_s"] != 0.0:
                continue
            if "gco2_per_mtok_sleep" not in r:
                continue
            print(f"{r['batch']:>6.0f}{r['gco2_per_mtok']:>17.2f}"
                  f"{r['gco2_per_mtok_sleep']:>19.2f}"
                  f"{r['sleep_saving_vs_on']:>8.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
