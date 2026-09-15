#!/usr/bin/env python3
"""唤醒代价的三个层级，以及它对 σ→1 意味着什么。

背景：一次自我更正
------------------
本仓库此前把 T_cold 记为 **7.54 s**（`remote/measure_coldstart.py`）。那个数**低估**了
真实冷启动，因为它是在**已经跑起来的 Python 进程内**计时的——漏掉了
「解释器启动 + import torch + import transformers」这一段。

`remote/measure_coldstart_variants.py` 改为**在子进程外计 wall clock**，并把各阶段分解，
得到 fresh 进程的真实冷启动是 **11.55 s**，比原记大了约 4 s（53%）。

分解同时给出了设计方向：**与 GPU 直接相关的只有 CUDA 上下文的 0.26 s**，
贵的部分全在解释器、Python 导入、从存储读权重——这三样都不需要持有 GPU。

三层唤醒
--------
  L0 fresh    全新进程，什么都重来            —— scale-to-zero 的默认场景
  L1 inproc   进程已在，重建上下文 + 载模型    —— 常驻 worker，已 import
  L2 sleeper  进程常驻、权重在主机 RAM、
              **不持 CUDA 上下文**             —— GPU 可回物理地板

L2 是本工作提出的形态：GPU 仍然被完整释放（σ→1 成立），而唤醒只需 H2D。

用法
----
    python eval/wake_tiers.py
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

P_VARIANTS = ROOT / "data/results/coldstart_variants_a800.json"
P_FAST = ROOT / "data/results/fast_wake_a800.json"


def _med(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else float("nan")


def load_tiers() -> list[dict]:
    """读出三层唤醒的 (T, E) 与来源文件。"""
    tiers: list[dict] = []

    # L0：fresh 进程（子进程 wall clock）
    if P_VARIANTS.exists():
        d = json.loads(P_VARIANTS.read_text(encoding="utf-8"))
        rs = [r for r in d["runs"] if r["variant"] == "nvme_cold"]
        if rs:
            tiers.append({
                "id": "L0_fresh", "label": "fresh 进程（全冷）",
                "T_s": _med([r["wall_s"] for r in rs]),
                "E_J": _med([r["E_extra_J"] for r in rs]),
                "retained": "无", "n": len(rs),
                "source": P_VARIANTS.name,
            })

    # L1：进程内重载（解释器与导入已付出）
    if C.P_WAKE.exists():
        d = json.loads(C.P_WAKE.read_text(encoding="utf-8"))
        tiers.append({
            "id": "L1_inproc", "label": "进程内重载",
            "T_s": float(d["t_wake_s"]),
            "E_J": float(d["energy_extra_over_floor_J"]),
            "retained": "解释器 + import", "n": 1,
            "source": C.P_WAKE.name,
        })

    # L2：常驻 sleeper，权重在主机 RAM
    if P_FAST.exists():
        d = json.loads(P_FAST.read_text(encoding="utf-8"))
        cy = d["cycles"]
        if cy:
            tiers.append({
                "id": "L2_sleeper", "label": "sleeper（权重留 RAM）",
                "T_s": _med([r["wake_s"] for r in cy]),
                "E_J": _med([r["E_extra_J"] for r in cy]),
                "retained": "解释器 + import + 权重在主机内存；不持 CUDA 上下文",
                "n": len(cy), "source": P_FAST.name,
                "prepare_s": d.get("prepare_s"),
                "h2d_s": _med([r["h2d_s"] for r in cy]),
                "ctx_fwd_s": _med([r["ctx_fwd_s"] for r in cy]),
            })
    return tiers


def best_tier(tiers: list[dict], budget_s: float, lam: float) -> dict:
    """按灵活性预算 D 选出最优唤醒层级。

    窗口间隔 S = max(D, T_cold)，每 token 的冷启动摊销为 E_cold/(λ·S)。

      · D ≥ T_cold  →  S = D，摊销 ∝ E_cold        → 选 E_cold 最小者（sleeper）
      · D < T_cold  →  S = T_cold，摊销 ∝ E_cold/T_cold
                      → 选**平均唤醒功率**最低者（fresh，因为导入阶段功耗低）

    两条判据方向相反，因此存在切换点：D ≈ T_cold(fresh)。
    低于它，「唤醒更短」反而更耗能——因为短唤醒把相同能量压进了更短的时间。
    """
    scored = []
    for t in tiers:
        s = max(budget_s, t["T_s"])
        scored.append({**t, "spacing_s": s, "wake_J_per_tok": t["E_J"] / (lam * s),
                       "mean_wake_W": t["E_J"] / t["T_s"]})
    return min(scored, key=lambda r: r["wake_J_per_tok"])


def decomposition() -> dict:
    """fresh 冷启动的阶段分解（中位数）。"""
    if not P_VARIANTS.exists():
        return {}
    d = json.loads(P_VARIANTS.read_text(encoding="utf-8"))
    rs = [r for r in d["runs"] if r["variant"] == "nvme_cold"]
    if not rs:
        return {}
    keys = ["import_torch_s", "context_s", "import_tf_s", "tokenizer_s",
            "weights_s", "first_token_s"]
    labels = {
        "import_torch_s": "import torch", "context_s": "CUDA 上下文",
        "import_tf_s": "import transformers", "tokenizer_s": "tokenizer",
        "weights_s": "权重加载", "first_token_s": "首个 token",
    }
    total = _med([r["wall_s"] for r in rs])
    parts = {labels[k]: _med([r[k] for r in rs]) for k in keys}
    accounted = sum(parts.values())
    return {"total_s": total, "parts": parts,
            "unaccounted_s": total - accounted,
            "gpu_related_s": parts["CUDA 上下文"]}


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
    ap.add_argument("--cold-W", type=float, default=None,
                    help="用于盈亏平衡的窗口碳强度；默认用 c* (24h)")
    args = ap.parse_args()

    tiers = load_tiers()
    if not tiers:
        raise SystemExit("缺少唤醒凭据，先跑 remote/measure_*.py 与 scripts/fetch_audit.py")

    print("=" * 78)
    print("唤醒代价的三个层级")
    print("=" * 78)
    print(f"  {'层级':<24}{'T_wake s':>10}{'E_extra J':>11}{'n':>4}   保留了什么")
    print("  " + "-" * 74)
    for t in tiers:
        print(f"  {t['label']:<24}{t['T_s']:>10.2f}{t['E_J']:>11.1f}{t['n']:>4}   "
              f"{t['retained']}")
    if len(tiers) >= 2:
        a, b = tiers[0], tiers[-1]
        print(f"\n  {b['label']} 相对 {a['label']}："
              f"T 降 {a['T_s'] / b['T_s']:.1f}×，E 降 {a['E_J'] / b['E_J']:.1f}×")
        print(f"  且 **GPU 仍然被完整释放**（sleeper 不持 CUDA 上下文），"
              f"σ→1 的前提不受损。")

    dec = decomposition()
    if dec:
        print("\n" + "=" * 78)
        print(f"fresh 冷启动的阶段分解（总计 {dec['total_s']:.2f} s）")
        print("=" * 78)
        print(f"  {'阶段':<22}{'秒':>8}{'占比':>9}")
        print("  " + "-" * 40)
        for name, v in sorted(dec["parts"].items(), key=lambda kv: -kv[1]):
            mark = "  ← GPU 直接相关" if name == "CUDA 上下文" else ""
            print(f"  {name:<22}{v:>8.2f}{v / dec['total_s']:>9.1%}{mark}")
        if dec["unaccounted_s"] > 0.05:
            print(f"  {'（解释器启动等）':<22}{dec['unaccounted_s']:>8.2f}"
                  f"{dec['unaccounted_s'] / dec['total_s']:>9.1%}")
        print(f"\n  **与 GPU 直接相关的只有 {dec['gpu_related_s']:.2f} s "
              f"（{dec['gpu_related_s'] / dec['total_s']:.1%}）**。")
        print(f"  其余 {1 - dec['gpu_related_s'] / dec['total_s']:.0%} 是解释器、"
              f"Python 导入与存储读取——都**不需要持有 GPU**。")
        print(f"  这正是 sleeper 形态能成立的原因。")

    # ---- 对 σ→1 的意义 ----
    print("\n" + "=" * 78)
    print("对 σ→1 的意义：窗口间隔下限随之下降")
    print("=" * 78)
    print("  窗口间隔物理下限 S ≥ T_cold/(1−λ/thr)。T_cold 越小，")
    print("  scale-to-zero 能在越短的灵活性预算下成立。\n")
    thr = C.THROUGHPUT_TOK_S["full"]
    lam = 4.0
    print(f"  {'层级':<24}{'T_cold s':>10}{'S 下限 s':>11}{'@λ=4 且 D=0 的节省':>22}")
    print("  " + "-" * 68)
    from eval.scale_to_zero import per_token_carbon  # 延迟导入避免循环
    from eval.elasticity import interp, load_sweep
    carbon = C.load_carbon()["values"]
    sweep = load_sweep(ROOT / "data/results/sweep_ext_a800.json")
    p = interp(sweep["points"], sweep["points"][-1]["batch"])
    p1 = interp(sweep["points"], 1)
    idle = C.POWER_STATES_W["idle_serving_W"]
    de1 = (p1["load_W"] - idle) / p1["tok_per_s"]
    b0 = (sum(carbon) / len(carbon)) * (idle / lam + de1) / 3.6e6 * 1e6
    for t in tiers:
        s_min = t["T_s"] / (1 - lam / p["tok_per_s"])
        r = per_token_carbon(carbon, 1800.0, lam=lam, budget_s=0.0,
                             p_active=p["load_W"], thr=p["tok_per_s"], p_idle=idle,
                             p_floor=C.POWER_STATES_W["floor_W"],
                             e_cold=t["E_J"], t_cold=t["T_s"])
        print(f"  {t['label']:<24}{t['T_s']:>10.2f}{s_min:>11.2f}"
              f"{1 - r['gco2_stz'] / b0:>21.1%}")
    print(f"\n  （D=0 即纯消除 standby、不做任何时间选择）")

    # ---- 按 D 选层 ----
    print("\n" + "=" * 78)
    print("按灵活性预算 D 选择唤醒层级（λ=4 tok/s）")
    print("=" * 78)
    print("  窗口间隔 S = max(D, T_cold)，冷启动摊销 = E_cold/(λ·S)。")
    print("  两条判据方向相反：D 大时选 E_cold 最小；D 小时选**平均唤醒功率**最低。\n")
    heads = [f"D={d:g}s" for d in (0, 5, 12, 60, 300, 86400)]
    print(f"  {'层级':<24}{'T_cold':>8}{'平均唤醒W':>11}"
          + "".join(f"{h:>13}" for h in heads))
    print("  " + "-" * (43 + 13 * len(heads)))
    for t in tiers:
        cells = []
        for d in (0, 5, 12, 60, 300, 86400):
            r = best_tier(tiers, float(d), lam)
            cells.append(f"{t['E_J'] / (lam * max(d, t['T_s'])):>13.4f}")
        print(f"  {t['label']:<24}{t['T_s']:>8.2f}{t['E_J'] / t['T_s']:>11.1f}"
              + "".join(cells))
    print(f"\n  {'最优层级':<24}{'':>8}{'':>11}"
          + "".join(f"{best_tier(tiers, float(d), lam)['label'][:11]:>13}"
                    for d in (0, 5, 12, 60, 300, 86400)))
    print(f"\n  **切换点 D ≈ T_cold(fresh) = "
          f"{tiers[0]['T_s']:.1f} s**：低于它，fresh 反而更省（唤醒短但平均功率高）；")
    print(f"  高于它，sleeper 胜出（E_cold 小 3.6×）。")
    print(f"\n  对 scale-to-zero 的实际意义：sleeper 把**可行下限**从 "
          f"{tiers[0]['T_s']:.1f} s 降到 {tiers[-1]['T_s']:.1f} s，")
    print(f"  从而扩大了这条通道的适用范围；而在分钟级以上的预算里，")
    print(f"  两者都只占 P_active/thr = {p['load_W'] / p['tok_per_s']:.4f} J/token 的一小部分。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
