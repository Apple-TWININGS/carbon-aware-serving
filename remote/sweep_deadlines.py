#!/usr/bin/env python3
"""扫截止期 D：碳感知在**什么条件下**才真正在碳强度上取胜？

上一轮的负结果
--------------
`scale_to_zero`（碳感知）相对 `always_on_duty`（碳盲）总账好 5.1%，但
**token 加权唤醒碳强度反而更差**（101.4 → 117.1，+15.5%）：
它跳过了 c=151 的窗口，却被 6h 截止期逼着在 c=204 唤醒——比跳过的更脏。

那个收益来自「服务了更多 token 从而摊薄待机」，与碳选择无关。这留下一个明确问题：

    **D 多大时，碳感知才真的选到更干净的时段？**

本脚本在同一轨迹窗口上扫 D，把「token 加权唤醒碳强度」当作碳选择的直接度量，
与碳盲基线比。若某个 D 下它低于基线，碳选择才算兑现。

设计
----
一次上传、一次长跑：所有配置以子进程串行执行，避免多次往返。
每个配置都跑到**队列排空**（到达在视界处停止），保证服务同样的 arrival 总数，
否则 gCO2/token 不可比。
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVE = HERE / "serve_closed_loop.py"


def weighted_carbon(d: dict) -> float:
    wakes = [c["carbon_at_wake"] for c in d["cycle_detail"]]
    toks = [c["tokens"] for c in d["cycle_detail"]]
    tot = sum(toks)
    return sum(w * t for w, t in zip(wakes, toks)) / tot if tot else float("nan")


def run_one(name: str, policy: str, deadline_h: float, common: list[str],
            outdir: Path) -> dict | None:
    out = outdir / f"{name}.json"
    cmd = [sys.executable, str(SERVE), "--policy", policy,
           "--deadline-h", str(deadline_h), "--out", str(out)] + common
    t0 = time.time()
    print(f"\n{'=' * 78}\n[{name}] policy={policy} D={deadline_h}h\n{'=' * 78}",
          flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    for line in p.stdout.splitlines():
        if any(k in line for k in ("周期", "服务 token", "占空比", "warn", "策略")):
            print("  " + line.strip(), flush=True)
    if p.returncode != 0 or not out.exists():
        print(f"  [FAIL] {p.stderr.strip()[-300:]}", flush=True)
        return None
    d = json.loads(out.read_text(encoding="utf-8"))
    d["_name"] = name
    d["_deadline_h"] = deadline_h
    d["_real_s"] = time.time() - t0
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon-h", type=float, default=6.0)
    ap.add_argument("--compression", type=float, default=240.0)
    ap.add_argument("--trace-offset-h", type=float, default=1999.0)
    ap.add_argument("--lam", type=float, default=4.0)
    ap.add_argument("--deadlines", default="0.5,1,2,4,6")
    ap.add_argument("--outdir", default="/root/autodl-tmp/lever_audit/sweep")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/deadline_sweep.json")
    args = ap.parse_args()

    # ⚠️ 本脚本以子进程调用同目录的 serve_closed_loop.py。若那个文件是**旧副本**，
    # 整个扫描就在测旧代码——第一次跑就踩了这个坑：只上传了 sweep_deadlines.py，
    # 子进程执行的仍是上一轮的 serve_closed_loop.py，于是新版唤醒逻辑完全没生效。
    # 因此这里做一次指纹校验，把它与 sweep 脚本的修改时间对齐。
    serve_mtime = SERVE.stat().st_mtime if SERVE.exists() else 0.0
    self_mtime = Path(__file__).stat().st_mtime
    print(f"[preflight] serve_closed_loop.py mtime={serve_mtime:.0f}  "
          f"sweep mtime={self_mtime:.0f}")
    if not SERVE.exists():
        raise SystemExit(f"同目录缺少 {SERVE.name}——请先上传它")
    if self_mtime - serve_mtime > 86400:
        print("  [warn] serve_closed_loop.py 比本脚本旧一天以上，"
              "可能不是最新版本（应由 remote_run.py 一并上传）")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    common = ["--horizon-h", str(args.horizon_h),
              "--compression", str(args.compression),
              "--trace-offset-h", str(args.trace_offset_h),
              "--lam", str(args.lam),
              "--trace", "/root/autodl-tmp/lever_audit/uk_2024_full.csv",
              "--model", "/root/autodl-tmp/models/Qwen2.5-7B-Instruct"]

    runs: list[dict] = []
    # 碳盲基线（D 对它无意义，固定 6h 只为让参数一致）
    base = run_one("duty", "always_on_duty", 6.0, common, outdir)
    if base:
        runs.append(base)
    for D in [float(x) for x in args.deadlines.split(",")]:
        r = run_one(f"stz_d{D:g}", "scale_to_zero", D, common, outdir)
        if r:
            runs.append(r)

    if not runs:
        raise SystemExit("所有配置都失败")

    base_w = weighted_carbon(runs[0])
    print("\n" + "=" * 78)
    print(f"截止期扫描 —— 同轨迹窗口（偏移 {args.trace_offset_h:.0f}h），"
          f"{args.horizon_h:.0f} 模拟小时，λ={args.lam:.1f}")
    print("=" * 78)
    print(f"  {'配置':<12}{'D h':>6}{'窗口':>6}{'token':>10}{'完成率':>8}"
          f"{'J/token':>10}{'gCO2/1Mtok':>12}{'加权唤醒碳':>12}{'vs基线':>9}")
    print("  " + "-" * 84)
    target = runs[0]["tokens_target"]
    for r in runs:
        w = weighted_carbon(r)
        proj = r["projected"]
        print(f"  {r['_name']:<12}{r['_deadline_h']:>6.1f}"
              f"{len(r['cycle_detail']):>6}{r['tokens_served']:>10}"
              f"{r['tokens_served'] / target:>8.1%}"
              f"{proj['J_per_token']:>10.4f}{proj['gco2_per_mtok']:>12.2f}"
              f"{w:>12.1f}{w / base_w - 1:>+9.1%}")

    print(f"\n  基线的 token 加权唤醒碳强度 = {base_w:.1f} gCO2/kWh（碳盲）")
    print("  「vs基线」为负表示**碳感知真的选到了更干净的时段**。\n")
    winners = [r for r in runs[1:] if weighted_carbon(r) < base_w]
    if winners:
        best = min(winners, key=weighted_carbon)
        print(f"  → D={best['_deadline_h']:g}h 时碳选择兑现："
              f"{weighted_carbon(best):.1f} vs {base_w:.1f}"
              f"（{weighted_carbon(best) / base_w - 1:+.1%}）")
    else:
        print("  → **所有 D 下碳感知都没能在碳强度上取胜。**")
        print("     这说明在当前 λ 与 batch 阈值下，唤醒时刻主要由队列排空节奏决定，")
        print("     碳信号没有足够的选择空间——碳感知的收益只来自摊薄待机。")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"horizon_h": args.horizon_h, "compression": args.compression,
         "trace_offset_h": args.trace_offset_h, "lam": args.lam,
         "runs": runs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[write] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
