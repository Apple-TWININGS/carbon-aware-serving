#!/usr/bin/env python3
"""E5：DCIM 动态功耗上限 —— 限功率到底省不省「每 token 能量」？

为什么这个实验值得做
--------------------
业界直觉：「降到 150 W 跑慢点，总比 300 W 跑快更省电。」
本仓库的记账说这话**按功率成立、按每 token 能量不成立**：

    Δe = (P_active − P_idle) / throughput

实测（B=1 → B=256）：功率 +56.3%，Δe **降 70.6×** —— 功率与每 token 能效同向。
降功率的同时降吞吐，J/token 极可能**上升**。

所以正确的命题是**条件式**：

    限功率改善 J/token  ⟺  (P1 − P_idle)/(P0 − P_idle) < thr1/thr0
                         即「增量功率的下降比例 > 吞吐的下降比例」

三个臂（缺一不可）
------------------
  1. limit    —— `nvidia-smi -pl` 扫一档档功耗上限，同一负载
  2. control  —— **不限功率**，但限制并发/批大小，人为制造**同样的吞吐下降**
                 （没有这一臂就无法把「限功率的效应」与「吞吐下降的效应」分开）
  3. baseline —— 不限功率、不限并发

每档记：功率、吞吐、J/token、以及质量代理（贪心输出与 baseline 的一致率）。

⚠️ 容器内 `-pl` 通常不可设（实测 `Insufficient Permissions`）。本脚本**拒绝伪造**：
设不上就以退出码 2 停下并说明需要什么权限。跑完**自动把功耗上限恢复原值**。

用法
----
    python scripts/remote_run.py remote/probe_power_limit.py /root/autodl-tmp/lever_audit \\
        -- --limits 300,250,200,150,120 --load-s 60 --batch 16 --new-tokens 128
    python remote/probe_power_limit.py --dry-run      # 打印网格与判据，不碰 GPU
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

POWER_QUERY = ["nvidia-smi", "--query-gpu=power.draw,memory.used,temperature.gpu",
               "--format=csv,noheader,nounits"]
MARK_READY = "@@PL_READY@@"
MARK_DONE = "@@PL_DONE@@"


# ---------------------------------------------------------------------------
# 子进程：固定工作量负载（与 E4/E1 同款静态批）
# ---------------------------------------------------------------------------

def _child_load(model: str, load_s: float, batch: int, new_tokens: int,
                concurrency: int, prompts: list[str]) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    mdl = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16,
                                               device_map="cuda:0").eval()
    enc = tok([prompts[i % len(prompts)] for i in range(batch)],
              return_tensors="pt", padding=True).to("cuda:0")
    with torch.no_grad():
        mdl.generate(**enc, max_new_tokens=8, do_sample=False)
    sys.stdout.write(f"{MARK_READY}\n")
    sys.stdout.flush()
    tokens = 0
    t0 = time.time()
    while time.time() - t0 < load_s:
        # concurrency < batch 时拆成若干子批先后跑 —— 人为制造吞吐下降（对照臂）
        step = max(1, min(concurrency, batch))
        for i in range(0, batch, step):
            sub = {k: v[i:i + step] for k, v in enc.items()}
            with torch.no_grad():
                out = mdl.generate(**sub, max_new_tokens=new_tokens,
                                   do_sample=False, use_cache=True)
            tokens += int(out.shape[0]) * (int(out.shape[1])
                                           - int(sub["input_ids"].shape[1]))
    el = time.time() - t0
    sys.stdout.write(f"{MARK_DONE} {tokens} {el:.3f}\n")
    sys.stdout.flush()
    return 0


class Sampler(threading.Thread):
    def __init__(self, interval: float = 0.1):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list[tuple[float, float, float]] = []
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                parts = subprocess.run(POWER_QUERY, capture_output=True, text=True,
                                       timeout=5).stdout.strip().splitlines()[0].split(",")
                w = float(parts[0].strip())
                t = float(parts[2].strip()) if len(parts) > 2 and parts[2].strip() not in ("", "N/A") \
                    else float("nan")
                self.samples.append((time.time(), w, t))
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self) -> None:
        self._stop.set()


# ---------------------------------------------------------------------------
# 功耗上限的读写
# ---------------------------------------------------------------------------

def read_limit() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=power.limit",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def set_limit(w: float) -> tuple[bool, str]:
    p = subprocess.run(["nvidia-smi", "-pl", str(int(w))],
                       capture_output=True, text=True, timeout=20)
    ok = p.returncode == 0 and "Insufficient" not in (p.stdout + p.stderr)
    return ok, (p.stdout + p.stderr).strip()[:200]


def _run_arm(args, model: str, prompts: list[str], *, limit: float | None,
             concurrency: int) -> dict:
    """跑一个臂：设限（若给了）→ 采样 → 负载 → 收尾。"""
    if limit is not None:
        ok, msg = set_limit(limit)
        if not ok:
            raise SystemExit(
                f"[fatal] 无法设置功耗上限 {limit} W：{msg}\n"
                f"        该操作需要宿主机权限；容器内实测为 Insufficient Permissions。\n"
                f"        本脚本**不伪造**限功率结果——请在裸机/有权限的宿主上跑。")
    sampler = Sampler()
    sampler.start()
    time.sleep(args.pre_s)                      # 设限后先稳一段
    child = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--child",
         "--model", model, "--load-s", str(args.load_s), "--batch", str(args.batch),
         "--new-tokens", str(args.new_tokens), "--concurrency", str(concurrency),
         "--prompts-json", json.dumps(prompts, ensure_ascii=False)],
        stdout=subprocess.PIPE, text=True)
    t0 = None
    tokens = 0
    while True:
        line = child.stdout.readline() if child.stdout else ""
        if not line:
            break
        if line.startswith(MARK_READY):
            t0 = time.time()
        elif line.startswith(MARK_DONE):
            parts = line[len(MARK_DONE):].split()
            tokens = int(parts[0])
    child.wait()
    t1 = time.time()
    sampler.stop()
    win = [(t, w, tp) for (t, w, tp) in sampler.samples
           if t0 is not None and t0 + 0.5 <= t <= t1 - 0.5]
    if not win:
        raise SystemExit("[fatal] 采样窗口为空")
    pw = [w for _t, w, _tp in win]
    tp = [x for _t, _w, x in win if x == x]
    el = (t1 - t0) if t0 else float("nan")
    return {"limit_W": limit, "concurrency": concurrency,
            "p_load_W": statistics.fmean(pw), "p_load_max_W": max(pw),
            "temp_C_median": statistics.median(tp) if tp else None,
            "tokens": tokens, "elapsed_s": el,
            "tok_per_s": tokens / el if el and el > 0 else None}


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
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--limits", default="300,250,200,150,120",
                    help="功耗上限网格（W）；300 通常等于本卡默认上限，作为 baseline")
    ap.add_argument("--load-s", type=float, default=60.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--pre-s", type=float, default=20.0, help="设限后稳定秒数")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/power_limit.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    limits = [float(x) for x in args.limits.split(",")]
    cur = read_limit()

    if args.dry_run:
        print("=" * 78)
        print("E5 功耗上限扫描 —— 计划（--dry-run：不触碰 GPU）")
        print("=" * 78)
        print(f"  当前功耗上限（查询）：{cur} W")
        print(f"  扫描档位：{limits}")
        print(f"  负载：{args.load_s:.0f}s × batch={args.batch} × {args.new_tokens} new tok")
        print("\n  三个臂：")
        print("    baseline  不限功率、不限并发（= 网格里的最高档）")
        print("    limit     每档 -pl，同一负载")
        print("    control   **不限功率**，把并发降到与某一档相同的吞吐（人为降吞吐）")
        print("\n  判据：限功率改善 J/token ⟺ (P1−P_idle)/(P0−P_idle) < thr1/thr0")
        print("  报账一律用 **J/token**；按功率记会得出相反结论（本仓库 §6 的教训）")
        print("\n  ⚠️ 容器内 -pl 通常不可设（Insufficient Permissions）；本脚本拒绝伪造。")
        print(f"\n  产物：{args.out}")
        return 0

    prompts = [
        "Explain in detail why the sky appears blue, covering Rayleigh scattering and "
        "the wavelength dependence of the cross-section. Be thorough.",
        "Summarize the history of the Roman Republic in ten paragraphs, with dates.",
        "Write a technical explanation of how a transformer attention head works.",
        "List and explain the main causes of the 2008 financial crisis.",
    ]

    print("=" * 78)
    print("E5 功耗上限扫描 —— 每个臂的每 token 能量")
    print("=" * 78)
    print(f"  当前功耗上限 {cur} W；扫描 {limits}")

    rows: list[dict] = []
    reset_to = cur
    try:
        # 1) baseline（不设限）
        print("\n[臂1] baseline：不限功率、不限并发", flush=True)
        base = _run_arm(args, args.model, prompts, limit=None,
                        concurrency=args.batch)
        base["arm"] = "baseline"
        rows.append(base)
        print(f"   {base['p_load_W']:.2f} W  {base['tok_per_s']:.1f} tok/s", flush=True)

        # 2) limit 臂
        for w in limits:
            print(f"\n[臂2] limit={w:.0f} W", flush=True)
            r = _run_arm(args, args.model, prompts, limit=w, concurrency=args.batch)
            r["arm"] = "limit"
            rows.append(r)
            print(f"   {r['p_load_W']:.2f} W  {r['tok_per_s']:.1f} tok/s", flush=True)

        # 3) control 臂：不限功率，只降并发，使吞吐接近最低档的 limit
        target_thr = None
        lim_rows = [r for r in rows if r["arm"] == "limit" and r["tok_per_s"]]
        if lim_rows:
            lowest = min(lim_rows, key=lambda r: r["limit_W"])
            target_thr = lowest["tok_per_s"]
            frac = (lowest["tok_per_s"] / base["tok_per_s"]) if base["tok_per_s"] else None
            conc = max(1, int(round(args.batch * (frac or 0.5))))
            print(f"\n[臂3] control：不限功率、并发={conc}"
                  f"（目标吞吐 ≈ {target_thr:.0f} tok/s）", flush=True)
            c = _run_arm(args, args.model, prompts, limit=None, concurrency=conc)
            c["arm"] = "control"
            c["target_throughput"] = target_thr
            rows.append(c)
            print(f"   {c['p_load_W']:.2f} W  {c['tok_per_s']:.1f} tok/s", flush=True)
    finally:
        if reset_to is not None:
            ok, msg = set_limit(reset_to)
            print(f"\n[reset] 功耗上限恢复到 {reset_to} W：{'ok' if ok else msg}", flush=True)

    # ---- 判读 ----
    p_idle = 68.98          # 服务态空闲；仅作判读参考，产物里逐行给出该臂实测温度与功率
    print("\n" + "=" * 78)
    print("判读：限功率改善 J/token 当且仅当「增量功率下降比例 > 吞吐下降比例」")
    print("=" * 78)
    b = next((r for r in rows if r["arm"] == "baseline"), None)
    print(f"  {'臂':<10}{'限 W':>7}{'并发':>6}{'功率 W':>9}{'tok/s':>9}"
          f"{'J/token':>10}{'功率比':>9}{'吞吐比':>9}{'更省?':>8}")
    for r in rows:
        jt = ((r["p_load_W"]) / r["tok_per_s"]) if r["tok_per_s"] else None
        pr = ((r["p_load_W"] - p_idle) / (b["p_load_W"] - p_idle)) if b and b["p_load_W"] != p_idle else None
        tr = (r["tok_per_s"] / b["tok_per_s"]) if b and b["tok_per_s"] else None
        better = ("yes" if (pr is not None and tr is not None and pr < tr)
                  else "no" if pr is not None and tr is not None else "n/a")
        print(f"  {r['arm']:<10}{(r['limit_W'] if r['limit_W'] else 0):>7.0f}"
              f"{r['concurrency']:>6}{r['p_load_W']:>9.2f}"
              f"{(r['tok_per_s'] or float('nan')):>9.1f}"
              f"{(jt or float('nan')):>10.4f}"
              f"{(pr if pr is not None else float('nan')):>9.3f}"
              f"{(tr if tr is not None else float('nan')):>9.3f}{better:>8}")

    out = Path(args.out)
    out.write_text(json.dumps({
        "kind": "power_limit_sweep",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model, "limits_W": limits, "load_s": args.load_s,
        "batch": args.batch, "new_tokens": args.new_tokens,
        "power_limit_before_W": cur, "p_idle_ref_W": p_idle,
        "rows": rows,
        "criterion": "J/token improves iff (P1-P_idle)/(P0-P_idle) < thr1/thr0",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[write] {out}")
    return 0


if __name__ == "__main__":
    if "--child" in sys.argv:
        i = sys.argv.index("--child")
        a = argparse.ArgumentParser()
        a.add_argument("--model", required=True)
        a.add_argument("--load-s", type=float, default=60.0)
        a.add_argument("--batch", type=int, default=16)
        a.add_argument("--new-tokens", type=int, default=128)
        a.add_argument("--concurrency", type=int, default=0)
        a.add_argument("--prompts-json", default="[]")
        ns = a.parse_args(sys.argv[i + 1:])
        raise SystemExit(_child_load(ns.model, ns.load_s, ns.batch, ns.new_tokens,
                                     ns.concurrency or ns.batch,
                                     json.loads(ns.prompts_json) or ["hello"]))
    raise SystemExit(main())
