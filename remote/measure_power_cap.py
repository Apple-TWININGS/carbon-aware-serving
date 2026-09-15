#!/usr/bin/env python3
"""更正：「功率限制不可用」是错的 —— 实测功率封顶这条通道是否存在。

背景（一次真实的自纠）
----------------------
`remote/measure_power_states.py` 用

    nvidia-smi -q -d POWER | grep 'Min Power Limit'

解析功率上限，得到 `N/A`，于是本仓库在 `LEVER_AUDIT.md` 与 `PAPER.md` 里写下了
「功率限制接口不可用，因此限功率这条通道在这台实例上不存在」。

**那是解析失败，不是接口缺失。** 改用查询接口：

    nvidia-smi --query-gpu=power.limit,power.min_limit,power.max_limit

得到 300 / 150 / 300 W —— 可以封顶到 150 W。

这正是本仓库反复遇到的同一类错误：**工具的静默失败被当成了世界的属性**。
（另两例：审计脚本在建立 CUDA 上下文前测空闲、`elasticity.py` 漏 import 后静默回退。）

本脚本测什么
------------
功率封顶是一个**与 batch 不同的机制**：它不是「少做工作」，而是「同样工作用更低的
时钟与电压」。因此它有可能在不损失等比例吞吐的前提下降低每 token 能量——
这正是 bridge/精度切换失败的地方。

对每个上限 L ∈ {300（不封）, 250, 200, 150}，扫 batch，测 Δe = (P−P_idle)/thr。
判据：封顶后 Δe 下降 → 真杠杆；Δe 上升 → 又一个是「省功率但不省能量」的陷阱。

安全：用 try/finally 保证恢复原上限。
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys

POWER_CSV = ["nvidia-smi", "--query-gpu=power.draw,clocks.sm,power.limit",
             "--format=csv,noheader,nounits"]
IDLE_THR_W = 100.0
MARGIN_S = 0.5
PROMPT = ("Explain in detail why the sky appears blue, covering Rayleigh scattering, "
          "the wavelength dependence of scattering cross-sections, the role of the "
          "solar spectrum, and why sunsets appear red. Be thorough.")


def limit_query() -> dict:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=power.limit,power.min_limit,power.max_limit,"
                       "power.default_limit,power.max_limit",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15).stdout.strip().splitlines()[0]
    vals = [float(x.strip()) for x in out.split(",")]
    return {"current": vals[0], "min": vals[1], "max": vals[2],
            "default": vals[3]}


def set_limit(w: int) -> tuple[bool, str]:
    r = subprocess.run(["nvidia-smi", "-pl", str(w)], capture_output=True,
                       text=True, timeout=20)
    ok = r.returncode == 0 and "not supported" not in (r.stdout + r.stderr).lower()
    return ok, (r.stdout + r.stderr).strip().splitlines()[0] if (r.stdout + r.stderr).strip() else ""


class Sampler:
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.samples: list[tuple[float, float, float, float]] = []
        self._stop = threading.Event()

    def _loop(self):
        while not self._stop.is_set():
            try:
                line = subprocess.run(POWER_CSV, capture_output=True, text=True,
                                      timeout=5).stdout.strip().splitlines()[0]
                p, sm, lim = [float(x.strip()) for x in line.split(",")]
                self.samples.append((time.time(), p, sm, lim))
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self):
        self.samples.clear(); self._stop.clear()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._stop.set()

    def stats(self, t0: float, t1: float) -> dict:
        lo, hi = t0 + MARGIN_S, t1 - MARGIN_S
        pts = [s for s in self.samples if lo <= s[0] <= hi] or self.samples
        if not pts:
            return {}
        pw = [s[1] for s in pts]
        loaded = [p for p in pw if p >= IDLE_THR_W] or pw
        sm = [s[2] for s in pts if s[1] >= IDLE_THR_W] or [s[2] for s in pts]
        return {"loaded_only_mean_W": statistics.fmean(loaded),
                "sm_mhz_median": statistics.median(sm),
                "n": len(pts), "loaded_frac": len(loaded) / len(pw)}


def measure_idle(sampler: Sampler, seconds: float) -> float:
    vals = []
    for _ in range(int(seconds / 0.1)):
        try:
            vals.append(float(subprocess.run(
                ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5).stdout.strip()))
        except Exception:
            pass
        time.sleep(0.1)
    return statistics.median(vals) if vals else float("nan")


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
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/power_cap.json")
    ap.add_argument("--limits", default="300,250,200,150")
    ap.add_argument("--batches", default="16,256")
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()

    info = limit_query()
    print("=" * 78)
    print("功率封顶：这条通道到底存不存在")
    print("=" * 78)
    print(f"  当前 {info['current']:.0f} W  最小 {info['min']:.0f} W  "
          f"最大 {info['max']:.0f} W  默认 {info['default']:.0f} W")
    print(f"  ⚠️ 此前本仓库记为「接口不可用」——那是 `nvidia-smi -q -d POWER` 的"
          f"解析失败。\n")

    original = int(info["current"])
    sampler = Sampler()
    rows: list[dict] = []
    try:
        idle = measure_idle(sampler, 6.0)
        print(f"  [idle] {idle:.2f} W\n", flush=True)

        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda:0",
            trust_remote_code=True)
        model.eval()

        limits = [int(x) for x in args.limits.split(",")]
        batches = [int(x) for x in args.batches.split(",")]
        print(f"  {'上限 W':>8}{'B':>5}{'tok/s':>10}{'loadW':>9}{'SM MHz':>9}"
              f"{'J/tok':>10}{'Δe':>10}", flush=True)
        for L in limits:
            ok, msg = set_limit(L)
            if not ok:
                print(f"  {L:>8}  设置失败: {msg[:50]}")
                continue
            time.sleep(2.0)
            for B in batches:
                enc = tok([PROMPT] * B, return_tensors="pt", padding=True).to("cuda:0")
                n_in = int(enc["input_ids"].shape[1])
                with torch.no_grad():
                    model.generate(**enc, max_new_tokens=4, do_sample=False,
                                   pad_token_id=tok.pad_token_id)
                runs = []
                for _ in range(args.repeats):
                    torch.cuda.synchronize()
                    sampler.start(); t0 = time.time()
                    with torch.no_grad():
                        out = model.generate(**enc, max_new_tokens=args.new_tokens,
                                             do_sample=False,
                                             pad_token_id=tok.pad_token_id)
                    torch.cuda.synchronize(); t1 = time.time()
                    sampler.stop()
                    st = sampler.stats(t0, t1)
                    n_new = int((out.shape[1] - n_in) * B)
                    st.update(tokens=n_new, elapsed_s=t1 - t0,
                              tok_per_s=n_new / (t1 - t0))
                    runs.append(st)
                md = lambda k: statistics.median(
                    [r[k] for r in runs if r.get(k) is not None])
                tps, pw, sm = md("tok_per_s"), md("loaded_only_mean_W"), md("sm_mhz_median")
                rows.append({"limit_W": L, "batch": B, "tok_per_s": tps,
                             "load_W": pw, "sm_mhz": sm, "idle_W": idle,
                             "J_per_token": pw / tps,
                             "delta_J_per_token": (pw - idle) / tps,
                             "loaded_frac": md("loaded_frac")})
                print(f"  {L:>8}{B:>5}{tps:>10.1f}{pw:>9.2f}{sm:>9.0f}"
                      f"{pw / tps:>10.4f}{(pw - idle) / tps:>10.4f}", flush=True)
            print(flush=True)
    finally:
        ok, msg = set_limit(original)
        print(f"[restore] 功率上限恢复到 {original} W  "
              f"{'成功' if ok else '失败: ' + msg}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"limit_info": info, "idle_W": idle, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[write] {out}")

    # ---- 判读 ----
    print("\n" + "=" * 78)
    print("判读：封顶是降低了每 token 能量，还是只降低了吞吐？")
    print("=" * 78)
    for B in sorted({r["batch"] for r in rows}):
        sub = [r for r in rows if r["batch"] == B]
        base = next((r for r in sub if r["limit_W"] == max(x["limit_W"] for x in sub)), None)
        if not base:
            continue
        print(f"\n  B={B}（基准 {base['limit_W']} W）")
        print(f"    {'上限':>7}{'Δe':>10}{'vs 基准':>10}{'吞吐':>12}{'vs 基准':>10}")
        for r in sub:
            print(f"    {r['limit_W']:>6}W{r['delta_J_per_token']:>10.4f}"
                  f"{r['delta_J_per_token'] / base['delta_J_per_token']:>9.3f}×"
                  f"{r['tok_per_s']:>11.1f}{r['tok_per_s'] / base['tok_per_s']:>9.3f}×")
    best = min(rows, key=lambda r: r["delta_J_per_token"]) if rows else None
    if best:
        print(f"\n  最优配置 B={best['batch']} 上限={best['limit_W']}W → "
              f"Δe={best['delta_J_per_token']:.4f} J/tok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
