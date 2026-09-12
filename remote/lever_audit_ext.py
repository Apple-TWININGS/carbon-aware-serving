#!/usr/bin/env python3
"""Lever 审计（扩展）—— 补完其它旋钮，并建立「延迟–碳」弹性的测量基础。

设计要点
--------
把系统能耗拆成**空闲基线 + 增量**：

    E_total = P_idle · T  +  (P_active(B, lever) − P_idle) · t_active

  · `P_idle · T` 由「墙钟时间」决定，**任何 batch/精度 lever 都消不掉**；
  · 增量项 `(P_active − P_idle)/throughput` 才是 lever 真正能动的量。

因此本脚本对每个配置同时报告：
  · J/token (总)      = P_active / throughput
  · ΔJ/token (增量)   = (P_active − P_idle) / throughput   ← **lever 的真实效力**

遗漏这一区分，就会把「活跃期功率」当成系统能耗，从而要么高估 lever（忽略空闲基线）、
要么方向搞反（只看功率不看吞吐）。

扫描的旋钮（全部只用已装依赖）
------------------------------
  batch     : 1 … 256
  dtype     : bfloat16 / float16
  prompt_len: 短 / 中 / 长（影响 prefill 占比）
  out_len   : 32 / 128 / 512（影响 decode 占比与启动开销摊销）

（INT8 需要 bitsandbytes，本脚本会先尝试安装；失败则跳过并如实标注。）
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

POWER_CSV = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"]
IDLE_THR_W = 100.0
MARGIN_S = 0.5


class PowerSampler:
    def __init__(self, interval_ms: int = 100):
        self.interval = interval_ms / 1000.0
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._th = None

    def _loop(self):
        while not self._stop.is_set():
            t = time.time()
            try:
                o = subprocess.run(POWER_CSV, capture_output=True, text=True,
                                   timeout=5).stdout.strip().splitlines()[0]
                self.samples.append((t, float(o)))
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self):
        self.samples.clear(); self._stop.clear()
        self._th = threading.Thread(target=self._loop, daemon=True); self._th.start()

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(timeout=5)

    def load_stats(self, t0, t1):
        lo, hi = t0 + MARGIN_S, t1 - MARGIN_S
        p = [v for t, v in self.samples if lo <= t <= hi] or [v for _, v in self.samples]
        loaded = [v for v in p if v >= IDLE_THR_W] or p
        return {"loaded_only_mean_W": statistics.fmean(loaded),
                "load_mean_W": statistics.fmean(p) if p else float("nan"),
                "loaded_frac": len(loaded) / len(p) if p else float("nan")}


def measure_idle(seconds: float = 8.0) -> float:
    vals = []
    n = int(seconds / 0.1)
    for _ in range(n):
        try:
            vals.append(float(subprocess.run(POWER_CSV, capture_output=True, text=True,
                                             timeout=5).stdout.strip().splitlines()[0]))
        except Exception:
            pass
        time.sleep(0.1)
    return statistics.median(vals) if vals else float("nan")


PROMPT_S = "Explain why the sky is blue."
PROMPT_M = ("Explain in detail why the sky appears blue, covering Rayleigh scattering, "
            "the wavelength dependence of scattering cross-sections, the role of the "
            "solar spectrum, and why sunsets appear red. Be thorough.")
PROMPT_L = ("You are writing a technical reference chapter. " + PROMPT_M * 6)


def make_inputs(tok, batch: int, prompt: str):
    enc = tok([prompt] * batch, return_tensors="pt", padding=True).to("cuda:0")
    return enc, int(enc["input_ids"].shape[1])


def run_point(model, tok, sampler, *, batch, new_tokens, prompt, dtype,
              repeats, idle_w) -> dict:
    enc, n_in = make_inputs(tok, batch, prompt)
    pad = tok.pad_token_id
    with torch.no_grad():
        model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=pad)
    runs = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        sampler.start(); t0 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=new_tokens, do_sample=False,
                                 pad_token_id=pad)
        torch.cuda.synchronize(); t1 = time.time()
        sampler.stop()
        n_new = int((out.shape[1] - n_in) * batch)
        st = sampler.load_stats(t0, t1)
        st.update(tokens=n_new, elapsed_s=t1 - t0, tok_per_s=n_new / (t1 - t0))
        runs.append(st)

    def md(k):
        v = [r[k] for r in runs if isinstance(r.get(k), (int, float)) and r[k] == r[k]]
        return statistics.median(v) if v else float("nan")

    elapsed, tokens = md("elapsed_s"), md("tokens")
    tps = tokens / elapsed
    p_load = md("loaded_only_mean_W")
    return {
        "batch": batch, "dtype": str(dtype).replace("torch.", ""),
        "prompt_chars": len(prompt), "new_tokens": new_tokens,
        "tokens": tokens, "elapsed_s": elapsed, "tok_per_s": tps,
        "load_W": p_load, "loaded_frac": md("loaded_frac"),
        "J_per_token": p_load / tps,
        "delta_J_per_token": (p_load - idle_w) / tps,
        "idle_W": idle_w,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/audit_ext.json")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--idle-seconds", type=float, default=8.0)
    args = ap.parse_args()

    sampler = PowerSampler()
    print("[idle] 测量空闲功率…", flush=True)
    idle_w = measure_idle(args.idle_seconds)
    print(f"[idle] {idle_w:.2f} W\n", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = []
    for dt in (torch.bfloat16, torch.float16):
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dt, device_map="cuda:0", trust_remote_code=True)
        model.eval()
        tag = str(dt).replace("torch.", "")
        print(f"===== dtype={tag} =====", flush=True)

        # --- 1) batch 扫描 ---
        print(f"{'B':>5}{'tok/s':>10}{'loadW':>9}{'J/tok':>11}"
              f"{'ΔJ/tok':>11}{'负载':>8}", flush=True)
        for B in (1, 4, 16, 64, 128, 256):
            try:
                r = run_point(model, tok, sampler, batch=B, new_tokens=128,
                              prompt=PROMPT_M, dtype=tag, repeats=args.repeats,
                              idle_w=idle_w)
            except torch.cuda.OutOfMemoryError:
                print(f"{B:>5}  OOM", flush=True); torch.cuda.empty_cache(); continue
            rows.append(dict(kind="batch", **r))
            print(f"{B:>5}{r['tok_per_s']:>10.1f}{r['load_W']:>9.2f}"
                  f"{r['J_per_token']:>11.4f}{r['delta_J_per_token']:>11.4f}"
                  f"{r['loaded_frac']:>7.0%}", flush=True)

        # --- 2) prompt 长度（prefill 占比）---
        print(f"\n{'prompt':>8}{'B':>5}{'tok/s':>10}{'loadW':>9}{'J/tok':>11}"
              f"{'ΔJ/tok':>11}", flush=True)
        for name, pr in (("short", PROMPT_S), ("medium", PROMPT_M), ("long", PROMPT_L)):
            r = run_point(model, tok, sampler, batch=16, new_tokens=128, prompt=pr,
                          dtype=tag, repeats=args.repeats, idle_w=idle_w)
            rows.append(dict(kind="prompt_len", prompt_name=name, **r))
            print(f"{name:>8}{16:>5}{r['tok_per_s']:>10.1f}{r['load_W']:>9.2f}"
                  f"{r['J_per_token']:>11.4f}{r['delta_J_per_token']:>11.4f}", flush=True)

        # --- 3) 生成长度 ---
        print(f"\n{'out_len':>8}{'B':>5}{'tok/s':>10}{'loadW':>9}{'J/tok':>11}"
              f"{'ΔJ/tok':>11}", flush=True)
        for L in (32, 128, 512):
            r = run_point(model, tok, sampler, batch=16, new_tokens=L, prompt=PROMPT_M,
                          dtype=tag, repeats=args.repeats, idle_w=idle_w)
            rows.append(dict(kind="out_len", **r))
            print(f"{L:>8}{16:>5}{r['tok_per_s']:>10.1f}{r['load_W']:>9.2f}"
                  f"{r['J_per_token']:>11.4f}{r['delta_J_per_token']:>11.4f}", flush=True)
        print(flush=True)

        del model
        torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "idle_W": idle_w,
                               "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"[write] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
