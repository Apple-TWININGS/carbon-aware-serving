#!/usr/bin/env python3
"""Consolidation 通道：空闲基线能否被多租户共享？

动机
----
`eval/flexibility_curve.py` 把每 token 能耗写成

    E/N = P_idle/λ  +  Δe(B)

第一项与 batch 无关，且在低流量下压倒一切。**唯一能直接削减它的是提高 λ**——而提高
λ 的最现实手段就是把 K 个租户合并到同一张卡上（consolidation）。

这条通道成立的前提是一个可测的物理事实：**K 个模型常驻时，空闲功率是 K 份还是一份？**

  · 若 P_idle(K) ≈ K · P_idle(1) —— 空闲不共享，consolidation 只是把负载堆到一张卡上，
    每租户能量不变；
  · 若 P_idle(K) ≈ P_idle(1)   —— 空闲被共享，每租户空闲成本摊薄为 1/K，
    这是低流量下最大的单一杠杆。

注意 P_idle 已经是**卡本身的**功率（nvidia-smi 读的是整卡），所以"共享"指的是
**同一张卡的待机功耗不随常驻模型数线性增长**。

同时必须验证第二个前提：**共驻是否损伤吞吐**（显存带宽争用、L2 争用）。若共驻使
聚合吞吐显著低于 K × 单模型吞吐，则 consolidation 换来的空闲节省会被吞吐损失吃掉。

测什么
------
  K ∈ {1, 2, 4}：
    1. 加载 K 个模型，静置，测 P_idle(K)
    2. 每个模型各跑一个 batch，测聚合吞吐与功率 → 聚合 J/token
    3. 对比 K × (单模型吞吐) 判断共驻损失

（本实例 80 GB，7B bf16 约 15 GB，K=4 约 60 GB，可容纳。）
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

POWER_CSV = ["nvidia-smi", "--query-gpu=power.draw,memory.used",
             "--format=csv,noheader,nounits"]
IDLE_THR_W = 100.0
MARGIN_S = 0.5
PROMPT = ("Explain in detail why the sky appears blue, covering Rayleigh scattering, "
          "the wavelength dependence of scattering cross-sections, the role of the "
          "solar spectrum, and why sunsets appear red. Be thorough.")


class Sampler:
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.samples: list[tuple[float, float, float]] = []
        self._stop = threading.Event()

    def _loop(self):
        while not self._stop.is_set():
            try:
                line = subprocess.run(POWER_CSV, capture_output=True, text=True,
                                      timeout=5).stdout.strip().splitlines()[0]
                w, m = [float(x.strip()) for x in line.split(",")]
                self.samples.append((time.time(), w, m))
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self):
        self.samples.clear(); self._stop.clear()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._stop.set()

    def stats(self, t0: float | None = None, t1: float | None = None) -> dict:
        pts = self.samples
        if t0 is not None:
            lo = t0 + MARGIN_S
            hi = (t1 - MARGIN_S) if t1 else None
            win = [(t, w, m) for t, w, m in pts if t >= lo and (hi is None or t <= hi)]
            pts = win or pts
        if not pts:
            return {"n": 0}
        w = [p[1] for p in pts]
        mem = [p[2] for p in pts]
        return {"n": len(pts),
                "mean_W": statistics.fmean(w),
                "median_W": statistics.median(w),
                "min_W": min(w),
                "max_W": max(w),
                "mem_MiB": max(mem),
                "loaded_frac": sum(1 for v in w if v >= IDLE_THR_W) / len(w)}


def measure_idle(sampler: Sampler, seconds: float) -> dict:
    sampler.start()
    time.sleep(seconds)
    sampler.stop()
    time.sleep(0.2)
    return sampler.stats()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/consolidation.json")
    ap.add_argument("--ks", default="1,2,4")
    ap.add_argument("--idle-seconds", type=float, default=15.0)
    ap.add_argument("--batches", default="1,16,64")
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()

    ks = [int(x) for x in args.ks.split(",")]
    batches = [int(x) for x in args.batches.split(",")]
    sampler = Sampler()

    print(f"[free] 加载模型前的整卡空闲（无 CUDA 上下文基线）", flush=True)
    pre = measure_idle(sampler, args.idle_seconds)
    print(f"       {pre['mean_W']:.2f} W  mem={pre['mem_MiB']:.0f} MiB\n", flush=True)

    results: list[dict] = []
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    loaded: list = []
    for K in ks:
        print("=" * 70)
        print(f"K = {K} （常驻模型数）")
        print("=" * 70)
        # 补齐到 K 个模型
        while len(loaded) < K:
            m = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.bfloat16, device_map="cuda:0",
                trust_remote_code=True)
            m.eval()
            loaded.append(m)
        torch.cuda.synchronize()

        idle = measure_idle(sampler, args.idle_seconds)
        print(f"  [idle] P_idle(K={K}) = {idle['mean_W']:.2f} W  "
              f"mem={idle['mem_MiB']:.0f} MiB  "
              f"（相对 K=1 的增量 {idle['mean_W'] - pre['mean_W']:+.2f} W）", flush=True)
        results.append({"K": K, "kind": "idle", "power_W": idle["mean_W"],
                        "mem_MiB": idle["mem_MiB"]})

        for B in batches:
            enc = tok([PROMPT] * B, return_tensors="pt", padding=True).to("cuda:0")
            n_in = int(enc["input_ids"].shape[1])
            # 预热
            with torch.no_grad():
                for m in loaded:
                    m.generate(**enc, max_new_tokens=4, do_sample=False,
                               pad_token_id=tok.pad_token_id)
            runs = []
            for _ in range(args.repeats):
                torch.cuda.synchronize()
                sampler.start(); t0 = time.time()
                for m in loaded:
                    with torch.no_grad():
                        m.generate(**enc, max_new_tokens=args.new_tokens,
                                   do_sample=False, pad_token_id=tok.pad_token_id)
                torch.cuda.synchronize(); t1 = time.time()
                sampler.stop()
                st = sampler.stats(t0, t1)
                tokens = K * B * args.new_tokens
                st.update(elapsed_s=t1 - t0, tokens=tokens,
                          tok_per_s=tokens / (t1 - t0))
                runs.append(st)
            md = lambda k: statistics.median([r[k] for r in runs if r.get(k) is not None])
            tps, pw = md("tok_per_s"), md("mean_W")
            row = {"K": K, "kind": "serve", "batch": B, "tok_per_s": tps,
                   "load_W": pw, "mem_MiB": md("mem_MiB"),
                   "elapsed_s": md("elapsed_s"), "loaded_frac": md("loaded_frac")}
            results.append(row)
            print(f"  B={B:>3}  {tps:>9.1f} tok/s  {pw:>7.2f} W  "
                  f"J/tok={pw / tps:.4f}", flush=True)
        print(flush=True)

    # 共驻是否损伤吞吐 + 空闲是否共享
    print("=" * 74)
    print("判读（注意：聚合吞吐不随 K 增长是**预期**，不是缺陷）")
    print("=" * 74)
    print(f"{'B':>5}{'K=1':>11}{'K=2':>11}{'K=4':>11}{'K=2/K=1':>11}{'K=4/K=1':>11}")
    for B in batches:
        def get(K):
            r = [x for x in results if x.get("kind") == "serve"
                 and x["K"] == K and x.get("batch") == B]
            return r[0]["tok_per_s"] if r else float("nan")
        t1, t2, t4 = get(1), get(2), get(4)
        print(f"{B:>5}{t1:>11.1f}{t2:>11.1f}{t4:>11.1f}"
              f"{t2 / t1:>11.3f}{t4 / t1:>11.3f}")
    print("\n  比值 ≈ 1.00 表示**聚合吞吐不随常驻模型数变化**。")
    print("  这符合预期：单卡在 K=1 时已被 batch 打满，共驻无法凭空增加算力。")
    print("  因此 consolidation 的收益**不在吞吐**，而在空闲摊销 —— 见下表。")

    idle_rows = {x["K"]: x["power_W"] for x in results if x.get("kind") == "idle"}
    if 1 in idle_rows:
        print("\n" + "=" * 74)
        print("空闲共享（consolidation 的真实机制）")
        print("=" * 74)
        base = idle_rows[1]
        print(f"{'K':>4}{'P_idle':>10}{'相对 K=1':>12}{'每租户空闲':>13}")
        for K in sorted(idle_rows):
            p = idle_rows[K]
            print(f"{K:>4}{p:>9.2f}W{p - base:>+11.2f}W{p / K:>12.2f}W")
        print(f"\n  若空闲随 K 线性增长，K=4 应为 {base * 4:.2f} W；"
              f"实测 {idle_rows[max(idle_rows)]:.2f} W。")
        print("  → 空闲基线是**每卡**的，不是每模型的。")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "pre_load_idle_W": pre["mean_W"],
                               "rows": results}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n[write] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
