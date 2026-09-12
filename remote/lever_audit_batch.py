#!/usr/bin/env python3
"""Lever 审计 · 最小验证：batch size 到底能不能降低 joules per token？

这是整个方向的**止损点**。若连 batch size（权重读取摊薄，理论上最可能有效的旋钮）
都不降低 J/token，那 precision / KV-cache / speculative 等旋钮几乎不可能有效，
整个「碳感知精度切换」方向可以就此放弃。

方法论（直接来自 CASB 审计的教训）
----------------------------------
上一轮我们被抓到三重误差，这里逐条防住：

  1. **必须分开负载段与空转段**。CASB 的「省电 10.9%」是占空比假象：
     full 窗口 91% 满载、bridge 只有 83%，比均值等于比占空比。
     → 本脚本记录每个功率采样的时间戳，**只统计 [t_start+margin, t_end-margin] 内的采样**。

  2. **必须报 J/token，不只是功率**。功率降但吞吐降更多 → 每 token 能量反而升高。
     → 同时输出两列，让不一致立刻可见。

  3. **必须匹配工作量**。不同 batch 若生成的 token 总数不同，比较无意义。
     → 固定 (batch_size × max_new_tokens)，只让 batch 变。

  4. **必须有预热**。首次前向含 CUDA graph/allocator 开销，会拉高功率峰值。
     → 每个配置先跑一轮不计入。

输出：JSON + 表格，含 B / tok·s⁻¹ / 负载段功率 / J·token⁻¹ / 以及「窗口均值功率」
（后者用于**展示陷阱**：与负载段功率的差距即为占空比污染）。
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
IDLE_THR_W = 100.0          # 低于此视为空转（与 CASB 审计保持一致）
MARGIN_S = 0.5              # 负载窗口两端各裁掉的秒数


class PowerSampler:
    """后台每 interval_ms 采一次 GPU 功率，记录时间戳。"""

    def __init__(self, interval_ms: int = 100):
        self.interval = interval_ms / 1000.0
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            t = time.time()
            try:
                out = subprocess.run(POWER_CSV, capture_output=True, text=True,
                                     timeout=5).stdout.strip().splitlines()[0]
                self.samples.append((t, float(out)))
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def stop(self) -> None:
        self._stop.set()
        if self._th:
            self._th.join(timeout=5)

    def stats(self, t0: float, t1: float) -> dict:
        """返回负载段统计 + 全窗统计（用于对比陷阱）。"""
        all_p = [p for _, p in self.samples]
        lo, hi = t0 + MARGIN_S, t1 - MARGIN_S
        load_p = [p for t, p in self.samples if lo <= t <= hi]
        if not load_p:                       # 窗口太短，退化为全窗
            load_p = all_p
        idle_p = [p for p in load_p if p < IDLE_THR_W]
        loaded = [p for p in load_p if p >= IDLE_THR_W] or load_p
        return {
            "n_all": len(all_p),
            "n_load": len(load_p),
            "window_mean_W": statistics.fmean(all_p) if all_p else float("nan"),
            "load_mean_W": statistics.fmean(load_p) if load_p else float("nan"),
            "load_median_W": statistics.median(load_p) if load_p else float("nan"),
            "loaded_only_mean_W": statistics.fmean(loaded),
            "loaded_frac": len(loaded) / len(load_p) if load_p else float("nan"),
            "idle_mean_W": statistics.fmean(idle_p) if idle_p else float("nan"),
        }


def load_model(path: str, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    # decoder-only 批生成必须左填充
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, device_map="cuda:0", trust_remote_code=True)
    model.eval()
    return model, tok


PROMPTS = [
    "Explain why the sky is blue, in about one hundred words.",
    "Write a short paragraph about the history of computing.",
    "Describe how a refrigerator works.",
    "Summarise the plot of a detective novel.",
    "What are the main causes of inflation? Answer briefly.",
    "Describe the water cycle.",
    "Explain what a hash table is.",
    "Write a short poem about the sea.",
    "What is the difference between TCP and UDP?",
    "Explain why the moon has phases.",
    "Describe how vaccines work.",
    "What causes earthquakes? Answer in a paragraph.",
    "Explain the concept of opportunity cost.",
    "Describe the life cycle of a star.",
    "What is a Fourier transform used for?",
    "Explain how a bicycle stays upright.",
    "Describe the rules of chess briefly.",
    "What is the greenhouse effect?",
    "Explain how a compiler works.",
    "Describe the plot of a science fiction story.",
    "What is Bayesian inference?",
    "Explain why leaves change colour in autumn.",
    "Describe how a battery stores energy.",
    "What is the difference between a process and a thread?",
    "Explain the idea of a confidence interval.",
    "Describe how birds navigate during migration.",
    "What is a Turing machine?",
    "Explain the causes of the seasons.",
    "Describe how a microwave oven heats food.",
    "What is gradient descent?",
    "Explain how antibiotics work.",
    "Describe the structure of an atom.",
    "What is a p-value?",
    "Explain how a hard drive stores data.",
    "Describe the water treatment process.",
    "What is the difference between weather and climate?",
    "Explain how encryption works.",
    "Describe how the heart pumps blood.",
    "What is a pointer in programming?",
    "Explain the concept of entropy.",
    "Describe how a rocket reaches orbit.",
    "What is natural selection?",
    "Explain how a search engine ranks pages.",
    "Describe the lifecycle of a butterfly.",
    "What is the central limit theorem?",
    "Explain how a transistor works.",
    "Describe the causes of ocean tides.",
    "What is a Markov chain?",
    "Explain how the immune system remembers infections.",
    "Describe how a suspension bridge carries load.",
    "What is the difference between correlation and causation?",
    "Explain how satellite navigation works.",
    "Describe the process of photosynthesis.",
    "What is a hash collision?",
    "Explain how noise-cancelling headphones work.",
    "Describe how a nuclear reactor generates power.",
    "What is the difference between RAM and ROM?",
    "Explain how a zipper works.",
    "Describe the formation of a rainbow.",
    "What is a differential equation?",
    "Explain how a GPS receiver determines position.",
    "Describe how paper is recycled.",
    "What is the role of mitochondria?",
    "Explain how a Stirling engine operates.",
    "Describe the greenhouse gas effect on oceans.",
    "What is a Bloom filter?",
    "Explain how a pacemaker regulates heartbeat.",
]


def run_point(model, tok, batch_size: int, new_tokens: int, repeats: int,
              sampler: PowerSampler, reps_per_config: int) -> dict:
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(batch_size)]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
    n_in = int(enc["input_ids"].shape[1])

    # ---- 预热（不计入）----
    with torch.no_grad():
        model.generate(**enc, max_new_tokens=8, do_sample=False,
                       pad_token_id=tok.pad_token_id)

    runs = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        sampler.start()
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=new_tokens,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        t1 = time.time()
        sampler.stop()
        n_new = int((out.shape[1] - n_in) * batch_size)
        st = sampler.stats(t0, t1)
        st.update(batch=batch_size, tokens=n_new, elapsed_s=t1 - t0,
                  tok_per_s=n_new / (t1 - t0))
        runs.append(st)

    def med(k):
        # 注意：NaN != NaN，用它过滤 NaN 后列表可能为空（例如全程满载时没有
        # 低于阈值的"空转"采样）。此时回退为该键的均值，再不行返回 NaN。
        vals = [r[k] for r in runs if isinstance(r.get(k), (int, float)) and r[k] == r[k]]
        if vals:
            return statistics.median(vals)
        vals = [r[k] for r in runs if isinstance(r.get(k), (int, float))]
        return statistics.fmean(vals) if vals else float("nan")

    elapsed = med("elapsed_s")
    tokens = med("tokens")
    load_w = med("loaded_only_mean_W")
    return {
        "batch": batch_size,
        "tokens": tokens,
        "elapsed_s": elapsed,
        "tok_per_s": tokens / elapsed,
        "window_mean_W": med("window_mean_W"),
        "load_mean_W": med("load_mean_W"),
        "loaded_only_mean_W": load_w,
        "loaded_frac": med("loaded_frac"),
        "idle_mean_W": med("idle_mean_W"),
        "J_per_token_load": load_w / (tokens / elapsed),
        "J_per_token_window": med("window_mean_W") / (tokens / elapsed),
        "runs": runs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--batches", default="1,2,4,8,16,32,64")
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/batch_scan.json")
    args = ap.parse_args()

    sampler = PowerSampler(interval_ms=100)
    print(f"[load] {args.model}", flush=True)
    model, tok = load_model(args.model)
    print(f"[load] done. GPU={torch.cuda.get_device_name(0)}", flush=True)

    # --- 先测空闲功率作为参照 ---
    time.sleep(5)
    idle = []
    for _ in range(30):
        try:
            idle.append(float(subprocess.run(POWER_CSV, capture_output=True, text=True,
                                             timeout=5).stdout.strip().splitlines()[0]))
        except Exception:
            pass
        time.sleep(0.1)
    idle_mean = statistics.fmean(idle) if idle else float("nan")
    print(f"[idle] {idle_mean:.2f} W\n", flush=True)

    BATCHES = [int(x) for x in args.batches.split(",")]
    rows = []
    print(f"{'B':>4}{'tokens':>9}{'sec':>8}{'tok/s':>10}"
          f"{'winW':>9}{'loadW':>9}{'J/tok(load)':>13}{'J/tok(win)':>12}{'负载占比':>10}",
          flush=True)
    for B in BATCHES:
        try:
            r = run_point(model, tok, B, args.new_tokens, args.repeats, sampler,
                          reps_per_config=args.repeats)
        except torch.cuda.OutOfMemoryError:
            print(f"{B:>4}  OOM，跳过", flush=True)
            torch.cuda.empty_cache()
            continue
        rows.append(r)
        print(f"{B:>4}{r['tokens']:>9}{r['elapsed_s']:>8.2f}{r['tok_per_s']:>10.1f}"
              f"{r['window_mean_W']:>9.2f}{r['loaded_only_mean_W']:>9.2f}"
              f"{r['J_per_token_load']:>13.4f}{r['J_per_token_window']:>12.4f}"
              f"{r['loaded_frac']:>9.0%}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "idle_W": idle_mean,
                               "new_tokens": args.new_tokens, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[write] {out}", flush=True)

    if rows:
        base, best = rows[0], min(rows, key=lambda r: r["J_per_token_load"])
        print(f"\nbatch=1   : {base['J_per_token_load']:.4f} J/token")
        print(f"batch={best['batch']:<3} : {best['J_per_token_load']:.4f} J/token  "
              f"({best['J_per_token_load']/base['J_per_token_load']-1:+.1%})")
        print(f"\n判读：若最优 batch 的 J/token 相对 batch=1 没有明显下降（>15%），")
        print(f"      则「用 batch 换碳」不成立，整个精度/配置切换方向应放弃。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
