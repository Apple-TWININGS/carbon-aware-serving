#!/usr/bin/env python3
"""测量「唤醒代价」：从进程启动到能吐出第一个 token 的时间与能量。

为什么这是决定性的
------------------
功率态测量显示：持有一个 CUDA 上下文的空闲功率约 67–70 W，而无上下文的物理地板
约 48.5 W。因此休眠通道的理论上限只有 ~28%，且**必须销毁 CUDA 上下文**（释放模型
本身不省电）。

这条通道能否成立，完全取决于唤醒代价：
    占空比净收益 = (P_idle − P_floor)/λ − P_idle/thr(B) − W_wake·λ_cycle
唤醒一次要付 W_wake 焦耳。若唤醒需要 T_wake 秒且 T_wake ≫ 1/λ，则低流量下占空比
反而更耗能。

本脚本测出 T_wake 与 W_wake 的分布，供 elasticity.py 的占空比通道定标。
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

T_START = time.time()          # 进程最早的可用时间戳

QUERY = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"]


class Sampler:
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()

    def _loop(self):
        while not self._stop.is_set():
            try:
                v = float(subprocess.run(QUERY, capture_output=True, text=True,
                                         timeout=5).stdout.strip().splitlines()[0])
                self.samples.append((time.time(), v))
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self):
        self._stop.clear()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._stop.set()

    def energy_since(self, t0: float) -> float:
        """梯形积分，返回 [t0, now] 的焦耳数。"""
        pts = [(t, v) for t, v in self.samples if t >= t0]
        if len(pts) < 2:
            return float("nan")
        e = 0.0
        for (t1, v1), (t2, v2) in zip(pts, pts[1:]):
            e += 0.5 * (v1 + v2) * (t2 - t1)
        return e


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/wake_cost.json")
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()

    s = Sampler()
    s.start()
    time.sleep(1.0)

    marks: dict[str, float] = {"t_start": T_START}

    import torch
    torch.zeros(1, device="cuda:0")          # 建立 CUDA 上下文
    torch.cuda.synchronize()
    marks["t_context"] = time.time()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    marks["t_tokenizer"] = time.time()

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model.eval()
    torch.cuda.synchronize()
    marks["t_model"] = time.time()

    enc = tok("hello", return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        model.generate(**enc, max_new_tokens=1, do_sample=False,
                       pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    marks["t_first_token"] = time.time()
    s.stop()
    time.sleep(0.3)

    base = marks["t_start"]
    phases = {k: marks[k] - base for k in
              ("t_context", "t_tokenizer", "t_model", "t_first_token")}
    deltas = {}
    keys = ["t_start", "t_context", "t_tokenizer", "t_model", "t_first_token"]
    for a, b in zip(keys, keys[1:]):
        deltas[f"{a}→{b}"] = marks[b] - marks[a]

    # 能量：以「无上下文地板功率」为基线，只算**额外**付出的电
    # 与 canonical.POWER_STATES_W["floor_W"] 一致（45.67 W）；此前写 48.53，
    # 是另一次测量会话的值，偏高 2.86 W。由 test_remote_floor_constants 守卫。
    floor = 45.67
    e_total = s.energy_since(base)
    t_wake = phases["t_first_token"]
    e_extra = e_total - floor * t_wake

    res = {"model": args.model, "phases_s": phases, "deltas_s": deltas,
           "t_wake_s": t_wake, "energy_total_J": e_total,
           "energy_extra_over_floor_J": e_extra,
           "floor_W": floor,
           "mean_power_during_wake_W": e_total / t_wake if t_wake > 0 else float("nan")}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{'阶段':>28}{'累计 s':>10}{'本段 s':>10}")
    for k, v in phases.items():
        print(f"{k:>28}{v:>10.2f}{deltas.get(k, 0.0):>10.2f}")
    print(f"\n唤醒总时间 T_wake      = {t_wake:.2f} s")
    print(f"唤醒总能量             = {e_total:.1f} J")
    print(f"其中超出地板的部分     = {e_extra:.1f} J")
    print(f"唤醒期平均功率         = {res['mean_power_during_wake_W']:.1f} W")
    print(f"\n[write] {out}")

    print("\n=== 占空比可行性：唤醒代价按周期摊销 ===")
    print(f"{'λ tok/s':>9}{'周期 s':>9}{'周期内 token':>14}{'唤醒 J/token':>14}")
    for lam in (1.0, 4.0, 16.0, 64.0):
        for cyc in (60, 300, 900, 3600):
            if cyc <= t_wake * 2:
                continue
            n = lam * cyc
            print(f"{lam:>9.0f}{cyc:>9}{n:>14.0f}{e_extra / n:>14.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
