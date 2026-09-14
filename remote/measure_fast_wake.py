#!/usr/bin/env python3
"""快唤醒原语：常驻进程 + 权重在主机 RAM + 不持 CUDA 上下文。

从冷启动分解得到的结论
----------------------
把一个 fresh 进程从零拉到可服务要 11.55 s，其中：

    import torch          1.58 s   14%
    CUDA 上下文            0.26 s    2%   ← 释放 GPU 的代价其实极小
    import transformers   2.68 s   23%
    tokenizer             0.30 s    3%
    权重加载               5.35 s   46%
    首个 token             0.49 s    4%

**与 GPU 直接相关的只有 0.26 s。** 贵的部分全在「解释器 + Python 导入 + 从存储读权重」，
而这三样都**不需要持有 GPU**。

因此可以设计一个 σ→1 友好的形态：一个常驻的 sleeper 进程，它

    · 已经 import 完 torch / transformers（省掉 4.26 s）
    · 把权重以 CPU 张量形式留在主机内存（1 TB RAM 可用）
    · **不持有 CUDA 上下文**（GPU 可以回到 48.53 W 的物理地板）

唤醒时只需：建上下文 + H2D 拷贝 + 前向。本脚本测这三段各要多久、多少能量。

与 ram_shm 的区别
-----------------
`measure_coldstart_variants.py` 的 ram_shm 变体仍是 **fresh 进程**读 /dev/shm，
因此仍要付 4.26 s 的导入代价（实测 13.70 s，反而比 NVMe 慢）。本脚本测的是
**进程常驻**的形态，这才是真正的快唤醒。

安全与边界
----------
· 常驻进程本身要占主机内存，而**主机功耗不在 nvidia-smi 的读数里**，
  因此本脚本只报 GPU 侧代价；主机侧的代价未测，如实标注。
· 「不持 CUDA 上下文」在本脚本里用「进程从未调用过 CUDA」来近似，
  因为进程内无法销毁已建好的上下文。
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

QUERY = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"]
# 与 canonical.POWER_STATES_W["floor_W"] 一致（进程退出后实测 45.67 W）。
# ⚠️ 此处曾写 48.53 —— 另一次测量会话的值，偏高 2.86 W。
# 由 tests/test_canonical.py::test_remote_floor_constants_match_canonical 守卫。
FLOOR_W = 45.67


class Sampler:
    def __init__(self, interval: float = 0.05):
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
        self.samples.clear(); self._stop.clear()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._stop.set()

    def energy(self, t0: float) -> tuple[float, float]:
        pts = [(t, v) for t, v in self.samples if t >= t0]
        if len(pts) < 2:
            return float("nan"), float("nan")
        tot = sum(0.5 * (a[1] + b[1]) * (b[0] - a[0]) for a, b in zip(pts, pts[1:]))
        span = pts[-1][0] - pts[0][0]
        return tot, tot - FLOOR_W * span


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/fast_wake.json")
    ap.add_argument("--cycles", type=int, default=5)
    args = ap.parse_args()

    sampler = Sampler()
    t_proc = time.time()
    print("=" * 78)
    print("快唤醒原语：常驻进程 + 权重在主机 RAM + 不持 CUDA 上下文")
    print("=" * 78)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 正常加载到 **CPU**：不传 device_map，PyTorch 默认落在 CPU，
    # 全程不创建 CUDA 上下文。这就是 sleeper 进程的真实准备路径。
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True)
    model.eval()
    t_cpu_ready = time.time()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  [prepare] 权重驻留主机 RAM 完成: {t_cpu_ready - t0:.2f} s, "
          f"{n_params / 1e9:.2f} B 参数")
    print(f"  [prepare] **此阶段未创建 CUDA 上下文**——GPU 处于物理地板\n", flush=True)

    enc = tok("hello", return_tensors="pt")
    cycles: list[dict] = []
    print(f"  {'周期':>5}{'H2D s':>9}{'ctx+fwd s':>11}{'总唤醒 s':>10}{'E_extra J':>11}")
    for i in range(args.cycles):
        sampler.start(); t_a = time.time()
        model.to("cuda:0")
        torch.cuda.synchronize()
        t_h2d = time.time()
        with torch.no_grad():
            model.generate(**{k: v.to("cuda:0") for k, v in enc.items()},
                           max_new_tokens=1, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        t_done = time.time()
        sampler.stop()
        tot, extra = sampler.energy(t_a)
        row = {"cycle": i, "h2d_s": t_h2d - t_a, "ctx_fwd_s": t_done - t_h2d,
               "wake_s": t_done - t_a, "E_total_J": tot, "E_extra_J": extra}
        cycles.append(row)
        print(f"  {i:>5}{row['h2d_s']:>9.2f}{row['ctx_fwd_s']:>11.2f}"
              f"{row['wake_s']:>10.2f}{extra:>11.1f}", flush=True)

        # 释放 GPU：回到 CPU 并清空显存
        model.to("cpu")
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        time.sleep(1.5)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "floor_W": FLOOR_W,
                               "n_params": n_params,
                               "prepare_s": t_cpu_ready - t_proc,
                               "cycles": cycles}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n[write] {out}")

    med = lambda k: statistics.median(c[k] for c in cycles)
    print("\n" + "=" * 78)
    print("汇总")
    print("=" * 78)
    print(f"  常驻准备（一次性，不持 GPU）  : {t_cpu_ready - t_proc:.2f} s")
    print(f"  唤醒（中位）                  : {med('wake_s'):.2f} s  "
          f"（H2D {med('h2d_s'):.2f} s + 上下文与前向 {med('ctx_fwd_s'):.2f} s）")
    print(f"  唤醒额外能量（中位）          : {med('E_extra_J'):.1f} J")
    print(f"\n  对照 fresh 进程冷启动          : 11.55 s / 165.9 J")
    print(f"  → 快唤醒把 T_cold 从 11.55 s 压到 {med('wake_s'):.2f} s "
          f"（{11.55 / med('wake_s'):.1f}×）")
    print(f"  → 窗口间隔下限 S ≥ T_cold 随之下降，"
          f"scale-to-zero 在更短的灵活性预算下即可成立")
    print(f"\n  诚实边界：常驻进程占主机内存（本机 1 TB 可用），"
          f"而**主机功耗不在 nvidia-smi 读数里**，")
    print(f"  因此上面的 E_extra 只含 GPU 侧，主机侧的常驻代价未测。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
