#!/usr/bin/env python3
"""CUDA 上下文释放后的残余功率：sleeper 形态到底能不能让 GPU 回到地板？

为什么必须先测这个
------------------
`eval/wake_tiers.py` 提出的 **L2 sleeper** 形态是：常驻进程把权重留在主机 RAM、
用 `.to('cpu') + empty_cache()` 释放显存、**从不销毁 CUDA 上下文**，从而让 GPU
回到 48.53 W 的物理地板，同时唤醒只需 H2D（2.54 s / 45.9 J）。

但 `remote/measure_power_states.py` 早已测到：**释放模型（`.to('cpu')` 类操作）
只会把功率从 68.98 W 降到 67.16 W** —— 只降 1.8 W，远不到地板。

若如此，sleeper 的待机功率仍是 ~67 W，**σ→1 不成立**，L2 层级对 σ 框架无效。
那整条设计线就要改：只有「进程退出」才能真正回到地板（代价是 L0 的 11.55 s）。

本脚本用一个父进程连续采样、子进程分阶段操作的方式，把这件事钉死：

    阶段 1  无 CUDA 上下文（地板基准）
    阶段 2  仅建上下文
    阶段 3  模型载入显存
    阶段 4  .to('cpu') + empty_cache()
    阶段 5  再 gc + empty_cache（穷尽进程内手段）
    阶段 6  子进程退出 → 父进程继续采样

判据：阶段 5 与阶段 1 的差 = **不可回收的上下文残余**。若它接近 20 W，
则「不销毁上下文的快速休眠」这条路被证否。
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

QUERY = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"]
PHASE_SECONDS = 12.0


class Sampler:
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.samples: list[tuple[float, float]] = []
        self.phases: list[tuple[str, float, float]] = []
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

    def mark(self, name: str) -> None:
        self.phases.append((name, time.time(), 0.0))

    def close_phase(self) -> None:
        if self.phases:
            name, t0, _ = self.phases[-1]
            self.phases[-1] = (name, t0, time.time())

    def phase_stats(self) -> list[dict]:
        out = []
        for name, t0, t1 in self.phases:
            lo, hi = t0 + 2.0, t1 - 1.0        # 掐掉过渡
            pts = [v for t, v in self.samples if lo <= t <= hi]
            if not pts:
                pts = [v for t, v in self.samples if t0 <= t <= t1]
            if pts:
                out.append({"phase": name, "n": len(pts),
                            "median_W": statistics.median(pts),
                            "min_W": min(pts)})
        return out


def child(model: str) -> int:
    """子进程：分阶段操作，每步用 stderr 打点，父进程据此切分段。"""
    def say(tag: str) -> None:
        sys.stderr.write(f"@@PHASE@@{tag}\n")
        sys.stderr.flush()

    say("2_context_only")
    import torch
    torch.zeros(1, device="cuda:0")
    torch.cuda.synchronize()
    time.sleep(PHASE_SECONDS)

    say("3_model_on_gpu")
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(
        model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    m.eval()
    torch.cuda.synchronize()
    time.sleep(PHASE_SECONDS)

    say("4_to_cpu_empty_cache")
    m.to("cpu")
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    time.sleep(PHASE_SECONDS)

    say("5_exhaust")
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    try:
        torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass
    del m
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(PHASE_SECONDS)

    say("6_exit")
    return 0


def main() -> int:
    if "--child" in sys.argv:
        i = sys.argv.index("--model") if "--model" in sys.argv else None
        return child(sys.argv[i + 1] if i else
                     "/root/autodl-tmp/models/Qwen2.5-7B-Instruct")

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/context_residual.json")
    args = ap.parse_args()

    print("=" * 78)
    print("CUDA 上下文残余：不销毁上下文能把 GPU 降到地板吗？")
    print("=" * 78)

    s = Sampler()
    s.start()
    s.mark("1_no_context")
    time.sleep(PHASE_SECONDS)
    s.close_phase()

    p = subprocess.Popen([sys.executable, __file__, "--child", "--model", args.model],
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    for line in p.stderr:
        line = line.strip()
        if line.startswith("@@PHASE@@"):
            s.close_phase()
            s.mark(line[len("@@PHASE@@"):])
    p.wait()
    s.close_phase()

    s.mark("7_after_exit")
    time.sleep(PHASE_SECONDS)
    s.close_phase()
    s.stop()
    time.sleep(0.3)

    stats = s.phase_stats()
    base = next((r["median_W"] for r in stats if r["phase"] == "1_no_context"), None)
    print(f"\n  {'阶段':<26}{'中位 W':>10}{'最小 W':>10}{'相对地板':>12}")
    print("  " + "-" * 60)
    for r in stats:
        rel = (r["median_W"] - base) if base is not None else float("nan")
        print(f"  {r['phase']:<26}{r['median_W']:>10.2f}{r['min_W']:>10.2f}"
              f"{rel:>+11.2f}")
    print(f"\n  地板基准（阶段 1） = {base:.2f} W" if base else "")

    exhaust = next((r["median_W"] for r in stats if r["phase"] == "5_exhaust"), None)
    after = next((r["median_W"] for r in stats if r["phase"] == "7_after_exit"), None)
    if base and exhaust:
        residual = exhaust - base
        print(f"\n  进程内穷尽手段后的残余 = {residual:+.2f} W")
        if residual > 10:
            print("  → **sleeper 形态无法回到地板**：不销毁 CUDA 上下文，"
                  "待机功率仍显著高于物理地板。")
            print("     L2 层级对 σ 框架**无效**——σ→1 必须靠进程退出（L0）。")
        else:
            print("  → sleeper 形态可以回到地板，L2 层级有效。")
    if after and base:
        print(f"  进程退出后 = {after - base:+.2f} W（应接近 0）")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"floor_W": base, "phases": stats,
                               "residual_W": (exhaust - base) if (base and exhaust) else None,
                               "after_exit_delta_W": (after - base) if (base and after) else None},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[write] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
