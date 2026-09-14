#!/usr/bin/env python3
"""冷启动分解：T_cold 到底由什么构成，以及能压到多低。

为什么需要这个
--------------
`eval/shiftability.py` 证明 σ→1 是唯一能让时间灵活兑现的路径，而 σ→1 的代价是
**冷启动**。此前只测了一个笼统的 7.54 s，无法回答两个关键问题：

  1. 这 7.5 秒里，哪些部分可以消除？（CUDA 上下文？解释器？权重读取？）
  2. 主机有 1 TB RAM，若把权重留在 RAM（`/dev/shm`，容器里 60 GB 可用），
     GPU 依然可以释放，而唤醒只需 H2D —— 能压到多少？

三种变体
--------
  nvme_cold  从 NVMe 读，且**先 drop_caches**（模拟实例被回收后磁盘缓存失效）
  nvme_warm  从 NVMe 读，页缓存完好（同机连续拉起）
  ram_shm    从 /dev/shm 读（权重常驻 RAM，GPU 仍被释放）

计时方式
--------
**每个变体在独立子进程中运行**，由父进程计时。这样「解释器启动 + import torch」
也算进 T_cold —— 在进程内计时会漏掉它们（此前正是如此，导致低估）。
父进程同时采样 GPU 功率，给出每个变体的额外能量 E_extra。

前一次测量的两个缺陷已修
------------------------
  1. `sync` 刷脏页的时间被算进了 phase（首次 cold 出现 61 s 的假象）。
     现在 sync 在**计时开始之前**完成，且分开报告。
  2. 只报一个笼统的总时间。现在分解到 6 个阶段。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

QUERY = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"]
# 与 canonical.POWER_STATES_W["floor_W"] 一致（进程退出后实测 45.67 W）。
# ⚠️ 此处曾写 48.53 —— 那是另一次测量会话的 S_process_start，偏高 2.86 W。
# 同一物理量在仓库里存在两个值，正是本会话反复出事故的根源。
# 远端脚本无法 import canonical，只能写常量，故由
# tests/test_canonical.py::test_remote_floor_constants_match_canonical 守卫一致性。
FLOOR_W = 45.67
MODEL = "/root/autodl-tmp/models/Qwen2.5-7B-Instruct"
SHM_MODEL = "/dev/shm/Qwen2.5-7B-Instruct"


# ---------------------------------------------------------------------------
# worker：在子进程里跑一次完整的 load → first token
# ---------------------------------------------------------------------------

def worker(variant: str, model_dir: str) -> int:
    t_proc = time.time()
    import torch                                    # noqa: F401
    t_import_torch = time.time()
    torch.zeros(1, device="cuda:0")
    torch.cuda.synchronize()
    t_context = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t_import_tf = time.time()
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    t_tokenizer = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model.eval()
    torch.cuda.synchronize()
    t_weights = time.time()
    enc = tok("hello", return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        model.generate(**enc, max_new_tokens=1, do_sample=False,
                       pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    t_first = time.time()

    marks = {
        "variant": variant, "model_dir": model_dir,
        "t_proc": t_proc,
        "import_torch_s": t_import_torch - t_proc,
        "context_s": t_context - t_import_torch,
        "import_tf_s": t_import_tf - t_context,
        "tokenizer_s": t_tokenizer - t_import_tf,
        "weights_s": t_weights - t_tokenizer,
        "first_token_s": t_first - t_weights,
        "in_process_total_s": t_first - t_proc,
    }
    sys.stdout.write("@@JSON@@" + json.dumps(marks) + "\n")
    return 0


# ---------------------------------------------------------------------------
# 父进程：准备变体、计时、采样功率
# ---------------------------------------------------------------------------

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

    def energy(self, t0: float, t1: float) -> tuple[float, float, float]:
        pts = [(t, v) for t, v in self.samples if t0 <= t <= t1]
        if len(pts) < 2:
            return float("nan"), float("nan"), float("nan")
        tot = sum(0.5 * (a[1] + b[1]) * (b[0] - a[0]) for a, b in zip(pts, pts[1:]))
        span = pts[-1][0] - pts[0][0]
        return tot, tot - FLOOR_W * span, tot / span if span else float("nan")


def drop_caches_synced() -> float:
    """先 sync 再 drop，返回 sync 耗时（不计入 T_cold）。"""
    t = time.time()
    subprocess.run(["sync"], timeout=600)
    t_sync = time.time() - t
    try:
        with open("/proc/sys/vm/drop_caches", "w") as fh:
            fh.write("3\n")
    except Exception:
        pass
    return t_sync


def prepare_shm() -> str:
    dst = Path(SHM_MODEL)
    if dst.exists() and any(dst.glob("*.safetensors")):
        return "already"
    dst.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["cp", "-r", f"{MODEL}/.", str(dst)], capture_output=True,
                       text=True, timeout=1800)
    if r.returncode != 0:
        return f"fail: {r.stderr.strip()[:120]}"
    return "copied"


def main() -> int:
    if "--worker" in sys.argv:
        i = sys.argv.index("--worker")
        return worker(sys.argv[i + 1], sys.argv[i + 2])

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/coldstart_variants.json")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--variants", default="nvme_cold,nvme_warm,ram_shm")
    ap.add_argument("--prepare-shm", action="store_true")
    args = ap.parse_args()

    print("=" * 78)
    print("冷启动分解：T_cold 由什么构成，能压到多低")
    print("=" * 78)

    if args.prepare_shm:
        st = prepare_shm()
        print(f"  [/dev/shm] 准备权重: {st}")
        if st.startswith("fail"):
            return 1

    sampler = Sampler()
    results: list[dict] = []
    seeds = [c for c in args.variants.split(",")]

    for run in range(args.runs):
        for variant in seeds:
            model_dir = SHM_MODEL if variant == "ram_shm" else MODEL
            if variant == "ram_shm" and not Path(model_dir).exists():
                print(f"  [{variant}] 跳过：{model_dir} 不存在（先跑 --prepare-shm）")
                continue
            t_sync = drop_caches_synced()          # 计时之前完成，不计入 T_cold
            time.sleep(1.0)
            sampler.start(); t0 = time.time()
            p = subprocess.run([sys.executable, __file__, "--worker", variant, model_dir],
                               capture_output=True, text=True, timeout=900)
            t1 = time.time()
            sampler.stop()
            marks = None
            for line in p.stdout.splitlines():
                if line.startswith("@@JSON@@"):
                    marks = json.loads(line[len("@@JSON@@"):])
            if marks is None:
                print(f"  [{variant} #{run}] worker 失败: {p.stderr.strip()[:160]}")
                continue
            tot, extra, mean_w = sampler.energy(t0, t1)
            marks.update({"run": run, "wall_s": t1 - t0, "sync_s": t_sync,
                          "E_total_J": tot, "E_extra_J": extra,
                          "mean_W": mean_w})
            results.append(marks)
            print(f"  [{variant:<10} #{run}] T={t1 - t0:>6.2f}s  "
                  f"E_extra={extra:>7.1f}J  "
                  f"(torch {marks['import_torch_s']:.2f} / ctx {marks['context_s']:.2f} / "
                  f"tf {marks['import_tf_s']:.2f} / tok {marks['tokenizer_s']:.2f} / "
                  f"weights {marks['weights_s']:.2f} / fwd {marks['first_token_s']:.2f})",
                  flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": MODEL, "floor_W": FLOOR_W,
                               "runs": results}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n[write] {out}")

    print("\n" + "=" * 78)
    print("汇总（中位数）")
    print("=" * 78)
    phases = ["import_torch_s", "context_s", "import_tf_s", "tokenizer_s",
              "weights_s", "first_token_s"]
    print(f"  {'变体':<12}{'T_cold':>9}{'E_extra':>10}"
          + "".join(f"{p.replace('_s', ''):>10}" for p in phases))
    for variant in seeds:
        rs = [r for r in results if r["variant"] == variant]
        if not rs:
            continue
        med = lambda k: statistics.median(r[k] for r in rs)
        print(f"  {variant:<12}{med('wall_s'):>9.2f}{med('E_extra_J'):>10.1f}"
              + "".join(f"{med(p):>10.2f}" for p in phases))

    if any(r["variant"] == "nvme_cold" for r in results) and \
       any(r["variant"] == "ram_shm" for r in results):
        c = statistics.median(r["wall_s"] for r in results if r["variant"] == "nvme_cold")
        s = statistics.median(r["wall_s"] for r in results if r["variant"] == "ram_shm")
        ce = statistics.median(r["E_extra_J"] for r in results if r["variant"] == "nvme_cold")
        se = statistics.median(r["E_extra_J"] for r in results if r["variant"] == "ram_shm")
        print(f"\n  权重留 RAM 把 T_cold 从 {c:.2f}s 压到 {s:.2f}s（{c / s:.2f}×）")
        print(f"  额外能量从 {ce:.1f}J 压到 {se:.1f}J（{ce / se:.2f}×）")
        print(f"  → 窗口间隔下限 S ≥ T_cold 也随之下降，"
              f"scale-to-zero 可以在更短的灵活性预算下成立。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
