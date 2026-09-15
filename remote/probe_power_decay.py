#!/usr/bin/env python3
"""卡在重负载之后的功率衰变曲线：`--floor-decay-s` 该设多少？

为什么必须先测这个
------------------
2026-09 的事故是：两个 harness 在卡刚跑完 ~300 W 负载之后**立刻**开窗取中位，
把热卡的功率当成了地板（E4 读 50.1 W、E1 读 62.3 W，真实约 46 W）。
修法是在进程退出后先"衰变"一段时间再取窗口——但**衰变多久才够**是个物理量，
不能拍：本脚本直接测出来。

测什么
------
  1. 起一个子进程做一段重负载（默认 30 s 满批生成），父进程 100 ms 采样；
  2. 子进程退出后**继续采样** `--tail-s` 秒（默认 240 s）；
  3. 按 10 s 分桶打中位，报出"首个落入终值 ±tol 的桶"⇒ 这就是所需衰变时间；
  4. 写 JSON（含 10 s 桶表、终值、以及各自定义阈值下的建议 --floor-decay-s）。

用法
----
    python scripts/remote_run.py remote/probe_power_decay.py /root/autodl-tmp/lever_audit \\
        -- --model /root/autodl-tmp/models/Qwen2.5-7B-Instruct --load-s 30 --tail-s 240

只读：不写项目产物目录以外的任何东西，也不改动任何既有文件。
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

POWER_QUERY = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"]
MARK_READY = "@@PROBE_READY@@"


def _child_heavy(model: str, load_s: float, batch: int, new_tokens: int) -> int:
    """子进程：载模型 → 打满批 → 连续生成 load_s 秒 → 退出（触发上下文销毁）。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    mdl = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16,
                                               device_map="cuda:0").eval()
    prompt = ("Explain in detail why the sky appears blue, covering Rayleigh "
              "scattering and the wavelength dependence of the cross-section. ") * 4
    enc = tok([prompt] * batch, return_tensors="pt", padding=True).to("cuda:0")
    sys.stdout.write(f"{MARK_READY}\n")
    sys.stdout.flush()
    t0 = time.time()
    while time.time() - t0 < load_s:
        with torch.no_grad():
            mdl.generate(**enc, max_new_tokens=new_tokens, do_sample=False,
                         use_cache=True)
    del mdl
    torch.cuda.empty_cache()
    return 0


class Sampler(threading.Thread):
    def __init__(self, interval: float = 0.1):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(POWER_QUERY, capture_output=True, text=True,
                                     timeout=5).stdout.strip().splitlines()[0]
                self.samples.append((time.time(), float(out)))
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self) -> None:
        self._stop.set()


def _median_between(samples, t0: float, t1: float) -> float | None:
    vals = [w for t, w in samples if t0 <= t < t1]
    return statistics.median(vals) if vals else None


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
    ap.add_argument("--load-s", type=float, default=30.0, help="重负载持续秒数")
    ap.add_argument("--tail-s", type=float, default=240.0, help="退出后继续采样的秒数")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--bucket-s", type=float, default=10.0, help="分桶宽度")
    ap.add_argument("--tol-W", type=float, default=1.0,
                    help="落进终值 ±tol 即认为已衰变完")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/power_decay.json")
    args = ap.parse_args()

    print("=" * 78)
    print("功率衰变探针：重负载 → 进程退出 → 多久回到地板")
    print("=" * 78)
    print(f"  模型 {args.model}")
    print(f"  负载 {args.load_s:.0f}s（batch={args.batch}，{args.new_tokens} new tok）"
          f"；退出后采样 {args.tail_s:.0f}s，按 {args.bucket_s:.0f}s 分桶")

    pre = _median_between([(time.time(), w) for w in []] or [], 0, 0)  # 占位，避免 lint

    sampler = Sampler()
    sampler.start()
    # 先测"冷态基线"：跑负载之前静置 20 s
    time.sleep(20.0)
    t_load = time.time()
    cold = _median_between(sampler.samples, t_load - 15.0, t_load)
    print(f"\n[冷态] 负载前静置中位 {cold:.2f} W" if cold else "\n[冷态] 无样本")

    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                              "--child", "--model", args.model,
                              "--load-s", str(args.load_s), "--batch", str(args.batch),
                              "--new-tokens", str(args.new_tokens)],
                             stdout=subprocess.PIPE, text=True)
    ready = False
    while True:
        line = child.stdout.readline() if child.stdout else ""
        if not line:
            break
        if line.startswith(MARK_READY):
            ready = True
            break
    if not ready:
        child.kill()
        sampler.stop()
        print("[fatal] 子进程未就绪（模型加载失败？）")
        return 3
    t_load_start = time.time()
    print(f"[负载] 子进程开始重负载（就绪用 {t_load_start - t_load:.1f} s）")
    child.wait()
    t_exit = time.time()
    print(f"[退出] 子进程已退出（负载持续 {t_exit - t_load_start:.1f} s），开始采样衰变")

    while time.time() < t_exit + args.tail_s:
        time.sleep(0.2)
    sampler.stop()

    load_med = _median_between(sampler.samples, t_load_start + 5.0, t_exit)
    print(f"\n[负载] 负载段中位 {load_med:.2f} W" if load_med else "\n[负载] 无样本")

    # 终值：最后 20% 的尾部中位
    tail_from = t_exit + args.tail_s * 0.8
    final = _median_between(sampler.samples, tail_from, t_exit + args.tail_s)
    print(f"[终值] 最后 {args.tail_s * 0.2:.0f}s 中位 {final:.2f} W"
          if final else "[终值] 无样本")

    rows = []
    n_buckets = int(args.tail_s / args.bucket_s)
    first_ok = None
    for i in range(n_buckets):
        t0 = t_exit + i * args.bucket_s
        t1 = t0 + args.bucket_s
        med = _median_between(sampler.samples, t0, t1)
        ok = (med is not None and final is not None
              and abs(med - final) <= args.tol_W)
        if ok and first_ok is None:
            first_ok = i * args.bucket_s
        rows.append({"t_after_exit_s": round(i * args.bucket_s, 1),
                     "median_W": med, "within_tol": ok})
    print(f"\n{'t(s)':>6}{'中位 W':>10}{'±tol':>8}")
    for r in rows:
        mark = "  <= 进入容差" if r["within_tol"] else ""
        print(f"{r['t_after_exit_s']:>6.0f}"
              f"{(r['median_W'] if r['median_W'] is not None else float('nan')):>10.2f}"
              f"{('yes' if r['within_tol'] else 'no'):>8}{mark}")

    print("\n" + "=" * 78)
    if first_ok is None:
        print(f"[结论] 在 {args.tail_s:.0f}s 内未进入 ±{args.tol_W} W 容差 ⇒ "
              f"--floor-decay-s 至少要大于 {args.tail_s:.0f}，请加大 --tail-s 重测")
    else:
        print(f"[结论] 进入 ±{args.tol_W} W 容差需要 **{first_ok:.0f} s**；"
              f"建议 --floor-decay-s ≥ {max(first_ok * 1.5, 30):.0f} s（留 50% 余量）")
    if cold and final:
        print(f"       冷态 {cold:.2f} W vs 退出后终值 {final:.2f} W"
              f"（差 {final - cold:+.2f} W）")

    out = Path(args.out)
    out.write_text(json.dumps({
        "kind": "power_decay_probe", "model": args.model,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "load_s": args.load_s, "tail_s": args.tail_s, "bucket_s": args.bucket_s,
        "tol_W": args.tol_W, "batch": args.batch, "new_tokens": args.new_tokens,
        "cold_W": cold, "load_W": load_med, "final_W": final,
        "time_to_within_tol_s": first_ok, "buckets": rows,
        "recommended_floor_decay_s": (None if first_ok is None
                                      else max(first_ok * 1.5, 30)),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[write] {out}")
    return 0


if __name__ == "__main__":
    if "--child" in sys.argv:
        i = sys.argv.index("--child")
        argv = sys.argv[i + 1:]
        a = argparse.ArgumentParser()
        a.add_argument("--model", required=True)
        a.add_argument("--load-s", type=float, default=30.0)
        a.add_argument("--batch", type=int, default=64)
        a.add_argument("--new-tokens", type=int, default=128)
        ns = a.parse_args(argv)
        raise SystemExit(_child_heavy(ns.model, ns.load_s, ns.batch, ns.new_tokens))
    raise SystemExit(main())
