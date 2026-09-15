#!/usr/bin/env python3
"""采样频率敏感性：10 / 50 / 100 / 500 ms 会不会改变能耗读数？

为什么必须做
------------
`nvidia-smi` 的 `power.draw` 是**瞬时读数**，把它按时间平均当作功率、
再乘时间当能量，本身就带一个采样频率偏差（瞬时值在负载上升沿/下降沿附近
既可能偏高也可能偏低）。本仓库全部能耗数字都建立在 **100 ms** 采样上
（`tests/test_collection.py::test_sampling_contract_is_100ms` 守卫这个契约），
所以"换一个采样率会不会改变结论"是一个必须回答、而且很便宜就能回答的问题。

设计（关键是**同一负载、不同采样率**，而不是同时开多个采样器抢驱动）
--------------------------------------------------------------
  对每个采样率 r ∈ {10, 50, 100, 500} ms：
    1. 起一个子进程做**固定工作量**的负载（同样的 batch、同样的连续生成秒数）；
    2. 父进程只用 r 采样；
    3. 算三个量：负载段均值功率、梯形积分能量、以及每 token 能量；
  最后报出各率相对最细率(10 ms)的偏差。

同一负载重复 `--repeats` 次，给出每率的噪声底，避免把噪声当成频率效应。

用法
----
    python scripts/remote_run.py remote/probe_sampling_rate.py /root/autodl-tmp/lever_audit \\
        -- --model /root/autodl-tmp/models/Qwen2.5-7B-Instruct --load-s 60 --repeats 3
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
MARK_READY = "@@SR_READY@@"
MARK_DONE = "@@SR_DONE@@"


def _child_fixed_load(model: str, load_s: float, batch: int, new_tokens: int) -> int:
    """固定工作量：同样的 batch、同样连续生成 load_s 秒。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    mdl = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16,
                                               device_map="cuda:0").eval()
    prompt = ("Explain in detail why the sky appears blue, covering Rayleigh "
              "scattering and the wavelength dependence of the cross-section. ") * 4
    enc = tok([prompt] * batch, return_tensors="pt", padding=True).to("cuda:0")
    with torch.no_grad():                       # 预热，扔掉首次开销
        mdl.generate(**enc, max_new_tokens=8, do_sample=False)
    sys.stdout.write(f"{MARK_READY}\n")
    sys.stdout.flush()
    tokens = 0
    t0 = time.time()
    while time.time() - t0 < load_s:
        with torch.no_grad():
            out = mdl.generate(**enc, max_new_tokens=new_tokens, do_sample=False,
                               use_cache=True)
        tokens += int(out.shape[0]) * (int(out.shape[1]) - int(enc["input_ids"].shape[1]))
    el = time.time() - t0
    sys.stdout.write(f"{MARK_DONE} {tokens} {el:.3f}\n")
    sys.stdout.flush()
    return 0


class RateSampler(threading.Thread):
    def __init__(self, interval_s: float):
        super().__init__(daemon=True)
        self.interval = interval_s
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self.calls = 0
        self.errors = 0

    def run(self) -> None:
        while not self._stop.is_set():
            t = time.time()
            try:
                out = subprocess.run(POWER_QUERY, capture_output=True, text=True,
                                     timeout=5).stdout.strip().splitlines()[0]
                self.samples.append((time.time(), float(out)))
                self.calls += 1
            except Exception:
                self.errors += 1
            time.sleep(max(0.0, self.interval - (time.time() - t)))

    def stop(self) -> None:
        self._stop.set()


def _stats(samples, t0: float, t1: float, margin: float = 0.5) -> dict:
    """负载段：均值功率 + 梯形积分能量。"""
    win = [(t, w) for (t, w) in samples if t0 + margin <= t <= t1 - margin]
    if len(win) < 3:
        return {"n": len(win), "mean_W": None, "energy_J": None, "achieved_ms": None}
    vals = [w for _t, w in win]
    e = 0.0
    for (ta, pa), (tb, pb) in zip(win, win[1:]):
        e += 0.5 * (pa + pb) * (tb - ta)
    # ⚠️ 这里必须用**解包出来的** ta，不能写成 `tb - ta` 而让 ta 指向上一个 for 循环
    # 泄漏出来的那个变量（Python 的循环变量会泄漏到外层作用域）。此前写成
    # `for (_ta, _pa), (tb, _pb) ... tb - ta` ⇒ ta 是最外层循环的残留值（≈0.98），
    # 于是"实测间隔"报成 −30 s 这种负数。负数本身自证有错——
    # 这也是为什么这个字段值得打出来，而不是只存个 n。
    dt = [tb - ta for (ta, _pa), (tb, _pb) in zip(win, win[1:])]
    return {"n": len(win), "mean_W": statistics.fmean(vals), "energy_J": e,
            "achieved_ms": statistics.median(dt) * 1000.0 if dt else None,
            "min_W": min(vals), "max_W": max(vals)}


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
    ap.add_argument("--rates-ms", default="10,50,100,500")
    ap.add_argument("--load-s", type=float, default=60.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--settle-s", type=float, default=60.0,
                    help="每轮之间等卡衰变（见 remote/probe_power_decay.py：约需 50 s）")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/sampling_rate.json")
    args = ap.parse_args()

    rates = [float(x) / 1000.0 for x in args.rates_ms.split(",")]
    print("=" * 80)
    print("采样频率敏感性：同一固定负载、不同 nvidia-smi 采样率")
    print("=" * 80)
    print(f"  模型 {args.model}")
    print(f"  负载 {args.load_s:.0f}s × batch={args.batch} × {args.new_tokens} new tok")
    print(f"  采样率 {args.rates_ms} ms，每率重复 {args.repeats} 次，轮间衰变 {args.settle_s:.0f}s")

    results: list[dict] = []
    for rep in range(args.repeats):
        for r in rates:
            sampler = RateSampler(r)
            sampler.start()
            t_start = time.time()
            child = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--child",
                 "--model", args.model, "--load-s", str(args.load_s),
                 "--batch", str(args.batch), "--new-tokens", str(args.new_tokens)],
                stdout=subprocess.PIPE, text=True)
            ready = False
            tokens = 0
            while True:
                line = child.stdout.readline() if child.stdout else ""
                if not line:
                    break
                if line.startswith(MARK_READY):
                    ready = True
                    t_load0 = time.time()
                    break
            if not ready:
                child.kill()
                sampler.stop()
                print("[fatal] 子进程未就绪")
                return 3
            while True:
                line = child.stdout.readline() if child.stdout else ""
                if not line:
                    break
                if line.startswith(MARK_DONE):
                    tokens = int(line[len(MARK_DONE):].split()[0])
                    break
            child.wait()
            t_load1 = time.time()
            sampler.stop()
            st = _stats(sampler.samples, t_load0, t_load1)
            st.update({"rate_ms": r * 1000.0, "rep": rep, "tokens": tokens,
                       "load_s": t_load1 - t_load0,
                       "J_per_token": (st["energy_J"] / tokens) if st["energy_J"] and tokens
                       else None})
            results.append(st)
            print(f"  rep{rep} rate={r * 1000:>5.0f} ms  n={st['n']:>4}  "
                  f"实测间隔={st['achieved_ms']:>6.1f} ms  "
                  f"均值={st['mean_W']:>7.2f} W  积分={st['energy_J']:>9.1f} J  "
                  f"J/tok={st['J_per_token']:.4f}", flush=True)
            if args.settle_s > 0:
                time.sleep(args.settle_s)

    print("\n" + "=" * 80)
    print("按采样率汇总（每率的重复给噪声底）")
    print("=" * 80)
    print(f"  {'rate(ms)':>9}{'n_rep':>7}{'均值 W':>10}{'sd W':>8}"
          f"{'J/tok':>10}{'sd':>8}{'相对 10ms':>12}")
    base = None
    summary = []
    for r in rates:
        sub = [x for x in results if abs(x["rate_ms"] - r * 1000) < 1e-9
               and x["J_per_token"] is not None]
        if not sub:
            continue
        jt = [x["J_per_token"] for x in sub]
        mw = [x["mean_W"] for x in sub]
        entry = {"rate_ms": r * 1000, "n_rep": len(sub),
                 "mean_J_per_token": statistics.fmean(jt),
                 "sd_J_per_token": statistics.stdev(jt) if len(jt) > 1 else None,
                 "mean_W": statistics.fmean(mw)}
        if base is None:
            base = entry["mean_J_per_token"]
        entry["rel_to_finest"] = (entry["mean_J_per_token"] / base - 1) if base else None
        summary.append(entry)
        print(f"  {r * 1000:>9.0f}{len(sub):>7}{statistics.fmean(mw):>10.2f}"
              f"{(statistics.stdev(mw) if len(mw) > 1 else float('nan')):>8.3f}"
              f"{entry['mean_J_per_token']:>10.4f}"
              f"{(entry['sd_J_per_token'] if entry['sd_J_per_token'] else float('nan')):>8.4f}"
              f"{entry['rel_to_finest']:>12.2%}")

    spread = (max(s["rel_to_finest"] for s in summary) -
              min(s["rel_to_finest"] for s in summary)) if summary else None
    print(f"\n  最粗与最细采样率之间：J/token 相差 {spread:.2%}" if spread is not None else "")
    if spread is not None and abs(spread) < 0.02:
        print("  ⇒ 采样率在 10–500 ms 内**不是**一个显著偏差源；100 ms 契约站得住。")
    else:
        print("  ⇒ 采样率造成可分辨差异：必须锁定采样率，并在方法学一节写明。")

    out = Path(args.out)
    out.write_text(json.dumps({
        "kind": "sampling_rate_sensitivity",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model, "load_s": args.load_s, "batch": args.batch,
        "new_tokens": args.new_tokens, "repeats": args.repeats,
        "rates_ms": [r * 1000 for r in rates], "rows": results,
        "summary": summary, "spread_rel": spread,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[write] {out}")
    return 0


if __name__ == "__main__":
    if "--child" in sys.argv:
        i = sys.argv.index("--child")
        a = argparse.ArgumentParser()
        a.add_argument("--model", required=True)
        a.add_argument("--load-s", type=float, default=60.0)
        a.add_argument("--batch", type=int, default=16)
        a.add_argument("--new-tokens", type=int, default=128)
        ns = a.parse_args(sys.argv[i + 1:])
        raise SystemExit(_child_fixed_load(ns.model, ns.load_s, ns.batch, ns.new_tokens))
    raise SystemExit(main())
