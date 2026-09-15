#!/usr/bin/env python3
"""间隙功率轨迹探针（P3）：把两项分解在低负载上的残差**测成一条曲线**。

问题的来源
----------
E1（`remote/sweep_load_regime.py`）的实测产物里，两项分解

    E/N = P_idle/λ + Δe(B)        （Δe 取该点**实测**批大小下的值）

在 λ ≥ 64 上精确到 ≤ 0.07%，但低负载端系统地**偏低**：

    λ_real=2.86  (批=1, loaded_frac=0.056)  E/N 实测 28.62  vs 模型 26.75  →  −7.00%
    λ_real=12.16 (批=1, loaded_frac=0.237)  实测  8.858 vs 模型  8.476 →  −4.51%
    λ_real=72.3  (批=1.67, loaded_frac=0.845) 实测 2.715 vs 模型 2.696 →  −0.71%
    λ_real≥264   (loaded_frac=1.000)        偏差 ≤0.03%

`loaded_frac` 那一列已经把机理指出来了：**低 λ 下大部分时间落在 100 W 协议阈值以下**，
而模型把这部分时间**一律按服务态空闲 P_idle（69.11 W）记账**。若这些时间真的在 69.11 W，
模型就该精确；它偏低，说明这部分时间的**实际**功率高于 P_idle。

一个纯粹的代数事实（**不是发现**，是本探针的校验项）
----------------------------------------------------
设 E_sub、t_sub 为阈值以下那部分的实测能量与时长，则

    E/N_实测 − E/N_模型 ≡ (E_sub − P_idle·t_sub) / N_tokens

两边恒等。所以「残差有多大」不需要本探针——E1 的产物里已经有。
本探针要回答的是**这部分超额长什么样**，也就是它到底是不是一个物理对象：

  (a) 是**突发之后的功率衰变尾巴**吗？（那它应该：贴着每次 burst 结束上升、
      随间隙拉长而衰减、短间隙里更高）
  (b) 还是一个**平坦的口径偏置**（那它应该是集中在某个电平上的一个尖峰）？

`remote/probe_power_decay.py`（P1）已独立测到：负载后功率衰减到 ±1 W 需要 50 s，
且地板有 ~1.8 W 的热历史依赖。若 (a) 成立，本探针测出的时间常数应与 P1 一致——
两条独立实验线互相印证；若 (b) 成立，则两项分解需要用「间隙平均功率」而不是
P_idle，那是**模型要改**，不是数据要改。**由数据说话，不由脚本替读者选。**

测什么（每个负载点）
--------------------
1. 与 E1 负载点**同配置**的 Poisson 到达（请求粒度，间隔 ~ Exp(R/λ)，R=128 token/请求），
   常驻 worker（**持 CUDA 上下文**——低 λ 残差就是在持上下文的形态下测到的，
   换成一次性 worker 就换了题目）。
2. 逐次 burst 的 `(t_start, t_end, n_req, tokens)` 标记 + 100 ms 功率采样（含温度）。
3. 阈值以下的**功率分布**（对 P_idle 的相对电平直方图）——(a)/(b) 的判据。
4. **叠加历元分析**（superposed epoch）：把所有间隙按「burst 结束」对齐求平均，
   得到真实突发之后的衰减曲线 P(τ)，及其到 P_idle+1 W 的时间。
5. 间隙散点：间隙长度 vs 该间隙平均功率（短间隙应显著更高——(a) 的第二个判据）。

诚实边界
--------
- **只测 GPU**（`nvidia-smi` 整卡功率）。间隙期主机功耗未测（E2 的题目）。
- 只测 A800 单卡、`transformers` 静态批（非 continuous batching）、UK 轨迹无关
  （本探针不碰碳轨迹）。温度逐点记录，因为它是功率漂移的混淆变量。
- 阈值 100 W 是**协议阈值**（`EXPERIMENTS.md` 通用协议 1），不是物理常数；
  产物里同时给出 P_idle+1/+2/+5 W 三档下切分的敏感性，读者可自行复核。
- 产物里**没有结论**，只有实测轨迹与由它导出的描述量。

用法
----
    python remote/probe_gap_power.py --dry-run           # 不做 GPU 工作、不写产物
    python scripts/remote_run.py remote/probe_gap_power.py /root/autodl-tmp/lever_audit \\
        -- --out /root/autodl-tmp/lever_audit/gap_power_a800.json
    python scripts/fetch_results.py gap_power_a800.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path

# ---------------------------------------------------------------------------
# 测量协议（阈值、路径、工作量参数）——**不是物理常量**。
# P_idle / P_floor / P_active / 吞吐全部现场实测，本脚本不写任何瓦数常量。
# ---------------------------------------------------------------------------

LOADED_SAMPLE_THR_W = 100.0     # 负载段判定阈值（EXPERIMENTS.md 通用协议 1）
MARGIN_S = 0.5                  # 负载段两端各裁 0.5 s（通用协议 1）
J_PER_KWH = 3.6e6               # 单位换算

DEFAULT_MODEL = "/root/autodl-tmp/models/Qwen2.5-7B-Instruct"
DEFAULT_OUT = "/root/autodl-tmp/lever_audit/gap_power.json"
# 与 E1 残差所在的三个工作点对齐（λ=4 是仓库工作点，λ=16/64 提供中/高负载对照）
DEFAULT_LAMBDAS = "4,16,64"
DEFAULT_TOKENS_PER_REQ = 128

PROMPT = ("Explain in detail why the sky appears blue, covering Rayleigh scattering, "
          "the wavelength dependence of scattering cross-sections, the role of the "
          "solar spectrum, and why sunsets appear red. Be thorough.")

WORKER_READY = "@@READY@@"
WORKER_DONE = "@@DONE@@"

POWER_QUERY = ["nvidia-smi", "--query-gpu=power.draw,memory.used,temperature.gpu",
               "--format=csv,noheader,nounits"]

# 直方图相对 P_idle 的电平边界（W）。判据：衰变尾巴 ⇒ 质量堆在低电平但有一条长尾；
# 平坦偏置 ⇒ 质量集中在中高电平的单个尖峰。
HIST_OFFSETS_W = (1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0)


def _isnum(x) -> bool:
    return isinstance(x, (int, float)) and x == x and not math.isinf(x)


# ===========================================================================
# 一、worker 侧（与 E1 同款：真实 GPU 工作全在子进程；父进程绝不建 CUDA 上下文）
# ===========================================================================

def _gpu_list() -> list[dict]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    res = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            res.append({"index": int(parts[0]), "name": parts[1],
                        "mem_total_MiB": (float(parts[2]) if len(parts) > 2
                                          and parts[2] not in ("", "[N/A]") else None)})
    return res


class Replica:
    def __init__(self, model: str, backend: str, max_new_tokens: int):
        self.backend = backend
        self.max_new_tokens = max_new_tokens
        if backend == "vllm":
            from vllm import LLM, SamplingParams            # noqa: PLC0415
            self.llm = LLM(model=model, dtype="bfloat16", trust_remote_code=True,
                           tensor_parallel_size=1)
            self.sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        else:
            import torch                                    # noqa: PLC0415
            from transformers import (AutoModelForCausalLM,  # noqa: PLC0415
                                      AutoTokenizer)
            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            self.m = AutoModelForCausalLM.from_pretrained(
                model, dtype=torch.bfloat16, device_map="cuda:0",
                trust_remote_code=True)
            self.m.eval()

    def generate(self, n_req: int) -> int:
        """静态批服务 n_req 个请求，返回 **实测** 生成 token 数（与 E1 同口径）。"""
        if n_req <= 0:
            return 0
        if self.backend == "vllm":
            outs = self.llm.generate([PROMPT] * n_req, self.sp)
            return sum(len(o.outputs[0].token_ids) for o in outs)
        enc = self.tok([PROMPT] * n_req, return_tensors="pt",
                       padding=True).to("cuda:0")
        n_in = int(enc["input_ids"].shape[1])
        with self.torch.no_grad():
            out = self.m.generate(**enc, max_new_tokens=self.max_new_tokens,
                                  do_sample=False,
                                  pad_token_id=self.tok.pad_token_id)
        got = int(out.shape[1]) - n_in
        self.torch.cuda.synchronize()
        del out, enc
        return n_req * max(got, 0)


def _worker_argv(args, n_req: int = 0) -> list[str]:
    return [sys.executable, str(Path(__file__).resolve()),
            "--worker", "--n-req", str(n_req), "--model", args.model,
            "--backend", args.backend, "--tokens-per-req", str(args.tokens_per_req)]


def _worker_main(args) -> int:
    r = Replica(args.model, args.backend, args.tokens_per_req)
    if args.n_req > 0:
        t0 = time.time()
        got = r.generate(args.n_req)
        sys.stdout.write(f"{WORKER_DONE}{got} {time.time() - t0:.3f}\n")
        sys.stdout.flush()
        return 0
    sys.stdout.write(f"{WORKER_READY}\n")
    sys.stdout.flush()
    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "QUIT":
            break
        if parts[0] == "GEN":
            t0 = time.time()
            got = r.generate(int(parts[1]))
            sys.stdout.write(f"{WORKER_DONE}{got} {time.time() - t0:.3f}\n")
            sys.stdout.flush()
    return 0


# ===========================================================================
# 二、父进程：采样器 + worker 客户端
# ===========================================================================

class Sampler:
    """100 ms `nvidia-smi` 采样（功率 + 显存 + 温度）。"""

    def __init__(self, interval: float = 0.1, gpu: int = 0):
        self.interval = interval
        self.gpu = gpu
        self.samples: list[tuple[float, float, float, float]] = []
        self._stop = threading.Event()
        self.errors = 0

    def _loop(self):
        q = POWER_QUERY
        if self.gpu != 0:
            q = ["nvidia-smi", "-i", str(self.gpu)] + POWER_QUERY[1:]
        while not self._stop.is_set():
            try:
                line = subprocess.run(q, capture_output=True, text=True,
                                      timeout=5).stdout.strip().splitlines()[0]
                parts = [x.strip() for x in line.split(",")]
                w, m = float(parts[0]), float(parts[1])
                temp = (float(parts[2])
                        if len(parts) > 2 and parts[2] not in ("", "N/A")
                        else float("nan"))
                self.samples.append((time.time(), w, m, temp))
            except Exception:
                self.errors += 1          # 不静默：样本不足会在结束时响亮失败
            time.sleep(self.interval)

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()


class PersistentWorker:
    """常驻 worker 客户端（持 CUDA 上下文——这是低 λ 残差所在的形态）。"""

    def __init__(self, argv: list[str]):
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)
        line = self.proc.stdout.readline()
        if not line.startswith(WORKER_READY):
            raise SystemExit(f"worker 未能就绪（stdout={line!r}）；"
                             f"检查 --model 路径与后端依赖")

    def gen(self, n_req: int) -> tuple[int, float]:
        self.proc.stdin.write(f"GEN {n_req}\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line.startswith(WORKER_DONE):
            raise SystemExit(f"worker 返回异常：{line!r}（进程可能已崩）")
        # 协议行是 `@@DONE@@<tokens> <elapsed>`——**标签与数字之间没有空格**，
        # 所以必须按前缀切片再分段（E1 在这里抛过「expected 3, got 2」）。
        payload = line[len(WORKER_DONE):].split()
        if len(payload) != 2:
            raise SystemExit(f"worker 结果行格式异常：{line!r}（期望 2 个数）")
        return int(payload[0]), float(payload[1])

    def quit(self) -> None:
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=60)
        except Exception:
            self.proc.kill()


# ===========================================================================
# 三、账目与轨迹分析
# ===========================================================================

def _window(samples, t0: float, t1: float):
    """裁剪后的样本（两端各裁 MARGIN_S）。"""
    lo, hi = t0 + MARGIN_S, t1 - MARGIN_S
    return [(t, w) for (t, w, *_rest) in samples if lo <= t <= hi]


def _temps(samples, t0: float, t1: float) -> list[float]:
    lo, hi = t0 + MARGIN_S, t1 - MARGIN_S
    return [c for (t, _w, _m, c) in samples if lo <= t <= hi and c == c]


def idle_window(sampler: Sampler, seconds: float) -> dict:
    """静置一段并统计：整段取**中位**（通用协议 1），同时记均值与 min 便于审计。

    ⚠️ 还要记**显存占用**与 **SM 时钟**：它们让「这是一次真正的无上下文地板读数」**自证**。
    事故来源：P4 的 `p_floor_after_W` 读成 68–73 W（远高于同会话冷地板 46–48 W），
    而 P5 用同一条路径测出地板 30 s 内回到 51 W、420 s 回到 48.6 W，并逐点记着
    `memory.used = 0 MiB` 与 SM 1410→210 MHz —— 直接证据表明 P5 那次确实是**无进程**状态。
    ⇒ 没有这两个字段，「地板」到底是不是地板只能靠猜（而本仓库已经猜错两次）。
    """
    t0 = time.time()
    time.sleep(seconds)
    t1 = time.time()
    vals = [w for _t, w in _window(sampler.samples, t0, t1)]
    mems = [m for (_t, _w, m, *_r) in sampler.samples if t0 <= _t <= t1 and _isnum(m)]
    mem_med = statistics.median(mems) if mems else None
    clocks = _smi_row("clocks.sm")
    base = {"seconds": seconds, "t0": t0, "t1": t1,
            "mem_used_MiB_median": mem_med,
            # 显存占着 >1 GiB ⇒ 模型没走，这个「地板」不是地板
            "model_resident": (mem_med > 1024.0) if mem_med is not None else None,
            "clocks_sm": (clocks or {}).get("clocks.sm")}
    if not vals:
        return {**base, "n": 0, "median_W": float("nan"), "mean_W": float("nan"),
                "min_W": float("nan"), "max_W": float("nan")}
    return {**base, "n": len(vals), "median_W": statistics.median(vals),
            "mean_W": statistics.fmean(vals), "min_W": min(vals),
            "max_W": max(vals)}


def load_ledger(samples, t0: float, t1: float, p_idle_W: float, tokens: int) -> dict:
    """负载段账目：与 E1 的 `phase_ledger` **同口径**（中点积分、100 W 阈值、两端各裁 0.5 s）。

    多记三样 E1 没有的：阈值以下那部分的**实际平均功率**、**相对 P_idle 的电平直方图**、
    以及三档电平时长的敏感性（P_idle+1/+2/+5 W）。
    """
    win = _window(samples, t0, t1)
    out: dict = {"n_samples": len(win), "valid": False}
    if len(win) < 3:
        return out
    e_total = e_loaded = e_sub = 0.0
    active_s = sub_s = 0.0
    for (ta, pa), (tb, pb) in zip(win, win[1:]):
        dt = tb - ta
        if dt <= 0:
            continue
        p_mid = 0.5 * (pa + pb)
        e_total += p_mid * dt
        if p_mid >= LOADED_SAMPLE_THR_W:
            e_loaded += p_mid * dt
            active_s += dt
        else:
            e_sub += p_mid * dt
            sub_s += dt
    loaded = [w for _t, w in win if w >= LOADED_SAMPLE_THR_W]
    below = [w for _t, w in win if w < LOADED_SAMPLE_THR_W]
    elapsed = win[-1][0] - win[0][0]
    tokens_real = int(tokens)
    e_per_tok = e_total / tokens_real if tokens_real else float("nan")
    p_active = statistics.fmean(loaded) if loaded else float("nan")
    thr_active = tokens_real / active_s if active_s > 0 else float("nan")
    delta_e = ((p_active - p_idle_W) / thr_active
               if active_s > 0 and _isnum(p_active) else float("nan"))
    thr_mean = tokens_real / elapsed if elapsed > 0 else float("nan")
    idle_term = p_idle_W / thr_mean if _isnum(thr_mean) and thr_mean > 0 \
        else float("nan")
    e_model = (p_idle_W * sub_s + (p_active * active_s if _isnum(p_active) else 0.0))
    # 残差的**独立**算法：E/N_实测 − E/N_模型 ≡ (E_sub − P_idle·t_sub)/N（恒等式）
    excess_J = e_sub - p_idle_W * sub_s
    p_sub_mean = e_sub / sub_s if sub_s > 0 else float("nan")
    out.update({
        "valid": True,
        "elapsed_s": elapsed,
        "loaded_frac": len(loaded) / len(win),
        "p_active_W": p_active,
        "active_s": active_s,
        "sub_s": sub_s,
        "tok_per_s": thr_mean,
        "tok_per_s_active": thr_active,
        "e_total_J": e_total,
        "e_loaded_J": e_loaded,
        "e_sub_J": e_sub,
        "E_per_tok_measured": e_per_tok,
        "delta_e_J_per_tok": delta_e,
        "idle_J_per_tok": idle_term,
        "E_per_tok_model": idle_term + delta_e,
        "model_err": ((e_per_tok / (idle_term + delta_e) - 1.0)
                      if _isnum(idle_term) and _isnum(delta_e)
                      and (idle_term + delta_e) > 0 else float("nan")),
        # —— 本探针新增的四样 ——
        "p_sub_mean_W": p_sub_mean,               # 阈值以下那部分的实际平均功率
        "p_sub_excess_W": (p_sub_mean - p_idle_W if _isnum(p_sub_mean) else None),
        "excess_J": excess_J,                     # 阈值以下的超额能量（相对 P_idle）
        "excess_J_per_tok": excess_J / tokens_real if tokens_real else float("nan"),
        "e_model_J": e_model,
    })
    # 电平直方图：阈值以下的时间在各电平区间里的占比（判「衰变尾巴」还是「平坦偏置」）
    if below:
        edges = [p_idle_W + o for o in HIST_OFFSETS_W]
        bins = [{"lo_W": p_idle_W, "hi_W": edges[0], "frac": 0.0}]
        bins += [{"lo_W": edges[i], "hi_W": edges[i + 1], "frac": 0.0}
                 for i in range(len(edges) - 1)]
        bins.append({"lo_W": edges[-1], "hi_W": LOADED_SAMPLE_THR_W, "frac": 0.0})
        for w in below:
            for b in bins:
                if b["lo_W"] <= w < b["hi_W"]:
                    b["frac"] += 1.0 / len(below)
                    break
        out["sub_level_hist"] = bins
        out["p_sub_median_W"] = statistics.median(below)
        out["p_sub_p90_W"] = (sorted(below)[min(len(below) - 1,
                                                 int(0.9 * len(below)))]
                              if len(below) > 1 else below[0])
    # 电平切分敏感性：把「P_idle + δ」当作切分电平时，超额能量如何变。
    # 这不是为了让数字好看——δ 变大时超额**必然**变小（超过 δ 的部分不被算进来），
    # 所以这里同时给 t_below_s：读者可以看到"少算的那部分时间去哪了"。
    sens = {}
    for d in (0.0, 1.0, 2.0, 5.0):
        e = s = 0.0
        for (ta, pa), (tb, pb) in zip(win, win[1:]):
            dt = tb - ta
            if dt <= 0:
                continue
            p_mid = 0.5 * (pa + pb)
            if p_mid < p_idle_W + d:
                e += (p_mid - p_idle_W) * dt
                s += dt
        sens[f"d{d:g}_W"] = {"excess_over_p_idle_J": e, "t_below_s": s}
    out["p_idle_level_sensitivity"] = sens
    return out


def superposed(samples, bursts: list[dict], t_end: float, bin_s: float,
               max_s: float, cond_b: int | None) -> dict:
    """叠加历元分析：以每次 burst **结束**为历元零点，平均 P(τ)。

    只统计「burst 结束 → 下一个 burst 开始（或负载结束）」这段**观测到**的间隙，
    因此每个历元只贡献它真正覆盖到的 τ。`cond_b` 限定前一个 burst 的请求数
    （判据：同大小的突发才有可比幅度）。
    """
    nbin = int(max_s / bin_s) + 1
    acc = [0.0] * nbin
    cnt = [0] * nbin
    used = 0
    for i, b in enumerate(bursts):
        if cond_b is not None and b["req"] != cond_b:
            continue
        nxt = bursts[i + 1]["t_start"] if i + 1 < len(bursts) else t_end
        used += 1
        for (t, w, *_rest) in samples:
            if t < b["t_end"] or t >= nxt:
                continue
            k = int((t - b["t_end"]) / bin_s)
            if k < nbin:
                acc[k] += w
                cnt[k] += 1
    return {"bin_s": bin_s, "n_epochs": used,
            "condition": (f"前一个 burst 服务 {cond_b} 个请求" if cond_b
                          else "全部 burst"),
            "tau_s": [round(i * bin_s, 3) for i in range(nbin)],
            "p_mean_W": [(acc[i] / cnt[i]) if cnt[i] else None
                         for i in range(nbin)],
            "n_in_bin": cnt}


def gap_scatter(samples, bursts: list[dict], t_end: float,
                p_idle_W: float) -> list[dict]:
    """每个间隙的 (长度, 平均功率, 超额能量)。短间隙应显著更高（衰变尾巴的判据）。"""
    rows = []
    for i, b in enumerate(bursts):
        nxt = bursts[i + 1]["t_start"] if i + 1 < len(bursts) else t_end
        vals = [w for (t, w, *_r) in samples if b["t_end"] <= t < nxt]
        if len(vals) < 3:
            continue
        m = statistics.fmean(vals)
        rows.append({"after_req": b["req"], "gap_s": nxt - b["t_end"],
                     "p_mean_W": m, "excess_W": m - p_idle_W, "n": len(vals)})
    return rows


def tau_descriptor(scatter: list[dict]) -> dict:
    """从「间隙长度 vs 间隙平均超额功率」估一个时间常数（**描述量，不是拟合**）。

    单指数尾巴（幅度 A、时间常数 τ）的间隙平均超额为

        excess_mean(T) = A·τ·(1 − e^(−T/τ)) / T

    它随 T 单调下降，且 τ→∞ 时趋于 A（与 T 无关）。两两间隙消掉 A：

        d1/d2 = (T2/T1) · (1 − e^(−T1/τ)) / (1 − e^(−T2/τ))     （取 T1 < T2）

    右端记作 G(τ)，在 (T1/T2, 1) 上随 τ 单调增。因此给定 (T1,d1)、(T2,d2) 可以
    二分求 τ——**但只在目标值落在 (T1/T2, 1) 内时才有解**；落在区间外说明数据
    与单指数不相容，这种对**如实计数**（`n_pairs_unsolvable`），不硬凑。

    ⚠️ 真实衰减是多时间尺度的（P1 实测：先快后慢，50 s 才进 ±1 W），
    所以这里报的是**量级描述**：中位 + 散度 + 不可解对数。不拿它当拟合结果用。
    """
    pts = [(r["gap_s"], r["excess_W"]) for r in scatter
           if r["gap_s"] > 0.5 and _isnum(r["excess_W"]) and r["excess_W"] > 0.2]
    if len(pts) < 2:
        return {"n_pairs": 0, "points": len(pts),
                "note": "间隙数不足，τ 描述量不给出（不编数字）"}

    def _g(t1: float, t2: float, tau: float) -> float:
        return (1.0 - math.exp(-t1 / tau)) / (1.0 - math.exp(-t2 / tau))

    taus: list[float] = []
    unsolvable = 0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            ta, da = pts[i]
            tb, db = pts[j]
            t1, d1, t2, d2 = (ta, da, tb, db) if ta < tb else (tb, db, ta, da)
            if abs(t2 / t1 - 1.0) < 0.05 or abs(d1 - d2) < 1e-9:
                unsolvable += 1
                continue
            target = (d1 / d2) * (t1 / t2)      # = G(τ) 应取的值
            if not (t1 / t2 < target < 1.0):
                unsolvable += 1
                continue
            lo, hi = 0.05, 1e6                  # G 随 τ 单调增
            for _ in range(200):
                mid = math.sqrt(lo * hi)        # 在 log 尺度上二分
                if _g(t1, t2, mid) < target:
                    lo = mid
                else:
                    hi = mid
            taus.append(math.sqrt(lo * hi))
    if not taus:
        return {"n_pairs": 0, "points": len(pts), "n_pairs_unsolvable": unsolvable,
                "note": "没有一对与单指数相容（数据是多时间尺度，见 P1）；"
                        "τ 描述量不给出"}
    taus.sort()
    return {"n_pairs": len(taus), "points": len(pts),
            "n_pairs_unsolvable": unsolvable,
            "tau_s_median": statistics.median(taus),
            "tau_s_min": taus[0], "tau_s_max": taus[-1],
            "note": "单指数**量级描述量**；真实衰减是多时间尺度的（P1），"
                    "不可解对数一并报出，不把它当拟合结果"}


# ===========================================================================
# 四、主流程
# ===========================================================================

def run_point(args, lam: float, worker: PersistentWorker, sampler: Sampler,
              p_idle_W: float) -> dict:
    """一个 λ 的间隙轨迹点：Poisson 到达 + 逐 burst 标记。"""
    rng = random.Random(args.seed + int(round(lam)))
    mean_gap = args.tokens_per_req / lam
    t0 = time.time()
    t_end = t0 + args.load_seconds
    next_arr = t0 + rng.expovariate(1.0 / mean_gap)
    pending = tokens = bursts_req = 0
    bursts: list[dict] = []
    print(f"\n[点] λ={lam:g} tok/s  到达间隔均值={mean_gap:.2f} s  "
          f"时长={args.load_seconds:.0f} s", flush=True)
    while True:
        now = time.time()
        if now >= t_end:
            break
        if now >= next_arr:
            n_new = 0
            while next_arr <= now and n_new < 200_000:
                n_new += 1
                next_arr += rng.expovariate(1.0 / mean_gap)
            pending += n_new
        if pending > 0:
            b = min(pending, args.max_batch)     # 与 E1 同上限：超出的留在队列里
            pending -= b
            tb0 = time.time()
            got, el = worker.gen(b)
            tb1 = time.time()
            tokens += got
            bursts_req += b
            bursts.append({"t_start": tb0, "t_end": tb1, "req": b,
                           "tokens": got, "worker_elapsed_s": el})
            print(f"      burst {len(bursts):>3}: {b:>3} req / {got:>6} tok  "
                  f"真实 {tb1 - tb0:>5.2f}s (worker {el:.2f}s)  "
                  f"间隙={tb0 - (bursts[-2]['t_end'] if len(bursts) > 1 else t0):>6.2f}s",
                  flush=True)
        else:
            time.sleep(min(mean_gap / 8.0, 0.05))
    t1 = time.time()
    led = load_ledger(sampler.samples, t0, t1, p_idle_W, tokens)
    tt = _temps(sampler.samples, t0, t1)
    if tt:
        led["temp_C_median"] = statistics.median(tt)
    lam_real = led.get("tok_per_s", float("nan"))
    gaps = [bursts[i + 1]["t_start"] - bursts[i]["t_end"]
            for i in range(len(bursts) - 1)]
    row = {"kind": "gap_point", "lam_target": lam, "lam_real": lam_real,
           "arrival_model": "poisson_request_granular",
           "tokens_per_req": args.tokens_per_req,
           "tokens_served": tokens, "bursts": len(bursts),
           "batch_mean": bursts_req / len(bursts) if bursts else None,
           "gap_mean_s": statistics.fmean(gaps) if gaps else None,
           "gap_min_s": min(gaps) if gaps else None,
           "gap_max_s": max(gaps) if gaps else None,
           "p_idle_W": p_idle_W, "seed": args.seed + int(round(lam)),
           "started_utc": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
           **led}
    print(f"      λ_real={lam_real:.2f}  loaded_frac={led.get('loaded_frac', float('nan')):.3f}"
          f"  P_sub={led.get('p_sub_mean_W', float('nan')):.2f} W"
          f"  (P_idle+{led.get('p_sub_excess_W') or float('nan'):.2f} W)"
          f"  E/N {led.get('E_per_tok_measured', float('nan')):.4f} vs 模型 "
          f"{led.get('E_per_tok_model', float('nan')):.4f}  "
          f"残差={led.get('excess_J_per_tok', float('nan')):+.4f} J/tok", flush=True)
    row["_bursts"] = bursts
    row["_t0"], row["_t1"] = t0, t1
    return row


def run_heavy(args, worker: PersistentWorker, sampler: Sampler,
              p_idle_W: float) -> dict:
    """重负载臂：满批背靠背打 N 秒（复刻 E1 里 λ=6651 那个点的热负载）。"""
    print(f"\n[重负载臂] 满批背靠背 {args.heavy_seconds:.0f} s"
          f"（批={args.max_batch} 请求），之后冷却 {args.hot_cooldown_s:.0f} s"
          f"（=E1 的点间冷却）", flush=True)
    tokens = calls = 0
    t0 = time.time()
    while time.time() - t0 < args.heavy_seconds:
        got, _el = worker.gen(args.max_batch)
        tokens += got
        calls += 1
    t1 = time.time()
    led = load_ledger(sampler.samples, t0, t1, p_idle_W, tokens)
    temps = _temps(sampler.samples, t0, t1)
    if temps:
        led["temp_C_median"] = statistics.median(temps)
    row = {"kind": "heavy", "calls": calls, "tokens_served": tokens, **led}
    print(f"       {led.get('tok_per_s', float('nan')):>8.1f} tok/s  "
          f"P_active {led.get('p_active_W', float('nan')):>7.2f} W  "
          f"温度 {led.get('temp_C_median', float('nan')):.1f} C", flush=True)
    return row


def run_thermal(args, worker: PersistentWorker, sampler: Sampler,
                p_idle_ref_W: float, p_idle_early_W: float) -> dict:
    """P4 判决实验：**同一个 λ=4 点**，冷卡一次、热卡一次。

    动机（P3 的结论指向这里）
    ------------------------
    P3 测到：突发结束后 ~1–2 s 功率就落到一个「准空闲电平」，而该电平**比会话开头测的
    P_idle 高**，高出多少随卡温单调（38 °C:+0.61 W / 41 °C:+2.25 W / 52 °C:+10.83 W）。
    两项式把那段时间一律按 P_idle 记账，于是低负载点的账目误差 =
    偏移 × 阈值以下时长 / token 数。

    E1 的 λ=4 点正好是**整轮最后一个**、紧跟最热的 λ=6651 之后（点间冷却仅 20 s），
    它的阈值以下平均功率 74.83 W 对应偏移 +5.72 W，而模型用的是会话**开头**的
    P_idle=69.11 W ⇒ 残差 +1.89 J/token，正好等于观测的 +1.873。E1 那一轮温度是 nan，
    所以无法自证。本实验就是把这件事**重放一遍并当場判定**：

      冷臂  静置后直接测 λ=4            → 期望偏移小、误差小
      热臂  紧接 180 s 重负载 + 20 s 冷却 → 期望偏移大、误差大（复刻 E1 的 7%）
      每个臂都用**两种 P_idle**各算一次模型：
        · P_idle_ref（会话开头测的，E1 的协议）
        · 该臂结束后的静置读数（同热状态，修好后的协议）
      若「热臂 + ref」≈7% 而「热臂 + 同状态」≈0.3%，则 7% 是**协议产物**，不是物理。
    """
    worker = PersistentWorker(_worker_argv(args))
    print("  [4] 冷臂/热臂共用同一进程（保证只有温度在变）", flush=True)
    time.sleep(args.worker_warmup_s)

    def _arm(tag: str) -> dict:
        row = run_point(args, args.arm_lambda, worker, sampler, p_idle_ref_W)
        state = idle_window(sampler, args.post_idle_seconds)
        row["post_idle_W"] = state["median_W"]
        row["post_idle_n"] = state["n"]
        row["arm"] = tag
        return row

    def _trace(bursts: list[dict], t0: float, t1: float, row: dict) -> None:
        """把轨迹落盘，否则事后无法区分「慢尾巴」与「热电平」。

        ⚠️ 第一版 thermal 只存了汇总账目，于是「热臂偏移大」既可能是
        (a) 重负载后 20 s 冷却不够、功率还在衰减（慢尾巴），也可能是
        (b) 卡整体变热、准空闲电平被抬高（热电平）。两者对论文的含义不同
        （前者是"等久一点"，后者是"P_idle 必须同状态测"），而汇总账目**分不开**。
        所以这里补齐：叠加历元曲线 + 间隙散点 + 逐样本轨迹。
        """
        row["superposed"] = superposed(sampler.samples, bursts, t1,
                                       args.superposed_bin_s,
                                       args.superposed_max_s,
                                       args.superposed_cond_req or None)
        sc = gap_scatter(sampler.samples, bursts, t1, p_idle_ref_W)
        row["gap_scatter"] = sc
        row["tau_descriptor"] = tau_descriptor(sc)
        row["trace"] = [[round(t - t0, 2), round(w, 2)]
                        for (t, w, *_rest) in sampler.samples if t0 <= t <= t1]

    cold = _arm("cold")
    print(f"      冷臂结束后的静置读数 {cold['post_idle_W']:.2f} W"
          f"（温度 {cold.get('temp_C_median', float('nan')):.1f} C）", flush=True)
    print(f"      静置 {args.settle_between_s:.0f} s", flush=True)
    time.sleep(args.settle_between_s)

    heavy = run_heavy(args, worker, sampler, p_idle_ref_W)
    time.sleep(args.hot_cooldown_s)

    hot = _arm("hot")
    print(f"      热臂结束后的静置读数 {hot['post_idle_W']:.2f} W"
          f"（温度 {hot.get('temp_C_median', float('nan')):.1f} C）", flush=True)

    worker.quit()
    print("\n  [5] worker 已退出", flush=True)
    time.sleep(args.floor_decay_s)
    after = idle_window(sampler, args.idle_seconds)

    # 每个臂用三种 P_idle 各算一次模型账目
    arms = {}
    for row in (cold, hot):
        bursts = row.pop("_bursts")
        t0, t1 = row.pop("_t0"), row.pop("_t1")
        _trace(bursts, t0, t1, row)
        variants = {}
        for tag, pidle in (("session_start", p_idle_ref_W),
                           ("early", p_idle_early_W),
                           ("same_state", row["post_idle_W"])):
            if not _isnum(pidle) or pidle <= 0:
                continue
            led = load_ledger(sampler.samples, t0, t1, pidle, row["tokens_served"])
            variants[tag] = {
                "p_idle_W": pidle,
                "E_per_tok_model": led.get("E_per_tok_model"),
                "model_err": led.get("model_err"),
                "excess_J_per_tok": led.get("excess_J_per_tok"),
                "p_sub_excess_W": led.get("p_sub_excess_W"),
                "E_per_tok_measured": led.get("E_per_tok_measured"),
                "idle_J_per_tok": led.get("idle_J_per_tok"),
                "delta_e_J_per_tok": led.get("delta_e_J_per_tok"),
            }
        row["model_variants"] = variants
        row["n_bursts"] = len(bursts)
        arms[row["arm"]] = row

    out = {
        "mode": "thermal",
        "purpose": ("同一个 λ=4 点，冷卡 vs 热卡（热卡复刻 E1 的协议：紧接重负载 + "
                    "20 s 冷却），判定 E1 的低 λ 残差是不是「用会话开头的 P_idle 去结"
                    "热状态下的账」造成的"),
        "model": args.model, "backend": args.backend, "gpu": _gpu_list(),
        "sampling_interval_s": args.sampling_interval,
        "loaded_sample_thr_W": LOADED_SAMPLE_THR_W, "margin_s": MARGIN_S,
        "p_floor_W": None, "p_floor_after_W": after["median_W"],
        "p_idle_ref_W": p_idle_ref_W, "p_idle_early_W": p_idle_early_W,
        "floor_after_probe": after,
        "arm_lambda": args.arm_lambda, "heavy_seconds": args.heavy_seconds,
        "hot_cooldown_s": args.hot_cooldown_s,
        "post_idle_seconds": args.post_idle_seconds,
        "settle_between_s": args.settle_between_s,
        "arms": arms, "heavy": heavy,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "note": ("每个臂都用三种 P_idle 各算一次模型；判据是「热臂+会话开头 P_idle」"
                 "复现 E1 的残差、而「热臂+同状态 P_idle」把它消掉"),
    }
    return out


def _smi_row(query: str) -> dict | None:
    """读一行 nvidia-smi 查询；读不到就返回 None（**不编**）。"""
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        line = out.strip().splitlines()[0]
        keys = [k.strip() for k in query.split(",")]
        vals = [v.strip() for v in line.split(",")]
        return dict(zip(keys, vals))
    except Exception:
        return None


def _compute_apps() -> list[str]:
    """当前占用 GPU 的进程（用来证明"地板"确实是无进程状态）。"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                              "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=5).stdout.strip()
    except Exception:
        return []
    return [ln for ln in out.splitlines() if ln.strip()]


def run_recovery(args, worker: PersistentWorker, sampler: Sampler,
                 p_floor_cold_W: float, p_idle_ref_W: float) -> dict:
    """P5：重负载之后，"地板"到底还回不回得去？

    动机（P4 顺带发现、两次独立复现）
    --------------------------------
    P4 两轮跑完，`p_floor_after_W` 分别是 **68.33 W 与 73.08 W**，而同一个会话开头测的冷地板
    是 **46.12 W** —— 差 +22…+27 W（+48%…+59%）。这远大于 P1 测到的「~1.8 W 热历史依赖」，
    因为 P1 的探针从一次**浅负载**（50.62 W）开始衰减，从来没把卡烧热过。

    这件事直接顶到论文的门控数字上：**33.7% 是拿冷地板（45.67/46.62 W）算出来的**。
    如果一台**持续服务**过的机器退出进程后只能回到 70 W，那么门控的真实收益会明显小于 33.7%。

    本模式要回答三件事（不给结论，只给曲线）：
      1. 重负载后、**进程还活着**的服务态空闲，多久回到会话开头的 P_idle？
      2. 进程退出后的地板，多久回到冷地板？**回得去吗？**
      3. 期间 SM/内存时钟与温度各是什么（用来区分「热」与「时钟状态」），
         并逐次记录 `--query-compute-apps` 以证明确实是**无进程**状态。
    """
    print(f"\n[P5] 重负载臂 {args.heavy_seconds:.0f} s（批={args.max_batch} 请求）", flush=True)
    tokens = calls = 0
    t0 = time.time()
    while time.time() - t0 < args.heavy_seconds:
        got, _el = worker.gen(args.max_batch)
        tokens += got
        calls += 1
    t1 = time.time()
    heavy = {"kind": "heavy", "calls": calls, "tokens_served": tokens,
             **load_ledger(sampler.samples, t0, t1, p_idle_ref_W, tokens)}
    print(f"      {_num_or_nan(heavy.get('tok_per_s')):.0f} tok/s  "
          f"P_active {_num_or_nan(heavy.get('p_active_W')):.2f} W  "
          f"温度 {_num_or_nan(heavy.get('temp_C_median')):.1f} C", flush=True)

    serving_track, floor_track = [], []
    gpu_q = "power.draw,temperature.gpu,clocks.sm,clocks.mem,memory.used"

    def _track(dst: list[dict], tag: str, seconds: float) -> None:
        print(f"      跟踪{tag} {seconds:.0f} s（每 {args.recovery_interval_s:g} s 一点）",
              flush=True)
        t_end = time.time() + seconds
        while time.time() < t_end:
            row = _smi_row(gpu_q) or {}
            dst.append({"t_rel_s": round(time.time() - t_end + seconds, 1),
                        "tag": tag, **row})
            time.sleep(args.recovery_interval_s)

    # ① 进程活着：服务态空闲的回落
    _track(serving_track, "serving(进程活着)", args.serving_recovery_s)
    # ② 进程退出：地板的回落
    worker.quit()
    print("      worker 已退出（CUDA 上下文销毁）", flush=True)
    apps_before = _compute_apps()
    _track(floor_track, "floor(进程已退出)", args.floor_recovery_s)
    apps_after = _compute_apps()

    def _summary(track: list[dict], tag: str) -> dict:
        ws = [_f(r.get("power.draw")) for r in track]
        ws = [w for w in ws if w == w]
        ts = [_f(r.get("temperature.gpu")) for r in track]
        ts = [t for t in ts if t == t]
        if not ws:
            return {"tag": tag, "n": 0}
        k = max(1, len(ws) // 4)
        return {"tag": tag, "n": len(ws),
                "first_quarter_mean_W": statistics.fmean(ws[:k]),
                "last_quarter_mean_W": statistics.fmean(ws[-k:]),
                "min_W": min(ws), "max_W": max(ws),
                "first_quarter_temp_C": (statistics.fmean(ts[:k]) if ts else None),
                "last_quarter_temp_C": (statistics.fmean(ts[-k:]) if ts else None),
                "clocks_sm_first": track[0].get("clocks.sm"),
                "clocks_sm_last": track[-1].get("clocks.sm"),
                "clocks_mem_first": track[0].get("clocks.mem"),
                "clocks_mem_last": track[-1].get("clocks.mem")}

    out = {
        "mode": "recovery",
        "purpose": ("重负载之后服务态空闲与无进程地板各自多久回落、是否回得到冷值；"
                    "并记录温度/时钟/占用进程以区分「热」与「时钟状态」"),
        "model": args.model, "backend": args.backend, "gpu": _gpu_list(),
        "p_floor_cold_W": p_floor_cold_W, "p_idle_ref_W": p_idle_ref_W,
        "heavy": heavy,
        "serving_recovery_s": args.serving_recovery_s,
        "floor_recovery_s": args.floor_recovery_s,
        "recovery_interval_s": args.recovery_interval_s,
        "serving_track": serving_track, "floor_track": floor_track,
        "serving_summary": _summary(serving_track, "serving"),
        "floor_summary": _summary(floor_track, "floor"),
        "compute_apps_during_cold_floor": [],
        "compute_apps_at_floor_start": apps_before,
        "compute_apps_at_floor_end": apps_after,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "note": ("地板若回不到冷值，则论文用冷地板算出的门控节省是被高估的"
                 "（只测 GPU 卡功率的边界依旧成立）"),
    }
    return out


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _num_or_nan(x) -> float:
    return x if _isnum(x) else float("nan")


def do_dry_run(args, lambdas: list[float]) -> int:
    if args.mode == "recovery":
        cost = (2 * args.floor_decay_s + 2 * args.idle_seconds + args.worker_warmup_s
                + args.serving_settle_s + args.heavy_seconds
                + args.serving_recovery_s + args.floor_recovery_s + 90)
        print("=" * 90)
        print("计划（P5 地板回落；--dry-run：不做任何 GPU 工作、不写产物）")
        print("=" * 90)
        print(f"  模型      {args.model}")
        print(f"  模块      可导入: "
              + ", ".join(f"{n}={'有' if find_spec(n) else '无'}"
                          for n in ("torch", "transformers", "vllm")))
        print(f"  GPU       {_gpu_list() or '查不到（dry-run 不影响）'}")
        print(f"  阶段      ①静置 {args.floor_decay_s:.0f}s→**冷地板**  ②worker 起→服务态空闲读数")
        print(f"            ③**重负载臂** {args.heavy_seconds:.0f}s（满批 {args.max_batch} 请求背靠背）")
        print(f"            ④跟踪**服务态空闲** {args.serving_recovery_s:.0f}s"
              f"（进程活着）")
        print(f"            ⑤worker 退出 → 跟踪**地板** {args.floor_recovery_s:.0f}s")
        print(f"  采样      每 {args.recovery_interval_s:g} s 记 power/温度/SM 时钟/显存时钟/显存占用")
        print(f"            另在跟踪前后各查一次 --query-compute-apps（证明是**无进程**状态）")
        print(f"  成本预估  ≈ {cost / 60:.0f} min（含模型加载 ~90 s）")
        print("\n  要回答：重负载后地板回不回得到冷值？回不到的话，"
              "论文用冷地板算的 33.7% 门控节省就是**被高估的**。")
        print("  只测 GPU；主机功耗未测（E2 的题目）。")
        return 0
    if args.mode == "thermal":
        cost = (2 * args.floor_decay_s + 3 * args.idle_seconds
                + args.worker_warmup_s + args.serving_settle_s
                + 2 * (args.load_seconds + args.post_idle_seconds)
                + args.settle_between_s + args.heavy_seconds
                + args.hot_cooldown_s + 90)
        print("=" * 90)
        print("计划（P4 冷/热臂判决实验；--dry-run：不做任何 GPU 工作、不写产物）")
        print("=" * 90)
        print(f"  模型      {args.model}")
        print(f"  模块      可导入: "
              + ", ".join(f"{n}={'有' if find_spec(n) else '无'}"
                          for n in ("torch", "transformers", "vllm")))
        print(f"  GPU       {_gpu_list() or '查不到（dry-run 不影响）'}")
        print(f"  被判定的点 λ={args.arm_lambda:g} tok/s，每臂 {args.load_seconds:.0f} s；"
              f"R={args.tokens_per_req} token/请求；单次 burst 上限 {args.max_batch} 请求")
        print(f"  阶段      ①静置 {args.floor_decay_s:.0f}s→地板  ②worker 起"
              f"→早读数（+{args.worker_warmup_s:.0f}s）→静置 {args.serving_settle_s:.0f}s"
              f"→**会话开头 P_idle**")
        print(f"            ③**冷臂** λ={args.arm_lambda:g}（{args.load_seconds:.0f}s）"
              f"→ 臂后静置读数 {args.post_idle_seconds:.0f}s")
        print(f"            ④静置 {args.settle_between_s:.0f}s → **重负载臂** "
              f"{args.heavy_seconds:.0f}s（满批背靠背）")
        print(f"            ⑤冷却 {args.hot_cooldown_s:.0f}s（**= E1 的点间冷却**）"
              f"→ **热臂** λ={args.arm_lambda:g}（{args.load_seconds:.0f}s）"
              f"→ 臂后静置读数")
        print(f"            ⑥worker 退出 → 静置 {args.floor_decay_s:.0f}s → 地板复测")
        print(f"  成本预估  ≈ {cost / 60:.0f} min（含模型加载 ~90 s）")
        print("\n  判据：热臂用「会话开头 P_idle」结账应复现 E1 的低 λ 残差（≈+7%）；"
              "换成同状态读数应把残差消到 ~0.3%。")
        print("  两个臂共用同一 worker 进程，只有温度在变；逐点记温度。")
        print("  只测 GPU；间隙期主机功耗未测（E2 的题目）。")
        return 0
    print("=" * 84)
    print("计划（--dry-run：不做任何 GPU 工作、不写产物）")
    print("=" * 84)
    print(f"  模型      {args.model}")
    print(f"  模块      可导入: "
          + ", ".join(f"{n}={'有' if find_spec(n) else '无'}"
                      for n in ("torch", "transformers", "vllm")))
    print(f"  GPU       {_gpu_list() or '查不到（dry-run 不影响）'}")
    print(f"  负载点    {', '.join(f'{x:g}' for x in lambdas)} tok/s；"
          f"每点 {args.load_seconds:.0f} s；R={args.tokens_per_req} token/请求；"
          f"单次 burst 上限 {args.max_batch} 请求（与 E1 同值）")
    print(f"  采样      {args.sampling_interval * 1000:.0f} ms；"
          f"阈值 {LOADED_SAMPLE_THR_W:.0f} W（协议阈值，两端各裁 {MARGIN_S} s）")
    print(f"  地板探针  跑前静置 {args.floor_decay_s:.0f} s 后测 {args.idle_seconds:.0f} s"
          f"（进程退出后复测；冷启动热历史会让地板偏高）")
    print(f"  服务态空闲 加载后 {args.worker_warmup_s:.0f} s 起早读数 → 静置 "
          f"{args.serving_settle_s:.0f} s → 晚读数（模型口径一律用晚读数）")
    print(f"  叠加历元  以 burst 结束为零点，bin={args.superposed_bin_s:g} s，"
          f"最长 {args.superposed_max_s:g} s")
    print(f"  轨迹      {args.out}")
    est = len(lambdas) * args.load_seconds + 2 * args.idle_seconds \
        + args.floor_decay_s + 90
    print(f"\n  成本预估 ≈ {est / 60:.0f} min（含模型加载 ~90 s）")
    print("  判据：(a) 衰变尾巴 ⇒ 阈值以下的电平直方图质量堆在低电平但带长尾，"
          "且**短间隙的间隙平均功率显著更高**、叠加历元曲线单调下降；")
    print("        (b) 平坦偏置 ⇒ 直方图是集中在中高电平的尖峰，与间隙长度无关。")
    print("  本探针只测 GPU；间隙期主机功耗未测（E2 的题目）。")
    return 0


def main() -> int:
    # Windows 控制台默认 GBK，`⇒`（U+21D2）之类不在 GBK 里，本地 --dry-run 会抛
    # UnicodeEncodeError。远端是 UTF-8 不受影响，但本地跑不动就等于没有 dry-run。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--n-req", type=int, default=0)
    ap.add_argument("--mode", default="gaps", choices=["gaps", "thermal", "recovery"],
                    help="gaps=P3 间隙轨迹；thermal=P4 冷/热臂判决；recovery=P5 地板回落")
    ap.add_argument("--serving-recovery-s", type=float, default=120.0,
                    help="recovery 模式：重负载后、进程活着时的跟踪时长")
    ap.add_argument("--floor-recovery-s", type=float, default=420.0,
                    help="recovery 模式：进程退出后的跟踪时长")
    ap.add_argument("--recovery-interval-s", type=float, default=5.0)
    ap.add_argument("--arm-lambda", type=float, default=4.0,
                    help="thermal 模式被判定的那个 λ（仓库工作点）")
    ap.add_argument("--heavy-seconds", type=float, default=180.0)
    ap.add_argument("--hot-cooldown-s", type=float, default=20.0,
                    help="重负载臂到热臂之间的冷却——默认 20 s，正是 E1 的点间冷却")
    ap.add_argument("--post-idle-seconds", type=float, default=20.0)
    ap.add_argument("--settle-between-s", type=float, default=45.0)
    ap.add_argument("--backend", default="transformers",
                    choices=["transformers", "vllm"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--lambdas", default=DEFAULT_LAMBDAS)
    ap.add_argument("--tokens-per-req", type=int, default=DEFAULT_TOKENS_PER_REQ)
    ap.add_argument("--max-batch", type=int, default=256,
                    help="单次 burst 的请求上限（与 E1 同值；超出的留在队列里）")
    ap.add_argument("--load-seconds", type=float, default=180.0)
    ap.add_argument("--idle-seconds", type=float, default=20.0)
    ap.add_argument("--floor-decay-s", type=float, default=90.0)
    ap.add_argument("--worker-warmup-s", type=float, default=10.0)
    ap.add_argument("--serving-settle-s", type=float, default=60.0,
                    help="服务态空闲晚读数之前的静置（清掉权重加载的功率尾巴）")
    ap.add_argument("--sampling-interval", type=float, default=0.1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--superposed-bin-s", type=float, default=1.0)
    ap.add_argument("--superposed-max-s", type=float, default=50.0)
    ap.add_argument("--superposed-cond-req", type=int, default=1,
                    help="叠加历元只统计「前一个 burst 服务 N 个请求」的间隙；0=全部")
    ap.add_argument("--pair-cooldown-s", type=float, default=20.0,
                    help="负载点之间的静置（让突发尾巴衰减掉，避免点间污染）")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.worker:
        return _worker_main(args)

    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    if args.dry_run:
        return do_dry_run(args, lambdas)

    modules = {n: find_spec(n) is not None for n in ("torch", "transformers", "vllm")}
    if args.backend == "vllm" and not modules["vllm"]:
        raise SystemExit("--backend vllm 但本机没有 vllm（不自动回退）")
    if args.backend == "transformers" and not modules["transformers"]:
        raise SystemExit("--backend transformers 但本机没有 transformers")

    sampler = Sampler(args.sampling_interval, args.gpu)
    sampler.start()
    _banner = {"gaps": "P3 间隙功率轨迹探针",
               "thermal": "P4 冷/热臂判决实验（同一个 λ 点，冷卡 vs 热卡）",
               "recovery": "P5 地板回落：重负载之后还回不回得去？"}[args.mode]
    print("=" * 84)
    print(_banner)
    print("=" * 84)
    print(f"  GPU: {_gpu_list()}")
    print(f"  跑前静置 {args.floor_decay_s:.0f} s（清掉上一轮的热历史）", flush=True)
    time.sleep(args.floor_decay_s)
    probe = idle_window(sampler, args.idle_seconds)
    p_floor_W = probe["median_W"]
    print(f"  [1] 地板（进程外）: {p_floor_W:.2f} W  (n={probe['n']}, "
          f"min={probe.get('min_W', float('nan')):.2f})", flush=True)
    if not _isnum(p_floor_W) or p_floor_W <= 0:
        raise SystemExit("地板探针失败（nvidia-smi 不可用？）")

    worker = PersistentWorker(_worker_argv(args))
    print(f"  [2] 常驻 worker 已就绪（持 CUDA 上下文——低 λ 残差所在的形态）", flush=True)
    # ⚠️ 服务态空闲**测两次**。权重加载本身会在卡上留下几十秒的功率尾巴
    # （P1 实测：负载后要 50 s 才进 ±1 W），若只静置十几秒就取基线，
    # 取到的是**尾巴上的值**而不是渐近值——本仓库在这个坑里栽过四次
    # （见 EXPERIMENTS.md「热历史当基线」事故记录）。早读数留着做对照，
    # 模型里用的 P_idle 一律取**晚读数**（已静置够久）。
    time.sleep(args.worker_warmup_s)
    serving_early = idle_window(sampler, args.idle_seconds)
    print(f"      服务态空闲（加载后 {args.worker_warmup_s:.0f}s 起测，**可能是尾巴上的值**）: "
          f"{serving_early['median_W']:.2f} W", flush=True)
    if args.serving_settle_s > 0:
        print(f"      静置 {args.serving_settle_s:.0f} s 让加载尾巴衰减掉", flush=True)
        time.sleep(args.serving_settle_s)
    serving = idle_window(sampler, args.idle_seconds)
    p_idle_W = serving["median_W"]
    print(f"      服务态空闲 P_idle（渐近，模型口径）: {p_idle_W:.2f} W  "
          f"(n={serving['n']})；早读数差 "
          f"{serving_early['median_W'] - p_idle_W:+.2f} W", flush=True)

    if args.mode == "thermal":
        doc = run_thermal(args, worker, sampler, p_idle_W,
                          serving_early["median_W"])
        doc["p_floor_W"] = p_floor_W
        doc["floor_probe"] = probe
        doc["serving_idle_probe"] = serving
        doc["serving_idle_early_probe"] = serving_early
        doc["serving_settle_s"] = args.serving_settle_s
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        print(f"\n[写出] {outp}")
        print("\n" + "=" * 100)
        print("P4 判决表：同一个 λ=4 点，冷卡 vs 热卡（热臂复刻 E1 协议）")
        print("=" * 100)
        print(f"  P_floor {p_floor_W:.2f} W；会话开头 P_idle {p_idle_W:.2f} W"
              f"（早读数 {serving_early['median_W']:.2f} W）")
        print(f"  重负载臂 {doc['heavy'].get('tok_per_s', float('nan')):.0f} tok/s，"
              f"温度 {doc['heavy'].get('temp_C_median', float('nan')):.1f} C")
        hdr = (f"  {'臂':>6}{'温度C':>8}{'阈值以下W':>11}{'偏移W':>9}"
               f"{'E/N实测':>10}"
               f"{'模型@会话开头':>14}{'误差':>9}"
               f"{'模型@同状态':>13}{'误差':>9}")
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for tag in ("cold", "hot"):
            a = doc["arms"].get(tag)
            if not a:
                continue
            v_ref = a["model_variants"].get("session_start", {})
            v_own = a["model_variants"].get("same_state", {})
            print(f"  {tag:>6}{a.get('temp_C_median', float('nan')):>8.1f}"
                  f"{a.get('p_sub_mean_W', float('nan')):>11.2f}"
                  f"{(a.get('p_sub_excess_W') or float('nan')):>9.2f}"
                  f"{a.get('E_per_tok_measured', float('nan')):>10.4f}"
                  f"{v_ref.get('E_per_tok_model', float('nan')):>14.4f}"
                  f"{100 * v_ref.get('model_err', float('nan')):>8.2f}%"
                  f"{v_own.get('E_per_tok_model', float('nan')):>13.4f}"
                  f"{100 * v_own.get('model_err', float('nan')):>8.2f}%")
        print("\n  判据：热臂在「会话开头 P_idle」下复现 E1 的残差（≈+7%），而换成本臂"
              "结束后的同状态读数就把残差消掉 ⇒ 那是**协议产物**，不是两项式的缺陷。")
        return 0

    if args.mode == "recovery":
        doc = run_recovery(args, worker, sampler, p_floor_W, p_idle_W)
        doc["floor_probe"] = probe
        doc["serving_idle_probe"] = serving
        doc["serving_idle_early_probe"] = serving_early
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        print(f"\n[写出] {outp}")
        print("\n" + "=" * 96)
        print("P5 地板回落：重负载之后还回不回得去？")
        print("=" * 96)
        # ⚠️ 这里的变量名必须是 main() 里真实存在的（`p_floor_W` / `p_idle_W`）。
        # 第一版写成了 `p_floor_cold_W` / `p_idle_ref_W` —— 那是 `run_recovery()` 的**形参名**，
        # 在 main() 里根本不存在 ⇒ 真机上抛 NameError（产物已写出、汇总打不出来）。
        # 这类「未定义名字」由 tests/test_undefined_names.py（ruff F821）静态守卫。
        print(f"  冷地板（会话开头，静置后）      {p_floor_W:.2f} W")
        print(f"  会话开头服务态空闲 P_idle       {p_idle_W:.2f} W")
        for tag, key in (("进程活着（服务态空闲）", "serving_summary"),
                         ("进程已退出（地板）", "floor_summary")):
            s = doc[key]
            if not s.get("n"):
                print(f"  {tag:<28}无数据")
                continue
            print(f"  {tag:<28}前 1/4 均值 {s['first_quarter_mean_W']:7.2f} W → "
                  f"后 1/4 均值 {s['last_quarter_mean_W']:7.2f} W "
                  f"（min {s['min_W']:.2f} / max {s['max_W']:.2f}，n={s['n']}）")
            print(f"  {'':<28}温度 {s['first_quarter_temp_C']:.1f} → "
                  f"{s['last_quarter_temp_C']:.1f} C；"
                  f"SM 时钟 {s['clocks_sm_first']} → {s['clocks_sm_last']}；"
                  f"显存时钟 {s['clocks_mem_first']} → {s['clocks_mem_last']}")
        print(f"\n  跟踪期内的占用进程（证明是**无进程**状态）："
              f"开始 {doc['compute_apps_at_floor_start'] or '空'} / "
              f"结束 {doc['compute_apps_at_floor_end'] or '空'}")
        f_last = doc["floor_summary"].get("last_quarter_mean_W")
        if f_last == f_last:
            print(f"  ⇒ 地板比冷值高 **{f_last - p_floor_W:+.2f} W**"
                  f"（{100 * (f_last / p_floor_W - 1):+.1f}%）"
                  + ("：**没回到冷值**——用冷地板算的门控节省是被高估的"
                     if f_last > p_floor_W * 1.15 else "：基本回到冷值"))
        return 0

    rows: list[dict] = []
    for i, lam in enumerate(lambdas):
        rows.append(run_point(args, lam, worker, sampler, p_idle_W))
        if i + 1 < len(lambdas):
            print(f"      点间静置 {args.pair_cooldown_s:.0f} s（让尾巴衰减）", flush=True)
            time.sleep(args.pair_cooldown_s)

    worker.quit()
    print("\n  [3] worker 已退出（CUDA 上下文销毁）", flush=True)
    time.sleep(args.floor_decay_s)
    after = idle_window(sampler, args.idle_seconds)
    print(f"      退出后地板: {after['median_W']:.2f} W  (n={after['n']})", flush=True)

    # ---- 叠加历元 + 间隙散点：逐点做，也做一次跨点合并 ----
    pooled_scatter: list[dict] = []
    for r in rows:
        bursts = r.pop("_bursts")
        t0, t1 = r.pop("_t0"), r.pop("_t1")
        r["superposed"] = superposed(sampler.samples, bursts, t1,
                                     args.superposed_bin_s, args.superposed_max_s,
                                     args.superposed_cond_req or None)
        sc = gap_scatter(sampler.samples, bursts, t1, p_idle_W)
        r["gap_scatter"] = sc
        r["tau_descriptor"] = tau_descriptor(sc)
        for s in sc:
            pooled_scatter.append({**s, "lam_target": r["lam_target"]})
        r["burst_summary"] = {
            "n": len(bursts),
            "req_hist": {str(k): sum(1 for b in bursts if b["req"] == k)
                         for k in sorted({b["req"] for b in bursts})},
            "mean_worker_elapsed_s": (statistics.fmean(
                [b["worker_elapsed_s"] for b in bursts]) if bursts else None),
        }
    pooled = tau_descriptor(pooled_scatter)

    doc = {
        "probe": "gap_power",
        "purpose": ("把两项分解 E/N = P_idle/λ + Δe 在低负载上的残差测成轨迹："
                    "判它是突发后的功率衰变尾巴，还是平坦的口径偏置"),
        "model": args.model, "backend": args.backend,
        "gpu": _gpu_list(), "sampling_interval_s": args.sampling_interval,
        "loaded_sample_thr_W": LOADED_SAMPLE_THR_W, "margin_s": MARGIN_S,
        "p_floor_W": p_floor_W, "p_floor_after_W": after["median_W"],
        "p_idle_W": p_idle_W,
        "floor_probe": probe, "serving_idle_probe": serving,
        "serving_idle_early_probe": serving_early,
        "serving_settle_s": args.serving_settle_s,
        "floor_after_probe": after,
        "token_per_req": args.tokens_per_req,
        "load_seconds": args.load_seconds,
        "seed": args.seed,
        "superposed_bin_s": args.superposed_bin_s,
        "superposed_max_s": args.superposed_max_s,
        "superposed_cond_req": args.superposed_cond_req,
        "points": rows,
        "pooled_gap_scatter": pooled_scatter,
        "pooled_tau_descriptor": pooled,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "note": ("excess_J_per_tok 与 E/N 残差恒等（代数）；本探针的增量是"
                 "阈值以下那部分的**轨迹**：电平直方图、叠加历元曲线、间隙散点"),
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[写出] {outp}")

    # ---- 汇总表（读数用；结论不由脚本下） ----
    print("\n" + "=" * 96)
    print(f"  {'λ_real':>8}{'loaded_frac':>12}{'P_sub':>9}{'+P_idle':>9}"
          f"{'E/N实测':>10}{'E/N模型':>10}{'残差J/tok':>11}{'残差%':>8}{'τ描述(s)':>10}")
    print("  " + "-" * 90)
    for r in rows:
        print(f"  {r['lam_real']:>8.2f}{r['loaded_frac']:>12.3f}"
              f"{r['p_sub_mean_W']:>9.2f}"
              f"{(r['p_sub_excess_W'] if r['p_sub_excess_W'] is not None else float('nan')):>9.2f}"
              f"{r['E_per_tok_measured']:>10.4f}{r['E_per_tok_model']:>10.4f}"
              f"{r['excess_J_per_tok']:>11.4f}{100 * r['model_err']:>8.2f}"
              f"{(r['tau_descriptor'].get('tau_s_median') or float('nan')):>10.1f}")
    print(f"\n  跨点合并的 τ 描述量: "
          f"{pooled.get('tau_s_median', float('nan'))} s "
          f"(n_pairs={pooled.get('n_pairs')})")
    print("  判据：短间隙的间隙平均功率显著更高 + 叠加历元曲线单调下降 ⇒ 衰变尾巴；"
          "否则 ⇒ 平坦口径偏置。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
