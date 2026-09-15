#!/usr/bin/env python3
"""σ(λ) 相图：把 λ* 从算术变成实测（`EXPERIMENTS.md` E1）。

为什么需要这个实验
------------------
本仓库全部活环实验都落在 λ=4 tok/s（单租户单实例）。在那个工作点上

    E/N = P_idle/λ + Δe(B),        σ = Δe / (P_idle/λ + Δe)

的**第一项压倒一切**：λ=4 时空闲项 17.245 J/token，Δe(B=256)=0.0342 J/token，
σ = 0.198%。于是「时间选择」即使把碳强度打到最低，也只能兑现 0.198% × 35%
≈ 0.07 个百分点。README §6 的转机是**算术**：λ*=P_idle/Δe(B)=2016.4 tok/s 处 σ=50%，
吞吐上限 6651 处 σ=76.7%。**这条曲线从来没有被测过**——本脚本就是去测它。

σ 用本仓库既有定义（`eval/shiftability.py`、`eval/elasticity.py::accounting`）：
「可搬移份额」= 增量项 Δe 在每 token 总能耗里的占比；空闲项 P_idle/λ 是**搬不动**的
（机器待机计费铺满整个视界，与你在哪个小时干活无关）。
⚠️ `EXPERIMENTS.md` E1「判据」那一行把它写成 P_idle/λ /(P_idle/λ + Δe)，那是**补集**
（λ=4 时 99.8%，与同一段「σ 真的是 0.198% → 50% → 77% 吗」自相矛盾）。两个份额本脚本
**都记录**：`optimizable_share_*`（主口径）与 `idle_share_*`（E1 判据的字面式）。
谁对由数据说话，不由脚本替读者选。

每个负载点测什么
----------------
1. **Poisson 到达**（请求粒度：间隔 ~ Exp(mean=R/λ)，R=`--tokens-per-req`）驱动真实
   生成循环。**不是固定批间隔**——批大小由队列自然形成：低 λ 下每个请求单独发，
   队列积压时才涨到满批。实测服务态空闲 P_idle、负载段功率 P_active（样本 ≥100 W、
   两端各裁 0.5 s）、聚合吞吐、以及该点的每 token **总**能耗（含负载段之间的空闲——
   那正是模型里 P_idle/λ 那一项，所以这一列是对模型的直接检验）。
2. Δe = (P_active − P_idle)/throughput，以及 σ(λ) 的两个份额。
3. 另测一条**满批背靠背**的 `ceiling` 行（无节流）：吞吐上限与 Δe(B_max)——
   README §6 那三个百分数用的就是这个 Δe。
4. 同一负载点上跑**两条策略对照**：
     `blind_full_batch`  碳盲：满批即醒（周期由到达与批大小决定，不看碳）
     `carbon_aware`      碳感知：满批**且**碳强度 ≤ 视界分位阈值才醒
   两者都尊重截止期（否则对照不公平——serve_closed_loop 踩过的坑），都用
   **每个 ON 窗口一个真实 worker 进程、服务完退出**：回功率地板只能靠进程退出
   （`canonical.CONTEXT_RESIDUAL_W`：持有 CUDA 上下文残留 20.98 W，进程内无法回收），
   并复用 `remote/serve_closed_loop.py` 的**压缩时钟**（模拟时钟比真实时钟快 C 倍）。

为什么策略对照在高 λ 上会撞墙（这一点本身是结论）
--------------------------------------------------
压缩**只能压缩等待，不能压缩 ON 时长**（冷启动就是十几秒）。每窗口真实 ON ≈
T_cold + 满批 token/吞吐，于是「进程退出式门控」的可达上限是

    λ_gate = 满批 token / 每次窗口真实 ON 时长        （由 pilot 窗口**实测**得到）

λ > λ_gate 时门控在物理上跟不上到达（ON 占比 >100%）。脚本**如实跳过并记录原因**，
而不是把参数偷偷改小让它「跑得通」。本仓库的 λ*≈2016 恰在这个边界附近——这正是
「门控只适用于低负载、高负载必须常驻」的实测形态。

本脚本**不测**什么（诚实边界）
------------------------------
- **只测 GPU**：`nvidia-smi` 读整卡功率。门控期的**主机**（CPU/DRAM/NIC/盘）是否降到
  <10 W **完全没测**——那是 E2（节点级功耗与实例释放）的题目。因此本脚本给出的一切
  σ 与 gCO2 都是 **GPU-only 上界**。
- **静态批**，不是 continuous batching（`--backend vllm` 才是；E3 负责那条）。
  `--concurrency K` 是 **K 份模型副本并发**（共驻形态），不是 continuous batching。
- λ 外生常量、单租户单实例；请求可缓冲（占空比假设）；只测 UK 单一电网轨迹。
- 产物里**没有结论**：σ 由 `eval/sigma_curve.py` 从实测的 P_idle/Δe 或两策略账目导出。

用法
----
    # 无 GPU 冒烟测试（打印计划 + σ(λ) 的算术预测；不做 GPU 工作、不写产物）
    python remote/sweep_load_regime.py --dry-run

    # 真机（先 dry-run 看成本预估，再决定跑哪些策略点）
    python scripts/remote_run.py remote/sweep_load_regime.py /root/autodl-tmp/lever_audit \\
        -- --out /root/autodl-tmp/lever_audit/load_regime_a800.json
    python scripts/fetch_results.py load_regime_a800.json     # 取回到 data/results/
    python eval/sigma_curve.py                                # 出表 + figures/fig3_sigma_curve.png
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import statistics
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# 测量口径与默认参数
#
# ⚠️ 本脚本**不写任何物理常量**：P_idle / P_floor / P_active / 吞吐全部现场实测；
#    σ 的算术预测在 --dry-run 里从仓库的 canonical 读，或在没有仓库的机器上用
#    --predict-p-idle-w / --predict-delta-e-j-per-tok 显式给出。
#    下面几行是**测量协议**（阈值、路径、工作量参数），不是物理常量。
# ---------------------------------------------------------------------------

# 负载段判定阈值：EXPERIMENTS.md「通用协议 1」——≥100 W 的样本算负载段。
# 与 eval/canonical.py 的 IDLE_THR_RAW_W 同值（那边用于原始功耗日志审计）。
# ⚠️ 它是**协议阈值**，不是「多少瓦算忙」的物理常数；只用来把负载段与空转段分开。
LOADED_SAMPLE_THR_W = 100.0
MARGIN_S = 0.5                      # 负载段两端各裁 0.5 s（通用协议 1）
J_PER_KWH = 3.6e6                   # 单位换算，非物理常量（canonical 同款）

DEFAULT_MODEL = "/root/autodl-tmp/models/Qwen2.5-7B-Instruct"
DEFAULT_TRACE = "/root/autodl-tmp/lever_audit/uk_2024_full.csv"
DEFAULT_OUT = "/root/autodl-tmp/lever_audit/load_regime.json"
DEFAULT_LAMBDAS = "4,16,64,256,1024,2016,4000,6651"

# 本仓库全部活环实验的工作点（README §1/§6）。默认策略对照的第二个点取「最接近实测
# λ* 的那个负载点」——λ* 由本轮实测的 P_idle 与 Δe 现算，不是外部常量。
REPO_LOW_LOAD_LAM = 4.0

PROMPT = ("Explain in detail why the sky appears blue, covering Rayleigh scattering, "
          "the wavelength dependence of scattering cross-sections, the role of the "
          "solar spectrum, and why sunsets appear red. Be thorough.")

# 碳轨迹的采样间隔（UK 2024 全量 30 min）。数据集属性，可由 --trace-interval-s 覆盖。
DEFAULT_TRACE_INTERVAL_S = 1800.0

WORKER_READY = "@@READY@@"
WORKER_DONE = "@@DONE@@"
WORKER_SERVED = "@@WORKER@@"

POWER_QUERY = ["nvidia-smi", "--query-gpu=power.draw,memory.used,temperature.gpu",
               "--format=csv,noheader,nounits"]


def _isnum(x) -> bool:
    return isinstance(x, (int, float)) and x == x and not math.isinf(x)


# ===========================================================================
# 一、worker 侧：真实的 GPU 工作，全部发生在子进程里
#
# 父进程**绝不建立 CUDA 上下文**——否则它自己在窗口之间就回不到功率地板
# （这正是 serve_closed_loop 的架构，也是本脚本能测到地板的原因）。
# ===========================================================================

def _gpu_list() -> list[dict]:
    """列出可见 GPU（自描述头部要用）。查不到就返回空表，不编造。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    res: list[dict] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            res.append({"index": int(parts[0]), "name": parts[1],
                        "mem_total_MiB": (float(parts[2]) if len(parts) > 2
                                          and parts[2] not in ("", "[N/A]") else None)})
    return res


def _modules_present() -> dict:
    """**不 import**，只查模块能否导入（find_spec 无副作用，不建上下文）。"""
    return {n: importlib.util.find_spec(n) is not None
            for n in ("torch", "transformers", "vllm")}


class Replica:
    """一份模型副本。`--concurrency K` 就是 K 份副本并发（共驻形态）。"""

    def __init__(self, model: str, backend: str, rank: int, max_new_tokens: int):
        self.model = model
        self.backend = backend
        self.rank = rank
        self.max_new_tokens = max_new_tokens
        if backend == "vllm":
            from vllm import LLM, SamplingParams           # noqa: PLC0415
            self.llm = LLM(model=model, dtype="bfloat16",
                           trust_remote_code=True, tensor_parallel_size=1)
            self.sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        else:
            import torch                                   # noqa: PLC0415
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
        """服务 n_req 个请求（静态批），返回**实测**生成 token 数。"""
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


class Worker:
    """worker 进程内的服务栈：K 份副本 + 把批切开的调度器。"""

    def __init__(self, model: str, backend: str, concurrency: int,
                 max_new_tokens: int):
        self.replicas = [Replica(model, backend, i, max_new_tokens)
                         for i in range(max(1, concurrency))]
        self.pool = (ThreadPoolExecutor(max_workers=len(self.replicas))
                     if len(self.replicas) > 1 else None)

    def gen_batch(self, n_req: int) -> int:
        """把 n_req 个请求摊到 K 份副本上并发跑，返回合计 token 数。

        K=1 时是纯静态批（与仓库既有 lever 扫描同一形态）；K>1 是**并发副本**
        （提高利用率/吞吐），它**不是** continuous batching。
        """
        k = len(self.replicas)
        if k == 1:
            return self.replicas[0].generate(n_req)
        parts = [n_req // k + (1 if i < n_req % k else 0) for i in range(k)]
        futs = [self.pool.submit(self.replicas[i].generate, parts[i])
                for i in range(k) if parts[i] > 0]
        return sum(f.result() for f in futs)


def _worker_argv(args, mode: str, n_req: int = 0) -> list[str]:
    """子进程命令行。参数显式传递，绝不依赖工作目录或环境。"""
    return [sys.executable, str(Path(__file__).resolve()),
            "--worker", mode, "--n-req", str(n_req),
            "--model", args.model, "--backend", args.backend,
            "--tokens-per-req", str(args.tokens_per_req),
            "--concurrency", str(args.concurrency)]


def _worker_main(args) -> int:
    """子进程入口：`--worker persistent`（常驻，服务负载点）或 `one-shot`（服务完即退）。

    一次性 worker 是**唯一**能回到功率地板的形态（进程退出 ⇒ CUDA 上下文销毁）。
    """
    w = Worker(args.model, args.backend, args.concurrency, args.tokens_per_req)

    if args.worker == "one-shot":
        t0 = time.time()
        got = w.gen_batch(args.n_req)
        sys.stdout.write(f"{WORKER_SERVED}{got} {time.time() - t0:.3f}\n")
        sys.stdout.flush()
        return 0

    # persistent：加载完成后通报 READY，之后由父进程逐步下发 GEN/QUIT。
    sys.stdout.write(f"{WORKER_READY}\n")
    sys.stdout.flush()
    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "QUIT":
            break
        if parts[0] == "GEN":
            n_req = int(parts[1])
            t0 = time.time()
            got = w.gen_batch(n_req)
            sys.stdout.write(f"{WORKER_DONE} {n_req} {got} {time.time() - t0:.3f}\n")
            sys.stdout.flush()
    return 0


# ===========================================================================
# 二、父进程侧：采样、账目、worker 客户端
# ===========================================================================

class Sampler:
    """100 ms `nvidia-smi` 采样（与 measure_consolidation / serve_closed_loop 同款）。

    同时采**温度**：本实验顺序扫 λ，温度会一路爬升并带动功率漂移——那是一个真实的
    混淆变量。与其只做随机化，不如把它**测出来**，产物里逐点记录，事后可以直接
    检查"功率差异里有多少是温度"。
    """

    def __init__(self, interval: float = 0.1, gpu: int = 0):
        self.interval = interval
        self.gpu = gpu
        self.samples: list[tuple[float, float, float, float]] = []
        self._stop = threading.Event()
        self.errors = 0

    def _loop(self):
        query = POWER_QUERY
        if self.gpu != 0:
            query = ["nvidia-smi", "-i", str(self.gpu)] + POWER_QUERY[1:]
        while not self._stop.is_set():
            try:
                line = subprocess.run(query, capture_output=True, text=True,
                                      timeout=5).stdout.strip().splitlines()[0]
                parts = [x.strip() for x in line.split(",")]
                w, m = float(parts[0]), float(parts[1])
                temp = float(parts[2]) if len(parts) > 2 and parts[2] not in ("", "N/A") \
                    else float("nan")
                self.samples.append((time.time(), w, m, temp))
            except Exception:
                # 采样失败不静默：计数，结束时样本不足会**响亮失败**。
                self.errors += 1
            time.sleep(self.interval)

    def start(self):
        self.samples.clear()
        self._stop.clear()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._stop.set()


def _pairwise(samples, t0: float, t1: float):
    """裁剪后的样本序列（两端各裁 MARGIN_S，通用协议 1）。"""
    lo, hi = t0 + MARGIN_S, t1 - MARGIN_S
    return [(t, w) for (t, w, *_rest) in samples if lo <= t <= hi]


def _pairwise_temp(samples, t0: float, t1: float):
    """同一窗口内的温度样本（用于检查热漂移）。"""
    lo, hi = t0 + MARGIN_S, t1 - MARGIN_S
    vals = [t for (t, _w, _m, t) in samples if lo <= t <= hi and t == t]
    return vals


def phase_ledger(samples, t0: float, t1: float, p_idle_W: float,
                 tokens: int) -> dict:
    """一段负载相位的账目：负载段功率、聚合吞吐、Δe、以及**含空闲**的每 token 总能耗。

    两套 Δe 都记，因为它们的差别正是「空闲算不算负载的一部分」这个口径问题：
      · delta_e_J_per_tok        = (P_active − P_idle)/throughput_active
        —— 论文口径：Δe 是**生成期间**的增量能量除以**生成期间**的吞吐。
        （lever 扫描里两者重合，因为那时是背靠背满批；Poisson 节流下必须区分。）
      · delta_e_energy_J_per_tok = (E_loaded − P_idle·t_loaded)/tokens
        —— 用能量守恒交叉校验，两者应一致（100 ms 采样下的离散误差很小）。
    """
    win = _pairwise(samples, t0, t1)
    out: dict = {"n_samples": len(win), "valid": False}
    if len(win) < 3:
        return out
    e_total = e_loaded = active_s = 0.0
    for (ta, pa), (tb, pb) in zip(win, win[1:]):
        dt = tb - ta
        if dt <= 0:
            continue
        p_mid = 0.5 * (pa + pb)
        e_total += p_mid * dt
        if p_mid >= LOADED_SAMPLE_THR_W:
            e_loaded += p_mid * dt
            active_s += dt
    loaded = [w for _t, w in win if w >= LOADED_SAMPLE_THR_W]
    elapsed = win[-1][0] - win[0][0]
    p_active = statistics.fmean(loaded) if loaded else float("nan")
    thr_active = tokens / active_s if active_s > 0 else float("nan")
    thr_mean = tokens / elapsed if elapsed > 0 else float("nan")
    delta_e = ((p_active - p_idle_W) / thr_active
               if active_s > 0 and _isnum(p_active) else float("nan"))
    delta_e_energy = ((e_loaded - p_idle_W * active_s) / tokens
                      if tokens else float("nan"))
    e_per_tok = e_total / tokens if tokens else float("nan")
    idle_term = p_idle_W / thr_mean if _isnum(thr_mean) and thr_mean > 0 \
        else float("nan")
    out.update({
        "valid": True,
        "elapsed_s": elapsed,
        "n_loaded_samples": len(loaded),
        "loaded_frac": len(loaded) / len(win),
        "p_active_W": p_active,
        "active_s": active_s,
        "tok_per_s": thr_mean,                 # 聚合吞吐（整段，含空闲）
        "tok_per_s_active": thr_active,        # 负载段吞吐
        "e_total_J": e_total,
        "e_loaded_J": e_loaded,
        "E_per_tok_measured": e_per_tok,       # 含空闲——对模型的直接检验
        "delta_e_J_per_tok": delta_e,
        "delta_e_energy_J_per_tok": delta_e_energy,
        "idle_J_per_tok": idle_term,           # P_idle/λ_realized
        "E_per_tok_model": (idle_term + delta_e
                            if _isnum(idle_term) and _isnum(delta_e)
                            else float("nan")),
    })
    m, mo = out["E_per_tok_measured"], out["E_per_tok_model"]
    out["model_err"] = (m / mo - 1.0) if (_isnum(m) and _isnum(mo) and mo > 0) \
        else float("nan")
    return out


class PersistentWorker:
    """常驻 worker 客户端：真实 GPU 工作发生在子进程，父进程保持无上下文。"""

    def __init__(self, argv: list[str], timeout_s: float = 900.0):
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)
        self.timeout_s = timeout_s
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
        _tag, _n, tokens, elapsed = line.split()
        return int(tokens), float(elapsed)
    def quit(self) -> None:
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=60)
        except Exception:
            self.proc.kill()


def run_one_shot_worker(args, n_req: int) -> tuple[int, float]:
    """spawn → 服务 n_req 个请求 → 退出。返回 (token 数, 真实 ON 秒数)。

    ⚠️ 这个 ON 秒数**含冷启动**（解释器 + import + 权重加载 + 建上下文），
    它正是「每窗口一个进程」的真实代价，因此直接用来估门控上限 λ_gate。
    """
    p = subprocess.run(_worker_argv(args, "one-shot", n_req),
                       capture_output=True, text=True,
                       timeout=args.worker_timeout_s)
    if p.returncode != 0:
        raise SystemExit(f"一次性 worker 失败（rc={p.returncode}）：\n{p.stderr[-500:]}")
    for line in p.stdout.splitlines():
        if not line.startswith(WORKER_SERVED):
            continue
        # ⚠️ 协议行是 `@@WORKER@@<tokens> <elapsed>`——**标签与数字之间没有空格**
        # （见子进程的 print）。此前写成 `_tag, tokens, elapsed = line.split()`，
        # 于是 split() 只得到 2 段，真机上抛
        # `ValueError: not enough values to unpack (expected 3, got 2)`。
        # 修法：按前缀切片再分段，对空格数量不敏感；段数不对就响亮报错。
        payload = line[len(WORKER_SERVED):].split()
        if len(payload) != 2:
            raise SystemExit(f"一次性 worker 结果行格式异常：{line!r}（期望 2 个数）")
        return int(payload[0]), float(payload[1])
    raise SystemExit(f"worker 未产出结果行：stdout={p.stdout[-300:]!r}")


# ===========================================================================
# 三、相位：地板 / 服务态空闲 / 吞吐上限 / Poisson 负载点
# ===========================================================================

def _idle_window(sampler: Sampler, seconds: float) -> dict:
    """静置一段并统计：整段取**中位**（通用协议 1），同时记均值与 min 便于审计。"""
    t0 = time.time()
    time.sleep(seconds)
    t1 = time.time()
    win = _pairwise(sampler.samples, t0, t1)
    vals = [w for _t, w in win]
    if not vals:
        return {"n": 0, "median_W": float("nan"), "mean_W": float("nan"),
                "min_W": float("nan"), "max_W": float("nan"), "seconds": seconds}
    return {"n": len(vals), "median_W": statistics.median(vals),
            "mean_W": statistics.fmean(vals), "min_W": min(vals), "max_W": max(vals),
            "seconds": seconds, "t0": t0, "t1": t1}


def run_ceiling(args, worker: PersistentWorker, sampler: Sampler,
                p_idle_W: float) -> dict:
    """满批背靠背（无节流）：实测吞吐上限与 Δe(B_max)。

    这是 README §6 那三个百分数用的 Δe——λ=4 / λ* / 上限三行的模型预测都由它导出。
    """
    print(f"\n[上限] 满批背靠背 {args.ceiling_seconds:.0f} s，"
          f"批={args.max_batch} 请求 / {args.max_batch * args.tokens_per_req} token",
          flush=True)
    tokens = 0
    calls = 0
    t0 = time.time()
    while time.time() - t0 < args.ceiling_seconds:
        got, _el = worker.gen(args.max_batch)
        tokens += got
        calls += 1
    t1 = time.time()
    led = phase_ledger(sampler.samples, t0, t1, p_idle_W, tokens)
    row = {"kind": "ceiling", "lam_target": None,
           "batch": args.max_batch, "calls": calls, "tokens_served": tokens,
           "concurrency": args.concurrency, "compression": 1.0,
           "p_idle_W": p_idle_W, **led}
    print(f"       {led.get('tok_per_s', float('nan')):>9.1f} tok/s  "
          f"{led.get('p_active_W', float('nan')):>7.2f} W  "
          f"Δe={led.get('delta_e_J_per_tok', float('nan')):.5f} J/tok", flush=True)
    return row


def run_load_point(args, lam: float, worker: PersistentWorker, sampler: Sampler,
                   p_idle_W: float, delta_e_ref: float) -> dict:
    """一个 λ 的 Poisson 负载点。

    到达是**请求粒度**的 Poisson 过程：间隔 ~ Exp(mean=R/λ)，因此 λ 是 token 到达率，
    每个到达携带 R 个 token。批大小**由队列决定**（低 λ 下 B≈1，积压时涨到满批）——
    这正是「不是固定批间隔」的含义。本行的压缩因子是 **1×**：测的就是该 λ 的真实负载。
    """
    seed = args.seed + int(round(lam))
    rng = random.Random(seed)
    mean_gap = args.tokens_per_req / lam
    tokens = served_req = arrivals = calls = batch_sum = q_max = pending = 0
    next_arr = time.time() + rng.expovariate(1.0 / mean_gap)
    t0 = time.time()
    t_end = t0 + args.load_seconds
    print(f"\n[负载] λ={lam:g} tok/s  到达间隔均值={mean_gap:.3f} s  "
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
            arrivals += n_new
            pending += n_new
            q_max = max(q_max, pending)
        if pending > 0:
            b = min(pending, args.max_batch)
            got, _el = worker.gen(b)
            tokens += got
            served_req += b
            calls += 1
            batch_sum += b
            pending -= b
        else:
            time.sleep(min(mean_gap / 8.0, 0.05))
    t1 = time.time()
    led = phase_ledger(sampler.samples, t0, t1, p_idle_W, tokens)
    # 温度：顺序扫 λ 时卡会一路变热，功率随之漂移——把它记下来，
    # 事后可直接检查"两点之间的功率差里有多少来自温度"。
    temps = _pairwise_temp(sampler.samples, t0, t1)
    if temps:
        led["temp_C_median"] = statistics.median(temps)
        led["temp_C_min"] = min(temps)
        led["temp_C_max"] = max(temps)
    lam_real = led.get("tok_per_s", float("nan"))
    idle_term = p_idle_W / lam_real if _isnum(lam_real) and lam_real > 0 \
        else float("nan")
    de = led.get("delta_e_J_per_tok", float("nan"))
    row = {
        "kind": "load", "lam_target": lam,
        "arrival_model": "poisson_request_granular",
        "arrival_gap_mean_target_s": mean_gap,
        "arrival_gap_mean_realized_s": (t1 - t0) / arrivals if arrivals else None,
        "arrivals": arrivals, "requests_served": served_req,
        "batch_mean": batch_sum / calls if calls else None,
        "batch_max": args.max_batch, "calls": calls,
        "queue_max_req": q_max, "queue_left_req": pending,
        # 队列排不空 或 实测吞吐显著低于目标 = 到达超过本机能力：如实标记，
        # 并把 λ_realized 当自变量（不能拿 target 冒充实测）。
        "saturated": bool(pending > 0 or (_isnum(lam_real) and lam_real < lam * 0.9)),
        "compression": 1.0, "seed": seed,
        "tokens_served": tokens, "p_idle_W": p_idle_W,
        "p_floor_probe_W": None,             # 由 main 回填（本轮实测的地板）
        **led,
    }
    # 两个份额都记：主口径（Δe 占比，shiftability 的定义）与 E1 判据的字面式（空闲占比）
    if _isnum(idle_term):
        for tag, d in (("realized", de), ("batched", delta_e_ref)):
            if not _isnum(d):
                continue
            row[f"optimizable_share_{tag}"] = d / (idle_term + d)
            row[f"idle_share_{tag}"] = idle_term / (idle_term + d)
        row["E_per_tok_model_batched"] = (idle_term + delta_e_ref
                                         if _isnum(delta_e_ref) else float("nan"))
    print(f"       λ_real={lam_real:>9.2f} tok/s  batch_mean="
          f"{(row['batch_mean'] or float('nan')):>6.1f}  "
          f"P_active={led.get('p_active_W', float('nan')):>7.2f} W  "
          f"Δe={de:.5f} J/tok  E/N实测={led.get('E_per_tok_measured', float('nan')):.3f}"
          f"  E/N模型={led.get('E_per_tok_model', float('nan')):.3f}"
          f"{'  [saturated]' if row['saturated'] else ''}", flush=True)
    return row


# ===========================================================================
# 四、策略对照（压缩时钟 + 每窗口一个真实 worker 进程）
# ===========================================================================

def load_trace(path: str) -> list[float]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        vals = [float(r["carbon_intensity_gco2_kwh"]) for r in csv.DictReader(fh)]
    if len(vals) < 4:
        raise SystemExit(f"碳轨迹 {path} 点数不足（{len(vals)}）")
    return vals


def _quantile(vals: list[float], q: float) -> float:
    if len(vals) < 2:
        return float(vals[0])
    i = max(0, min(98, int(q * 100) - 1))
    return statistics.quantiles(vals, n=100)[i]


def run_policy(args, policy: str, lam: float, compression: float,
               horizon_s: float, p_floor_W: float, split_W: float,
               carbon: list[float], sampler: Sampler) -> dict:
    """一条策略在一个 λ 上的一次压缩跑。

    policy = blind_full_batch | carbon_aware
      blind        满批即醒（或到截止期）——周期由到达与批大小决定，**不看碳**
      carbon_aware 满批**且**碳强度 ≤ 视界分位阈值才醒（或到截止期）
    两者都尊重截止期：那是工作负载的硬约束，不是策略的自由度（serve_closed_loop 的教训）。
    每个窗口 spawn 一个**一次性** worker：服务完退出 ⇒ 回地板。
    """
    dt_sim = args.trace_interval_s
    off = int(round(args.trace_offset_h * 3600.0 / dt_sim))
    trace = carbon[off:]
    if len(trace) < 2:
        raise SystemExit(f"轨迹偏移 {args.trace_offset_h}h 超出范围")
    h_pts = max(2, int(round(horizon_s / dt_sim)))
    win = trace[:h_pts] if len(trace) >= h_pts else trace
    c_mean = statistics.fmean(win)
    c_lo = _quantile(win, args.carbon_q)
    batch_tokens = args.policy_batch * args.tokens_per_req
    deadline_sim = args.deadline_h * 3600.0
    mean_gap_sim = args.tokens_per_req / lam
    rng = random.Random(args.seed)          # 两条策略用同一种子 ⇒ 同一到达序列
    queue: deque[list[float]] = deque()     # [到达模拟时刻, 剩余 token]
    q_tokens = 0.0
    next_arr = 0.0
    tokens_served = 0
    arrivals = 0
    cycles: list[dict] = []
    hit_max_windows = False
    t0 = time.time()
    print(f"\n[策略] {policy}  λ={lam:g} 模拟视界={horizon_s / 3600:.2f}h "
          f"压缩={compression:g}× 批={args.policy_batch} 请求  "
          f"c̄={c_mean:.1f} 阈值(q={args.carbon_q:.2f})={c_lo:.1f} gCO2/kWh "
          f"→ 真实时长≈{horizon_s / compression:.0f} s", flush=True)
    while True:
        t_sim = (time.time() - t0) * compression
        if t_sim >= horizon_s and q_tokens <= 0:
            break
        if t_sim >= horizon_s * 3.0:        # 兜底：deadline 配置导致排不空
            print(f"  [warn] 视界 3× 仍未排空（剩 {q_tokens:.0f} token），提前结束",
                  flush=True)
            break
        n_new = 0
        while next_arr <= t_sim and n_new < 200_000:
            n_new += 1
            next_arr += rng.expovariate(1.0 / mean_gap_sim)
        if n_new and t_sim <= horizon_s:    # 到达在视界处停止；之后只排空
            queue.append([t_sim, float(n_new * args.tokens_per_req)])
            q_tokens += n_new * args.tokens_per_req
            arrivals += n_new
        idx = min(int(t_sim / dt_sim), len(trace) - 1)
        c_now = trace[idx]
        age = (t_sim - queue[0][0]) if queue else 0.0
        draining = t_sim > horizon_s
        wake = False
        if q_tokens > 0:
            full = q_tokens >= batch_tokens
            if draining:
                wake = True
            elif policy == "blind_full_batch":
                wake = full or age >= deadline_sim
            else:
                wake = (full and c_now <= c_lo) or age >= deadline_sim
        if wake:
            want = q_tokens
            n_req = max(1, min(int(want // args.tokens_per_req), args.policy_batch))
            got, real_s = run_one_shot_worker(args, n_req)
            tokens_served += got
            # FIFO 消费：按 **worker 实测产出** 扣减，不按请求数（两者会不等）
            left = float(got)
            keep: deque[list[float]] = deque()
            while queue:
                blk = queue.popleft()
                if left <= 1e-9:
                    keep.append(blk)
                    continue
                take = min(blk[1], left)
                blk[1] -= take
                left -= take
                q_tokens -= take
                if blk[1] > 1e-9:
                    keep.append(blk)
            keep.extend(queue)
            queue = keep
            sim_end = (time.time() - t0) * compression
            sim_start = sim_end - real_s * compression
            cycles.append({"cycle": len(cycles), "req": n_req, "tokens": got,
                           "real_s": real_s, "sim_start": sim_start,
                           "sim_end": sim_end, "carbon_at_wake": c_now,
                           "queue_before_tokens": want, "age_before_s": age})
            print(f"  窗口 {len(cycles):>3}: t_sim={sim_start / 3600:>6.2f}h  "
                  f"c={c_now:>6.1f}  批 {n_req:>4} req / {got:>7} tok  "
                  f"真实 {real_s:>5.2f}s  age={age / 3600:.2f}h", flush=True)
            # 运行期兜底：预估可能偏低（到达在视界后仍要排空、deadline 反复触发）。
            # 撞到上限就**如实截断并记录**，而不是让成本失控、也不是偷偷改参数。
            if len(cycles) >= args.max_windows:
                hit_max_windows = True
                print(f"  [warn] 已达 --max-windows {args.max_windows}，提前截断"
                      f"（完成度会被记入产物，读数时必须看它）", flush=True)
                break
        time.sleep(0.02)

    t_end = time.time()
    rows = [s for s in sampler.samples if t0 <= s[0] <= t_end]
    if len(rows) < 3:
        raise SystemExit("功率采样不足（nvidia-smi 不可用？）")
    e_total = e_idle = 0.0
    active_s = 0.0
    carbon_raw = 0.0
    for (ta, pa, *_a), (tb, pb, *_b) in zip(rows, rows[1:]):
        dt = tb - ta
        if dt <= 0:
            continue
        p_mid = 0.5 * (pa + pb)
        e = p_mid * dt
        e_total += e
        c_idx = min(int(((ta - t0) * compression) / dt_sim), len(trace) - 1)
        carbon_raw += e * trace[c_idx] / J_PER_KWH
        if p_mid < split_W:                 # 可门控待机（进程已退出，无上下文）
            e_idle += e
        else:
            active_s += dt
    e_active = e_total - e_idle
    on_real_s = sum(c["real_s"] for c in cycles)
    # 折算到 H_sim 的真实部署：待机按**实测地板**铺满（视界 − ON），活跃能量不缩放。
    # ⚠️ 不能用「实测待机 × C」——那是 serve_closed_loop 已被证否的公式：
    #    压缩不改变真实的 ON 时长，却让同样长度的 ON 覆盖 C 倍的模拟时间。
    e_idle_sim = p_floor_W * max(horizon_s - on_real_s, 0.0)
    e_sim = e_active + e_idle_sim
    carbon_active = 0.0
    for (ta, pa, *_a), (tb, pb, *_b) in zip(rows, rows[1:]):
        dt = tb - ta
        if dt <= 0:
            continue
        p_mid = 0.5 * (pa + pb)
        if p_mid >= split_W:
            c_idx = min(int(((ta - t0) * compression) / dt_sim), len(trace) - 1)
            carbon_active += p_mid * dt * trace[c_idx] / J_PER_KWH
    carbon_sim = carbon_active + e_idle_sim * c_mean / J_PER_KWH
    tok_sum = sum(c["tokens"] for c in cycles)
    weighted_wake_carbon = (sum(c["tokens"] * c["carbon_at_wake"] for c in cycles)
                            / tok_sum) if tok_sum else float("nan")
    tokens_target = lam * horizon_s
    projected = {
        "E_total_J": e_sim, "E_active_J": e_active, "E_idle_J": e_idle_sim,
        "gco2": carbon_sim, "on_real_s": on_real_s,
        "J_per_token": e_sim / max(tokens_served, 1),
        "gco2_per_mtok": carbon_sim / max(tokens_served, 1) * 1e6,
        "note": "待机按实测地板 × (H_sim − ON_real) 倒推；ON 时长不随压缩缩放",
    }
    measured = {
        "E_total_J": e_total, "E_active_J": e_active, "E_idle_J": e_idle,
        "active_s": active_s, "on_real_s": on_real_s,
        "duty": active_s / max(t_end - t0, 1e-9), "gco2": carbon_raw,
        "J_per_token": e_total / max(tokens_served, 1),
        "gco2_per_mtok": carbon_raw / max(tokens_served, 1) * 1e6,
    }
    row = {
        "kind": "policy", "policy": policy, "lam_target": lam,
        "compression": compression, "horizon_h": horizon_s / 3600.0,
        "policy_batch": args.policy_batch, "tokens_per_req": args.tokens_per_req,
        "deadline_h": args.deadline_h, "carbon_q": args.carbon_q,
        "trace": args.trace, "trace_offset_h": args.trace_offset_h,
        "trace_interval_s": dt_sim,
        "windows": len(cycles), "tokens_served": tokens_served,
        "tokens_target": tokens_target,
        "completion": tokens_served / tokens_target if tokens_target else None,
        "arrivals": arrivals,
        # 撞上运行期窗口上限而截断的标志：读数时必须先看它（完成度会偏低）
        "hit_max_windows": hit_max_windows,
        "max_windows": args.max_windows,
        "carbon_mean": c_mean, "carbon_threshold": c_lo,
        "weighted_wake_carbon": weighted_wake_carbon,
        "p_floor_W": p_floor_W, "gateable_split_W": split_W,
        "idle_basis": "P_floor(实测，进程退出后) × (H_sim − ON_real)",
        # 表格口径（可引用）：折算到 H_sim 的真实部署
        "ledger_basis": "projected",
        "J_per_token": projected["J_per_token"],
        "gco2_per_mtok": projected["gco2_per_mtok"],
        "E_total_J": projected["E_total_J"],
        "measured": measured,
        "projected": projected,
        "real_s": t_end - t0,               # 这次压缩跑的真实墙钟
        "started_utc": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
        "cycle_detail": cycles,
    }
    print(f"       {row['windows']:>3} 窗口  {tokens_served:>8} tok "
          f"({row['completion']:.1%})  {projected['J_per_token']:.4f} J/tok  "
          f"{projected['gco2_per_mtok']:>8.2f} gCO2/1Mtok  "
          f"唤醒碳={weighted_carbon_str(weighted_wake_carbon)}", flush=True)
    return row


def weighted_carbon_str(v: float) -> str:
    return f"{v:.1f}" if _isnum(v) else "n/a"


def plan_policy(lam: float, args, ceiling_tok_s: float,
                on_s_per_window: float | None) -> dict:
    """一个策略点的**成本与可行性预估**（dry-run 与真机都打印；绝不让参数默默变形）。

    关键约束：压缩只能压缩等待，**不能压缩 ON 时长**。每窗口真实 ON ≈ 冷启动 + 满批服务，
    因此门控的可达上限 λ_gate = 满批 token / ON 秒数；λ > λ_gate 时门控跟不上到达。
    """
    batch_tokens = args.policy_batch * args.tokens_per_req
    horizon_h = args.policy_horizon_h
    if horizon_h <= 0:                      # auto：按目标窗口数反推模拟视界
        target_s = args.policy_windows_target * batch_tokens / lam
        horizon_h = min(max(target_s / 3600.0, args.policy_min_horizon_h),
                        args.policy_max_horizon_h)
    horizon_s = horizon_h * 3600.0
    windows_est = lam * horizon_s / batch_tokens
    out = {"lam": lam, "horizon_h": horizon_h, "windows_est": windows_est,
           "batch_tokens": batch_tokens}
    if not _isnum(on_s_per_window) or on_s_per_window <= 0:
        out["feasible"] = None
        out["reason"] = "缺少「每窗口 ON 时长」的实测（dry-run 且无预测输入）"
        return out
    lam_gate = batch_tokens / on_s_per_window
    duty = lam / lam_gate
    out.update({"on_s_per_window": on_s_per_window, "lam_gate_tok_s": lam_gate,
                "duty_needed": duty})
    if not (_isnum(ceiling_tok_s) and ceiling_tok_s > lam):
        out["feasible"] = None
        out["reason"] = (f"缺少实测吞吐上限（或 λ={lam:g} ≥ 上限 "
                         f"{ceiling_tok_s}），无法估压缩后的真实到达率")
        return out
    # 压缩因子的两个约束：
    #   (a) 压缩后真实到达率不得超过本机吞吐（否则测到的是上限，不是该 λ）
    #   (b) ON_real ≤ 真实墙钟 = H_sim/C  ⇒  C ≤ 1/duty
    c_throughput = max(1.0, min(float(args.max_compression),
                                args.policy_util * ceiling_tok_s / lam))
    c_on = 0.95 / duty if duty > 0 else float("inf")
    c_eff = min(c_throughput, c_on)
    out["compression_max_by_throughput"] = c_throughput
    out["compression_max_by_on_time"] = c_on
    if c_eff < 1.0:
        out["feasible"] = False
        svc_s = batch_tokens / ceiling_tok_s
        t_cold = max(on_s_per_window - svc_s, 0.0)
        need = (lam * t_cold / (1.0 - lam / ceiling_tok_s)
                if lam < ceiling_tok_s else float("nan"))
        hint = (f"；若要跟上，满批需 ≈ {need:.0f} token"
                f"（{math.ceil(need / args.tokens_per_req)} 请求）" if _isnum(need)
                else "")
        out["required_batch_tokens"] = need
        out["reason"] = (
            f"门控跟不上：λ={lam:g} > λ_gate={lam_gate:.0f} tok/s"
            f"（每窗口 ON≈{on_s_per_window:.1f}s 含冷启动，满批 {batch_tokens} token）"
            + hint + "。否则只能常驻进程——而常驻回不到功率地板（本脚本不实现）")
        out.update({"compression": None, "wall_s": None})
        return out
    if windows_est > args.max_windows:
        out["feasible"] = False
        out["reason"] = (f"预计窗口数 {windows_est:.0f} > --max-windows "
                         f"{args.max_windows}（成本失控）；缩短 --policy-horizon-h、"
                         f"增大 --policy-batch，或跳过该点")
        out.update({"compression": None, "wall_s": None})
        return out
    c_eff = max(1.0, math.floor(c_eff))
    on_real = duty * horizon_s
    out.update({"feasible": True, "compression": c_eff,
                "compression_limited_by": ("throughput" if c_throughput <= c_on
                                           else "on_time"),
                "on_real_s": on_real, "wall_s": horizon_s / c_eff + on_real})
    return out


# ===========================================================================
# 五、σ(λ) 的算术预测（dry-run 用；真机不用它，真机全部实测）
# ===========================================================================

def prediction_inputs(args) -> dict | None:
    """σ 的算术预测需要 (P_idle, Δe_ref)。**不写死常量**：

      1. 显式给了 --predict-p-idle-w 与 --predict-delta-e-j-per-tok 就用它；
      2. 否则尝试从本机仓库的 eval/canonical.py + 批扫描产物读（与仓库一起跑时）；
      3. 都不行 → 返回 None，dry-run 说明缺什么，而不是编一个数。
    """
    if args.predict_p_idle_w and args.predict_delta_e_j_per_tok:
        return {"p_idle_W": args.predict_p_idle_w,
                "delta_e_J_per_tok": args.predict_delta_e_j_per_tok,
                "ceiling_tok_s": args.predict_ceiling_tok_s or None,
                "coldstart_s": args.predict_coldstart_s or None,
                "source": "命令行 --predict-*"}
    root = Path(__file__).resolve().parents[1]
    if not (root / "eval/canonical.py").is_file():
        return None
    try:
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from eval import canonical as C                 # noqa: PLC0415
        doc = C.load_sweep()
        rows = [r for r in doc["rows"]
                if r.get("kind") == "batch" and r.get("dtype") == "bfloat16"]
        if not rows:
            return None
        mx = max(rows, key=lambda r: r["batch"])
        p_idle = C.POWER_STATES_W["idle_serving_W"]
        de = (mx["load_W"] - p_idle) / mx["tok_per_s"]
        return {"p_idle_W": p_idle, "delta_e_J_per_tok": de,
                "ceiling_tok_s": mx["tok_per_s"],
                "coldstart_s": C.WAKE_TIERS["L0_fresh"]["T_s"],
                "source": ("canonical.POWER_STATES_W['idle_serving_W'] + "
                           "sweep_ext_a800.json B=%d + "
                           "canonical.WAKE_TIERS['L0_fresh']['T_s']" % mx["batch"])}
    except Exception as exc:                             # noqa: BLE001
        print(f"[warn] 读 canonical 失败（{type(exc).__name__}: {exc}）", flush=True)
        return None


def print_prediction(lambdas: list[float], p_idle_W: float, de: float,
                     ceiling_tok_s: float | None, source: str) -> None:
    """σ(λ) 的算术预测表：σ = Δe/(P_idle/λ + Δe)，以及它的补集（E1 判据的字面式）。"""
    lam_star = p_idle_W / de
    print("\n" + "=" * 88)
    print("σ(λ) 的**算术预测**（真机跑之前先把算术摆出来；真机跑完由实测替换）")
    print(f"  输入：P_idle={p_idle_W:.2f} W，Δe={de:.5f} J/token   [{source}]")
    print(f"  λ* = P_idle/Δe = {lam_star:.1f} tok/s"
          + (f"；实测吞吐上限 {ceiling_tok_s:.0f} tok/s" if ceiling_tok_s else ""))
    print("=" * 88)
    print(f"  {'λ (tok/s)':>10}{'P_idle/λ':>11}{'Δe':>10}{'E/N':>10}"
          f"{'σ=Δe/(idle+Δe)':>18}{'空闲份额':>12}")
    print("  " + "-" * 71)
    for lam in lambdas:
        idle = p_idle_W / lam
        tot = idle + de
        print(f"  {lam:>10.0f}{idle:>11.4f}{de:>10.5f}{tot:>10.4f}"
              f"{de / tot:>17.4%}{idle / tot:>12.4%}")
    print(f"\n  λ=λ* 处两项相等（{p_idle_W / lam_star:.4f} vs Δe {de:.5f} J/token）"
          f"⇒ σ=50%。")
    print("  σ 是本仓库的口径（Δe 占比，见 eval/shiftability.py）；「空闲份额」是 "
          "EXPERIMENTS.md E1 判据那一行的字面式，两者互补。")


def print_plan(args, lambdas: list[float], pred: dict | None,
               backend: str, modules: dict) -> None:
    """把要发生的事全部打印出来（dry-run 与真机都打）。"""
    batch_tokens = args.policy_batch * args.tokens_per_req
    print("=" * 88)
    print("计划（--dry-run：不做任何 GPU 工作、不写产物）" if args.dry_run
          else "计划")
    print("=" * 88)
    print(f"  模型      {args.model}")
    print(f"  后端      --backend {args.backend} → {backend}")
    print(f"  模块      可导入: "
          + ", ".join(f"{k}={'有' if v else '无'}" for k, v in modules.items()))
    print(f"  采样      nvidia-smi {1 / args.sampling_interval:.1f} Hz"
          f"（{args.sampling_interval * 1000:.0f} ms），GPU index={args.gpu}")
    print(f"  负载      Poisson 到达（请求粒度，间隔~Exp(mean=R/λ)，R="
          f"{args.tokens_per_req} token/请求），无节流（压缩=1×）")
    print(f"  负载点    {', '.join(f'{x:g}' for x in lambdas)} tok/s；"
          f"每点 {args.load_seconds:.0f} s")
    print(f"  上限点    满批背靠背 {args.ceiling_seconds:.0f} s"
          f"（批={args.max_batch} 请求 = {args.max_batch * args.tokens_per_req} token）")
    print(f"  空闲      静置 {args.idle_seconds:.0f} s ×3（跑模型前 / 服务态 / "
          f"常驻 worker 退出后）")
    print(f"  策略      blind_full_batch（碳盲，满批即醒） vs "
          f"carbon_aware（碳 ≤ 视界 q{args.carbon_q:.2f} 才醒）；"
          f"每窗口一次性 worker（退出 ⇒ 回地板）")
    print(f"  轨迹      {args.trace}（偏移 {args.trace_offset_h:g}h，"
          f"{args.trace_interval_s:.0f} s/点）")
    print(f"  随机种子  {args.seed}（两条策略共用 ⇒ 同一到达序列，对照公平）")

    print("\n  阶段顺序：")
    print("    [1] 地板探针（无 worker、无 CUDA 上下文）")
    print("    [2] 常驻 worker 起 → 服务态空闲 → 吞吐上限 → 各 λ 负载点")
    print("    [3] 常驻 worker 退出 → 地板复测（策略折算用的 P_floor 必须来自进程退出后）")
    print("    [4] pilot 窗口（一次性 worker 服务一个满批）→ 实测每窗口 ON 时长")
    print("    [5] 策略对照（按下面的成本表逐点跑，或如实跳过并记录原因）")
    print("    [6] 写 JSON")

    load_cost = len(lambdas) * args.load_seconds + args.ceiling_seconds \
        + 3 * args.idle_seconds
    print(f"\n  成本预估：负载扫描 ≈ {load_cost / 60:.0f} min"
          f"（不含模型加载与冷启动）")
    on_s = None
    ceiling_tok_s = pred.get("ceiling_tok_s") if pred else None
    if pred and pred.get("coldstart_s") and pred.get("ceiling_tok_s"):
        on_s = pred["coldstart_s"] + batch_tokens / pred["ceiling_tok_s"]
        print(f"    pilot 预估：每窗口 ON ≈ {pred['coldstart_s']:.1f}s(冷启动) + "
              f"{batch_tokens / pred['ceiling_tok_s']:.1f}s(满批) = {on_s:.1f}s"
              f" ⇒ λ_gate ≈ {batch_tokens / on_s:.0f} tok/s")
    print(f"    {'λ':>8}{'模拟视界':>10}{'窗口数':>9}{'压缩':>7}{'ON占比':>9}"
          f"{'墙钟/策略':>11}  可行")
    for lam in lambdas:
        plan = plan_policy(lam, args, ceiling_tok_s, on_s)
        hz = f"{plan['horizon_h']:>9.1f}h"
        wn = f"{plan['windows_est']:>9.0f}"
        if plan.get("feasible") is None:
            print(f"    {lam:>8.0f}{hz}{wn}{'?':>7}{'?':>9}{'?':>11}  未知")
        elif not plan["feasible"]:
            print(f"    {lam:>8.0f}{hz}{wn}{'—':>7}{plan['duty_needed']:>9.0%}"
                  f"{'—':>11}  否")
        else:
            print(f"    {lam:>8.0f}{hz}{wn}{plan['compression']:>6.0f}×"
                  f"{plan['duty_needed']:>9.0%}{plan['wall_s'] / 60:>10.0f}m  是")
    print("    ⚠️ 压缩只能压缩**等待**，不能压缩 ON 时长（冷启动十几秒是物理的）；"
          "λ>λ_gate 时门控跟不上到达，脚本会如实跳过并记录原因（kind=policy_skipped）。")
    print("\n  本脚本**不测**：门控期的主机功率（E2 的题目）。"
          "所有 σ 与 gCO2 都是 **GPU-only** 值。")


def do_dry_run(args, lambdas: list[float], backend: str, modules: dict) -> int:
    pred = prediction_inputs(args)
    print_plan(args, lambdas, pred, backend, modules)
    if pred is None:
        print("\n[warn] 本机既没有仓库 canonical，也没有给 --predict-p-idle-w / "
              "--predict-delta-e-j-per-tok，**无法给出算术预测**——不编数字。"
              "请补上这两个参数（值取自 eval/canonical.py 与批扫描产物），"
              "或把本脚本连同仓库一起跑。", flush=True)
        return 0
    print_prediction(lambdas, pred["p_idle_W"], pred["delta_e_J_per_tok"],
                     pred.get("ceiling_tok_s"), pred["source"])
    print("\n[dry-run] 未做任何 GPU 工作，未写任何产物。"
          "真机执行见本文件 docstring 的用法。", flush=True)
    return 0


# ===========================================================================
# 六、main
# ===========================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="σ(λ) 相图（E1）：扫到达率、测 Δe 与可优化份额、跑两条策略对照")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--backend", choices=["auto", "transformers", "vllm"],
                    default="auto",
                    help="auto = 有 vllm 就用 vllm，否则 transformers（会打印选择）；"
                         "显式指定但本机没有 → **响亮失败**，不静默回退")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="K 份模型副本并发服务（共驻形态，非 continuous batching）")
    ap.add_argument("--lambdas", default=DEFAULT_LAMBDAS,
                    help="负载点（tok/s，逗号分隔）")
    ap.add_argument("--tokens-per-req", type=int, default=128)
    ap.add_argument("--max-batch", type=int, default=256, help="单次静态批上限（请求数）")
    ap.add_argument("--load-seconds", type=float, default=180.0, help="每个负载点时长")
    ap.add_argument("--ceiling-seconds", type=float, default=60.0)
    ap.add_argument("--idle-seconds", type=float, default=10.0, help="每次静置 ≥8 s")
    ap.add_argument("--lambda-order", choices=["random", "listed"], default="random",
                    help="λ 的执行顺序。默认 random：顺序扫会让卡温一路爬升，"
                         "把热漂移混进 λ 的效应里；随机化解耦，且逐点记录温度便于事后核对")
    ap.add_argument("--point-cooldown-s", type=float, default=20.0,
                    help="λ 点之间的冷却秒数，压低热漂移（默认 20 s）")
    ap.add_argument("--floor-decay-s", type=float, default=90.0,
                    help="进程退出后先衰变这么久再取地板窗口。卡刚跑完高负载时"
                         "功率要几十秒才回落到真正的地板；默认 90 s。"
                         "设成 1 就复现 2026-09 那次把 62 W 读成地板的事故")
    ap.add_argument("--sampling-interval", type=float, default=0.1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20260101,
                    help="Poisson 到达的随机种子（可复现）")
    ap.add_argument("--trace", default=DEFAULT_TRACE)
    ap.add_argument("--trace-offset-h", type=float, default=0.0)
    ap.add_argument("--trace-interval-s", type=float, default=DEFAULT_TRACE_INTERVAL_S)
    # ---- 策略对照 ----
    ap.add_argument("--policies", default="blind_full_batch,carbon_aware")
    ap.add_argument("--policy-lambdas", default="auto",
                    help="auto = λ=4 与最接近 λ* 的负载点；all = 全部负载点；"
                         "也可给逗号分隔的 λ 列表")
    ap.add_argument("--policy-batch", type=int, default=0,
                    help="策略窗口的满批（请求数）；0 = 用 --max-batch")
    ap.add_argument("--policy-horizon-h", type=float, default=0.0,
                    help="模拟视界（小时）；0 = auto（按 --policy-windows-target 反推）")
    ap.add_argument("--policy-windows-target", type=float, default=12.0)
    ap.add_argument("--policy-min-horizon-h", type=float, default=1.0)
    ap.add_argument("--policy-max-horizon-h", type=float, default=24.0)
    ap.add_argument("--policy-util", type=float, default=0.7,
                    help="压缩后真实到达率允许占吞吐上限的比例")
    ap.add_argument("--max-compression", type=float, default=240.0,
                    help="压缩因子上限（与仓库既有闭环实验同量级）")
    ap.add_argument("--max-windows", type=int, default=400,
                    help="单次策略跑允许的最大窗口数，超过就跳过并记录原因")
    ap.add_argument("--deadline-h", type=float, default=6.0,
                    help="请求最大等待（**模拟**小时）；两条策略都受此约束。"
                         "默认 6 h 与 serve_closed_loop 的 D=6h（README §3 的活环配置）"
                         "一致：这个 D 下满批会先形成，截止期不会抢在批之前触发")
    ap.add_argument("--carbon-q", type=float, default=0.35)
    ap.add_argument("--worker-timeout-s", type=float, default=3600.0)
    ap.add_argument("--gateable-split-w", type=float, default=0.0,
                    help="可门控/活跃的切分阈值；0 = 用实测地板与服务态空闲的中点"
                         "（canonical.GATEABLE_SPLIT_W 是仓库登记的同口径值）")
    # ---- σ 预测（只在 --dry-run 且本机没有仓库时需要显式给）----
    ap.add_argument("--predict-p-idle-w", type=float, default=0.0)
    ap.add_argument("--predict-delta-e-j-per-tok", type=float, default=0.0)
    ap.add_argument("--predict-ceiling-tok-s", type=float, default=0.0)
    ap.add_argument("--predict-coldstart-s", type=float, default=0.0)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--dry-run", action="store_true",
                    help="不做 GPU 工作；打印计划与 σ(λ) 的算术预测"
                         "（可在无 GPU 机器上跑）")
    # ---- worker 子进程入口（父进程内部使用）----
    ap.add_argument("--worker", choices=["persistent", "one-shot"], default=None,
                    help=argparse.SUPPRESS)
    ap.add_argument("--n-req", type=int, default=0, help=argparse.SUPPRESS)
    return ap


def resolve_backend(requested: str, modules: dict, strict: bool) -> str:
    """后端解析：**显式请求不可用就响亮失败**（不静默回退）。"""
    if requested == "vllm":
        if not modules["vllm"]:
            raise SystemExit(
                "--backend vllm 被显式请求，但本机 import 不到 vllm。**不静默回退**到 "
                "transformers——那会让你以为测的是 continuous batching。请装 vllm，"
                "或显式改用 --backend transformers（并接受静态批的简化）。")
        return "vllm"
    if requested == "transformers":
        if not (modules["torch"] and modules["transformers"]):
            raise SystemExit("--backend transformers 被显式请求，但本机缺 "
                             "torch/transformers。**不静默回退**。")
        return "transformers"
    if modules["vllm"]:                     # auto
        print("[backend] auto → vllm（本机可导入 vllm）", flush=True)
        return "vllm"
    if modules["torch"] and modules["transformers"]:
        print("[backend] auto → transformers（本机无 vllm；静态批路径）", flush=True)
        return "transformers"
    if strict:
        raise SystemExit(
            "本机既没有 vllm 也没有 torch+transformers——本脚本要跑在**有 GPU 的远端"
            "机器**上。若只想看计划与算术预测，用 --dry-run。")
    return "transformers（本机不可用，仅用于打印计划）"


def _parse_lambdas(spec: str) -> list[float]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if part:
            out.append(float(part))
    if not out:
        raise SystemExit("--lambdas 为空")
    return sorted(out)


def _select_policy_lambdas(spec: str, lambdas: list[float], p_idle_W: float,
                           delta_e_ref: float) -> list[float]:
    """默认只跑两个点（E1 的最低要求）：λ=4 与最接近 λ* 的负载点。

    λ* = P_idle/Δe_ref 由本轮**实测**得出，不是外部常量。跑全部点用
    `--policy-lambdas all`。
    """
    key = spec.strip().lower()
    if key == "all":
        return list(lambdas)
    if key == "auto":
        lam_star = p_idle_W / delta_e_ref
        nearest = min(lambdas, key=lambda x: abs(x - lam_star))
        pts = sorted({REPO_LOW_LOAD_LAM, nearest})
        return [p for p in pts if p in lambdas] or [nearest]
    return _parse_lambdas(spec)


def main(argv: list[str] | None = None) -> int:
    # --- 控制台编码守卫（Windows GBK）---
    # Windows 控制台默认 GBK，而下面的汇总里有 GBK 编不出的字符（✓ ✗ ⚠️ ⇒ − Δ̄ 之类），
    # 直接写 stdout 会抛 UnicodeEncodeError —— **算完了却打不出来**，且只在本地复现
    # （远端是 UTF-8）。见 tests/test_console_encoding.py。
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)

    # worker 子进程入口：主参数解析后立刻分流（父/子参数同构）
    if args.worker:
        return _worker_main(args)

    if args.policy_batch <= 0:
        args.policy_batch = args.max_batch
    lambdas = _parse_lambdas(args.lambdas)
    modules = _modules_present()
    backend = resolve_backend(args.backend, modules, strict=not args.dry_run)
    # 子进程要拿到**已解析**的后端名（否则 auto 在子进程里会落到 transformers）
    args.backend = backend if "（" not in backend else args.backend

    if args.dry_run:
        return do_dry_run(args, lambdas, backend, modules)

    started = datetime.now(timezone.utc)
    print("=" * 88)
    print(f"σ(λ) 相图（E1）  后端={backend}  模型={args.model}")
    print(f"  开始 {started.isoformat()}  输出 {args.out}")
    print("=" * 88, flush=True)

    carbon = load_trace(args.trace)
    gpus = _gpu_list()
    sampler = Sampler(interval=args.sampling_interval, gpu=args.gpu)
    sampler.start()
    rows: list[dict] = []

    # [1] 地板探针：此刻还没有任何进程建立 CUDA 上下文
    #
    # ⚠️ 但"没有上下文"不等于"卡是凉的"。2026-09 第三次踩到同一个坑：
    # 上一次实验刚被中止，卡还在衰变（实测 55.5 W），于是首测地板读成 **53.63 W**
    # （真实 ~46–48 W）。这个值会进策略账目（待机项 = P_floor × 视界），
    # 直接把 λ=4 策略对照的每 token 能量抬上去。
    # 因此**开跑前先等一次衰变**——与进程退出后的地板口径完全一致。
    print(f"\n[地板] 开始前先等 {args.floor_decay_s:.0f} s 衰变"
          f"（卡可能刚被上一次实验用过）", flush=True)
    time.sleep(args.floor_decay_s)
    print("[地板] 无 CUDA 上下文静置", flush=True)
    floor_pre = _idle_window(sampler, args.idle_seconds)
    print(f"       中位 {floor_pre['median_W']:.2f} W（n={floor_pre['n']}，"
          f"min {floor_pre.get('min_W', float('nan')):.2f} W）", flush=True)

    # [2] 常驻 worker：服务态空闲 → 上限 → 负载点
    print("\n[常驻 worker] 加载模型…", flush=True)
    t_worker0 = time.time()
    worker = PersistentWorker(_worker_argv(args, "persistent"),
                              timeout_s=args.worker_timeout_s)
    print(f"       就绪用 {time.time() - t_worker0:.1f} s（含冷启动；"
          f"它在每个策略窗口里都要重付一次）", flush=True)

    # 预热：扔掉前几个批（CUDA graph / allocator 的首次开销不属稳态）
    for _ in range(2):
        worker.gen(args.max_batch)
    print("[常驻 worker] 预热完成", flush=True)

    # ⚠️ 服务态空闲**不需要**"等它降温"——它由配置决定，不由热历史决定。
    # 实测两轮（同一台卡、同一脚本）：加不加衰变，读数都是 71.19 / 73.20 W，
    # 与 `eval/canonical.py` 的 68.98 W、E4 会话标定的 66.65 W 差 4–6 W。
    # 原因是**分配状态不同**：本脚本的常驻 worker 为 max_batch=256 预留了 KV cache
    # 并刚跑过满批预热，而 E4 的标定子进程只把权重载在卡上、不预留大 KV。
    # 因此：
    #   · 本脚本内部的 Δe 与 E/N 是**自洽**的（P_idle 与负载点同一个 worker、同一配置）；
    #   · 但**跨脚本**比较服务态空闲时必须说明配置，否则会以为是漂移或 bug。
    # 衰变仍然保留（对地板那一侧是必须的，见 remote/probe_power_decay.py），
    # 只是它不是这里读数差异的原因。
    time.sleep(args.floor_decay_s)
    p_idle_meas = _idle_window(sampler, args.idle_seconds)
    p_idle = p_idle_meas["median_W"]
    print(f"[服务态空闲] 中位 {p_idle:.2f} W（均值 {p_idle_meas['mean_W']:.2f}，"
          f"n={p_idle_meas['n']}，预热后已衰变 {args.floor_decay_s:.0f} s）", flush=True)
    rows.append({"kind": "idle_serving", "p_idle_W": p_idle,
                 "mean_W": p_idle_meas["mean_W"], "n": p_idle_meas["n"],
                 "seconds": args.idle_seconds})

    ceiling = run_ceiling(args, worker, sampler, p_idle)
    rows.append(ceiling)
    delta_e_ref = ceiling.get("delta_e_J_per_tok", float("nan"))
    ceiling_tok_s = ceiling.get("tok_per_s", float("nan"))
    if not _isnum(delta_e_ref) or delta_e_ref <= 0:
        raise SystemExit("上限点的 Δe 测不出来（负载段样本不足？）——"
                         "检查 --ceiling-seconds 与 nvidia-smi 采样")

    # λ 的**执行顺序**：默认按种子随机，而不是升序。
    #
    # 动机（外部评审提出，确实成立）：顺序扫 λ 时卡温一路爬升，功率随温度漂移，
    # 于是"λ 越大功率越高"里混进了热效应。随机化把热漂移从 λ 的效应里解耦；
    # 同时逐点记录温度（见 run_load_point），事后可以直接看漂移有多大。
    sweep_lams = list(lambdas)
    if args.lambda_order == "random":
        random.Random(args.seed).shuffle(sweep_lams)
        print(f"\n[顺序] λ 执行顺序已按种子 {args.seed} 随机化："
              f"{[int(x) for x in sweep_lams]}", flush=True)
    else:
        print(f"\n[顺序] λ 按给定顺序执行（--lambda-order listed）："
              f"{[int(x) for x in sweep_lams]}", flush=True)
    rows.append({"kind": "lambda_order", "order": sweep_lams,
                 "mode": args.lambda_order, "seed": args.seed,
                 "point_cooldown_s": args.point_cooldown_s})

    for i, lam in enumerate(sweep_lams):
        if i and args.point_cooldown_s > 0:
            time.sleep(args.point_cooldown_s)      # 点间冷却，压低热漂移
        rows.append(run_load_point(args, lam, worker, sampler, p_idle, delta_e_ref))

    # [3] 常驻 worker 退出 → 地板复测（策略折算用的 P_floor 必须来自进程退出后）
    #
    # ⚠️ 必须先让卡**衰变**再取窗口。2026-09 的真机事故：这里原本只 sleep 1.0 s
    # 就开始取中位，而卡刚跑完 ~300 W 的负载，于是"地板"读成 **62.32 W**（真实
    # 进程退出地板约 46 W），并把这个偏高的值一路带进"可门控/活跃"的切分阈值
    # （66.26 W）与策略折算。热卡的功率被当成了地板——这是把"工具/协议的问题
    # 当成世界的属性"的又一例。
    worker.quit()
    time.sleep(args.floor_decay_s)
    print("\n[地板] 常驻 worker 退出后经 "
          f"{args.floor_decay_s:.0f} s 衰变，再静置（这就是「可门控」的那一簇）",
          flush=True)
    floor_post = _idle_window(sampler, args.idle_seconds)
    p_floor = floor_post["median_W"]
    print(f"       中位 {p_floor:.2f} W（n={floor_post['n']}，"
          f"min {floor_post.get('min_W', float('nan')):.2f} W）", flush=True)
    rows.append({"kind": "floor_after_exit", "p_floor_W": p_floor,
                 "mean_W": floor_post["mean_W"], "n": floor_post["n"],
                 "min_W": floor_post.get("min_W"),
                 "decay_s": args.floor_decay_s,
                 "seconds": args.idle_seconds})
    for r in rows:
        if r.get("kind") in ("load", "ceiling"):
            r["p_floor_probe_W"] = p_floor

    # 可门控/活跃的切分阈值：默认取**实测**地板与服务态空闲的中点。
    # 仓库登记的同口径值是 canonical.GATEABLE_SPLIT_W，它必须落在
    # (地板, 仅建上下文的最低功率) 之间（tests/test_gateable_split.py 守卫）。
    # 本脚本现场实测两端，故取中点；产物里的 gateable_split_W 记录了实际用了什么。
    split_W = (args.gateable_split_w if args.gateable_split_w > 0
               else 0.5 * (p_floor + p_idle))
    print(f"[切分] 可门控/活跃阈值 = {split_W:.2f} W"
          f"（实测地板 {p_floor:.2f} 与服务态空闲 {p_idle:.2f} 的中点）", flush=True)

    # [4] pilot：一次性 worker 服务一个满批 → 实测每窗口 ON 时长与门控上限
    print(f"\n[pilot] 一次性 worker 服务满批 {args.policy_batch} 请求"
          f"（实测每窗口 ON 时长，含冷启动）", flush=True)
    pilot_tokens, pilot_on_s = run_one_shot_worker(args, args.policy_batch)
    batch_tokens = args.policy_batch * args.tokens_per_req
    lam_gate = batch_tokens / pilot_on_s
    print(f"       产出 {pilot_tokens} token，ON {pilot_on_s:.2f} s"
          f" ⇒ 门控可达上限 λ_gate ≈ {lam_gate:.0f} tok/s", flush=True)
    time.sleep(1.0)
    floor_pilot = _idle_window(sampler, args.idle_seconds)
    print(f"       pilot 后地板中位 {floor_pilot['median_W']:.2f} W"
          f"（与退出复测 {p_floor:.2f} 相差 "
          f"{floor_pilot['median_W'] - p_floor:+.2f} W）", flush=True)

    # [5] 策略对照
    policy_lams = _select_policy_lambdas(args.policy_lambdas, lambdas,
                                         p_idle, delta_e_ref)
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    print(f"\n[策略] 点：{', '.join(f'{x:g}' for x in policy_lams)} tok/s；"
          f"策略：{', '.join(policies)}", flush=True)
    for lam in policy_lams:
        plan = plan_policy(lam, args, ceiling_tok_s, pilot_on_s)
        if plan.get("feasible") is not True:
            reason = plan.get("reason", "未知")
            print(f"  [skip] λ={lam:g}：{reason}", flush=True)
            rows.append({"kind": "policy_skipped", "lam_target": lam,
                         "reason": reason, "plan": plan, "measured": None,
                         "note": "如实跳过；**不**改小参数让它跑得通"})
            continue
        print(f"  λ={lam:g}：视界 {plan['horizon_h']:.2f}h  压缩 "
              f"{plan['compression']:.0f}×（受限于 {plan['compression_limited_by']}）"
              f"  预计窗口 {plan['windows_est']:.0f}  墙钟 "
              f"{plan['wall_s'] / 60:.0f} min/策略 × {len(policies)} 条 = "
              f"{plan['wall_s'] * len(policies) / 60:.0f} min", flush=True)
        for pol in policies:
            rows.append(run_policy(args, pol, lam, float(plan["compression"]),
                                   plan["horizon_h"] * 3600.0, p_floor, split_W,
                                   carbon, sampler))

    sampler.stop()
    time.sleep(0.3)
    if len(sampler.samples) < 100:
        raise SystemExit(f"功率采样严重不足（{len(sampler.samples)} 点，"
                         f"nvidia-smi 失败 {sampler.errors} 次）")

    finished = datetime.now(timezone.utc)
    doc = {
        # ---- 自描述头部（EXPERIMENTS.md 通用协议 4；缺字段应被分析脚本拒绝）----
        "model": args.model,
        "backend": backend,
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "load_type": "poisson_arrivals",
        "gpu_indices": [args.gpu],
        "gpus_visible": gpus,
        "sampling_hz": 1.0 / args.sampling_interval,
        "rows": rows,
        # ---- 配置与口径（复现所需的一切）----
        "config": {
            "lambdas": lambdas, "tokens_per_req": args.tokens_per_req,
            "max_batch": args.max_batch, "policy_batch": args.policy_batch,
            "concurrency": args.concurrency,
            "load_seconds": args.load_seconds,
            "ceiling_seconds": args.ceiling_seconds,
            "idle_seconds": args.idle_seconds,
            "sampling_interval_s": args.sampling_interval,
            "seed": args.seed, "policies": policies,
            "policy_lambdas": policy_lams,
            "policy_horizon_h": args.policy_horizon_h,
            "policy_windows_target": args.policy_windows_target,
            "policy_util": args.policy_util,
            "max_compression": args.max_compression,
            "max_windows": args.max_windows,
            "deadline_h": args.deadline_h, "carbon_q": args.carbon_q,
            "trace": args.trace, "trace_offset_h": args.trace_offset_h,
            "trace_interval_s": args.trace_interval_s,
            "arrival_model": "poisson_request_granular",
        },
        "measurements": {
            "p_idle_W": p_idle, "p_idle_mean_W": p_idle_meas["mean_W"],
            "p_idle_basis": "模型常驻显存、进程活着、不干活；静置中位",
            "p_floor_pre_W": floor_pre["median_W"],
            "p_floor_post_exit_W": p_floor,
            "p_floor_after_pilot_W": floor_pilot["median_W"],
            "p_floor_basis": "常驻 worker 退出后（无 CUDA 上下文）静置中位",
            "gateable_split_W": split_W,
            "gateable_split_basis": ("实测地板与服务态空闲的中点；仓库登记的同口径值"
                                     "见 eval/canonical.py 的 GATEABLE_SPLIT_W"),
            "delta_e_ref_J_per_tok": delta_e_ref,
            "delta_e_ref_basis": f"上限点（满批 {args.max_batch} 背靠背）",
            "ceiling_tok_s": ceiling_tok_s,
            "pilot_on_s_per_window": pilot_on_s,
            "gating_ceiling_tok_s": lam_gate,
            "gating_ceiling_basis": "满批 token / 每窗口真实 ON 时长（含冷启动）",
        },
        "thresholds": {"loaded_sample_W": LOADED_SAMPLE_THR_W, "margin_s": MARGIN_S},
        "derived_quantities": [
            "σ（可优化/可搬移份额）由 eval/sigma_curve.py 从实测 P_idle/Δe 或两策略"
            "账目导出；本产物只写直测量（功率、token、窗口、碳强度），不写结论",
            "optimizable_share_* = Δe/(P_idle/λ+Δe)（本仓库口径）；"
            "idle_share_* = 其补集（EXPERIMENTS.md E1 判据的字面式）",
        ],
        "limitations": [
            "GPU-only：nvidia-smi 读整卡，**不含主机**（CPU/DRAM/NIC/盘）。"
            "门控期主机是否降载未测 ⇒ 一切 σ 与 gCO2 都是 GPU-only 上界（E2 的题目）",
            "transformers 路径是静态批，不是 continuous batching；--concurrency>1 是"
            "并发副本（共驻形态），也不是 continuous batching",
            "λ 外生常量、单租户单实例；占空比假设请求可缓冲",
            "只测 UK 单一电网轨迹（30 min 分辨率）；碳阈值为视界内分位数",
            "策略对照在高 λ 下受 λ_gate 限制（每窗口冷启动不可压缩）；跳过点已如实"
            "记入 rows（kind=policy_skipped）",
        ],
        "dry_run": False,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n" + "=" * 88)
    print("结果摘要")
    print("=" * 88)
    print(f"  P_idle(服务态)={p_idle:.2f} W   P_floor(退出后)={p_floor:.2f} W   "
          f"Δe_ref={delta_e_ref:.5f} J/tok   吞吐上限={ceiling_tok_s:.0f} tok/s")
    print(f"  λ* = P_idle/Δe_ref ≈ {p_idle / delta_e_ref:.0f} tok/s   "
          f"λ_gate ≈ {lam_gate:.0f} tok/s")
    print(f"  {'λ':>8}{'λ_real':>10}{'σ(实测口径)':>14}{'σ(Δe_ref)':>12}"
          f"{'E/N 实测':>11}{'E/N 模型':>11}")
    for r in rows:
        if r.get("kind") != "load":
            continue
        print(f"  {r['lam_target']:>8.0f}{r.get('tok_per_s', float('nan')):>10.1f}"
              f"{r.get('optimizable_share_realized', float('nan')):>14.4%}"
              f"{r.get('optimizable_share_batched', float('nan')):>12.4%}"
              f"{r.get('E_per_tok_measured', float('nan')):>11.3f}"
              f"{r.get('E_per_tok_model_batched', float('nan')):>11.3f}")
    print("\n  本地出表出图（本仓库的 σ(λ) 招牌图）：")
    print("    python scripts/fetch_results.py load_regime_a800.json")
    print("    python eval/sigma_curve.py")
    print(f"\n[write] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
