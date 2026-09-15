#!/usr/bin/env python3
"""E4：重复测量 + 单会话空闲标定 —— 让"精度声明"变成"统计声明"。

为什么需要这个脚本
------------------
本仓库几乎每个数字都是**单次运行**（`PAPER.md` §4.5 自陈）。同一逻辑状态的空闲
功率在不同会话里测到过 45.67 / 48.53 W（进程退出地板）与 68.98 / 66.79 W
（服务态空闲）——散布 2–3 W，即空闲基线的 3–4%。这个散布与会话、热状态、时钟状态
有关，**与被测配置无关**，因此单次运行的对照分辨不出小于 ~3% 的差异。

修法只有一个：对关键配置各跑 n ≥ 5 次独立运行（每次重启相关进程），并把
**全部空闲态在同一会话内**重新标定一遍。本脚本产出 `repeat.json`，本地
`eval/uncertainty.py` 从它的**逐次原始量**算 bootstrap / Student-t 置信区间，
并做会话内 vs 会话间的方差分解。

产出结构（自描述，供本地分析拒绝缺字段的产物）
--------------------------------------------
    model / started_utc / finished_utc / session_id / sampling_hz / n_repeats /
    seed / order / gpu_indices / load_type / lam / batches /
    carbon_ref / calibration{states{...每态全部原始样本}} / rows[每重复一行]

    · `order` 记录随机化后的重复顺序（含每个 grid 单元内部的 batch 顺序）与 seed，
      使"漂移 × 配置"的别名关系可事后审计。
    · `rows` **只存逐次原始量**（负载段功率、吞吐、Δe、J/token、gCO2/Mtok），
      绝不存预先平均过的值——CI 必须由本地分析自己重算。

标定为什么这样排序
------------------
要求是"同一会话内、固定顺序"地测四个空闲态：服务态空闲 → 进程退出地板 →
仅建上下文 → pre-context。这四个态在**一个进程内无法互相转换**（CUDA 上下文
一旦建立就撤不掉，见 `canonical.CONTEXT_RESIDUAL_W`），所以本脚本用一个
**自己从不建上下文的父进程**做采样者，让子进程分阶段扮演各状态
（父进程采样、子进程退出的做法与 `remote/measure_context_residual.py` 一致）：

    1. serving       子进程：建上下文 + 载模型，READY 后静置 → 服务态空闲
    2. exit_floor    子进程退出后继续采样 → 进程退出地板（唯一能回地板的方式）
    3. context_only  子进程：只建上下文 → 仅建上下文
    4. pre_context   父进程自身（已 import torch、**未建上下文**）静置

每个重复（grid 单元）另测**本重复自己的**服务态空闲与进程退出地板，这样
always-on / gated 的每 token 能量带有真实的会话间方差，而不是被一次标定钉死。

用法
----
    # 先看计划（不动 GPU，也不需要 GPU）
    python repeat_and_ci.py --dry-run
    # 真跑（远端 A800）
    python repeat_and_ci.py --n-repeats 5 --seed 20260101 \
        --out /root/autodl-tmp/lever_audit/repeat.json
    # 只跑 batch 网格（例如碳轨迹不在机器上时）
    python repeat_and_ci.py --units grid
    # 跨日期续跑同一个产物：每个会话各带一份同会话标定
    python repeat_and_ci.py --resume --out /root/autodl-tmp/lever_audit/repeat.json

本地分析（`eval/uncertainty.py`）读的是 `data/results/repeat_a800.json`，
而 `scripts/fetch_audit.py` 的 FILES 表里**目前没有** repeat.json 的映射
（本脚本不能改那个文件）。取回时要么在那里加一行

    ("/root/autodl-tmp/lever_audit/repeat.json",
     "data/results/repeat_a800.json"),

要么用 sftp/scp 手工拷成 `data/results/repeat_a800.json`。

本脚本**不 import torch**（除了被 spawn 的子进程模式），因此 --dry-run / --help
在没有 GPU、没装 torch 的机器上也能跑。
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import statistics
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# 测量链常量（`PAPER.md` §4.1 口径：nvidia-smi 100 ms 采样，负载段裁两端 0.5 s）
# ---------------------------------------------------------------------------

POWER_QUERY = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"]
GPU_QUERY = ["nvidia-smi", "--query-gpu=index,name,driver_version",
             "--format=csv,noheader,nounits"]
# 负载段判定阈值：与 `canonical.IDLE_THR_RAW_W` 同口径（100 W 以下视为空转样本）
IDLE_THR_W = 100.0
MARGIN_S = 0.5
J_PER_KWH = 3.6e6

MARK_READY = "@@READY@@"
MARK_RESULT = "@@RESULT@@"

SCRIPT = Path(__file__).resolve()
PROMPT = ("Explain in detail why the sky appears blue, covering Rayleigh scattering, "
          "the wavelength dependence of scattering cross-sections, the role of the "
          "solar spectrum, and why sunsets appear red. Be thorough.")
# ↑ 与 `remote/lever_audit_ext.py` 的 PROMPT_M（202 字符）逐字相同，
#   这样 Δe 与已入库的 batch 扫描（sweep_ext_a800.json）可比。

# 墙钟估计：**只用于 --dry-run 打印计划**，不是测量结果。
# 取值依据（本仓库已入库的产物，不是拍的）：
#   · 模型载入 ~25 s：冷启动 L0 fresh = 11.55 s（canonical.WAKE_TIERS）含解释器与
#     import，加上本脚本的 READY 前预热余量；
#   · 单个 batch 点 ~4.5 s：B=1 的 128 token 生成实测 2.56 s（sweep_ext_a800.json）
#     加上每点前的预热生成；
#   · closed-loop 一次 ~220 s：实测 real_s ≈ 185 s（closed_loop_a800.json）+ 冷启动。
EST_MODEL_LOAD_S = 25.0
EST_CTX_S = 6.0
EST_POINT_S = 4.5
EST_EXIT_S = 2.0
EST_CLOSED_LOOP_S = 0.0          # 0 = 由 horizon/compression 推出（推荐）
EST_CLOSED_LOOP_OVERHEAD_S = 25.0

CALIBRATION_ORDER = ["serving", "process_exit_floor", "context_only", "pre_context"]
CALIBRATION_LABEL = {
    "serving": "服务态空闲（CUDA 上下文 + 模型驻显存）",
    "process_exit_floor": "进程退出地板（无 CUDA 上下文）",
    "context_only": "仅建上下文（无模型）",
    "pre_context": "pre-context 空闲（已 import torch、未建上下文）",
}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# 采样
# ---------------------------------------------------------------------------


class PowerSampler:
    """100 ms nvidia-smi 采样线程（与 remote/lever_audit_ext.py 同实现）。"""

    def __init__(self, interval_s: float = 0.1):
        self.interval = interval_s
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            t = time.time()
            try:
                out = subprocess.run(POWER_QUERY, capture_output=True, text=True,
                                     timeout=5)
                self.samples.append(
                    (t, float(out.stdout.strip().splitlines()[0])))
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
        if self._th is not None:
            self._th.join(timeout=5)


def window(samples: list[tuple[float, float]], t0: float, t1: float,
           margin: float = MARGIN_S) -> dict:
    """切出 [t0+margin, t1-margin] 的采样窗，保留**全部原始样本**以便事后重算。

    t1 为 None 时取到最后一帧（子进程仍活着的情形）。
    """
    hi = t1 - margin if t1 is not None else float("inf")
    picked = [(t, v) for t, v in samples if t0 + margin <= t <= hi]
    vals = [v for _, v in picked]
    if not vals:
        return {"n": 0, "samples_W": []}
    loaded = [v for v in vals if v >= IDLE_THR_W] or vals
    return {
        "n": len(vals),
        "t0_epoch": picked[0][0], "t1_epoch": picked[-1][0],
        "median_W": statistics.median(vals),
        "mean_W": statistics.fmean(vals),
        "min_W": min(vals), "max_W": max(vals),
        "loaded_only_mean_W": statistics.fmean(loaded),
        "loaded_frac": len(loaded) / len(vals),
        "samples_W": vals,
    }


# ---------------------------------------------------------------------------
# 子进程模式：分阶段扮演各个状态（父进程负责采样）
# ---------------------------------------------------------------------------


def child_serving(model: str, hold_s: float) -> int:
    """建上下文 + 载模型，READY 后静置 hold_s。"""
    import torch
    from transformers import AutoModelForCausalLM

    torch.zeros(1, device="cuda:0")
    torch.cuda.synchronize()
    m = AutoModelForCausalLM.from_pretrained(
        model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    m.eval()
    sys.stdout.write(f"{MARK_READY} serving\n")
    sys.stdout.flush()
    time.sleep(hold_s)
    return 0


def child_context_only(hold_s: float) -> int:
    """只建 CUDA 上下文，不载模型。"""
    import torch

    torch.zeros(1, device="cuda:0")
    torch.cuda.synchronize()
    sys.stdout.write(f"{MARK_READY} context_only\n")
    sys.stdout.flush()
    time.sleep(hold_s)
    return 0


def child_grid(model: str, batches: list[int], settle_s: float, new_tokens: int,
               interval_s: float, session_id: str) -> int:
    """一个 grid 重复：载模型 → 自测服务态空闲 → 逐 batch 测负载段。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(
        model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    m.eval()

    sampler = PowerSampler(interval_s)
    out: dict = {"session_id": session_id, "model": model, "new_tokens": new_tokens,
                 "batch_order": batches, "points": [], "warnings": []}

    # 1) 本重复自己的服务态空闲基线（Δe 的基线必须用它，见 canonical 的四个空闲口径）
    sampler.start()
    t0 = time.time()
    time.sleep(settle_s)
    t1 = time.time()
    sampler.stop()
    idle = window(sampler.samples, t0, t1, margin=1.0)
    out["serving_idle"] = idle
    idle_w = idle.get("median_W")
    if idle_w is None:
        out["warnings"].append("服务态空闲没有采到样本")
        idle_w = float("nan")

    # 2) 逐个 batch 测负载段。顺序由父进程随机化（见 build_plan），避免漂移与配置别名。
    for b in batches:
        point: dict = {"batch": b}
        try:
            enc = tok([PROMPT] * b, return_tensors="pt", padding=True).to("cuda:0")
            n_in = int(enc["input_ids"].shape[1])
            # 预热：不参与计量，只把时钟/热状态推到位（不是取平均）
            with torch.no_grad():
                m.generate(**enc, max_new_tokens=8, do_sample=False,
                           pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize()
            sampler.start()
            pt0 = time.time()
            with torch.no_grad():
                gen = m.generate(**enc, max_new_tokens=new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize()
            pt1 = time.time()
            sampler.stop()
            n_new = int((gen.shape[1] - n_in) * b)
            st = window(sampler.samples, pt0, pt1, margin=MARGIN_S)
            load_w = st.get("loaded_only_mean_W")
            thr = n_new / max(pt1 - pt0, 1e-9)
            point.update({
                "tokens": n_new, "elapsed_s": pt1 - pt0, "tok_per_s": thr,
                "load_W": load_w, "loaded_frac": st.get("loaded_frac"),
                "load_window": st,
                "delta_e": (load_w - idle_w) / thr,
                "J_per_token": load_w / thr,
            })
            del gen, enc
        except Exception as e:                      # OOM 或任何生成失败：如实记录
            point["error"] = f"{type(e).__name__}: {e}"
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        out["points"].append(point)
        sys.stdout.write(f"    batch {b:>4}  {point.get('tok_per_s', float('nan')):>8.1f} tok/s"
                         f"  {point.get('load_W', float('nan')):>7.2f} W\n")
        sys.stdout.flush()

    out["ended_utc"] = utc()
    sys.stdout.write(MARK_RESULT + json.dumps(out, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


# ---------------------------------------------------------------------------
# 父进程侧：启动子进程、读到标记
# ---------------------------------------------------------------------------


def _pump(stream, sink: list) -> None:
    for line in stream:
        sink.append(line)


def _read_until(p: subprocess.Popen, prefix: str, timeout: float) -> str | None:
    """读到以 prefix 开头的一行为止。

    ⚠️ 必须用读线程 + 轮询，不能在主线程上直接 `readline()`：阻塞读无法被超时打断，
    一旦子进程卡住（模型下载、CUDA 初始化挂起）就是无限等待。`--unit-timeout-s`
    只有在超时**真的**生效时才有意义。
    子进程结束（EOF）或超时都返回 None，调用方负责收尸。

    ⚠️ 形参名为 `timeout`：三个调用点（标定 READY / 单元 READY / 单元 RESULT）都用
    `timeout=` 传参。此前定义写成 `timeout_s` 而调用用 `timeout=`，在真机第一次跑标定
    时就抛 `TypeError`（dry-run 不会走到这条路径，故未被离线测试发现）。
    """
    sink: list = []
    th = threading.Thread(target=_pump, args=(p.stdout, sink), daemon=True)
    th.start()
    deadline = time.time() + timeout
    seen = 0
    while time.time() < deadline:
        while seen < len(sink):
            line = sink[seen].strip()
            seen += 1
            if line.startswith(prefix):
                return line[len(prefix):].strip()
        if not th.is_alive() and seen >= len(sink):
            return None                     # 子进程已结束且没有该标记
        time.sleep(0.05)
    return None                             # 超时


def _reap(p: subprocess.Popen) -> int:
    """超时/异常路径下确保子进程不会挂着（否则它会一直占着显存）。"""
    if p.poll() is None:
        p.kill()
    try:
        return p.wait(timeout=30)
    except Exception:
        return -1


def _spawn(args: list[str]) -> subprocess.Popen:
    # stderr 交给父进程继承：远端日志里能直接看到子进程的报错
    return subprocess.Popen([sys.executable, str(SCRIPT)] + args,
                            stdout=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace")


def _gpu_indices() -> list[int]:
    try:
        out = subprocess.run(GPU_QUERY, capture_output=True, text=True, timeout=10)
        idx = []
        for line in out.stdout.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if parts and parts[0].isdigit():
                idx.append(int(parts[0]))
        return idx
    except Exception:
        return []


def _gpu_names() -> list[str]:
    try:
        out = subprocess.run(GPU_QUERY, capture_output=True, text=True, timeout=10)
        return [x.strip() for x in out.stdout.strip().splitlines()]
    except Exception:
        return []


def read_carbon_ref(trace: str) -> dict | None:
    """碳强度参考值（gCO2/kWh）——从轨迹文件读均值，缺失则返回 None。

    **不写死碳强度**：远端脚本无法 import 本地 `eval/canonical.py`，
    所以宁可标成"未测"也不填一个手抄常量。
    """
    p = Path(trace)
    if not p.exists():
        return None
    try:
        with p.open(encoding="utf-8-sig", newline="") as fh:
            vals = [float(r["carbon_intensity_gco2_kwh"]) for r in csv.DictReader(fh)]
    except Exception as e:
        return {"path": str(p), "error": f"{type(e).__name__}: {e}"}
    if not vals:
        return None
    return {"path": str(p), "n": len(vals), "mean_gco2_kwh": statistics.fmean(vals),
            "min_gco2_kwh": min(vals), "max_gco2_kwh": max(vals),
            "basis": "flat_reference_mean_over_whole_trace"}


# ---------------------------------------------------------------------------
# 阶段 0：同一会话内的四态标定（固定顺序，见模块 docstring）
# ---------------------------------------------------------------------------


def run_calibration(args, interval_s: float, session_id: str) -> dict:
    cal: dict = {
        "session_id": session_id,
        "started_utc": utc(),
        "order": list(CALIBRATION_ORDER),
        "sampling_interval_s": interval_s,
        "sampler": "parent_process_never_creates_cuda_context",
        "hold_s": args.settle,
        "floor_s": args.floor_s,
        "states": {},
    }
    sampler = PowerSampler(interval_s)

    # ---- 1) serving：子进程建上下文 + 载模型 ----
    print("[cal 1/4] 服务态空闲（子进程载模型，父进程采样）…", flush=True)
    sampler.start()
    p = _spawn(["--child", "serving", "--model", args.model,
                "--hold", str(args.settle)])
    ready = _read_until(p, MARK_READY, timeout=args.child_timeout_s)
    t_ready = time.time()
    rc = p.wait() if ready is not None else _reap(p)
    t_exit = time.time()
    cal["states"]["serving"] = window(sampler.samples, t_ready, t_exit, margin=1.0)
    cal["states"]["serving"].update(
        {"logical_state": CALIBRATION_LABEL["serving"], "child_returncode": rc,
         "child_ready": ready is not None, "hold_s": args.settle})
    if ready is None:
        cal["states"]["serving"]["warning"] = (
            "子进程未在 --child-timeout-s 内 READY，这个窗可能落在模型载入阶段，"
            "该值不得当作服务态空闲使用")

    # ---- 2) process_exit_floor：子进程退出后继续采样同一个会话 ----
    while time.time() < t_exit + args.floor_s:
        time.sleep(0.05)
    cal["states"]["process_exit_floor"] = window(
        sampler.samples, t_exit, t_exit + args.floor_s, margin=MARGIN_S)
    sampler.stop()
    cal["states"]["process_exit_floor"]["logical_state"] = \
        CALIBRATION_LABEL["process_exit_floor"]
    print(f"    服务态空闲 {cal['states']['serving'].get('median_W', float('nan')):.2f} W"
          f"   进程退出地板 "
          f"{cal['states']['process_exit_floor'].get('median_W', float('nan')):.2f} W",
          flush=True)

    # ---- 3) context_only ----
    print("[cal 2/4] 仅建上下文（子进程）…", flush=True)
    sampler.start()
    p = _spawn(["--child", "context_only", "--hold", str(args.settle)])
    ready = _read_until(p, MARK_READY, timeout=args.child_timeout_s)
    t_ready = time.time()
    rc = p.wait() if ready is not None else _reap(p)
    t_exit = time.time()
    cal["states"]["context_only"] = window(sampler.samples, t_ready, t_exit, margin=1.0)
    cal["states"]["context_only"].update(
        {"logical_state": CALIBRATION_LABEL["context_only"], "child_returncode": rc,
         "child_ready": ready is not None})
    if ready is None:
        cal["states"]["context_only"]["warning"] = (
            "子进程未在 --child-timeout-s 内 READY，该值不可信")
    # 再等一小段，确保采样覆盖到子进程退出后的地板（审计用，不作结论）
    while time.time() < t_exit + 3.0:
        time.sleep(0.05)
    sampler.stop()
    print(f"    仅建上下文 "
          f"{cal['states']['context_only'].get('median_W', float('nan')):.2f} W",
          flush=True)

    # ---- 4) pre_context：父进程自己（已 import torch、未建上下文） ----
    print("[cal 3/4] pre-context 空闲（父进程自身）…", flush=True)
    state: dict = {"logical_state": CALIBRATION_LABEL["pre_context"]}
    try:
        import torch
        state["torch_imported"] = True
        state["cuda_initialized"] = bool(torch.cuda.is_initialized())
        sampler.start()
        t0 = time.time()
        time.sleep(args.settle)
        t1 = time.time()
        sampler.stop()
        state.update(window(sampler.samples, t0, t1, margin=1.0))
        if state["cuda_initialized"]:
            state["warning"] = ("父进程已建 CUDA 上下文，这个态不是 pre-context —— "
                                "该值不得当作 pre-context 空闲使用")
    except Exception as e:
        state["error"] = f"{type(e).__name__}: {e}"
    cal["states"]["pre_context"] = state
    print(f"    pre-context {state.get('median_W', float('nan')):.2f} W", flush=True)

    cal["ended_utc"] = utc()
    print("[cal 4/4] 标定完成\n", flush=True)
    return cal


# ---------------------------------------------------------------------------
# 阶段 1：重复计划（随机化顺序）
# ---------------------------------------------------------------------------


def build_plan(args, rng: random.Random) -> list[dict]:
    """随机化重复顺序：单元顺序 + 每个 grid 单元内部的 batch 顺序。

    随机化是为了「漂移不与配置别名」——若总按 1→16→64→256 的顺序测，一次缓慢的
    热漂移就会系统性算进 batch 曲线里。种子与最终顺序都写进产物，可事后审计。
    """
    units: list[dict] = []
    for rep in range(args.n_repeats):
        units.append({"kind": "grid", "rep": rep})
    if "closed_loop" in args.units:
        for rep in range(args.n_repeats):
            units.append({"kind": "closed_loop", "rep": rep})
    if "grid" not in args.units:
        units = [u for u in units if u["kind"] != "grid"]
    rng.shuffle(units)
    for i, u in enumerate(units):
        u["unit_index"] = i
        if u["kind"] == "grid":
            u["batch_order"] = rng.sample(args.batches, len(args.batches))
            u["configs"] = [f"batch_{b}" for b in args.batches] + ["always_on", "gated"]
        else:
            u["configs"] = ["closed_loop"]
    return units


def estimate_unit_s(args, unit: dict) -> float:
    if unit["kind"] == "grid":
        return (args.est_model_load_s + args.settle
                + len(args.batches) * args.est_point_s
                + args.est_exit_s + args.floor_s)
    if args.est_closed_loop_s > 0:
        return args.est_closed_loop_s
    # 闭环的真实时长由它自己的时间模型决定：H_real = H_sim / 压缩比，
    # 再加解释器启动与两次模型载入的开销。**从本次参数推出**，不写死。
    return (args.est_closed_loop_overhead_s
            + args.horizon_h * 3600.0 / max(args.compression, 1e-9))


def load_resume_state(out: Path, args) -> tuple[dict, set]:
    """读回已有产物，算出哪些重复单元已经跑过（`--resume`）。

    为什么要能续跑：E4 要的是「进程重启 + 跨日期 + 随机顺序」的重复。一天之内跑完
    n=5 只测到短时噪声；跨日期的散布才是会话间方差的主体。续跑让同一个产物累积
    多个会话（每个会话各带自己的同会话四态标定），本地分析才能做真正的两级分解。
    """
    doc = json.loads(out.read_text(encoding="utf-8"))
    if doc.get("schema") != "repeat_and_ci/v1":
        raise SystemExit(f"{out} 不是本脚本的产物（schema={doc.get('schema')!r}）")
    if int(doc.get("n_repeats", -1)) != args.n_repeats:
        raise SystemExit(f"{out} 记的 n_repeats={doc.get('n_repeats')} 与本次 "
                         f"{args.n_repeats} 不一致——续跑必须用同一 n")
    if [int(b) for b in doc.get("batches", [])] != args.batches:
        raise SystemExit(f"{out} 记的 batches={doc.get('batches')} 与本次 "
                         f"{args.batches} 不一致——续跑必须用同一网格")
    if int(doc.get("seed", -1)) != args.seed:
        raise SystemExit(f"{out} 记的 seed={doc.get('seed')} 与本次 {args.seed} 不一致"
                         f"——换 seed 会换掉随机化顺序，续跑必须用同一 seed")
    if doc.get("lam") is not None and abs(float(doc["lam"]) - args.lam) > 1e-9:
        raise SystemExit(f"{out} 记的 lam={doc.get('lam')} 与本次 {args.lam} 不一致")
    # "已完成"只认 **rows**：行是测量的证据。`order` 只是调度记录，若两者不一致
    # （例如手工裁剪过产物），以行为准——否则会以为某个单元跑过而其实没有数据。
    done = {(r.get("unit_kind"), int(r["rep"]))
            for r in doc.get("rows", []) if r.get("rep") is not None
            and r.get("unit_kind")}
    unknown = sum(1 for r in doc.get("rows", []) if not r.get("unit_kind"))
    if unknown:
        print(f"[resume] 警告：{unknown} 行没有 unit_kind，无法判断其单元是否完成，"
              f"这些单元会被重跑")
    return doc, done


def print_dry_run(args) -> None:
    rng = random.Random(args.seed)
    full_plan = build_plan(args, rng)
    interval = 1.0 / args.sampling_hz
    done: set = set()
    existing = None
    if args.resume and Path(args.out).exists():
        try:
            existing, done = load_resume_state(Path(args.out), args)
        except SystemExit as e:
            print(f"[resume] {e}")
    plan = [u for u in full_plan if (u["kind"], u["rep"]) not in done]

    print("=" * 78)
    print("E4 误差棒实验 —— 计划（--dry-run：不触碰 GPU，也不产生任何产物）")
    print("=" * 78)
    print(f"  模型      {args.model}")
    print(f"  产物      {args.out}")
    print(f"  采样      nvidia-smi {args.sampling_hz:.0f} Hz（{interval * 1000:.0f} ms）"
          f"；负载段阈值 {IDLE_THR_W:.0f} W，两端各裁 {MARGIN_S} s")
    print(f"  重复      n = {args.n_repeats}，seed = {args.seed}")
    print(f"  单元      {','.join(args.units)}"
          f"（grid = batch 网格 + always-on + gated；closed_loop = 闭环总碳）")
    print(f"  batch     {args.batches}（每点 {args.new_tokens} 新 token，"
          f"prompt {len(PROMPT)} 字符，与 lever_audit_ext 同一 prompt）")
    print(f"  λ         {args.lam} tok/s（每 token 总能量的空闲项用 λ 摊）")
    if existing is not None:
        print(f"  续跑      已有产物含 {len(existing.get('rows', []))} 行、"
              f"{len(existing.get('sessions', []))} 个会话；"
              f"本次需补 {len(plan)} / {len(full_plan)} 个单元")

    print("\n【阶段 0：单会话四态标定（固定顺序，父进程采样、子进程分阶段）】")
    est_cal = args.est_model_load_s + args.settle + args.floor_s \
        + args.est_ctx_s + args.settle + args.settle
    for i, name in enumerate(CALIBRATION_ORDER, 1):
        print(f"  {i}. {name:<20} {CALIBRATION_LABEL[name]}")
    print(f"  子进程静置 {args.settle:.0f}s；进程退出后采样 {args.floor_s:.0f}s 取地板")
    print(f"  估计 {est_cal / 60:.1f} min")

    print(f"\n【阶段 1：{len(plan)} 个重复单元，随机顺序（seed={args.seed}）】")
    for u in plan:
        extra = (f"batch_order={u['batch_order']}" if u["kind"] == "grid"
                 else f"policy={args.policy}")
        print(f"  #{u['unit_index']:>2}  {u['kind']:<11} rep={u['rep']}  {extra}"
              f"   估计 {estimate_unit_s(args, u) / 60:.1f} min")
    total = est_cal + sum(estimate_unit_s(args, u) for u in plan)
    total += max(len(plan) - 1, 0) * args.unit_gap_s
    gap_note = ""
    if args.unit_gap_s:
        gap_note = (f"（含单元间间隔 {args.unit_gap_s:.0f} s × {max(len(plan) - 1, 0)}）")
    print(f"\n  合计估计墙钟 {total / 60:.0f} min（{total / 3600:.1f} h）{gap_note}")
    print("  注：估计值由本次参数推出（闭环 = 开销 + horizon/compression）与已入库墙钟"
          "（冷启动 11.55 s / B=1 生成 2.56 s），")
    print("      不是测量结果；可用 --est-model-load-s / --est-point-s /"
          " --est-closed-loop-s（0 = 按 horizon 推）覆盖。")
    print("\n  随机化的对象：单元顺序 + 每个 grid 单元内部的 batch 顺序。")
    print("  随机化写进产物的 order 字段（含 seed），使漂移与配置的别名关系可审计。")
    print("  跨日期重复：在不同日期用 --resume 续跑同一产物，每个会话各带一份"
          "同会话四态标定，")
    print("              本地分析据此做「会话内 vs 会话间」方差分解。")
    print("=" * 78)


def new_document(args, carbon_ref: dict | None, interval_s: float) -> dict:
    return {
        "schema": "repeat_and_ci/v1",
        "script": str(SCRIPT),
        "model": args.model,
        "campaign_id": uuid.uuid4().hex,
        "session_id": None,
        "started_utc": utc(),
        "finished_utc": None,
        "load_type": "static_batch_generate + closed_loop_scale_to_zero",
        "gpu_indices": _gpu_indices(),
        "gpu_info": _gpu_names(),
        "host": platform.node(),
        "platform": platform.platform(),
        "sampling_hz": args.sampling_hz,
        "sampling_interval_s": interval_s,
        "sampling_query": " ".join(POWER_QUERY),
        "load_phase_margin_s": MARGIN_S,
        "load_phase_threshold_W": IDLE_THR_W,
        "n_repeats": args.n_repeats,
        "seed": args.seed,
        "batches": args.batches,
        "lam": args.lam,
        "units_requested": args.units,
        "settle_s": args.settle,
        "floor_s": args.floor_s,
        "new_tokens": args.new_tokens,
        "prompt_chars": len(PROMPT),
        "carbon_ref": carbon_ref,
        "sessions": [],
        "calibration": None,
        "order": [],
        "rows": [],
    }


# ---------------------------------------------------------------------------
# 阶段 1：真跑
# ---------------------------------------------------------------------------


def _row_common(args, unit: dict, session_id: str, started: str) -> dict:
    return {"rep": unit["rep"], "unit_index": unit["unit_index"],
            "unit_kind": unit["kind"], "session_id": session_id,
            "started_utc": started, "ended_utc": utc(), "lam": args.lam,
            "model": args.model}


def _add_carbon(row: dict, carbon_ref: dict | None) -> None:
    j = row.get("J_per_token")
    if carbon_ref and carbon_ref.get("mean_gco2_kwh") and j is not None \
            and j == j:
        row["carbon_ref_gco2_kwh"] = carbon_ref["mean_gco2_kwh"]
        row["carbon_basis"] = carbon_ref["basis"]
        row["gco2_per_mtok"] = j * carbon_ref["mean_gco2_kwh"] / J_PER_KWH * 1e6
    else:
        row["carbon_ref_gco2_kwh"] = None
        row["carbon_basis"] = "not_measured (碳轨迹缺失)"
        row["gco2_per_mtok"] = None


def _error_rows(args, unit: dict, session_id: str, started: str, msg: str) -> list[dict]:
    rows = []
    for cfg in unit["configs"]:
        row = _row_common(args, unit, session_id, started)
        row.update({"config": cfg, "kind": "error", "error": msg,
                    "measured": False, "delta_e": None, "J_per_token": None,
                    "gco2_per_mtok": None})
        rows.append(row)
    return rows


def run_grid_unit(args, unit: dict, calib: dict, carbon_ref: dict | None,
                  interval_s: float, session_id: str) -> list[dict]:
    """一次 grid 重复 = 一个新进程：自测服务态空闲 + 逐 batch 负载段；
    父进程在该进程退出后采样，得到**本重复自己的**进程退出地板。"""
    started = utc()
    print(f"  [unit #{unit['unit_index']}] grid rep={unit['rep']} "
          f"batch_order={unit['batch_order']}", flush=True)
    p = _spawn(["--child", "grid", "--model", args.model,
                "--batches", ",".join(str(b) for b in unit["batch_order"]),
                "--settle", str(args.settle),
                "--new-tokens", str(args.new_tokens),
                "--sampling-hz", str(args.sampling_hz),
                "--session-id", session_id])
    payload_raw = _read_until(p, MARK_RESULT, timeout=args.unit_timeout_s)
    # 子进程刚打印结果、即将退出：此刻开始采样，才能覆盖"退出"这一瞬间
    sampler = PowerSampler(interval_s)
    sampler.start()
    rc = p.wait() if payload_raw is not None else _reap(p)
    t_exit = time.time()
    # ⚠️ 衰变段**只采样、不参与统计**。卡刚跑完最高 296 W 的负载，功率要几十秒才
    # 回落到真正的地板；此前窗口从 t_exit 直接开始且只有 8 s，于是"地板"读成
    # 49–51 W（会话静置标定 46.6 W），并把这个偏高的值带进门控节省的计算里。
    decay_end = t_exit + args.floor_decay_s
    while time.time() < decay_end:
        time.sleep(0.05)
    while time.time() < decay_end + args.floor_s:
        time.sleep(0.05)
    sampler.stop()
    floor = window(sampler.samples, decay_end, decay_end + args.floor_s,
                   margin=MARGIN_S)
    floor_warm = window(sampler.samples, t_exit, decay_end, margin=MARGIN_S)

    if payload_raw is None:
        msg = f"grid 子进程未产出结果（returncode={rc}）"
        print(f"    [warn] {msg}", flush=True)
        return _error_rows(args, unit, session_id, started, msg)
    payload = json.loads(payload_raw)

    idle = payload.get("serving_idle", {})
    idle_w = idle.get("median_W")
    floor_w = floor.get("median_W")
    calib_idle = calib["states"].get("serving", {}).get("median_W")
    calib_floor = calib["states"].get("process_exit_floor", {}).get("median_W")

    def _f(v):
        return float("nan") if v is None else float(v)

    print(f"    本重复服务态空闲 {_f(idle_w):.2f} W  进程退出地板 {_f(floor_w):.2f} W"
          f"（会话标定 {_f(calib_idle):.2f} / {_f(calib_floor):.2f} W）", flush=True)

    rows: list[dict] = []
    by_batch: dict[int, dict] = {}
    for pt in payload.get("points", []):
        b = int(pt["batch"])
        row = _row_common(args, unit, session_id, started)
        row.update({
            "config": f"batch_{b}", "kind": "delta_e", "batch": b,
            "measured": "error" not in pt,
            "worker_pid": p.pid,
            "p_idle_W": idle_w, "p_idle_source": "in_session_serving_idle",
            "p_idle_calibration_W": calib_idle,
            "p_floor_W": floor_w, "p_floor_source": "in_session_process_exit_settled",
            "p_floor_warm_W": floor_warm.get("median_W"),
            "p_floor_decay_s": args.floor_decay_s,
            "p_floor_calibration_W": calib_floor,
            "load_W": pt.get("load_W"), "loaded_frac": pt.get("loaded_frac"),
            "tok_per_s": pt.get("tok_per_s"), "tokens": pt.get("tokens"),
            "elapsed_s": pt.get("elapsed_s"),
            "delta_e": pt.get("delta_e"), "J_per_token": pt.get("J_per_token"),
            "load_samples_W": (pt.get("load_window") or {}).get("samples_W", []),
            "basis": "load_phase: J/token=P_active/thr, delta_e=(P_active-P_idle)/thr",
        })
        if calib_idle is not None and pt.get("tok_per_s") \
                and pt.get("load_W") is not None:
            row["delta_e_calib"] = (pt["load_W"] - calib_idle) / pt["tok_per_s"]
        else:
            row["delta_e_calib"] = None
        if "error" in pt:
            row["error"] = pt["error"]
        _add_carbon(row, carbon_ref)
        rows.append(row)
        by_batch[b] = row

    # always-on / gated：每 token 总能量 = 空闲项/λ + Δe(B)。两者都用**本重复自己**
    # 测到的基线，所以它们的逐次散布是真实的会话间散布，不是一次标定钉死的常数。
    ref_b = args.energy_batch if args.energy_batch in by_batch else (
        max(by_batch) if by_batch else None)
    de = by_batch[ref_b].get("delta_e") if ref_b is not None else None
    for cfg, base_w, basis in (
            ("always_on", idle_w, "always_on_at_lambda (P_idle/λ + Δe)"),
            ("gated", floor_w, "gated_process_exit_at_lambda (P_floor/λ + Δe)")):
        row = _row_common(args, unit, session_id, started)
        row.update({
            "config": cfg, "kind": "energy_per_token", "batch": ref_b,
            "measured": base_w is not None and de is not None,
            "p_idle_W": idle_w, "p_idle_source": "in_session_serving_idle",
            "p_idle_calibration_W": calib_idle,
            "p_floor_W": floor_w, "p_floor_source": "in_session_process_exit_settled",
            "p_floor_warm_W": floor_warm.get("median_W"),
            "p_floor_decay_s": args.floor_decay_s,
            "p_floor_calibration_W": calib_floor,
            "delta_e": de, "J_per_token": (base_w / args.lam + de)
            if (base_w is not None and de is not None) else None,
            "basis": basis,
        })
        _add_carbon(row, carbon_ref)
        rows.append(row)
    return rows


def run_closed_loop_unit(args, unit: dict, calib: dict,
                         carbon_ref: dict | None, session_id: str) -> list[dict]:
    """一次闭环总碳重复：spawn 已有的 remote/serve_closed_loop.py（它自己再 spawn
    worker 进程），取产物里的原始量，再用**本会话的进程退出地板**重算一遍待机项。"""
    started = utc()
    script = Path(args.closed_loop_script)
    work = Path(args.work_dir) / f"closed_loop_rep{unit['rep']}.json"
    work.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [unit #{unit['unit_index']}] closed_loop rep={unit['rep']} "
          f"policy={args.policy}", flush=True)
    if not script.exists():
        return _error_rows(args, unit, session_id, started,
                           f"闭环脚本不存在: {script}")
    cmd = [sys.executable, str(script), "--policy", args.policy,
           "--horizon-h", str(args.horizon_h), "--lam", str(args.lam),
           "--compression", str(args.compression), "--trace", str(args.trace),
           "--trace-offset-h", str(args.trace_offset_h), "--deadline-h",
           str(args.deadline_h), "--carbon-q", str(args.carbon_q),
           "--model", args.model, "--out", str(work)]
    log = work.with_suffix(".log")
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                              timeout=args.closed_loop_timeout_s)
    if proc.returncode != 0 or not work.exists():
        return _error_rows(args, unit, session_id, started,
                           f"闭环运行失败 rc={proc.returncode}（日志 {log}）")
    d = json.loads(work.read_text(encoding="utf-8"))
    # ⚠️ 键名必须是 `projected`：`remote/serve_closed_loop.py` 写的是
    #    {"measured": …, "projected": …}（折算到 H_sim 的那一份就是**修正后**公式）。
    #    此前这里写成 `d.get("projected_corrected", {})` —— 该键从不存在，于是拿到空 dict，
    #    在真机第一轮闭环单元上抛 KeyError('E_active_J')，白烧一次开机。
    #    现在改成：找不到就**响亮报错并列出产物实际有的键**，而不是静默用空 dict。
    pc = d.get("projected")
    if not isinstance(pc, dict) or "E_active_J" not in pc:
        return _error_rows(
            args, unit, session_id, started,
            "闭环产物缺少 projected.E_active_J（schema 不符）；"
            f"顶层键={sorted(d.keys())}，projected 键="
            f"{sorted(pc.keys()) if isinstance(pc, dict) else type(pc).__name__}")
    h_sim = float(d["horizon_h"]) * 3600.0
    on_real = float(pc.get("on_real_s", 0.0))
    idle_sim = max(h_sim - on_real, 0.0)
    tokens = float(d["tokens_served"])
    c_mean = float(d["carbon_mean"])
    e_active = float(pc["E_active_J"])
    e_idle_as_run = float(pc["E_idle_J"])
    gco2_as_run = float(pc["gco2"])
    # 该次运行自己用的地板：由产物反推（**不写死常量**），再做会话地板下的重算
    floor_as_run = e_idle_as_run / idle_sim if idle_sim > 0 else None
    gco2_active_only = gco2_as_run - e_idle_as_run * c_mean / J_PER_KWH
    floor_session = calib["states"].get("process_exit_floor", {}).get("median_W")
    if floor_session is None:
        # 标定失败时退回到该次运行自用的地板，并如实标注（不得静默用一个常数）
        floor_session = floor_as_run
        floor_source = "as_run_artifact (会话标定缺失)"
    else:
        floor_source = "session_calibration"
    if floor_session is None:
        return _error_rows(args, unit, session_id, started,
                           "既无会话地板也无可反推的运行地板，无法折算待机项")
    e_idle_session = floor_session * idle_sim
    e_total_session = e_active + e_idle_session
    gco2_session = gco2_active_only + e_idle_session * c_mean / J_PER_KWH

    row = _row_common(args, unit, session_id, started)
    row.update({
        "config": "closed_loop", "kind": "total_carbon",
        "measured": True, "policy": args.policy,
        "batch": None, "tokens": d["tokens_served"], "cycles": d["cycles"],
        "horizon_h": d["horizon_h"], "compression": d["compression"],
        "carbon_mean_gco2_kwh": c_mean,
        "duty": d.get("measured", {}).get("duty"),
        "p_floor_W": floor_session, "p_floor_source": floor_source,
        "p_floor_as_run_W": floor_as_run,
        "J_per_token": e_total_session / max(tokens, 1.0),
        "gco2_per_mtok": gco2_session / max(tokens, 1.0) * 1e6,
        "E_active_J": e_active, "E_idle_J": e_idle_session,
        "on_real_s": on_real, "gco2_active_only": gco2_active_only,
        "closed_loop_as_run": {
            "J_per_token": pc.get("J_per_token"),
            "gco2_per_mtok": pc.get("gco2_per_mtok"),
            "E_idle_J": e_idle_as_run, "floor_W": floor_as_run},
        "delta_e": None,
        "basis": "closed_loop_live (待机项按本会话 P_floor 重算)",
        "carbon_ref_gco2_kwh": c_mean,
        "carbon_basis": "closed_loop_live_power_weighted",
        "artifact": str(work),
    })
    print(f"    J/token {row['J_per_token']:.4f}  "
          f"gCO2/1Mtok {row['gco2_per_mtok']:.2f}  "
          f"（运行地板 {floor_as_run:.2f} W / 采用 {floor_session:.2f} W）",
          flush=True)
    return [row]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="E4：重复测量 + 同会话空闲标定（远端 A800）",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/repeat.json")
    ap.add_argument("--work-dir", default=None,
                    help="闭环中间产物目录（默认 --out 所在目录）")
    ap.add_argument("--n-repeats", type=int, default=5, help="每个配置的独立重复次数")
    ap.add_argument("--seed", type=int, default=20260101, help="随机化顺序的种子")
    ap.add_argument("--batches", default="1,16,64,256", help="batch 网格")
    ap.add_argument("--lam", type=float, default=4.0,
                    help="token 到达率（每 token 总能量的空闲项按它摊）")
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--settle", type=float, default=30.0,
                    help="每个空闲态的最短静置时间（通用协议要求 >=8 s）")
    ap.add_argument("--floor-s", type=float, default=30.0,
                    help="进程退出后采样地板的时间窗（衰变段之后才开始）")
    ap.add_argument("--floor-decay-s", type=float, default=90.0,
                    help="进程退出后先衰变这么久再开始地板窗口。卡刚跑完 ~300 W 负载时，"
                         "功率要几十秒才回到真正的地板；不给衰变时间就会把热卡读成地板"
                         "（2026-09 事故：地板读成 50.1 W 而会话静置标定是 46.6 W，"
                         "由此推出来的门控节省被压低了 5 个百分点）")
    ap.add_argument("--unit-cooldown-s", type=float, default=120.0,
                    help="单元之间的冷却秒数（默认 120 s）。单元内部有 floor-decay，"
                         "但单元之间若不留间隔，下一个单元的空闲读数会带着上一个单元的热历史"
                         "（实测 rep2/rep3 读成 77.0/73.4 W 与 50.3/49.5 W，"
                         "而冷启动的 rep1 是 67.2/46.9 W）")
    ap.add_argument("--sampling-hz", type=float, default=10.0)
    ap.add_argument("--units", default="grid,closed_loop",
                    help="要跑的单元类型：grid（batch 网格 + always-on + gated）"
                         "/ closed_loop（闭环总碳）")
    ap.add_argument("--energy-batch", type=int, default=0,
                    help="always-on / gated 用哪个 batch 的 Δe（默认取网格最大者）")
    ap.add_argument("--trace", default=str(SCRIPT.parent / "uk_2024_full.csv"))
    ap.add_argument("--trace-offset-h", type=float, default=0.0)
    ap.add_argument("--carbon-q", type=float, default=0.35)
    ap.add_argument("--horizon-h", type=float, default=24.0)
    ap.add_argument("--compression", type=float, default=240.0)
    ap.add_argument("--deadline-h", type=float, default=6.0)
    ap.add_argument("--policy", default="scale_to_zero",
                    choices=["scale_to_zero", "always_on_duty"])
    ap.add_argument("--closed-loop-script",
                    default=str(SCRIPT.parent / "serve_closed_loop.py"))
    ap.add_argument("--closed-loop-timeout-s", type=float, default=5400.0)
    ap.add_argument("--unit-timeout-s", type=float, default=3600.0,
                    help="一个 grid 单元的墙钟上限（超时则杀掉子进程并记 error 行）")
    ap.add_argument("--child-timeout-s", type=float, default=1800.0,
                    help="标定子进程 READY 之前的墙钟上限")
    ap.add_argument("--unit-gap-s", type=float, default=0.0,
                    help="单元之间的静置间隔（把重复摊到更长的时间上，暴露漂移）")
    ap.add_argument("--resume", action="store_true",
                    help="续跑已有产物：跳过已完成的 (单元, rep)，新增一个会话")
    ap.add_argument("--dry-run", action="store_true",
                    help="打印标定计划与重复计划（含估计墙钟），不触碰 GPU")
    # 仅 --dry-run 用的墙钟估计（见模块顶部的取值依据）
    ap.add_argument("--est-model-load-s", type=float, default=EST_MODEL_LOAD_S)
    ap.add_argument("--est-ctx-s", type=float, default=EST_CTX_S)
    ap.add_argument("--est-point-s", type=float, default=EST_POINT_S)
    ap.add_argument("--est-exit-s", type=float, default=EST_EXIT_S)
    ap.add_argument("--est-closed-loop-s", type=float, default=EST_CLOSED_LOOP_S,
                    help="闭环单元墙钟估计；0 = 按 horizon/compression 推（推荐）")
    ap.add_argument("--est-closed-loop-overhead-s", type=float,
                    default=EST_CLOSED_LOOP_OVERHEAD_S)
    # 子进程模式（父进程自己 spawn 时使用，不供人直接调用）
    ap.add_argument("--child", choices=["serving", "context_only", "grid"],
                    default=None, help=argparse.SUPPRESS)
    ap.add_argument("--hold", type=float, default=8.0,
                    help=argparse.SUPPRESS)
    ap.add_argument("--session-id", default=None, help=argparse.SUPPRESS)
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    args.batches = [int(x) for x in str(args.batches).split(",") if x.strip()]
    args.units = [x.strip() for x in str(args.units).split(",") if x.strip()]
    if args.work_dir is None:
        args.work_dir = str(Path(args.out).parent)
    # 入口校验放在派发之前：--dry-run 也必须校验，否则"计划"会静静地展示一个空计划
    if not args.batches:
        raise SystemExit("--batches 不能为空")
    bad_units = [u for u in args.units if u not in ("grid", "closed_loop")]
    if bad_units or not args.units:
        raise SystemExit(f"--units 只认 grid / closed_loop，收到 {bad_units or args.units}")
    if args.n_repeats < 1:
        raise SystemExit("--n-repeats 必须 >= 1（CI 至少要 n>=2，E4 要求 n>=5）")

    # ---- 子进程模式 ----
    if args.child == "serving":
        return child_serving(args.model, args.hold)
    if args.child == "context_only":
        return child_context_only(args.hold)
    if args.child == "grid":
        return child_grid(args.model, args.batches, args.settle, args.new_tokens,
                          1.0 / args.sampling_hz, args.session_id or uuid.uuid4().hex)

    # ---- 计划模式 ----
    if args.dry_run:
        print_dry_run(args)
        return 0

    interval_s = 1.0 / args.sampling_hz
    rng = random.Random(args.seed)
    full_plan = build_plan(args, rng)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # ---- 产物：新开一个 campaign，或续跑已有的 ----
    done: set = set()
    if args.resume and out.exists():
        doc, done = load_resume_state(out, args)
        print(f"[resume] 已有 {len(doc.get('rows', []))} 行 / "
              f"{len(doc.get('sessions', []))} 个会话；跳过 {len(done)} 个已完成单元")
        carbon_ref = doc.get("carbon_ref")
        if carbon_ref is None:
            carbon_ref = read_carbon_ref(args.trace)
    elif args.resume:
        raise SystemExit(f"--resume 指定的产物不存在: {out}")
    else:
        carbon_ref = read_carbon_ref(args.trace)
        doc = new_document(args, carbon_ref, interval_s)

    plan = [u for u in full_plan if (u["kind"], u["rep"]) not in done]
    if not plan:
        print(f"所有 {len(full_plan)} 个重复单元都已在产物中：{out}")
        print("（若要再加重复，请提高 --n-repeats 后 --resume，或换一个 --out）")
        return 0

    print("=" * 78)
    print("E4 重复测量 + 同会话标定")
    print("=" * 78)
    print(f"  campaign {doc['campaign_id'][:8]}  n={args.n_repeats}  seed={args.seed}"
          f"  λ={args.lam}  batch={args.batches}  units={args.units}")
    print(f"  碳轨迹: "
          f"{'无（gCO2 记为未测）' if not carbon_ref else carbon_ref.get('path')}")
    print(f"  本次要跑: {len(plan)} / {len(full_plan)} 个单元")
    order_desc = ", ".join("%s#%d" % (u["kind"], u["rep"]) for u in plan)
    print(f"  单元顺序: {order_desc}\n", flush=True)

    # ---- 本会话（= 本次调用）：先做同会话四态标定 ----
    session_id = uuid.uuid4().hex
    session = {"session_id": session_id, "started_utc": utc(), "ended_utc": None,
               "host": platform.node(), "calibration": None,
               "units_run": [f"{u['kind']}#{u['rep']}" for u in plan]}
    cal = run_calibration(args, interval_s, session_id)
    session["calibration"] = cal
    doc.setdefault("sessions", []).append(session)
    doc["session_id"] = session_id
    doc["calibration"] = cal
    _write(doc, out)

    # 标定失败就不要往下跑 6–10 小时：先如实报错。服务态空闲是 Δe 的口径基线；
    # 闭环单元还要用同会话的进程退出地板。
    st = cal.get("states", {})
    if not st.get("serving", {}).get("n"):
        raise SystemExit(f"标定失败：服务态空闲没有采到任何样本（检查 --model 与 "
                         f"nvidia-smi 是否可用）。产物已写到 {out}，但 rows 为空。")
    if any(u["kind"] == "closed_loop" for u in plan) \
            and not st.get("process_exit_floor", {}).get("n"):
        raise SystemExit(f"标定失败：进程退出地板没有采到任何样本，而闭环单元的待机项"
                         f"要用它。改用 --units grid，或先修好标定。产物：{out}")

    first_unit = True
    for unit in plan:
        # ⚠️ 单元之间也要冷却。2026-09 第四次踩同一族的坑：**单元内部**已经加了
        # 进程退出后的 90 s 衰变，但**单元与单元之间**没有间隔——上一个 grid 单元
        # 刚把卡推到 296 W 并退出，下一个单元的子进程立刻启动，于是它自测的
        # 服务态空闲与地板仍然偏高（实测 rep2/rep3：77.04/73.39 W 与 50.28/49.52 W，
        # 而会话静置标定是 66.94/46.61 W；rep1 因为在会话标定刚结束、卡还凉，读到 67.15/46.90）。
        # 冷却让每个重复都从相近的热状态起步，重复之间才可比。
        if not first_unit and args.unit_cooldown_s > 0:
            print(f"    [冷却] 单元之间等 {args.unit_cooldown_s:.0f} s"
                  f"（避免上一个单元的热历史进入本单元的空闲读数）", flush=True)
            time.sleep(args.unit_cooldown_s)
        first_unit = False
        t_start = time.time()
        if unit["kind"] == "grid":
            rows = run_grid_unit(args, unit, cal, carbon_ref, interval_s, session_id)
        else:
            rows = run_closed_loop_unit(args, unit, cal, carbon_ref, session_id)
        doc["rows"].extend(rows)
        doc["order"].append({
            "order_index": len(doc["order"]),
            "unit_index": unit["unit_index"], "kind": unit["kind"],
            "rep": unit["rep"], "session_id": session_id,
            "batch_order": unit.get("batch_order"),
            "configs": unit["configs"],
            "started_utc": rows[0]["started_utc"] if rows else None,
            "ended_utc": utc(), "duration_s": time.time() - t_start,
            "n_rows": len(rows),
        })
        # 每个单元落一次盘：6–10 h 的挂机实验不该因为最后一步崩溃丢掉全部重复
        _write(doc, out)
        print(f"    [write] {out}  已累计 {len(doc['rows'])} 行\n", flush=True)
        if args.unit_gap_s > 0:
            time.sleep(args.unit_gap_s)

    session["ended_utc"] = utc()
    doc["finished_utc"] = utc()
    _write(doc, out)

    print("=" * 78)
    print("汇总（逐次原始量，CI 由本地 eval/uncertainty.py 计算）")
    print("=" * 78)
    cfgs: dict[str, list[float]] = {}
    for r in doc["rows"]:
        v = r.get("delta_e") if r["kind"] == "delta_e" else r.get("J_per_token")
        if isinstance(v, (int, float)):
            cfgs.setdefault(r["config"], []).append(v)
    print(f"  {'配置':<14}{'n':>4}{'中位':>12}{'最小':>12}{'最大':>12}   口径")
    for k in [f"batch_{b}" for b in args.batches] + ["always_on", "gated", "closed_loop"]:
        v = cfgs.get(k)
        if not v:
            continue
        basis = "J/token (负载段)" if k.startswith("batch") else "J/token (含空闲项)"
        print(f"  {k:<14}{len(v):>4}{statistics.median(v):>12.4f}"
              f"{min(v):>12.4f}{max(v):>12.4f}   {basis}")
    print("\n  同会话空闲标定（本会话）:")
    for name in CALIBRATION_ORDER:
        s = cal.get("states", {}).get(name, {})
        print(f"    {name:<20}{s.get('median_W', float('nan')):>9.2f} W"
              f"  (n={s.get('n', 0)})")
    print(f"\n  历史会话数 {len(doc['sessions'])}，行数 {len(doc['rows'])}")
    print(f"\n[write] {out}")
    return 0


def _write(doc: dict, out: Path) -> None:
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
