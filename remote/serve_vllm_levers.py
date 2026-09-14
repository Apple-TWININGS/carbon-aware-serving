#!/usr/bin/env python3
"""E3 —— 真实服务栈（vLLM continuous batching）下的杠杆层级。

为什么要有这一条
----------------
`PAPER.md` 5.1 的层级表（「只有 batch 是一阶杠杆」）**全部测自静态批**：同 prompt、
同长度、`model.generate` 一次调用。生产服务用 continuous batching
（iteration-level scheduling），并发是靠「running 队列在序列完成时立即补入」达到的，
机制不同；而且三条在实践中最重要的精度杠杆——fp8/int8 权重、KV-cache 量化、
speculative decoding——那套扫描**根本没测**。本脚本在真服务栈上重跑整张表，并把三条补上。

API 选择（--help 里必须说清楚，见下方「API 选择」段）
---------------------------------------------------
用 **vLLM 的离线 `LLM.generate`**，不起 OpenAI 兼容 server。理由：
  1. **测量口径**：本仓库的口径是「围绕一次同步算力调用采 100 ms 功率样本」。
     离线 API 里 `generate` 的进出就是负载窗口的两端。走 HTTP server 时窗口边界落在
     客户端，服务端排队与网络抖动会被算进吞吐，而那不是 GPU 负载。
  2. **可比性**：静态批扫描（`remote/lever_audit_ext.py`）是同一种形状——一次调用一批
     请求、一个负载窗口。两者差别只在调度器：静态批一次跑完固定 batch，vLLM 按
     `max_num_seqs` 维持 running 队列、序列完成即补入（每行请求长度带确定性抖动，
     所以批组合真的在变，不是「一次静态批换了个名字」）。
  3. 没有额外进程/端口/客户端依赖，远端调试面更小。
**它测不到什么**（如实写进产物）：真实到达过程（Poisson/突发）、排队等待、TTFT 分布。
那些属于 E1（`remote/sweep_load_regime.py`）的范围。本脚本只测能量/吞吐/质量。

可比性契约（`--dry-run` 会原样打印）
-----------------------------------
    Δe = (P_load - P_idle) / throughput        [J/token]

  * `P_load`：负载窗口内 **>= 100 W** 样本的均值，窗口两端各裁 **0.5 s**
    （与 `remote/lever_audit_ext.py` 逐字同口径）。
  * `P_idle`：**本会话实测的服务态空闲**（引擎已加载、无在途请求），写进 `header.idle_W`。
    **本脚本不写死该常量**——它随会话/卡变，写死正是本仓库反复踩过的坑。
  * `throughput`：vLLM **实际返回**的 token 数 / 窗口墙钟（不是「请求数 x 标称长度」）。
  * 每个配置同时记：tok/s、load_W、Δe、生成 token 数，以及**质量代理**——
    贪心输出与 bf16 基线在同样 prompts 上的逐位置一致率。
    **没有质量代理的能量「胜利」不算胜利。**

护栏
----
  * `--max-hours` 预算：每行之前检查，不够就干净收尾；未测的行照样写成
    `status=skipped_budget`（分析脚本会把它判成 **undecidable**，而不是「无影响」）。
  * 失败 / 不支持 / NaN / 垃圾输出**一律写成一行结果**（`status` + `error`），
    不丢行、不静默跳过。fp8 在 A800 上多半不支持——**那个「不支持」本身就是结果**。
  * `import vllm` 失败**直接非零退出**（码 3）。**绝不回退到 transformers**：
    回退会得到一张仍写着「vLLM」的静态批表，正是本实验要避免的错误。
  * 每写一行就落盘一次（`--out` 原子替换）。远端会话可能在几小时后断开，
    增量落盘保证拿到的是部分真数据，而不是空文件。

产物
----
自描述 JSON：`model` / `vllm_version` / `gpu_name` / `started_utc` / `load_type` /
`gpu_indices` / `sampling_hz` / `idle_W` / `contract` / `baseline` / `plan` / `rows`。
字段缺失会被 `eval/vllm_lever_summary.py` 拒绝加载（不给默认值）。

用法
----
    # 0) 任意机器（无 GPU、无 vLLM）先看网格与契约
    python remote/serve_vllm_levers.py --dry-run

    # 1) A800 真机（vLLM 装在远端环境里）
    python scripts/remote_run.py remote/serve_vllm_levers.py /root/autodl-tmp/lever_audit -- \\
        --model /root/autodl-tmp/models/Qwen2.5-7B-Instruct --max-hours 4 \\
        --out /root/autodl-tmp/lever_audit/vllm_levers.json

    # 2) 取回并与静态批并排
    python scripts/fetch_audit.py
    python eval/vllm_lever_summary.py
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# 常量（只放测量协议参数；物理常量一律不写死——空闲功率靠本会话实测）
# ---------------------------------------------------------------------------

POWER_CSV = ["nvidia-smi", "--query-gpu=power.draw,memory.used",
             "--format=csv,noheader,nounits"]
IDLE_THR_W = 100.0          # 与 remote/lever_audit_ext.py 同阈值：低于此值视为空转样本
MARGIN_S = 0.5              # 负载窗口两端各裁 0.5 s
SAMPLING_HZ = 10.0          # nvidia-smi 100 ms 采样

CONCURRENCIES = (1, 4, 16, 64, 128, 256)
OUT_LENS = (32, 128, 512)
BASE_CONCURRENCY = 16       # 与静态批扫描里非 batch 杠杆的 B=16 对齐
BASE_OUT_LEN = 128
BASE_PROMPT = "medium"

DEFAULT_MODEL = "/root/autodl-tmp/models/Qwen2.5-7B-Instruct"
DEFAULT_OUT = "/root/autodl-tmp/lever_audit/vllm_levers.json"

EXIT_OK, EXIT_USAGE, EXIT_NO_VLLM, EXIT_NO_CUDA, EXIT_ALL_FAILED = 0, 2, 3, 4, 5

# prompt 文本**逐字沿用**静态批扫描（28 / 202 / 1259 字符），
# 这样 prompt 长度杠杆的两张表才真的对齐。
PROMPT_S = "Explain why the sky is blue."
PROMPT_M = ("Explain in detail why the sky appears blue, covering Rayleigh scattering, "
            "the wavelength dependence of scattering cross-sections, the role of the "
            "solar spectrum, and why sunsets appear red. Be thorough.")
PROMPT_L = "You are writing a technical reference chapter. " + PROMPT_M * 6
PROMPTS = {"short": PROMPT_S, "medium": PROMPT_M, "long": PROMPT_L}

# 质量代理用的探针 prompt：必须彼此不同（同一 prompt 的重复输出无法暴露退化）。
QUALITY_PROMPTS = [
    "What is the capital of France?",
    "Explain why the sky is blue in one paragraph.",
    "Write a Python function that reverses a string.",
    "What is 17 multiplied by 23?",
    "Summarise the water cycle in three sentences.",
    "Name three differences between TCP and UDP.",
    "Translate 'good morning' into Japanese, Spanish, and German.",
    "Why does ice float on water?",
]

UNSUPPORTED_MARKERS = (
    "not supported", "unsupported", "not implemented", "no kernel", "only supported",
    "compute capability", "requires cuda", "requires sm", "sm89", "sm_89", "sm90",
    "not available", "cannot be used", "invalid quantization",
)

HELP_EPILOG = """\
API 选择（一句话）
  本脚本用 vLLM 的**离线 LLM.generate**，不起 OpenAI 兼容 server：离线调用与既有静态批
  扫描完全同形（一次调用 = 一个负载窗口 = 一份 100 ms 采样），所以 Δe 能与
  data/results/sweep_ext_a800.json 直接并排；HTTP server 会把客户端排队与网络抖动算进
  吞吐，而那不是 GPU 负载。代价是不测到达过程与延迟——那些归 E1。

可比性契约
  Δe = (P_load - P_idle) / throughput            [J/token]
  P_load     : 负载窗口内 >= 100 W 样本均值，两端各裁 0.5 s（同 lever_audit_ext.py）
  P_idle     : 本会话实测的服务态空闲（引擎已加载、无在途请求）——不写死常量
  throughput : vLLM 实际返回的 token 数 / 窗口墙钟
  质量代理   : 贪心输出与 bf16 基线的逐位置一致率；没有它的能量「胜利」不算胜利

退出码
  0 = 正常（含预算内提前收尾；失败行已写进产物）
  2 = 参数错误        3 = 无法 import vllm（绝不回退 transformers）
  4 = 没有可用 CUDA / nvidia-smi     5 = 一行都没跑成（产物仍会落盘）
"""


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _force_utf8_stdout() -> None:
    """Windows 控制台默认代码页装不下 Δ/≥ 这类字符；显式改 UTF-8，避免 --help 崩掉。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _finite(x) -> float | None:
    """JSON 必须是合法 JSON：非有限值一律记成 null（allow_nan=False 会直接抛）。"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _median(vals) -> float | None:
    v = [_finite(x) for x in vals]
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def gpu_indices(spec: str) -> list[int]:
    out = []
    for part in str(spec).replace(" ", "").split(","):
        if part:
            try:
                out.append(int(part))
            except ValueError:
                pass
    return out


def parse_int_list(spec: str) -> list[int]:
    return [int(x) for x in str(spec).replace(" ", "").split(",") if x]


def parse_str_list(spec: str) -> list[str]:
    return [x.strip() for x in str(spec).split(",") if x.strip()]


def classify_error(exc: BaseException) -> str:
    """区分「本硬件的 vLLM 不支持」与「真的跑挂了」。

    只是启发式；**原始错误文本永远原样记在 row['error'] 里**，所以判断错了也能人工复核。
    """
    msg = f"{type(exc).__name__}: {exc}".lower()
    if any(m in msg for m in UNSUPPORTED_MARKERS):
        return "unsupported"
    return "failed"


def write_artifact(path: str | Path, doc: dict) -> None:
    """原子写盘：先写 .tmp 再替换，避免远端断线留下半截 JSON。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False),
                   encoding="utf-8")
    tmp.replace(p)


# ---------------------------------------------------------------------------
# 功率采样：与既有扫描同口径
# ---------------------------------------------------------------------------

class Sampler:
    """100 ms nvidia-smi 采样器（口径逐字沿用 remote/lever_audit_ext.py）。"""

    def __init__(self, interval_s: float = 1.0 / SAMPLING_HZ):
        self.interval_s = interval_s
        self.samples: list[tuple[float, float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                line = subprocess.run(POWER_CSV, capture_output=True, text=True,
                                      timeout=5).stdout.strip().splitlines()[0]
                w, m = [float(x.strip()) for x in line.split(",")]
                self.samples.append((time.time(), w, m))
            except Exception:
                pass
            time.sleep(self.interval_s)

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def load_stats(self, t0: float, t1: float) -> dict:
        """负载段统计：两端各裁 MARGIN_S，只取 >= IDLE_THR_W 的样本求均值。"""
        lo, hi = t0 + MARGIN_S, t1 - MARGIN_S
        win = [p for p in self.samples if lo <= p[0] <= hi] or list(self.samples)
        w = [p[1] for p in win]
        mem = [p[2] for p in win]
        loaded = [v for v in w if v >= IDLE_THR_W] or w
        return {
            "loaded_only_mean_W": statistics.fmean(loaded) if loaded else None,
            "load_mean_W": statistics.fmean(w) if w else None,
            "loaded_frac": (len(loaded) / len(w)) if w else None,
            "load_samples": len(win),
            "loaded_samples": len(loaded),
            "mem_MiB": max(mem) if mem else None,
        }


def measure_idle_serving(sampler: Sampler, seconds: float) -> dict:
    """服务态空闲：引擎已加载、**无在途请求**。这就是 Δe 该减掉的 P_idle。"""
    sampler.start()
    time.sleep(seconds)
    sampler.stop()
    time.sleep(0.2)
    w = [p[1] for p in sampler.samples]
    if not w:
        return {"median_W": None, "mean_W": None, "n": 0}
    return {"median_W": statistics.median(w), "mean_W": statistics.fmean(w), "n": len(w)}


# ---------------------------------------------------------------------------
# 预算
# ---------------------------------------------------------------------------

class BudgetStop(Exception):
    """预算耗尽信号：用于从一层层循环里干净退出，而不是半截数据写进产物。"""


class FatalStop(Exception):
    """测量链本身失效（例如 nvidia-smi 采不到任何功率样本）：停下，别产出一张废表。"""


class Budget:
    """--max-hours 预算。估计值用实测自校准，避免第一版估计把整个扫描拖爆。"""

    def __init__(self, max_hours: float, est_point_s: float, est_engine_s: float):
        self.max_s = max(0.0, float(max_hours) * 3600.0)
        self.t0 = time.time()
        self.est_point_s = float(est_point_s)
        self.est_engine_s = float(est_engine_s)
        self.point_costs: list[float] = []
        self.engine_costs: list[float] = []
        self.n_skipped = 0

    def elapsed_s(self) -> float:
        return time.time() - self.t0

    def remaining_s(self) -> float:
        return self.max_s - self.elapsed_s()

    def observe_point(self, dt: float) -> None:
        if math.isfinite(dt):
            self.point_costs.append(dt)
            self.est_point_s = statistics.median(self.point_costs[-5:])

    def observe_engine(self, dt: float) -> None:
        if math.isfinite(dt):
            self.engine_costs.append(dt)
            self.est_engine_s = statistics.median(self.engine_costs[-3:])

    def afford(self, engine_s: float, point_s: float) -> bool:
        return self.remaining_s() > engine_s + point_s + 10.0

    def as_dict(self) -> dict:
        return {"max_hours": self.max_s / 3600.0,
                "spent_h": self.elapsed_s() / 3600.0,
                "remaining_h": self.remaining_s() / 3600.0,
                "est_engine_s": self.est_engine_s,
                "est_point_s": self.est_point_s,
                "n_points_done": len(self.point_costs),
                "n_engines_done": len(self.engine_costs),
                "n_skipped": self.n_skipped}


# ---------------------------------------------------------------------------
# 计划：网格 + 基线
# ---------------------------------------------------------------------------

def engine_key(engine: dict) -> tuple:
    return (int(engine["max_num_seqs"]), engine["precision"],
            engine["kv_dtype"], engine["speculative"] or "none")


def describe_engine(engine: dict) -> str:
    return (f"seqs={engine['max_num_seqs']},prec={engine['precision']},"
            f"kv={engine['kv_dtype']},spec={engine['speculative'] or 'none'}")


def base_engine_dict() -> dict:
    return {"max_num_seqs": BASE_CONCURRENCY, "precision": "bfloat16",
            "kv_dtype": "auto", "speculative": None}


def base_point_dict() -> dict:
    return {"prompt": BASE_PROMPT, "out_len": BASE_OUT_LEN}


def concurrency_grid(args) -> list[int]:
    return parse_int_list(args.max_num_seqs) or list(CONCURRENCIES)


def out_len_grid(args) -> list[int]:
    return parse_int_list(args.out_lens) or list(OUT_LENS)


def build_plan(args) -> list[dict]:
    """按「预算先花在信息量最大的行上」排序：基线 -> 复现类 -> 并发 -> 精度 -> KV -> spec。

    这样即使 `--max-hours` 提前收尾，拿到手的也是「能复现论文判据」的那几条。

    **每个杠杆分组都自带它的基线点**（`reuse="baseline"` 的行直接从已测的基线行复制，
    不再占用 GPU 时间）。否则 fp8 KV、precision 这类分组只剩一个点，分析脚本算不出
    动态范围，只能判 undecidable —— 那会让「没测」看起来像「无影响」。
    """
    be, bp = base_engine_dict(), base_point_dict()
    plan: list[dict] = []

    def add(kind: str, label: str, engine: dict, point: dict, note: str = "",
            reuse: str | None = None) -> None:
        plan.append({"kind": kind, "label": label, "engine": dict(engine),
                     "point": dict(point), "note": note, "reuse": reuse})

    # 1) 基线引擎最先跑：质量参考输出 + header.idle_W 都在这一步产出
    add("concurrency", f"max_num_seqs={BASE_CONCURRENCY} (baseline)", be, bp,
        "基线行：质量代理的参考输出、本会话服务态空闲都在这一步测")
    # 2) 复现类杠杆（同一引擎，最便宜）：prompt 长度 + 生成长度
    add("prompt_len", f"prompt={BASE_PROMPT} (baseline)", be, bp,
        "prompt 长度杠杆的基线点（复制基线测量）", reuse="baseline")
    for name in ("short", "long"):
        add("prompt_len", f"prompt={name}", be, {"prompt": name, "out_len": BASE_OUT_LEN})
    add("out_len", f"new_tokens={BASE_OUT_LEN} (baseline)", be, bp,
        "生成长度杠杆的基线点（复制基线测量）", reuse="baseline")
    for L in out_len_grid(args):
        if L != BASE_OUT_LEN:
            add("out_len", f"new_tokens={L}", be, {"prompt": BASE_PROMPT, "out_len": L})
    # 3) 并发杠杆（每个取值都要重建引擎：max_num_seqs 是引擎级参数）
    for c in concurrency_grid(args):
        if c != BASE_CONCURRENCY:
            add("concurrency", f"max_num_seqs={c}", dict(be, max_num_seqs=c), bp,
                "每个取值重建引擎：vLLM 的 max_num_seqs 只在 init 生效")
    # 4) 权重精度
    add("precision", "precision=bfloat16 (baseline)", be, bp,
        "权重精度杠杆的基线点（复制基线测量）", reuse="baseline")
    for q in parse_str_list(args.precisions):
        add("precision", f"precision={q}", dict(be, precision=q), bp,
            "A800 是 SM80；vLLM 若拒绝该量化，本行如实记 status=unsupported"
            "（不是「无影响」）")
    # 5) KV-cache 量化
    add("kv_dtype", "kv_dtype=auto (baseline)", be, bp,
        "KV-cache 杠杆的基线点（复制基线测量）", reuse="baseline")
    for kv in parse_str_list(args.kv_dtypes):
        add("kv_dtype", f"kv_dtype={kv}", dict(be, kv_dtype=kv), bp,
            "KV-cache dtype 会影响显存与 attention 内核精度，因此必须带质量代理")
    # 6) speculative decoding（需要 draft model）
    add("speculative", "speculative=none (baseline)", be, bp,
        "speculative 杠杆的基线点（复制基线测量）", reuse="baseline")
    if args.draft_model:
        add("speculative", f"speculative={Path(args.draft_model).name}",
            dict(be, speculative=args.draft_model), bp)
    else:
        plan.append({"kind": "speculative", "label": "speculative=<not configured>",
                     "engine": dict(be), "point": dict(bp), "reuse": None,
                     "note": "未提供 --draft-model：本杠杆**未测**，不是「无影响」",
                     "skip": "not_configured"})
    return plan


def plan_cost(plan: list[dict], args) -> tuple[int, int, float]:
    """(行数, 需要新建的引擎数, 粗估秒数)。复用基线的行不占 GPU 时间。"""
    live = [s for s in plan if not s.get("skip")]
    engines = {engine_key(s["engine"]) for s in live if not s.get("reuse")}
    n_points = sum(1 for s in live if not s.get("reuse"))
    est = (len(engines) * (args.est_engine_s + args.engine_idle_seconds + 30.0)
           + args.idle_seconds
           + n_points * args.est_point_s)
    return len(plan), len(engines), est


# ---------------------------------------------------------------------------
# 行构造：ok / 失败 / 跳过 三种都写进产物
# ---------------------------------------------------------------------------

def row_base(step: dict, args) -> dict:
    engine, point = step["engine"], step["point"]
    is_baseline = (engine_key(engine) == engine_key(base_engine_dict())
                   and point == base_point_dict())
    return {
        "row_id": f"{step['kind']}:{step['label']}",
        "kind": step["kind"],
        "label": step["label"],
        "concurrency": engine["max_num_seqs"],
        "precision": engine["precision"],
        "kv_dtype": engine["kv_dtype"],
        "speculative": engine["speculative"] or "none",
        "prompt_name": point["prompt"],
        "prompt_chars": len(PROMPTS[point["prompt"]]),
        "prompt_tokens": None,
        "new_tokens": point["out_len"],
        "engine_build_s": None,
        "is_baseline_point": is_baseline,
        "reused_baseline_row": False,
        "note": step.get("note", ""),
    }


def failed_row(step: dict, args, status: str, error: str, note: str = "") -> dict:
    row = row_base(step, args)
    row.update({"status": status, "error": error,
                "note": (row["note"] + " | " + note).strip(" |")})
    return row


def skipped_row(step: dict, args, status: str, note: str) -> dict:
    row = row_base(step, args)
    row.update({"status": status, "error": None,
                "note": (row["note"] + " | " + note).strip(" |")})
    return row


def delta_e(load_W, idle_W, tok_per_s):
    lw, iw, tps = _finite(load_W), _finite(idle_W), _finite(tok_per_s)
    if lw is None or iw is None or tps is None or tps <= 0:
        return None
    return (lw - iw) / tps


def validate_measurement(row: dict) -> str | None:
    """NaN/垃圾/不合理的判据。返回拒绝理由（None = 可用）。"""
    if row.get("load_W") is None or row.get("tok_per_s") is None:
        return "测量值为非有限数（nvidia-smi 采样或吞吐出现 NaN/Inf）"
    if row["tok_per_s"] <= 0:
        return "吞吐为非正数"
    if (row.get("tokens") or 0) <= 0:
        return "生成 token 数为 0（引擎没真正产出，不能算一行数据）"
    if (row.get("load_samples") or 0) < 5:
        return f"负载窗口内样本太少（{row.get('load_samples')}），功率不可信"
    if row.get("delta_J_per_token") is None:
        return "Δe 无法计算（P_idle 或吞吐缺失）"
    if row["delta_J_per_token"] <= 0:
        return ("Δe <= 0：负载段功率不高于服务态空闲，口径可疑"
                "（先查 idle 是否测在正确的服务态）")
    if row.get("degenerate_outputs") == row.get("requests") and row.get("requests"):
        return "全部输出退化成同一个 token（垃圾输出），能量数字无意义"
    return None


# ---------------------------------------------------------------------------
# 执行器
# ---------------------------------------------------------------------------

class Runner:
    def __init__(self, args, plan, LLM, SamplingParams, torch, sampler, budget,
                 doc, out_path):
        self.args = args
        self.plan = plan
        self.LLM = LLM
        self.SamplingParams = SamplingParams
        self.torch = torch
        self.sampler = sampler
        self.budget = budget
        self.doc = doc
        self.out_path = out_path

        self.rows: list[dict] = []
        self.llm = None
        self.current_key: tuple | None = None
        self.current_engine: dict | None = None
        self.engine_build_s: float | None = None
        self.idle_engine_W: float | None = None
        self.idle_baseline_W: float | None = None
        self.ref_tokens: list[list[int]] | None = None
        self.quality_current: dict = {}
        self.prompt_tokens: dict[str, int] = {}
        self.baseline_row: dict | None = None   # 各杠杆基线点的来源（同一会话的实测副本）
        self.stopped_reason = "completed"
        self.next_index = 0        # 下一个待执行的计划下标（中断时用它记 skipped 行）

    def _reuse_baseline_row(self, step: dict) -> dict:
        """把已测的基线行复制成该杠杆的「基线点」行。

        为什么复制而不是重测：同一个配置在一份产物里测两遍只会增加时长，不会增加信息；
        但每个杠杆分组**必须自带宽度的两个端点**，否则 fp8 KV 这种单点分组算不出动态范围，
        只能判 undecidable —— 那正是把「没测」伪装成「无影响」的路径。
        """
        if self.baseline_row is None:
            return skipped_row(step, self.args, "baseline_unavailable",
                               "基线行不可用（基线引擎构建失败或测量被拒）：该杠杆没有基线点，"
                               "分析脚本会判 undecidable")
        row = copy.deepcopy(self.baseline_row)
        row["row_id"] = f"{step['kind']}:{step['label']}"
        row["kind"] = step["kind"]
        row["label"] = step["label"]
        row["reused_baseline_row"] = True
        row["note"] = (str(step.get("note", "")) +
                       " | 该行是基线测量的副本（同一会话、同一引擎配置，未重复占用 GPU 时间)"
                       ).strip(" |")
        return row

    # ---- 落盘 ----
    def _flush(self) -> None:
        self.doc["rows"] = self.rows
        self.doc["ended_utc"] = utcnow()
        self.doc["stopped_reason"] = self.stopped_reason
        self.doc["budget"] = self.budget.as_dict()
        self.doc["n_rows"] = len(self.rows)
        self.doc["n_ok_rows"] = sum(1 for r in self.rows if r.get("status") == "ok")
        write_artifact(self.out_path, self.doc)

    # ---- 引擎 ----
    def _free_engine(self) -> None:
        if self.llm is None:
            return
        try:
            del self.llm
        finally:
            self.llm = None
            self.current_key = None
            self.current_engine = None
            self.engine_build_s = None
            self.idle_engine_W = None
            gc.collect()
            try:
                self.torch.cuda.empty_cache()
                self.torch.cuda.synchronize()
            except Exception:
                pass

    def _ensure_engine(self, step: dict) -> bool:
        key = engine_key(step["engine"])
        if self.llm is not None and key == self.current_key:
            return True
        self._free_engine()
        t0 = time.time()
        try:
            llm, _kw = build_engine(self.LLM, self.args, step["engine"])
        except Exception as exc:
            dt = time.time() - t0
            self.budget.observe_engine(dt)
            status = classify_error(exc)
            err = f"{type(exc).__name__}: {exc}"
            self.rows.append(failed_row(step, self.args, status, err,
                                        f"引擎构建失败（{dt:.0f} s）"))
            print(f"[engine] {describe_engine(step['engine'])} -> {status}: {err}",
                  flush=True)
            self._flush()
            return False
        self.engine_build_s = time.time() - t0
        self.budget.observe_engine(self.engine_build_s)
        self.llm = llm
        self.current_key = key
        self.current_engine = dict(step["engine"])
        print(f"[engine] 就绪 {describe_engine(step['engine'])}  "
              f"build={self.engine_build_s:.1f} s", flush=True)

        self._warmup()
        self._learn_prompt_tokens()
        idle = measure_idle_serving(self.sampler, self.args.engine_idle_seconds)
        self.idle_engine_W = _finite(idle["median_W"])
        if self.idle_baseline_W is None:
            base = measure_idle_serving(self.sampler, self.args.idle_seconds)
            self.idle_baseline_W = _finite(base["median_W"])
            self.doc["idle_W"] = self.idle_baseline_W
            self.doc["idle_W_mean"] = _finite(base["mean_W"])
            self.doc["idle_samples"] = base["n"]
            print(f"[idle] 服务态空闲（基线引擎，n={base['n']}）= "
                  f"{self.idle_baseline_W} W", flush=True)
            if self.idle_baseline_W is None:
                raise FatalStop("服务态空闲测不到（nvidia-smi 无有效样本）："
                                "Δe 没有基线，继续跑只会产出不可用的表")
        self.quality_current = self._quality_probe()
        self._flush()
        return True

    def _warmup(self) -> None:
        try:
            params = self.SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
            self.llm.generate([PROMPT_S], params, use_tqdm=False)
            self.torch.cuda.synchronize()
        except Exception as exc:
            print(f"[warn] 预热失败（继续跑，但吞吐会偏悲观）: {exc}", flush=True)

    def _learn_prompt_tokens(self) -> None:
        try:
            tok = self.llm.get_tokenizer()
            for name, text in PROMPTS.items():
                self.prompt_tokens[name] = len(tok(text)["input_ids"])
        except Exception as exc:
            print(f"[warn] 取 tokenizer 失败，prompt_tokens 记 null: {exc}", flush=True)

    # ---- 质量代理 ----
    def _quality_probe(self) -> dict:
        args = self.args
        if args.no_quality or args.quality_prompts <= 0:
            return {"quality_n_prompts": 0,
                    "quality_note": "本行未做质量代理（--no-quality）"}
        prompts = QUALITY_PROMPTS[: min(args.quality_prompts, len(QUALITY_PROMPTS))]
        params = self.SamplingParams(temperature=0.0, max_tokens=args.quality_max_tokens,
                                     ignore_eos=True)
        try:
            outs = self.llm.generate(prompts, params, use_tqdm=False)
            toks = [list(o.outputs[0].token_ids) for o in outs]
        except Exception as exc:
            return {"quality_error": f"{type(exc).__name__}: {exc}"}
        if self.ref_tokens is None:
            self.ref_tokens = toks
            self.doc["quality_reference"] = {
                "engine": self.current_engine,
                "prompts": "QUALITY_PROMPTS[:n]（脚本内固定）",
                "decoding": f"greedy (temperature=0), max_tokens={args.quality_max_tokens}, "
                            f"ignore_eos=True",
                "n_prompts": len(toks),
                "caveat": "温度=0 也不保证跨 batch 形状逐位一致（内核不同 -> 浮点不同）；"
                          "1% 以内的一致率下降是数值噪声，不是质量退化",
            }
            return {"quality_agreement": 1.0, "quality_exact_match": 1.0,
                    "quality_n_prompts": len(toks), "quality_role": "reference",
                    "quality_degenerate": sum(1 for t in toks if len(set(t)) <= 1)}
        agrees: list[float] = []
        exact = 0
        degen = sum(1 for t in toks if len(set(t)) <= 1)
        for ref, cand in zip(self.ref_tokens, toks):
            n = min(len(ref), len(cand))
            if n == 0:
                agrees.append(0.0)
                continue
            agrees.append(sum(1 for a, b in zip(ref[:n], cand[:n]) if a == b) / n)
            if list(ref) == list(cand):
                exact += 1
        return {"quality_agreement": _finite(statistics.fmean(agrees)),
                "quality_exact_match": _finite(exact / max(len(toks), 1)),
                "quality_n_prompts": len(toks),
                "quality_role": "vs_baseline",
                "quality_degenerate": degen}

    # ---- 单点测量 ----
    def _requests_for(self, engine: dict) -> int:
        args = self.args
        n = max(1, int(args.requests_per_slot) * int(engine["max_num_seqs"]))
        return int(min(n, args.max_requests))

    def _request_pairs(self, point: dict, n_requests: int) -> list[tuple[str, int]]:
        """确定性长度抖动，且**任何偶数长度的前缀均值都等于标称长度**。

        抖动是**必要**的：请求同长时所有序列同时结束、running 队列整批换血，
        continuous batching 就退化成了一次次静态批。抖动让批组合真的在变。

        但抖动必须是**镜像**的：取 [lo, hi, lo+1, hi-1, ...] 这样的序列，每两个
        元素的和恒为 lo+hi，于是任意偶数长度前缀的 `out_len_mean` 都正好是标称长度。
        若改成随机取样再取前缀（第一版就是这么写的），不同并发取的前缀长度不同，
        各行的平均输出长度就会漂到 ±10% —— 那时「并发杠杆」里混进了「长度杠杆」，
        与静态批也不可比。`eval/vllm_lever_summary.py` 会检查这一点。
        """
        args = self.args
        L = int(point["out_len"])
        lo = max(1, int(round(L * (1.0 - args.length_jitter))))
        hi = max(lo, int(round(L * (1.0 + args.length_jitter))))
        span = hi - lo + 1
        order: list[int] = []
        for k in range(span // 2):
            order.append(lo + k)
            order.append(hi - k)
        if span % 2:
            order.append(lo + span // 2)
        # 只置换「镜像对」的顺序（对内的两个值始终相邻），偶数前缀的均值仍是中点
        rng = random.Random(f"{args.seed}|{point['prompt']}|{L}")
        pairs_idx = [order[i:i + 2] for i in range(0, len(order) - len(order) % 2, 2)]
        rng.shuffle(pairs_idx)
        flat = [v for pair in pairs_idx for v in pair]
        if span % 2:
            flat.append(order[-1])
        mid = int(round((lo + hi) / 2.0))
        if n_requests <= 1:
            seq = [mid]
        elif n_requests % 2:
            # 奇数个请求：前面凑成整数对（均值 = 中点），最后补一个中点值 -> 均值仍精确
            seq = [flat[i % len(flat)] for i in range(n_requests - 1)] + [mid]
        else:
            seq = [flat[i % len(flat)] for i in range(n_requests)]
        prompt = PROMPTS[point["prompt"]]
        return [(prompt, v) for v in seq]

    def _run_point(self, step: dict) -> dict:
        args = self.args
        point = step["point"]
        n_requests = self._requests_for(step["engine"])
        c = int(step["engine"]["max_num_seqs"])
        if n_requests < c:
            print(f"    [warn] requests={n_requests} < max_num_seqs={c}：实际并发撑不到"
                  f"声明值，这一行的 Δe 会偏高、batch 动态范围会被低估。"
                  f"提高 --requests-per-slot 或 --max-requests。", flush=True)
        attempt = 0
        while True:
            pairs = self._request_pairs(point, n_requests)
            prompts = [p for p, _ in pairs]
            runs: list[dict] = []
            for _ in range(args.repeats):
                if self.budget.remaining_s() <= 0.0:
                    raise BudgetStop("预算耗尽（测量进行中）")
                params = [self.SamplingParams(temperature=0.0, max_tokens=L,
                                              ignore_eos=True) for _, L in pairs]
                self.sampler.start()
                t0 = time.time()
                outs = self.llm.generate(prompts, params, use_tqdm=False)
                t1 = time.time()
                self.sampler.stop()
                tokens = 0
                degen = 0
                for o in outs:
                    ids = list(o.outputs[0].token_ids)
                    tokens += len(ids)
                    if len(set(ids)) <= 1:
                        degen += 1
                st = self.sampler.load_stats(t0, t1)
                st.update(tokens=tokens, elapsed_s=t1 - t0,
                          tok_per_s=(tokens / (t1 - t0)) if t1 > t0 else None,
                          degenerate_outputs=degen)
                runs.append(st)
            stats = {k: _median([r.get(k) for r in runs]) for k in
                     ("loaded_only_mean_W", "load_mean_W", "loaded_frac", "load_samples",
                      "loaded_samples", "mem_MiB", "tokens", "elapsed_s", "tok_per_s")}
            stats["load_samples"] = int(stats["load_samples"] or 0)
            stats["loaded_samples"] = int(stats["loaded_samples"] or 0)
            stats["tokens"] = int(stats["tokens"] or 0)
            stats["degenerate_outputs"] = int(max((r.get("degenerate_outputs") or 0)
                                                  for r in runs))
            stats["requests"] = len(pairs)
            stats["out_len_mean"] = _median([L for _, L in pairs])
            stats["repeats"] = args.repeats
            stats["load_W"] = stats.pop("loaded_only_mean_W")
            if (stats["load_samples"] >= args.min_load_samples
                    or n_requests >= args.max_requests or attempt >= 1):
                return stats
            # 负载窗口太短（高并发时窗口就几秒）——加倍请求数再测一遍
            n_requests = int(min(args.max_requests, n_requests * 2))
            attempt += 1
            print(f"    [retry] 负载窗口样本偏少，请求数提到 {n_requests} 重测", flush=True)

    # ---- 主循环 ----
    def _afford(self, step: dict) -> bool:
        args = self.args
        if step.get("reuse") == "baseline":
            return True                      # 复制已有测量，不占 GPU 时间
        need_engine = (engine_key(step["engine"]) != self.current_key)
        eng_s = (self.budget.est_engine_s + args.engine_idle_seconds + 30.0
                 if need_engine else 0.0)
        if self.idle_baseline_W is None:
            eng_s += args.idle_seconds
        return self.budget.afford(eng_s, self.budget.est_point_s)

    def _skip_remaining(self, start: int, reason: str) -> None:
        note = ("预算耗尽：该行未测。分析脚本会把它判成 undecidable，"
                "**不得**读成「该杠杆无影响」。")
        for step in self.plan[start:]:
            self.rows.append(skipped_row(step, self.args, "skipped_budget", note))
            self.budget.n_skipped += 1
        self.stopped_reason = reason
        self._flush()

    def run(self) -> str:
        args = self.args
        for i, step in enumerate(self.plan):
            self.next_index = i
            if self.budget.remaining_s() <= 0.0:
                self._skip_remaining(i, "budget_exhausted")
                return self.stopped_reason
            if step.get("skip") == "not_configured":
                row = skipped_row(step, args, "not_configured", step.get("note", ""))
                self.rows.append(row)
                print(f"  [{row['kind']}] {row['label']}: 未配置，记一行 "
                      f"status=not_configured（不是「无影响」）", flush=True)
                self.next_index = i + 1
                self._flush()
                continue
            if not self._afford(step):
                self._skip_remaining(i, "budget_exhausted")
                return self.stopped_reason
            try:
                self._run_step(step)
            except BudgetStop:
                self.next_index = i
                self._skip_remaining(i, "budget_exhausted")
                return self.stopped_reason
            except KeyboardInterrupt:
                self.next_index = i
                raise
            except FatalStop:
                self.next_index = i
                raise
            except Exception as exc:  # 单行崩了不能带走整个扫描
                err = f"{type(exc).__name__}: {exc}"
                self.rows.append(failed_row(step, args, classify_error(exc), err,
                                            "该行运行时异常"))
                print(f"  [{step['kind']}] {step['label']} -> 异常: {err}", flush=True)
                self._flush()
            self.next_index = i + 1
        self.stopped_reason = "completed"
        self._flush()
        return self.stopped_reason

    def add_pending_skips(self, status: str, note: str) -> None:
        """中断/致命错误时，把**尚未执行**的计划行如实记成 skipped（不静默丢行）。"""
        for step in self.plan[self.next_index:]:
            self.rows.append(skipped_row(step, self.args, status, note))


    def _run_step(self, step: dict) -> None:
        args = self.args
        if step.get("reuse") == "baseline":
            row = self._reuse_baseline_row(step)
            self.rows.append(row)
            print(f"  [{row['kind']:<11}] {row['label']:<34} "
                  f"= 基线测量副本（status={row['status']}）", flush=True)
            self._flush()
            return
        t0 = time.time()
        if not self._ensure_engine(step):
            return
        stats = self._run_point(step)
        self.budget.observe_point(time.time() - t0)

        row = row_base(step, args)
        row.update({k: _finite(v) for k, v in stats.items()
                    if k not in ("degenerate_outputs", "requests", "repeats",
                                 "load_samples", "loaded_samples")})
        row["degenerate_outputs"] = stats.get("degenerate_outputs")
        row["requests"] = stats.get("requests")
        row["repeats"] = stats.get("repeats")
        row["load_samples"] = stats.get("load_samples")
        row["loaded_samples"] = stats.get("loaded_samples")
        row["engine_build_s"] = _finite(self.engine_build_s)
        row["prompt_tokens"] = self.prompt_tokens.get(step["point"]["prompt"])
        row["idle_W"] = self.idle_baseline_W
        row["idle_W_engine"] = self.idle_engine_W
        row["J_per_token"] = delta_e(row.get("load_W"), 0.0, row.get("tok_per_s"))
        row["delta_J_per_token"] = delta_e(row.get("load_W"), self.idle_baseline_W,
                                           row.get("tok_per_s"))
        row["delta_J_per_token_own_idle"] = delta_e(row.get("load_W"),
                                                    self.idle_engine_W,
                                                    row.get("tok_per_s"))
        row.update(self.quality_current)
        row["quality_scope"] = "engine_config"
        reason = validate_measurement(row)
        row["status"] = "ok" if reason is None else (
            "garbage" if reason and reason.startswith("全部输出退化") else "failed")
        row["error"] = reason
        self.rows.append(row)
        if row["status"] == "ok" and row["is_baseline_point"] and self.baseline_row is None:
            self.baseline_row = copy.deepcopy(row)
            print("  [baseline] 基线行已存档：后续各杠杆的基线点由它复制", flush=True)
        if row["status"] == "ok":
            print(f"  [{row['kind']:<11}] {row['label']:<28} "
                  f"{row['tok_per_s']:>9.1f} tok/s  {row['load_W']:>7.2f} W  "
                  f"Δe={row['delta_J_per_token']:.4f} J/tok  "
                  f"q={row.get('quality_agreement')}", flush=True)
        else:
            print(f"  [{row['kind']:<11}] {row['label']:<28} -> {row['status']}: "
                  f"{reason}", flush=True)
        self._flush()


# ---------------------------------------------------------------------------
# vLLM 适配层（版本差异都关在这里）
# ---------------------------------------------------------------------------

def require_vllm():
    """import vllm，失败即非零退出——**绝不回退到 transformers**。"""
    try:
        import vllm  # noqa: F401
        from vllm import LLM, SamplingParams
    except Exception as exc:
        print(f"[fatal] 无法 import vllm: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("[fatal] 本脚本**故意不**回退到 transformers：回退会产出"
              "「写着 vLLM、其实是静态批」的表，正是 E3 要修的错误。", file=sys.stderr)
        print("[fatal] 在远端装 vllm（pip install vllm），或先用 --dry-run 检查网格。",
              file=sys.stderr)
        raise SystemExit(EXIT_NO_VLLM)
    return vllm, LLM, SamplingParams


def require_cuda():
    try:
        import torch
    except Exception as exc:
        print(f"[fatal] 无法 import torch: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_NO_CUDA)
    if not torch.cuda.is_available():
        print("[fatal] torch.cuda.is_available() 为 False：本脚本必须在有 A800 的机器上跑。",
              file=sys.stderr)
        raise SystemExit(EXIT_NO_CUDA)
    try:
        probe = subprocess.run(POWER_CSV, capture_output=True, text=True, timeout=10)
        if probe.returncode != 0 or not probe.stdout.strip():
            raise RuntimeError(probe.stderr.strip() or "nvidia-smi 无输出")
    except Exception as exc:
        print(f"[fatal] nvidia-smi 不可用（{exc}）：没有功率采样就没有本实验。",
              file=sys.stderr)
        raise SystemExit(EXIT_NO_CUDA)
    return torch


def engine_kwargs(args, engine: dict) -> dict:
    kw = {
        "model": args.model,
        "dtype": "bfloat16",
        "max_num_seqs": int(engine["max_num_seqs"]),
        "max_model_len": int(args.max_model_len),
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "kv_cache_dtype": engine["kv_dtype"],
        "trust_remote_code": True,
        "seed": int(args.seed),
        "disable_log_stats": True,
        "enforce_eager": bool(args.enforce_eager),
    }
    q = engine["precision"]
    if q == "fp8":
        kw["quantization"] = "fp8"
    elif q == "int8":
        # vLLM 没有原生 int8 权重路径；走 bitsandbytes 的 8-bit 加载（需装 bitsandbytes）
        kw["quantization"] = "bitsandbytes"
        kw["load_format"] = "bitsandbytes"
    if engine["speculative"]:
        kw["speculative_config"] = {"model": engine["speculative"],
                                    "num_speculative_tokens": int(args.num_speculative_tokens)}
    return kw


def build_engine(LLM, args, engine: dict):
    """构建引擎；只在这一处做必要的版本降级，并把实际 kwargs 交给调用方记录。"""
    kw = engine_kwargs(args, engine)
    try:
        return LLM(**kw), kw
    except (TypeError, ValueError) as exc:
        # 老版 vLLM 用 speculative_model= / num_speculative_tokens=，不是 speculative_config=。
        # 只有错误信息确实与 speculative 有关才降级重试；其余异常原样抛出
        # （例如「fp8 不支持」必须如实落到 row['error'] 里，而不是被吞掉）。
        if "speculative_config" in kw and "speculative" in str(exc).lower():
            kw.pop("speculative_config")
            kw["speculative_model"] = engine["speculative"]
            kw["num_speculative_tokens"] = int(args.num_speculative_tokens)
            return LLM(**kw), kw
        raise


def collect_env(vllm, torch) -> dict:
    env = {
        "vllm_version": str(getattr(vllm, "__version__", "unknown")),
        "torch_version": str(getattr(torch, "__version__", "unknown")),
        "cuda_version": str(getattr(torch.version, "cuda", None)),
        "gpu_name": None,
        "compute_capability": None,
        "visible_devices": int(torch.cuda.device_count()),
    }
    try:
        env["gpu_name"] = torch.cuda.get_device_name(0)
        env["compute_capability"] = ".".join(str(x) for x in torch.cuda.get_device_capability(0))
    except Exception:
        pass
    try:
        env["nvidia_smi_name"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        env["nvidia_smi_name"] = None
    return env


# ---------------------------------------------------------------------------
# 文档（自描述 header）
# ---------------------------------------------------------------------------

def make_doc(args, plan, env: dict) -> dict:
    return {
        "model": args.model,
        "vllm_version": env.get("vllm_version"),
        "gpu_name": env.get("gpu_name"),
        "gpu_indices": gpu_indices(args.gpus),
        "started_utc": utcnow(),
        "ended_utc": None,
        "load_type": "vllm_continuous_batching",
        "sampling_hz": float(args.sampling_hz),
        "idle_W": None,
        "idle_W_mean": None,
        "idle_samples": 0,
        "idle_basis": ("本会话实测的服务态空闲：引擎已加载、无在途请求，取中位。"
                       "不是 canonical 的 68.98 W（那是另一次会话、另一张卡的静态批基线）"),
        "api": {
            "name": "vllm.LLM.generate（离线 LLM 引擎）",
            "why": "调用边界 = 负载窗口 = 一次 100 ms 采样，与静态批扫描同形，Δe 可直接并排；"
                   "HTTP server 会把客户端排队/网络抖动算进吞吐，那不是 GPU 负载",
            "not_measured": "真实到达过程（Poisson/突发）、排队等待、TTFT 分布（属于 E1）",
            "continuous_batching": "所有请求一次提交，vLLM 按 max_num_seqs 维持 running 队列，"
                                   "序列完成即补入；请求长度带确定性抖动，故批组合随时间变化",
        },
        "contract": {
            "delta_e_J_per_token": "(P_load - P_idle) / tok_per_s",
            "P_load": f"负载窗口内 >= {IDLE_THR_W} W 样本的均值",
            "P_idle": "本会话实测的服务态空闲（header.idle_W）",
            "throughput": "vLLM 实际返回的 token 数 / 窗口墙钟",
            "window": f"围绕一次 llm.generate 调用；两端各裁 {MARGIN_S} s；重复取中位",
            "trim_s": MARGIN_S,
            "idle_threshold_W": IDLE_THR_W,
            "comparable_to": "data/results/sweep_ext_a800.json"
                             "（静态批，remote/lever_audit_ext.py）",
            "quality_proxy": "贪心输出 vs bf16 基线参考，逐位置一致率（quality_agreement）",
        },
        "comparability_assumptions": [
            "concurrency（= vLLM max_num_seqs）与静态批的 batch 是**同一个旋钮的两种实现**："
            "都是「同时在跑的序列数」；机制不同（iteration-level vs 一次调用），但口径对齐。",
            "Δe 的基线必须用**同一会话/同一服务态**测出的 P_idle；跨会话比绝对值会带上"
            "空闲地板漂移（两张 A800 地板差约 1.7 W）。比较**动态范围（比值）**才是稳的。",
            "prompt 文本逐字沿用静态批扫描（28/202/1259 字符），prompt 长度杠杆才真的对齐。",
            "输出长度用确定性抖动（--length-jitter）以逼出 continuous batching；"
            "各行 out_len_mean 必须接近，否则该行与静态批不可比。",
            "质量代理只覆盖 bf16 参考的贪心输出；一致率下降 <= 1% 属于内核数值噪声，"
            "> 1% 才需要当作质量退化处理。",
            "每个杠杆分组自带宽度的两个端点：分组内的「(baseline)」行是基线测量的副本"
            "（reused_baseline_row=true，同一会话同一引擎，未重复占 GPU 时间）。"
            "分析脚本必须先剔除 status != ok 的行，再按分组算动态范围。",
            "本脚本不测到达过程与延迟：它给的是「给定并发下每 token 增量能量」，"
            "不是端到端服务碳账。",
        ],
        "baseline": {
            "engine": base_engine_dict(),
            "point": base_point_dict(),
            "why_concurrency_16": "与静态批扫描中非 batch 杠杆的 B=16 对齐",
            "quality_reference": "bf16 + kv auto + max_num_seqs=16 的贪心输出",
        },
        "env": env,
        "args": {k: v for k, v in vars(args).items()},
        "plan": [{"kind": s["kind"], "label": s["label"], "engine": s["engine"],
                  "point": s["point"], "skip": s.get("skip")} for s in plan],
        "stopped_reason": "running",
        "budget": None,
        "n_rows": 0,
        "n_ok_rows": 0,
        "rows": [],
    }


# ---------------------------------------------------------------------------
# dry-run：不 import vllm、不碰 GPU
# ---------------------------------------------------------------------------

def print_dry_run(args, plan) -> None:
    n_rows, n_engines, est_s = plan_cost(plan, args)
    line = "=" * 78
    print(line)
    print("E3 网格（DRY RUN）—— 不 import vllm、不 import torch、不触碰 GPU")
    print(line)
    print(f"模型        : {args.model}")
    print(f"产物        : {args.out}")
    print(f"预算        : {args.max_hours:.2f} h（--max-hours；超了干净收尾，未测行记 "
          f"skipped_budget）")
    print(f"功率采样    : {args.sampling_hz:.1f} Hz（nvidia-smi）；负载段两端各裁 {MARGIN_S} s；"
          f"只取 >= {IDLE_THR_W} W 样本")
    print(f"服务态空闲  : **本会话实测**（引擎已加载、无在途请求，"
          f"{args.idle_seconds:.0f} s 取中位）——脚本不写死该常量")
    print(f"API         : vLLM 离线 LLM.generate（**不起 OpenAI server**）")
    print(f"  why       : 调用边界 = 负载窗口 = 一次 100 ms 采样，与静态批扫描同形；"
          f"HTTP 会把排队/网络抖动算进吞吐")
    print(f"  not tested: 到达过程、排队延迟、TTFT（归 E1）")
    print(f"GPU         : CUDA_VISIBLE_DEVICES={args.gpus}")
    print(f"质量代理    : 贪心输出 vs bf16 基线，逐位置一致率"
          f"（{args.quality_prompts} 个探针 prompt x {args.quality_max_tokens} token）")
    print()
    print(line)
    print("可比性契约（与 data/results/sweep_ext_a800.json 并排的前提）")
    print(line)
    print("  Δe = (P_load - P_idle) / throughput            [J/token]")
    print("  P_load     : 负载窗口内 >= 100 W 样本均值，两端各裁 0.5 s（同 lever_audit_ext.py）")
    print("  P_idle     : 本会话实测的服务态空闲（引擎已加载、无在途请求）")
    print("  throughput : vLLM 实际返回的 token 数 / 窗口墙钟（不是 请求数 x 标称长度）")
    print("  质量代理   : 没有质量代理的能量「胜利」不算胜利")
    print()
    for a in make_doc(args, plan, {})["comparability_assumptions"]:
        print(f"  假设: {a}")
    print()
    print(line)
    print(f"计划网格（{n_rows} 行，需新建引擎 {n_engines} 个；"
          f"按「预算先花在信息量最大的行上」排序）")
    print(line)
    print(f"  {'#':>3} {'lever':<12}{'label':<38}{'engine':<44}{'point'}")
    for i, s in enumerate(plan, 1):
        eng = describe_engine(s["engine"])
        pt = f"{s['point']['prompt']}/{s['point']['out_len']}tok"
        if s.get("skip"):
            mark = "  <- 未配置：记 not_configured（不是「无影响」）"
        elif s.get("reuse") == "baseline":
            mark = "  <- 复制基线测量（不占 GPU 时间）"
        else:
            mark = ""
        print(f"  {i:>3} {s['kind']:<12}{s['label']:<38}{eng:<44}{pt}{mark}")
    print()
    print(f"粗估耗时    : ~{est_s / 60.0:.1f} min（--est-engine-s={args.est_engine_s:.0f} / "
          f"--est-point-s={args.est_point_s:.0f}，跑起来后会按实测自校准）")
    if est_s > args.max_hours * 3600.0:
        print(f"  ⚠ 粗估超过 --max-hours={args.max_hours:.2f} h：真跑会在预算处停下，"
              f"后段行会记 skipped_budget（这是有意的：先拿到判据所需的那几条）")
    print()
    print(line)
    print("本次不测的（如实标注，不冒充结果）")
    print(line)
    for x in ("到达过程（Poisson/突发）与排队延迟 —— 归 E1",
              "TTFT / 尾延迟分布 —— 分位需要别的测量链",
              "speculative decoding（若未提供 --draft-model：记 not_configured，不是「无影响」）",
              "fp8/int8 与 fp8 KV 在 SM80 上是否可用 —— 由远端如实记录 unsupported 或实测"):
        print(f"  - {x}")
    print()
    print("[dry-run] 未 import vllm、未 import torch、未调用 nvidia-smi；退出码 0。")
    print("[dry-run] 真跑：去掉 --dry-run（需要 vllm + CUDA），见脚本 docstring 的远端命令。")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="serve_vllm_levers.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=HELP_EPILOG)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="本地模型目录或 HF repo id")
    ap.add_argument("--out", default=DEFAULT_OUT, help="产物 JSON 路径（远端持久盘）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印网格与可比性契约，然后退出 0（无 GPU / 无 vLLM 也能跑）")
    ap.add_argument("--max-hours", type=float, default=4.0,
                    help="总预算小时数；超了干净收尾，未测行记 skipped_budget")
    ap.add_argument("--gpus", default="0", help="CUDA_VISIBLE_DEVICES（默认 0）")
    ap.add_argument("--max-num-seqs", default=",".join(str(c) for c in CONCURRENCIES),
                    help="并发网格（vLLM max_num_seqs）")
    ap.add_argument("--precisions", default="fp8,int8",
                    help="除 bf16 基线外要试的权重精度；不支持时如实记 unsupported")
    ap.add_argument("--kv-dtypes", default="fp8_e4m3",
                    help="除 auto 基线外要试的 KV-cache dtype")
    ap.add_argument("--draft-model", default=None,
                    help="speculative decoding 的 draft model 路径；不给则该杠杆记 not_configured")
    ap.add_argument("--num-speculative-tokens", type=int, default=5)
    ap.add_argument("--out-lens", default=",".join(str(x) for x in OUT_LENS),
                    help="生成长度网格（token）")
    ap.add_argument("--repeats", type=int, default=3, help="每个配置重复次数（取中位）")
    ap.add_argument("--requests-per-slot", type=int, default=8,
                    help="每个并发槽提交的请求数（总请求数 = 该值 x max_num_seqs，上限 --max-requests）")
    ap.add_argument("--max-requests", type=int, default=512)
    ap.add_argument("--length-jitter", type=float, default=0.5,
                    help="请求长度抖动比例（0 = 全同长，会退化成静态批）")
    ap.add_argument("--min-load-samples", type=int, default=20,
                    help="负载窗口内最少样本数，不够就加倍请求数重测")
    ap.add_argument("--idle-seconds", type=float, default=15.0,
                    help="基线服务态空闲采样时长（同一会话内实测 P_idle）")
    ap.add_argument("--engine-idle-seconds", type=float, default=6.0,
                    help="每个新引擎各自的服务态空闲采样时长")
    ap.add_argument("--quality-prompts", type=int, default=8,
                    help="质量代理的探针 prompt 数（0 = 不做）")
    ap.add_argument("--quality-max-tokens", type=int, default=128)
    ap.add_argument("--no-quality", action="store_true",
                    help="关闭质量代理（**不推荐**：会让能量「胜利」无法与质量退化区分）")
    ap.add_argument("--sampling-hz", type=float, default=SAMPLING_HZ)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--enforce-eager", action="store_true",
                    help="关掉 CUDA graph（默认开启；关掉会改变功率画像，仅在排错时用）")
    ap.add_argument("--est-engine-s", type=float, default=180.0,
                    help="引擎构建耗时初值（预算用，之后按实测自校准）")
    ap.add_argument("--est-point-s", type=float, default=60.0,
                    help="单行测量耗时初值（预算用）")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    _force_utf8_stdout()
    args = parse_args(argv)
    if args.max_hours <= 0:
        print("[fatal] --max-hours 必须为正数", file=sys.stderr)
        return EXIT_USAGE
    plan = build_plan(args)

    if args.dry_run:
        print_dry_run(args, plan)
        return EXIT_OK

    # ---- 真跑路径：这里才 import vllm / torch ----
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    vllm, LLM, SamplingParams = require_vllm()
    torch = require_cuda()
    env = collect_env(vllm, torch)
    print(f"[env] vllm={env['vllm_version']} torch={env['torch_version']} "
          f"cuda={env['cuda_version']} gpu={env['gpu_name']} cc={env['compute_capability']}",
          flush=True)

    sampler = Sampler(1.0 / args.sampling_hz)
    budget = Budget(args.max_hours, args.est_point_s, args.est_engine_s)
    doc = make_doc(args, plan, env)
    runner = Runner(args, plan, LLM, SamplingParams, torch, sampler, budget, doc, args.out)
    write_artifact(args.out, doc)          # 先落一个只有 header 的产物，断线也不空手

    stopped = "completed"
    try:
        stopped = runner.run()
    except KeyboardInterrupt:
        stopped = "interrupted"
        print("\n[stop] 收到中断：已测行照常落盘；未测行记 skipped_interrupt（不静默丢行）",
              flush=True)
        runner.add_pending_skips("skipped_interrupt", "会话被中断：该行未测")
    except FatalStop as exc:
        stopped = "fatal_error"
        print(f"[fatal] {exc}", file=sys.stderr)
        doc["fatal_error"] = str(exc)
        runner.add_pending_skips("skipped_fatal", "前序致命错误：该行未测（不是「无影响」）")
    except Exception as exc:
        stopped = "fatal_error"
        print(f"[fatal] 扫描中断: {type(exc).__name__}: {exc}", file=sys.stderr)
        doc["fatal_error"] = f"{type(exc).__name__}: {exc}"
        runner.add_pending_skips("skipped_fatal", "前序致命错误：该行未测（不是「无影响」）")
    finally:
        runner._free_engine()
        runner.stopped_reason = stopped
        runner._flush()

    n_ok = doc.get("n_ok_rows", 0)
    print(f"\n[write] {args.out}  行数={doc.get('n_rows')}  可用行={n_ok}  "
          f"停止原因={stopped}  耗时={budget.elapsed_s() / 60.0:.1f} min", flush=True)
    if n_ok == 0:
        print("[fatal] 一行都没跑成（全是不支持/失败/跳过）：产物仍已落盘，"
              "但分析脚本会拒绝据此下结论。", file=sys.stderr)
        return EXIT_ALL_FAILED
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
