#!/usr/bin/env python3
"""E4 分析：置信区间、分辨底线、以及「会话内 vs 会话间」方差分解。

为什么需要这个脚本
------------------
`PAPER.md` §4.5 自陈：本仓库几乎每个数字都是**单次运行**，所以给不出误差棒。它还
明写了一条分辨率底线——同一逻辑状态的空闲功率在不同会话里差 2–3 W，即空闲基线的
3–4%，于是"任何单次运行的对照，分辨底线约为能量的 3%"。

本脚本把 `remote/repeat_and_ci.py` 的产物（`data/results/repeat_a800.json`）吃进来，
对每个量给出 n / 均值 / 标准差 / 95% CI / min / max，并回答两件事：

  1. **CI 是否跨 0**（跨 0 的结论一律是零结果）；
  2. **CI 是否比 §4.5 的分辨底线还宽**（更宽 = 这个设置分辨不出该量级的差异）。

CI 方法（**逐量标注**）
----------------------
  · n >= 8：**分位数 bootstrap**（有种子，可复现）。理由：不假设正态，且重采样分布
    在 n ≥ 8 时已足够稳定。
  · n < 8：**Student-t 区间**（双侧 95%，df = n-1）。理由：bootstrap 百分位区间在
    极小样本下覆盖率不足——n=5 时只有 C(9,5)=126 种重采样组合，尾部被截断；而 t 区间
    对均值是精确的（代价是要求近似正态）。默认 n=5，所以**默认走 t**。

会话内 vs 会话间
----------------
  · **会话内** = 同一会话（同一次调用）里各重复之间的散布——本产物每行都带 session_id。
  · **会话间** = 本产物的同会话标定 vs 已入库的历史值
    （`data/results/power_states_a800.json`、`data/results/context_residual_a800.json`），
    以及（若用 --resume 跨日期续跑）本产物各会话之间。
  · 只有一个会话时，**会话间分量如实标成"未测"**，不留空、也不假装是 0；此时用历史
    空闲态的跨会话散布作为参考底线（正是 §4.5 那条 3% 的来源）。

产物
----
  · `data/results/uncertainty.json`（机器可读，可由它重新生成 §4.5 的第二张表）
  · 标准输出：量级表 + 会话间对照 + 精确复刻 §4.5 第二张表形状的 markdown 表

用法
----
    python eval/uncertainty.py
    python eval/uncertainty.py --artifact <path> --json-out <path>
    python eval/uncertainty.py --boot 20000 --seed 20260101
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

P_REPEAT = ROOT / "data/results/repeat_a800.json"
P_OUT = ROOT / "data/results/uncertainty.json"

# ---------------------------------------------------------------------------
# 口径常量
#
# ⚠️ 这里**没有物理常量**：空闲功率、地板、Δe 一律来自产物或 `eval/canonical.py`。
# 下面三个是统计口径与一条**引用自论文**的分辨底线。
# ---------------------------------------------------------------------------

ALPHA = 0.05                    # 95% 区间
BOOT_MIN_N = 8                  # n < 此值改用 Student-t
BOOT_RESAMPLES = 20000
BOOT_SEED = 20260101

# PAPER.md §4.5 原文：「a resolution floor of roughly **3% of energy** for any
# single-run comparison」。这是论文自己声明的底线，此处作为**引用值**参与判定，
# 并与本脚本实测的跨会话散布取较保守者。
PAPER_RESOLUTION_FLOOR_FRAC = 0.03

# 双侧 95% Student-t 临界值（df = 1..30；df > 30 用 1.960 近似）。
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
       8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
       14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
       20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
       26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def t95(df: int) -> float:
    return T95.get(df, 1.960) if df <= 30 else 1.960


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fnum(v, fmt: str = ".4f") -> str:
    if v is None:
        return "not measured"
    if isinstance(v, float) and v != v:
        return "nan"
    return format(v, fmt)


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------


def boot_ci(values: list[float], rng: random.Random, resamples: int,
            alpha: float = ALPHA) -> tuple[float, float]:
    """分位数 bootstrap（有种子，可复现）。"""
    n = len(values)
    means = []
    for _ in range(resamples):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[max(int(alpha / 2 * resamples), 0)]
    hi = means[min(int((1 - alpha / 2) * resamples) - 1, resamples - 1)]
    return lo, hi


def describe(values: list[float], *, rng: random.Random, resamples: int,
             seed: int, floor_frac: float | None) -> dict:
    """一个量的 n / 均值 / sd / 95% CI / min / max / 是否跨 0 / 是否超底线。"""
    vals = [float(v) for v in values]
    n = len(vals)
    out: dict = {"n": n, "values": vals, "floor_frac": floor_frac}
    if n == 0:
        out.update({"mean": None, "sd": None, "ci_low": None, "ci_high": None,
                    "min": None, "max": None, "ci_method": "not measured",
                    "ci_reason": "产物里没有该量的任何重复", "excludes_zero": None,
                    "exceeds_floor": None, "rel_half_width": None,
                    "ci_half_width": None})
        return out
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    if n == 1:
        # n=1 给不出区间——如实说，而不是显示一个 0 宽的假区间
        out.update({
            "mean": mean, "sd": 0.0, "min": mean, "max": mean,
            "ci_low": None, "ci_high": None, "ci_method": "no_repeat",
            "ci_reason": "n=1：没有重复，CI 不可计算",
            "ci_half_width": None, "rel_half_width": None,
            "excludes_zero": None, "exceeds_floor": None,
        })
        return out
    if n >= BOOT_MIN_N:
        lo, hi = boot_ci(vals, rng, resamples)
        method = "bootstrap"
        reason = (f"n={n} >= {BOOT_MIN_N}：分位数 bootstrap（{resamples} 次重采样，"
                  f"种子 {seed}），不假设正态")
    else:
        tc = t95(n - 1)
        half = tc * sd / math.sqrt(n) if n > 1 else 0.0
        lo, hi = mean - half, mean + half
        comb = math.comb(2 * n - 1, n)
        method = "student_t"
        reason = (f"n={n} < {BOOT_MIN_N}：bootstrap 百分位区间在极小样本下覆盖不足"
                  f"（{n} 个点只有 C({2 * n - 1},{n})={comb} 种重采样组合），"
                  f"改用 Student-t（df={n - 1}, t95={tc}）——代价是假设近似正态")
    half = (hi - lo) / 2.0
    rel = abs(half / mean) if mean not in (0.0,) else None
    out.update({
        "mean": mean, "sd": sd, "min": min(vals), "max": max(vals),
        "ci_low": lo, "ci_high": hi, "ci_method": method, "ci_reason": reason,
        "ci_half_width": half, "rel_half_width": rel,
        "excludes_zero": (lo > 0) or (hi < 0),
        "exceeds_floor": (rel > floor_frac) if (rel is not None
                                                and floor_frac is not None) else None,
    })
    return out


def describe_diff(a: list[float], b: list[float], *, rng: random.Random,
                  resamples: int, seed: int, floor_frac: float | None) -> dict:
    """两个独立样本的均值差与它的 95% CI（同一条"n>=8 用 bootstrap"的规则）。"""
    na, nb = len(a), len(b)
    out: dict = {"n_a": na, "n_b": nb, "floor_frac": floor_frac}
    if na == 0 or nb == 0:
        out.update({"n": 0, "mean": None, "min": None, "max": None,
                    "diff": None, "ci_low": None, "ci_high": None,
                    "ci_method": "not measured", "excludes_zero": None,
                    "exceeds_floor": None, "rel_half_width": None,
                    "ci_reason": "有一侧没有数据"})
        return out
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    diff = ma - mb
    if min(na, nb) >= BOOT_MIN_N:
        means = []
        for _ in range(resamples):
            sa = sum(a[rng.randrange(na)] for _ in range(na)) / na
            sb = sum(b[rng.randrange(nb)] for _ in range(nb)) / nb
            means.append(sa - sb)
        means.sort()
        lo = means[int(ALPHA / 2 * resamples)]
        hi = means[int((1 - ALPHA / 2) * resamples) - 1]
        method = "bootstrap"
        reason = (f"两侧 n>={BOOT_MIN_N}：两样本分位数 bootstrap"
                  f"（{resamples} 次，种子 {seed}）")
    else:
        sa = statistics.stdev(a) if na > 1 else 0.0
        sb = statistics.stdev(b) if nb > 1 else 0.0
        se2 = sa * sa / na + sb * sb / nb
        se = math.sqrt(se2)
        df = (se2 ** 2 / ((sa * sa / na) ** 2 / max(na - 1, 1)
                          + (sb * sb / nb) ** 2 / max(nb - 1, 1))) if se2 > 0 else 1
        tc = t95(max(int(round(df)), 1))
        lo, hi = diff - tc * se, diff + tc * se
        method = "student_t_welch"
        reason = (f"至少一侧 n<{BOOT_MIN_N}：Welch t 区间"
                  f"（df≈{df:.1f}, t95={tc}）")
    half = (hi - lo) / 2.0
    ref = max(abs(ma), abs(mb), 1e-12)
    out.update({"n": min(na, nb), "mean": diff, "sd": None, "values": None,
                "min": None, "max": None,
                "diff": diff, "ci_low": lo, "ci_high": hi, "ci_method": method,
                "ci_reason": reason, "ci_half_width": half,
                "rel_half_width": abs(half / ref),
                "excludes_zero": (lo > 0) or (hi < 0),
                "exceeds_floor": (abs(half / ref) > floor_frac)
                if floor_frac is not None else None})
    return out


# ---------------------------------------------------------------------------
# 读产物
# ---------------------------------------------------------------------------

REQUIRED_HEADER = ["model", "started_utc", "session_id", "sampling_hz",
                   "n_repeats", "seed", "order", "rows", "calibration"]


def load_artifact(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(
            f"缺少 E4 产物 {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}\n"
            "\n本脚本**不回退到常量**：没有重复就没有 CI，编一个区间比没有更糟。\n"
            "\n怎么产出它（远端 A800，见 EXPERIMENTS.md 的通用协议）：\n"
            "  1) python scripts/remote_run.py remote/repeat_and_ci.py "
            "/root/autodl-tmp/lever_audit -- \\\n"
            "         --n-repeats 5 --out /root/autodl-tmp/lever_audit/repeat.json\n"
            "     （先看计划：python remote/repeat_and_ci.py --dry-run）\n"
            "  2) 取回：scripts/fetch_audit.py 的 FILES 表里目前**没有** repeat.json，\n"
            "     需要加一行 (\"/root/autodl-tmp/lever_audit/repeat.json\",\n"
            "                    \"data/results/repeat_a800.json\")，\n"
            "     或用 sftp/scp 手工拷到 data/results/repeat_a800.json。\n"
            "  3) 跨日期重复：在不同日期加 --resume 续跑同一产物。\n"
            "\n临时用别的产物：python eval/uncertainty.py --artifact <path>\n")
    doc = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED_HEADER if k not in doc or doc[k] is None]
    if missing:
        # 通用协议第 4 条：缺字段的产物由分析脚本**拒绝加载**，而不是给个默认值
        raise SystemExit(f"{path} 缺少自描述字段 {missing} —— 拒绝加载"
                         f"（EXPERIMENTS.md 通用协议第 4 条）")
    if doc.get("schema") != "repeat_and_ci/v1":
        raise SystemExit(f"{path} 的 schema={doc.get('schema')!r}，本脚本只认 "
                         f"repeat_and_ci/v1")
    if not doc.get("rows"):
        raise SystemExit(f"{path} 的 rows 为空 —— 没有测量就没有分析")
    return doc


def rows_of(doc: dict, config: str | None = None) -> list[dict]:
    out = []
    for r in doc.get("rows", []):
        if config is not None and r.get("config") != config:
            continue
        out.append(r)
    return out


def measured_values(doc: dict, config: str, field: str) -> list[float]:
    """逐次原始值。**跳过的是失败行**，跳过原因会被计数并打印（不静默丢数据）。"""
    vals = []
    for r in rows_of(doc, config):
        if r.get("error") or r.get("kind") == "error" or r.get("measured") is False:
            continue
        v = r.get(field)
        if isinstance(v, (int, float)) and not (isinstance(v, float) and v != v):
            vals.append(float(v))
    return vals


def skipped(doc: dict, config: str) -> int:
    return sum(1 for r in rows_of(doc, config)
               if r.get("error") or r.get("kind") == "error"
               or r.get("measured") is False)


def pair_index(doc: dict) -> dict:
    """(session_id, unit_kind, rep) -> {config: row}：一次重复内部各配置可以按行配对。

    ⚠️ 键里必须带 unit_kind：grid 单元与 closed_loop 单元的 rep 都从 0 数起，
    只用 (session, rep) 会把两个不同单元折在一起。
    """
    idx: dict = {}
    for r in doc.get("rows", []):
        if r.get("rep") is None or r.get("session_id") is None:
            continue
        idx.setdefault((r["session_id"], r.get("unit_kind"), r["rep"]), {})[
            r.get("config")] = r
    return idx


# ---------------------------------------------------------------------------
# 会话间对照（历史产物 + canonical）
# ---------------------------------------------------------------------------

# 同一逻辑状态在**不同会话/不同脚本**里被测到的值。键是状态名，值是
# (显示名, 值, 来源, 备注)。全部来自产物，不是手抄。
def historical_idle(artifact_doc: dict) -> dict:
    """返回 {状态: [(显示名, 值, 来源, 是否同一逻辑状态)]}。

    `是否同一逻辑状态` 为 False 的条目**不参与**分辨底线，但会被打印出来供审计：
    把不同逻辑状态混进散布会凭空放大底线。
    """
    st = json.loads(C.P_STATES.read_text(encoding="utf-8"))["states"]
    ctx = json.loads(C.P_CTX_RESIDUAL.read_text(encoding="utf-8"))["phases"]
    phase = {p["phase"]: p for p in ctx}
    sweep = json.loads(C.P_SWEEP.read_text(encoding="utf-8"))
    return {
        "serving": [
            ("power_states_a800.json S_loaded", st["S_loaded"]["power_W_median"],
             "remote/measure_power_states.py", True),
            ("context_residual_a800.json 3_model_on_gpu",
             phase["3_model_on_gpu"]["median_W"], "remote/measure_context_residual.py",
             True),
        ],
        "process_exit_floor": [
            ("context_residual_a800.json 7_after_exit",
             phase["7_after_exit"]["median_W"], "remote/measure_context_residual.py",
             True),
            ("context_residual_a800.json 1_no_context",
             phase["1_no_context"]["median_W"], "remote/measure_context_residual.py",
             True),
            ("power_states_a800.json S_process_start",
             st["S_process_start"]["power_W_median"],
             "remote/measure_power_states.py ⚠️ **不同逻辑状态**：进程启动 vs 进程退出。"
             "canonical 把它记为 FLOOR_ALT_W 并明确「与闭环不可直接比较」——"
             "因此它**不参与**分辨底线（曾把它算进去，把地板散布从 4.0% 抬到 7.4%）",
             False),
        ],
        "context_only": [
            ("power_states_a800.json S_context", st["S_context"]["power_W_median"],
             "remote/measure_power_states.py", True),
            ("context_residual_a800.json 2_context_only",
             phase["2_context_only"]["median_W"], "remote/measure_context_residual.py",
             True),
        ],
        "pre_context": [
            ("sweep_ext_a800.json idle_W", sweep["idle_W"],
             "remote/lever_audit_ext.py（import torch 后、建上下文前）", True),
            ("canonical.POWER_STATES_W['idle_prectx_W']",
             C.POWER_STATES_W["idle_prectx_W"], "eval/canonical.py", True),
        ],
    }


def campaign_calibrations(doc: dict) -> dict:
    """本产物各会话的同会话标定：{状态: [(会话, 值, 来源, True)]}。"""
    out: dict = {}
    for i, s in enumerate(doc.get("sessions", []) or []):
        cal = s.get("calibration") or {}
        for name, state in (cal.get("states") or {}).items():
            if not isinstance(state, dict) or state.get("median_W") is None:
                continue
            if state.get("cuda_initialized") or state.get("warning"):
                # pre-context 态若其实持有上下文，不得参与统计
                continue
            out.setdefault(name, []).append(
                (f"repeat_a800.json session#{i} ({s.get('started_utc')})",
                 state["median_W"], "remote/repeat_and_ci.py（本产物）", True))
    if not out:
        # 退化情形：没有 sessions 列表（早期产物）时退回顶层 calibration
        cal = doc.get("calibration") or {}
        for name, state in (cal.get("states") or {}).items():
            if isinstance(state, dict) and state.get("median_W") is not None:
                out.setdefault(name, []).append(
                    ("repeat_a800.json calibration（顶层）", state["median_W"],
                     "remote/repeat_and_ci.py（本产物）", True))
    return out


def spread(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "min": None, "max": None, "spread": None, "mean": None,
                "frac": None}
    mean = statistics.fmean(values)
    return {"n": len(values), "min": min(values), "max": max(values),
            "spread": max(values) - min(values), "mean": mean,
            "frac": (max(values) - min(values)) / mean if mean else None}


# ---------------------------------------------------------------------------
# 主分析
# ---------------------------------------------------------------------------


def per_rep_value(doc: dict, unit_kind: str, field: str) -> list[float]:
    """每个**重复单元**取一次该字段。

    ⚠️ 不能直接把所有行的该字段收集起来：grid 单元里 4 个 batch 行共用同一次
    空闲标定，逐个收集会把 n 从 5 放大到 20、CI 随之虚假地变窄。这里按
    (session_id, unit_kind, rep) 去重。
    """
    seen: dict = {}
    for r in doc.get("rows", []):
        if r.get("unit_kind") != unit_kind or r.get("rep") is None:
            continue
        if r.get("error") or r.get("kind") == "error":
            continue
        v = r.get(field)
        if isinstance(v, (int, float)) and not (isinstance(v, float) and v != v):
            seen.setdefault((r.get("session_id"), unit_kind, r["rep"]), float(v))
    return [seen[k] for k in sorted(seen, key=lambda k: (str(k[0]), k[2]))]


def build_quantities(doc: dict, rng: random.Random, resamples: int, seed: int,
                     floors: dict) -> list[dict]:
    batches = [int(b) for b in doc.get("batches", [])]
    lam = doc.get("lam")
    qs: list[dict] = []

    def add(qid: str, label: str, unit: str, values: list[float],
            floor_key: str, group: str = "campaign") -> dict:
        q = describe(values, rng=rng, resamples=resamples, seed=seed,
                     floor_frac=floors.get(floor_key))
        q.update({"id": qid, "label": label, "unit": unit, "group": group,
                  "floor_key": floor_key})
        qs.append(q)
        return q

    for b in batches:
        add(f"delta_e_{b}", f"Δe(B={b})：每 token 增量能量", "J/token",
            measured_values(doc, f"batch_{b}", "delta_e"), "serving")
    for b in batches:
        add(f"load_W_{b}", f"负载段功率 B={b}", "W",
            measured_values(doc, f"batch_{b}", "load_W"), "serving",
            group="secondary")
    for b in batches:
        add(f"tok_per_s_{b}", f"吞吐 B={b}", "tok/s",
            measured_values(doc, f"batch_{b}", "tok_per_s"), "serving",
            group="secondary")
    add("idle_serving_rep", "每重复自测的服务态空闲（grid 单元内）", "W",
        per_rep_value(doc, "grid", "p_idle_W"), "serving")
    add("floor_rep", "每重复自测的进程退出地板（grid 单元内）", "W",
        per_rep_value(doc, "grid", "p_floor_W"), "process_exit_floor")
    add("always_on_J_per_token", "always-on 每 token 总能量（含空闲项）", "J/token",
        measured_values(doc, "always_on", "J_per_token"), "serving")
    add("gated_J_per_token", "门控（进程退出）每 token 总能量", "J/token",
        measured_values(doc, "gated", "J_per_token"), "process_exit_floor")
    add("closed_loop_J_per_token", "闭环实测每 token 总能量", "J/token",
        measured_values(doc, "closed_loop", "J_per_token"), "process_exit_floor")
    add("closed_loop_gco2_per_mtok", "闭环实测 gCO2 / 百万 token", "gCO2/Mtok",
        measured_values(doc, "closed_loop", "gco2_per_mtok"), "process_exit_floor")

    # ---- 派生量：按 (session, rep) 配对，逐重复算，绝不先用均值算 ----
    idx = pair_index(doc)
    span, share, saving = [], [], []
    for key, cfgs in idx.items():
        r1, r256 = cfgs.get(f"batch_{batches[0]}"), cfgs.get(f"batch_{batches[-1]}")
        ra, rg = cfgs.get("always_on"), cfgs.get("gated")
        if r1 and r256:
            d1, d2 = r1.get("delta_e"), r256.get("delta_e")
            if isinstance(d1, (int, float)) and isinstance(d2, (int, float)) and d2:
                span.append(d1 / d2)
            idle = r256.get("p_idle_W")
            if isinstance(d2, (int, float)) and isinstance(idle, (int, float)) \
                    and isinstance(lam, (int, float)) and lam > 0:
                e_tot = idle / lam + d2
                if e_tot:
                    share.append(d2 / e_tot)
        if ra and rg:
            ja, jg = ra.get("J_per_token"), rg.get("J_per_token")
            if isinstance(ja, (int, float)) and isinstance(jg, (int, float)) and ja:
                saving.append(1.0 - jg / ja)

    # 门控节省：口径是 (P_idle − P_floor)/P_idle 的等价式，**必须显式声明用的是哪一对**
    # 空闲值。逐重复自测的那一对（p_idle/p_floor）在本次运行里是热卡读数
    # （地板 ~50.1 W vs 会话静置 46.6 W），会把节省压低约 5 个百分点；
    # 因此这里按**两种明确基准**各算一遍并同时报出，而不是挑一个当结论：
    #   · 会话静置标定对（唯一在卡冷却时测出来的那一簇）
    #   · canonical 对（论文其它数字所用的那一对）
    floor_sess, _src = _session_floor_basis(doc)
    idle_sess, idle_src = _session_idle_basis(doc)
    de_mean = statistics.fmean(
        [float(r["delta_e"]) for r in _config_rows(doc, "batch_256")
         if isinstance(r.get("delta_e"), (int, float))]) if _config_rows(doc, "batch_256") else None

    def _saving(pid: float, pf: float, de: float | None) -> float | None:
        if de is None or not lam:
            return None
        return 1.0 - (pf / lam + de) / (pid / lam + de)

    saving_session = _saving(idle_sess, floor_sess, de_mean)
    saving_canonical = _saving(C.POWER_STATES_W["idle_serving_W"],
                               C.POWER_STATES_W["floor_W"], de_mean)

    add("batch_span", "batch 杠杆动态范围 Δe(1)/Δe(256)", "x", span, "serving")
    add("delta_e_share", "Δe 占总能耗的份额（λ, B=256）", "frac", share, "serving")
    if saving_session is not None:
        qs.append({"id": "gating_saving", "group": "derived",
                   "label": "门控相对 always-on 的节省（会话静置标定对）",
                   "unit": "frac", "values": [saving_session], "n": 1,
                   "mean": saving_session, "sd": None,
                   "ci_low": None, "ci_high": None, "ci_method": "pair_explicit",
                   "ci_reason": "空闲对是标定值、只有一对，因此没有重复区间；"
                                "区间来自 §4.5 的逐重复那一行（但那行受热卡污染）",
                   "crosses_zero": None, "exceeds_floor": None,
                   "floor_key": "process_exit_floor",
                   "basis_note": f"空闲对 = {idle_src} {idle_sess:.2f} W / "
                                 f"{floor_sess:.2f} W + Δe(B=256) 均值 "
                                 f"{de_mean:.4f} J/tok；**不是**逐重复热卡读数"})
    qs.append({"id": "gating_saving_canonical_pair", "group": "derived",
               "label": "门控节省（canonical 空闲对 68.98/45.67 W）",
               "unit": "frac", "values": [saving_canonical], "n": 1,
               "mean": saving_canonical, "sd": None,
               "ci_low": None, "ci_high": None, "ci_method": "pair_explicit",
               "ci_reason": "同上一行；差异全部来自空闲对的取值",
               "crosses_zero": None, "exceeds_floor": None,
               "floor_key": "process_exit_floor",
               "basis_note": "论文其它数字所用的一对；与上一行的差全部来自"
                             "空闲对的取值，两者都是实测、来自不同会话"})
    # 逐重复那一版仍然算出来并**标注为受热卡污染**，供审计对照
    if saving:
        add("gating_saving_per_rep_warm", "门控节省（逐重复自测对，⚠️ 热卡污染）",
            "frac", saving, "process_exit_floor")

    # 两条路径的差：模型路径（gated）vs 闭环实测（closed_loop）
    #
    # ⚠️ 必须用**同一个地板基准**重算两边。
    # 2026-09 的事故：gated 行用的是"每重复自测"的地板（卡刚跑完负载、还在衰变，
    # 读成 ~50.1 W），而 closed_loop 行用的是同会话**静置**标定的地板（46.6 W）。
    # 两个不同的地板相减，得出"闭环与模型差 −6.85%"——那个差是基准混用造出来的。
    # 统一到一个基准后（任选其一），两者相差 0.001–0.017%。
    # 这里统一到**会话静置标定**的地板：它是唯一在卡冷却时测出来的那一簇。
    floor_basis, floor_basis_src = _session_floor_basis(doc)
    ga = [_gated_at_floor(doc, r, floor_basis) for r in _config_rows(doc, "gated")]
    cl = [_closed_loop_at_floor(doc, r, floor_basis)
          for r in _config_rows(doc, "closed_loop")]
    ga = [v for v in ga if v is not None]
    cl = [v for v in cl if v is not None]
    if not ga or not cl:
        # 行不全时如实标未测，而不是拿两种基准的残值硬算
        qs.append({"id": "closed_loop_vs_gated", "group": "derived",
                   "label": "闭环实测与模型路径（gated）之差", "unit": "J/token",
                   "n_a": len(cl), "n_b": len(ga), "mean_a": None, "mean_b": None,
                   "diff": None, "ci": None, "method": "not_measured",
                   "basis_note": f"unified floor basis {floor_basis_src}"
                                 f"={floor_basis:.2f} W；行不足，未计算"})
        return qs
    d = describe_diff(cl, ga, rng=rng, resamples=resamples, seed=seed,
                      floor_frac=floors.get("process_exit_floor"))
    rel = (d["diff"] / statistics.fmean(ga)) if (d.get("diff") is not None and ga
                                                 and statistics.fmean(ga)) else None
    d.update({"id": "closed_loop_vs_gated", "group": "derived",
              "label": "闭环实测与模型路径（gated）之差", "unit": "J/token",
              "rel_diff": rel, "mean_a": statistics.fmean(cl) if cl else None,
              "mean_b": statistics.fmean(ga) if ga else None,
              "floor_key": "process_exit_floor",
              "floor_basis_W": floor_basis,
              "basis_note": f"两边都按统一地板基准重算（{floor_basis_src}"
                            f"={floor_basis:.2f} W）；混用基准会造出假的差值"})
    qs.append(d)
    return qs


def _session_idle_basis(doc: dict) -> tuple[float, str]:
    """统一服务态空闲基准：各会话静置标定的 serving 均值（W）。"""
    vals = []
    for s in doc.get("sessions", []) or []:
        st = ((s.get("calibration") or {}).get("states") or {}).get("serving") or {}
        if isinstance(st, dict) and st.get("median_W"):
            vals.append(float(st["median_W"]))
    if vals:
        return statistics.fmean(vals), f"会话静置标定均值(n={len(vals)})"
    return float(C.POWER_STATES_W["idle_serving_W"]), "canonical idle_serving_W"


def _config_rows(doc: dict, config: str) -> list[dict]:
    return [r for r in doc.get("rows", [])
            if r.get("config") == config and not r.get("error")]


def _session_floor_basis(doc: dict) -> tuple[float, str]:
    """统一地板基准：本产物各会话**静置标定**的 process_exit_floor 均值（W）。

    用它而不是每重复自测的地板：后者是在卡刚跑完负载、尚未衰变时测的。
    两个会话都没有标定时退到 canonical 的 floor_W，并如实标注来源。
    """
    vals = []
    for s in doc.get("sessions", []) or []:
        st = ((s.get("calibration") or {}).get("states") or {}).get(
            "process_exit_floor") or {}
        if isinstance(st, dict) and st.get("median_W"):
            vals.append(float(st["median_W"]))
    if vals:
        return statistics.fmean(vals), f"会话静置标定均值(n={len(vals)})"
    return float(C.POWER_STATES_W["floor_W"]), "canonical floor_W（会话标定缺失）"


def _gated_at_floor(doc: dict, row: dict, floor_w: float) -> float | None:
    """gated 两项式模型在统一地板下的 J/token：floor/λ + Δe。"""
    de = row.get("delta_e")
    lam = row.get("lam") or doc.get("lam")
    if de is None or not lam:
        return None
    return floor_w / float(lam) + float(de)


def _closed_loop_at_floor(doc: dict, row: dict, floor_w: float) -> float | None:
    """闭环在统一地板下的 J/token：(E_active + floor·(H−ON)) / tokens。

    E_active 与 on_real、tokens 都与地板无关，因此换基准只需重算待机项——
    这正是"两边必须同基准"能做到的原因。
    """
    ea, on, tok = row.get("E_active_J"), row.get("on_real_s"), row.get("tokens")
    hh = row.get("horizon_h") or 24.0
    if ea is None or on is None or not tok:
        return None
    idle = floor_w * max(float(hh) * 3600.0 - float(on), 0.0)
    return (float(ea) + idle) / float(tok)


def variance_split(doc: dict) -> list[dict]:
    """会话内 vs 会话间。会话只有一个时，会话间如实标为未测。"""
    groups: dict = {}
    for r in doc.get("rows", []):
        sid = r.get("session_id") or "unknown"
        groups.setdefault(sid, []).append(r)
    out = []
    for config, field in (("batch_256", "delta_e"), ("always_on", "J_per_token"),
                          ("gated", "J_per_token"), ("closed_loop", "J_per_token")):
        per_session = {}
        for sid, rs in groups.items():
            vals = [float(r[field]) for r in rs
                    if r.get("config") == config and isinstance(r.get(field), (int, float))
                    and not r.get("error")]
            if vals:
                per_session[sid] = vals
        if not per_session:
            out.append({"config": config, "field": field, "n_sessions": 0,
                        "within_sd": None, "between_sd": None,
                        "note": "not measured"})
            continue
        within = [statistics.stdev(v) for v in per_session.values() if len(v) > 1]
        means = [statistics.fmean(v) for v in per_session.values()]
        between = statistics.stdev(means) if len(means) > 1 else None
        grand = statistics.fmean([x for v in per_session.values() for x in v])
        out.append({
            "config": config, "field": field,
            "n_sessions": len(per_session),
            "n_per_session": {k: len(v) for k, v in per_session.items()},
            "grand_mean": grand,
            "within_sd": statistics.fmean(within) if within else 0.0,
            "between_sd": between,
            "within_rel": (statistics.fmean(within) / grand) if within and grand else 0.0,
            "between_rel": (between / grand) if between and grand else None,
            "note": ("在本产物内可测（>=2 个会话）" if between is not None else
                     "**会话间分量未测**：本产物只有 1 个会话。用历史同逻辑状态"
                     "空闲态的跨会话散布作参考底线（见 between_session）。"
                     "要真正测它，请在不同日期用 --resume 续跑。"),
        })
    return out


def between_session_report(doc: dict) -> dict:
    hist = historical_idle(doc)
    camp = campaign_calibrations(doc)
    report: dict = {}
    for state in ("serving", "process_exit_floor", "context_only", "pre_context"):
        # 条目是 (label, value, source, comparable)
        entries = list(hist.get(state, [])) + list(camp.get(state, []))
        values = [v for _, v, _, _ in entries]
        comparable = [v for _, v, _, ok in entries if ok]
        sp = spread(values)
        sp_c = spread(comparable)
        camp_values = [v for _, v, _, _ in camp.get(state, [])]
        report[state] = {
            "entries": [{"label": label, "value_W": value, "source": src,
                         "comparable_same_logical_state": ok}
                        for label, value, src, ok in entries],
            "n": sp["n"], "mean_W": sp["mean"], "min_W": sp["min"],
            "max_W": sp["max"], "spread_W": sp["spread"], "spread_frac": sp["frac"],
            "n_comparable": sp_c["n"], "spread_W_comparable": sp_c["spread"],
            "spread_frac_comparable": sp_c["frac"],
            "campaign_entries": len(camp_values),
            "campaign_spread_W": spread(camp_values)["spread"],
        }
    return report


def canonical_cross_check(doc: dict) -> list[dict]:
    """canonical 里的空闲常量必须与产物一致——不一致就直说。"""
    st = json.loads(C.P_STATES.read_text(encoding="utf-8"))["states"]
    ctx = json.loads(C.P_CTX_RESIDUAL.read_text(encoding="utf-8"))["phases"]
    phase = {p["phase"]: p for p in ctx}
    pairs = [
        ("floor_W", C.POWER_STATES_W["floor_W"],
         phase["7_after_exit"]["median_W"], "context_residual_a800.json 7_after_exit"),
        ("idle_serving_W", C.POWER_STATES_W["idle_serving_W"],
         st["S_loaded"]["power_W_median"], "power_states_a800.json S_loaded"),
        ("idle_context_W", C.POWER_STATES_W["idle_context_W"],
         st["S_context"]["power_W_median"], "power_states_a800.json S_context"),
        ("idle_empty_cache_W", C.POWER_STATES_W["idle_empty_cache_W"],
         st["S_empty"]["power_W_median"], "power_states_a800.json S_empty"),
    ]
    out = []
    for name, cv, av, src in pairs:
        out.append({"canonical_key": name, "canonical_W": cv, "artifact_W": av,
                    "source": src, "diff_W": av - cv,
                    "agree": abs(av - cv) < 0.01})
    # pre-context：canonical 的 45.18 来自 lever_audit_ext 的 idle_W
    sweep = json.loads(C.P_SWEEP.read_text(encoding="utf-8"))
    out.append({"canonical_key": "idle_prectx_W",
                "canonical_W": C.POWER_STATES_W["idle_prectx_W"],
                "artifact_W": sweep["idle_W"], "source": "sweep_ext_a800.json idle_W",
                "diff_W": sweep["idle_W"] - C.POWER_STATES_W["idle_prectx_W"],
                "agree": abs(sweep["idle_W"] - C.POWER_STATES_W["idle_prectx_W"]) < 0.01})
    return out


# ---------------------------------------------------------------------------
# §4.5 第二张表（Claim | Value | Can this setup resolve it?）
# ---------------------------------------------------------------------------


def claims_table(doc: dict, qs: dict, bs: dict, floors: dict) -> list[dict]:
    """逐行复刻 PAPER.md §4.5 第二张表的形状。能算的算，算不出的写 not measured。"""

    def q(qid: str) -> dict:
        return qs.get(qid, {})

    def ci_txt(item: dict, fmt: str = ".4f", scale: float = 1.0) -> str:
        if item.get("mean") is None:
            return "not measured"
        mean_txt = format(item["mean"] * scale, fmt)
        lo, hi = item.get("ci_low"), item.get("ci_high")
        if lo is None or hi is None:
            # 单一空闲对算出来的派生量：本身没有重复区间。
            # 这里必须**显式**写出来，否则读者会以为它也有 CI。
            method = item.get("ci_method") or "no_interval"
            return f"{mean_txt}（无区间：{method}）"
        return f"{mean_txt} [{format(lo * scale, fmt)}, {format(hi * scale, fmt)}]"

    rows: list[dict] = []

    # 1. batch 杠杆 vs 其它旋钮
    s = q("batch_span")
    span_txt = (f"{s['mean']:.1f}x [95% CI {s['ci_low']:.1f}-{s['ci_high']:.1f}]"
                if s.get("mean") is not None else "not measured")
    if s.get("mean") is not None:
        rel = s["rel_half_width"]
        ok = s["ci_low"] > 1.0 and rel is not None \
            and rel < (s.get("floor_frac") or 1.0)
        verdict = (f"**Yes** — 区间 ±{rel:.2%} 窄于底线 "
                   f"{(s.get('floor_frac') or 0):.1%}，且与 1 的差远超区间"
                   if ok else f"**No** — 区间 ±{rel:.2%} 宽于底线")
    else:
        verdict = "not measured"
    rows.append({
        "claim": "batch lever vs everything else",
        "value": f"{span_txt} vs 1.13x (prompt length; **not measured here** — 本产物"
                 f"只重复了 batch 网格)",
        "resolvable": verdict,
        "basis": "repeat_a800.json batch_span（逐重复算 Δe(1)/Δe(256)）",
    })

    # 2. Δe 份额
    sh = q("delta_e_share")
    if sh.get("mean") is not None:
        rel2 = sh["rel_half_width"]
        share_val = f"{ci_txt(sh, '.3%')}"
        verdict2 = (f"**Yes** — 份额本身与 100% 差两个数量级（区间相对 ±{rel2:.1%}）"
                    if sh["mean"] < 0.05 else "**No** — 份额不在数量级差异上")
    else:
        share_val, verdict2 = "not measured", "not measured"
    rows.append({
        "claim": "Δe share of energy at λ=4, B=256",
        "value": share_val, "resolvable": verdict2,
        "basis": "逐重复 Δe/(P_idle/λ+Δe)，基线用该重复自测的服务态空闲",
    })

    # 3. 门控 vs 常开
    gv = q("gating_saving")
    rows.append({
        "claim": "gating vs always-on",
        "value": (f"{ci_txt(gv, '.2%')}" if gv.get("mean") is not None
                  else "not measured"),
        "resolvable": ("**Yes** — 效应是底线的 "
                       f"{gv['mean'] / floors['process_exit_floor']:.0f} 倍"
                       if gv.get("mean") is not None
                       and floors.get("process_exit_floor") else "not measured"),
        "basis": "逐重复 1 - J_gated/J_always_on",
    })

    # 4. consolidation K=4（不在本产物里，取 canonical 的实测值）
    cons = C.load_consolidation()
    k4 = max(cons["idle_W"])
    saving4 = 1.0 - (cons["idle_W"][k4] / k4) / cons["idle_W"][1]
    rows.append({
        "claim": f"consolidation K={k4}",
        "value": f"{saving4:.1%}（canonical 实测，**单次运行**）",
        "resolvable": "**No** — 本产物未重复该量（单次运行，无区间）",
        "basis": "canonical.load_consolidation()",
    })

    # 5. 选择改进而总账不动
    ds = C.DEADLINE_SWEEP
    base = [r for r in ds["rows"] if r["name"] == "duty"][0]
    best = min((r for r in ds["rows"] if r["name"] != "duty"),
               key=lambda r: r["weighted_wake_carbon"])
    sel = 1.0 - best["weighted_wake_carbon"] / base["weighted_wake_carbon"]
    rows.append({
        "claim": "selection improves while total does not",
        "value": (f"{sel:.1%} (selection, canonical) vs **0.37%** (total energy; "
                  f"**引用 PAPER.md §4.5 原文**——canonical.DEADLINE_SWEEP 未存"
                  f"固定视界的总能量，本脚本不替它编一个数)"),
        "resolvable": f"**No** — 本产物未重复该量；且 0.37% 远低于底线 "
                      f"{floors['worst']:.1%}",
        "basis": "canonical.DEADLINE_SWEEP（选取最优行）",
    })

    # 6. 三条路径的一致性：本产物能给两条路径的区间
    #
    # ⚠️ 判定逻辑此前写错过：它拿「分辨率 ±rel_half」去跟「声称的 0.03%」比，
    #    只要 rel_half 比 0.03% 小就判 "No"（还印出「约 0 倍粗」这种废话）。
    #    正确的问法是：**实测的差值本身，与声称的一致性相比是否成立？**
    #    ——差值 +0.04% 对声称的 0.03%，且 CI 半宽 ±0.01%，即声称值落在实测区间附近 ⇒ 成立。
    d = q("closed_loop_vs_gated")
    CLAIMED_AGREEMENT = 0.0003        # 论文声称的一致性 0.03%
    if d.get("diff") is not None:
        rel_half = d["rel_half_width"]
        rel_diff = abs(d.get("rel_diff") or 0.0)
        zero = ("区间**跨 0**：两条路径的差在这个设置下不可分辨（零结果）"
                if not d["excludes_zero"] else "区间不跨 0：两条路径的差可分辨")
        val = (f"闭环 vs 模型路径：{d['diff']:+.4f} J/token "
               f"（相对 {d['rel_diff']:+.2%}）[95% CI {d['ci_low']:+.4f}, "
               f"{d['ci_high']:+.4f}]；{zero}")
        if rel_diff <= max(2 * CLAIMED_AGREEMENT, CLAIMED_AGREEMENT + rel_half):
            resolv = (f"**Yes（成立）** — 实测差 {rel_diff:.2%}，与论文声称的 "
                      f"{CLAIMED_AGREEMENT:.2%} 同量级（CI 半宽 ±{rel_half:.2%}）。"
                      f"⚠️ 该差值**只在两边用同一地板基准时才有意义**——"
                      f"混用基准会造出 ±7% 量级的假差值（2026-09 事故）")
        else:
            resolv = (f"**No** — 实测差 {rel_diff:.2%} 明显大于声称的 "
                      f"{CLAIMED_AGREEMENT:.2%}（CI 半宽 ±{rel_half:.2%}）；"
                      f"论文那句话需要改写为实测值")
    else:
        val, resolv = "not measured", "not measured"
    rows.append({
        "claim": "three-route agreement on gated J/token",
        "value": val, "resolvable": resolv,
        "basis": "repeat_a800.json gated vs closed_loop（两样本区间）",
    })

    # 7. 24h 活环跨占空比散布
    rows.append({
        "claim": "24 h live-loop spread across duty cycles",
        "value": "not measured — 本产物只重复了**一个** deadline/窗口配置",
        "resolvable": ("**No** — 要测它得重复 deadline 扫描（见 "
                       "data/results/long_*.json / eval/long_horizon_check.py）"),
        "basis": "无",
    })

    # 8. 时间选择的贡献
    curve = [r for r in C.load_curve() if float(r["lam"]) == 4.0]
    if curve:
        space = max(1.0 - float(r["c_star"]) / float(r["c_mean"]) for r in curve)
        import json as _json
        sweep_doc = _json.loads(C.P_SWEEP.read_text(encoding="utf-8"))
        base_w = C.POWER_STATES_W["idle_serving_W"]

        def de(b):
            for r in sweep_doc["rows"]:
                if r["kind"] == "batch" and r["dtype"] == "bfloat16" \
                        and int(r["batch"]) == b:
                    return (r["load_W"] - base_w) / r["tok_per_s"]
            return None

        d1, d2 = de(1), de(256)
        sigma = d2 / (base_w / 4.0 + d2) if d2 else None
        pp = space * sigma * 100 if sigma else None
        val = (f"{pp:.3f} pp（= 空间 {space:.1%} × σ {sigma:.3%}；"
               f"**canonical 派生量，本产物未重复**）") if pp is not None else "not measured"
    else:
        val = "not measured"
    rows.append({
        "claim": "time-selection contribution",
        "value": val,
        "resolvable": f"**No** — 低于底线 {floors['worst']:.1%}，且本产物没有它的重复",
        "basis": "canonical.load_curve() + canonical.P_SWEEP（σ 由 Δe 与 P_idle 推）",
    })

    # 9. 碳感知 vs 碳盲（选择指标）
    pol = None
    for r in rows_of(doc, "closed_loop"):
        pol = r.get("policy")
        break
    # token 加权唤醒碳强度：碳感知反而更脏——**由 canonical 的实测值算出**，不手抄
    _duty = C.CLOSED_LOOP["always_on_duty"]["weighted_wake_carbon"]
    _stz = C.CLOSED_LOOP["scale_to_zero"]["weighted_wake_carbon"]
    sel_worse = _stz / _duty - 1.0
    rows.append({
        "claim": "carbon-aware vs carbon-blind on selection",
        "value": (f"+{sel_worse:.1%} worse（= {_stz} / {_duty} − 1，算自 "
                  f"canonical.CLOSED_LOOP 的唤醒碳强度；**单次运行**；"
                  f"本产物只重复了 policy={pol} 的一个配置）"),
        "resolvable": ("**No** — 本产物只重复了单一策略，两次单跑的对照仍分辨不出 "
                       "0.6%–5% 的差别"),
        "basis": "canonical.CLOSED_LOOP（weighted_wake_carbon）",
    })

    # ---- 本产物新增：重复本身带来的可分辨结论 ----
    extra = []
    for qid, label in (("gated_J_per_token", "gated J/token 的可重复性"),
                       ("always_on_J_per_token", "always-on J/token 的可重复性"),
                       ("closed_loop_J_per_token", "闭环 J/token 的可重复性"),
                       ("delta_e_256", "Δe(B=256) 的可重复性")):
        item = q(qid)
        if item.get("mean") is None:
            extra.append({"claim": label, "value": "not measured",
                          "resolvable": "not measured", "basis": "—"})
            continue
        rel = item["rel_half_width"]
        extra.append({
            "claim": label,
            "value": f"{ci_txt(item, '.4f')}（相对 CI 半宽 ±{rel:.2%}）",
            "resolvable": ("**Yes** — 区间窄于底线" if rel is not None
                           and rel < (item.get("floor_frac") or 1.0)
                           else f"**No** — 区间半宽 ±{rel:.2%} 宽于底线 "
                                f"{(item.get('floor_frac') or 0):.1%}"),
            "basis": "repeat_a800.json（逐次原始量 + "
                     f"{item['ci_method']} 区间）",
        })
    return rows + extra


# ---------------------------------------------------------------------------
# 打印
# ---------------------------------------------------------------------------


def print_quantity_table(qs: list[dict], title: str, group: str) -> None:
    print("=" * 118)
    print(title)
    print("=" * 118)
    hdr = (f"  {'量':<40}{'n':>3}{'均值':>13}{'sd':>12}{'95% CI':>27}"
           f"{'min':>11}{'max':>11}{'跨0':>6}{'超底线':>8}")
    print(hdr)
    print("  " + "-" * 114)
    for q in qs:
        if q.get("group", "campaign") != group:
            continue
        if q.get("mean") is None:
            print(f"  {q['label'][:39]:<40}{q.get('n', 0):>3}"
                  f"{'not measured':>13}{'':>12}{'':>27}{'':>11}{'':>11}"
                  f"{'':>6}{'':>8}")
            continue
        ci = f"[{q['ci_low']:.4g}, {q['ci_high']:.4g}]"
        ex0 = "yes" if q["excludes_zero"] else "NO"
        exf = "yes" if q["exceeds_floor"] else "no"
        print(f"  {q['label'][:39]:<40}{q['n']:>3}{q['mean']:>13.4g}"
              f"{q['sd']:>12.4g}{ci:>27}{q['min']:>11.4g}{q['max']:>11.4g}"
              f"{ex0:>6}{exf:>8}")
    print("  图例：跨0 = 95% CI 是否排除 0（NO 即零结果）；"
          "超底线 = CI 半宽是否超过该量的分辨底线")
    print()


def main() -> int:
    # Windows 控制台默认 GBK，而本脚本的汇总里有 `⚠`（U+26A0）之类不在 GBK 的字符，
    # 直接写 stdout 会抛 UnicodeEncodeError——**算完了却打不出来**。
    # （同类问题此前在 remote/probe_gap_power.py 与 scripts/remote_run.py 各犯过一次。）
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(
        description="E4 分析：置信区间 + 会话内/会话间方差分解 + §4.5 表格")
    ap.add_argument("--artifact", default=str(P_REPEAT))
    ap.add_argument("--json-out", default=str(P_OUT))
    ap.add_argument("--boot", type=int, default=BOOT_RESAMPLES)
    ap.add_argument("--seed", type=int, default=BOOT_SEED)
    args = ap.parse_args()

    doc = load_artifact(Path(args.artifact))
    rng = random.Random(args.seed)

    bs = between_session_report(doc)
    # ⚠️ 分辨底线要用**同一逻辑状态**的散布（spread_frac_comparable），
    # 不是把"进程启动"混进"进程退出"的那个大数。
    # 此前头部印的是后者（7.4%），而逐量判定用的是前者（3.3%）——
    # 同一份报告里两个底线，读者无从判断该信哪个。现在统一取前者。
    def _cmp(state: str) -> float | None:
        b = bs.get(state) or {}
        return b.get("spread_frac_comparable") or b.get("spread_frac")

    floors = {
        "serving": _cmp("serving"),
        "process_exit_floor": _cmp("process_exit_floor"),
        "context_only": _cmp("context_only"),
        "pre_context": _cmp("pre_context"),
    }
    floors["all_entries"] = {
        "serving": (bs.get("serving") or {}).get("spread_frac"),
        "process_exit_floor": (bs.get("process_exit_floor") or {}).get("spread_frac"),
        "context_only": (bs.get("context_only") or {}).get("spread_frac"),
        "pre_context": (bs.get("pre_context") or {}).get("spread_frac"),
    }
    # ⚠️ 只挑数值项：floors 里现在还有一个 all_entries 子字典（供审计打印），
    # 直接 max() 会 TypeError: '>' not supported between 'dict' and 'float'。
    emp = [f for f in floors.values() if isinstance(f, (int, float)) and f]
    # 保守取法：论文的 3% 与实测跨会话散布取较大者
    worst = max([PAPER_RESOLUTION_FLOOR_FRAC] + emp) if emp else \
        PAPER_RESOLUTION_FLOOR_FRAC
    floors["paper"] = PAPER_RESOLUTION_FLOOR_FRAC
    floors["worst"] = worst
    for k in ("serving", "process_exit_floor"):
        if floors.get(k) is None:
            floors[k] = PAPER_RESOLUTION_FLOOR_FRAC

    qs = build_quantities(doc, rng, args.boot, args.seed, floors)
    qmap = {q["id"]: q for q in qs}
    vs = variance_split(doc)
    cc = canonical_cross_check(doc)

    print("=" * 118)
    print("E4 误差棒：置信区间与会话内/会话间方差分解")
    print("=" * 118)
    print(f"  产物      {args.artifact}")
    print(f"  campaign  {doc.get('campaign_id', '(未记)')}   "
          f"n_repeats={doc['n_repeats']}  seed={doc['seed']}  "
          f"模型 {doc['model']}")
    print(f"  采样      {doc['sampling_hz']} Hz  会话数 {len(doc.get('sessions') or [])}"
          f"  行数 {len(doc['rows'])}")
    print(f"  λ         {doc.get('lam')}   batch {doc.get('batches')}")
    print(f"  CI 方法   n >= {BOOT_MIN_N} 用分位数 bootstrap（{args.boot} 次，"
          f"种子 {args.seed}）；n < {BOOT_MIN_N} 用 Student-t（逐量标注理由）")
    print(f"  分辨底线  论文 §4.5 引用 {PAPER_RESOLUTION_FLOOR_FRAC:.1%}；"
          f"本产物实测**同一逻辑状态**跨会话散布 "
          f"{('、'.join(f'{k} {v:.1%}' for k, v in floors.items() if k in ('serving', 'process_exit_floor', 'context_only', 'pre_context') and v))}")
    print(f"            （含「不同逻辑状态」的保守大数仅供审计："
          f"{('、'.join(f'{k} {v:.1%}' for k, v in (floors.get('all_entries') or {}).items() if v))}）")
    print(f"            逐量判定用它自己主导项的散布（Δe/always-on 用 serving，"
          f"gated/闭环用 process_exit_floor）；")
    print(f"            对没有任何重复的引用量用较保守者 **{worst:.2%}**。")
    print()

    print_quantity_table(qs, "【逐量统计】能分辨的与不能分辨的（逐次原始量）", "campaign")
    print_quantity_table(qs, "【次要量】负载功率与吞吐", "secondary")

    d = qmap["closed_loop_vs_gated"]
    print("=" * 118)
    print("【差值】闭环实测 vs 模型路径（这是 §4.5 的「三路径一致」那条）")
    print("=" * 118)
    if d.get("diff") is None:
        print("  not measured")
    else:
        print(f"  闭环 {d['mean_a']:.4f} J/token  vs  gated {d['mean_b']:.4f} J/token")
        print(f"  差 {d['diff']:+.4f} J/token（相对 {d['rel_diff']:+.2%}）"
              f"  95% CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]"
              f"  方法 {d['ci_method']}")
        print(f"  方法理由：{d['ci_reason']}")
        print(f"  跨 0：{'是（零结果）' if not d['excludes_zero'] else '否'}；"
              f"CI 半宽 ±{d['rel_half_width']:.2%} "
              f"（声称的一致性 0.03% 的 {d['rel_half_width'] / 0.0003:.0f} 倍）")
    print()

    sk = {c: skipped(doc, c) for c in
          sorted({r.get("config") for r in doc["rows"]})}
    bad = {c: n for c, n in sk.items() if n}
    if bad:
        print("  失败/未测行（未计入上面的统计，也不静默丢弃）：")
        for c, n in bad.items():
            print(f"      {c}: {n} 行")
        print()
    else:
        print("  失败/未测行：无（所有配置的每一行都计入了统计）\n")

    print("=" * 118)
    print("【方差分解】会话内 vs 会话间")
    print("=" * 118)
    print(f"  {'配置':<16}{'会话数':>7}{'总均值':>13}{'会话内 sd':>13}{'相对':>9}"
          f"{'会话间 sd':>14}{'相对':>9}")
    print("  " + "-" * 88)
    for v in vs:
        if v["n_sessions"] == 0 or v["grand_mean"] is None:
            print(f"  {v['config']:<16}{v['n_sessions']:>7}   not measured")
            continue
        b_sd = "  not measured" if v["between_sd"] is None else f"{v['between_sd']:.4g}"
        b_rel = "" if v["between_rel"] is None else f"{v['between_rel']:.2%}"
        print(f"  {v['config']:<16}{v['n_sessions']:>7}{v['grand_mean']:>13.4g}"
              f"{v['within_sd']:>13.4g}{v['within_rel']:>9.2%}"
              f"{b_sd:>14}{b_rel:>9}")
    for v in vs:
        if v["between_sd"] is None:
            print(f"\n  注意：{v['config']} {v['note']}")
            break
    print()

    print("=" * 118)
    print("【会话间对照】同一逻辑状态在不同会话/不同脚本里的空闲功率")
    print("=" * 118)
    for state in ("serving", "process_exit_floor", "context_only", "pre_context"):
        b = bs[state]
        print(f"  {state}：n={b['n']}  均值 {fnum(b['mean_W'], '.2f')} W  "
              f"散布 {fnum(b['spread_W'], '.2f')} W"
              f"（{fnum((b['spread_frac'] or 0) * 100, '.1f')}%）"
              f"   [只算同一逻辑状态：{fnum(b['spread_W_comparable'], '.2f')} W = "
              f"{fnum((b['spread_frac_comparable'] or 0) * 100, '.1f')}%]")
        for e in b["entries"]:
            mark = "" if e["comparable_same_logical_state"] else "  [不同逻辑状态]"
            print(f"      {e['value_W']:>7.2f} W  {e['label']}  ← {e['source']}{mark}")
    print()
    print("  canonical 与产物的交叉核对（不一致就是口径漂移）：")
    for c in cc:
        flag = "一致" if c["agree"] else "不一致"
        print(f"      {c['canonical_key']:<22}{c['canonical_W']:>8.2f} W vs "
              f"{c['artifact_W']:>8.2f} W  {flag}（{c['source']}）")
    print()

    claims = claims_table(doc, qmap, bs, floors)

    print("=" * 118)
    print("【PAPER.md §4.5 第二张表】可直接替换（列形状完全一致）")
    print("=" * 118)
    print("| Claim | Value | Can this setup resolve it? |")
    print("|---|---|---|")
    for c in claims:
        print(f"| {c['claim']} | {c['value']} | {c['resolvable']} |")
    print()

    out_doc = {
        "schema": "uncertainty/v1",
        "generated_utc": utc(),
        "script": "eval/uncertainty.py",
        "artifact": {
            "path": str(args.artifact), "schema": doc.get("schema"),
            "campaign_id": doc.get("campaign_id"), "session_id": doc.get("session_id"),
            "model": doc["model"], "started_utc": doc["started_utc"],
            "n_repeats": doc["n_repeats"], "seed": doc["seed"],
            "sampling_hz": doc["sampling_hz"], "sessions": len(doc.get("sessions") or []),
            "rows": len(doc["rows"]), "lam": doc.get("lam"),
            "batches": doc.get("batches"),
        },
        "method": {
            "alpha": ALPHA,
            "rule": f"n >= {BOOT_MIN_N} → 分位数 bootstrap；n < {BOOT_MIN_N} → Student-t",
            "bootstrap_resamples": args.boot, "bootstrap_seed": args.seed,
            "t_table": "双侧 95% Student-t 临界值，df=1..30，df>30 用 1.960",
        },
        "resolution_floor": {
            "paper_frac": PAPER_RESOLUTION_FLOOR_FRAC,
            "paper_source": "PAPER.md §4.5 原文（约 3% of energy）",
            "empirical_frac_by_state": {k: floors[k] for k in
                                        ("serving", "process_exit_floor",
                                         "context_only", "pre_context")},
            "used_frac": worst,
            "used_rule": "max(论文 3%, 实测跨会话散布)——取保守者",
        },
        "quantities": qs,
        "variance_split": vs,
        "between_session": bs,
        "canonical_cross_check": cc,
        "claims": claims,
        "skipped_rows": {c: skipped(doc, c) for c in
                         sorted({r.get("config") for r in doc["rows"]})},
    }
    json_out = Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out_doc, ensure_ascii=False, indent=1)
    # 写盘失败也**不能静默**：这个产物是 §4.5 表格的唯一可再生成来源。
    # 三次重试是为 Windows 上偶发的文件占用/杀软锁（本会话真的碰到过一次：
    # 表格打印完整、退出码 1、json 未生成；随后 4 次同样的运行全部成功且无法复现）。
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            json_out.write_text(text, encoding="utf-8")
            last_err = None
            break
        except OSError as e:
            last_err = e
            time.sleep(0.5)
    if last_err is not None:
        print(f"[error] 写 {json_out} 失败（已重试 3 次）：{last_err}", file=sys.stderr)
        return 1
    print(f"[write] {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
