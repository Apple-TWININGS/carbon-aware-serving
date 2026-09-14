#!/usr/bin/env python3
"""E3 分析：continuous batching（vLLM）下的杠杆层级 vs 静态批。

回答的问题
----------
`PAPER.md` 5.1 的层级表（「只有 batch 是一阶杠杆，其余旋钮 < 15%」）**全部测自静态批**。
生产服务用 continuous batching，而且 fp8/int8 权重、KV-cache 量化、speculative decoding
那三条**根本没测**。本脚本把 E3 产物
（`remote/serve_vllm_levers.py` -> `data/results/vllm_levers_a800.json`）与静态批的
`canonical.lever_ranges()` 并排，给出三类裁决之一：

  * **preserved** —— batch 的动态范围仍是其余杠杆的 >= 10 倍，且每个可判定的非 batch
    杠杆都 < 20%（即 < 1.20x）；
  * **broken**    —— 任一可判定的非 batch 杠杆 >= 20%：按 `EXPERIMENTS.md` 的 E3 判据，
    `PAPER.md` 5.1 的措辞必须从「batch 之外没有一阶杠杆」退回
    「在静态批服务模型下……」，并把量化重新列为第二阶杠杆；
  * **undecidable** —— 没有任何杠杆打破判据，但至少有一个杠杆**测不出**
    （不支持 / 未配置 / 被预算跳过 / 只有单点）。**「测不出」不是「无影响」**，
    这是本仓库最容易犯的错，所以它单独占一档。

口径（与 `eval/lever_summary.py` 一致）
--------------------------------------
    Δe = (P_load - P_idle) / throughput

`P_idle` 默认取**产物内实测的服务态空闲**（`header.idle_W`，同一会话、引擎已加载、
无在途请求）——这正是可比性契约要求的基线。静态批那一侧用
`canonical.POWER_STATES_W["idle_serving_W"]`（另一次会话的静态批基线），因此
**两张表只有动态范围（比值）可以直接并排，绝对 Δe 不行**；脚本会把这条差异打印出来。

质量代理
--------
每一行都带「贪心输出 vs bf16 基线逐位置一致率」。**一致率掉下去的行，其能量优势一律
不被计为胜利**（脚本会逐行列出并给出明确警告）。缺质量代理的行同样被标记——
没有质量代理就无法排除「用坏输出换能量」。

用法
----
    python eval/vllm_lever_summary.py
    python eval/vllm_lever_summary.py --json <别的产物> --quality-threshold 0.995
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 直接以脚本方式运行时 sys.path[0] 是 eval/，`from eval import canonical` 会失败。
sys.path.insert(0, str(ROOT))

DEFAULT_JSON = ROOT / "data/results/vllm_levers_a800.json"

# 协议 4（EXPERIMENTS.md）：缺字段的产物由分析脚本**拒绝加载**，不给默认值。
REQUIRED_HEADER = ("model", "vllm_version", "gpu_name", "started_utc", "load_type",
                   "gpu_indices", "sampling_hz", "rows")

# (产物里的 kind, 显示名, canonical lever_ranges() 里对应的键)
LEVERS = (
    ("concurrency", "并发/batch（max_num_seqs）", "batch"),
    ("precision", "权重精度", "dtype"),
    ("kv_dtype", "KV-cache dtype", None),
    ("speculative", "speculative decoding", None),
    ("prompt_len", "prompt 长度", "prompt_len"),
    ("out_len", "生成长度", "out_len"),
)
NON_BATCH = ("precision", "kv_dtype", "speculative", "prompt_len", "out_len")
BATCH_EFFECT_RULE = 10.0     # 判据①：batch 动态范围 >= 其余杠杆的 10 倍
NON_BATCH_LIMIT = 1.20       # 判据②：非 batch 杠杆 < 20%（即 < 1.20x）

PREC_ORDER = {"bfloat16": 0, "bf16": 0, "float16": 1, "fp8": 2, "int8": 3}
KV_ORDER = {"auto": 0}
STATUS_OK = "ok"


def _force_utf8_stdout() -> None:
    """Windows 控制台默认代码页装不下 Δ/⚠ 这类字符；显式改 UTF-8，避免打印时崩掉。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 加载与拒绝
# ---------------------------------------------------------------------------

def load_artifact(path: Path) -> dict:
    if not path.exists():
        print(f"[fatal] 缺少产物：{path}", file=sys.stderr)
        print("        本脚本**不会**回退到常量：拿静态批的数字冒充连续批，"
              "正是 E3 要修的错误。", file=sys.stderr)
        print("\n        生成步骤（在 A800 上）：", file=sys.stderr)
        print("          python scripts/remote_run.py remote/serve_vllm_levers.py \\",
              file=sys.stderr)
        print("              /root/autodl-tmp/lever_audit -- \\", file=sys.stderr)
        print("              --model <本地模型目录> --max-hours 4 \\", file=sys.stderr)
        print("              --out /root/autodl-tmp/lever_audit/vllm_levers.json",
              file=sys.stderr)
        print("          python scripts/fetch_audit.py     "
              "# 取回成 data/results/vllm_levers_a800.json", file=sys.stderr)
        print("\n        先看网格与可比性契约（任何机器都能跑）："
              "python remote/serve_vllm_levers.py --dry-run", file=sys.stderr)
        raise SystemExit(2)

    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[fatal] 产物不是合法 JSON: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2)

    missing = [k for k in REQUIRED_HEADER if k not in doc]
    if missing:
        print(f"[fatal] 产物缺少自描述字段 {missing}：拒绝加载"
              f"（EXPERIMENTS.md 协议 4：缺字段的产物不给默认值）", file=sys.stderr)
        raise SystemExit(2)
    if doc.get("idle_W") is None:
        print("[fatal] 产物没有本会话实测的服务态空闲（header.idle_W = null）："
              "Δe 没有基线，无法与静态批并排。", file=sys.stderr)
        raise SystemExit(2)
    if not doc.get("rows"):
        print("[fatal] 产物里没有 rows。", file=sys.stderr)
        raise SystemExit(2)
    return doc


# ---------------------------------------------------------------------------
# Δe 与分组
# ---------------------------------------------------------------------------

def de(row: dict, idle_W: float):
    """(P_load - P_idle) / throughput；缺量或非正吞吐返回 None（不猜）。"""
    lw, tps = row.get("load_W"), row.get("tok_per_s")
    if lw is None or tps is None:
        return None
    try:
        lw, tps = float(lw), float(tps)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lw) and math.isfinite(tps)) or tps <= 0:
        return None
    return (lw - idle_W) / tps


def lever_value(row: dict, kind: str) -> tuple:
    """(排序键, 显示名)。非 ok 的行用 label 显示，否则 unsupported 的 fp8 行会和
    「没测」的 speculative 行一样显示成配置默认值，读起来像两个相同的点。"""
    if kind == "concurrency":
        c = row.get("concurrency") or 0
        return (c, f"max_num_seqs={c}")
    if kind == "precision":
        p = str(row.get("precision"))
        return (PREC_ORDER.get(p, 9), p)
    if kind == "kv_dtype":
        k = str(row.get("kv_dtype"))
        return (KV_ORDER.get(k, 9), k)
    if kind == "speculative":
        s = str(row.get("speculative"))
        return (0 if s == "none" else 1, s)
    if kind == "prompt_len":
        n = row.get("prompt_chars") or 0
        return (n, f"{row.get('prompt_name')} ({n} 字符)")
    if kind == "out_len":
        n = row.get("new_tokens") or 0
        return (n, f"{n} token")
    return (0, str(row.get("label")))


def lever_label(row: dict, kind: str) -> str:
    if row.get("status") != STATUS_OK and row.get("label"):
        return str(row["label"])
    return lever_value(row, kind)[1]


def group_rows(doc: dict) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {k: [] for k, _, _ in LEVERS}
    for r in doc.get("rows", []):
        k = r.get("kind")
        if k in groups:
            groups[k].append(r)
    for k in groups:
        groups[k].sort(key=lambda r: lever_value(r, k))
    return groups


def analyse(rows: list[dict], idle_W: float, kind: str) -> dict:
    ok = [r for r in rows if r.get("status") == STATUS_OK and de(r, idle_W) is not None]
    bad = [r for r in rows if r.get("status") != STATUS_OK]
    res = {"kind": kind, "rows": rows, "ok": ok, "bad": bad,
           "range": None, "effect": None, "best": None, "worst": None,
           "state": "undecidable", "why": ""}
    if len(ok) < 2:
        statuses: dict[str, int] = {}
        for r in bad:
            statuses[str(r.get("status"))] = statuses.get(str(r.get("status")), 0) + 1
        detail = ("、".join(f"{k} x{v}" for k, v in sorted(statuses.items()))
                  or "可用行不足")
        res["why"] = (f"只有 {len(ok)} 个可用点（需要 >= 2 才算得出动态范围）；"
                      f"非 ok 行：{detail} —— **测不出不等于无影响**")
        return res
    ok_sorted = sorted(ok, key=lambda r: de(r, idle_W))
    best, worst = ok_sorted[0], ok_sorted[-1]
    d_best, d_worst = de(best, idle_W), de(worst, idle_W)
    if d_best <= 0:
        res["why"] = (f"最小的 Δe = {d_best:.4f} J/token 非正：负载段功率不高于服务态空闲，"
                      f"口径可疑，拒绝据此下结论")
        return res
    rng = d_worst / d_best
    res.update({"best": best, "worst": worst, "range": rng, "effect": rng - 1.0,
                "state": "decidable"})
    if bad:
        res["why"] = f"另有 {len(bad)} 行不可用（不影响本例范围内的判断）"
    return res


# ---------------------------------------------------------------------------
# 裁决
# ---------------------------------------------------------------------------

def verdict(results: dict[str, dict]) -> tuple[str, list[str]]:
    """按 EXPERIMENTS.md 的 E3 判据出裁决：preserved / broken / undecidable。"""
    notes: list[str] = []
    batch = results.get("concurrency", {})
    if batch.get("state") != "decidable":
        return "undecidable", ["batch/concurrency 本身的动态范围算不出来："
                               + str(batch.get("why"))]
    b = batch["range"]

    broken = []
    undecidable = []
    max_other = 0.0
    for kind in NON_BATCH:
        r = results.get(kind, {})
        if r.get("state") != "decidable":
            undecidable.append(f"{kind}（{r.get('why')}）")
            continue
        max_other = max(max_other, r["range"])
        if r["range"] >= NON_BATCH_LIMIT:
            broken.append(f"{kind}: {r['range']:.3f}x（+{(r['range'] - 1) * 100:.1f}%，"
                          f">= {NON_BATCH_LIMIT:.2f}x 上限）")
    if broken:
        notes.append("非 batch 杠杆越界：" + "；".join(broken))
        return "broken", notes
    if b < BATCH_EFFECT_RULE * max_other:
        notes.append(f"batch 动态范围 {b:.2f}x 不到其余杠杆最大者 {max_other:.2f}x 的 "
                     f"{BATCH_EFFECT_RULE:.0f} 倍（判据①未满足）")
        return "broken", notes
    if undecidable:
        notes.append("以下杠杆**测不出**，因此判据无法完整判定：" + "；".join(undecidable))
        notes.append("注意：这些是「没测到」，不是「无影响」；"
                     "要么补齐测量，要么在论文里明确把结论范围限定为已测杠杆。")
        return "undecidable", notes
    notes.append(f"batch {b:.2f}x >= 其余最大者 {max_other:.2f}x 的 {BATCH_EFFECT_RULE:.0f} 倍，"
                 f"且所有非 batch 杠杆 < {(NON_BATCH_LIMIT - 1) * 100:.0f}%")
    return "preserved", notes


def static_verdict(ranges: dict) -> tuple[str, float, float]:
    """用同一判据给静态批那一侧打分（自检：静态批应判 preserved）。"""
    b = ranges.get("batch")
    others = {k: v for k, v in ranges.items() if k != "batch"}
    if not b or not others:
        return "undecidable", float("nan"), float("nan")
    mx = max(others.values())
    if mx >= NON_BATCH_LIMIT:
        return "broken", b, mx
    if b < BATCH_EFFECT_RULE * mx:
        return "broken", b, mx
    return "preserved", b, mx


# ---------------------------------------------------------------------------
# 打印
# ---------------------------------------------------------------------------

def print_header(doc: dict, path: Path, idle_source: str, idle: float) -> None:
    print("=" * 78)
    print("E3 杠杆裁决：continuous batching（vLLM） vs 静态批")
    print("=" * 78)
    print(f"[产物] {path}")
    print(f"   model={doc.get('model')}  vllm={doc.get('vllm_version')}  "
          f"gpu={doc.get('gpu_name')}")
    print(f"   started={doc.get('started_utc')}  ended={doc.get('ended_utc')}  "
          f"load_type={doc.get('load_type')}")
    print(f"   gpu_indices={doc.get('gpu_indices')}  sampling_hz={doc.get('sampling_hz')}  "
          f"stopped_reason={doc.get('stopped_reason')}")
    print(f"   行数={doc.get('n_rows')}  可用行={doc.get('n_ok_rows')}")
    print(f"[基线] P_idle = {idle:.2f} W   来源: {idle_source}")
    a = doc.get("api") or {}
    print(f"[API]  {a.get('name')}")
    print(f"       不测: {a.get('not_measured')}")


def print_comparability(doc: dict, idle: float, canonical_idle: float) -> list[str]:
    """逐条打印「后来者必须确认的假设」，能自动判的就自动判。"""
    print("\n" + "=" * 78)
    print("可比性检查（与静态批并排的前提；这些假设必须逐条成立）")
    print("=" * 78)
    warns: list[str] = []
    contract = doc.get("contract") or {}
    args = doc.get("args") or {}

    def check(ok: bool, ok_msg: str, bad_msg: str) -> None:
        print(f"  {'OK  ' if ok else 'WARN'} {ok_msg if ok else bad_msg}")
        if not ok:
            warns.append(bad_msg)

    check(contract.get("trim_s") == 0.5 and contract.get("idle_threshold_W") == 100.0,
          "负载段口径一致：两端各裁 0.5 s、阈值 100 W（同 lever_audit_ext.py）",
          f"负载段口径不一致（trim_s={contract.get('trim_s')}, "
          f"阈值={contract.get('idle_threshold_W')}）：与静态批不可比")
    check(doc.get("sampling_hz") == 10.0,
          "采样率 10 Hz（100 ms）—— 与静态批扫描同口径",
          f"采样率 {doc.get('sampling_hz')} Hz 不是 100 ms 口径")
    api = str((doc.get("api") or {}).get("name", ""))
    check("LLM.generate" in api or "offline" in api.lower(),
          "API = vLLM 离线 LLM 引擎（负载窗口 = 一次调用，与静态批同形）",
          f"API 与预期不同（{api}）：两张表的窗口定义可能不是同一种东西")
    jitter = args.get("length_jitter")
    check(isinstance(jitter, (int, float)) and jitter > 0,
          f"请求长度带抖动（length_jitter={jitter} > 0）：批组合随时间变化，"
          f"否则 continuous batching 会退化成静态批",
          f"length_jitter={jitter}：请求全同长时序列同时结束，"
          f"running 队列整批换血，本扫描其实没测到 continuous batching")
    reps = args.get("repeats")
    check(isinstance(reps, int) and reps >= 2,
          f"每点重复 {reps} 次取中位（可抗单次抖动）",
          f"每点只重复 {reps} 次：单次抖动会被当成杠杆效应")
    rel = (idle - canonical_idle) / canonical_idle if canonical_idle else float("nan")
    print(f"  INFO 本会话 P_idle = {idle:.2f} W，canonical 静态批基线 = "
          f"{canonical_idle:.2f} W（差 {rel:+.1%}）")
    print("       -> **绝对 Δe 不可跨会话直接并排**（空闲地板本身随卡/会话漂移），"
          "可并排的是动态范围（比值）")
    warns.append("绝对 Δe 跨会话不可直接比（只比值可比）")

    # 逐行 / 逐杠杆的结构性检查：这些错了，动态范围就不是该杠杆的动态范围
    row_warns = check_row_consistency(doc)
    if row_warns:
        for w in row_warns:
            print(f"  WARN {w}")
        warns.extend(row_warns)
    else:
        print("  OK   逐行结构检查通过：每个杠杆组内其余旋钮固定，"
              "且请求数足以撑起声明的并发")
    for a in doc.get("comparability_assumptions", []) or []:
        print(f"  INFO {a}")
    return warns


# 每个杠杆组内**必须固定**的其它旋钮（否则动态范围不可归因于该杠杆）
FIXED_WITHIN_LEVER = {
    "concurrency": ("precision", "kv_dtype", "speculative", "prompt_chars", "new_tokens"),
    "precision": ("concurrency", "kv_dtype", "speculative", "prompt_chars", "new_tokens"),
    "kv_dtype": ("concurrency", "precision", "speculative", "prompt_chars", "new_tokens"),
    "speculative": ("concurrency", "precision", "kv_dtype", "prompt_chars", "new_tokens"),
    "prompt_len": ("concurrency", "precision", "kv_dtype", "speculative", "new_tokens"),
    "out_len": ("concurrency", "precision", "kv_dtype", "speculative", "prompt_chars"),
}


def check_row_consistency(doc: dict) -> list[str]:
    """产物内部的可比性守卫（都来自「动态范围必须归因于该杠杆」这一条）。

    1. 请求数必须 >= 声明的并发。若远端用 `--requests-per-slot` 交少了请求，
       `max_num_seqs=256` 那一行可能只跑到几十个并发 —— 高端的 Δe 会被高估，
       batch 的动态范围随之下滑，而原因不在调度器、在扫描参数。
    2. 每个杠杆组内「其余旋钮」必须固定（EXPERIMENTS.md：「其余条件固定」下扫描）。
    3. 组内输出长度均值的偏差要小（抖动是确定性的，各配置应当是同分布）。
    """
    warns: list[str] = []
    rows = [r for r in doc.get("rows", []) if r.get("status") == STATUS_OK]

    for r in rows:
        req, c = r.get("requests"), r.get("concurrency")
        if isinstance(req, int) and isinstance(c, int) and req < c:
            warns.append(f"{r.get('row_id')}: requests={req} < concurrency={c} —— "
                         f"实际并发被请求数卡住，该行不能当作 max_num_seqs={c} 的点"
                         f"（batch 动态范围会被低估）")

    groups = group_rows(doc)
    for kind, keys in FIXED_WITHIN_LEVER.items():
        ok = [r for r in groups.get(kind, []) if r.get("status") == STATUS_OK]
        if len(ok) < 2:
            continue
        for k in keys:
            vals = sorted({str(r.get(k)) for r in ok})
            if len(vals) > 1:
                warns.append(f"[{kind}] 组内 {k} 不固定（{vals}）："
                             f"没有做到「其余条件固定」，该组的动态范围不可归因于它")
        means = [r.get("out_len_mean") for r in ok
                 if isinstance(r.get("out_len_mean"), (int, float))]
        if kind != "out_len" and len(means) >= 2:
            lo, hi = min(means), max(means)
            if lo > 0 and hi / lo > 1.10:
                warns.append(f"[{kind}] 组内 out_len_mean 从 {lo:.1f} 变到 {hi:.1f} "
                             f"（>10%）：输出长度没固定住，与静态批不可比")
    return warns


def print_lever_block(kind: str, name: str, res: dict, idle: float) -> None:
    print("\n" + "-" * 78)
    print(f"[{name}]  行数 {len(res['rows'])}（可用 {len(res['ok'])}，"
          f"不可用 {len(res['bad'])}）")
    print("-" * 78)
    if res["ok"]:
        print(f"   {'取值':<26}{'tok/s':>10}{'load_W':>9}{'Δe(J/tok)':>12}"
              f"{'质量一致率':>11}  状态")
        for r in res["ok"]:
            q = r.get("quality_agreement")
            qs = f"{q:.4f}" if isinstance(q, (int, float)) else "  n/a"
            print(f"   {lever_label(r, kind):<26}{r['tok_per_s']:>10.1f}"
                  f"{r['load_W']:>9.2f}{de(r, idle):>12.4f}{qs:>11}  ok")
    for r in res["bad"]:
        print(f"   {lever_label(r, kind):<26}{'-':>10}{'-':>9}{'-':>12}{'-':>11}  "
              f"{r.get('status')}: {r.get('error')}")
    if res["state"] == "decidable":
        b, w = res["best"], res["worst"]
        print(f"   动态范围 = {res['range']:.3f}x "
              f"（最好 {de(b, idle):.4f} @ {lever_label(b, kind)}  ->  "
              f"最差 {de(w, idle):.4f} @ {lever_label(w, kind)}）")
        print(f"   效应 = {res['effect'] * 100:+.1f}%"
              f"（判据上限 {(NON_BATCH_LIMIT - 1) * 100:.0f}%）")
        if res.get("why"):
            print(f"   注：{res['why']}")
    else:
        print(f"   **不可判定**：{res['why']}")


def print_static_side(canonical) -> dict:
    ranges = canonical.lever_ranges()
    idle = canonical.POWER_STATES_W["idle_serving_W"]
    print("\n" + "=" * 78)
    print("静态批一侧（来自 eval/canonical.lever_ranges()，不手抄）")
    print("=" * 78)
    print(f"[基线] P_idle = {idle:.2f} W  "
          f"（canonical.POWER_STATES_W['idle_serving_W']，另一次会话）")
    print(f"   {'旋钮':<24}{'动态范围':>12}{'效应':>10}")
    for k, v in sorted(ranges.items(), key=lambda x: -x[1]):
        print(f"   {k:<24}{v:>11.2f}x{(v - 1) * 100:>9.1f}%")
    state, b, mx = static_verdict(ranges)
    print(f"   同一判据下静态批的裁决 = {state}（batch {b:.2f}x vs 其余最大 {mx:.2f}x）")
    return ranges


def print_side_by_side(results: dict, static_ranges: dict) -> None:
    print("\n" + "=" * 78)
    print("并排：静态批（PAPER 5.1） vs 连续批（E3）")
    print("=" * 78)
    print(f"  {'旋钮':<26}{'静态批':>10}{'连续批':>10}{'连续/静态':>11}   裁决")
    print("  " + "-" * 72)
    for kind, name, skey in LEVERS:
        r = results.get(kind, {})
        sv = static_ranges.get(skey) if skey else None
        cv = r.get("range")
        s_txt = f"{sv:.2f}x" if isinstance(sv, (int, float)) else "未测"
        c_txt = f"{cv:.2f}x" if isinstance(cv, (int, float)) else "n/a"
        if isinstance(sv, (int, float)) and isinstance(cv, (int, float)) and sv:
            ratio = f"{cv / sv:.2f}"
        else:
            ratio = "-"
        # 逐杠杆裁决
        if kind == "concurrency":
            v = "（判据的分子）" if r.get("state") == "decidable" else "undecidable"
        elif r.get("state") != "decidable":
            v = "undecidable（测不出）"
        elif cv >= NON_BATCH_LIMIT:
            v = "broken（越过 20%）"
        else:
            v = "preserved（< 20%）"
        print(f"  {name:<26}{s_txt:>10}{c_txt:>10}{ratio:>11}   {v}")
    print("\n  判据（EXPERIMENTS.md E3）：① batch 的动态范围 >= 其余杠杆的 10 倍；"
          "② 每个非 batch 杠杆 < 20%")
    print("  静态批那一栏的 '未测' = 静态批实验里根本没有这个旋钮（fp8/KV 量化/spec），"
          "这正是 E3 要补的洞")


def print_quality(doc: dict, idle: float, threshold: float) -> list[dict]:
    print("\n" + "=" * 78)
    print(f"质量代理（阈值 {threshold:.3f}：贪心输出 vs bf16 基线的逐位置一致率）")
    print("=" * 78)
    base = None
    for r in doc.get("rows", []):
        if r.get("is_baseline_point") and r.get("status") == STATUS_OK:
            base = r
            break
    base_de = de(base, idle) if base else None
    base_label = str(base.get("row_id")) if base else "(缺失)"
    if base_de is None:
        print(f"  基线行: {base_label}（Δe 不可用）")
    else:
        print(f"  基线行: {base_label}   Δe = {base_de:.4f} J/token")
    flagged: list[dict] = []
    print(f"   {'行':<40}{'Δe(J/tok)':>11}{'一致率':>9}{'退化输出':>9}  判定")
    for r in doc.get("rows", []):
        d = de(r, idle)
        q = r.get("quality_agreement")
        reasons = []
        if r.get("status") != STATUS_OK:
            reasons.append(f"不可用({r.get('status')})")
        if q is None:
            reasons.append("无质量代理")
        elif q < threshold:
            reasons.append(f"一致率 {q:.4f} < {threshold:.3f}")
        if (r.get("quality_degenerate") or 0) > 0:
            reasons.append(f"退化输出 x{r.get('quality_degenerate')}")
        if not reasons:
            continue
        flagged.append(r)
        qs = f"{q:.4f}" if isinstance(q, (int, float)) else "n/a"
        ds = f"{d:.4f}" if d is not None else "n/a"
        print(f"   {str(r.get('row_id'))[:40]:<40}{ds:>11}{qs:>9}"
              f"{str(r.get('quality_degenerate') or 0):>9}  {'；'.join(reasons)}")
    if not flagged:
        print("   没有任何行触发质量告警。")
    else:
        print(f"\n   **共 {len(flagged)} 行带质量告警。**")
        for r in flagged:
            d = de(r, idle)
            if d is not None and base_de is not None and d < base_de:
                print(f"   ⚠ {r.get('row_id')} 的 Δe = {d:.4f} 低于基线 {base_de:.4f}"
                      f"（{base_de / d:.2f}x），但它的质量代理已下降 —— "
                      f"**这不算能量胜利，是拿质量换能量**，不得作为 lever 收益报告。")
        print("   注意：一致率 1% 以内的下降可能是不同 batch 形状下的内核数值差异，"
              "不必然是质量退化；> 1% 需按退化处理。")
    return flagged


def main() -> int:
    _force_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default=str(DEFAULT_JSON),
                    help="E3 产物（默认 data/results/vllm_levers_a800.json）")
    ap.add_argument("--quality-threshold", type=float, default=0.99,
                    help="质量代理告警阈值（默认 0.99）")
    ap.add_argument("--idle-override", type=float, default=None,
                    help="覆盖 Δe 的 P_idle（默认用产物内实测的服务态空闲）")
    args = ap.parse_args()

    path = Path(args.json)
    doc = load_artifact(path)

    from eval import canonical as _C      # 静态批一侧的单一事实来源
    canonical_idle = _C.POWER_STATES_W["idle_serving_W"]
    if args.idle_override is not None:
        idle, idle_source = float(args.idle_override), "--idle-override（人工覆盖）"
    else:
        idle, idle_source = float(doc["idle_W"]), "产物内实测的服务态空闲（同一会话）"

    print_header(doc, path, idle_source, idle)
    comp_warns = print_comparability(doc, idle, canonical_idle)

    groups = group_rows(doc)
    results = {kind: analyse(groups[kind], idle, kind) for kind, _, _ in LEVERS}

    print("\n" + "=" * 78)
    print("连续批（vLLM）杠杆动态范围")
    print("=" * 78)
    for kind, name, _ in LEVERS:
        print_lever_block(kind, name, results[kind], idle)

    static_ranges = print_static_side(_C)
    print_side_by_side(results, static_ranges)

    state, notes = verdict(results)
    print("\n" + "=" * 78)
    print(f"裁决：{state.upper()}")
    print("=" * 78)
    for n in notes:
        print(f"  - {n}")
    if state == "preserved":
        print("  => PAPER 5.1 的层级在真实服务栈下成立；"
              "可把「batch 之外没有一阶杠杆」的适用范围从静态批扩到 continuous batching。")
    elif state == "broken":
        offenders = [(kind, name) for kind, name, _ in LEVERS
                     if (results[kind].get("range") or 0) >= NON_BATCH_LIMIT]
        print("  => 按 EXPERIMENTS.md E3 判据：PAPER 5.1 的措辞必须从"
              "「batch 之外没有一阶杠杆」退回「在静态批服务模型下……」")
        if offenders:
            print("     越界的杠杆：" + "、".join(f"{n}（{kind}）" for kind, n in offenders))
        if any(kind in ("precision", "kv_dtype") for kind, _ in offenders):
            print("     其中含权重 / KV-cache 量化：按 E3 判据须把量化重新列为第二阶杠杆。")
    else:
        print("  => 判据无法完整判定：**不得**把它写成「非 batch 杠杆无影响」。"
              "把上面列出的未测杠杆补齐，或在论文里明确限定结论范围。")

    flagged = print_quality(doc, idle, args.quality_threshold)

    n_ok = sum(1 for r in doc.get("rows", []) if r.get("status") == STATUS_OK)
    if n_ok == 0:
        print("\n[fatal] 产物里没有一行可用数据：无法据此下任何结论。", file=sys.stderr)
        return 3
    print(f"\n[summary] 可用行 {n_ok}/{len(doc.get('rows', []))}，"
          f"质量告警 {len(flagged)} 行，可比性告警 {len(comp_warns)} 条，裁决 = {state}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
