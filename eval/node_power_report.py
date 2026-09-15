#!/usr/bin/env python3
"""E2 分析：把节点级实测变成论文里那句「门控的节点级节省是多少」。

要回答的问题
------------
`PAPER.md` §3.5 那张敏感度表（P_host = 0 / 20 / 40 / 80 / 150 W）**是算术，不是测量**：
门控只把**卡**的待机从 `P_idle` 降到 `P_floor`，主机那一份一分不少，于是

    saving_node = (P_idle − P_floor) / (P_idle + P_host)

即 GPU 的节省按「GPU 占节点空闲的比例」缩放。本脚本读 E2 的实测产物
（`data/results/node_power_a800.json`，由 `remote/measure_node_power.py` 产出），
把那张表换成实测数值，并如实回答三件事：

  1. 每相位的 node / GPU / host 功率各是多少；
  2. 门控的**节点级**节省是多少，相对 canonical 的 GPU-only 上界缩了多少；
  3. **主机在门控期到底有没有自己降下来**——若没有，论文的 GPU-only 数字就只是上界。

规矩（与仓库其余分析脚本一致）
------------------------------
  · 产物缺失 → **非零退出**，并打印怎么产出/取回；**绝不用常量兜底**。
  · 所有物理常量只从 `eval/canonical.py` 取；本脚本不写死任何物理量。
  · 实测点落在 §3.5 表的哪一行要显式标出，且表本身由 canonical 常量复算，
    并与 `PAPER.md` 里的表逐行对照（对不上就报警，而不是默默用自己算的）。

用法
----
    python eval/node_power_report.py
    python eval/node_power_report.py --artifact /tmp/node_power.json   # 换个产物

退出码
------
    0  正常；2  产物缺失；3  产物字段缺失/不可用（按 EXPERIMENTS.md §4 拒绝加载）
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

P_NODE = ROOT / "data/results/node_power_a800.json"
P_PAPER = ROOT / "PAPER.md"

EXIT_MISSING = 2
EXIT_MALFORMED = 3

# EXPERIMENTS.md E2 的判据（判据，不是物理常量）
CRIT_NODE_SAVING = 0.25
CRIT_HOST_IDLE_W = 10.0

REQUIRED_FIELDS = ("model", "started_utc", "load_type", "gpu_indices",
                   "sampling_hz", "rows")

MISSING_HELP = """\
缺少产物 {path}（复现凭据必须入库，本脚本**不会**用常量兜底 —— 见 EXPERIMENTS.md 通用协议 §5）。

怎么产出它（远端机器上跑，需要一个真实的计量表）：
  # 1) 先看远端到底有哪一级计量可用（不会写任何东西）
  python scripts/remote_run.py remote/measure_node_power.py /root/autodl-tmp/lever_audit \\
      -- --dry-run

  # 2) 用插座（rung 1，最直接）
  python scripts/remote_run.py remote/measure_node_power.py /root/autodl-tmp/lever_audit \\
      -- --plug-url http://<plug-ip>/status --windows-per-arm 30 --window-seconds 60

  # 3) 或用带外管理（rung 2）
  python scripts/remote_run.py remote/measure_node_power.py /root/autodl-tmp/lever_audit \\
      -- --redfish-url https://<bmc>/redfish/v1/Chassis/<id>/Power \\
         --redfish-user <u> --redfish-password <p> --windows-per-arm 30

取回（产物已在 scripts/fetch_audit.py 的白名单里：node_power.json → node_power_a800.json）：
  python scripts/fetch_audit.py
  # 若只想取这一件，也可以手动：
  # scp root@<host>:/root/autodl-tmp/lever_audit/node_power.json data/results/node_power_a800.json

然后再跑本脚本。
"""


# ---------------------------------------------------------------------------
# 读取与校验
# ---------------------------------------------------------------------------

def load_artifact(path: Path) -> dict:
    if not path.exists():
        try:
            shown = path.relative_to(ROOT)
        except ValueError:
            shown = path
        print(MISSING_HELP.format(path=shown))
        raise SystemExit(EXIT_MISSING)
    try:
        # utf-8-sig：带 BOM 的产物（有些 Windows 工具写出来会带）不能被误判成坏 JSON
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as e:
        print(f"[err] {path} 不是合法 JSON：{e}")
        raise SystemExit(EXIT_MALFORMED)
    if not isinstance(doc, dict):
        print(f"[err] {path} 顶层不是对象")
        raise SystemExit(EXIT_MALFORMED)
    missing = [k for k in REQUIRED_FIELDS if k not in doc]
    if missing:
        print(f"[err] 产物缺少必需字段 {missing}（EXPERIMENTS.md §4 要求 "
              f"{list(REQUIRED_FIELDS)}）。拒绝给默认值——缺字段的产物不可用于结论。")
        raise SystemExit(EXIT_MALFORMED)
    if not doc["rows"]:
        print("[err] 产物的 rows 为空：没有测到任何窗口。")
        raise SystemExit(EXIT_MALFORMED)
    return doc


def meter_levels(doc: dict) -> dict[str, dict]:
    return {m["id"]: m for m in (doc.get("meters_used") or []) if "id" in m}


def pick_ids(doc: dict) -> tuple[str | None, str | None, str | None]:
    """返回 (node 表 id, GPU 表 id, 主机 RAPL 表 id)。"""
    levels = meter_levels(doc)
    node = doc.get("node_meter_id")
    if node not in levels:
        node = next((i for i, m in levels.items() if m.get("level") == "node"), None)
    gpu = next((i for i, m in levels.items() if m.get("level") == "gpu"), None)
    rapl = next((i for i, m in levels.items()
                 if m.get("level") == "host_package"), None)
    return node, gpu, rapl


def phase_rows(doc: dict, phase: str) -> list[dict]:
    return [r for r in doc["rows"] if r.get("phase") == phase]


def med(vals: list[float]) -> float | None:
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def _f(x, fmt: str = "{:.2f}") -> str:
    return "n/a" if x is None else fmt.format(x)


def _p(x, fmt: str = "{:.1%}") -> str:
    return "n/a" if x is None else fmt.format(x)


# ---------------------------------------------------------------------------
# PAPER.md §3.5 的表（读出来，与 canonical 复算逐行对照）
# ---------------------------------------------------------------------------

def paper_p_host_rows(paper: Path) -> list[dict]:
    """把 PAPER.md §3.5 敏感度表里的「假定 P_host / GPU share / 节点级节省」读出来。"""
    if not paper.exists():
        return []
    text = paper.read_text(encoding="utf-8").replace("\r\n", "\n")
    m = re.search(r"^#{1,4}\s*3\.5\b.*$", text, re.M)
    if not m:
        return []
    tail = text[m.end():]
    nxt = re.search(r"^#{1,4} ", tail, re.M)
    sec = tail[:nxt.start()] if nxt else tail
    out: list[dict] = []
    for line in sec.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        mm = re.match(r"([\d.]+)\s*W", cells[0])
        if not mm:
            continue
        pcts = re.findall(r"(\d+(?:\.\d+)?)%", line)
        if not pcts:
            continue
        out.append({"p_host": float(mm.group(1)),
                    "gpu_share_paper": float(pcts[0]) / 100.0,
                    "saving_paper": float(pcts[-1]) / 100.0})
    return out


def model_node_saving(p_host: float, p_idle: float, p_floor: float) -> float:
    """§3.5 的缩放关系：节点级节省 = (P_idle − P_floor) / (P_idle + P_host)。"""
    return (p_idle - p_floor) / (p_idle + p_host)


def model_gpu_share(p_host: float, p_idle: float) -> float:
    return p_idle / (p_idle + p_host)


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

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
    ap = argparse.ArgumentParser(description="E2 节点级功耗报告（读 node_power_a800.json）")
    ap.add_argument("--artifact", default=str(P_NODE))
    ap.add_argument("--paper", default=str(P_PAPER))
    args = ap.parse_args()

    path = Path(args.artifact)
    doc = load_artifact(path)

    p_idle = C.POWER_STATES_W["idle_serving_W"]      # GPU 服务态空闲
    p_floor = C.POWER_STATES_W["floor_W"]            # GPU 物理地板（进程退出后）
    gpu_margin = 1.0 - p_floor / p_idle             # canonical 的 GPU-only 门控余地

    node_id, gpu_id, rapl_id = pick_ids(doc)
    on_rows, ga_rows = phase_rows(doc, "on"), phase_rows(doc, "gated")
    if not on_rows or not ga_rows:
        print(f"[err] 产物里 on/gated 两个相位不齐（on={len(on_rows)} "
              f"gated={len(ga_rows)}），无法比较。")
        return EXIT_MALFORMED

    node_on = med([r.get("node_W") for r in on_rows])
    node_ga = med([r.get("node_W") for r in ga_rows])
    gpu_on = med([r.get("gpu_W") for r in on_rows])
    gpu_ga = med([r.get("gpu_W") for r in ga_rows])
    host_on = med([r.get("host_W") for r in on_rows])
    host_ga = med([r.get("host_W") for r in ga_rows])
    rapl_on = med([r.get("rapl_host_W") for r in on_rows])
    rapl_ga = med([r.get("rapl_host_W") for r in ga_rows])
    if node_on is None or node_ga is None:
        print("[err] 产物里没有节点级功率（node_W 全为空）：rung 3 且缺 GPU/主机表时"
              "无法给出节点结论。")
        return EXIT_MALFORMED

    saving_node = 1.0 - node_ga / node_on
    saving_gpu = (1.0 - gpu_ga / gpu_on) if (gpu_on and gpu_ga) else None
    gpu_share = (gpu_on / node_on) if gpu_on else None
    rung = doc.get("rung_used")
    complete = bool(doc.get("node_estimate_complete", rung in (1, 2)))
    phases = doc.get("phases") or {}
    n_win = doc.get("windows_per_arm")
    min_ok = doc.get("meets_min_windows", (n_win or 0) >= 30)

    # ---- 头 ----
    print("=" * 78)
    print("E2 节点级功耗：把「GPU-only 上界」换成节点级实测")
    print("=" * 78)
    print(f"  产物        {path}")
    print(f"  测量时间    {doc['started_utc']} → {doc.get('finished_utc', 'n/a')}")
    mach = doc.get("machine") or {}
    print(f"  机器        {mach.get('hostname', 'n/a')} / "
          f"{mach.get('platform', 'n/a')}")
    print(f"              GPU: {mach.get('gpus')}")
    print(f"  模型        {doc['model']}   load_type={doc['load_type']}   "
          f"gpu_indices={doc['gpu_indices']}")
    print(f"  采样        {doc['sampling_hz']} Hz   窗口 {n_win}/臂 "
          f"（order={doc.get('order')}, seed={doc.get('seed')}）"
          + ("" if min_ok else "  ⚠️ 每臂 <30，不满足 EXPERIMENTS.md E2"))
    print(f"  worker      requested={doc.get('worker_mode_requested')} "
          f"actual={doc.get('worker_mode_actual')}")
    if doc.get("worker_fallback_reason"):
        print(f"              ⚠️ worker 退化原因：{doc['worker_fallback_reason']}")
    print(f"  主机睡眠    allowed={doc.get('host_sleep_allowed')} "
          f"used={doc.get('host_sleep_used')} cmd={doc.get('host_sleep_cmd')}")
    print(f"  rung        {rung}   节点估计完整={complete}")
    if doc.get("interrupted"):
        print(f"  ⚠️ 该产物是**被中断**的运行（interrupted=true，"
              f"{doc.get('windows_completed')}/{2 * (n_win or 0)} 个窗口）："
              "窗口数不足，不得据此下结论——请重跑到完整。")
    print("  计量表：")
    for mid, m in meter_levels(doc).items():
        role = ("node" if mid == node_id else "gpu" if mid == gpu_id
                else "host_package" if mid == rapl_id else "其他")
        print(f"    · {mid:<10} [{role:<12}] {m.get('source')}")
        for b in (m.get("blind_spots") or []):
            print(f"        盲区: {b}")

    # ---- [1] 每相位功率 ----
    print("\n" + "=" * 78)
    print("[1] 每相位功率（逐窗口中位再取中位；括号内为 pooled 均值 = 能量等价）")
    print("=" * 78)
    hdr = (f"  {'相位':<7}{'窗口':>5}{'node W':>21}{'GPU W':>21}"
           f"{'host W':>21}")
    if rapl_id:
        hdr += f"{'host RAPL W':>13}"
    print(hdr)
    for name, ph in (("on", "on"), ("gated", "gated")):
        pr = phases.get(ph) or {}
        pm = (pr.get("meters") or {})
        vals = [r.get("node_W") for r in (on_rows if ph == "on" else ga_rows)]
        pv = [r.get("gpu_W") for r in (on_rows if ph == "on" else ga_rows)]
        hv = [r.get("host_W") for r in (on_rows if ph == "on" else ga_rows)]
        line = (f"  {name:<7}{len(vals):>5}"
                f"{_f(med(vals)) + ' (' + _f(pm.get(node_id, {}).get('mean_W')) + ')':>21}"
                f"{_f(med(pv)) + ' (' + _f(pm.get(gpu_id, {}).get('mean_W')) + ')':>21}"
                f"{_f(med(hv)):>21}")
        if rapl_id:
            rv = [r.get("rapl_host_W") for r in (on_rows if ph == "on" else ga_rows)]
            line += f"{_f(med(rv)):>13}"
        print(line)
    print("\n  逐窗口离散度（node W，min–max）：")
    for name, rws in (("on", on_rows), ("gated", ga_rows)):
        v = sorted(x for x in (r.get("node_W") for r in rws) if x is not None)
        if v:
            print(f"    {name:<7} min={v[0]:.2f}  p25={v[len(v) // 4]:.2f}  "
                  f"中位={statistics.median(v):.2f}  p75={v[3 * len(v) // 4]:.2f}  "
                  f"max={v[-1]:.2f}")
    print("\n  采样达成率（pooled 样本数 / 测量秒；10 Hz 设定值是否真的达到）：")
    for mid in (node_id, gpu_id, rapl_id):
        if not mid:
            continue
        hzs = [(phases.get(p) or {}).get("meters", {}).get(mid, {}).get("achieved_hz")
               for p in ("on", "gated")]
        hzs = [h for h in hzs if h]
        if hzs:
            print(f"    {mid:<10} {', '.join(f'{h:.1f} Hz' for h in hzs)}"
                  + ("  ⚠️ 明显低于设定值：该表跟不上 100 ms（见 --meter-interval）"
                     if min(hzs) < 0.8 * doc["sampling_hz"] else ""))
    if phases:
        d = doc.get("derived") or {}
        if d.get("node_saving") is not None and abs(d["node_saving"] - saving_node) > 0.02:
            print(f"\n  ⚠️ 产物自报 node_saving={d['node_saving']:.1%} 与本报告用逐窗口中位算出的 "
                  f"{saving_node:.1%} 差 >2 pp——两个口径不一致，先查产物再引用。")

    # ---- [2] GPU 占节点空闲的比例 ----
    print("\n" + "=" * 78)
    print("[2] 空闲能量的 GPU 占比（常开相位）")
    print("=" * 78)
    print(f"  节点常开空闲 = {_f(node_on)} W")
    print(f"  其中 GPU     = {_f(gpu_on)} W → **GPU 占节点空闲 {_p(gpu_share)}**")
    print(f"  其中主机     = {_f(host_on)} W"
          + (f"（RAPL 口径 {_f(rapl_on)} W，不含 PSU 损耗/DRAM/磁盘/网卡）"
             if rapl_id and rapl_on is not None else ""))
    print("\n  这个比例就是「GPU 的节省在节点上还剩多少」的乘数——"
          "也是 §3.5 表里第三列的含义。")

    # ---- [3] 节点级节省 ----
    print("\n" + "=" * 78)
    print("[3] 门控的节点级节省（实测）")
    print("=" * 78)
    print(f"  节点 常开 {_f(node_on)} W → 门控 {_f(node_ga)} W  "
          f"→ **节点级节省 {_p(saving_node)}**")
    if saving_gpu is not None:
        print(f"  GPU  常开 {_f(gpu_on)} W → 门控 {_f(gpu_ga)} W  "
              f"→ GPU-only 节省 {_p(saving_gpu)}")
    print(f"  host 常开 {_f(host_on)} W → 门控 {_f(host_ga)} W  "
          f"（Δ = {_f(None if host_on is None or host_ga is None else host_on - host_ga, '{:+.2f}')} W）")
    print(f"\n  canonical 的 GPU-only 余地（1 − P_floor/P_idle_serving）：**{gpu_margin:.2%}**")
    print(f"     = 1 − {p_floor} W / {p_idle} W   （来源 eval/canonical.py，"
          f"remote/measure_power_states.py + measure_context_residual.py）")
    print(f"  实测节点级 / GPU-only = {_p(saving_node / gpu_margin if gpu_margin else None)}"
          f"  （缩水 {_p(1 - saving_node / gpu_margin if gpu_margin else None)}）")
    if gpu_share:
        print(f"  §3.5 的关系式在此处给出：canonical GPU 余地 × 实测 GPU 占比 = "
              f"{gpu_margin:.2%} × {gpu_share:.1%} = **{gpu_margin * gpu_share:.1%}**"
              f"（实测 {saving_node:.1%}）")
        if saving_gpu is not None:
            print(f"    若换用本产物同一会话的 GPU-only 节省 {saving_gpu:.1%} 做乘数："
                  f"{saving_gpu * gpu_share:.1%}（两项之差 = 会话间漂移，见 canonical "
                  f"REPLICATION）")
    if not complete:
        print("\n  ⚠️ 该产物用的是 rung 3（纯软件降级）：节点数字由 GPU + 主机 RAPL 拼出，"
              "缺 PSU 损耗、DRAM、磁盘、网卡。\n"
              "     漏掉的那部分在两个相位里都在，会把比值推向 1 —— "
              "**所以这个节点级节省是上界，不是实测**。")

    # ---- [4] PAPER §3.5 表 ----
    print("\n" + "=" * 78)
    print("[4] PAPER.md §3.5 敏感度表：用 canonical 常量复算，并标出实测点落在哪")
    print("=" * 78)
    paper_rows = paper_p_host_rows(Path(args.paper))
    assumed = sorted({r["p_host"] for r in paper_rows}) or [0.0, 20.0, 40.0, 80.0, 150.0]
    if not paper_rows:
        print("  ⚠️ 没从 PAPER.md 读到 §3.5 的表（标题或格式变了？），"
              "下面用表里登记过的 P_host 档位复算。")
    print(f"  {'P_host(假定)':>13}{'P_node idle':>13}{'GPU share':>12}"
          f"{'节点级节省(模型)':>18}{'PAPER 原值':>12}")
    table: list[dict] = []
    for ph in assumed:
        s = model_node_saving(ph, p_idle, p_floor)
        g = model_gpu_share(ph, p_idle)
        pr = next((r for r in paper_rows if abs(r["p_host"] - ph) < 1e-9), None)
        table.append({"p_host": ph, "saving": s, "gpu_share": g, "paper": pr})
        flag = ""
        if pr and abs(pr["saving_paper"] - s) > 0.002:
            flag = f"  ⚠️ 与 PAPER 差 {abs(pr['saving_paper'] - s) * 100:.1f} pp"
        print(f"  {ph:>11.0f} W{p_idle + ph:>11.1f} W{g:>12.1%}{s:>18.2%}"
              f"{(pr['saving_paper'] if pr else float('nan')):>12.1%}{flag}")
    print(f"\n  复算式（§3.5 的口径）：saving_node = (P_idle − P_floor)/(P_idle + P_host)，"
          f"P_idle={p_idle} W、P_floor={p_floor} W 均取自 eval/canonical.py。")

    meas_host = host_on if host_on is not None else rapl_on
    if meas_host is not None:
        pred_at_meas = model_node_saving(meas_host, p_idle, p_floor)
        below = [r for r in table if r["p_host"] <= meas_host]
        above = [r for r in table if r["p_host"] >= meas_host]
        lo = below[-1] if below else None
        hi = above[0] if above else None
        where = (f"落在 {lo['p_host']:.0f} W（{lo['saving']:.1%}）与 "
                 f"{hi['p_host']:.0f} W（{hi['saving']:.1%}）之间"
                 if lo and hi and lo is not hi else
                 f"落在 {meas_host:.1f} W 附近（表内没有这个档位，已内插/外推）")
        print(f"\n  **实测点**：主机在常开相位 = {meas_host:.2f} W → {where}")
        print(f"    该点模型预测 = {pred_at_meas:.1%}；实测节点级节省 = {saving_node:.1%}"
              f"（差 {(saving_node - pred_at_meas) * 100:+.1f} pp）")
        if node_on:
            if saving_node <= 0:
                print("    实测节省 ≤0：§3.5 的关系式无法反解等效 P_host"
                      "（门控在节点级没有带来任何好处）。")
            else:
                implied = (p_idle - p_floor) / saving_node - p_idle
                print(f"    反解「等效 P_host」= {implied:.2f} W"
                      f"（把实测节省代回 §3.5 关系式得到的主机功率）")
                print(f"      等效值 {'<' if implied < meas_host else '>'} 实测主机功率 "
                      f"{meas_host:.2f} W "
                      + ("→ 门控期主机自身也降了功率（好消息，但要看 [5] 的判据）"
                         if implied < meas_host else
                         "→ 门控期主机没有降，甚至更费（论文的 GPU-only 数字是上界）"))
    else:
        print("\n  没有可用的主机功率（既没有节点表也没有 RAPL），无法定位实测点。")

    # ---- [5] 主机是否真的空转 ----
    print("\n" + "=" * 78)
    print("[5] 主机自己有没有降下来？（这才是 E2 的真问题）")
    print("=" * 78)
    d = doc.get("derived") or {}
    if host_on is None or host_ga is None:
        print("  产物里没有 host 功率（缺节点表或 GPU 表），无法回答。")
    else:
        delta = host_on - host_ga
        idled = host_ga < CRIT_HOST_IDLE_W and delta > 5.0
        print(f"  主机功率：常开 {host_on:.2f} W → 门控 {host_ga:.2f} W（Δ={delta:+.2f} W）")
        print(f"  判据（EXPERIMENTS.md E2）：门控期 <{CRIT_HOST_IDLE_W:.0f} W 且降幅 >5 W")
        print(f"  → **主机{'确实降下来了' if idled else '没有降下来'}**"
              + (f"（门控期仍有 {host_ga:.1f} W）" if not idled else ""))
        reported = d.get("host_idled_down")
        print(f"  产物自报 host_idled_down = {reported}"
              + ("  ← 与本报告一致" if reported == idled
                 else "  ⚠️ 与本报告不一致，先查产物"))
        if doc.get("host_sleep_used"):
            print("  ⚠️ 本轮用了 --allow-host-sleep：主机睡眠期的功率**本机采不到**"
                  "（采样器随主机一起睡），产物里那一段是 unmeasured，不是 0。")
        else:
            print("  本轮未开启主机睡眠（默认）：主机在门控期照常运行队列。")
    print(f"  主机睡眠：used={doc.get('host_sleep_used')}，"
          f"cmd={doc.get('host_sleep_cmd')}")

    # ---- [6] 结论与判据 ----
    print("\n" + "=" * 78)
    print("[6] 判据与论文该怎么写")
    print("=" * 78)
    support = (saving_node >= CRIT_NODE_SAVING and host_ga is not None
               and host_ga < CRIT_HOST_IDLE_W)
    print(f"  EXPERIMENTS.md E2 判据：节点级节省 ≥{CRIT_NODE_SAVING:.0%} "
          f"且门控期主机 <{CRIT_HOST_IDLE_W:.0f} W")
    print(f"  实测：节点级节省 {saving_node:.1%}"
          + (f"，门控期主机 {host_ga:.1f} W" if host_ga is not None else ""))
    if support:
        print("  → **支持论文**：门控在节点级仍然成立，主机确实被一起关掉了。")
    else:
        print("  → **削弱论文（这正是 EXPERIMENTS.md 预判的更可能结果）**："
              "33.8% 必须改标为 **GPU-only 上界**。")
        if host_ga is not None:
            print(f"     节点级口径下应为 {saving_node:.1%}；"
                  f"主机是那一份没被关掉的 {host_ga:.1f} W。")
        print("     这不算是失败：它把「容器内测不到」变成了一条带数字的边界"
              "（EXPERIMENTS.md E2 判据第二条）。")
    if not complete:
        print(f"  ⚠️ 且本产物 rung={rung} 的节点数字本身不完整（上界），"
              "真机上应尽量用 rung 1/2 复测。")
    for lim in (doc.get("honest_limits") or []):
        print(f"  · 产物自记边界：{lim}")
    print("\n  引用规范：本脚本只读产物 + eval/canonical.py；"
          "上面的百分比都是这两者的直接换算，没有引入任何未登记的数字。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
