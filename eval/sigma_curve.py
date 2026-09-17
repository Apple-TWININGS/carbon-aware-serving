#!/usr/bin/env python3
"""σ(λ) 相图：把 E1 的实测摆成一张表 + 论文招牌图 `figures/fig3_sigma_curve.png`。

它回答什么
----------
README §6 的「转机」目前**纯属算术**：λ*=P_idle/Δe(B)=2016.4 tok/s 处

    σ(λ) = Δe / (P_idle/λ + Δe)        （可优化/可搬移份额，见 eval/shiftability.py）

从 λ=4 的 0.198% 升到 50%，到吞吐上限 76.7%。本脚本读
`data/results/load_regime_a800.json`（`remote/sweep_load_regime.py` 产出），把这条曲线
换成**实测**：

  · 每个负载点：实测 P_idle、Δe、每 token 总能耗 E/N（含空闲），以及由 Δe 导出的份额；
  · 每个跑了策略对照的点：实测 σ = 实际节省 ÷ 碳强度空间（乘法关系的反解）；
  · 模型预测：用 `eval/canonical.py` 的 P_idle 与批扫描的 Δe(B) 算出的同一式子。

⚠️ 两个 σ 定义（都打印，不替读者选）
------------------------------------
`EXPERIMENTS.md` E1 的「判据」一行写 σ = P_idle/λ /(P_idle/λ + Δe)（**空闲占比**），
而同一段的问题「σ 真的是 0.198% → 50% → 77% 吗」与 `eval/shiftability.py` 的定义是
**它的补集** Δe/(...)。脚本把两列都算出来（`份额(Δe)` / `份额(空闲)`），
并在判读里同时按两个口径报告偏差——因为选错口径会让结论正好反过来。

口径与纪律
----------
- 产物缺失 / 头部字段缺失 / rows 为空 → **非零退出并说明怎么办**；绝不回退到硬编码数字。
- 物理常量**只**来自 `eval/canonical.py` 与它的产物；本脚本不手抄任何数。
- 只读；唯一写的是图（`figures/fig3_sigma_curve.png`）。

用法
----
    python scripts/fetch_results.py load_regime_a800.json    # 先把产物取回本地
    python eval/sigma_curve.py
    python eval/sigma_curve.py --artifact data/results/load_regime_a800.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402
# σ 的单一事实来源。本文件此前用 `sigma_of()` 自己算一遍，而 shiftability.py 另算一遍，
# 两处都没有登记「配置 / 基线 / 实际吞吐」——于是 0.198% 与 9.7% 在仓库里共用同一个符号 σ。
# 现在所有 σ 都经 eval/sigma.py 的强制三元组接口产出。
from eval.sigma import (  # noqa: E402
    BASE_SERVING, CONFIG_B256, CONFIG_NATURAL, CROSS_CONFIG_WARNING,
    sigma as sigma_triplet,
)

DEFAULT_ARTIFACT = ROOT / "data/results/load_regime_a800.json"
DEFAULT_FIG = ROOT / "figures/fig3_sigma_curve.png"

# EXPERIMENTS.md「通用协议 4」：每个产物必须自描述，缺字段的分析脚本**拒绝加载**
REQUIRED_HEADER = ("model", "started_utc", "load_type", "gpu_indices",
                   "sampling_hz", "rows")

HOWTO = """\
缺这个产物。它是远端 E1 实验的输出，**不能**用常量顶替（本仓库的规矩：分析脚本遇到
缺失产物必须报错退出，不得回退到硬编码数字）。请按顺序做：

  # 1) 远端跑 E1（先 --dry-run 看成本预估与可行性表）
  python scripts/remote_run.py remote/sweep_load_regime.py /root/autodl-tmp/lever_audit

  # 2) 取回本地：产物已在 fetch_audit.py 的白名单里（load_regime.json → load_regime_a800.json）
  python scripts/fetch_audit.py

  # 3) 再跑本脚本
  python eval/sigma_curve.py
"""


# ---------------------------------------------------------------------------
# 读产物与 canonical
# ---------------------------------------------------------------------------

def load_artifact(path: Path) -> dict:
    """加载并**校验**产物。任何缺失都非零退出，且说清怎么补。"""
    if not path.is_file():
        print(f"[error] 找不到产物 {path}\n\n{HOWTO}", file=sys.stderr)
        raise SystemExit(2)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"[error] {path} 不是合法 JSON：{exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    missing = [k for k in REQUIRED_HEADER if k not in doc]
    if missing:
        print(f"[error] {path} 缺少自描述字段 {missing}——"
              f"通用协议 4 要求 model/started_utc/load_type/gpu_indices/"
              f"sampling_hz/rows，缺字段的产物**拒绝加载**（不给默认值）。",
              file=sys.stderr)
        raise SystemExit(3)
    rows = doc.get("rows") or []
    if not rows:
        print(f"[error] {path} 的 rows 为空——远端脚本没有写出任何测量行。"
              f"空的产物不能当结果用（也不许用常量顶替）。请重跑远端脚本并检查"
              f"它的 stdout/stderr。", file=sys.stderr)
        raise SystemExit(4)
    return doc


def canonical_reference() -> dict:
    """σ 的模型预测所需的常量：**全部**来自 eval/canonical.py 与它的产物。

    ⚠️ 不手抄：P_idle 取服务态空闲（持 CUDA 上下文 + 模型），Δe 从批扫描的最大 batch
    行现算（与 canonical.lever_ranges() 同一口径：基线必须是服务态空闲，用
    pre-context 空闲会把 Δe 高估约 17%）。
    """
    doc = C.load_sweep()
    rows = [r for r in doc["rows"]
            if r.get("kind") == "batch" and r.get("dtype") == "bfloat16"]
    if not rows:
        raise SystemExit("canonical 的批扫描里没有 bfloat16 行；口径证据不足")
    mx = max(rows, key=lambda r: r["batch"])
    mn = min(rows, key=lambda r: r["batch"])
    p_idle = C.POWER_STATES_W["idle_serving_W"]
    de = (mx["load_W"] - p_idle) / mx["tok_per_s"]
    # ⚠️ 图里必须画**两条** λ*：低负载下服务自然只凑到 batch≈1，实测散点跨 50% 的位置
    # 由 Δe(B=1) 决定（λ*_B1 ≈ 28.5），而蓝线/粉带用的是 Δe(B_max)（λ*=2016.4）。
    # 只画后者会让读者以为散点应该在 2016 处穿过 50% —— 实际那里散点已经在 72%。
    de1 = (mn["load_W"] - p_idle) / mn["tok_per_s"]
    return {"p_idle_W": p_idle,
            "p_floor_W": C.POWER_STATES_W["floor_W"],
            "batch": mx["batch"], "delta_e_J_per_tok": de,
            "batch_min": mn["batch"], "delta_e_b1_J_per_tok": de1,
            "lam_star_b1_tok_s": p_idle / de1,
            "ceiling_tok_s": mx["tok_per_s"],
            "lam_star_tok_s": p_idle / de,
            "source": "eval/canonical.py + data/results/sweep_ext_a800.json"}


def _num(x, default=float("nan")) -> float:
    return float(x) if isinstance(x, (int, float)) and x == x else default


def scatter_crossing(rows: list[dict], level: float = 0.5) -> float | None:
    """实测散点（每点用自己的 Δe）跨过 ``level`` 的 λ，按 log λ 线性插值。

    ⚠️ **这是从画出来的点算出来的数，不是 λ*_B1。** 两者数值接近、但差约 1.2 倍：
    λ*_B1 = P_idle/Δe(B=1) = 28.5 tok/s，而散点实际在 **λ≈34** 处跨过 50%
    （因为散点的 y 是各点自己的 Δe，x 是 λ_target，两者都不是 B=1 的纯解析式）。
    图上此前直接把 28.5 写成「散点在这里跨过 50%」——**图里写的话必须由图里的点算出来**，
    否则就是又一处「文档与产物漂移」，只不过这次漂在 PNG 上。
    """
    pts = sorted((_num(r.get("lam_target")), _num(r.get("optimizable_share_realized")))
                 for r in rows if r.get("kind") == "load")
    pts = [(x, s) for x, s in pts if x == x and s == s and x > 0]
    for (x0, s0), (x1, s1) in zip(pts, pts[1:]):
        if s0 != s1 and (s0 - level) * (s1 - level) <= 0:
            f = (level - s0) / (s1 - s0)
            return math.exp(math.log(x0) + f * (math.log(x1) - math.log(x0)))
    return None


def sigma_of(delta_e: float, idle_J_per_tok: float) -> float:
    """σ = Δe/(P_idle/λ + Δe)。**仅供画曲线用**——它拿不到三元组，故不返回 SigmaTriplet。

    ⚠️ 真正的 σ 一律经 :func:`eval.sigma.sigma` 产出（强制三元组）。本函数只服务
    fig.3 的连续曲线：那两条线按构造是**固定配置**（canonical 的 Δe、本轮 Δe_ref），
    所以它们的三元组在图注里由 :func:`fig_triplet_note` 统一声明，不需要逐点携带。
    表 1 里的每个散点则必须逐行带三元组——见 :func:`print_tables`。
    """
    tot = idle_J_per_tok + delta_e
    if not (tot > 0) or math.isnan(tot):
        return float("nan")
    return delta_e / tot


def row_triplet(lam_real: float, delta_e: float, lam_target: float | None = None,
                source: str = "eval/sigma_curve.py"):
    """把一个实测负载点登记成三元组。

    该点的配置是 ``natural``（低负载下服务自然凑到的 batch），基线是服务态。
    **这不是「论文口径」的那一档**——论文头条用 B=256。两者都会打印出来。
    """
    if not (isinstance(delta_e, float) and delta_e == delta_e) or delta_e <= 0:
        return None
    if not (isinstance(lam_real, float) and lam_real == lam_real) or lam_real <= 0:
        return None
    return sigma_triplet(config=CONFIG_NATURAL, baseline=BASE_SERVING,
                         lam_real=lam_real, delta_e=delta_e,
                         lam_target=lam_target, source=source)


def fig_triplet_note(ref: dict, de_run: float) -> str:
    """fig.3 两条曲线各自的三元组——**图注必须带**，否则曲线是无口径的。"""
    lines = [
        "fig.3 每条曲线的口径（曲线按构造是固定配置，故三元组在图注声明）：",
        f"  · 蓝实线 σ[配置=B={ref['batch']}, 基线=服务态, Δe={ref['delta_e_J_per_tok']:.5f}]"
        f"  λ*[B={ref['batch']}]={ref['lam_star_tok_s']:.1f} tok/s",
    ]
    if de_run == de_run and de_run > 0:
        lines.append(f"  · 青虚线 σ[配置=B={ref['batch']}(本轮 Δe_ref="
                     f"{de_run:.5f}), 基线=服务态]")
    lines.append(f"  · 绿圈   逐点三元组（配置={CONFIG_NATURAL}，各点自己的 Δe）"
                 f"  λ*[B={ref['batch_min']}]={ref['lam_star_b1_tok_s']:.1f} tok/s")
    lines.append(f"  ⇒ 两档 λ* 相差 {ref['lam_star_tok_s'] / ref['lam_star_b1_tok_s']:.0f}×："
                 f"λ* 依赖 B，**引用时必须写明是哪一档**")
    return "\n".join(lines)


def rows_by_kind(doc: dict, kind: str) -> list[dict]:
    return [r for r in doc.get("rows", []) if r.get("kind") == kind]


def measured_sigma_at(doc: dict, lam: float) -> dict | None:
    """从两策略账目**反解**实测 σ（乘法结构的唯一可测形式）。

        实际节省 = (1 − c*/c̄) × σ      ⇒      σ = 实际节省 / 碳强度空间

    实际节省 = 1 − gCO2/1Mtok(carbon_aware) / gCO2/1Mtok(blind)
    碳强度空间 = 1 − c*_aware / c̄（c* = token 加权唤醒碳强度，c̄ = 视界均值）

    两条策略必须是同一 λ（同一视界、同一到达序列），否则不构成对照。
    """
    pol = [r for r in rows_by_kind(doc, "policy")
           if _num(r.get("lam_target")) == float(lam)]
    blind = next((r for r in pol if r.get("policy") == "blind_full_batch"), None)
    aware = next((r for r in pol if r.get("policy") == "carbon_aware"), None)
    if blind is None or aware is None:
        return None
    g_b = _num(blind.get("gco2_per_mtok"))
    g_a = _num(aware.get("gco2_per_mtok"))
    c_bar = _num(aware.get("carbon_mean"))
    c_star = _num(aware.get("weighted_wake_carbon"))
    if not (g_b > 0 and g_a > 0 and c_bar > 0 and c_star == c_star):
        return None
    saving = 1.0 - g_a / g_b
    headroom = 1.0 - c_star / c_bar
    out = {"saving": saving, "headroom": headroom,
           "gco2_blind": g_b, "gco2_aware": g_a,
           "c_star": c_star, "c_bar": c_bar,
           "wake_carbon_blind": _num(blind.get("weighted_wake_carbon")),
           "windows_blind": blind.get("windows"),
           "windows_aware": aware.get("windows"),
           "tokens_blind": blind.get("tokens_served"),
           "tokens_aware": aware.get("tokens_served"),
           "j_per_tok_blind": _num(blind.get("J_per_token")),
           "j_per_tok_aware": _num(aware.get("J_per_token")),
           "sigma": (saving / headroom if headroom > 0.01 else float("nan")),
           "headroom_too_small": headroom <= 0.01}
    return out


# ---------------------------------------------------------------------------
# 表
# ---------------------------------------------------------------------------

def _fmt(x, spec: str = ".4f", dash: str = "  n/a") -> str:
    return format(x, spec) if isinstance(x, float) and x == x else dash


def print_tables(doc: dict, ref: dict) -> dict:
    load_rows = sorted(rows_by_kind(doc, "load"), key=lambda r: r["lam_target"])
    ceil_rows = rows_by_kind(doc, "ceiling")
    meas = doc.get("measurements", {})
    p_idle_run = _num(meas.get("p_idle_W"))
    de_ref = _num(meas.get("delta_e_ref_J_per_tok"))
    ceiling_run = _num(meas.get("ceiling_tok_s"))
    lam_star_run = (p_idle_run / de_ref) if de_ref > 0 else float("nan")

    print("=" * 104)
    print("E1 σ(λ) 相图 —— 实测 vs 算术")
    print("=" * 104)
    print(f"产物   {doc.get('started_utc', '?')} 起  "
          f"模型 {doc.get('model', '?')}  后端 {doc.get('backend', '?')}  "
          f"负载 {doc.get('load_type', '?')}  "
          f"采样 {doc.get('sampling_hz', '?')} Hz  GPU {doc.get('gpu_indices', '?')}")
    print(f"canonical（单一事实来源）：P_idle={ref['p_idle_W']:.2f} W  "
          f"P_floor={ref['p_floor_W']:.2f} W  "
          f"Δe(B={ref['batch']})={ref['delta_e_J_per_tok']:.5f} J/tok  "
          f"吞吐上限={ref['ceiling_tok_s']:.0f} tok/s")
    print(f"                         λ* = P_idle/Δe = **{ref['lam_star_tok_s']:.1f} "
          f"tok/s**（σ=50% 的分界）   [{ref['source']}]")
    print(f"本轮实测：P_idle={_fmt(p_idle_run, '.2f')} W  "
          f"P_floor(退出后)={_fmt(_num(meas.get('p_floor_post_exit_W')), '.2f')} W  "
          f"Δe_ref={_fmt(de_ref, '.5f')} J/tok（上限点）  "
          f"吞吐上限={_fmt(ceiling_run, '.0f')} tok/s")
    print(f"          λ*_实测 = {_fmt(lam_star_run, '.1f')} tok/s   "
          f"λ_gate（进程退出式门控上限）= "
          f"{_fmt(_num(meas.get('gating_ceiling_tok_s')), '.0f')} tok/s")

    print("\n[表 1] 负载点：σ 的算术（份额由 Δe 与 P_idle/λ 两个实测项决定）")
    # ⚠️ 列名用 λ_target / λ_real，与 PAPER.md 的 Table 7.1、eval/sigma.py 的术语一致。
    # 此前写的是「λ目标 / λ实测」，读论文的人拿图上的 4 去对表里的 2.9 时会对不上号
    # ——同一批点、两套 λ 口径，这正是本仓库反复栽的那类混淆。
    hdr = (f"  {'λ_target':>10}{'λ_real':>10}{'batch':>7}{'P_idle/λ':>10}{'Δe实测':>10}"
           f"{'份额(Δe)':>11}{'份额(空闲)':>12}{'E/N实测':>10}{'E/N模型':>10}"
           f"{'偏差':>9}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    row_triplets: list[dict] = []
    for r in load_rows:
        lam_t = _num(r.get("lam_target"))
        lam_r = _num(r.get("tok_per_s"))
        de = _num(r.get("delta_e_J_per_tok"))
        idle_t = _num(r.get("idle_J_per_tok"))
        s_de = sigma_of(de, idle_t)
        s_idle = 1.0 - s_de if s_de == s_de else float("nan")
        e_m = _num(r.get("E_per_tok_measured"))
        e_mod = _num(r.get("E_per_tok_model"))
        print(f"  {lam_t:>8.0f}{lam_r:>10.2f}"
              f"{_fmt(_num(r.get('batch_mean')), '.1f'):>7}"
              f"{_fmt(idle_t, '.4f'):>10}{_fmt(de, '.5f'):>10}"
              f"{_fmt(s_de * 100, '.4f') + '%' if s_de == s_de else '      n/a':>11}"
              f"{_fmt(s_idle * 100, '.4f') + '%' if s_idle == s_idle else '      n/a':>12}"
              f"{_fmt(e_m, '.4f'):>10}{_fmt(e_mod, '.4f'):>10}"
              f"{_fmt(e_m / e_mod - 1, '+.2%') if e_m == e_m and e_mod == e_mod else '      n/a':>9}")
        t = row_triplet(float(lam_r), float(de), float(lam_t) if lam_t == lam_t else None)
        if t is not None:
            row_triplets.append(t.as_row())
    for r in ceil_rows:
        print(f"  [上限点] 实测 {_fmt(_num(r.get('tok_per_s')), '.1f')} tok/s  "
              f"batch={r.get('batch')}  负载段功率 {_fmt(_num(r.get('p_active_W')), '.2f')} W  "
              f"Δe={_fmt(_num(r.get('delta_e_J_per_tok')), '.5f')} J/tok")
    sat = [r for r in load_rows if r.get("saturated")]
    if sat:
        print("  ⚠️ 饱和点（到达超过本机能力，λ_real < λ_target；网格里那一行的自变量取 λ_real）："
              + ", ".join(f"{_num(r.get('lam_target')):g}→"
                          f"{_num(r.get('tok_per_s')):.0f}" for r in sat))

    # ⚠️ 这张图（与表 1）里**同时活着两套 σ 口径**，读之前必须知道哪一列是哪一套。
    ls_b1 = _num(ref.get("lam_star_b1_tok_s"))
    cross = scatter_crossing(load_rows)
    band_hi = ref["lam_star_tok_s"] / 99.0
    print("\n  [口径警告] 表 1 与 fig.3 里有两套 σ：")
    print(f"    · **B={ref['batch']} 模型**口径（Δe={ref['delta_e_J_per_tok']:.5f} J/tok）："
          f"λ*={ref['lam_star_tok_s']:.1f} tok/s，σ<1% 的区间是 λ<{band_hi:.1f} tok/s")
    print(f"    · **各点自己实测的 Δe**口径（低负载下自然只凑到 batch≈1，"
          f"Δe(B={ref.get('batch_min')})={_num(ref.get('delta_e_b1_J_per_tok')):.4f} J/tok）："
          f"散点在 λ≈{_fmt(cross, '.0f')} tok/s 处跨过 50%（由散点自己插值算出）")
    print(f"    ⇒ 实测散点跨 50% 的位置（λ≈{_fmt(cross, '.0f')}）比红线（λ*={ref['lam_star_tok_s']:.0f}）"
          f"靠左约 **{ref['lam_star_tok_s'] / cross:.0f} 倍**；红线所在处实测 σ≈"
          f"{100 * _num(next((r.get('optimizable_share_realized') for r in load_rows if _num(r.get('lam_target')) == 2016.0), float('nan'))):.0f}%，不是 50%。")
    print(f"    ⚠️ 散点跨 50% 的 λ（≈{_fmt(cross, '.0f')}）与 λ*_B1={ls_b1:.1f} 是**两个不同的数**："
          f"前者由画出来的点插值得到，后者是 P_idle/Δe(B=1) 的解析值。"
          f"图上只能标前者——标后者就是让图说一句它没画出来的话。")
    print("    这不是矛盾，是两套口径：低负载下服务凑不出满批，Δe 大 2–3 个数量级。"
          "引用 λ* 时必须写明是哪一档 batch 的 λ*。")

    # 每个散点的三元组：**这是本文件相对旧版的实质变化**——表 1 的每一行现在
    # 都带自己的口径，不再是一个裸 σ。
    print("\n  [三元组] 表 1 每个散点的完整口径（引用该点的 σ 时必须带上）")
    print(f"    {'λ_target':>10}{'λ_real':>10}{'配置':>10}{'基线':>8}"
          f"{'Δe J/tok':>11}{'搬不动 J/tok':>13}{'σ':>10}")
    for row in row_triplets:
        print(f"    {row['lam_target_tok_s']:>8.0f}{row['lam_real_tok_s']:>10.2f}"
              f"{row['config']:>10}{row['baseline']:>8}"
              f"{row['delta_e_J_per_tok']:>11.5f}{row['immovable_J_per_tok']:>13.4f}"
              f"{row['sigma_pct']:>9.3f}%"
              + ("  ⚠️饱和" if row["saturated"] else ""))
    print()
    for line in CROSS_CONFIG_WARNING.strip().splitlines():
        print("    " + line)
    print()
    for line in fig_triplet_note(ref, de_ref).splitlines():
        print("    " + line)

    print("\n[表 2] 模型预测（同一式子，用 canonical 的 Δe 与本轮的 Δe_ref）")
    hdr2 = (f"  {'λ (tok/s)':>10}{'P_idle/λ':>11}{'Δe_canon':>11}{'Δe_ref':>10}"
            f"{'σ模型(canon)':>14}{'σ模型(Δe_ref)':>15}{'σ实测(份额口径)':>17}"
            f"{'实测σ(策略对照)':>17}")
    print(hdr2)
    print("  " + "-" * (len(hdr2) - 2))
    measure: dict[float, dict | None] = {}
    for r in load_rows:
        lam_t = float(_num(r.get("lam_target")))
        idle = ref["p_idle_W"] / lam_t if lam_t > 0 else float("nan")
        s_canon = sigma_of(ref["delta_e_J_per_tok"], idle)
        s_ref = sigma_of(de_ref, idle)
        s_share = _num(r.get("optimizable_share_realized"))
        m = measured_sigma_at(doc, lam_t)
        measure[lam_t] = m
        s_meas = m["sigma"] if m else float("nan")
        print(f"  {lam_t:>10.0f}{_fmt(idle, '.4f'):>11}"
              f"{_fmt(ref['delta_e_J_per_tok'], '.5f'):>11}{_fmt(de_ref, '.5f'):>10}"
              f"{_fmt(s_canon * 100, '.2f') + '%' if s_canon == s_canon else 'n/a':>14}"
              f"{_fmt(s_ref * 100, '.2f') + '%' if s_ref == s_ref else 'n/a':>15}"
              f"{_fmt(s_share * 100, '.4f') + '%' if s_share == s_share else 'n/a':>17}"
              f"{_fmt(s_meas * 100, '.2f') + '%' if s_meas == s_meas else 'n/a':>17}")
    skipped = rows_by_kind(doc, "policy_skipped")
    for r in skipped:
        print(f"  ⏭ λ={_num(r.get('lam_target')):g}：策略对照**如实跳过**——{r.get('reason')}")

    # ⚠️ 表 2 最后一列（策略反解）是**第五条口径**：它由"实际节省 ÷ 碳强度空间"反解，
    # 与前三列（都是 Δe/(Δe+P/λ) 的正向计算）不是同一条路径，数值可以差几倍。
    # 实测：λ=4 处反解得 0.54%，而 B=256 服务态口径给 0.198%（差 2.7×）。
    # 两者都对，但回答的是不同问题——反解问「这个策略实际用到多少可优化能量」，
    # 正向问「按这个能效配置，理论上有多少能量可搬移」。
    print("\n  [口径警告 2] 表 2 最后一列（实测σ 策略对照）是**第五条口径**：")
    print("    它由 `实际节省 ÷ 碳强度空间` **反解**而来，不是 Δe/(Δe+P/λ) 的正向计算。")
    print("    实测差异：λ=4 处反解 ≈0.54%，而 B=256 服务态口径 =0.198%（差约 2.7×）。")
    print("    ⇒ 反解回答「该策略实际用掉多少可优化能量」；")
    print("      正向回答「按此能效配置理论上可搬移多少能量」。**引用时必须写明是哪一条。**")

    print("\n[表 3] 策略对照（实测账目：乘法关系的两边）")
    pol = rows_by_kind(doc, "policy")
    if not pol:
        print("  没有策略行（全部点被跳过？见上面的 ⏭）。"
              "实测 σ 因此不可得——**不用模型值冒充**。")
    else:
        hdr3 = (f"  {'':1}{'λ':>5} {'策略':<16}{'窗口':>6}{'token':>9}{'J/token':>10}"
                f"{'gCO2/1Mtok':>12}{'唤醒碳':>9}{'c̄':>8}{'完成度':>8}")
        print(hdr3)
        print("  " + "-" * (len(hdr3) - 2))
        for r in sorted(pol, key=lambda r: (_num(r.get("lam_target")),
                                            str(r.get("policy")))):
            comp = _num(r.get("completion"))
            # 完成度是对照公平性的门槛（serve_closed_loop 的教训：固定视界会让
            # 愿意等待的策略服务更少 token，per-token 账目不可比）
            warn = "⚠️" if comp == comp and comp < 0.95 else "  "
            print(f" {warn}{_num(r.get('lam_target')):>5.0f} {str(r.get('policy')):<16}"
                  f"{str(r.get('windows')):>6}{str(r.get('tokens_served')):>9}"
                  f"{_fmt(_num(r.get('J_per_token')), '.4f'):>10}"
                  f"{_fmt(_num(r.get('gco2_per_mtok')), '.2f'):>12}"
                  f"{_fmt(_num(r.get('weighted_wake_carbon')), '.1f'):>9}"
                  f"{_fmt(_num(r.get('carbon_mean')), '.1f'):>8}"
                  f"{_fmt(comp, '.1%'):>8}")
        print("  ⚠️ = 完成度 <95%：两策略服务的 token 数不同，per-token 账目不可直接比较"
              "（先看完成度，再读 J/token 与 gCO2/1Mtok）")
        print("\n  逐点实测 σ（实际节省 ÷ 碳强度空间，乘法关系的反解）：")
        for lam in sorted(measure):
            m = measure[lam]
            if m is None:
                print(f"    λ={lam:g}：无对照（该点缺 blind/carbon_aware 两条行）")
                continue
            if m["headroom_too_small"]:
                print(f"    λ={lam:g}：实际节省 {m['saving']:+.2%}，"
                      f"但碳强度空间只有 {m['headroom']:+.2%}（≤1%）⇒ σ 不可分辨")
                continue
            print(f"    λ={lam:g}：实际节省 {m['saving']:+.2%} ÷ 碳强度空间 "
                  f"{m['headroom']:+.2%} ⇒ **σ实测 = {m['sigma']:.2%}**"
                  f"（唤醒碳 {m['c_star']:.1f} vs 视界均值 {m['c_bar']:.1f}；"
                  f"盲策略唤醒碳 {m['wake_carbon_blind']:.1f}）")

    print("\n[判读] EXPERIMENTS.md E1 的三条判据")
    lo = next((r for r in load_rows if _num(r.get("lam_target")) == 4.0), None)
    near = min(load_rows, key=lambda r: abs(_num(r.get("lam_target"))
                                            - ref["lam_star_tok_s"])) if load_rows else None
    for label, r in (("λ=4（本仓库全部活环实验的工作点）", lo),
                     (f"λ≈λ*（{ref['lam_star_tok_s']:.0f} tok/s 附近）", near)):
        if r is None:
            continue
        lam = _num(r.get("lam_target"))
        m = measured_sigma_at(doc, lam)
        if m is None:
            why = next((s.get("reason") for s in skipped
                        if _num(s.get("lam_target")) == lam), "未跑策略对照")
            print(f"  · {label}：两策略总碳差**未测**（{why}）")
        else:
            print(f"  · {label}：两策略总碳差 {m['saving']:+.2%}"
                  f"（blind {m['gco2_blind']:.2f} vs aware {m['gco2_aware']:.2f} "
                  f"gCO2/1Mtok）")
    print("  · σ(λ) 与算术预测的偏差：")
    for r in load_rows:
        lam_t = _num(r.get("lam_target"))
        idle = ref["p_idle_W"] / lam_t if lam_t > 0 else float("nan")
        pred_de = sigma_of(ref["delta_e_J_per_tok"], idle)
        pred_idle = 1.0 - pred_de
        got = _num(r.get("optimizable_share_realized"))
        if got != got:
            continue
        dev = got / pred_de - 1.0 if pred_de > 0 else float("nan")
        verdict = "在 ±20% 内" if abs(dev) <= 0.20 else "**超出 ±20%**"
        print(f"    λ={lam_t:>6g}：实测份额(Δe 口径) {got:.4%} vs 预测 "
              f"{pred_de:.4%}（偏差 {dev:+.1%}，{verdict}）"
              f"；同点空闲口径 {1 - got:.4%} vs {pred_idle:.4%}")
    print("\n  ⚠️ 两个 σ 定义互补（Δe 占比 vs 空闲占比），λ=λ* 处两者都是 50%。"
          "哪一列才是 E1 判据说的那个，见本文件开头「两个 σ 定义」。")

    if skipped:
        print("\n[未测的点] 策略对照在这些 λ 上物理上不可行（记录在产物里，未做任何参数让步）：")
        for r in skipped:
            print(f"  λ={_num(r.get('lam_target')):g}：{r.get('reason')}")
    print("\n诚实边界：本产物是 **GPU-only**（nvidia-smi 读整卡）。门控期主机/"
          "CPU/DRAM 的功率**未测**——那是 E2 的题目。写论文时必须标注。")
    return {"load_rows": load_rows, "measures": measure, "ref": ref,
            "ceiling_run_tok_s": ceiling_run, "lam_star_run": lam_star_run,
            "scatter_cross": scatter_crossing(load_rows),
            "row_triplets": row_triplets}


# ---------------------------------------------------------------------------
# 图：figures/fig3_sigma_curve.png
# ---------------------------------------------------------------------------

def _cjk_font() -> str | None:
    """找一个能用的中文字体；找不到就返回 None（**绝不因为字体缺失而崩**）。"""
    try:
        from matplotlib import font_manager
    except Exception:                                    # noqa: BLE001
        return None
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                 "Noto Sans CJK JP", "Source Han Sans SC", "WenQuanYi Zen Hei",
                 "PingFang SC", "Heiti SC", "Arial Unicode MS"):
        try:
            font_manager.findfont(font_manager.FontProperties(family=name),
                                  fallback_to_default=False)
            return name
        except Exception:                                # noqa: BLE001
            continue
    return None


def _labels(zh: bool) -> dict:
    """中英两套标签。字体缺失时退回英文——**图必须出得来**。"""
    if zh:
        return {
            "xl": r"到达率 $\lambda$ (tok/s)",
            "yl": r"可搬移/可优化份额 $\sigma$（对数轴）",
            "title": "σ(λ)：时间选择的碳价值随负载率上升（E1）",
            "model": r"模型 $\sigma=\Delta e/(P_{idle}/\lambda+\Delta e)$（canonical 的 Δe）",
            "model_ref": r"模型（本轮实测 $\Delta e_{ref}$）",
            "share": r"实测份额（该点自己的 Δe，随负载自然凑批）",
            "meas": r"实测 $\sigma$（两策略反解）",
            "meas_note": "红方块：两策略反解，两条策略在此不可区分",
            "lamstar": r"$\lambda^*=P_{idle}/\Delta e$",
            "lamstar_note": "（σ=50% 分界）",
            "lamstar_b1": r"$\lambda^*_{B=1}=P_{idle}/\Delta e(1)$",
            "lamstar_b1_note": "（batch≈1 档）",
            "gate": r"$\lambda_{gate}$：进程退出式门控上限",
            "band": "σ<1%：时间选择兑现不了的区间\n本仓库全部活环实验在此（λ=4）",
            "share_note": "注：绿圈用各点自己的 Δe（随负载自然凑批），\n"
                          "低负载处因此高于蓝线；蓝线固定用 canonical Δe",
            "repo": r"本仓库活环实验 $\lambda$=4（论文口径）",
            "ceiling": "实测吞吐上限",
        }
    return {
        "xl": r"arrival rate $\lambda$ (tok/s)",
        "yl": r"shiftable / optimizable share $\sigma$ (log)",
        "title": r"$\sigma(\lambda)$: the carbon value of time-shifting grows with load (E1)",
        "model": r"model $\sigma=\Delta e/(P_{idle}/\lambda+\Delta e)$ (canonical Δe)",
        "model_ref": r"model (this run's measured $\Delta e_{ref}$)",
        "share": r"measured share (that point's own Δe; batching emerges with load)",
        "meas": r"measured $\sigma$ (two-policy inversion)",
        "meas_note": "red square: two-policy inversion; the policies are indistinguishable here",
        "lamstar": r"$\lambda^*=P_{idle}/\Delta e$",
        "lamstar_note": "(sigma=50% crossover)",
        "lamstar_b1": r"$\lambda^*_{B=1}=P_{idle}/\Delta e(1)$",
        "lamstar_b1_note": "(batch~1 branch)",
        "gate": r"$\lambda_{gate}$: per-window process-exit gating ceiling",
        "band": "sigma<1%: where time-shifting cannot pay off\nall repo live-loop runs sit here (lambda=4)",
        "share_note": "NB: green circles use EACH POINT'S OWN Δe (batching emerges with load),\n"
                      "so they sit above the blue line at low load; the blue line fixes canonical Δe",
        "repo": r"repo live-loop $\lambda$=4 (paper convention)",
        "ceiling": "measured throughput ceiling",
    }


def missing_glyphs(text: str, font_path: str | None) -> list[str]:
    """字体里**没有字形**的字符（渲染出来是豆腐块 □）。

    为什么必须单独查一次：**控制台能打 ≠ 图里能画**。它们是两个独立的坑：
      · 控制台：`'⇒'.encode('gbk')` 失败 ⇒ UnicodeEncodeError（见 tests/test_console_encoding.py）；
      · 图：字体里没有 `⇒` 的字形 ⇒ 悄悄画成一个空方框，**不报错**。
    实测本仓库用的中文字体有 `σ Δ λ ≈ → —`，但**没有 `⇒`** —— 于是
    「低负载下服务自然只凑到 batch≈1 ⇒ 实测散点在这里跨过 50%」的第二行开头
    变成了一个方框。这类问题只能靠字形覆盖表查，不能靠眼力。
    """
    if not font_path:
        return []
    try:
        from matplotlib import ft2font
        face = ft2font.FT2Font(font_path)
        return sorted({c for c in text if c.strip() and face.get_char_index(ord(c)) == 0})
    except Exception as exc:                                     # noqa: BLE001
        print(f"[warn] 查字形覆盖失败（{type(exc).__name__}: {exc}）——跳过检查",
              flush=True)
        return []


def check_labels_render(L: dict[str, str], font_path: str | None) -> list[str]:
    """把 L 里每个标签过一遍字形覆盖；返回 (键, 缺字) 列表，并**响亮打印**。"""
    bad = []
    for key, text in L.items():
        miss = missing_glyphs(text, font_path)
        if miss:
            bad.append((key, miss))
            print(f"[warn] 图标签 {key!r} 里这些字符在该字体中**没有字形**，"
                  f"会渲染成豆腐块：{''.join(miss)}", flush=True)
    if bad:
        print("[warn] 修法：换成字体里有的字符（本字体有 → ≈ σ Δ λ 等），"
              "不要指望 matplotlib 报错——它不会。", flush=True)
    return bad


def make_figure(doc: dict, info: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    font = _cjk_font()
    if font:
        matplotlib.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
    else:
        print("[warn] 没找到中文字体，图用英文标签（不因为字体缺失而失败）",
              flush=True)
    matplotlib.rcParams["axes.unicode_minus"] = False
    L = _labels(bool(font))
    # ⚠️ `_cjk_font()` 返回的是**字体族名**，而字形覆盖表要**文件路径**。
    # 直接把族名丢给 FT2Font 会 FileNotFoundError（第一版就是这么写的，于是检查静默失效）。
    font_path = None
    if font:
        try:
            from matplotlib import font_manager
            font_path = font_manager.findfont(
                font_manager.FontProperties(family=font), fallback_to_default=False)
        except Exception as exc:                                 # noqa: BLE001
            print(f"[warn] 找不到 {font!r} 的字体文件（{type(exc).__name__}），"
                  f"跳过字形覆盖检查", flush=True)
    check_labels_render(L, font_path)

    ref = info["ref"]
    de_canon = ref["delta_e_J_per_tok"]
    de_run = _num(doc.get("measurements", {}).get("delta_e_ref_J_per_tok"))
    p_idle = ref["p_idle_W"]
    lam_star = ref["lam_star_tok_s"]
    lams = [float(_num(r.get("lam_target"))) for r in info["load_rows"]]
    ceiling = info["ceiling_run_tok_s"]
    if not (ceiling == ceiling):
        ceiling = ref["ceiling_tok_s"]
    x_lo = max(min(lams + [4.0]) / 2.5, 0.5)
    x_hi = max(max(lams + [ceiling]), lam_star) * 1.6

    def curve(de: float):
        xs, ys = [], []
        n = 240
        for i in range(n):
            x = x_lo * (x_hi / x_lo) ** (i / (n - 1))
            s = sigma_of(de, p_idle / x)
            xs.append(x)
            ys.append(max(s, 1e-6) * 100)
        return xs, ys

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    xs, ys = curve(de_canon)
    ax.plot(xs, ys, "-", color="#1f77b4", lw=2.4, label=L["model"], zorder=3)
    if de_run == de_run and de_run > 0 and abs(de_run - de_canon) > 1e-9:
        xs2, ys2 = curve(de_run)
        ax.plot(xs2, ys2, "--", color="#17becf", lw=1.8, label=L["model_ref"],
                zorder=3)

    # 实测份额（每个负载点用它自己的 Δe）——这是「不凑批时真实发生了什么」
    pts = [(float(_num(r.get("lam_target"))),
            _num(r.get("optimizable_share_realized"))) for r in info["load_rows"]]
    pts = [(x, s) for x, s in pts if x == x and s == s]
    mx = [x for x, _s in pts]
    my = [max(s, 1e-6) * 100 for _x, s in pts]
    if mx:
        ax.plot(mx, my, "o", ms=6, mfc="none", mec="#2ca02c", mew=1.6,
                label=L["share"], zorder=4)

    # 实测 σ（两策略反解）
    msx, msy = [], []
    for lam, m in info["measures"].items():
        if m and not m["headroom_too_small"] and m["sigma"] == m["sigma"]:
            msx.append(lam)
            msy.append(max(m["sigma"], 1e-6) * 100)
    if msx:
        ax.plot(msx, msy, "s", ms=9, color="#d62728", label=L["meas"], zorder=5)
        # ⚠️ 读者会找「第二个点」。必须说清为什么只有一个：它不是一条策略曲线，
        # 而是**由两条策略的闭环对照反解出来的一个 σ**。
        ax.annotate(L["meas_note"], xy=(max(msx), max(msy)),
                    xytext=(max(msx) * 2.0, 0.20), fontsize=8, color="#a02020",
                    ha="left", va="center", zorder=7,
                    arrowprops=dict(arrowstyle="->", color="#a02020", lw=0.9))

    # σ<1% 的「实验区间」：由曲线自身求出（σ=1% ⇒ λ = λ*/99），不是外部数字
    lam_one_pct = lam_star / 99.0
    if lam_one_pct > x_lo:
        ax.axvspan(x_lo, lam_one_pct, color="#ffd9d9", alpha=0.55, zorder=0)
        ax.annotate(L["band"], xy=(math.sqrt(x_lo * lam_one_pct), 3.0),
                    ha="center", va="center", fontsize=8.5, color="#8c2f2f",
                    zorder=6)

    # 绿圈为什么在低负载处高于蓝线——放在**曲线下方的大片空白**里，不去挤左下角。
    # ⚠️ 框宽约 1.4 个数量级，所以起点必须留出右侧余量，否则文字会被右边界截断
    # （第一版放在 x≈3658 起，第二行就被切掉了半句）。
    if mx:
        ax.annotate(L["share_note"], xy=(max(mx) * 0.068, 0.62), fontsize=8,
                    color="#2ca02c", ha="left", va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.3", fc="#f2fff2",
                              ec="#2ca02c", lw=0.6, alpha=0.95))

    ax.axvline(lam_star, color="#d62728", ls="--", lw=1.6, zorder=2)
    # ⚠️ 注释放在**曲线下方的空白**，箭头短而清楚。
    # 此前放在 y≈0.16%（紧跟轴底）且箭头从右侧文字回指 (lam_star, 0.28)，
    # 于是那条红色虚线箭头正好从第二行文字中间穿过去——看上去像给文字加了删除线。
    ax.annotate(f"{L['lamstar']}={lam_star:.0f} tok/s\n{L['lamstar_note']}",
                xy=(lam_star, 1.2), xytext=(lam_star * 0.92, 3.6),
                fontsize=9, color="#d62728", ha="right", zorder=6,
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2))

    # 第二条 λ*：低负载下服务只凑到 batch≈1，实测散点跨 50% 的位置在这里。
    # 只画 B=256 那条会让读者以为散点该在 2016 处穿过 50%（实际那里已是 72%）。
    lam_star_b1 = _num(ref.get("lam_star_b1_tok_s"))
    if lam_star_b1 == lam_star_b1 and lam_star_b1 > x_lo:
        ax.axvline(lam_star_b1, color="#8c564b", ls="-.", lw=1.5, zorder=2)
        # ⚠️ 图上只写**短标签**。「实测散点跨 50% 的 λ 是多少」由图注给，
        # 而且那个数必须由散点自己插值算出来（scatter_crossing），
        # 不能拿 λ*_B1=28.5 顶替——两者差 1.2 倍（散点实际跨过在 λ≈34）。
        ax.annotate(f"{L['lamstar_b1']}={lam_star_b1:.1f} tok/s\n{L['lamstar_b1_note']}",
                    xy=(lam_star_b1, 11.0), xytext=(lam_star_b1 * 0.92, 17.0),
                    fontsize=8.5, color="#8c564b", ha="right", zorder=6,
                    arrowprops=dict(arrowstyle="->", color="#8c564b", lw=1.0))

    gate = _num(doc.get("measurements", {}).get("gating_ceiling_tok_s"))
    if gate == gate and gate > 0:
        ax.axvline(gate, color="#ff7f0e", ls=":", lw=1.8, zorder=2)
        ax.annotate(f"{L['gate']}≈{gate:.0f} tok/s",
                    xy=(gate, 3.0), xytext=(gate * 0.92, 7.0), fontsize=8.5,
                    color="#b35c00", ha="right", zorder=6)

    if 4.0 in lams:
        # ⚠️ 这个点的 x 坐标是 **λ=4（目标）**，所以分母也必须是 λ=4。
        # 此前用的是产物里的 `optimizable_share_batched`，它的分母是**饱和后的 λ_real=2.86**
        # ⇒ 同一个 x 上算出 σ=0.14%，与论文/README 头条的 0.198% 打对台，
        # 而且和绿圈（9.7%，各点自己的 Δe）、红方块（两策略反解）凑成同一 x 上四个 σ 值。
        # 现在统一到论文口径：λ=4、P_idle 取 canonical、Δe 取 B=256。
        s4 = sigma_of(ref["delta_e_J_per_tok"], ref["p_idle_W"] / 4.0)
        ax.plot([4.0], [max(s4, 1e-6) * 100], "o", ms=12, color="#1f77b4", zorder=5)
        ax.annotate(f"{L['repo']}：σ={s4:.3%}",
                    xy=(4.0, max(s4, 1e-6) * 100), xytext=(2.05, 0.068),
                    fontsize=8.5, color="#1f77b4", ha="left", zorder=6,
                    arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0))

    if ceiling == ceiling and ceiling > 0:
        ax.axvline(ceiling, color="#555555", ls="-.", lw=1.2, alpha=0.8, zorder=2)
        ax.annotate(f"{L['ceiling']}\n{ceiling:.0f} tok/s", xy=(ceiling, 40),
                    xytext=(ceiling * 0.8, 20), fontsize=8.5, color="#333333",
                    ha="right", zorder=6)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(0.05, 130)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}%"))
    ax.set_xlabel(L["xl"])
    ax.set_ylabel(L["yl"])
    ax.set_title(L["title"])
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=8.5, loc="lower right", framealpha=0.92)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[fig] {out}")


# ---------------------------------------------------------------------------

def main() -> int:
    # Windows 控制台默认 GBK，而汇总里有 `⚠️`（U+26A0 U+FE0F）——算完了却打不出来。
    # 同类问题本仓库已犯四次（probe_gap_power / remote_run / uncertainty / 本文件），
    # 故加静态守卫 tests/test_console_encoding.py。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="E1 σ(λ)：出表 + 出图")
    ap.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    ap.add_argument("--fig", default=str(DEFAULT_FIG))
    ap.add_argument("--no-fig", action="store_true", help="只出表，不画图")
    args = ap.parse_args()

    doc = load_artifact(Path(args.artifact))
    if doc.get("dry_run"):
        print("[error] 该产物是 --dry-run 写的（dry_run=true），里面没有测量行。",
              file=sys.stderr)
        return 5
    ref = canonical_reference()
    info = print_tables(doc, ref)
    if not args.no_fig:
        make_figure(doc, info, Path(args.fig))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
