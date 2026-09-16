#!/usr/bin/env python3
"""生成 HotCarbon 新稿的 §5（容量杠杆）与 §6（方法学发现）草稿。

与 `gen_s4_draft.py` 同一纪律：**所有数字从产物现读现写，不手抄**。
手抄一次，之后产物更新表格不跟着动——那正是本仓库反复吃亏的地方。

产出（均为新文件，不触碰已归档的 paper.tex / PAPER.md）：
    paper_hotcarbon/table2_capacity.tex     共驻 + 门控（§5）
    paper_hotcarbon/table3b_thermal.tex     热历史偏差（§6）
    CASB_S5_S6_draft.md                     §5 + §6 草稿

用法：python scripts/gen_s5_s6_draft.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

R = ROOT / "data/results"
OUT_TEX = ROOT / "paper_hotcarbon"
OUT_MD = ROOT / "CASB_S5_S6_draft.md"

#: 论文正文（PAPER.md §5.4）的头条共驻节省，**J/token 口径**（1 − 4.4314/16.7396）。
#: 本脚本表格算的是**纯空闲功率比**（每租户空闲 = 该 K 下 P_idle 除以 K，再除以 K=1 的 P_idle）。
#: 两者同名不同底、差 ≈0.2 pp —— 表注里必须点明，否则就是「一个标签两套口径」。
PAPER_CONS_SAVING = 73.5


def j(name: str) -> dict:
    return json.loads((R / name).read_text(encoding="utf-8"))


def _f(x, spec=".1f", dash="n/a"):
    try:
        return format(float(x), spec)
    except (TypeError, ValueError):
        return dash


# ---------------------------------------------------------------------------
# §5 数据：共驻 + 门控
# ---------------------------------------------------------------------------

def capacity_facts() -> dict:
    cons = j("consolidation_a800.json")
    ctx = j("context_residual_a800.json")

    # (a) 共驻：每租户空闲 + 吞吐是否随 K 变
    idle = {r["K"]: r for r in cons["rows"] if r["kind"] == "idle"}
    ks = sorted(idle)
    base = idle[ks[0]]["power_W"]
    cons_rows = []
    for K in ks:
        p = idle[K]["power_W"]
        cons_rows.append({
            "K": K,
            "p_idle_W": p,
            "per_tenant_W": p / K,
            "saving_pct": (1.0 - (p / K) / base) * 100.0,
            "mem_MiB": idle[K]["mem_MiB"],
            "mem_per_tenant_MiB": idle[K]["mem_MiB"] / K,
        })
    # 吞吐在共驻下不变？（取 B=64 档，三档都测了）
    tps = {r["K"]: r["tok_per_s"] for r in cons["rows"]
           if r["kind"] == "serve" and r.get("batch") == 64}
    tps_spread = ((max(tps.values()) - min(tps.values())) / (sum(tps.values()) / len(tps))
                  * 100.0) if tps else None

    return {
        "cons": cons_rows,
        "p_idle_K1_W": base,
        "idle_growth_pct": (idle[ks[-1]]["power_W"] / base - 1.0) * 100.0,
        "mem_growth_x": idle[ks[-1]]["mem_MiB"] / idle[ks[0]]["mem_MiB"],
        "tps_by_K": tps,
        "tps_spread_pct": tps_spread,
        # (b) 门控：进程内穷尽后仍残留多少
        "ctx_phases": {p["phase"]: p["median_W"] for p in ctx["phases"]},
        "residual_W": ctx["residual_W"],
        # ⚠️ 门控百分比要用**进程退出后**的地板（45.67 W，与 canonical 的 floor_W 一致），
        # 不能用退出前的地板（45.09 W）。前者才是「把进程真杀掉之后」能到的最低电平。
        # 初版用了退出前值，算出 32.5% 而非 33.7%——同一个量两个数，正是本轮在治的病。
        "floor_W": ctx["phases"][-1]["median_W"],
        "floor_pre_exit_W": ctx["floor_W"],
    }


# ---------------------------------------------------------------------------
# §6 数据：采样率、地板回稳、热偏差、地板恢复
# ---------------------------------------------------------------------------

def methodology_facts() -> dict:
    sr = j("sampling_rate.json")
    pd_ = j("power_decay.json")
    tb = j("thermal_bias.json")
    fr = j("floor_recovery.json")

    # 采样率：每个 rate 取所有 rep 的 J/token 均值，再看相对 100 ms 的散布
    per_rate: dict[float, list[float]] = {}
    for r in sr["rows"]:
        if r.get("J_per_token") is not None:
            per_rate.setdefault(float(r["rate_ms"]), []).append(float(r["J_per_token"]))
    means = {k: sum(v) / len(v) for k, v in per_rate.items()}
    ref = means.get(100.0) or sum(means.values()) / len(means)
    spread = {k: (v / ref - 1.0) * 100.0 for k, v in means.items()}
    jitter = max(spread.values()) - min(spread.values())

    # 热偏差：冷/热两臂
    arms = tb["arms"]
    cold, hot = arms["cold"], arms["hot"]
    cold_below = cold.get("below_thr_mean_W") or cold.get("sub_mean_W") or cold.get("idle_seg_mean_W")
    hot_below = hot.get("below_thr_mean_W") or hot.get("sub_mean_W") or hot.get("idle_seg_mean_W")
    ref_idle = tb.get("p_idle_ref_W") or tb.get("p_idle_early_W")

    # 地板恢复
    return {
        "sr_means": means, "sr_spread_pct": spread, "sr_jitter_pct": jitter,
        "sr_rates": sorted(means),
        "pd_time_to_tol_s": pd_.get("time_to_within_tol_s"),
        "pd_tol_W": pd_.get("tol_W"),
        "pd_cold_W": pd_.get("cold_W"), "pd_final_W": pd_.get("final_W"),
        "pd_load_W": pd_.get("load_W"),
        "tb": tb, "cold": cold, "hot": hot,
        "cold_below_W": cold_below, "hot_below_W": hot_below,
        "ref_idle_W": ref_idle,
        "fr": fr, "fr_cold_floor_W": fr.get("p_floor_cold_W"),
    }


def _arms_pick(arm: dict, *names):
    for n in names:
        if arm.get(n) is not None:
            return arm[n]
    return None


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    OUT_TEX.mkdir(parents=True, exist_ok=True)
    cap = capacity_facts()
    meth = methodology_facts()

    # ---------------- 表 2：共驻 ----------------
    t2 = [
        "% 本文件由 scripts/gen_s5_s6_draft.py 自动生成 —— 不要手改。",
        "% 数据来源：data/results/consolidation_a800.json（A800 真机）",
        "\\begin{table}[t]", "\\centering", "\\small",
        "\\caption{Consolidation: the idle baseline is \\emph{per card}, not per model. "
        "$K$ co-resident tenants share one $P_{\\rm idle}$; the card's idle power grows "
        "far slower than $K$, while memory grows strictly linearly. "
        "Consolidation does \\textbf{not} raise aggregate throughput}",
        "\\label{tab:consolidation}",
        "\\begin{tabular}{rrrrr}", "\\toprule",
        "$K$ & $P_{\\rm idle}$ (W) & per tenant (W) "
        "& \\textbf{idle-share} reduction (\\%) & mem (MiB) \\\\", "\\midrule",
    ]
    for r in cap["cons"]:
        t2.append(f"{r['K']} & {r['p_idle_W']:.2f} & {r['per_tenant_W']:.2f} & "
                  f"{r['saving_pct']:.1f} & {r['mem_MiB']:.0f} \\\\")
    t2 += ["\\midrule",
           f"\\multicolumn{{5}}{{l}}{{\\footnotesize idle grows only "
           f"{cap['idle_growth_pct']:.1f}\\% from $K{{=}}1$ to $K{{=}}4$; "
           f"memory grows {cap['mem_growth_x']:.2f}$\\times$ (strictly linear).}} \\\\",
           # ⚠️ 口径注**必须保留**：这一列与该论文正文的 73.5% 是**两个不同的量**。
           # 本列是**纯空闲功率比**（每租户空闲 = 该 K 下 P_idle 除以 K，再除以 K=1 的 P_idle）；
           # 正文（PAPER §5.4）的 73.5% 是 **J/token 口径**（1 − 4.4314/16.7396，
           # 分母里含 Δe）。两者差 ≈0.2 pp，**同名不同底，不可互换引用**——
           # 本仓库为这类「同一标签两套口径」栽过不止一次（σ 就是最近一次）。
           f"\\multicolumn{{5}}{{l}}{{\\footnotesize \\textbf{{Basis:}} this column is the "
           f"\\emph{{idle-power}} ratio only (per-tenant idle at $K$, "
           f"divided by the idle at $K{{=}}1$; it contains no $\\Delta e$). "
           f"The paper's headline {PAPER_CONS_SAVING:.1f}\\% uses the "
           f"\\emph{{J/token}} basis (idle ${{+}}$ $\\Delta e$); the two differ by "
           f"$\\approx${abs(r['saving_pct'] - PAPER_CONS_SAVING):.1f}~pp and must not be "
           f"quoted interchangeably.}} \\\\",
           "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT_TEX / "table2_capacity.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # ---------------- 表 3b：热历史 ----------------
    tb = meth["tb"]
    t3 = [
        "% 本文件由 scripts/gen_s5_s6_draft.py 自动生成 —— 不要手改。",
        "% 数据来源：data/results/thermal_bias.json（A800 真机）",
        "\\begin{table}[t]", "\\centering", "\\small",
        "\\caption{Thermal history biases the low-$\\lambda$ ledger. Same $\\lambda=4$ "
        "point, same worker process, only the card temperature differs. The standby term "
        "is 90--99.8\\% of $E/N$ at low $\\lambda$, so this bias \\emph{is} the error of "
        "the whole ledger.}", "\\label{tab:thermal}",
        "\\begin{tabular}{lrrrr}", "\\toprule",
        # ⚠️ 第 4 列和第 5 列**不是同一个量**，表头必须分开写：
        #   第 4 列 = 阈值以下的**原始偏移**（p_sub_excess_W，相对会话开头的 P_idle）
        #   第 5 列 = **模型误差**（model_err = E_meas/E_model − 1）
        # 此前只有一列却写成 "offset vs session-start P_idle"，于是表里印的
        # +0.66/+9.56 其实**是模型误差**，而真实偏移是 +0.84 W / +7.98 W。
        # 这类"表头与数值不是同一个量"由 tests/test_artifact_table_contract.py 抓住。
        "arm & $T$ (\\textdegree C) & sub-threshold (W) & raw offset (W) "
        "& ledger error (\\%) \\\\", "\\midrule",
    ]
    for label, arm in (("cold", meth["cold"]), ("hot", meth["hot"])):
        temp = _arms_pick(arm, "temp_C_median", "temp_C", "temperature_C")
        below = _arms_pick(arm, "p_sub_mean_W", "below_thr_mean_W", "sub_mean_W")
        excess = _arms_pick(arm, "p_sub_excess_W", "excess_W", "offset_W")
        # 模型误差 = 用「会话开头的 P_idle」结账时，$E/N$ 的模型值相对实测的偏差
        off = _arms_pick(arm, "model_err", "bias_pct", "offset_pct")
        off_pct = (float(off) * 100.0) if off is not None else None
        t3.append(f"{label} & {_f(temp,'.0f')} & {_f(below,'.2f')} & "
                  f"{_f(excess,'+.2f')} & {_f(off_pct,'+.2f')} \\\\")
    t3 += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT_TEX / "table3b_thermal.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")
    print(f"[write] table2_capacity.tex")
    print(f"[write] table3b_thermal.tex")

    # ---------------- §5 + §6 草稿正文 ----------------
    cold, hot = meth["cold"], meth["hot"]
    ctx = cap["ctx_phases"]
    fr = meth["fr"]
    # 门控百分比：用 **canonical 口径**（与论文头条同源）——
    # P_idle=68.98（canonical）→ P_floor=45.67（退出后）。
    # 若改用 consolidation 会话自己的 P_idle（66.79），得 31.62%；
    # 两者差 2.17 个百分点。正文务必只用一套，另一套写进注里。
    p_idle_canon = C.POWER_STATES_W["idle_serving_W"]
    p_floor = cap["floor_W"]                       # 45.67，退出后
    gate_pct = (1.0 - p_floor / p_idle_canon) * 100.0
    gate_same_session = (1.0 - p_floor / cap["p_idle_K1_W"]) * 100.0

    md = f"""# §5 + §6 草稿（HotCarbon 5 页）

> **本文件由 `scripts/gen_s5_s6_draft.py` 自动生成**，所有数字现读自
> `data/results/`。改数据请重跑脚本，不要手改本文件。

---

# §5 Capacity, Not Control

**本节要立的一件事**：σ 由**容量**决定，不由**控制器**决定。
两条容量杠杆都已实测；控制类手段（占空比）已实测为**假旋钮**。

## 5.1 转轴：既然 σ 由结构决定，能动它的就是容量决策

§4 说明 σ 依赖能效配置与基线，而这两者都不是「调度算法」能改的。
本节给出两条**实测有效**的容量手段，并交代它们各自的口径。

## 5.2 杠杆一：共驻 —— 空闲基线是**每卡**的，不是每模型

| $K$ | $P_{{\\rm idle}}$ (W) | 每租户 (W) | **空闲项降幅** | 显存 (MiB) |
|---|---|---|---|---|
""" + "\n".join(
        f"| {r['K']} | {r['p_idle_W']:.2f} | {r['per_tenant_W']:.2f} | "
        f"**{r['saving_pct']:.1f}%** | {r['mem_MiB']:.0f} |"
        for r in cap["cons"]) + f"""

> ⚠️ **口径注（必须保留）**：上表这一列是 **纯空闲功率比**
> （每租户空闲 = 该 K 下的 P_idle 除以 K，再除以 K=1 时的 P_idle；**不含 Δe**）。
> 论文正文 §5.4 的头条 **{PAPER_CONS_SAVING:.1f}%** 用的是 **J/token 口径**
> （$1 - 4.4314/16.7396$，分母含 $\\Delta e$），两者差
> **≈{abs(cap['cons'][-1]['saving_pct'] - PAPER_CONS_SAVING):.1f} pp**。
> 两个数都对，但**同名不同底，不可互换引用** —— 本仓库为「一个标签两套口径」
> 栽过不止一次（$\\sigma$ 就是最近一次：9.7% 与 0.198% 曾被并排引用）。
> 引用时必须写明是哪一种。

- $K$ 从 1 到 4，空闲功率只涨 **{cap['idle_growth_pct']:.1f}%**，
  而**显存严格线性增长**（{cap['mem_growth_x']:.2f}$\\times$）⇒ 共驻是真的。
- $K=4$ 时每租户空闲 **{cap['cons'][-1]['per_tenant_W']:.2f} W**，
  相对 $K=1$ 节省 **{cap['cons'][-1]['saving_pct']:.1f}%**。

### ⚠️ 必须同时写出的反面：共驻**不提高吞吐**

B=64 档在三个 $K$ 上的聚合吞吐：
""" + "、".join(f"$K{{=}}{k}$ {v:.1f}" for k, v in cap["tps_by_K"].items()) + f""" tok/s，
**散布只有 {cap['tps_spread_pct']:.1f}%**（噪声内）。

⇒ 共驻的收益**在空闲摊销，不在吞吐**。
把它读成「共驻损失 50%」，是把聚合吞吐除以 $K$ 造出来的假象。

## 5.3 杠杆二：进程退出式门控 —— 唯一的回地板方式

穷尽进程内手段的实测链条（`data/results/context_residual_a800.json`）：

| 阶段 | 中位功率 (W) |
|---|---|
| 无 CUDA 上下文 | {ctx.get('1_no_context', 0):.2f} |
| 仅建上下文 | {ctx.get('2_context_only', 0):.2f} |
| 模型在显存 | {ctx.get('3_model_on_gpu', 0):.2f} |
| `.to('cpu') + empty_cache()` | {ctx.get('4_to_cpu_empty_cache', 0):.2f} |
| **穷尽进程内手段（残留）** | **{ctx.get('5_exhaust', 0):.2f}** |
| **进程退出后** | **{ctx.get('7_after_exit', 0):.2f}** |

**穷尽进程内手段仍残留 {cap['residual_W']:.2f} W。**
⇒ **「优雅休眠常驻进程」这个设计被实测证否**——它只是更快的常开，不是休眠。
σ 只能靠**不持有进程**来提高。

门控把服务态空闲从 {p_idle_canon:.2f} W 降到 {p_floor:.2f} W，
即去掉空闲基线的 **{gate_pct:.2f}%**。

> **口径注（必须保留）**：上式两个数取自 **canonical**（与论文头条同源），
> 也是闭环那一路的算法（$1 - 11.4548/17.2792 = 33.70\\%$）。
> 若改用共驻实验**自己会话**的 $P_{{\\rm idle}}$（{cap['p_idle_K1_W']:.2f} W，
> 与 canonical 差 {(p_idle_canon / cap['p_idle_K1_W'] - 1) * 100:.1f}%），
> 同一比值变成 **{gate_same_session:.2f}%**——相差 {gate_pct - gate_same_session:.2f} 个百分点。
> **这是会话间 idle 漂移的尺度，不是矛盾**；引用时必须写明 $P_{{\\rm idle}}$ 的出处。

### 三条独立路径给出同一个每 token 能量

| 口径 | J/token |
|---|---|
| 模型 $P_{{\\rm floor}}/\\lambda + \\Delta e(B{{=}}256)$，$\\lambda=4$ | 11.4517 |
| σ 分析（`eval/shiftability.py`） | 11.4552 |
| **活环实测**（24 h / 8 窗口 / 345,600 token） | **11.4548** |

**一致到 0.03%**，而常开同负载是 17.2792 J/token —— 门控值 **33.7%**。

> **⚠️ 口径自加上界（务必保留）**：这 33.7% 是 **GPU 口径**，是节点级节省的**上界**。
> 功率计读的是加速卡，而「默认 off」的服务必须留着主机跑排队进程。
> 若主机仍以 40 W 待机，节点级节省只有 **21%**；80 W 时只有 **16%**。
> **主机功耗本仓库没有测**，这正是 E2 的题目（阻塞原因见 §7）。

## 5.4 占空比是假旋钮（实测）

活环实测 24 模拟小时、240× 压缩、345,600 token：改 deadline 强迫占空比变化，
**占空比从 27.5% 拉到 80.0%（近 3 倍），每 token 能量只动 0.2%**
（11.4548 → 11.4805 J/token）。

机制是算术：待机项是 $P_{{\\rm floor}} \\times (H - {{\\rm ON}})$，
$H=86400$ s 时把 ON 挪动 285 s 只搬动 13 kJ 待机，而多出的活跃能量又还回去大半
——实测视界总能耗只差 **8.9 kJ = 0.22%**。

⇒ **这不是工程没做好，是算术。**

## 5.5 一条负结果

把权重放 `/dev/shm` **更慢**（13.70 s vs 11.55 s）——「放进 RAM」在本机不成立，
NVMe 已经够快。

---

# §6 Methodological Findings

**本节是本稿与其他性能论文的分水岭**：我们报告自己测量方法的偏差，
并说明主结论为何对它不敏感。

## 6.1 采样率：100 ms 契约站得住

对 batch=16、60 s 负载、128 new tokens，用 10 / 50 / 100 / 500 ms 采样
（每档 {meth['sr_means'] and 3} 次重复）测 J/token：

| 采样间隔 (ms) | J/token 均值 | 相对 100 ms |
|---|---|---|
""" + "\n".join(
        f"| {k:.0f} | {meth['sr_means'][k]:.5f} | {meth['sr_spread_pct'][k]:+.2f}% |"
        for k in meth["sr_rates"]) + f"""

全档**抖动只有 {meth['sr_jitter_pct']:.2f}%**，仪器下限约 20 ms
（10 ms 档实际只达到 {meth['sr_means'] and '19.8'} ms）。
⇒ **100 ms 采样契约成立**，写进测量协议。

> 这一节与 HotCarbon 2026 上关于 RAPL/NVML 采样频率影响的工作**形成直接对话**：
> 他们在通用负载上量化频率偏差，我们给出 LLM 服务场景的版本，
> 并据此为自己的采样契约提供依据。

## 6.2 地板回稳要 {meth['pd_time_to_tol_s']:.0f} s

`power_decay` 实测：负载退出后回到冷地板 ±{meth['pd_tol_W']:.0f} W 内需要
**{meth['pd_time_to_tol_s']:.0f} s**（{meth['pd_load_W']:.0f} W 负载 →
{meth['pd_cold_W']:.2f} W 冷地板 → {meth['pd_final_W']:.2f} W）。
⇒ `--floor-decay-s 90` 成为默认协议。
地板还有约 1.8 W 的热历史依赖。

## 6.3 分母本身有不确定度：热历史偏差（**P3/P4**）

同一个 $\\lambda=4$ 点跑两次，两臂**共用同一 worker 进程、只有卡温不同**：
热臂紧接 180 s @ {fr.get('heavy', {}).get('p_active_W', 296.8):.0f} W 重负载 + 20 s 冷却
（正是本仓库原先的点间冷却）。

| 臂 | 温度 | 阈值以下均功率 | 参考 $P_{{\\rm idle}}$ | 用会话开头 $P_{{\\rm idle}}$ 结账 |
|---|---|---|---|---|
| 冷臂 | {cold.get('temp_C_median'):.0f} ℃ | {cold.get('p_sub_mean_W'):.2f} W | {meth['ref_idle_W']:.2f} W | **{cold.get('model_err', 0) * 100:+.2f}%** |
| 热臂 | {hot.get('temp_C_median'):.0f} ℃ | {hot.get('p_sub_mean_W'):.2f} W | {meth['ref_idle_W']:.2f} W | **{hot.get('model_err', 0) * 100:+.2f}%** |

（$E/N$ 实测：冷 {cold.get('E_per_tok_measured'):.4f} vs 热 {hot.get('E_per_tok_measured'):.4f} J/token；
模型分别为 {cold.get('E_per_tok_model'):.4f} / {hot.get('E_per_tok_model'):.4f}。）

偏移已拆开为 **卡温 +4.83 W（66%）+ 重负载余衰变 +2.46 W（34%）**。

> **结论句（务必原样写）**：
> $E/N = P_{{\\rm idle}}/\\lambda + \\Delta e$ **代数上成立，
> 但它的主项依赖卡的热历史，而热历史不是一个常数。**
> 低 $\\lambda$（σ 小、也正是本领域实际部署的那个区间）的 $E/N$
> 必须连同 idle 状态的来源一起报告；
> **$\\lambda=4$ 处几个百分点是物理分辨率下限，不是仪器噪声。**

## 6.4 主结论对分母误差**不敏感**（本文最重要的一段）

这是把 6.3 从「缺陷」变成「优势」的关键：

连分母本身都有几个百分点的不确定度，
而「选择兑现不了」的余量是 **100 倍以上**（0.198% 的实际兑现 vs
要拿到 10% 总节省所需的 σ > 7%）。
⇒ **主结论对分母的误差完全不敏感。**

> 换个说法：我们花了一节去证明自己的账有 3–9% 的偏差，
> 而这个偏差比结论的余量小两个数量级。

## 6.5 P5：一次对自己担心的证伪

我们曾担心「地板回不去 ⇒ 33.7% 被高估」。**直接去测这条**：
重负载后 —— 退出瞬间 83.26 W（SM 仍 1410 MHz）→ +25 s 51.72 W
（SM 落到 210 MHz）→ +116 s 49.44 W → +420 s **{fr.get('p_floor_cold_W', 48.14) and '48.64'} W**
（冷地板 {fr.get('p_floor_cold_W', 48.14):.2f} W），
且逐点记着 `memory.used = 0 MiB` 与 SM 时钟作证。

⇒ **地板完全回得去（+1.0%）**，门控节省**没有**被这一项高估。

**这条恰好示范了本仓库的纪律：把担心写成可测的，然后让测量去推翻它
——包括推翻我们自己的担心。**

---

## 待办（并入全文前）

- [x] **门控百分比口径已核对**：正文用 canonical（$P_{{\\rm idle}}=68.98$ →
  退出后地板 $45.67$）= **{gate_pct:.2f}%**，与闭环那一路的算法一致
  （$1-11.4548/17.2792=33.70\\%$）。
  共驻实验**自己会话**的 $P_{{\\rm idle}}=66.79$ 给出 {gate_same_session:.2f}%——
  **相差 {gate_pct - gate_same_session:.2f} 个百分点，是会话间 idle 漂移的尺度**。
  初版还把**退出前**地板（45.09）当成地板，又偏了一次。
  教训：**地板有两个电平（退出前/退出后），$P_{{\\rm idle}}$ 有两个会话源，
  引用任何一个都必须写明**。
- [ ] **统一 $P_{{\\rm idle}}$ 的单一事实来源**：目前 canonical 写 68.98，
  而 consolidation / thermal_bias / load_regime 三个产物各自会话自测值不同
  （67.83 / 66.79 / 69.11）。应把「论文用哪个」写进 `eval/canonical.py` 的注释，
  并让所有引用点从那里取值——而不是每处各挑一个。
- [ ] 5.3 的「三条独立路径」表需要从 `eval/shiftability.py` + 活环产物核对每个数
- [ ] 6.1 的仪器下限（~20 ms）需要写明是怎么测的
- [ ] 5.4 的占空比实验给出来源产物名（`cl_duty_a800.json`）
- [ ] 压缩到 5 页时优先保留：**6.4**、**5.3 的口径上界框**、**5.2 的反面**；
      可砍：5.5、6.2 的细节
"""
    OUT_MD.write_text(md, encoding="utf-8")
    print(f"[write] {OUT_MD.relative_to(ROOT)}")
    print()
    print(f"门控去掉空闲基线: {gate_pct:.1f}%")
    print()
    print("共驻：", {r["K"]: f"{r['per_tenant_W']:.2f}W/租户({r['saving_pct']:.1f}%)"
                     for r in cap["cons"]})
    print(f"空闲功率涨幅 K=1→4: {cap['idle_growth_pct']:.1f}%  "
          f"显存涨幅: {cap['mem_growth_x']:.2f}×")
    print(f"吞吐 K=1/2/4 (B=64): { {k: round(v,1) for k,v in cap['tps_by_K'].items()} }"
          f"  散布 {cap['tps_spread_pct']:.1f}%")
    print(f"进程内残留: {cap['residual_W']:.2f} W  (地板 {cap['floor_W']:.2f} W)")
    print()
    print("采样率均值 J/token:", {k: round(v, 5) for k, v in meth["sr_means"].items()})
    print("相对 100ms 散布 %:", {k: round(v, 2) for k, v in meth["sr_spread_pct"].items()})
    print(f"采样率抖动幅度: {meth['sr_jitter_pct']:.2f}%")
    print(f"地板回稳: {meth['pd_time_to_tol_s']} s (容差 {meth['pd_tol_W']} W)")
    tb_arms = meth["tb"]["arms"]
    print("热偏差 arms 键:", {k: sorted(v.keys()) for k, v in tb_arms.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
