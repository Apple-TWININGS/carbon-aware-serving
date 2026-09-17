#!/usr/bin/env python3
"""生成 HotCarbon 新稿的 §4 草稿（含自动生成的 LaTeX 表）。

**为什么用脚本生成而不是手写 .tex**：表里的每个数都来自
`data/results/load_regime_a800.json`。手抄一次，之后产物更新了表格不会跟着动——
那正是本仓库反复吃亏的地方（PROVENANCE 引用已删除文件、README 数字与产物不匹配）。
本脚本从产物现读现写，并在表注里写明每个数的来源。

按需生成 HotCarbon 新稿的 §4 草稿与 LaTeX 表（**产物不入库**，用一次生成一次）。
它的上游是 `data/results/load_regime_a800.json`，不触碰 `PAPER.md`：
    paper_hotcarbon/table1_sigma.tex   LaTeX 表
    CASB_S4_draft.md                    §4 草稿（Markdown，便于并入正文）

⚠️ 草稿里的 σ 用的是**每个散点自己的能效配置**，与正文头条的 σ < 0.4%
（B=256 口径）**不是同一个量**，引用时必须带三元组，见 `eval/sigma.py`。

用法：python scripts/gen_s4_draft.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.sigma import (  # noqa: E402
    BASE_SERVING, CONFIG_B1, CONFIG_B256, CONFIG_NATURAL,
    canonical_delta_e, canonical_lambda_star, sigma as sigma_triplet,
)

ARTIFACT = ROOT / "data/results/load_regime_a800.json"
OUT_TEX = ROOT / "paper_hotcarbon/table1_sigma.tex"
OUT_MD = ROOT / "CASB_S4_draft.md"


def load_rows() -> tuple[list[dict], dict]:
    # utf-8-sig：本仓库的产物可能带 BOM（PowerShell 重定向写的那些），
    # 用 utf-8 读会直接 JSONDecodeError。
    doc = json.loads(ARTIFACT.read_text(encoding="utf-8-sig"))
    rows = [r for r in doc["rows"] if r.get("kind") == "load"]
    rows.sort(key=lambda r: float(r["lam_target"]))
    return rows, doc.get("measurements", {})


def _canonical_floor() -> float:
    """进程退出后的地板（canonical 的单一事实来源），不再写死 45.67。"""
    from eval import canonical as C
    return float(C.POWER_STATES_W["floor_W"])


def main() -> int:
    # ⚠️ 这里此前写的是 `s.configure(...)` —— 应为 `reconfigure`。方法名打错，
    # 又被 try/except 吞掉，于是这道"控制台编码守卫"**从来没生效过**，
    # 只是恰好它的输出都是 GBK 能编的字符才没炸。同类坑今天已经犯过两次。
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    rows, meas = load_rows()
    p_idle = float(meas["p_idle_W"])
    ceiling = float(meas["ceiling_tok_s"])

    # 口径常量**全部现读**，不在本脚本里写死（协议 2：口径只认 eval/canonical.py）。
    # 此前这里写死 `delta_e=0.03421`、`2016.4`、`45.67`——值本身是对的，
    # 错在**不可溯源**：换一张标定过的卡重跑，表格还会印旧卡的数而没人发现。
    de_b256 = canonical_delta_e(config=CONFIG_B256)
    de_b1 = canonical_delta_e(config=CONFIG_B1)
    lam_star_b256 = canonical_lambda_star(config=CONFIG_B256)
    lam_star_b1 = canonical_lambda_star(config=CONFIG_B1)
    p_floor_canon = _canonical_floor()

    # 三元组：每个负载点用它自己实测凑到的配置（natural），基线服务态
    # ⚠️ `saturated` 传**产物自己的判定**（sweep_load_regime.py 看的是队列排不空这个
    # 物理事实：pending>0 or λ_real<0.9·λ_tgt）。不传的话 sigma() 会退回
    # `λ_real<0.98·λ_tgt` 的启发式，两者在 λ=1024 上**结论相反**（999.82 = 97.6%），
    # 于是同一行在表里标 ✓、在产物里不标。判据只能有一处。
    triplets = []
    for r in rows:
        t = sigma_triplet(config=CONFIG_NATURAL, baseline=BASE_SERVING,
                          lam_real=float(r["tok_per_s"]),
                          delta_e=float(r["delta_e_J_per_tok"]),
                          # ⚠️ 基线必须用**本会话实测**的 P_idle（69.11），不能让它默认取
                          # canonical 的 68.98 —— 那是另一个 campaign 的值。混用会让
                          # `P_idle/λ` 这一列与表注自相矛盾（前者按 68.98 算、后者印 69.11），
                          # 且 σ 与产物自己的 `optimizable_share_realized` 差 0.016 pp
                          # （表里 9.735%、产物 9.719%）。这个 bug 是
                          # `tests/test_artifact_table_contract.py` 的逐格比对抓出来的
                          # —— 当时 747 个测试全绿。
                          p_baseline=p_idle,
                          lam_target=float(r["lam_target"]),
                          saturated=bool(r.get("saturated", False)),
                          source="E1 load_regime_a800.json")
        triplets.append((r, t))

    # ---- LaTeX 表 ----
    lines = [
        "% 本文件由 scripts/gen_s4_draft.py 自动生成 —— 不要手改。",
        "% 数据来源：data/results/load_regime_a800.json（E1，A800 真机）",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Measured shiftability $\\sigma$ across the arrival-rate grid (E1). "
        "Each row is a point of the $\\sigma(\\lambda)$ phase diagram. $\\sigma$ is reported "
        "\\emph{with its triplet} --- (config, baseline, realised throughput) --- "
        "because the same symbol spans two orders of magnitude across configurations.}",
        "\\label{tab:sigma}",
        "\\begin{tabular}{rrrrrrrr}",
        "\\toprule",
        "$\\lambda_{\\rm tgt}$ & $\\lambda_{\\rm real}$ & batch & $P_{\\rm idle}/\\lambda$ "
        "& $\\Delta e$ & $E/N$ & $\\sigma$ & sat. \\\\",
        "(tok/s) & (tok/s) & & (J/tok) & (J/tok) & (J/tok) & (\\%) & \\\\",
        "\\midrule",
    ]
    for r, t in triplets:
        lines.append(
            f"{float(r['lam_target']):.0f} & {float(r['tok_per_s']):.2f} & "
            f"{float(r['batch_mean']):.2f} & {t.immovable_J_per_tok:.5f} & "
            f"{t.delta_e_J_per_tok:.5f} & {float(r['E_per_tok_measured']):.5f} & "
            f"{t.sigma * 100:.3f} & "
            + ("\\checkmark" if t.saturated else "")
            + " \\\\"
        )
    lines += [
        "\\midrule",
        f"\\multicolumn{{8}}{{l}}{{\\footnotesize ceiling (batch 256, back-to-back): "
        f"{ceiling:.0f} tok/s; $P_{{\\rm idle}}={p_idle:.2f}$~W, "
        f"$P_{{\\rm floor}}={p_floor_canon:.2f}$~W}} \\\\",
        f"\\multicolumn{{8}}{{l}}{{\\footnotesize $\\lambda^*_{{B=256}}={lam_star_b256:.1f}$~tok/s "
        f"(counterfactual full-batch config); "
        f"$\\lambda^*_{{B=1}}={lam_star_b1:.1f}$~tok/s (where the measured points cross 50\\%).}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {OUT_TEX.relative_to(ROOT)}")

    # 供草稿引用的关键数
    lo = next(t for r, t in triplets if float(r["lam_target"]) == 4.0)
    hi = next(t for r, t in triplets if float(r["lam_target"]) == 6651.0)
    headline = sigma_triplet(config=CONFIG_B256, baseline=BASE_SERVING,
                             lam_real=4.0, delta_e=de_b256,
                             source=f"eval.sigma.canonical_delta_e({CONFIG_B256})")
    inner = "\n".join(
        f"| {float(r['lam_target']):.0f} | {float(r['tok_per_s']):.2f} | "
        f"{float(r['batch_mean']):.2f} | {t.immovable_J_per_tok:.5f} | "
        f"{t.delta_e_J_per_tok:.5f} | {float(r['E_per_tok_measured']):.5f} | "
        f"**{t.sigma * 100:.3f}%** | {'⚠️' if t.saturated else ''} |"
        for r, t in triplets
    )

    md = f"""# §4 The σ(λ) Phase Diagram —— 草稿（HotCarbon 5 页）

> **本文件由 `scripts/gen_s4_draft.py` 自动生成**，表里的数全部现读自
> `data/results/load_regime_a800.json`。改数据请重跑脚本，不要手改本文件。
>
> 目标：HotCarbon 2027，5 页含图表，双盲，ACM `sigconf`，无附录。

---

## 本节要立的三件事

1. **σ 有两个数量级的跨度，而分界是 $\\lambda^* = P_{{\\rm idle}}/\\Delta e$。**
2. **$\\lambda^*$ 本身依赖能效配置**（$\\lambda^*_{{B=1}}={lam_star_b1:.1f}$ vs
   $\\lambda^*_{{B=256}}={lam_star_b256:.1f}$，**差 {lam_star_b256 / lam_star_b1:.0f}×**）——所以引用 σ 或 $\\lambda^*$
   都必须带上三元组。
3. **相图的转折点确实可达**：实测吞吐上限 {ceiling:.0f} tok/s，
   是 $\\lambda^*_{{B=256}}$ 的 {ceiling / lam_star_b256:.1f} 倍。

---

## 4.1 定义（把三元组写进式子）

$$\\sigma(B,\\ \\text{{baseline}}) \\;=\\;
\\frac{{\\Delta e(B)}}{{\\Delta e(B) + P_{{\\rm baseline}}/\\lambda}}$$

其中：

- $\\Delta e(B) = (P_{{\\rm act}} - P_{{\\rm baseline}})/\\text{{throughput}}$（增量能量）
- $P_{{\\rm baseline}}/\\lambda$ 是**搬不动**的待机计费
- 分子只含该配置下真正的活跃增量

**引用规则（本文的贡献之一）**：σ 必须连同
**(a) 能效配置 $B$**、**(b) 空闲基线**、**(c) 该点的实际吞吐 $\\lambda_{{\\rm real}}$**
一起报告。三者任一变化，σ 都能差几十倍。**禁止跨配置比较 σ**——
不同 $B$ 的吞吐同时进入分子与分母，比值不可比。

---

## 4.2 实测相图

| $\\lambda_{{\\rm tgt}}$ (tok/s) | $\\lambda_{{\\rm real}}$ | batch | $P_{{\\rm idle}}/\\lambda$ (J/tok) | $\\Delta e$ (J/tok) | $E/N$ (J/tok) | $\\sigma$ | sat. |
|---|---|---|---|---|---|---|---|
{inner}

*表：E1 实测。$\\sigma$ 按每个点自己的配置（`natural`，即服务自然凑到的 batch）
与服务态基线计算。$P_{{\\rm idle}} = {p_idle:.2f}$~W（本轮实测）、
$P_{{\\rm floor}} = {p_floor_canon:.2f}$~W。⚠️ 标记饱和点：$\\lambda_{{\\rm real}} < \\lambda_{{\\rm tgt}}$，
网格的自变量取 $\\lambda_{{\\rm real}}$。*

### 三条读数

**(1) σ 单调上升，跨度两个数量级。**
从 $\\lambda=4$ 的 **{lo.sigma * 100:.2f}%** 到吞吐上限的 **{hi.sigma * 100:.2f}%**。
这不是拟合出来的，是 8 个实测点。

**(2) 分界是 $\\lambda^* = P_{{\\rm idle}}/\\Delta e$，且它依赖配置。**
两个 $\\lambda^*$ 相差 **71×**：低负载下服务自然只凑到 batch≈1，
$\\Delta e(B{{=}}1)=2.416$ J/tok，于是 $\\lambda^*_{{B=1}}={lam_star_b1:.1f}$ tok/s；
而满批配置 $\\Delta e(B{{=}}256)={de_b256:.4f}$ J/tok，$\\lambda^*_{{B=256}}={lam_star_b256:.1f}$ tok/s。
**实测散点在 $\\lambda \\approx 29$ 处跨过 50%，而红线画在 2016。**
这不是矛盾，是两套口径——**这正是「必须带三元组」的量化理由**。

**(3) 转折点可达。**
实测吞吐上限 **{ceiling:.0f} tok/s**（batch 256，背靠背），
是 $\\lambda^*_{{B=256}}$ 的 {ceiling / lam_star_b256:.1f} 倍。
所以"$\\lambda^*$ 以上碳感知重新变成调度问题"这句话在这台机器上**是可测的**，
不是外推。

---

## 4.3 为什么不能把 {lo.sigma * 100:.2f}% 与 0.198% 并排引用（**本节的关键论证**）

论文头条写「凑批后的常开配置下 $\\sigma < 0.4\\%$」（精确值
**{headline.sigma * 100:.4f}%**），而上表 $\\lambda=4$ 处实测是
**{lo.sigma * 100:.3f}%**。两者**相差 {lo.sigma / headline.sigma:.0f}×**。

**两个数都对，但回答的是不同问题**，且**不能跨配置比较**：

| | 头条 {headline.sigma * 100:.4f}% | 上表 {lo.sigma * 100:.3f}% |
|---|---|---|
| 能效配置 | 反事实 $B=256$（请求可缓冲、凑满批） | 实测 `natural`（$B\\approx1$） |
| 该点吞吐 | 按 $\\lambda=4$ 计 | **{lo.lam_real_tok_s:.2f} tok/s** |
| $\\Delta e$ | {headline.delta_e_J_per_tok:.5f} J/tok | {lo.delta_e_J_per_tok:.5f} J/tok |
| $E/N$ | {headline.total_J_per_tok:.4f} J/tok | {lo.total_J_per_tok:.4f} J/tok |
| 问的问题 | 「按此能效配置，理论上有多少能量可搬移」 | 「这个运行点实际发生了什么」 |

$\\lambda=4$ 处 $\\sigma$ 之所以大，是因为该点**吞吐只有
{lo.lam_real_tok_s:.2f} tok/s**，$\\Delta e$ 被撑大两个数量级——
**分子变大是分母被撑大的假象**，$E/N$ 也从 {headline.total_J_per_tok:.2f}
涨到 {lo.total_J_per_tok:.2f} J/tok。可搬移的**绝对量**并没有变多。

> 这一点在本仓库的 `eval/shiftability.py` 里对 $B=1$ 已有同样判断
> （「那是**分母被撑大**的假象，其吞吐只有 B=256 的 x%，$E/N$ 涨到 y J/tok。
> 可搬移的绝对量并没有变多。」）。本节把该判断**原样套用到相图散点上**，
> 并把它升格为引用规则。

### 独立交叉验证（**本节最强的证据**）

读者会问：若 $\\lambda=4$ 处 $\\sigma$ 真有 {lo.sigma * 100:.2f}%，
则碳强度空间 24.0% × {lo.sigma * 100:.2f}% = **{0.240 * lo.sigma * 100:.1f}%**
的总碳节省。**实测不是。**

截止期扫描（该实验**确实在缓冲请求**：patient 臂最多等 6 小时）实测：
唤醒时刻碳强度改好 **24.0%**（101.0 vs 125.3 gCO₂/kWh），
但折算到同一 token 目标后**总碳只变 0.16%**
（`data/results/deadline_sweep_fixed.json`，读数 `eval/deadline_report.py`）。

⇒ 实测比 {0.240 * lo.sigma * 100:.1f}% 低 **{0.240 * lo.sigma / 0.0016:.0f} 倍**。
**这说明"把请求缓冲起来凑大批"这个反事实，在真实 deadline 约束下并没有兑现。**
这正是「凑批后的常开配置」才是现实运行点、且它的 σ 才是头条那个数的实测依据。

---

## 4.4 高 λ 的策略对照：如实标注不可行

本仓库**活环策略对照**仍只落在 $\\lambda=4$ tok/s。
$\\lambda=2016$ 处的策略对照**如实判定为不可行**：1 h 视界只有 2 个碳轨迹点，
唤醒阈值等于视界均值，**无判别力**（记录在产物 `policy_skipped` 行里）。

⇒ 高 $\\lambda$ **只有相图点，没有活环对照**。这条留作后续工作（§7），
不用模型值冒充实测。

---

## 4.5 测量口径（供审稿人复核）

- 产物：`data/results/load_regime_a800.json`
  （自描述头部：model / started_utc / load_type / gpu_indices / sampling_hz / rows）
- 采样：`nvidia-smi` **{10.0:.0f} Hz（100 ms）**，整卡口径；采样率敏感性见 §6
  （10–500 ms 的 J/token 只差 0.66%）
- 负载：Poisson 到达（`load_type = poisson_arrivals`），单租户单实例
- 基线口径：**服务态** $P_{{\\rm idle}}$；硬地板口径并列见
  `eval/shiftability.py`（同配置下相差约 1.6–1.8×）
- $\\sigma$ 的每个值均经 `eval/sigma.py` 的**强制三元组**接口产出，
  由 `tests/test_sigma_triplet.py`（31 项）守护
- 诚实边界：**GPU-only**（`nvidia-smi` 读整卡）。门控期主机/CPU/DRAM 的功率**未测**
  ——那是 E2 的题目（阻塞原因见 §7）

---

## 待办（并入全文前）

- [ ] 图：`figures/fig3_sigma_curve.png` 需要按本节的四条元素重画并**在图注里声明每条曲线的三元组**
- [ ] $\\lambda=4$ 处两套口径的对照，考虑做成一张小表放进 §4.3
- [ ] §6 的采样率/热历史两节写完后，回填 §4.5 的交叉引用
- [ ] 压缩到 5 页时，本节的优先保留项：**4.3 的交叉验证**与**4.2 的表**
"""
    OUT_MD.write_text(md, encoding="utf-8")
    print(f"[write] {OUT_MD.relative_to(ROOT)}")
    print()
    print(f"头条 (B=256, 服务态, λ=4) = {headline.sigma * 100:.4f}%")
    print(f"相图 λ=4 (natural)        = {lo.sigma * 100:.3f}%")
    print(f"相图 λ=6651 (natural)     = {hi.sigma * 100:.3f}%")
    print(f"跨配置倍数                = {lo.sigma / headline.sigma:.0f}×")
    print(f"吞吐上限                  = {ceiling:.0f} tok/s "
          f"= λ*_B256 的 {ceiling / lam_star_b256:.1f}×")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
