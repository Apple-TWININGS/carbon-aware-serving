#!/usr/bin/env python3
"""可搬移份额 σ —— **三元组（配置, 基线, 吞吐）是 σ 的定义域的一部分，不是一个注释。**

为什么要有这个模块
------------------
本仓库此前同时活着 **四个 σ**，数值相差最多 49×，而它们在不同的表/图/README 段落里
都只被写成「σ」：

    σ = 0.198%   λ=4，**反事实** B=256 能效配置，服务态基线   ← 论文头条
    σ = 9.7%     λ=4，**实测** B≈1（吞吐只有 2.9 tok/s），服务态基线  ← E1 绿圈
    σ = 76.7%    吞吐上限 6775 tok/s，服务态基线
    σ = 视点而定  两策略对照反解（实际节省 ÷ 碳强度空间）

λ*=P_idle/Δe(B) 本身也依赖 B：**λ*_{B=1}=28.5 vs λ*_{B=256}=2016.4，差 71×**。

所以「σ 从 9.7% 升到 76.7%」这句话里的自变量，和「σ=0.198%」这句话里的 σ，
**不是同一个量**。读者把它们并排读，会算出 24.0%×9.7%=2.3% 的节省，
从而得出「本文结论错误」——而实际上两个数都对，只是配置不同。

**结论：σ 离开三元组就没有意义。** 本模块把这条规则做成代码约束，而不是文档约定。

    σ(B, baseline) = Δe(B) / (Δe(B) + P_baseline/λ)

三元组
------
1. **B**        —— 能效配置（batch）。它同时决定 Δe(B) 与该点的实际吞吐。
   低负载下服务**自然只凑到 B≈1**，此时 Δe 大 2–3 个数量级，σ 被分母撑大。
2. **baseline** —— 搬不动的下限相对谁算。服务态 P_idle 与硬地板 P_floor 都实测过，
   同一配置下两者相差约 2×。
3. **λ_real**   —— 该点的**实际吞吐**，不是目标到达率。饱和点上 λ_real < λ_target。

本仓库 σ<0.4% 系列结论一律指 **(B=256, 服务态, λ=4)**。

用法
----
    from eval.sigma import triplet, sigma, CONFIG_B256, BASE_SERVING

    t = triplet(B=CONFIG_B256, baseline=BASE_SERVING, lam=4.0, delta_e=0.0342)
    print(t)                 # 自描述：配置/基线/吞吐/Δe/σ 全在
    t.sigma                  # 0.00198...

    sigma(delta_e=..., p_baseline=..., lam=...)   # 也接受原始功率，但三元组仍需显式给出

口径纪律（由 tests/test_sigma_triplet.py 守护）
-----------------------------------------------
- `sigma()` **必须**被显式告知 B / baseline / λ_real，缺一即 `TripletIncomplete`。
- 禁止用位置参数省略三元组；关键字强制。
- 饱和点（λ_real < λ_target）会打 `saturated` 标记，提醒引用时用 λ_real。
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal

# 允许 `python eval/sigma.py` 直接跑（其余 eval 脚本同一约定）。
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ---------------------------------------------------------------------------
# 三元组的两个枚举维度（用字符串而非 Enum：产物里要序列化进 JSON）
# ---------------------------------------------------------------------------

#: 能效配置。数值是 batch 档位；`f"{B}"` 会进产物键名，故保持简短。
CONFIG_B1 = "B=1"
CONFIG_B16 = "B=16"
CONFIG_B64 = "B=64"
CONFIG_B256 = "B=256"
#: 实测凑批：低负载下服务自然形成的档位（E1 里 λ=4 只能到 ≈1）
CONFIG_NATURAL = "natural"
#: 进程退出式门控（standby 被门控到地板）
CONFIG_GATED = "gated"

#: 空闲基线。σ 相对哪条线算「搬不动」。
BASE_SERVING = "serving"      # 服务态 P_idle：服务一直开着时，调度能动多少
BASE_FLOOR = "floor"          # 硬地板 P_floor：把待机也门控掉之后，还剩多少能动
BASE_PRECONTEXT = "precontext"  # 无 CUDA 上下文

_VALID_CONFIGS = {CONFIG_B1, CONFIG_B16, CONFIG_B64, CONFIG_B256,
                  CONFIG_NATURAL, CONFIG_GATED}
_VALID_BASES = {BASE_SERVING, BASE_FLOOR, BASE_PRECONTEXT}


class TripletIncomplete(ValueError):
    """σ 的三元组（配置 / 基线 / 实际吞吐）不完整。

    这不是参数校验洁癖：**少了任何一个，σ 都能差几十倍**，
    而差的那个数会被当成同一个量引用出去。
    """


# ---------------------------------------------------------------------------
# 三元组本体
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SigmaTriplet:
    """一个 σ 的完整定义域 + 它的值。**打印它比打印 σ 有用。**"""

    config: str                 # 能效配置（B）
    baseline: str               # 空闲基线
    lam_real_tok_s: float       # 实际吞吐（不是目标到达率）
    delta_e_J_per_tok: float    # 该配置下的增量能量
    p_baseline_W: float         # 基线功率
    sigma: float                # = Δe / (Δe + P_baseline/λ_real)
    # --- 可选的审计字段 ---
    lam_target_tok_s: float | None = None
    saturated: bool = False     # λ_real < λ_target：引用时必须用 λ_real
    source: str = ""

    # -- 便利视图 ---------------------------------------------------------
    @property
    def immovable_J_per_tok(self) -> float:
        return self.p_baseline_W / self.lam_real_tok_s

    @property
    def total_J_per_tok(self) -> float:
        return self.immovable_J_per_tok + self.delta_e_J_per_tok

    @property
    def idle_share(self) -> float:
        """σ 的补集（空闲占比）。EXPERIMENTS.md E1 判据用的是**这一列**。"""
        return 1.0 - self.sigma

    def as_row(self) -> dict:
        """给产物/表格用的扁平字典——**每个数都带自己的口径**。"""
        return {
            "config": self.config,
            "baseline": self.baseline,
            "lam_real_tok_s": self.lam_real_tok_s,
            "lam_target_tok_s": self.lam_target_tok_s,
            "saturated": self.saturated,
            "delta_e_J_per_tok": self.delta_e_J_per_tok,
            "p_baseline_W": self.p_baseline_W,
            "immovable_J_per_tok": self.immovable_J_per_tok,
            "total_J_per_tok": self.total_J_per_tok,
            "sigma": self.sigma,
            "sigma_pct": self.sigma * 100.0,
            "idle_share": self.idle_share,
            "source": self.source,
        }

    def label(self) -> str:
        """一句话口径标签，用于表格列头与图注——**引用 σ 时必须带上它**。"""
        base = {"serving": "服务态", "floor": "硬地板",
                "precontext": "无上下文"}.get(self.baseline, self.baseline)
        sat = " ⚠️饱和" if self.saturated else ""
        return (f"σ[配置={self.config}, 基线={base}, "
                f"λ_real={self.lam_real_tok_s:.2f} tok/s{sat}]")

    def __str__(self) -> str:
        return (f"{self.label()} = {self.sigma:.4%}  "
                f"(Δe={self.delta_e_J_per_tok:.5f}, "
                f"搬不动={self.immovable_J_per_tok:.4f}, "
                f"合计={self.total_J_per_tok:.4f} J/tok)")


def _check_enum(value: str, valid: set[str], what: str) -> str:
    if value not in valid:
        raise TripletIncomplete(
            f"{what}={value!r} 不是已知取值；可选 {sorted(valid)}。"
            f"若确实是一个新的配置/基线，请先在 eval/sigma.py 里登记——"
            f"**不登记的取值无法在产物里被区分开，就等于把 σ 变回一个没有口径的数。**")
    return value


def sigma(
    *,
    config: str,
    baseline: str,
    lam_real: float,
    delta_e: float,
    p_baseline: float | None = None,
    lam_target: float | None = None,
    saturated: bool | None = None,
    source: str = "",
) -> SigmaTriplet:
    """算 σ，**强制**给出三元组。返回自描述的 :class:`SigmaTriplet`。

    参数（全部关键字强制——位置参数会让三元组被漏掉而不报错）
    --------------------------------------------------------
    config     能效配置（``CONFIG_B256`` 等）
    baseline   空闲基线（``BASE_SERVING`` / ``BASE_FLOOR`` / ...）
    lam_real   该点**实际吞吐** tok/s（饱和点上不要传目标到达率）
    delta_e    该配置下的增量能量 J/token，= (P_act − P_baseline_recorded)/throughput
    p_baseline 基线功率 W。省略时从 :mod:`eval.canonical` 取
    lam_target 目标到达率（可选，只用于标记饱和）
    saturated  **饱和标记的显式覆盖**。跑 E1 那种"由到达过程自己决定批大小"的实验时，
              产物里已经由 `sweep_load_regime.py` 判定过（它看的是**队列排不空**
              这个物理事实：`pending > 0 or λ_real < 0.9·λ_tgt`），此时**必须把产物值
              传进来**，不要让它在下面对着一个不同的阈值重新猜一遍。
    source     这个数的来源（脚本名 + 产物名），写进产物便于回溯

    ⚠️ 为什么要有 `saturated` 覆盖：本模块原先自带一个 `λ_real < 0.98·λ_tgt` 的启发式，
    而 E1 产物用的是 `pending>0 or λ_real < 0.9·λ_tgt`。两者在 **λ=1024 上给出相反结论**
    （999.82 是目标的 97.6%：0.98 阈值判"饱和"，0.9 阈值不判），于是同一行在
    `paper_hotcarbon/table1_sigma.tex` 里标 ✓、在 E1 产物里不标。
    **判据只能有一处**：有产物就用产物值，没产物才退回启发式（并在 `source` 里注明）。
    """
    _check_enum(config, _VALID_CONFIGS, "config")
    _check_enum(baseline, _VALID_BASES, "baseline")

    for name, v in (("lam_real", lam_real), ("delta_e", delta_e)):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            raise TripletIncomplete(f"{name} 是 nan/None——算不出 σ，也不许填默认值")
    if lam_real <= 0:
        raise TripletIncomplete(f"lam_real={lam_real} 必须为正（σ 的分母是 P_baseline/λ）")
    if delta_e < 0:
        raise TripletIncomplete(f"delta_e={delta_e} 为负——负载功率低于基线，口径错了")

    if p_baseline is None:
        from eval import canonical as C
        p_baseline = {
            BASE_SERVING: C.POWER_STATES_W["idle_serving_W"],
            BASE_FLOOR: C.POWER_STATES_W["floor_W"],
            BASE_PRECONTEXT: C.POWER_STATES_W["idle_prectx_W"],
        }[baseline]
    if p_baseline <= 0:
        raise TripletIncomplete(f"p_baseline={p_baseline} 必须为正")

    immovable = p_baseline / lam_real
    total = immovable + delta_e
    s = delta_e / total if total > 0 else float("nan")

    inferred = saturated is None
    if inferred:
        # 启发式 fallback：**只有在没有产物判定时才用**，并在 source 里留痕。
        saturated = (lam_target is not None and lam_real < lam_target * 0.98)
        if lam_target is not None:
            source = (source + "; saturated=启发式(0.98)").strip("; ")

    return SigmaTriplet(
        config=config, baseline=baseline,
        lam_real_tok_s=float(lam_real),
        delta_e_J_per_tok=float(delta_e),
        p_baseline_W=float(p_baseline),
        sigma=float(s),
        lam_target_tok_s=None if lam_target is None else float(lam_target),
        saturated=bool(saturated),
        source=source,
    )


def canonical_delta_e(*, config: str = CONFIG_B256) -> float:
    """从 :mod:`eval.canonical` 的批扫描算 Δe（J/token）—— **唯一出处**。

    为什么要有这个函数：生成论文表格的脚本此前把 `delta_e=0.03421` 直接写在调用里
    （`scripts/gen_s4_draft.py`），而本仓库的协议 2 说得很清楚——
    **口径只认 `eval/canonical.py`，脚本里不许再写死物理常量**。
    写死的后果不是"数字不对"，而是**它不会跟着产物一起变**：换一台标定过的卡重跑，
    表格还印着旧卡的数，而且没人会发现（生成表原来只查 LaTeX 结构、不查数值）。

    `config` 只接受批档（`B=1`/`B=16`/`B=64`/`B=256`）：`natural`/`gated` 依赖具体
    负载点，得从那个点的产物取，不能在这里编一个。
    """
    from eval import canonical as C
    m = {"B=1": 1, "B=16": 16, "B=64": 64, "B=256": 256}
    if config not in m:
        raise TripletIncomplete(
            f"canonical_delta_e 只支持批档 {sorted(m)}，收到 {config!r}"
            f"（natural/gated 要从该负载点的产物取 Δe）")
    want = m[config]
    rows = [r for r in C.load_sweep()["rows"]
            if r.get("kind") == "batch" and r.get("dtype") == "bfloat16"
            and int(r.get("batch", -1)) == want]
    if not rows:
        raise TripletIncomplete(f"canonical 的批扫描里没有 B={want} 的 bfloat16 行")
    r = rows[0]
    return delta_e_from_power(p_active=float(r["load_W"]),
                             p_baseline=C.POWER_STATES_W["idle_serving_W"],
                             throughput_tok_s=float(r["tok_per_s"]))


def canonical_lambda_star(*, config: str = CONFIG_B256,
                          baseline: str = BASE_SERVING) -> float:
    """λ* = P_baseline / Δe(config)，两边都从 canonical 现读（不写死 2016.4）。"""
    from eval import canonical as C
    p = {BASE_SERVING: C.POWER_STATES_W["idle_serving_W"],
         BASE_FLOOR: C.POWER_STATES_W["floor_W"],
         BASE_PRECONTEXT: C.POWER_STATES_W["idle_prectx_W"]}[baseline]
    return lam_star(p, canonical_delta_e(config=config))


def triplet(*, config: str, baseline: str, lam: float, delta_e: float,
            p_baseline: float | None = None, source: str = "") -> SigmaTriplet:
    """:func:`sigma` 的别名，语义更直白：我要的是一个**三元组**，不是一个数。"""
    return sigma(config=config, baseline=baseline, lam_real=lam,
                 delta_e=delta_e, p_baseline=p_baseline, source=source)


def baseline_power(baseline: str) -> float:
    """基线功率的单一来源查询（避免各处再抄一遍常量）。"""
    _check_enum(baseline, _VALID_BASES, "baseline")
    from eval import canonical as C
    return {
        BASE_SERVING: C.POWER_STATES_W["idle_serving_W"],
        BASE_FLOOR: C.POWER_STATES_W["floor_W"],
        BASE_PRECONTEXT: C.POWER_STATES_W["idle_prectx_W"],
    }[baseline]


def delta_e_from_power(*, p_active: float, p_baseline: float,
                       throughput_tok_s: float) -> float:
    """Δe = (P_act − P_baseline) / throughput。与 :func:`sigma` 同一口径。

    ⚠️ 这里的 ``p_baseline`` 必须与随后传给 :func:`sigma` 的 ``baseline`` **一致**。
    用 pre-context 空闲当基线会把 Δe 高估约 17%（见 ``eval/canonical.py`` 的
    ``lever_ranges`` 注释）。
    """
    if throughput_tok_s <= 0:
        raise TripletIncomplete(f"throughput={throughput_tok_s} 必须为正")
    return (p_active - p_baseline) / throughput_tok_s


def lam_star(p_baseline: float, delta_e: float) -> float:
    """λ* = P_baseline/Δe，即 σ=50% 的到达率。**它依赖 B**（因为 Δe 依赖 B）。

    ⇒ 引用 λ* **必须**写明是哪一档 batch 的 λ*：
    ``λ*_{B=1}=28.5`` 与 ``λ*_{B=256}=2016.4`` 相差 **71×**。
    """
    if delta_e <= 0:
        raise TripletIncomplete(f"delta_e={delta_e} 必须为正，否则 λ* 无意义")
    return p_baseline / delta_e


def lam_star_with_config(*, config: str, baseline: str, delta_e: float) -> dict:
    """:func:`lam_star` 的带口径版本——返回 {值, 配置, 基线, 标签} 而非裸数。"""
    _check_enum(config, _VALID_CONFIGS, "config")
    pb = baseline_power(baseline)
    v = lam_star(pb, delta_e)
    return {"lam_star_tok_s": v, "config": config, "baseline": baseline,
            "p_baseline_W": pb, "delta_e_J_per_tok": delta_e,
            "label": f"λ*[配置={config}, 基线={baseline}] = {v:.1f} tok/s"}


# ---------------------------------------------------------------------------
# 引用规则：给人和给代码各一份
# ---------------------------------------------------------------------------

CITATION_RULE = """\
引用 σ 时必须同时给出三元组：
  (1) 能效配置 B        —— 低负载下服务自然只凑到 B≈1，Δe 大 2–3 个数量级
  (2) 空闲基线           —— 服务态 P_idle 与硬地板 P_floor 相差约 2×
  (3) 该点的实际吞吐 λ_real —— 饱和点上是 λ_real 而非 λ_target

三者任一变化，σ 都能差几十倍。**禁止跨配置比较 σ**：
不同 B 的吞吐同时进入 Δe 的分子与 P_baseline/λ 的分母，比值不可比。

本仓库 σ<0.4% 系列结论一律指 (B=256, 服务态, λ=4)。
λ* 同样依赖 B：λ*_{B=1}=28.5 vs λ*_{B=256}=2016.4，相差 71×。
"""

#: 需要跨配置比较时用的说明文本（放在表格/图注旁）
CROSS_CONFIG_WARNING = """\
⚠️ 本表中的 σ 来自不同能效配置，**不可横向比较**：
  · λ=4 实测凑批（B≈1）的 σ 较大，是因为该点吞吐只有约 2.9 tok/s，
    Δe 被撑大 ⇒ **分子变大是分母被撑大的假象**；
  · 同一 λ 下按 B=256 能效配置计算，Δe 小两个数量级，σ 才降到 <0.4%。
  两个数都对，但回答的是不同问题。引用时必须写明配置。
"""


def describe(d: SigmaTriplet) -> str:
    """人读的一行摘要，含完整三元组。"""
    return str(d)


def to_json_rows(triplets: list[SigmaTriplet]) -> list[dict]:
    """批量转成产物行。"""
    return [t.as_row() for t in triplets]


__all__ = [
    "SigmaTriplet", "TripletIncomplete",
    "CONFIG_B1", "CONFIG_B16", "CONFIG_B64", "CONFIG_B256",
    "CONFIG_NATURAL", "CONFIG_GATED",
    "BASE_SERVING", "BASE_FLOOR", "BASE_PRECONTEXT",
    "sigma", "triplet", "baseline_power", "delta_e_from_power",
    "lam_star", "lam_star_with_config",
    "CITATION_RULE", "CROSS_CONFIG_WARNING",
    "describe", "to_json_rows",
]


def _selfcheck() -> int:
    """无 GPU、无产物的自检：把本模块的三条口径纪律跑一遍。"""
    ok = True

    # 1) 缺三元组必须报错
    for kw in ({"config": CONFIG_B256, "baseline": BASE_SERVING, "delta_e": 0.034},
               {"config": CONFIG_B256, "baseline": BASE_SERVING, "lam_real": 4.0},
               {"baseline": BASE_SERVING, "lam_real": 4.0, "delta_e": 0.034},
               {"config": CONFIG_B256, "lam_real": 4.0, "delta_e": 0.034}):
        try:
            sigma(**kw)  # type: ignore[arg-type]
            print(f"[FAIL] 少了三元组却算出了 σ：{kw}")
            ok = False
        except (TripletIncomplete, TypeError) as exc:
            print(f"[ok] 缺三元组被拦：{sorted(kw)} → {type(exc).__name__}")

    # 2) 未登记的取值必须报错
    try:
        sigma(config="B=42", baseline=BASE_SERVING, lam_real=4.0, delta_e=0.03)
        print("[FAIL] 未登记的 config 被接受")
        ok = False
    except TripletIncomplete:
        print("[ok] 未登记的 config 被拦")

    # 3) 论文头条那条（B=256, 服务态, λ=4）应复现 0.198%
    t = sigma(config=CONFIG_B256, baseline=BASE_SERVING, lam_real=4.0,
              delta_e=0.0342, source="selfcheck")
    print(f"[{'ok' if abs(t.sigma - 0.00198) < 2e-4 else 'FAIL'}] {t}")
    ok &= abs(t.sigma - 0.00198) < 2e-4

    # 4) 同一 λ、实测凑批（B≈1）应落在 ≈9% 量级，且与上一条差 ~49×
    t2 = sigma(config=CONFIG_NATURAL, baseline=BASE_SERVING, lam_real=2.9,
               delta_e=2.5994, source="selfcheck")
    ratio = t2.sigma / t.sigma
    print(f"[{'ok' if ratio > 20 else 'FAIL'}] 跨配置差 {ratio:.0f}× → {t2}")
    ok &= ratio > 20

    # 5) λ* 依赖 B
    a = lam_star_with_config(config=CONFIG_B1, baseline=BASE_SERVING, delta_e=2.42)
    b = lam_star_with_config(config=CONFIG_B256, baseline=BASE_SERVING, delta_e=0.0342)
    print(f"[ok] {a['label']}")
    print(f"[ok] {b['label']}   → 差 {b['lam_star_tok_s']/a['lam_star_tok_s']:.0f}×")

    # 6) 饱和标记
    t3 = sigma(config=CONFIG_B256, baseline=BASE_SERVING, lam_real=12.2,
               lam_target=16.0, delta_e=2.79)
    print(f"[{'ok' if t3.saturated else 'FAIL'}] 饱和点被标记：{t3.label()}")
    ok &= t3.saturated

    print("\n" + CITATION_RULE)
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    raise SystemExit(_selfcheck())
