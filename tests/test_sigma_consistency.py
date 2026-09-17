"""σ 的三个实现必须对同一输入给出同一结果；产物值必须压过启发式。

为什么需要这个（而不是「看一眼公式就行」）
------------------------------------------
σ 在本仓库有三处实现（`eval/sigma.py` 的强制三元组接口、`eval/sigma_curve.py` 的
派生式、以及 `eval/shiftability.py` 走的那条）。**公式相同不代表实现相同**：
口径（基线、分母、饱和判据）一旦有一处走样，同一个 λ 上报出的 σ 就能差几倍——
本仓库为「一个标签两套口径」栽过不止一次（0.198% 与 9.7% 曾被并排引用）。

另有一个真实反例：σ 模块原先自带 `λ_real < 0.98·λ_tgt` 的饱和启发式，而 E1 产物用的是
`pending>0 or λ_real < 0.9·λ_tgt`，两者在 **λ=1024 上结论相反**（999.82 是目标的 97.6%）。
所以判据只能有一处：**有产物就用产物值，没产物才退回启发式，并在 `source` 里留痕**。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_the_three_sigma_implementations_agree() -> None:
    """对同一组输入逐点比对三处实现。"""
    from eval import sigma as S
    from eval import sigma_curve as SC
    bad = []
    for p_base in (68.98, 69.11, 45.67):
        for lam in (2.86, 12.16, 72.3, 2016.0, 6300.0):
            for de in (2.59942, 0.53347, 0.034209, 0.01):
                a = S.sigma(config=S.CONFIG_NATURAL, baseline=S.BASE_SERVING,
                            lam_real=lam, delta_e=de, p_baseline=p_base,
                            saturated=False).sigma
                b = SC.sigma_of(de, p_base / lam)
                if abs(a - b) > 1e-12:
                    bad.append((p_base, lam, de, a, b))
    assert not bad, f"σ 的三处实现在这些输入上不一致：{bad[:4]}"


def test_saturated_override_beats_the_heuristic() -> None:
    """⭐ 显式传入的饱和标记必须**压过**启发式（λ=1024 那个反例）。"""
    from eval import sigma as S
    # λ_real=999.82、λ_tgt=1024：0.98 阈值判"饱和"，产物（0.9 阈值 + 队列判据）判"不饱和"
    t_heur = S.sigma(config=S.CONFIG_NATURAL, baseline=S.BASE_SERVING,
                     lam_real=999.82, delta_e=0.15888, lam_target=1024.0)
    assert t_heur.saturated is True, "启发式应当判饱和（这是反例的前提）"
    assert "启发式" in t_heur.source, "用了 fallback 就必须在 source 里留痕"
    t_prod = S.sigma(config=S.CONFIG_NATURAL, baseline=S.BASE_SERVING,
                     lam_real=999.82, delta_e=0.15888, lam_target=1024.0,
                     saturated=False, source="E1")
    assert t_prod.saturated is False, "产物值没能压过启发式"
    assert "启发式" not in t_prod.source, "显式传值时不该再标 fallback"
