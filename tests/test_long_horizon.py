"""长视界（24h）异质 deadline 产物的口径守卫。

这条测试守的是一个**真实发生过的 bug**
--------------------------------------
`remote/serve_closed_loop.py` 原本只切轨迹起点、不切终点：

    carbon = carbon[off_pts:]            # ← 只切起点
    c_mean = statistics.fmean(carbon)    # ← 于是是「偏移→轨迹末尾」的均值

而 `c_mean` 进的是**待机碳项** `P_floor·(H_sim−ON_real)·c_mean/J_PER_KWH`。
待机在物理上只铺满视界，所以必须用**视界窗口内**的均值。

实测（偏移 1995h / 24h）：

| | 修复前 | 修复后 |
|---|---|---|
| `carbon_mean` | 119.01（偏移→末尾） | **109.81（视界窗口）** |
| `carbon_threshold` | 85.00 | **49.15** |
| `gCO2/Mtok` | **388.4** | **349.5（−10.0%）** |

`c_lo` 是 `scale_to_zero` 决定「要不要唤醒」的判据，所以这不只是记错一个数——
它把整轮闭环实验的策略行为都改了。

产物现在带 `carbon_basis` 标记，本测试保证它不会被改回旧口径。
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

RES = ROOT / "data/results"
DT_SIM = 1800.0

# 四个配置：全 patient / 全 urgent（对照）/ 两个异质。
# 「全 urgent」这条基线是必需的 —— 没有它，hetero 与 homog 的差里混着
# 「deadline 组合不同」，而不是「分流有没有用」。
CONFIGS = ("long_homog.json", "long_homog_urgent.json",
           "long_hetero30.json", "long_hetero50.json")
ARCHIVE = "long_homog.buggy.json"


def load(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def window_stats(d: dict) -> tuple[float, float]:
    """返回视界窗口内、以及「偏移→末尾」两个口径的均值。"""
    vals = C.load_carbon()["values"]
    off = int(d["trace_offset_h"] * 3600.0 / DT_SIM)
    n = int(d["horizon_h"] * 3600.0 / DT_SIM)
    return statistics.fmean(vals[off: off + n]), statistics.fmean(vals[off:])


@pytest.mark.parametrize("name", CONFIGS)
def test_artifact_present(name: str) -> None:
    assert (RES / name).is_file(), f"{name} 缺失——长视界结论的证据不在仓库里"


@pytest.mark.parametrize("name", CONFIGS + (ARCHIVE,))
def test_carbon_basis_is_horizon_window(name: str) -> None:
    """⚠️ 守修复前的真 bug：c_mean 必须取自视界窗口，不是「偏移→末尾」。"""
    d = load(name)
    if name == ARCHIVE:
        # 留档的修复前产物**应当**仍是旧口径，否则留档失去意义。
        assert d.get("carbon_basis") != "horizon_window"
        return

    assert d.get("carbon_basis") == "horizon_window", (
        f"{name} 的 carbon_basis={d.get('carbon_basis')!r}；"
        f"若被改回 None/旧值，说明 serve_closed_loop.py 又只切了起点"
    )
    win, rem = window_stats(d)
    assert d["carbon_mean"] == pytest.approx(win, abs=0.01), (
        f"{name} 的 carbon_mean={d['carbon_mean']}，视界窗口真值是 {win:.2f}"
    )
    # 两个口径必须确实不同，否则这条断言形同虚设（窗口太短/偏移太靠后时会重合）。
    assert abs(win - rem) > 1.0, (
        f"{name} 的两个口径只差 {win - rem:.2f}，本条断言失去判别力"
    )


@pytest.mark.parametrize("name", CONFIGS)
def test_carbon_threshold_matches_window(name: str) -> None:
    """策略阈值也必须来自视界窗口内的分位数。"""
    d = load(name)
    vals = C.load_carbon()["values"]
    off = int(d["trace_offset_h"] * 3600.0 / DT_SIM)
    n = int(d["horizon_h"] * 3600.0 / DT_SIM)
    q = int(d["carbon_q"] * 100) - 1
    expect = statistics.quantiles(vals[off: off + n], n=100)[q]
    assert d["carbon_threshold"] == pytest.approx(expect, abs=0.01)


@pytest.mark.parametrize("name", CONFIGS)
def test_remainder_basis_recorded(name: str) -> None:
    """另一个口径要如实留在产物里，便于审计时直接看到差异。"""
    d = load(name)
    _, rem = window_stats(d)
    assert d["carbon_mean_remainder"] == pytest.approx(rem, abs=0.01)
    assert d["carbon_mean_remainder"] > d["carbon_mean"], (
        "本窗口上「偏移→末尾」均值确实高于视界均值；若不再成立，"
        "说明轨迹或窗口变了，需重新确认这条守卫的前提"
    )


@pytest.mark.parametrize("name", CONFIGS)
def test_completion_is_reported_and_sane(name: str) -> None:
    """完成度必须接近 100%，否则 J/token 会因待机摊薄不足而虚高。"""
    d = load(name)
    ratio = d["tokens_served"] / d["tokens_target"]
    assert 0.95 <= ratio <= 1.0, f"{name} 完成度 {ratio:.1%}，账目不可比"


def test_control_exists_and_differs_from_hetero() -> None:
    """「全 urgent」对照必须真的被跑过，且与异质配置不同。

    没有这条基线，E.6.6 的结论就退化成「deadline 松紧之差」，而不是「分流有没有用」。

    注意：早期产物里没记 `urgent_frac`（后来才补进 serve_closed_loop.py 的输出），
    所以这里**用行为证据**判定，而不是读那个字段——否则会把「字段缺失」误判成
    「对照没跑」，也会让本测试对旧产物无谓地脆弱。
    """
    urg = load("long_homog_urgent.json")
    h30 = load("long_hetero30.json")

    def median_batch(d: dict) -> float:
        """用**中位数**而不是均值：每个配置末尾都有一个把积压一次性排空的巨批
        （hetero30 是 238976 token），它会把均值整个带偏，让两者看着差不多。
        中位数不受它影响。"""
        return statistics.median(c["tokens"] for c in d["cycle_detail"])

    mu, m30 = median_batch(urg), median_batch(h30)
    # 全 urgent 时所有到达都进 urgent 批（≈11520 tok）；hetero30 只有 30% 进 urgent 批
    # （≈3456 tok）。若两者接近，说明 urgent_frac 没真正改变到达构成，对照无效。
    assert mu > 2 * m30, (
        f"对照与异质的批大小没拉开（中位 {mu:.0f} vs {m30:.0f}），"
        f"说明 urgent_frac 没有真正改变到达构成，对照无效"
    )
    # 若字段存在（新产物），再交叉验证一次。
    if "urgent_frac" in urg:
        assert urg["urgent_frac"] == pytest.approx(1.0)
        assert h30["urgent_frac"] == pytest.approx(0.3)
