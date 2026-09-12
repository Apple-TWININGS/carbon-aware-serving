"""守卫 `eval/canonical.py` 的口径一致性。

这些测试的存在理由：本仓库此前把同一批数字手抄在多处，口径修正只改了其中一两处，
于是 `README` 说 full=178.1 W 而回放脚本说 189.36 W，两者都自称「实测」。

因此关键测试是 `test_load_phase_matches_raw_logs`：它**从原始功耗日志重算**负载段
均值，与 `canonical.LOAD_PHASE_RAW_W` 比对。任何一次口径漂移或手抄错误都会让它变红。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402


def loaded_mean(path: Path, thr: float = C.IDLE_THR_RAW_W) -> float:
    """从原始功耗日志重算「负载段均值」。"""
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    key = next(k for k in rows[0] if "power" in k.lower())
    p = [float(r[key]) for r in rows if r.get(key) not in (None, "")]
    loaded = [v for v in p if v >= thr]
    assert loaded, f"{path.name}: 没有样本超过 {thr} W"
    return sum(loaded) / len(loaded)


@pytest.mark.parametrize("mode,path", [
    ("full", C.P_FULL_LOG),
    ("bridge", C.P_BRIDGE_LOG),
])
def test_load_phase_matches_raw_logs(mode: str, path: Path) -> None:
    """负载段均值必须能从原始日志重算出来（0.01 W 容差）。"""
    if not path.exists():
        pytest.skip(f"原始日志不在本机: {path}")
    recomputed = loaded_mean(path)
    assert recomputed == pytest.approx(C.LOAD_PHASE_RAW_W[mode], abs=0.01), (
        f"{mode}: canonical 写的是 {C.LOAD_PHASE_RAW_W[mode]:.2f} W，"
        f"但 {path.name} 重算是 {recomputed:.2f} W"
    )


def test_calibrated_is_raw_over_cal() -> None:
    for mode, raw in C.LOAD_PHASE_RAW_W.items():
        assert C.LOAD_PHASE_CAL_W[mode] == pytest.approx(raw / C.CAL, rel=1e-12)


def test_energy_per_token_is_power_over_throughput() -> None:
    for mode in C.LOAD_PHASE_RAW_W:
        expect = C.LOAD_PHASE_CAL_W[mode] / C.THROUGHPUT_TOK_S[mode]
        assert C.ENERGY_PER_TOKEN_J[mode] == pytest.approx(expect, rel=1e-12)
    # 关键结论：负载段校正后 bridge 每 token 更耗能
    assert C.BRIDGE_ENERGY_PENALTY > 0, "bridge 应比 full 每 token 更耗能"
    assert C.BRIDGE_ENERGY_PENALTY == pytest.approx(0.098, abs=0.005)


def test_load_phase_differs_from_superseded_window_mean() -> None:
    """负载段口径必须真的不同于被取代的全窗均值，否则「修正」是假的。"""
    assert C.LOAD_PHASE_CAL_W["full"] != pytest.approx(
        C.SUPERSEDED["power.full_window_mean_calibrated_W"]["value"], abs=0.5)
    assert C.LOAD_PHASE_CAL_W["bridge"] != pytest.approx(
        C.SUPERSEDED["power.bridge_window_mean_calibrated_W"]["value"], abs=0.5)


def test_superseded_entries_are_complete() -> None:
    """每条被取代的值都要注明取代者与原因，否则审计不了。"""
    assert C.SUPERSEDED, "SUPERSEDED 不应为空"
    for key, entry in C.SUPERSEDED.items():
        for field in ("value", "replaced_by", "why"):
            assert entry.get(field) not in (None, ""), f"{key} 缺 {field}"


def test_idle_baselines_are_distinct_and_ordered() -> None:
    """四个空闲口径必须互不相同，且物理上自洽（有上下文 > 无上下文）。"""
    s = C.POWER_STATES_W
    assert s["floor_W"] < s["idle_context_W"], "无上下文应低于有上下文"
    assert s["floor_W"] < s["idle_serving_W"]
    assert s["idle_prectx_W"] < s["idle_serving_W"], (
        "pre-context 空闲低于服务态空闲；若相等说明测量没区分这两个状态"
    )
    assert len(set(s.values())) == len(s), "四个空闲口径不应有重复值"


def test_lever_batch_dominates_everything_else() -> None:
    """A 部分的核心断言：batch 是一阶杠杆，其余旋钮都在 ±15% 内。"""
    r = C.lever_ranges()
    assert "batch" in r
    assert r["batch"] > 50, f"batch 动态范围应远超其它旋钮，实测 {r['batch']:.1f}×"
    for name, factor in r.items():
        if name == "batch":
            continue
        assert abs(factor - 1.0) < 0.20, (
            f"{name} 声称是小杠杆，但实测 {factor:.3f}× 偏离 1 超过 20%"
        )


def test_throughput_penalty_is_the_claimed_value() -> None:
    """「bridge 慢 12.8%」必须与吞吐常量自洽。"""
    drop = 1 - C.THROUGHPUT_TOK_S["bridge"] / C.THROUGHPUT_TOK_S["full"]
    assert drop == pytest.approx(0.128, abs=0.005)


def test_artifacts_exist() -> None:
    for p in (C.P_TRACE, C.P_SWEEP, C.P_STATES, C.P_WAKE, C.P_CONS, C.P_CURVE):
        assert p.exists(), f"缺少产物 {p.relative_to(ROOT)}（复现凭据必须入库）"


def test_idle_baseline_is_per_gpu_not_per_model() -> None:
    """Consolidation 通道的全部前提：空闲基线是每卡的。

    idle_sharing()[K] = P_idle(K) / (K · P_idle(1))：
      1.0  = 空闲随模型数线性增长（不共享，consolidation 无收益）
      1/K  = 空闲完全共享（每租户空闲成本摊薄为 1/K）

    实测应贴近 1/K 而远离 1.0。
    """
    share = C.idle_sharing()
    assert 1 in share
    assert share[1] == pytest.approx(1.0, abs=1e-9)
    for K, ratio in share.items():
        if K == 1:
            continue
        ideal = 1.0 / K                      # 完全共享
        assert ratio < ideal * 1.15, (
            f"K={K}：共享比 {ratio:.4f} 明显高于完全共享的 {ideal:.4f}，"
            f"说明空闲在模型间有额外开销"
        )
        assert ratio < 0.75, (
            f"K={K}：共享比 {ratio:.4f} 接近 1，说明空闲基本不共享"
        )


def test_consolidation_idle_growth_is_small() -> None:
    """K 从 1 到最大值，空闲功率增长应远小于线性。"""
    c = C.load_consolidation()
    kmax = max(c["idle_W"])
    growth = c["idle_W"][kmax] / c["idle_W"][1]
    assert growth < 1.30, f"K={kmax} 的空闲功率是 K=1 的 {growth:.2f} 倍，过高"
    # 显存必须是线性的（证明模型确实都加载了，不是测量假象）
    mem_growth = c["mem_MiB"][kmax] / c["mem_MiB"][1]
    assert mem_growth == pytest.approx(kmax, rel=0.15), (
        f"显存应随 K 线性增长，实测 {mem_growth:.2f}×（K={kmax}）——"
        f"若显存没涨，说明模型没有真的常驻，空闲共享的结论不成立"
    )


def test_carbon_trace_summary_matches_file() -> None:
    c = C.load_carbon()
    assert c["n"] == 17537
    assert c["mean"] == pytest.approx(125.1, abs=0.1)
    assert c["min"] == pytest.approx(14.0, abs=0.1)
    assert c["max"] == pytest.approx(303.0, abs=0.1)
