"""守卫 `LEVER_AUDIT.md` 里的数字与产出脚本一致。

存在理由：该文档此前把 batch 跨度写成 76.5×、临界到达率写成 15.6 tok/s，而这两个
数都来自**错误的空闲基线**（审计脚本在建立 CUDA 上下文之前测的 45.18 W，而非服务态
的 68.98 W）。文档与脚本各说各话，且两者都自称实测。

本测试把文档里的关键数字抽出来，与 `eval/canonical.py` / 产出脚本重算的结果比对。
数字一漂，测试就红。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

DOC = ROOT / "LEVER_AUDIT.md"


@pytest.fixture(scope="module")
def text() -> str:
    if not DOC.exists():
        pytest.skip("LEVER_AUDIT.md 不在本机")
    return DOC.read_text(encoding="utf-8")


def test_doc_exists(text: str) -> None:
    assert len(text) > 2000


def test_batch_range_matches_canonical(text: str) -> None:
    """文档声明的 batch 动态范围必须等于 canonical 重算值。"""
    expect = C.lever_ranges()["batch"]
    found = [float(m) for m in re.findall(r"\*\*([\d.]+)×\*\*", text)]
    assert found, "文档里找不到形如 **70.6×** 的动态范围"
    assert any(abs(f - expect) < 1.0 for f in found), (
        f"canonical 算出 batch = {expect:.2f}×，但文档里没有匹配值（找到 {found}）"
    )


def test_superseded_idle_baseline_is_not_used(text: str) -> None:
    """被取代的 45.18 W 基线不得再出现在 A 节的数据表里。"""
    bad = C.POWER_STATES_W["idle_prectx_W"]
    # 允许在「基线事故」小节里作为反面例子出现
    occurrences = [m.start() for m in re.finditer(re.escape(f"{bad:.2f}"), text)]
    for pos in occurrences:
        context = text[max(0, pos - 400):pos + 400]
        assert any(k in context for k in ("事故", "高估", "并不是服务态", "45.18 W vs")), (
            f"{bad} W 出现在非「反面例子」的语境里；它是错误的 Δe 基线"
        )


def test_delta_e_table_matches_sweep_recompute(text: str) -> None:
    """A.2 表里的 Δe 必须能从 sweep JSON + 服务态基线重算出来。"""
    doc = C.load_sweep()
    idle = C.POWER_STATES_W["idle_serving_W"]
    rows = [r for r in doc["rows"]
            if r["kind"] == "batch" and r["dtype"] == "bfloat16"]
    if not rows:
        pytest.skip("sweep JSON 里没有 bf16 batch 行")
    for r in rows:
        expect = (r["load_W"] - idle) / r["tok_per_s"]
        assert f"{expect:.4f}" in text, (
            f"B={r['batch']} 的 Δe 应为 {expect:.4f} J/token，但文档里找不到"
        )


def test_crossover_lambda_matches(text: str) -> None:
    """C.5 的临界到达率 λ*=P_idle/Δe(B) 必须与 canonical 自洽。"""
    idle = C.POWER_STATES_W["idle_serving_W"]
    doc = C.load_sweep()
    rows = [r for r in doc["rows"]
            if r["kind"] == "batch" and r["dtype"] == "bfloat16"]
    for r in rows:
        de = (r["load_W"] - idle) / r["tok_per_s"]
        lam = idle / de
        # 只在 C.5 表里出现的那两个 B 上检查
        if r["batch"] in (1, 256):
            assert f"{lam:.1f}" in text, (
                f"B={r['batch']} 的 λ* 应为 {lam:.1f} tok/s，但文档里找不到"
            )


def test_no_stale_batch_range(text: str) -> None:
    """旧的 76.5× 不得再被**当作实际值**呈现（它来自错误基线）。

    允许它在解释口径事故的句子里作为反面引用出现（如「虚报成 76.5×」），
    因此这里只禁止加粗的声明形式与表格单元格形式。
    """
    assert "**76.5×**" not in text, "文档仍把 76.5× 当作 batch 跨度声明"
    assert "| **76.5×** |" not in text
    assert "1195.6" not in text, "文档里仍有旧的临界到达率 1195.6"


def test_flexibility_curve_numbers_match(text: str) -> None:
    """C.2 里 λ=4 的基准值与曲线 CSV 一致。"""
    rows = [r for r in C.load_curve() if float(r["lam"]) == 4.0]
    if not rows:
        pytest.skip("flexibility_curve.csv 未包含 λ=4")
    base = max(float(r["base_gco2_per_mtok"]) for r in rows)
    assert f"{base:.1f}" in text, (
        f"λ=4 的基准应为 {base:.1f} gCO2/1Mtok，但文档里找不到"
    )
