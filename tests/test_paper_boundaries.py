"""守卫评审硬伤的修复不被静默回退。

存在理由
--------
本仓库出过一次"论文用自己的实验否定自己"的事故（见 `PAPER.md` §6），根因是**同一个
结论在两处写法不同**。这次评审又指出三处硬伤，而它们都属于"改一次文字就够、但下次
改别的章节时最容易被顺手删掉"的类型：

1. **账本里没有主机**：门控的 33.7% 只覆盖 GPU，节点级是**上界**。此前一版把它写成
   实例级节省的"下界"，方向正好反了。
2. **精度声明没有误差棒**：同一逻辑态的 idle 在会话间差 2–3 W（约 3–4%），
   所以 0.03% / 0.2% / 0.06 pp 这类数字必须按"不可分辨"读，不能当实测差异。
3. **层级表只测了静态批**：`batch 之外没有一阶杠杆` 这句话必须带范围限定，
   否则会被当成对 continuous batching 的结论。

这三条都是**文字性修复**，因此只能靠文字守卫。谁把它们删了，测试就红。
"""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "PAPER.md"
README = ROOT / "README.md"
EXPERIMENTS = ROOT / "EXPERIMENTS.md"


def read(p: Path) -> str:
    if not p.exists():
        pytest.skip(f"{p.name} 不在本机")
    return p.read_text(encoding="utf-8").replace("\r\n", "\n")


@pytest.fixture(scope="module")
def paper() -> str:
    return read(PAPER)


@pytest.fixture(scope="module")
def readme() -> str:
    return read(README)


# ---------------------------------------------------------------------------
# 硬伤 1：主机不在账内，33.7% 是上界
# ---------------------------------------------------------------------------

def test_paper_scopes_gating_saving_to_the_gpu(paper: str) -> None:
    """门控的节省必须写明是 GPU 口径、且是节点级上界。"""
    assert "§3.5" in paper, "论文必须保留 §3.5（主机边界）这一节"
    assert "upper bound on the node-level" in paper, (
        "门控节省必须被明确写成节点级上界；此前一版写成「实例级下界」，方向是错的"
    )
    # 敏感度表的关键行必须在
    for row in ("40 W", "80 W"):
        assert row in paper, f"§3.5 的敏感度表缺少 {row} 那一行"


def test_paper_does_not_claim_a_node_level_lower_bound(paper: str) -> None:
    """不得再出现"GPU 口径节省 = 实例级节省的下界"这类方向性错误。

    允许把旧的错误写法作为反面引用（`§3.5` 里就有一句），因此只在**没有否定语境**
    的情况下才判失败。
    """
    import re

    for m in re.finditer(r"lower bound", paper):
        ctx = paper[max(0, m.start() - 260):m.start() + 260]
        assert any(k in ctx for k in ("opposite", "earlier draft", "wrong", "not a")), (
            "「lower bound」出现在没有否定语境的句子里——GPU 节省不可能是节点级下界"
        )


def test_readme_carries_the_host_caveat(readme: str) -> None:
    assert "节点级" in readme and "上界" in readme, "README 必须写明节点级上界"
    assert "主机" in readme, "README 必须说明主机功耗没有测"


# ---------------------------------------------------------------------------
# 硬伤 2：分辨率下限与"不可分辨"清单
# ---------------------------------------------------------------------------

def test_paper_states_the_resolution_floor(paper: str) -> None:
    """§4.5 必须给出分辨率下限，并逐条标注哪些数字不可分辨。"""
    assert "§4.5" in paper or "### 4.5" in paper, "论文必须保留 §4.5（不确定度）"
    assert "3–4%" in paper or "3-4%" in paper, "必须给出会话间漂移（约空闲基线的 3–4%）"
    assert "Can this setup resolve it?" in paper, "§4.5 必须保留逐条能否分辨的表"
    # 低分辨率的那几个数字必须被点名
    for token in ("0.03%", "0.06 pp"):
        assert token in paper, f"§4.5 的不可分辨清单里应出现 {token}"


def test_paper_labels_single_run_precision(paper: str) -> None:
    assert "single run" in paper or "single-run" in paper, (
        "必须明说这些数字是单次运行；否则读者会把 0.03% 当成实测差异"
    )
    assert "E4" in paper, "必须指向 E4（可重复性实验）"


# ---------------------------------------------------------------------------
# 硬伤 3：静态批的范围限定
# ---------------------------------------------------------------------------

def test_lever_hierarchy_is_scoped_to_static_batching(paper: str) -> None:
    """「batch 之外没有一阶杠杆」必须带范围限定。"""
    assert "under a static-batch service model" in paper, (
        "§5.1 的层级结论必须限定在静态批服务模型下"
    )
    assert "E3" in paper, "必须指向 E3（vLLM 下的层级复测）"
    assert "fp8" in paper, "必须承认 fp8/int8 与 KV 量化完全没测"


# ---------------------------------------------------------------------------
# 待跑实验的清单必须存在且不得被悄悄标成"已完成"
# ---------------------------------------------------------------------------

def test_experiments_doc_lists_all_four_harnesses() -> None:
    text = read(EXPERIMENTS)
    for exp in ("E1", "E2", "E3", "E4"):
        assert exp in text, f"EXPERIMENTS.md 缺少 {exp}"
    for script in ("remote/sweep_load_regime.py", "eval/sigma_curve.py",
                   "remote/measure_node_power.py", "eval/node_power_report.py",
                   "remote/serve_vllm_levers.py", "eval/vllm_lever_summary.py",
                   "remote/repeat_and_ci.py", "eval/uncertainty.py"):
        assert script in text, f"EXPERIMENTS.md 里没有登记 {script}"


def test_experiments_are_declared_not_yet_run() -> None:
    """产物不存在时，文档必须仍标注为未跑。

    这条守卫的是"文档声称跑过了、但仓库里没有产物"这种漂移——一旦真跑了，
    产物会出现在 data/results/，此时本测试自动放行。
    """
    text = read(EXPERIMENTS)
    artifacts = {
        "E1": ROOT / "data/results/load_regime_a800.json",
        "E2": ROOT / "data/results/node_power_a800.json",
        "E3": ROOT / "data/results/vllm_levers_a800.json",
        "E4": ROOT / "data/results/repeat_a800.json",
    }
    for exp, path in artifacts.items():
        if not path.exists():
            assert "未跑" in text, (
                f"{path.name} 不存在，EXPERIMENTS.md 的进度表必须仍标注「未跑」"
            )


def test_paper_points_at_the_experiment_protocol(paper: str) -> None:
    assert "EXPERIMENTS.md" in paper, "论文必须指向 EXPERIMENTS.md"
    assert "A.5" in paper, "论文必须有 §A.5（待跑实验规格）"
