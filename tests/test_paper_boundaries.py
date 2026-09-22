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
    """README 必须写明「节点级上界」与「主机没测」。

    ⚠️ 双语守卫：README 主版本是英文，中文原文在 `README.zh-CN.md`。两个版本
    任意一个到位即可 —— 守的是**这句话写了没有**，不是它用什么语言写。
    """
    low = readme.lower()
    assert ("节点级" in readme and "上界" in readme) or ("node" in low and "upper bound" in low), (
        "README 必须写明节点级上界（中文「节点级 + 上界」或英文 node + upper bound）")
    assert "主机" in readme or "host" in low, (
        "README 必须说明主机功耗没有测（中文「主机」或英文 host）")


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

def test_experiments_doc_lists_all_five_harnesses_and_probes() -> None:
    text = read(EXPERIMENTS)
    for exp in ("E1", "E2", "E3", "E4", "E5"):
        assert exp in text, f"EXPERIMENTS.md 缺少 {exp}"
    for script in ("remote/sweep_load_regime.py", "eval/sigma_curve.py",
                   "remote/measure_node_power.py", "eval/node_power_report.py",
                   "remote/serve_vllm_levers.py", "eval/vllm_lever_summary.py",
                   "remote/repeat_and_ci.py", "eval/uncertainty.py",
                   "remote/probe_power_limit.py",
                   # 四个方法学探针（P3/P4 是同一脚本的两个模式）
                   "remote/probe_power_decay.py", "remote/probe_sampling_rate.py",
                   "remote/probe_gap_power.py"):
        assert script in text, f"EXPERIMENTS.md 里没有登记 {script}"
    for probe in ("P1", "P2", "P3", "P4", "P5"):
        assert probe in text, f"EXPERIMENTS.md 缺少探针 {probe}"


def test_experiments_header_status_is_not_stale() -> None:
    """文档头部不得再声称"全部尚未执行"。

    守卫的是**头部与进度表漂移**：本轮真的发生过一次——标题写着"四个待跑实验"、
    前言写着"全部为「已写好代码、尚未执行」"，而同一文件的进度表里 E1 与 E4 都是 ✅。
    这类矛盾审稿人一眼就看到，而且是纯文字性的，删改别的章节时最容易顺手带回来。
    """
    text = read(EXPERIMENTS)
    ran = [ROOT / "data/results/load_regime_a800.json",
           ROOT / "data/results/repeat_a800.json"]
    if any(p.exists() for p in ran):
        head = text[:2000]
        assert "尚未执行" not in head, (
            "E1/E4 的产物已存在，但 EXPERIMENTS.md 的前言仍声称「尚未执行」")
        assert "四个待跑实验" not in text, "标题必须反映实际数量（五个实验 + 四个探针）"
        for probe in ("P1", "P2", "P3"):
            assert probe in text, f"已跑的探针 {probe} 必须登记"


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
        "E5": ROOT / "data/results/power_limit_a800.json",
    }
    for exp, path in artifacts.items():
        if not path.exists():
            assert "未跑" in text, (
                f"{path.name} 不存在，EXPERIMENTS.md 的进度表必须仍标注「未跑」"
            )
    # E5 的阻塞原因必须写具体，不能只写"未跑"
    assert "Insufficient Permissions" in text, (
        "E5 未跑必须写明具体阻塞原因（容器内 `nvidia-smi -pl` 返回 Insufficient Permissions），"
        "而不是含糊的「需要权限」")


# ---------------------------------------------------------------------------
# 空闲项的热状态口径（P3/P4）：正文必须写到，且必须带上条件
# ---------------------------------------------------------------------------

def test_paper_documents_the_idle_term_uncertainty(paper: str) -> None:
    """§4.5.2 必须存在，并且把「空闲基线依赖热状态」写成条件而不是脚注。

    这是本轮唯一一处**加强**主结论的发现（分母不干净，而主结论的余量有两个数量级），
    但它的写法很容易在改写 §4.5 时被裁掉——裁掉之后论文就会宣称一个它没有的精度。
    """
    assert "### 4.5.2" in paper, "论文必须有 §4.5.2（空闲项已知到什么程度）"
    for token in ("thermal history", "38 °C", "45 °C", "52 °C"):
        assert token in paper, f"§4.5.2 缺少实测证据：{token}"
    assert "+0.65%" in paper and "+9.56%" in paper, "两个臂的误差必须都写出"
    # 也必须写出它**不影响**主结论，否则读者会以为论文被推翻
    assert "margin" in paper.lower(), "必须说明主结论对这个误差不敏感（余量足够大）"


def test_readme_carries_the_idle_section(readme: str) -> None:
    """README 必须保留「空闲项依赖热状态」这一节——它是本工作最重要的方法学发现。

    ⚠️ 双语守卫：英文版写 thermal history，中文版写「热状态 / 卡温」，任一命中即可。
    """
    assert "## 10." in readme, "README 必须有 §10（方法与自我审计）"
    assert "热状态" in readme or "卡温" in readme or "thermal" in readme.lower(), (
        "README §10 必须写明真变量是卡温（中文「热状态/卡温」或英文 thermal）")
    for token in ("+0.65%", "+9.56%"):
        assert token in readme, f"README §10 缺少实测值 {token}"


def test_readme_says_what_was_done() -> None:
    """README 是门面：必须有一节「我做了什么」，且头版给出主结果。

    这一条守的是**呈现**而不是数字——本仓库的文档曾经是一份调试日记，
    读者要翻到第三节才知道做了什么。门面必须先是功劳清单，其次才是自我审计。
    """
    readme = read(README)
    # ⚠️ 双语守卫：英文版标题是「## 0. What I did」（中文原文见 README.zh-CN.md）。
    intro_head = next((h for h in ("## 0. 我做了什么", "## 0. What I did") if h in readme), None)
    assert intro_head is not None, (
        "README 开头必须有「我做了什么」一节（中文「## 0. 我做了什么」或英文「## 0. What I did」）")
    head = readme[:6000]
    assert "σ" in head and "0.198%" in head, "头版必须给出 σ 与它的实测值"
    # 自我审计必须在后面，不能在门面上
    assert readme.index(intro_head) < readme.index("## 10."), \
        "自我审计必须下沉到门面之后"


def test_paper_points_at_the_experiment_protocol(paper: str) -> None:
    assert "EXPERIMENTS.md" in paper, "论文必须指向 EXPERIMENTS.md"
    assert "A.5" in paper, "论文必须有 §A.5（待跑实验规格）"


# ---------------------------------------------------------------------------
# 门面上的数字必须可复核
# ---------------------------------------------------------------------------

def test_readme_quotes_the_real_test_count() -> None:
    """README 里写的测试条数必须与 `pytest --collect-only` 的真实条数一致。

    存在理由：README 曾写「139 次提交」「656 条断言」——两个数都是**手抄**的，
    前者随每次提交漂、后者随每次加测试漂（656 实际是 658）。本仓库为「数字只许有
    一处来源」专门建了 `eval/canonical.py`，却在门面上又手抄了一次。
    这条守卫兜底：**门面上的数字必须能被读者一条命令复核**。

    ⚠️ 用 `--collect-only` 而不是真跑一遍：前者只收集、不执行，所以不会递归调用本测试。

    ⚠️ README 里**只允许出现一处**条数（30 秒版那句）。此前「工程规模」那行也写了一遍，
    于是每次增删测试都要改两处——第一处改了第二处忘掉，守卫就红（实测发生过一次）。
    留一处，改起来只有一处。
    """
    import re
    import subprocess
    import sys

    readme = read(README)
    claimed = [int(m) for m in re.findall(r"(\d+)\s*(?:passed|条断言)", readme)]
    assert claimed, "README 必须写出测试条数（30 秒版那句 / the 30-second section）"

    out = subprocess.run([sys.executable, "-m", "pytest", "tests/", "--collect-only", "-q"],
                         cwd=ROOT, capture_output=True, text=True)
    m = re.search(r"(\d+)\s+tests?\s+collected", out.stdout)
    assert m, f"无法从 pytest --collect-only 解析条数（stderr 末 200 字）：{out.stderr[-200:]}"
    real = int(m.group(1))

    bad = sorted({n for n in claimed if n != real})
    assert not bad, (
        f"README 写了 {bad}，而实际收集到 {real} 条测试。"
        f"门面上的数字必须可复核——请同步 README 的每一处。")


def test_chinese_readme_does_not_drift_from_the_english_one() -> None:
    """双语 README 的测试条数**不得各说各话**。

    存在理由：`test_readme_quotes_the_real_test_count` 只读 `README.md`，
    于是 `README.zh-CN.md` 的条数可以静默漂掉。**2026-09-18 真实发生过**：
    英文版已被同步到 755，中文版仍写着 748，而守卫全绿。
    这条把「数字只许有一处来源」的规矩延伸到中文版 —— 它要么不存在，
    要么必须与英文版**声称同一个数**。
    """
    import re

    zh = ROOT / "README.zh-CN.md"
    if not zh.exists():
        return
    pat = r"(\d+)\s*(?:passed|条断言)"
    en_nums = {int(m) for m in re.findall(pat, read(README))}
    zh_nums = {int(m) for m in re.findall(pat, read(zh))}
    assert zh_nums <= en_nums, (
        f"中文版 README 的测试条数 {sorted(zh_nums)} 不在英文版的 {sorted(en_nums)} 里"
        f"—— 两版漂了，必须同步。")


def test_readme_documents_the_figure_misreadings(readme: str) -> None:
    """fig.3 的三个歧义点必须在图注里写清——图本身只放短标签。

    这张图曾出现过一个真缺陷：棕线上写着「实测散点在这里跨过 50%」并指向 λ*_B1=28.5，
    而散点实际在 λ≈34 处跨过（见 `tests/test_sigma_curve_annotations.py`）。
    长解释因此从图上搬到图注——**图注就必须承担这三条**，否则读者还是会误读。

    ⚠️ 双语守卫：图注在英文版里写 green circles / red square，在中文版里写「绿圈 / 红方块」，
    两条 λ 与 λ≈34 是字形 token，两版都一样。任一语言命中即可。
    """
    low = readme.lower()
    for tokens, why in (
        (("λ*_{B=1}",), "两条 λ* 不是同一个东西"),
        (("λ≈34",), "实测散点跨过 50% 的位置"),
        (("绿圈", "green circle"), "绿圈与蓝线的口径差异"),
        (("红方块", "red square"), "红方块只有一个点"),
    ):
        assert any(t in readme or t in low for t in tokens), (
            f"fig.3 的图注缺少「{why}」这一条说明"
            f"（接受 {' 或 '.join(tokens)}）")


# ---------------------------------------------------------------------------
# 论文的头条表必须与 E1 产物逐格一致
# ---------------------------------------------------------------------------

def test_paper_table_71_matches_the_e1_artifact() -> None:
    """Table 7.1（σ(λ) 扫描，fig. 3 的数据）必须与 `load_regime_a800.json` 逐格一致。

    守的是本仓库栽过最多次的那一类：**同一批数字被手抄到第二处，然后只改了一处**。
    论文是投稿件，这张表是它的头条数据，所以对到 0.1 个百分点。

    顺带守住表头写法：**必须是 `λ_real`**。论文里同时活着两套 λ 口径——
    产物里的 λ_target（图 3 的 x 轴）与 λ_real（本表），两者在饱和点相差可达 1.7 倍
    （4 → 2.86）。表头不写明是哪一套，读者就会拿图上的 4 去对表里的 2.9。
    """
    import json
    import re

    art = ROOT / "data/results/load_regime_a800.json"
    if not art.is_file():
        pytest.skip("load_regime_a800.json 不在本机")
    doc = json.loads(art.read_text(encoding="utf-8-sig"))
    rows = sorted((r for r in doc["rows"] if r.get("kind") == "load"),
                  key=lambda r: r["lam_target"])
    assert len(rows) == 8, f"E1 的负载点应为 8 个，产物里有 {len(rows)} 个"

    paper = read(PAPER)
    head = re.search(r"^\|\s*λ_real \(tok/s\)\s*\|(.+)\|\s*$", paper, re.M)
    assert head, "Table 7.1 的表头必须写成 `λ_real (tok/s)`（两套 λ 口径不能混用）"
    sig = re.search(r"^\|\s*measured σ\s*\|(.+)\|\s*$", paper, re.M)
    assert sig, "Table 7.1 缺 `measured σ` 那一行"
    lam_cells = [c.strip() for c in head.group(1).split("|")]
    sig_cells = [c.strip().replace("**", "") for c in sig.group(1).split("|")]
    assert len(lam_cells) == len(rows) == len(sig_cells), (
        f"列数对不上：表 {len(lam_cells)} λ / {len(sig_cells)} σ，产物 {len(rows)} 行")

    for r, lam_cell, sig_cell in zip(rows, lam_cells, sig_cells):
        want_lam = (f"{r['tok_per_s']:.1f}" if r["tok_per_s"] < 100
                    else f"{r['tok_per_s']:.0f}")
        assert lam_cell == want_lam, (
            f"λ_target={r['lam_target']:.0f} 的 λ_real：论文写 {lam_cell}，产物是 {want_lam}")
        want_sig = f"{r['optimizable_share_realized'] * 100:.1f}%"
        assert sig_cell == want_sig, (
            f"λ_target={r['lam_target']:.0f} 的 σ：论文写 {sig_cell}，产物是 {want_sig}")


