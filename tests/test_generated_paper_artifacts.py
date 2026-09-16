"""pytest 入口：守护自动生成的 LaTeX 表与 §4 草稿。

为什么需要这个（而不是「看一眼就行」）
------------------------------------
`paper_hotcarbon/table1_sigma.tex` 与 `CASB_S4_draft.md` 由
`scripts/gen_s4_draft.py` **从产物现读现写**。这样做的收益是表格永远与产物同步；
代价是**生成的 .tex 没人审**——一旦生成逻辑写错（多余的 `\\`、列数不匹配、
用了未加载宏包的命令），错误会静静地躺在文件里，直到你把它并进正文才发现。

本机**没有 LaTeX 工具链**（pdflatex/xelatex/tectonic 都不存在），所以无法真编译。
退而求其次：把「编译会立刻报错」的那几类问题做成**静态检查**——
它们正是手写 .tex 时最常犯、且报错信息最难懂的一类。

不检查排版好不好看，只检查**结构是否合法**。
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TEX = ROOT / "paper_hotcarbon/table1_sigma.tex"
MD = ROOT / "CASB_S4_draft.md"


# ---------------------------------------------------------------------------
# 存在性与可再生成性
# ---------------------------------------------------------------------------

def test_artifacts_exist():
    assert TEX.is_file(), "table1_sigma.tex 不存在——跑 python scripts/gen_s4_draft.py"
    assert MD.is_file(), "CASB_S4_draft.md 不存在——跑 python scripts/gen_s4_draft.py"


def test_generator_is_declared_in_the_file():
    """生成的 .tex 必须自带「不要手改」标记，否则下一个人会手改然后被覆盖。"""
    head = TEX.read_text(encoding="utf-8").splitlines()[:3]
    assert any("自动生成" in ln or "不要手改" in ln for ln in head), \
        "生成的 .tex 头部缺少「自动生成，不要手改」提示"


def test_source_artifact_is_committed():
    """表格的数据来源必须在库里——否则别人无法复核这张表。"""
    src = ROOT / "data/results/load_regime_a800.json"
    assert src.is_file(), "E1 产物不在库里：表格数字无法被复核"


# ---------------------------------------------------------------------------
# LaTeX 结构合法性
# ---------------------------------------------------------------------------

def _tex() -> str:
    return TEX.read_text(encoding="utf-8")


def _strip_comments(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in text.splitlines())


def test_environments_are_balanced():
    body = _strip_comments(_tex())
    for env in ("table", "tabular"):
        assert body.count(f"\\begin{{{env}}}") == body.count(f"\\end{{{env}}}"), \
            f"{env} 环境不配对"


def test_braces_are_balanced():
    """花括号必须配平——不平衡是 LaTeX 最典型的致命错误。"""
    body = _strip_comments(_tex())
    depth = 0
    for ch in body:
        if ch == "{" and not _escaped(body, body.index(ch)) if False else ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        assert depth >= 0, "出现多余的 }"
    assert depth == 0, f"花括号不配平（差 {depth}）"


def _escaped(text: str, i: int) -> bool:      # 供未来扩展；当前未用
    return i > 0 and text[i - 1] == "\\"


def test_no_stray_line_continuations():
    """Python 字符串续行残留必须被抓住。

    生成脚本里写多行字符串时，一个转义错位就会把内容切成两行，产生
    「反斜杠 + 换行 + 空行 + 其余内容」——那在 .tex 里是一个孤立的反斜杠命令，
    LaTeX 会报一句极难懂的错误。

    ⚠️ 本测试不能再宽：**表格行尾的 `\\\\` 是合法的换行命令**（数据行都以它结尾），
    所以不能简单断言「行尾不能有反斜杠」——初版就是这么写的，误报了全部数据行。
    真正的判据是：**反斜杠后跟换行、再跟一个空行**——合法 .tex 里不会这样排。
    """
    body = _strip_comments(_tex())
    bad = re.findall(r"\\(?:\r?\n)[ \t]*(?:\r?\n)", body)
    assert not bad, f"发现 {len(bad)} 处孤立续行残留——检查生成脚本的字符串拼接"


def test_tabular_column_count_matches_declaration():
    """每行的 `&` 数必须 = 列数−1。列数不匹配 LaTeX 会报 "Extra alignment tab"。"""
    body = _strip_comments(_tex())
    m = re.search(r"\\begin\{tabular\}\{([a-z]+)\}", body)
    assert m, "找不到 tabular 的列声明"
    ncol = len(m.group(1))
    rows = [ln for ln in body.splitlines()
            if ln.strip().endswith("\\\\") and "multicolumn" not in ln]
    assert rows, "表格没有数据行"
    for ln in rows:
        amps = ln.count("&")
        assert amps == ncol - 1, \
            f"列数不匹配：声明 {ncol} 列，该行 {amps + 1} 列 → {ln.strip()[:70]}"


def test_multicolumn_span_matches_column_count():
    """`\\multicolumn{n}` 的 n 必须等于列数，否则表格会串位。"""
    body = _strip_comments(_tex())
    m = re.search(r"\\begin\{tabular\}\{([a-z]+)\}", body)
    ncol = len(m.group(1))
    for mm in re.finditer(r"\\multicolumn\{(\d+)\}", body):
        assert int(mm.group(1)) == ncol, \
            f"\\multicolumn 跨了 {mm.group(1)} 列，但表是 {ncol} 列"


def test_checkmark_requires_amssymb():
    """`\\checkmark` 来自 amssymb。正文若不加载就会 Undefined control sequence。"""
    body = _tex()
    if "\\checkmark" in body:
        assert any("amssymb" in (ROOT / p).read_text(encoding="utf-8")
                   for p in ("paper.tex",) if (ROOT / p).is_file()), \
            "表里用了 \\checkmark，但仓库里没有加载 amssymb 的导言区"
    else:
        pytest.skip("本表没有用 \\checkmark")


def test_no_undefined_booktabs_commands_without_package():
    """`\\toprule` / `\\midrule` / `\\bottomrule` 需要 booktabs。"""
    body = _tex()
    if any(c in body for c in ("\\toprule", "\\midrule", "\\bottomrule")):
        assert any("booktabs" in (ROOT / p).read_text(encoding="utf-8")
                   for p in ("paper.tex",) if (ROOT / p).is_file()), \
            "表里用了 booktabs 的规则线，但没有加载 booktabs"


# ---------------------------------------------------------------------------
# 数字一致性：表里的数必须与产物一致（这是自动生成的全部意义）
# ---------------------------------------------------------------------------

def test_lambda_real_matches_artifact():
    """表里的 λ_real 必须逐点等于产物里的 tok_per_s。"""
    import json
    doc = json.loads((ROOT / "data/results/load_regime_a800.json").read_text("utf-8"))
    rows = {float(r["lam_target"]): float(r["tok_per_s"])
            for r in doc["rows"] if r.get("kind") == "load"}
    body = _strip_comments(_tex())
    for lam_t, lam_r in rows.items():
        pat = re.compile(rf"^{lam_t:.0f} & {lam_r:.2f} &", re.M)
        assert pat.search(body), f"表里找不到 λ_tgt={lam_t:.0f} 且 λ_real={lam_r:.2f} 的行"


def test_sigma_values_are_recomputed_not_hardcoded():
    """表里的 σ 必须能用 eval/sigma.py 从产物的 Δe 重新算出来。

    这条是**回归锚点**：如果哪天有人在生成脚本里改成硬编码，本测试仍会通过
    （值一样），但若产物更新而表没跟着变，它就会红。
    """
    import json
    from eval.sigma import BASE_SERVING, CONFIG_NATURAL, sigma as sigma_triplet
    doc = json.loads((ROOT / "data/results/load_regime_a800.json").read_text("utf-8"))
    body = _strip_comments(_tex())
    # ⚠️ 基线必须显式传**本会话**的 P_idle（产物里的 p_idle_W）。
    # 不传的话 sigma() 默认取 canonical 的 68.98（另一个 campaign 的值），于是表里的
    # `P_idle/λ` 一列与表注自相矛盾、σ 也差 0.016 pp（9.735% vs 产物的 9.719%）。
    # 这个 bug 由 tests/test_artifact_table_contract.py 的逐格比对抓出——当时 747 测试全绿。
    p_idle = float(doc["measurements"]["p_idle_W"])
    for r in doc["rows"]:
        if r.get("kind") != "load":
            continue
        t = sigma_triplet(config=CONFIG_NATURAL, baseline=BASE_SERVING,
                          lam_real=float(r["tok_per_s"]),
                          delta_e=float(r["delta_e_J_per_tok"]),
                          p_baseline=p_idle)
        token = f"{t.sigma * 100:.3f}"
        assert token in body, f"σ={token}%（λ_tgt={float(r['lam_target']):.0f}）不在表里"


def test_saturation_flags_match_artifact():
    """饱和标记必须与**产物**的判定一致（不是与三元组的启发式一致）。

    产物里 `sweep_load_regime.py` 判的是物理事实（`pending>0 or λ_real<0.9·λ_tgt`）；
    `SigmaTriplet` 的默认启发式是 `λ_real<0.98·λ_tgt`。两者在 **λ=1024** 上相反
    （999.82 是目标的 97.6%），所以生成器必须把产物值传进去，测试也必须对着产物查。
    """
    import json
    doc = json.loads((ROOT / "data/results/load_regime_a800.json").read_text("utf-8"))
    body = _strip_comments(_tex())
    for r in doc["rows"]:
        if r.get("kind") != "load":
            continue
        line = next((ln for ln in body.splitlines()
                     if ln.startswith(f"{float(r['lam_target']):.0f} & ")), None)
        assert line is not None
        has_mark = "\\checkmark" in line
        assert has_mark == bool(r.get("saturated")), \
            f"λ_tgt={float(r['lam_target']):.0f} 的饱和标记与产物不一致"


# ---------------------------------------------------------------------------
# §4 草稿的引用完整性
# ---------------------------------------------------------------------------

def test_draft_declares_generated():
    head = MD.read_text(encoding="utf-8")[:600]
    assert "自动生成" in head


def test_draft_carries_the_cross_config_argument():
    """§4.3 的跨配置论证是本节的核心——不能被删掉。"""
    body = MD.read_text(encoding="utf-8")
    assert "跨配置" in body
    assert "分母被撑大" in body, "缺少「分子变大是分母被撑大的假象」这一关键论证"
    assert "0.16" in body, "缺少截止期扫描的独立交叉验证"


def test_draft_states_the_triplet_rule():
    body = MD.read_text(encoding="utf-8")
    for token in ("能效配置", "空闲基线", "实际吞吐"):
        assert token in body, f"§4 草稿缺少三元组规则里的「{token}」"


def test_draft_numbers_match_artifact():
    """草稿里的吞吐上限必须等于产物里的 ceiling_tok_s（四舍五入到整数）。"""
    import json
    doc = json.loads((ROOT / "data/results/load_regime_a800.json").read_text("utf-8"))
    ceil = float(doc["measurements"]["ceiling_tok_s"])
    assert f"{ceil:.0f}" in MD.read_text(encoding="utf-8"), \
        f"草稿里找不到吞吐上限 {ceil:.0f}"
