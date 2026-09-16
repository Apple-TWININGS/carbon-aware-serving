"""pytest 入口：守护自动生成的 §5/§6 表与草稿。

与 `test_generated_paper_artifacts.py` 同一思路：生成的 .tex 没人审，
所以把「编译会报错」与「数字与产物不一致」两类问题做成静态检查。

本机没有 LaTeX 工具链（pdflatex/xelatex/tectonic 都不存在），无法真编译。
"""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

R = ROOT / "data/results"
T_CAP = ROOT / "paper_hotcarbon/table2_capacity.tex"
T_THR = ROOT / "paper_hotcarbon/table3b_thermal.tex"
MD = ROOT / "CASB_S5_S6_draft.md"

TABLES = [("table2_capacity", T_CAP, "consolidation_a800.json"),
          ("table3b_thermal", T_THR, "thermal_bias.json")]


def _strip_comments(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in text.splitlines())


def _body(p: Path) -> str:
    return _strip_comments(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 存在性与自述
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,tex,src", TABLES)
def test_table_exists(name, tex, src):
    assert tex.is_file(), f"{tex.name} 不存在——跑 python scripts/gen_s5_s6_draft.py"


@pytest.mark.parametrize("name,tex,src", TABLES)
def test_table_declares_generated_and_source(name, tex, src):
    head = tex.read_text(encoding="utf-8").splitlines()[:3]
    assert any("自动生成" in ln or "不要手改" in ln for ln in head), \
        f"{tex.name} 头部缺少「自动生成」提示"
    assert any(src in ln for ln in head), \
        f"{tex.name} 头部未写明数据来源 {src}"


def test_draft_exists_and_declares_generated():
    assert MD.is_file()
    assert "自动生成" in MD.read_text(encoding="utf-8")[:600]


# ---------------------------------------------------------------------------
# LaTeX 结构合法性（与 §4 的表同一套检查）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,tex,src", TABLES)
def test_environments_balanced(name, tex, src):
    b = _body(tex)
    for env in ("table", "tabular"):
        assert b.count(f"\\begin{{{env}}}") == b.count(f"\\end{{{env}}}"), \
            f"{tex.name}: {env} 环境不配对"


@pytest.mark.parametrize("name,tex,src", TABLES)
def test_braces_balanced(name, tex, src):
    depth = 0
    for ch in _body(tex):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        assert depth >= 0, f"{tex.name}: 多余的 }}"
    assert depth == 0, f"{tex.name}: 花括号不配平（差 {depth}）"


@pytest.mark.parametrize("name,tex,src", TABLES)
def test_no_stray_line_continuations(name, tex, src):
    """Python 字符串续行残留：反斜杠 + 换行 + 空行（合法 .tex 不会这样排）。"""
    bad = re.findall(r"\\(?:\r?\n)[ \t]*(?:\r?\n)", _body(tex))
    assert not bad, f"{tex.name}: 发现 {len(bad)} 处孤立续行残留"


@pytest.mark.parametrize("name,tex,src", TABLES)
def test_column_count_matches_declaration(name, tex, src):
    b = _body(tex)
    m = re.search(r"\\begin\{tabular\}\{([a-z]+)\}", b)
    assert m, f"{tex.name}: 找不到列声明"
    ncol = len(m.group(1))
    rows = [ln for ln in b.splitlines()
            if ln.strip().endswith("\\\\") and "multicolumn" not in ln]
    assert rows, f"{tex.name}: 没有数据行"
    for ln in rows:
        assert ln.count("&") == ncol - 1, \
            f"{tex.name}: 列数不匹配（声明 {ncol}）→ {ln.strip()[:60]}"


@pytest.mark.parametrize("name,tex,src", TABLES)
def test_multicolumn_span_matches(name, tex, src):
    b = _body(tex)
    m = re.search(r"\\begin\{tabular\}\{([a-z]+)\}", b)
    ncol = len(m.group(1))
    for mm in re.finditer(r"\\multicolumn\{(\d+)\}", b):
        assert int(mm.group(1)) == ncol, f"{tex.name}: multicolumn 跨度不等于 {ncol}"


@pytest.mark.parametrize("name,tex,src", TABLES)
def test_booktabs_declared_in_preamble(name, tex, src):
    b = _body(tex)
    if any(c in b for c in ("\\toprule", "\\midrule", "\\bottomrule")):
        assert "booktabs" in (ROOT / "paper.tex").read_text(encoding="utf-8"), \
            f"{tex.name}: 用了 booktabs 但导言区没加载"


@pytest.mark.parametrize("name,tex,src", TABLES)
def test_textdegree_available(name, tex, src):
    """`\\textdegree` 来自 textcomp，LaTeX 现代发行版已默认包含；这里只确认用法正确。"""
    b = _body(tex)
    if "\\textdegree" in b:
        assert "$" in b, f"{tex.name}: \\textdegree 必须用在数学模式里"


# ---------------------------------------------------------------------------
# 数字与产物一致（自动生成的全部意义）
# ---------------------------------------------------------------------------

def test_consolidation_numbers_match_artifact():
    """共驻表的每行必须逐字段等于产物。"""
    doc = json.loads((R / "consolidation_a800.json").read_text("utf-8"))
    idle = {r["K"]: r for r in doc["rows"] if r["kind"] == "idle"}
    body = _body(T_CAP)
    base = idle[min(idle)]["power_W"]
    for K in sorted(idle):
        p = idle[K]["power_W"]
        saving = (1.0 - (p / K) / base) * 100.0
        token = (f"{K} & {p:.2f} & {p / K:.2f} & {saving:.1f} & "
                 f"{idle[K]['mem_MiB']:.0f}")
        assert token in body, f"共驻表缺行或数不符：{token}"


def test_consolidation_idle_growth_matches():
    doc = json.loads((R / "consolidation_a800.json").read_text("utf-8"))
    idle = {r["K"]: r["power_W"] for r in doc["rows"] if r["kind"] == "idle"}
    growth = (idle[max(idle)] / idle[min(idle)] - 1.0) * 100.0
    assert f"{growth:.1f}" in _body(T_CAP)


def test_thermal_numbers_match_artifact():
    """热偏差表：温度 / 阈值以下功率 / **两种偏差**逐臂核对。

    ⚠️ 表里有**两列不同的偏差**（这是修正过的）：
      · 第 4 列 raw offset (W)  = `p_sub_excess_W`（阈值以下的原始功率偏移）
      · 第 5 列 ledger error (%) = `model_err`（E/N 的模型值相对实测的误差）
    此前只有一列却写成「offset vs session-start P_idle」，于是表里印的 +0.66/+9.56
    **其实是模型误差**，而真实偏移是 +0.84 W / +7.98 W —— 表头与数值不是同一个量。
    由 `tests/test_artifact_table_contract.py` 的逐格比对抓出。
    """
    doc = json.loads((R / "thermal_bias.json").read_text("utf-8"))
    body = _body(T_THR)
    for label in ("cold", "hot"):
        a = doc["arms"][label]
        temp = a["temp_C_median"]
        below = a["p_sub_mean_W"]
        excess = a["p_sub_excess_W"]
        off = a["model_err"] * 100.0
        token = f"{label} & {temp:.0f} & {below:.2f} & {excess:+.2f} & {off:+.2f}"
        assert token in body, f"热偏差表缺行或数不符：{token}"


def test_thermal_table_is_not_all_na():
    """回归：第一版生成时字段名猜错，整张表打出了 n/a 却仍然『成功』。

    自动生成的风险就在这里——**生成器不报错不等于产出有用**。
    """
    body = _body(T_THR)
    data_rows = [ln for ln in body.splitlines()
                 if ln.strip().endswith("\\\\") and "multicolumn" not in ln]
    assert data_rows, "热偏差表没有数据行"
    na = sum(1 for ln in data_rows if "n/a" in ln)
    assert na == 0, f"热偏差表有 {na} 行是 n/a——字段名很可能又错了"


# ---------------------------------------------------------------------------
# 草稿的论证完整性
# ---------------------------------------------------------------------------

def test_draft_keeps_capacity_arguments():
    body = MD.read_text(encoding="utf-8")
    assert "占空比" in body and "假旋钮" in body
    assert "共驻" in body and "不提高吞吐" in body, "缺少共驻的反面论证"
    assert "20.98" in body, "缺少进程内残留这条关键实测"


def test_draft_keeps_gate_upper_bound_caveat():
    """33.7% 的口径自加上界是全文最诚实的一段，不能被删。"""
    body = MD.read_text(encoding="utf-8")
    assert "上界" in body and "主机" in body
    assert "21%" in body or "16%" in body, "缺少主机功耗敏感度"


def test_draft_keeps_insensitivity_argument():
    """§6.4「主结论对分母误差不敏感」是把缺陷变优势的关键段。"""
    body = MD.read_text(encoding="utf-8")
    assert "不敏感" in body
    assert "100 倍" in body


def test_draft_flags_the_gate_percentage_provenance():
    """门控百分比必须写明来源、地板电平、以及会话间漂移的尺度。

    这里踩过两次：
      · 脚本初版用**退出前**地板 45.09 W，而 canonical 用**退出后** 45.67 W
        —— 地板有两个电平；
      · 用共驻会话自测的 $P_{\\rm idle}=66.79$ 得 31.62%，用 canonical 的 68.98 得
        33.79% —— **会话间 idle 漂移 2.17 个百分点**。
    两者都不是矛盾，但引用必须写明出处，否则又是「同一个量两个数」。
    """
    body = MD.read_text(encoding="utf-8")
    assert "口径注" in body, "缺少门控百分比的口径注"
    assert "退出后" in body and "45.67" in body, "缺少地板电平（退出后 45.67 W）"
    assert "31.62" in body, "缺少同会话口径的对照值"
    assert "会话间 idle 漂移" in body, "缺少漂移尺度的说明"
    assert "单一事实来源" in body, "缺少 P_idle 统一来源的待办"
