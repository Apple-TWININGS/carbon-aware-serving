"""生成表与产物之间的**数值**契约 —— 不只查 LaTeX 结构，还查数字对不对得上。

守的是什么
----------
`paper_hotcarbon/*.tex` 与 `CASB_S*_draft.md` 由 `scripts/gen_*.py` 从
`data/results/*.json` 自动生成。生成的好处是表格永远与产物同步；**代价是生成的
文件没人读**（`tests/test_generated_paper_artifacts.py` 自己就写明只查结构合法性），
于是一旦生成逻辑写错——多余的行、列数不匹配、**或干脆取错了字段**——
错误会安静地躺在文件里，直到有人把它并进正文。

本文件补上那一层：**从产物重算逐格比对**。这类漂移真实发生过：
生成表最初自己发明了一套 `λ_real < 0.98·λ_tgt` 的饱和判据，而 E1 产物用的是
`pending>0 or λ_real < 0.9·λ_tgt`，两者在 λ=1024 上结论相反 —— 同一行在表里标 ✓、
在产物里不标，而当时的测试全绿。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "data/results"
PAPER_TEX = ROOT / "paper_hotcarbon"


def _j(name: str) -> dict | None:
    p = RESULTS / name
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8-sig"))


def _require(path: Path, why: str) -> str:
    if not path.is_file():
        pytest.skip(f"{path.relative_to(ROOT)} 不存在——{why}")
    return path.read_text(encoding="utf-8")


def _data_lines(tex: str) -> list[list[str]]:
    """所有以 `\\\\` 结尾、含 `&`、且不是排版命令的行（含表头）。"""
    out = []
    for ln in tex.splitlines():
        s = ln.strip()
        if not s or s.startswith("\\") or "&" not in s or not s.endswith("\\\\"):
            continue
        out.append([c.strip() for c in s[:-2].split("&")])
    return out


def _tex_rows(tex: str) -> list[list[str]]:
    """**数值首格**的数据行（table1 / table2）。表头与单位行会因此被排除。"""
    out = []
    for cells in _data_lines(tex):
        if re.match(r"^-?\d", cells[0]):
            out.append(cells)
    return out


def _tex_rows_labeled(tex: str) -> list[list[str]]:
    """**标签首格**的数据行（table3b 的 `cold & 38 & …`）。

    排除表头：表头格里含 LaTeX 命令（`$…$` / `\\textdegree` 之类），数据格是纯文本。
    """
    out = []
    for cells in _data_lines(tex):
        if any(("$" in c or "\\" in c) for c in cells):
            continue
        if cells[0].lower() == "arm":
            continue
        out.append(cells)
    return out


# ---------------------------------------------------------------------------
# 一、table1_sigma.tex ←→ load_regime_a800.json
# ---------------------------------------------------------------------------

def test_sigma_table_matches_the_artifact_cell_by_cell() -> None:
    doc = _j("load_regime_a800.json")
    if doc is None:
        pytest.skip("load_regime_a800.json 不在本机")
    tex = _require(PAPER_TEX / "table1_sigma.tex", "跑 scripts/gen_s4_draft.py")
    rows = _tex_rows(tex)
    art = [r for r in doc["rows"] if r.get("kind") == "load"]
    art.sort(key=lambda r: float(r["lam_target"]))
    assert len(rows) == len(art), \
        f"表里 {len(rows)} 行、产物里 {len(art)} 个负载点——行数就对不上"

    p_idle = float(doc["measurements"]["p_idle_W"])
    for r, a in zip(rows, art):
        lam_t = float(a["lam_target"])
        lam_r = float(a["tok_per_s"])
        de = float(a["delta_e_J_per_tok"])
        assert float(r[0]) == lam_t, f"λ 目标对不上：{r[0]} vs {lam_t}"
        assert abs(float(r[1]) - lam_r) < 5e-3, f"λ_real 对不上（λ={lam_t}）"
        assert abs(float(r[3]) - p_idle / lam_r) < 1e-4, \
            f"P_idle/λ 对不上（λ={lam_t}）：表 {r[3]} vs 算 {p_idle / lam_r}"
        assert abs(float(r[4]) - de) < 1e-5, f"Δe 对不上（λ={lam_t}）"
        assert abs(float(r[5]) - float(a["E_per_tok_measured"])) < 1e-5, \
            f"E/N 对不上（λ={lam_t}）"
        want_sigma = de / (p_idle / lam_r + de) * 100
        assert abs(float(r[6]) - want_sigma) < 5e-3, \
            f"σ 对不上（λ={lam_t}）：表 {r[6]} vs 算 {want_sigma:.3f}"


def test_sigma_table_saturation_flags_come_from_the_artifact() -> None:
    """⭐ 回归守卫：饱和标记**只能**来自产物，不许生成器另发明一套判据。

    当年这里就是错的：生成器自带 `λ_real < 0.98·λ_tgt`，而 E1 产物用
    `pending>0 or λ_real < 0.9·λ_tgt`；两者在 **λ=1024** 上相反
    （999.82 是目标的 97.6%），于是同一行在表里标 ✓、在产物里不标。
    """
    doc = _j("load_regime_a800.json")
    if doc is None:
        pytest.skip("load_regime_a800.json 不在本机")
    tex = _require(PAPER_TEX / "table1_sigma.tex", "跑 scripts/gen_s4_draft.py")
    rows = _tex_rows(tex)
    art = [r for r in doc["rows"] if r.get("kind") == "load"]
    art.sort(key=lambda r: float(r["lam_target"]))
    for r, a in zip(rows, art):
        marked = "checkmark" in r[-1]
        assert marked == bool(a.get("saturated")), (
            f"λ={a['lam_target']} 的饱和标记与产物不一致："
            f"表里 {'标了' if marked else '没标'}，产物说 {a.get('saturated')}")
    # 反向对照：产物里确实**有**饱和点也有非饱和点，否则这条测试是空转
    flags = {bool(a.get("saturated")) for a in art}
    assert flags == {True, False}, "产物里的饱和标记全是同一个值，测试失去分辨力"


# ---------------------------------------------------------------------------
# 二、table2_capacity.tex ←→ consolidation_a800.json
# ---------------------------------------------------------------------------

def test_consolidation_table_matches_the_artifact() -> None:
    cons = _j("consolidation_a800.json")
    if cons is None:
        pytest.skip("consolidation_a800.json 不在本机")
    tex = _require(PAPER_TEX / "table2_capacity.tex", "跑 scripts/gen_s5_s6_draft.py")
    rows = _tex_rows(tex)
    by_k = {int(r["K"]): r for r in cons["rows"] if r.get("kind") == "idle"}
    assert by_k, f"consolidation 产物里没有 kind=idle 的行：{cons['rows'][:1]}"
    assert len(rows) == len(by_k), f"表 {len(rows)} 行、产物 {len(by_k)} 个 K"
    base = float(by_k[1]["power_W"])
    for r in rows:
        k = int(float(r[0]))
        a = by_k[k]
        assert abs(float(r[1]) - float(a["power_W"])) < 5e-3, f"K={k} 空闲功率对不上"
        assert abs(float(r[2]) - float(a["power_W"]) / k) < 5e-3, f"K={k} 每租户空闲对不上"
        want = (1.0 - (float(a["power_W"]) / k) / base) * 100.0
        assert abs(float(r[3]) - want) < 0.05, \
            f"K={k} 的空闲项降幅对不上：表 {r[3]} vs 算 {want:.1f}"
        assert abs(float(r[4]) - float(a["mem_MiB"])) < 1.0, f"K={k} 显存对不上"


def test_consolidation_table_keeps_the_basis_note() -> None:
    """⭐ 口径注必须留着：这一列是**纯空闲功率比**，论文头条 73.5% 是 J/token 口径。

    两个数都对，但同名不同底（差 ≈0.2 pp）。删掉这句注，读者就会把 73.7% 当成
    论文的那个 73.5% —— 正是本仓库在 σ 上栽过的「一个标签两套口径」。
    """
    tex = _require(PAPER_TEX / "table2_capacity.tex", "跑 scripts/gen_s5_s6_draft.py")
    assert "Basis:" in tex and "idle-power" in tex and "J/token" in tex, \
        "table2 缺了口径注，73.7% 会被当成论文的 73.5%"
    md = _require(ROOT / "CASB_S5_S6_draft.md", "跑 scripts/gen_s5_s6_draft.py")
    assert "口径注" in md and "J/token 口径" in md, "Markdown 草稿里也必须有这条口径注"


# ---------------------------------------------------------------------------
# 三、table3b_thermal.tex ←→ thermal_bias.json
# ---------------------------------------------------------------------------

def test_thermal_table_matches_the_artifact() -> None:
    doc = _j("thermal_bias.json")
    if doc is None:
        pytest.skip("thermal_bias.json 不在本机")
    tex = _require(PAPER_TEX / "table3b_thermal.tex", "跑 scripts/gen_s5_s6_draft.py")
    rows = _tex_rows_labeled(tex)
    arms = doc.get("arms", {})
    assert arms, f"thermal 产物里没有 arms：{sorted(doc)[:8]}"
    assert len(rows) == len(arms), f"表 {len(rows)} 行、产物 {len(arms)} 条臂"
    for r in rows:
        tag = r[0].strip().lower()
        a = arms[tag]
        assert abs(float(r[1]) - float(a["temp_C_median"])) < 0.5, f"{tag} 温度对不上"
        assert abs(float(r[2]) - float(a["p_sub_mean_W"])) < 5e-3, \
            f"{tag} 阈值以下功率对不上"
        # 第 4 列 = 阈值以下的**原始偏移**（W）—— 与第 5 列的模型误差**不是同一个量**
        assert abs(float(r[3]) - float(a["p_sub_excess_W"])) < 5e-3, \
            f"{tag} 的原始偏移（W）与产物对不上：表 {r[3]} vs 产物 {a['p_sub_excess_W']}"
        # 第 5 列 = **模型误差**（model_err = E_meas/E_model − 1）
        assert abs(float(r[4]) - float(a["model_err"]) * 100.0) < 0.05, \
            f"{tag} 的模型误差与产物对不上：表 {r[4]} vs 产物 {a['model_err'] * 100:+.2f}"


def test_thermal_table_cites_the_artifact_it_came_from() -> None:
    """表必须写明数据来源，否则读者无从回溯（本仓库的老毛病之一）。"""
    tex = _require(PAPER_TEX / "table3b_thermal.tex", "跑 scripts/gen_s5_s6_draft.py")
    head = "\n".join(tex.splitlines()[:3])
    assert "thermal_bias.json" in head, "表头没有写数据来源"


# ---------------------------------------------------------------------------
# 四、σ 的三个实现必须对同一输入给同一结果
# ---------------------------------------------------------------------------

def test_the_three_sigma_implementations_agree() -> None:
    """σ 在本仓库有三处实现（sigma.py / sigma_curve.py / shiftability.py 派生）。

    公式相同不代表**实现**相同：口径（基线、分母）一旦有一处走样，
    同一个 λ 上报出的 σ 就能差几倍。所以对同一组输入逐点比对。
    """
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
    """⭐ 显式传入的饱和标记必须**压过**启发式（λ=1024 那个反例）。

    否则生成器就算把产物值传进来了也没用：启发式会把它覆盖回去。
    """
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
