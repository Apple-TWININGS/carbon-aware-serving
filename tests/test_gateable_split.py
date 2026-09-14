"""待机/活跃切分阈值（`GATEABLE_SPLIT_W`）的登记与守卫。

这条线切的是什么
----------------
不是「多少瓦算空闲」，而是**「进程还在不在」**。因为回地板只能靠进程退出
（`canonical.CONTEXT_RESIDUAL_W`：持 CUDA 上下文残留 20.98 W，进程内无法回收），
所以「可门控」与「进程已退出」是同一件事。实测的两簇功率分得很开：

    无上下文（进程已退出）   45.09 / 45.67 W   ← 可门控
    仅建上下文（进程还活着） 65.62 W           ← 不可门控

阈值只需落在这对簇之间。

为什么值得单独守
----------------
1. 它此前在 `remote/serve_closed_loop.py` 里以**裸字面量 60.0 出现两次**
   （一次判待机电能、一次判活跃碳）。两处必须永远相等，否则待能与活跃碳的切分
   不一致，账目会静默错掉——而两处都写 60.0 时，改一处漏一处不会有任何提示。
2. 它没登记在 canonical、没有来源、没有守卫。
3. 区间之外会静默失效：高于 65.62 时 L2 sleeper 的 66.1 W 待机会被判成「活跃」，
   待机能耗凭空消失。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

REMOTE = ROOT / "remote/serve_closed_loop.py"
RES = ROOT / "data/results"

# 参与 p_mid 切分的比较式。裸字面量在这里出现即为回归。
COMPARISON_PAT = re.compile(r"p_mid\s*(?:<=|>=|<|>)\s*([^\s:,)]+)")


def test_split_sits_inside_measured_band() -> None:
    """阈值必须严格落在「地板」与「进程还活着的最低功率」之间。

    出界即失效：
      · ≤ 45.67 → 进程退出后的地板也被算成「活跃」
      · ≥ 65.62 → L2 sleeper 的 66.1 W 待机被算成「活跃」，待机能耗凭空消失
    """
    lo, hi = C.GATEABLE_SPLIT_BAND_W
    assert lo < hi, f"band 顺序反了：{C.GATEABLE_SPLIT_BAND_W}"
    assert lo < C.GATEABLE_SPLIT_W < hi, (
        f"GATEABLE_SPLIT_W={C.GATEABLE_SPLIT_W} 不在实测两簇之间 {C.GATEABLE_SPLIT_BAND_W}"
    )
    # band 的下沿应就是进程退出后的地板，上沿就是「仅建上下文」。
    assert lo == pytest.approx(C.CONTEXT_FLOOR_W), "band 下沿应等于进程退出后的地板"
    assert hi == pytest.approx(C.CONTEXT_ONLY_W), (
        "band 上沿应是「仅建上下文」的实测功率——即进程还活着时的**最低**功率。"
        "⚠️ 不要用 floor_W + CONTEXT_RESIDUAL_W 反推（那是 66.65，把不同基线与"
        "不同阶段混在了一起）"
    )
    assert hi < C.POWER_STATES_W["floor_W"] + C.CONTEXT_RESIDUAL_W, (
        "上沿必须低于「穷尽进程内手段」的残留功率，否则会把不可回收的那部分也算进来"
    )


def test_split_leaves_gateable_standby_above_sleeper() -> None:
    """L2 sleeper 的待机功率必须**高于**阈值——在那条线上它算「活跃」。

    这不是 bug，而是口径使然：sleeper 的待机不可门控，本就不该计入可搬移份额。
    但如果有人把阈值调到 66.1 W 以上，它就会反过来被当成「可门控待机」，
    而那正是 σ 框架要否定的东西。这条测试把那个方向钉死。
    """
    sleeper = C.WAKE_TIERS["L2_sleeper"]["standby_W"]
    assert sleeper > C.GATEABLE_SPLIT_W, (
        f"L2 sleeper 待机 {sleeper} W 已不高于阈值 {C.GATEABLE_SPLIT_W}——"
        f"语义反了：sleeper 的待机不可门控，必须落在「活跃」一侧"
    )


def test_remote_constant_matches_canonical() -> None:
    """远端脚本无法 import 本地 canonical，只能写常量——因此必须守卫。"""
    assert REMOTE.is_file(), f"找不到 {REMOTE}"
    src = REMOTE.read_text(encoding="utf-8")
    m = re.search(r"^\s*GATEABLE_SPLIT_W\s*=\s*([\d.]+)", src, re.MULTILINE)
    assert m, "remote/serve_closed_loop.py 里没有 GATEABLE_SPLIT_W 定义"
    assert float(m.group(1)) == pytest.approx(C.GATEABLE_SPLIT_W), (
        f"远端 {m.group(1)} != canonical {C.GATEABLE_SPLIT_W}"
    )


def test_no_bare_literal_in_split_comparisons() -> None:
    """**回归守卫**：所有 p_mid 切分都必须引用常量，不许再写裸字面量。

    此前有两处 `60.0`。若有人改回字面量（哪怕是同一个数），这条会红——
    因为下一个改动者改一处漏一处的风险正是我们要消除的。
    """
    src = REMOTE.read_text(encoding="utf-8")
    found = COMPARISON_PAT.findall(src)
    assert len(found) == 2, (
        f"预期 2 处 p_mid 切分（待机电能 + 活跃碳），实际 {len(found)} 处：{found}"
    )
    for tok in found:
        assert not re.match(r"^[\d.]", tok), f"p_mid 比较里出现裸字面量：{tok!r}"
        assert tok == "GATEABLE_SPLIT_W", f"p_mid 比较引用了意料之外的符号：{tok!r}"


@pytest.mark.parametrize("name", sorted(p.name for p in RES.glob("long_*.json")
                                        if "buggy" not in p.name))
def test_artifact_split_is_exhaustive(name: str) -> None:
    """产物里的待机/活跃切分必须是**穷尽**的：两块相加等于总量。"""
    d = json.loads((RES / name).read_text(encoding="utf-8"))
    m = d["measured"]
    assert m["E_idle_J"] + m["E_active_J"] == pytest.approx(m["E_total_J"], rel=1e-9), (
        f"{name}: E_idle + E_active != E_total（切分有漏）"
    )
    assert m["E_idle_J"] > 0, f"{name}: 待机电能为 0，说明阈值把所有样本都判成了活跃"
    assert m["E_active_J"] > 0, f"{name}: 活跃电能为 0，说明阈值判反了"
