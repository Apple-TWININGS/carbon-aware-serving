"""守卫「图里的标签用了该字体没有字形的字符」——渲染出来是个豆腐块 □。

存在理由（看出来的，不是查出来的）
----------------------------------
`figures/fig3_sigma_curve.png` 上，棕线注释的第二行开头是一个**空方框**：

    低负载下服务自然只凑到 batch≈1
    □ 实测散点在这里跨过 50%

那个 `⇒` 在控制台里打得出来（编码已修，见 `tests/test_console_encoding.py`），
但这个中文字体里**没有它的字形** —— 于是 matplotlib 悄悄画成一个方框，**不报任何错**。

⇒ **「控制台能打」与「图里能画」是两个独立的坑**：
   · 控制台：`'⇒'.encode('gbk')` 失败 ⇒ UnicodeEncodeError，会炸，容易发现；
   · 图：字体里没字形 ⇒ 静默豆腐块，不炸，只能靠字形覆盖表查。

修法：出图前把每个标签过一遍 `FT2Font.get_char_index`，缺字就**响亮告警**
（`check_labels_render`），标签本身换成字体里有的字符。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_sigma_curve():
    """按路径加载 eval/sigma_curve.py（它不是包，不能 import eval.sigma_curve）。"""
    spec = importlib.util.spec_from_file_location(
        "sigma_curve_under_test", ROOT / "eval/sigma_curve.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _font_path(mod) -> str | None:
    """解析出 `_cjk_font()` 那个族名对应的**文件路径**（字形表要路径，不是族名）。"""
    name = mod._cjk_font()
    if not name:
        return None
    try:
        from matplotlib import font_manager
        return font_manager.findfont(font_manager.FontProperties(family=name),
                                     fallback_to_default=False)
    except Exception:
        return None


@pytest.fixture(scope="module")
def sigma():
    return _load_sigma_curve()


def test_sigma_curve_labels_render_in_the_cjk_font(sigma) -> None:
    """fig.3 的每个标签都必须能在实际使用的字体里画出字形。"""
    path = _font_path(sigma)
    if not path:
        pytest.skip("本机找不到中文字体（图会自动退回英文标签）")
    bad = []
    for zh in (True, False):
        for key, text in sigma._labels(zh).items():
            miss = sigma.missing_glyphs(text, path)
            if miss:
                bad.append((zh, key, "".join(miss)))
    assert not bad, (
        f"这些标签里有字体没有字形的字符，会渲染成豆腐块 □：{bad}\n"
        f"（这类问题**不会报错**，只能靠字形覆盖表查出来——"
        f"2026-10 的 fig.3 上就出现过一次：`⇒` 变成了方框）")


def test_glyph_checker_catches_a_missing_glyph(sigma) -> None:
    """反向对照：一个**必然**没有字形的字符必须被查出来。

    用 Unicode 私用区（U+F0000）——没有任何字体会给它字形。
    否则「全部通过」可能只是因为检查器什么都没查。
    """
    path = _font_path(sigma)
    if not path:
        pytest.skip("本机没有可用字体文件")
    private_use = "\U000f0000"
    assert sigma.missing_glyphs(private_use, path) == [private_use], \
        "字形检查器失效：连私用区字符都判成有字形"


def test_glyph_checker_actually_saw_the_observed_tofu(sigma) -> None:
    """当年那个豆腐块（`⇒`）在这台机器上必须被查出来。

    若某个字体确实有 `⇒`，本测试如实跳过——不把「这台机器的字体」当成普遍事实。
    """
    path = _font_path(sigma)
    if not path:
        pytest.skip("本机没有可用字体文件")
    miss = sigma.missing_glyphs("⇒", path)
    if not miss:
        pytest.skip("本机字体有 ⇒ 的字形；fig.3 上那个方框来自别的环境")
    assert miss == ["⇒"]


def test_font_path_resolution_is_not_the_family_name(sigma) -> None:
    """回归守卫：`_cjk_font()` 返回族名，字形表要文件路径。

    第一版直接把族名丢给 `FT2Font` ⇒ `FileNotFoundError` ⇒ 被 try/except 吞掉 ⇒
    **检查静默失效**。所以这里断言两者不同、且路径真的存在。
    """
    name = sigma._cjk_font()
    if not name:
        pytest.skip("本机没有中文字体")
    path = _font_path(sigma)
    if not path:
        pytest.skip("族名解析不到文件")
    assert Path(path).is_file(), f"{path} 不是文件"
    assert Path(path).name != name, (
        "解析出来的应当是字体**文件**，不是族名——否则字形检查会静默失效")
