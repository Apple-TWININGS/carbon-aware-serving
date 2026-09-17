"""守卫「内容被编码事故写坏」——乱码是**合法 UTF-8**，解码不会报错。

存在理由（真事，2026-09-17）
---------------------------
一份备份说明用 Windows PowerShell 5.1 这样改过：

    (Get-Content -Raw 文件) -replace ... | Set-Content -Encoding UTF8 文件

`Get-Content -Raw` **没写 `-Encoding utf8`**（PS 5.1 默认按系统 ANSI/GBK 读），
于是 UTF-8 的中文被按 GBK 解释、再以 UTF-8 写回 —— 全篇变成「鈥?」「锛?」「銆?」。
文件长度变得差不多、**每一行都还是合法 UTF-8**、编辑器打开也不报错，
`p.read_bytes().decode("utf-8")` **完全通过**。

所以编码完整性有两条独立的检查，缺一不可：

1. **能解码**（有没有非法字节）——常规做法，抓不到本类事故；
2. **像不像人话**（有没有 UTF-8→GBK 的特征字）——本文件守的就是这一条。

仓库已有的 `tests/test_console_encoding.py` 守的是**控制台**打不出来；
本文件守的是**文件内容**被写坏。两者是同一个大坑的两个入口。

逃生口（`mojibake-ok`）
----------------------
本检查只看字符、不看语境，所以**文档里引用乱码例子**会被误判。
需要引用时，在那一行加注释标记 `mojibake-ok`，该行整行跳过：

    「—」被读成「鈥?」  <!-- mojibake-ok: 这是举例，不是损坏 -->

不设这个口子的话，下一个人只能删掉守卫才能写这段文档 —— 那守卫就白建了。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".csv", ".yml", ".yaml",
                 ".toml", ".sh", ".tex", ".bib", ".cfg", ".ini", ".gitignore"}

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}

#: UTF-8 被当成 GBK 读时高频出现的特征字（正常简体中文技术写作里几乎不会用到）。
#: 实测本仓库 286 个文本文件中这些字的出现次数为 0——所以命中的几乎必然是事故。
MOJIBAKE_CHARS = "鈥锛銆鐨鏄璁鍜浣鎴涔涓兘涓嶆槸鏂囦欢"

#: 本文件自己要写这些字（用于反向对照），跳过自查。
SELF = Path(__file__).resolve()

#: 逃生口：带此标记的行整行跳过（用于文档**引用**乱码例子，见模块 docstring）。
MOJIBAKE_OK = "mojibake-ok"


def iter_text_files() -> list[Path]:
    out = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.resolve() == SELF:
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in TEXT_SUFFIXES or p.name == ".gitignore":
            out.append(p)
    return sorted(out)


def mojibake_hits(text: str) -> list[str]:
    """返回文本里出现过的乱码特征字（去重、保序）。

    ⚠️ 带 `mojibake-ok` 标记的行整行跳过——那是**文档在引用乱码例子**，不是损坏。
    """
    scannable = "\n".join(ln for ln in text.splitlines() if MOJIBAKE_OK not in ln)
    return sorted({c for c in scannable if c in MOJIBAKE_CHARS})


def test_no_tracked_text_file_contains_gbk_mojibake() -> None:
    """全仓库文本不得出现 UTF-8→GBK 乱码特征字。

    这条能抓到「改文件时用错了编码」这类事故——而「能否 utf-8 解码」抓不到它。
    """
    files = iter_text_files()
    assert len(files) > 100, f"只扫到 {len(files)} 个文本文件，扫描逻辑可能失效"

    bad = []
    for p in files:
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            bad.append(f"{p.relative_to(ROOT)} 不是合法 UTF-8（另一种损坏）")
            continue
        hits = mojibake_hits(text)
        if hits:
            bad.append(f"{p.relative_to(ROOT)} 含乱码特征字 {''.join(hits)}")
    assert not bad, (
        "文件内容像被编码事故写坏了（乱码是合法 UTF-8，所以解码检查放行）：\n  "
        + "\n  ".join(bad)
        + "\n修法：用 Python 读写，或在 PowerShell 里每次显式 -Encoding utf8。")


def test_the_checker_actually_catches_mojibake() -> None:
    """反向对照：一段**必然**是乱码的文本必须被查出来。

    否则「全部通过」可能只是检查器什么都没查（本仓库栽过这种假守卫）。
    样本用 \\u 转义拼出来，这样本文件自身不含特征字、不会被上面那条误伤。
    """
    sample = "".join(chr(c) for c in (0x9225, 0x950B, 0x9286))   # 鈥锛銆
    assert mojibake_hits(sample), "乱码检查器失效：连构造出来的乱码都判成正常"


def test_valid_utf8_decoding_alone_would_not_catch_it() -> None:
    """把「为什么需要这条守卫」钉在测试里：乱码样本本身是**合法 UTF-8**。"""
    sample = "".join(chr(c) for c in (0x9225, 0x950B, 0x9286)).encode("utf-8")
    assert sample.decode("utf-8")           # 解码不报错 —— 所以解码检查放行
    assert mojibake_hits(sample.decode("utf-8")), "但它显然是坏的"


def test_escape_hatch_lets_a_document_quote_mojibake() -> None:
    """逃生口必须真的管用，否则文档没法引用乱码例子，只能删守卫。"""
    bad = "".join(chr(c) for c in (0x9225, 0x950B))
    assert mojibake_hits(bad), "前提：这段确实会被判为乱码"
    assert not mojibake_hits(f"{bad}  <!-- {MOJIBAKE_OK}: 这是举例 -->"), \
        "带逃生标记的行应当整行跳过"

