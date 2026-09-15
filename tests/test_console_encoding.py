"""守卫「print 的字符串里有 GBK 编不出的字符，却没把 stdout 切到 UTF-8」。

存在理由（真机事故 ×5）
----------------------
本仓库在 Windows 上开发、在 Linux 容器里跑。脚本的汇总行里常带 `✓ ✗ ⚠️ ✅ ❗ ⇒ − Δ̄`
这类字符 —— 它们在远端 UTF-8 下没问题，在 Windows 默认的 GBK 控制台上会抛：

    UnicodeEncodeError: 'gbk' codec can't encode character '\\u21d2'

后果特别阴险：**脚本已经算完了，只在最后几行炸**，而那几行恰好是最该看的汇总。
这在本仓库犯过五次，每次都是逐个人工补：

  1. `remote/probe_gap_power.py --dry-run`（本地根本跑不起来）
  2. `scripts/remote_run.py`（**远端成功、本地报错**，且卡在输出末尾）
  3. `eval/uncertainty.py`（E4 的置信区间表打不出来）
  4. `eval/sigma_curve.py`（σ(λ) 的口径警告打不出来）
  5. `scripts/_tmp_enc.py`（连写这个守卫的量测脚本自己都踩了）

所以改成**静态规则 + 统一守卫**：凡是 print/write 的字符串里有 GBK 编不出的字符，
文件里就必须有一处 `reconfigure(encoding="utf-8")`。修法是机械的（见每个文件 main() 顶部
那段 `# --- 控制台编码守卫（Windows GBK）---`），规则也可以机械地查。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("remote", "eval", "scripts", "tests")


def _files() -> list[Path]:
    out = [p for d in SCAN_DIRS for p in sorted((ROOT / d).glob("*.py"))]
    out += sorted(ROOT.glob("*.py"))
    return [p for p in out if p.is_file()]


def _encodable_in_gbk(ch: str) -> bool:
    try:
        ch.encode("cp936")
        return True
    except UnicodeEncodeError:
        return False


def _printed_strings(tree: ast.Module):
    """`print(...)` / `....write(...)` 里出现的字符串字面量（含 f-string 的字面段）。"""
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        name = (f.id if isinstance(f, ast.Name)
                else f.attr if isinstance(f, ast.Attribute) else "")
        if name not in ("print", "write"):
            continue
        for sub in list(n.args) + [k.value for k in n.keywords]:
            for c in ast.walk(sub):
                if isinstance(c, ast.Constant) and isinstance(c.value, str):
                    yield c.value
                elif isinstance(c, ast.JoinedStr):
                    for v in c.values:
                        if isinstance(v, ast.Constant) and isinstance(v.value, str):
                            yield v.value


def gbk_unsafe_printed_chars(src: str) -> list[str]:
    """返回该源码 print/write 的字符串里，GBK 编不出的**去重字符**。"""
    tree = ast.parse(src)
    bad: set[str] = set()
    for s in _printed_strings(tree):
        bad |= {ch for ch in s if not _encodable_in_gbk(ch)}
    return sorted(bad)


def has_console_guard(src: str) -> bool:
    return ("reconfigure(encoding=\"utf-8\"" in src
            or "reconfigure(encoding='utf-8'" in src)


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.name)
def test_printed_text_is_gbk_safe_or_stdout_is_reconfigured(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    bad = gbk_unsafe_printed_chars(src)
    if not bad:
        return
    assert has_console_guard(src), (
        f"{path.relative_to(ROOT)} 会 print 出 GBK 编不出的字符 {''.join(bad)!r}，"
        f"但没把 stdout 切到 UTF-8 —— 在 Windows 控制台上会抛 UnicodeEncodeError，"
        f"而且**只在跑到汇总那几行时**炸。修法：在 main() 顶部调用 "
        f"sys.stdout.reconfigure(encoding=\"utf-8\", errors=\"replace\")（见 "
        f"remote/probe_gap_power.py 的『控制台编码守卫』那段）")


def test_scanner_is_not_vacuous() -> None:
    """规则必须真的扫到了东西，否则「全过」可能只是因为它什么都没查。"""
    with_unsafe = sum(1 for p in _files()
                      if gbk_unsafe_printed_chars(p.read_text(encoding="utf-8")))
    assert with_unsafe >= 8, (
        f"只扫到 {with_unsafe} 个文件含 GBK 不安全字符；"
        f"本仓库实测有二十来个，扫描器可能失效了")


def test_checker_catches_the_known_bug() -> None:
    """反向对照：当年那个让 `--dry-run` 跑不起来的写法必须被抓住。"""
    buggy = 'def main():\n    print("判据：(a) 尾巴 ⇒ 平线")\n'
    assert gbk_unsafe_printed_chars(buggy) == ["⇒"], "反向对照失效"
    assert not has_console_guard(buggy)
    fixed = ('import sys\ndef main():\n'
             '    sys.stdout.reconfigure(encoding="utf-8", errors="replace")\n'
             '    print("判据：(a) 尾巴 ⇒ 平线")\n')
    assert has_console_guard(fixed), "给修好的写法判了没守卫"


def test_docstrings_alone_do_not_require_a_guard() -> None:
    """只出现在 docstring 里的箭头不该触发规则——docstring 不会被 print。"""
    src = '"""说明：E/N = P_idle/λ + Δe ⇒ σ"""\n\ndef main():\n    print("ok")\n'
    assert gbk_unsafe_printed_chars(src) == []
