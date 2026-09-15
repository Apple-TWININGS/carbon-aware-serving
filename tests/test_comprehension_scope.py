"""守卫：推导式不得引用"外层 for 循环泄漏出来的变量"。

存在理由（真机事故，第五次同类）
--------------------------------
`remote/probe_sampling_rate.py` 里算采样间隔时写成

    for (ta, pa), (tb, pb) in zip(win, win[1:]):
        e += 0.5 * (pa + pb) * (tb - ta)
    dt = [tb - ta for (_ta, _pa), (tb, _pb) in zip(win, win[1:])]
                        ^^^ 解包成了 _ta
         ^^^^^^^^^^ 但这里用的是 ta —— 它是**上面那个 for 循环泄漏出来的残余值**

Python 的循环变量会泄漏到函数作用域，于是这个推导式在算
`tb − (上一个循环结束时的 ta)`，把"实测采样间隔"报成 **−30 s** 这种负数。
负数本身自证有错（这就是为什么该字段值得打印），但**应当由机器先抓出来**。

规则（收窄版，避免误报）
------------------------
第一版规则写成"推导式引用了任何由外层 for 绑定的名字"——结果 57 个文件里 25 个误报：
参数名与循环变量重名、以及"循环里赋值、推导式里使用"都是完全正常的写法。

真正有判别力的特征是**下划线孪生名**：
推导式的目标里绑定了 `_ta`，而表达式里读的是 `ta` ——
这必然是"改名只改了一半"，也就是本事故的形态。
（`tb` 被读且 `tb` 在目标里 → 正常，不报。）

因此规则：推导式读到名字 `X` 时，若 `X` 不在自身目标里、`"_" + X` 在目标里、
且 `X` 由同函数的外层 for 绑定 ⇒ 判定为引用了泄漏变量。
"""
from __future__ import annotations

import ast
import builtins
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "remote").glob("*.py")) + sorted((ROOT / "eval").glob("*.py"))
BUILTINS = set(dir(builtins))


def _for_loop_targets(fn: ast.AST) -> set[str]:
    """本函数内所有 for 循环绑定的名字（可能泄漏到函数作用域）。"""
    out: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, (ast.For, ast.AsyncFor)):
            for n in ast.walk(node.target):
                if isinstance(n, ast.Name):
                    out.add(n.id)
    return out


def _comprehension_targets(comp: ast.AST) -> set[str]:
    out: set[str] = set()
    for gen in comp.generators:                      # type: ignore[attr-defined]
        for n in ast.walk(gen.target):
            if isinstance(n, ast.Name):
                out.add(n.id)
    return out


def check_leaked_comprehension_vars(src: str, label: str) -> list[str]:
    tree = ast.parse(src)
    bad: list[str] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        leaked = _for_loop_targets(fn)
        if not leaked:
            continue
        for comp in ast.walk(fn):
            if not isinstance(comp, (ast.ListComp, ast.SetComp, ast.DictComp,
                                     ast.GeneratorExp)):
                continue
            own = _comprehension_targets(comp)
            for node in ast.walk(comp):
                if not (isinstance(node, ast.Name)
                        and isinstance(node.ctx, ast.Load)):
                    continue
                x = node.id
                if x in own or x in BUILTINS or x not in leaked:
                    continue
                if "_" + x in own:            # 目标里绑的是 _x，读的却是 x
                    bad.append(
                        f"{label}:{node.lineno} 推导式读了 `{x}`，而它自己的目标里绑的是 "
                        f"`_{x}` —— `{x}` 只由外层 for 循环绑定，读到的会是循环残余值")
    return bad


@pytest.mark.parametrize("path", FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_leaked_loop_vars_in_comprehensions(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"{path.name} 不在本机")
    bad = check_leaked_comprehension_vars(path.read_text(encoding="utf-8"), path.name)
    assert not bad, "推导式引用了外层循环泄漏的变量：\n" + "\n".join(bad)


def test_guard_catches_the_known_bug_and_accepts_the_fix() -> None:
    """反向对照：注入当年的 bug 必须被抓；正确写法与常见模式必须放行。"""
    buggy = (
        "def f(win):\n"
        "    e = 0.0\n"
        "    for (ta, pa), (tb, pb) in zip(win, win[1:]):\n"
        "        e += 0.5 * (pa + pb) * (tb - ta)\n"
        "    dt = [tb - ta for (_ta, _pa), (tb, _pb) in zip(win, win[1:])]\n"
        "    return e, dt\n"
    )
    fixed = buggy.replace("(_ta, _pa)", "(ta, _pa)").replace("[tb - ta", "[tb - ta")
    common = (
        "def g(items, threshold):\n"
        "    picks = []\n"
        "    for it in items:\n"
        "        picks.append(it)\n"
        "    return [x for x in items if x > threshold]\n"
    )
    assert check_leaked_comprehension_vars(buggy, "sample.py"), \
        "守卫没抓出注入的泄漏变量 bug"
    assert not check_leaked_comprehension_vars(common, "sample.py"), \
        "常见模式（阈值是参数）被误报"
    assert not check_leaked_comprehension_vars(fixed, "sample.py"), \
        "正确写法被误报"
