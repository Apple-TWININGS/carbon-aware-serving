"""静态守卫：本仓库脚本里不得出现「关键字参数在签名里不存在」的调用。

存在理由（真机事故）
--------------------
E4 的 `remote/repeat_and_ci.py` 里，`_read_until` 定义成 `(p, prefix, timeout_s)`，
而三处调用写成 `_read_until(..., timeout=...)`。**dry-run 不会走到那条路径**，
离线测试也没覆盖，于是直到在真 A800 上第一次跑标定才抛
`TypeError: _read_until() got an unexpected keyword argument 'timeout'`——
白跑一次实例开机，还差点让"跑过了"变成一个错误印象。

这类错误纯静态可见，不需要 GPU、不需要导入模块，用 AST 就能抓。因此钉成测试。

范围：`remote/*.py` 与 `eval/*.py`（真机脚本与分析脚本，最贵的那部分）。
只检查**同一文件内**以 `Name(...)` 形式调用、且被调函数也在同一文件里定义的调用——
跨文件调用（导入）无法在没有 import 的情况下可靠解析，交给运行时。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "remote").glob("*.py")) + sorted((ROOT / "eval").glob("*.py"))


def _signatures(tree: ast.AST) -> dict[str, set[str] | None]:
    out: dict[str, set[str] | None] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            if a.kwarg is not None:
                out[node.name] = None          # 有 **kwargs，静态无法判定 ⇒ 放行
                continue
            out[node.name] = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
    return out


def check_source(src: str, label: str) -> list[str]:
    """返回该源码里「关键字参数不在同一文件内的签名中」的调用列表。"""
    tree = ast.parse(src)
    sigs = _signatures(tree)
    bad: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id not in sigs or sigs[node.func.id] is None:
            continue
        params = sigs[node.func.id]
        for kw in node.keywords:
            if kw.arg is not None and kw.arg not in params:
                bad.append(f"{label}:{node.lineno} 调用 {node.func.id}(...{kw.arg}=...) "
                           f"但签名只有 {sorted(params)}")
    return bad


@pytest.mark.parametrize("path", FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_unknown_keyword_arguments(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"{path.name} 不在本机")
    bad = check_source(path.read_text(encoding="utf-8"), path.name)
    assert not bad, "关键字参数与签名不匹配（真机上会抛 TypeError）：\n" + "\n".join(bad)


def test_checker_would_catch_the_known_bug() -> None:
    """反向对照：把当年那个 bug 注入进去，检查器必须报出来。

    没有这条，"56 个文件全部通过"可能只是因为检查器什么都没查。
    （用内存字符串而不是 tmp_path：本机 pytest 的临时目录有权限问题。）
    """
    buggy = (
        "def helper(p, prefix, timeout):\n"
        "    return p\n\n\n"
        "def caller():\n"
        "    return helper(None, 'x', timeout_s=1.0)\n"
    )
    assert check_source(buggy, "sample.py"), "检查器没能抓出注入的 bug"

    # 修好之后必须转绿
    fixed = buggy.replace("timeout_s=1.0", "timeout=1.0")
    assert not check_source(fixed, "sample.py"), "修好后仍报错，检查器有假阳性"

    # **kwargs 的函数不得被误报
    kw = ("def helper(**kw):\n"
          "    return kw\n\n\n"
          "def caller():\n"
          "    return helper(anything=1)\n")
    assert not check_source(kw, "sample.py"), "带 **kwargs 的函数被误报"
