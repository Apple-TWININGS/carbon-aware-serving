"""守卫：`zip(x, x[1:])` 这种"相邻配对"循环不得写死元组长度。

存在理由（真机事故，第三次同类）
--------------------------------
`remote/sweep_load_regime.py` 的功率采样元组原本是 3 元 `(t, W, mem)`，
`run_policy` 里写成

    for (ta, pa, _ma), (tb, pb, _mb) in zip(rows, rows[1:]):

后来给采样器加了**温度**（为了把热漂移这个混淆变量测出来），元组变成 4 元，
这两处没有跟着改 ⇒ 真机上跑到策略对照时抛
`ValueError: too many values to unpack (expected 3)`，整轮 45 分钟的产物全部作废
（脚本在第 [6] 步才写 JSON）。

前两次同类事故是关键字参数名不匹配（`tests/test_call_signatures.py`）与
产物 schema 键不匹配（`tests/test_artifact_contracts.py`）。三次的共同点：
**只有真机才会走到的路径 + 离线测试没覆盖的元组/参数形状**。

规则
----
凡是遍历 `zip(x, x[1:])` 的 for 循环，其目标是若干元组；
每个元组的元素个数必须是 2，或者**含一个 `*`（Starred）**——
后者与元组实际长度无关，加字段不会崩。这条规则纯静态可见，不需要 GPU。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "remote").glob("*.py")) + sorted((ROOT / "eval").glob("*.py"))


def _is_pairwise_zip(call: ast.Call) -> bool:
    """`zip(x, x[1:])` 或 `zip(a, a[1:], ...)` 形态。"""
    if not (isinstance(call.func, ast.Name) and call.func.id == "zip"):
        return False
    if len(call.args) != 2:
        return False
    a, b = call.args
    if not (isinstance(a, ast.Name) and isinstance(b, ast.Subscript)
            and isinstance(b.value, ast.Name) and b.value.id == a.id):
        return False
    sl = b.slice
    return isinstance(sl, ast.Slice) and sl.lower is not None


def _tuple_arities(target: ast.AST) -> list[int | None]:
    """循环目标里每个元组的元素数；含 Starred 记 None（表示"长度无关，安全"）。"""
    out: list[int | None] = []
    tup = target
    if isinstance(tup, ast.Tuple):
        for el in tup.elts:
            if isinstance(el, ast.Tuple):
                if any(isinstance(x, ast.Starred) for x in el.elts):
                    out.append(None)
                else:
                    out.append(len(el.elts))
            else:
                out.append(None)          # 不是元组目标，跳过
    return out


@pytest.mark.parametrize("path", FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_pairwise_loops_tolerate_extra_tuple_fields(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"{path.name} 不在本机")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.For, ast.AsyncFor)):
            continue
        if not (isinstance(node.iter, ast.Call) and _is_pairwise_zip(node.iter)):
            continue
        for arity in _tuple_arities(node.target):
            if arity is not None and arity != 2:
                bad.append(f"{path.name}:{node.lineno} zip(x, x[1:]) 的元组写死 {arity} 元；"
                           f"采样元组一旦加字段就会 ValueError（改成含 `*` 的写法）")
    assert not bad, "相邻配对循环写死了元组长度：\n" + "\n".join(bad)


def test_guard_catches_the_known_bug_and_accepts_the_fix() -> None:
    """反向对照：注入当年的 bug 必须被抓；修好（含 `*`）后必须放行。"""
    buggy = ("def f(rows):\n"
             "    e = 0.0\n"
             "    for (ta, pa, _ma), (tb, pb, _mb) in zip(rows, rows[1:]):\n"
             "        e += ta + tb + pa + pb + _ma + _mb\n"
             "    return e\n")
    fixed = buggy.replace("(ta, pa, _ma), (tb, pb, _mb)",
                          "(ta, pa, *_a), (tb, pb, *_b)")
    two = ("def f(rows):\n"
           "    e = 0.0\n"
           "    for (ta, pa), (tb, pb) in zip(rows, rows[1:]):\n"
           "        e += ta + tb + pa + pb\n"
           "    return e\n")

    def viol(src: str) -> list[str]:
        tree = ast.parse(src)
        out: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) \
                    and _is_pairwise_zip(node.iter):
                out += [str(a) for a in _tuple_arities(node.target)
                        if a is not None and a != 2]
        return out

    assert viol(buggy), "守卫没抓出注入的 3 元解包"
    assert not viol(fixed), "含 `*` 的写法被误报"
    assert not viol(two), "2 元配对被误报"
