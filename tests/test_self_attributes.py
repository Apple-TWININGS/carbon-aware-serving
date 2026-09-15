"""守卫「类读了 `self.x`，但整个类从没绑过 `x`」这一类错误。

存在理由（真机事故，第三次「只有真机才会走到」）
------------------------------------------------
`remote/probe_gap_power.py` 的 `Replica` 是从 E1 精简出来的，精简时漏掉了
`self.backend = backend` 这一行。dry-run 覆盖不到、离线测试也覆盖不到——
因为只有真机上第一次 `GEN` 才会走到 `generate()` 里的 `self.backend`：

    AttributeError: 'Replica' object has no attribute 'backend'

于是探针烧掉一次实例开机，报出来却是一个「对象没有属性」的错。
这与前两次（关键字参数名不匹配 `tests/test_call_signatures.py`、产物键名不匹配
`tests/test_artifact_contracts.py`）是同一族：**纯静态可见、只在真机路径上爆**。

为什么需要三条豁免（否则误报 23 处，规则会被无视）
--------------------------------------------------
1. **方法名**：`threading.Thread(target=self._loop)` 里的 `self._loop` 是方法，
   它在 `ast` 里和一个属性读取长得一模一样。全仓库 20 个采样器都这么写。
2. **类级名字**：`kind` / `level` / `rung` 这类抽象属性写在类体里（或注解里），
   由子类赋值、基类读取——模板方法模式。
3. **同文件子类绑过**：基类读、子类写，也是模板方法。

加上这三条之后，全仓库 **0 命中**（118 个文件 / 38 个类），而上面那个真 bug
**会被抓出来**（见反向对照）。豁免方向与检出方向都有对照测试，不是「恰好全过」。

边界：只扫 `remote/ eval/ scripts/ tests/` 与仓库根目录的 `*.py`；
类里出现动态 `setattr(self, <非常量>)` 的类整体跳过（无法静态判断）。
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


def _is_self_attr(n: ast.AST) -> bool:
    return (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            and n.value.id == "self")


def _mro_in_file(cls: ast.ClassDef, classes: dict[str, ast.ClassDef]):
    """本文件内的继承链（只认同名基类，不做跨文件解析）。"""
    seen, stack = set(), [cls]
    while stack:
        c = stack.pop()
        if c.name in seen:
            continue
        seen.add(c.name)
        yield c
        for b in c.bases:
            if isinstance(b, ast.Name) and b.id in classes:
                stack.append(classes[b.id])


def _dynamic_setattr(cls: ast.ClassDef) -> bool:
    for n in ast.walk(cls):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == "setattr" and len(n.args) >= 2
                and isinstance(n.args[0], ast.Name) and n.args[0].id == "self"
                and not (isinstance(n.args[1], ast.Constant)
                         and isinstance(n.args[1].value, str))):
            return True
    return False


def _assigned(cls: ast.ClassDef, descend_into: dict[str, list[ast.ClassDef]]
              ) -> set[str]:
    """类（可选：连同同文件子类）里被 `self.x = …` 绑过的名字。"""
    out: set[str] = set()
    stack, seen = [cls], set()
    while stack:
        c = stack.pop()
        if c.name in seen:
            continue
        seen.add(c.name)
        for n in ast.walk(c):
            if _is_self_attr(n) and isinstance(n.ctx, (ast.Store, ast.Del)):
                out.add(n.attr)
        for ch in descend_into.get(c.name, []):
            stack.append(ch)
    return out


def _class_level_names(cls: ast.ClassDef) -> set[str]:
    out: set[str] = set()
    for n in cls.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.add(n.name)
        elif isinstance(n, ast.Assign):
            out |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign)):
            if isinstance(n.target, ast.Name):
                out.add(n.target.id)
    return out


def unbound_self_reads(tree: ast.Module) -> list[tuple[str, list[str]]]:
    """返回 [(类名, [读了但全类从未绑过的属性…])]。"""
    classes = {c.name: c for c in ast.walk(tree) if isinstance(c, ast.ClassDef)}
    children: dict[str, list[ast.ClassDef]] = {}
    for c in classes.values():
        for b in c.bases:
            if isinstance(b, ast.Name) and b.id in classes:
                children.setdefault(b.id, []).append(c)
    found: list[tuple[str, list[str]]] = []
    for cls in classes.values():
        if _dynamic_setattr(cls):
            continue
        family = list(_mro_in_file(cls, classes))
        exempt: set[str] = set()
        bound: set[str] = set()
        for c in family:
            exempt |= _class_level_names(c)          # 豁免 1、2
            bound |= _assigned(c, {})                # 自身绑过的
        bound |= _assigned(cls, children)            # 豁免 3：同文件子类绑过的
        loaded = {n.attr for n in ast.walk(cls)
                  if _is_self_attr(n) and isinstance(n.ctx, ast.Load)}
        missing = sorted(loaded - bound - exempt)
        if missing:
            found.append((cls.name, missing))
    return found


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.name)
def test_no_class_reads_an_attribute_it_never_binds(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = unbound_self_reads(tree)
    assert not found, (
        f"{path.relative_to(ROOT)} 里有类读了从未绑定的属性：{found}\n"
        f"（这类错误只在真机路径上抛 AttributeError，dry-run 与离线测试都覆盖不到——"
        f"2026-10 烧掉过一次实例：remote/probe_gap_power.py 的 Replica 少了 "
        f"self.backend = backend）")


def test_scanner_actually_looked_at_something() -> None:
    """防止「规则通过」只是因为扫描器什么都没扫到。"""
    n_classes = n_attrs = 0
    for path in _files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for cls in [c for c in ast.walk(tree) if isinstance(c, ast.ClassDef)]:
            n_classes += 1
            n_attrs += len({n.attr for n in ast.walk(cls) if _is_self_attr(n)})
    assert n_classes >= 25, f"只扫到 {n_classes} 个类，扫描器可能失效了"
    assert n_attrs >= 150, f"只统计到 {n_attrs} 个 self.<attr>，扫描器可能失效了"


def test_checker_catches_the_known_bug() -> None:
    """反向对照：当年那个真 bug 必须被这条规则抓出来。"""
    buggy = ast.parse(
        "class Replica:\n"
        "    def __init__(self, model, backend, n):\n"
        "        self.model = model\n"
        "        self.n = n\n"
        "    def generate(self, k):\n"
        "        if self.backend == 'vllm':\n"
        "            return k\n"
        "        return self.model, self.n\n")
    found = unbound_self_reads(buggy)
    assert found == [("Replica", ["backend"])], \
        f"反向对照失效：期望抓到 backend，实际 {found}"


def test_exemptions_do_not_false_positive() -> None:
    """三条豁免各自的写法都不得被误报（否则真机上没人会看这条规则）。"""
    # 豁免 1：方法名当属性被读（Thread(target=self._loop) 那种）
    methods = ast.parse(
        "class S:\n"
        "    def __init__(self):\n"
        "        self.started = False\n"
        "    def _loop(self):\n"
        "        self.started = True\n"
        "    def start(self):\n"
        "        threading.Thread(target=self._loop).start()\n")
    assert unbound_self_reads(methods) == []
    # 豁免 2：类级抽象属性，基类读、子类写
    abstract = ast.parse(
        "class Meter:\n"
        "    kind = 'base'\n"
        "    def label(self):\n"
        "        return self.kind\n")
    assert unbound_self_reads(abstract) == []
    # 豁免 3：模板方法——基类读、同文件子类绑
    template = ast.parse(
        "class Base:\n"
        "    def report(self):\n"
        "        return self.rung\n"
        "class Sub(Base):\n"
        "    def __init__(self):\n"
        "        self.rung = 1\n")
    assert unbound_self_reads(template) == []
    # 豁免 4：动态 setattr 的类整体跳过
    dyn = ast.parse(
        "class D:\n"
        "    def __init__(self, names):\n"
        "        for n in names:\n"
        "            setattr(self, n, 1)\n"
        "    def get(self):\n"
        "        return self.whatever\n")
    assert unbound_self_reads(dyn) == []
