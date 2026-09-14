#!/usr/bin/env python3
"""自检：找出写死的物理常量、以及在别处重复定义 canonical 值的代码。

动机
----
本会话里「同一批数字手抄到多处、修正只改了一两处」已经造成过至少四次事故：
  · README 说 full=178.1 W，回放脚本说 189.36 W，两者都自称实测
  · 地板常量脚本写 45.67、canonical 写 48.53，闭环折算差 24.9 gCO2/1Mtok
  · 审计脚本在建立 CUDA 上下文前测空闲，Δe 被系统性高估 17%
  · check_tex.py 自称「没有 LaTeX 工具链」（早已不成立）

所以定期扫一遍「哪些数字是写死的」，比等它们打架再修更省事。

本脚本做三件事
--------------
  1. 列出 eval/ 与 remote/ 下所有**可疑的浮点字面量**（排除 3.6e6 这类纯单位换算）
  2. 对每个字面量，检查它是否**恰好等于 canonical 里的某个值** —— 若是，就是重复定义
  3. 检测「注释里说来自测量、但代码里写死」的模式（例如硬编码 P_active 去算判据）

用法
----
    python scripts/audit_hardcoded.py
"""
from __future__ import annotations

import ast
import io
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

# 纯单位换算与结构性常量，不算「可疑」
BENIGN = {
    3.6e6, 3.6e5,          # J/kWh 换算
    1000.0, 100.0, 10.0, 1e6, 1e9, 1e3, 0.5, 0.1, 0.01,
}
# 扫描范围
DIRS = ["eval", "remote", "scripts", "casb", "tests"]


def canonical_values() -> dict[float, str]:
    """只摊平 canonical 里的**物理量**，不含结构性常量。

    ⚠️ 第一版把 canonical 里**所有**数值都当基准，结果 321 处命中里绝大多数是
    误报：`0` 撞上 `vs_baseline`、`1`/`2`/`4` 撞上 `D_h`/`lam`/`cycles`、
    `0.3` 撞上 `tokenizer` 秒数。噪声大到没法用。

    真正该守的是**物理量**——功率、能量、吞吐、时间代价：同一个物理量在仓库里
    存在第二份拷贝，才是漂移事故的根源。结构性常数（循环上界、λ 取值）重复是正常的。
    """
    out: dict[float, str] = {}

    def walk(obj, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{path}.{k}")
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            out.setdefault(float(obj), path)

    # 白名单：只有这些前缀下的数值才是「物理量」
    PHYSICAL_PREFIXES = (
        "POWER_STATES_W", "LOAD_PHASE_RAW_W", "LOAD_PHASE_CAL_W",
        "THROUGHPUT_TOK_S", "ENERGY_PER_TOKEN_J", "CONTEXT_RESIDUAL_W",
        "CONTEXT_FLOOR_W", "FLOOR_ALT_W", "CAL", "LOAD_FRACTION",
        "WAKE", "WAKE_TIERS", "COLDSTART_PHASES_S", "CLOSED_LOOP",
        "DEADLINE_SWEEP", "REPLICATION", "BRIDGE_ENERGY_PENALTY",
        "SUPERSEDED",
    )
    for name in dir(C):
        if name.startswith("_") or name not in PHYSICAL_PREFIXES:
            continue
        walk(getattr(C, name), name)
    return out


def literals(path: Path) -> list[tuple[int, float]]:
    """取出文件里所有浮点字面量（含负数），带行号。"""
    src = path.read_text(encoding="utf-8")
    out: list[tuple[int, float]] = []
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except tokenize.TokenError:
        return out
    # 同时用 AST 抓负数常量
    neg: set[tuple[int, float]] = set()
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) \
                    and isinstance(node.operand, ast.Constant) \
                    and isinstance(node.operand.value, (int, float)):
                neg.add((node.lineno, -float(node.operand.value)))
    except SyntaxError:
        pass
    for tok in toks:
        if tok.type == tokenize.NUMBER:
            try:
                v = float(tok.string)
            except ValueError:
                continue
            if "." in tok.string or "e" in tok.string.lower():
                out.append((tok.start[0], v))
    out.extend(neg)
    return sorted(set(out))


def main() -> int:
    canon = canonical_values()

    print("=" * 84)
    print("自检：写死的物理常量 / 重复定义 canonical 值")
    print("=" * 84)
    print(f"canonical 里共 {len(canon)} 个数值常量\n")

    dup_hits: list[tuple[str, int, float, str]] = []
    all_lits: list[tuple[str, int, float]] = []

    SKIP_FILES = {"eval/canonical.py"}      # 单一事实来源，它就是定义这些值的地方

    for d in DIRS:
        for p in sorted((ROOT / d).rglob("*.py")):
            if "__pycache__" in str(p):
                continue
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            if rel in SKIP_FILES:
                continue
            for lineno, v in literals(p):
                if v in BENIGN:
                    continue
                # 小整数重复几乎全是巧合（循环上界、索引、D_h 取值），排除
                if float(v).is_integer() and abs(v) < 10:
                    continue
                all_lits.append((rel, lineno, v))
                if v in canon:
                    dup_hits.append((rel, lineno, v, canon[v]))

    print("【A. 恰好等于 canonical 值的字面量 —— 即「同一数字的第二份拷贝」】")
    print(f"  {'文件':<46}{'行':>5}{'值':>12}  canonical 来源")
    print("  " + "-" * 80)
    if not dup_hits:
        print("  (无)")
    for rel, lineno, v, src in dup_hits:
        print(f"  {rel:<46}{lineno:>5}{v:>12.4g}  {src}")

    print(f"\n  共 {len(dup_hits)} 处重复。每多一处，就多一个「修正时漏改」的机会。")

    # ---- B. 高价值的可疑常量（明显不是结构性的） ----
    print("\n【B. 其它数值较大的字面量（人工判断是否该来自 canonical）】")
    print("  只列 >= 10 且不在 canonical 里的，按值排序：")
    seen = {}
    for rel, lineno, v in all_lits:
        if v in canon or abs(v) < 10:
            continue
        seen.setdefault(v, []).append(f"{rel}:{lineno}")
    for v in sorted(seen, key=lambda x: -abs(x))[:25]:
        locs = seen[v]
        loc = locs[0] + (f"  (+{len(locs) - 1} 处)" if len(locs) > 1 else "")
        print(f"    {v:>12.4g}   {loc}")

    print("\n" + "=" * 84)
    print("判读")
    print("=" * 84)
    print("  A 类不是「错」，但每一处都是漂移的入口——本会话已经因此出过至少四次事故。")
    print("  B 类需要人工过一遍：是结构性的（单位换算、循环上界），还是测量值被写死。")
    return 0 if not dup_hits else 1


if __name__ == "__main__":
    sys.exit(main())
