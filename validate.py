"""仓库自校验：结构 + 契约 + 可导入性。"""
import os, ast, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
errors = []
def check(cond, msg):
    if not cond: errors.append(msg)

# 1. 核心包与文档存在
for p in ["casb/policy.py", "casb/bridging/selector.py", "casb/measurement/power.py",
          "casb/guardrail.py", "casb/serving/scheduler.py",
          "eval/canonical.py", "eval/pareto.py", "tests/test_policy.py",
          "configs/uk_grid.yaml", "scripts/serve_casb.py",
          "README.md", "PAPER.md", "LEVER_AUDIT.md", "EXPERIMENTS.md"]:
    check(os.path.exists(os.path.join(ROOT, p)), f"missing: {p}")

# 2. 已删除的东西不得复活（它们属于别的项目，或已被撤回）
for gone in ["paper.tex", "RESULTS_PAPER.md", "FORMULA_AUDIT.md", "DSA_BASELINE.md",
             "MULTIMODAL_CASB.md", "attic", "physics"]:
    check(not os.path.exists(os.path.join(ROOT, gone)),
          f"应已删除（与本期论文无关 / 已撤回）: {gone}")

# 3. casb 不反向 import 业务脚本（单向边界）
def imports(path):
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    imps = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            imps.add(n.module)
        elif isinstance(n, ast.Import):
            for a in n.names: imps.add(a.name)
    return imps

for dirpath, _, files in os.walk(os.path.join(ROOT, "casb")):
    for fn in files:
        if not fn.endswith(".py"): continue
        path = os.path.join(dirpath, fn)
        bad = [i for i in imports(path) if i.startswith(("remote", "scripts", "eval"))]
        check(not bad, f"casb 反向依赖上层脚本: {path} -> {bad}")

# 4. policy.py 单出口（Bug A 回归）：核心决策函数 update/step 至多一个带值 return。
#    允许 __init__ 与纯 early-return guard（无值 return），其余函数最多 1 个带值 return。
src = open(os.path.join(ROOT, "casb/policy.py"), encoding="utf-8").read()
tree = ast.parse(src)
for fn in ast.walk(tree):
    if not isinstance(fn, ast.FunctionDef):
        continue
    valued = [n for n in ast.walk(fn) if isinstance(n, ast.Return) and n.value is not None]
    if fn.name in ("__init__",):
        continue
    if fn.name in ("update", "step", "decide"):
        # 核心决策函数：必须单出口
        check(len(valued) <= 1, f"多出口: {fn.name} ({len(valued)} valued returns)")
    else:
        # 其他函数允许 early guard（0 个带值 return 也算合规）
        check(len(valued) <= 1, f"多出口: {fn.name}")

if errors:
    print("VALIDATION FAILED:")
    for e in errors: print("  -", e)
    sys.exit(1)
print("VALIDATION PASSED:", len(errors), "errors")
