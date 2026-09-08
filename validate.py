"""仓库自校验：结构 + 契约 + 可导入性。"""
import os, ast, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
errors = []
def check(cond, msg):
    if not cond: errors.append(msg)

# 1. 核心包存在
for p in ["casb/policy.py", "casb/bridging/selector.py", "casb/measurement/power.py",
          "casb/guardrail.py", "casb/serving/scheduler.py",
          "physics/hmmp/reference.py", "physics/hmmp/torch_version.py",
          "attic/README.md", "eval/pareto.py", "tests/test_policy.py",
          "configs/uk_grid.yaml", "scripts/serve_casb.py"]:
    check(os.path.exists(os.path.join(ROOT, p)), f"missing: {p}")

# 2. CASB 不反向 import physics（单向边界）
def imports(path):
    with open(path) as f:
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
        imps = imports(path)
        bad = [i for i in imps if i.startswith("physics")]
        check(not bad, f"casb 反向依赖 physics: {path} -> {bad}")

# 3. policy.py 单出口（Bug A 回归）：核心决策函数 update/step 至多一个带值 return。
#    允许 __init__ 与纯 early-return guard（无值 return），其余函数最多 1 个带值 return。
src = open(os.path.join(ROOT, "casb/policy.py")).read()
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

# 4. physics 两版签名一致（Bug B 回归）
ref = ast.parse(open(os.path.join(ROOT, "physics/hmmp/reference.py")).read())
tor = ast.parse(open(os.path.join(ROOT, "physics/hmmp/torch_version.py")).read())
ref_sig = {n.name: [a.arg for a in n.args.args][1:]
           for n in ast.walk(ref) if isinstance(n, ast.FunctionDef)}
tor_sig = {n.name: [a.arg for a in n.args.args][1:]
           for n in ast.walk(tor) if isinstance(n, ast.FunctionDef)}
for name, args in ref_sig.items():
    check(name in tor_sig and tor_sig[name] == args,
          f"签名不一致 {name}: numpy={args} torch={tor_sig.get(name)}")

# 5. attic 不含核心调度（rl_trainer 已剔除）
for fn in ["rl_trainer.py", "rl_train.py"]:
    check(not os.path.exists(os.path.join(ROOT, "attic", fn)),
          f"应已剔除: {fn}")

if errors:
    print("VALIDATION FAILED:")
    for e in errors: print("  -", e)
    sys.exit(1)
print("VALIDATION PASSED:", len(errors), "errors")
