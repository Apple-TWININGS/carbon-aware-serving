#!/usr/bin/env python3
"""统一测试入口：跑 tests/ 下全部测试模块。

- 优先用 pytest（功能测试需要 fixture）；缺失时自动 pip install。
- 采集链路 (test_collection) 为纯标准库，任何环境都能跑。
- 退出码：全部通过=0，否则=1（CI 友好）。

用法:
    python run_all.py
"""
import os
import sys
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def ensure_pytest():
    try:
        import pytest  # noqa: F401
        return True
    except ImportError:
        print("[setup] pytest 未安装，尝试 pip install pytest ...", flush=True)
        r = subprocess.run([sys.executable, "-m", "pip", "install", "pytest"],
                           capture_output=True, text=True)
        print(r.stdout[-500:], r.stderr[-500:])
        try:
            import pytest  # noqa: F401
            return True
        except ImportError:
            return False


def main():
    have_pytest = ensure_pytest()
    os.chdir(ROOT)

    test_files = sorted(f for f in os.listdir("tests") if f.startswith("test_") and f.endswith(".py"))
    print(f"[run_all] 发现 {len(test_files)} 个测试模块\n", flush=True)

    results = {}
    for fname in test_files:
        name = fname[:-3]
        print("=" * 54)
        print(f"[{name}]")
        print("=" * 54)
        if name == "test_collection":
            # 纯标准库，直接 python -m（自带 __main__）
            r = subprocess.run([sys.executable, "-m", f"tests.{name}"],
                               capture_output=True, text=True)
        else:
            if not have_pytest:
                print("[skip] 无 pytest，跳过（在 AutoDL/本地有 pytest 环境运行）")
                results[name] = None
                continue
            r = subprocess.run([sys.executable, "-m", "pytest", f"tests/{fname}", "-q"],
                               capture_output=True, text=True)
        out = (r.stdout + r.stderr)[-2000:]
        print(out)
        # 判定：test_collection 看 "passed"；pytest 看 returncode
        if name == "test_collection":
            results[name] = "passed" in out.lower() and "FAIL" not in out
        else:
            results[name] = (r.returncode == 0)
        print()

    print("=" * 54)
    print("SUMMARY")
    print("=" * 54)
    passed = sum(1 for v in results.values() if v is True)
    skipped = sum(1 for v in results.values() if v is None)
    failed = sum(1 for v in results.values() if v is False)
    for k, v in results.items():
        tag = "[PASS]" if v else ("[SKIP]" if v is None else "[FAIL]")
        print(f"  {tag} {k}")
    print(f"\n{passed} passed, {skipped} skipped, {failed} failed")
    sys.exit(0 if failed == 0 and passed > 0 else 1)


if __name__ == "__main__":
    main()
