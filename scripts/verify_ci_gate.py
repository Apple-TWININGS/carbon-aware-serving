"""反向对照：验证 CI 卡口在真实漂移下**真的会变红**。

为什么必须做这个
----------------
一个「总是通过」的卡口比没有卡口更糟——它给人一种被守护着的错觉。本仓库已经
栽在同类事情上好几次（check_tex.py 自称「没有 LaTeX 工具链」、
test_load_phase_matches_raw_logs 在日志缺失时 pytest.skip 而不是 fail）。

本脚本故意注入四类真实发生过的漂移，逐条确认对应测试**失败**，然后还原。
任何一条没有变红，就说明那个守卫是假的，必须修。

注入的四类（都取自本仓库真实事故）
----------------------------------
  1. 篡改 canonical 里的负载段功耗常量   -> 应从原始日志重算的测试失败
  2. 删掉一个证据文件                    -> 存在性断言失败
  3. 往文档里塞一个无撤回语境的旧数字     -> 文档守卫失败
  4. 让远端脚本的地板常量与 canonical 不一致 -> 文本比对守卫失败
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"D:\my_projects\carbon-aware-serving")


def run_test(node: str) -> tuple[int, str]:
    r = subprocess.run(
        [sys.executable, "-m", "pytest", node, "-q", "--no-header", "-x"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (r.stdout or "").strip().splitlines()
    return r.returncode, (tail[-1] if tail else "")


def git_restore(rel: str) -> None:
    subprocess.run(["git", "checkout", "--", rel], cwd=ROOT, capture_output=True)


def inject_and_check(name: str, rel: str, mutate, node: str,
                     restore=None) -> bool:
    """注入 -> 跑测试 -> 还原。返回 True 表示「如预期地失败了」。"""
    p = ROOT / rel
    original = p.read_text(encoding="utf-8") if p.exists() and p.is_file() else None
    try:
        mutate(p)
        code, last = run_test(node)
        red = code != 0
        print(f"  [{'OK 变红' if red else '**假守卫**'}] {name}")
        print(f"          测试: {node}")
        print(f"          结果: {last[:96]}")
        return red
    finally:
        if restore is not None:
            restore()
        elif original is not None:
            p.write_text(original, encoding="utf-8")
        else:
            git_restore(rel)


def main() -> int:
    # --- 控制台编码守卫（Windows GBK）---
    # Windows 控制台默认 GBK，而下面的汇总里有 GBK 编不出的字符（✓ ✗ ⚠️ ⇒ − Δ̄ 之类），
    # 直接写 stdout 会抛 UnicodeEncodeError —— **算完了却打不出来**，且只在本地复现
    # （远端是 UTF-8）。见 tests/test_console_encoding.py。
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    results: list[tuple[str, bool]] = []

    # 1. 篡改 canonical 常量
    def m1(p: Path) -> None:
        t = p.read_text(encoding="utf-8")
        t = t.replace("193.71278378378386", "180.0")
        p.write_text(t, encoding="utf-8")

    results.append(("篡改 canonical 负载段常量", inject_and_check(
        "canonical 的 full 负载段常量 193.71 -> 180.0",
        "eval/canonical.py", m1,
        "tests/test_canonical.py::test_load_phase_matches_raw_logs")))

    # 2. 删掉证据文件（用改名模拟，避免真的丢文件）
    victim = ROOT / "data/results/wake_cost_a800.json"
    stash = victim.with_suffix(".json.stash")

    def del_victim() -> None:
        shutil.move(str(victim), str(stash))

    def undel_victim() -> None:
        if stash.exists():
            shutil.move(str(stash), str(victim))

    results.append(("删掉一个证据文件", inject_and_check(
        "data/results/wake_cost_a800.json 被移走",
        "data/results/wake_cost_a800.json",
        lambda p: shutil.move(str(p), str(stash)),
        "tests/test_canonical.py::test_artifacts_exist",
        restore=undel_victim)))

    # 3. 文档数字漂移（无撤回语境）
    def m3(p: Path) -> None:
        p.write_text(p.read_text(encoding="utf-8")
                     + "\n\n本系统实测满载功耗 178.1W，bridge 158.7W。\n",
                     encoding="utf-8")

    results.append(("文档塞入无撤回语境的旧数字", inject_and_check(
        "README 追加「实测满载功耗 178.1W，bridge 158.7W」",
        "README.md", m3,
        "tests/test_docs_consistency.py")))

    # 4. 远端脚本地板常量与 canonical 不一致
    def m4(p: Path) -> None:
        t = p.read_text(encoding="utf-8")
        t = re.sub(r"^(\s*floor_W = )[\d.]+", r"\g<1>48.53", t, flags=re.MULTILINE)
        p.write_text(t, encoding="utf-8")

    results.append(("远端地板常量与 canonical 不一致", inject_and_check(
        "remote/serve_closed_loop.py 的 floor_W 改成 48.53",
        "remote/serve_closed_loop.py", m4,
        "tests/test_canonical.py::test_remote_floor_matches_canonical")))

    print("\n" + "=" * 70)
    print("反向对照结果")
    print("=" * 70)
    bad = [n for n, ok in results if not ok]
    for n, ok in results:
        print(f"  {'变红 ✓' if ok else '没变红 ✗'}  {n}")
    print()
    if bad:
        print(f"**{len(bad)} 个守卫是假的，必须修**：")
        for n in bad:
            print(f"   - {n}")
        return 1
    print("全部四类漂移都让 CI 变红 —— 卡口是真的。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
