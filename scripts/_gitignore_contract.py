"""复现凭证契约检查（单一来源）。

被两处复用：
  - scripts/verify_gitignore.py        （命令行直跑）
  - tests/test_gitignore_contract.py   （pytest 发现）

契约：
  1. data/measurements/e2e_smoke/*.{csv,json} 必须被 git 跟踪（不被 ignore）
  2. data/raw/ 与 data/results/ 必须被忽略
  3. 仓库内不能出现 `*.csv` / `*.npy` 这种根级一刀切规则
"""
import os
import re
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
GITIGNORE = ROOT / ".gitignore"
DATA = ROOT / "data"


def _git_check_ignore(path: str) -> bool:
    r = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
    return r.returncode == 0  # 0 = 被忽略


def check():
    assert GITIGNORE.exists(), f".gitignore 不存在: {GITIGNORE}"
    # 显式 UTF-8：.gitignore 含中文注释，Windows（GBK locale）默认解码会崩
    text = GITIGNORE.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines()
             if ln.strip() and not ln.strip().startswith("#")]

    # 1. 无根级一刀切
    bad = [ln for ln in lines if re.fullmatch(r"\*\.(csv|npy|json)", ln)]
    assert not bad, f"发现根级一刀切规则，会误伤 measurements: {bad}"

    # 2. 有 measurements 白名单
    assert "!data/measurements/" in lines, "缺少 `!data/measurements/` 白名单"
    assert any("e2e_smoke" in ln and ln.startswith("!") for ln in lines), \
        "缺少 e2e_smoke 显式放行"

    # 3. raw / results 目录级忽略
    assert "data/raw/" in lines and "data/results/" in lines, \
        "缺少 data/raw/ 或 data/results/ 忽略"

    # 4. 真实 git 验证：measurements 凭证「不被」忽略
    if not (ROOT / ".git").exists():
        subprocess.run(["git", "init", "-q"], cwd=ROOT, check=True)
    (DATA / "raw").mkdir(exist_ok=True)
    (DATA / "results").mkdir(exist_ok=True)

    must_track = [
        "data/measurements/e2e_smoke/power_log.csv",
        "data/measurements/e2e_smoke/carbon_trace.csv",
        "data/measurements/e2e_smoke/MANIFEST.json",
    ]
    for f in must_track:
        assert not _git_check_ignore(f), f"❌ {f} 被 .gitignore 挡住！同事拉下来会跑红"

    assert _git_check_ignore("data/raw/big_download.csv"), "raw 应被忽略"
    assert _git_check_ignore("data/results/derived.npy"), "results 应被忽略"

    return must_track


def main():
    # --- 控制台编码守卫（Windows GBK）---
    # Windows 控制台默认 GBK，而下面的汇总里有 GBK 编不出的字符（✓ ✗ ⚠️ ⇒ − Δ̄ 之类），
    # 直接写 stdout 会抛 UnicodeEncodeError —— **算完了却打不出来**，且只在本地复现
    # （远端是 UTF-8）。见 tests/test_console_encoding.py。
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    check()
    print("✅ .gitignore 契约验证通过：复现凭证可入库，原始/派生数据已隔离")


if __name__ == "__main__":
    main()
