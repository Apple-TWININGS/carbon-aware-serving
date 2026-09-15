"""守卫「用了没绑定的名字」（ruff F821）——**每次都只有真机才炸的那一类**。

存在理由（第六次「只有真机才走到」）
------------------------------------
`remote/probe_gap_power.py --mode recovery` 的汇总里写了 `p_floor_cold_W`，
那是 `run_recovery()` 的**形参名**，在 `main()` 里根本不存在：

    NameError: name 'p_floor_cold_W' is not defined

产物已经写出、汇总打不出来 —— 又一次烧掉实例才发现。dry-run 与离线测试都覆盖不到
（那条路径要跑满 10 分钟的 GPU 跟踪才会走到）。

好在**它是纯静态可见的**：装个 ruff 就能查。本仓库此前一直靠手写 AST 守卫
（关键字名、产物键、元组解构、推导式作用域、未绑定属性），但「未定义名字」这件事
ruff 早就做得更好，没必要自己再写一遍。

顺带抓到一个**历史遗留的真 bug**：`scripts/collect_16s.py` 用了 `subprocess` 却没 import
（`detect_gpus()` 里），而它把异常吞成了 `return []` —— 于是不崩，而是**静默报「没有 GPU」**，
正好违反本仓库「产物必须自描述」的约定。那个脚本是 `RUN_ON_A800.md` 第①步要跑的。

边界：ruff 不在本机时**跳过**（不是通过）——本机没装就说没装。
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCAN = ("remote", "eval", "scripts", "casb")
# 只查「未定义名字」。F401（未使用 import）之类的噪声与本守卫无关，
# 混进来只会让人习惯性地忽略这条测试。
RULES = "F821"


def _ruff_cmd() -> list[str] | None:
    if shutil.which("ruff"):
        return ["ruff"]
    try:
        import ruff  # noqa: F401
        return [sys.executable, "-m", "ruff"]
    except ImportError:
        return None


def _run_ruff(target: Path) -> tuple[int, str]:
    cmd = _ruff_cmd()
    assert cmd is not None
    p = subprocess.run([*cmd, "check", "--select", RULES, "--no-cache",
                        "--output-format", "concise", str(target)],
                       capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)


def _run_ruff_stdin(source: str, name: str = "snippet.py") -> tuple[int, str]:
    """把源码从 stdin 喂给 ruff。

    ⚠️ 不用 `tmp_path`：本机的 pytest 临时目录会 `PermissionError`（拒绝访问），
    而那与规则本身无关——用 stdin 就完全绕开文件系统。
    """
    cmd = _ruff_cmd()
    assert cmd is not None
    p = subprocess.run([*cmd, "check", "--select", RULES, "--no-cache",
                        "--output-format", "concise", "--stdin-filename", name, "-"],
                       input=source, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)


def test_no_undefined_names_in_the_repo() -> None:
    if _ruff_cmd() is None:
        pytest.skip("本机没装 ruff —— 跳过，而不是悄悄通过")
    rc, out = _run_ruff(ROOT)
    findings = [ln for ln in out.splitlines()
                if "F821" in ln and ln.strip()]
    assert not findings, (
        "这些地方用了没有绑定的名字（真机上走到才会 NameError）：\n  "
        + "\n  ".join(findings))


def test_checker_catches_the_known_bug() -> None:
    """反向对照：当年那个 NameError 必须被这条规则抓出来。

    否则「全部通过」可能只是因为 ruff 没在查（例如路径写错、规则名写错）。
    """
    if _ruff_cmd() is None:
        pytest.skip("本机没装 ruff")
    rc, out = _run_ruff_stdin(
        "def run_recovery(p_floor_cold_W):\n"
        "    return p_floor_cold_W\n"
        "\n"
        "def main():\n"
        "    print(p_floor_cold_W)\n")      # 形参名被误用在 main() 里
    assert rc != 0 and "F821" in out and "p_floor_cold_W" in out, (
        f"反向对照失效：期望抓到 p_floor_cold_W，实际 rc={rc} out={out[:300]}")


def test_checker_accepts_a_correct_version() -> None:
    """反向对照的另一半：写对了就不许报。"""
    if _ruff_cmd() is None:
        pytest.skip("本机没装 ruff")
    rc, out = _run_ruff_stdin(
        "def run_recovery(p_floor_cold_W):\n"
        "    return p_floor_cold_W\n"
        "\n"
        "def main():\n"
        "    p_floor_cold_W = 46.1\n"
        "    print(p_floor_cold_W)\n")
    assert rc == 0 and "F821" not in out, f"给正确的写法报了错：{out[:300]}"


def test_collect_16s_imports_subprocess() -> None:
    """回归守卫：`scripts/collect_16s.py` 必须 import subprocess。

    这条单独留一个测试，是因为它的失败形态特别隐蔽：`detect_gpus()` 把异常吞成
    `return []`，于是脚本**不崩**，而是在 `RUN_ON_A800.md` 第①步的 MANIFEST 里
    静默写上「没有 GPU」——本仓库的协议 4 要求产物自描述，等于当场违反。
    """
    src = (ROOT / "scripts/collect_16s.py").read_text(encoding="utf-8")
    assert "import subprocess" in src, (
        "collect_16s.py 用了 subprocess 却没 import —— 它会把 NameError 吞成"
        "「没有 GPU」而不是报错")
