"""pytest 入口：验证 .gitignore 的复现凭证契约。

逻辑在 scripts/_gitignore_contract.py（单一来源），此处拆成独立 test_ 函数，
使 pytest 能逐条报告、且 run_all.py 能自动发现。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import _gitignore_contract as C  # noqa: E402


def test_no_blanket_csv_or_npy_rules():
    text = C.GITIGNORE.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines()
             if ln.strip() and not ln.strip().startswith("#")]
    bad = [ln for ln in lines if __import__("re").fullmatch(r"\*\.(csv|npy|json)", ln)]
    assert not bad, f"根级一刀切规则会误伤 measurements: {bad}"


def test_measurements_whitelisted():
    text = C.GITIGNORE.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines()
             if ln.strip() and not ln.strip().startswith("#")]
    assert "!data/measurements/" in lines
    assert any("e2e_smoke" in ln and ln.startswith("!") for ln in lines)


def test_raw_and_results_ignored():
    if not (C.ROOT / ".git").exists():
        __import__("subprocess").run(["git", "init", "-q"], cwd=C.ROOT, check=True)
    assert C._git_check_ignore("data/raw/big_download.csv")
    assert C._git_check_ignore("data/results/derived.npy")


def test_e2e_smoke_artifacts_are_tracked():
    must_track = [
        "data/measurements/e2e_smoke/power_log.csv",
        "data/measurements/e2e_smoke/carbon_trace.csv",
        "data/measurements/e2e_smoke/MANIFEST.json",
        # 环境指纹属于「可复现 CSV」的一部分，同样不得被 .gitignore 挡住
        "data/measurements/e2e_smoke/ENV.json",
    ]
    for f in must_track:
        assert not C._git_check_ignore(f), f"❌ {f} 被 .gitignore 挡住！"
