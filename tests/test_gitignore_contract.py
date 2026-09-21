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


def test_every_canonical_artifact_can_be_committed():
    """`eval/canonical.py` 引用的**每一份**产物都不得被 .gitignore 挡住。

    存在理由（一次真实断链）
    ----------------------
    `data/results/bridge_vs_full.json` —— PAPER §6「符号翻转」的唯一凭证 ——
    长期**躺在仓库之外**（在上一级目录里），于是 canonical 只能引用一个
    「没有任何测量产物」的 43.5，而**没有任何测试发现这件事**。故障形态是"静默":
    文件在磁盘上、脚本跑得通，只有 `git add` 会被挡；后果是同事 clone 下来跑红，
    或者凭证随那台机器一起消失。

    这里刻意**不手工维护清单** —— 直接把 canonical 里所有 module 级 Path 常量
    扫出来（含 PENDING_EXPERIMENTS 里的路径），将来新增产物自动被覆盖。
    手抄清单必然漏，而漏一个就等于这份守卫不存在。
    """
    sys.path.insert(0, str(C.ROOT))
    from eval import canonical as GC          # noqa: E402

    paths = [v for v in vars(GC).values() if isinstance(v, Path)]
    for meta in getattr(GC, "PENDING_EXPERIMENTS", {}).values():
        p = meta.get("path")
        if isinstance(p, Path):
            paths.append(p)
    assert paths, "没能从 canonical 里扫出任何产物路径 —— 扫法失效了，守卫形同虚设"

    bad = []
    for p in paths:
        try:
            rel = p.relative_to(C.ROOT)
        except ValueError:
            continue                          # 不在仓库内, 不归 .gitignore 管
        if C._git_check_ignore(str(rel).replace("\\", "/")):
            bad.append(str(rel))
    assert not bad, (
        "这些产物被 .gitignore 挡住了，同事 clone 下来会跑红、机器一丢凭证就没了：\n  "
        + "\n  ".join(sorted(set(bad)))
        + "\n（要入库就在 .gitignore 里显式加一行 `!<path>`）")
