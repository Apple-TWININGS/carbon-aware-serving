"""解剖现有功耗日志：158.7W 是稳态负载值，还是被空转稀释的均值？

背景
----
每 token 能量的结论（bridge 3.6483 vs full 3.5698 J/token，+2.2%）依赖于
「功耗 = 负载态功率」这一前提。但采集是固定时长窗口（50s），若窗口里混入了
空转/预热时间，均值就会被稀释，从而**系统性低估**负载态功率。

需要检查的对照
--------------
1. full 与 bridge 的采集窗口是否都处于稳态负载；
2. 两个 `speed_compare` 配置的 generations 数不同（FULL 10 / DSA 3），
   说明吞吐测量本身可能未对齐；
3. 若某条日志里存在明显的「低功率段 + 高功率平台」，均值就不是负载功率。

输出每条日志：分位数、平台段识别（连续高于中位数的最长区段）、
以及「仅取平台段」的均值 —— 后者更接近真实负载功率。
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CASB = ROOT / "casb-real"

LOGS = [
    ("full        (idle 基准)", "power_log_real.csv"),
    ("full        (满载)", "power_log_load.csv"),
    ("DSA-SDPA    (汇总副本)", "power_log_dsa.csv"),
    ("DSA-Triton  (汇总)", "power_log_dsa_triton.csv"),
    ("DSA-Triton  (run1)", "measurements_dsa_triton/2026-09-09T065041Z/power_log.csv"),
    ("DSA-Triton  (run2)", "measurements_dsa_triton/2026-09-09T065715Z/power_log.csv"),
    ("DSA-SDPA?   (run3)", "measurements_dsa/2026-09-09T055537Z/power_log.csv"),
    ("DSA-SDPA?   (run1)", "measurements_dsa/2026-09-09T054356Z/power_log.csv"),
]


def load(path: Path):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None, None
    key = next((k for k in rows[0] if "power" in k.lower()), None)
    if key is None:
        return None, None
    return np.array([float(r[key]) for r in rows]), key


def plateau(p: np.ndarray) -> tuple:
    """返回 (平台段均值, 平台段占比)。平台 = 连续高于 (min+max)/2 的最长区段。"""
    if len(p) < 4:
        return float(p.mean()), 1.0
    thr = (p.min() + p.max()) / 2.0
    mask = p > thr
    best_len = cur = 0
    best_start = cur_start = 0
    for i, m in enumerate(mask):
        if m:
            if cur == 0:
                cur_start = i
            cur += 1
            if cur > best_len:
                best_len, best_start = cur, cur_start
        else:
            cur = 0
    if best_len == 0:
        return float(p.mean()), 0.0
    seg = p[best_start:best_start + best_len]
    return float(seg.mean()), best_len / len(p)


def main() -> None:
    print("=" * 96)
    print("功耗日志解剖（校准后功率：raw 列 / 1.023）")
    print("=" * 96)
    print(f"{'日志':<28}{'n':>5}{'mean':>9}{'P10':>9}{'P50':>9}{'P90':>9}"
          f"{'max':>9}{'平台均值':>10}{'平台占比':>10}")
    print("-" * 96)
    for label, rel in LOGS:
        f = CASB / rel
        if not f.exists():
            print(f"{label:<28}  (缺失: {rel})")
            continue
        p, key = load(f)
        if p is None:
            print(f"{label:<28}  (无功率列)")
            continue
        pm, frac = plateau(p)
        print(f"{label:<28}{len(p):>5}{p.mean():>9.2f}{np.percentile(p,10):>9.2f}"
              f"{np.percentile(p,50):>9.2f}{np.percentile(p,90):>9.2f}{p.max():>9.2f}"
              f"{pm:>10.2f}{frac:>9.0%}")

    print()
    print("=" * 96)
    print("校准后（÷1.023）与每 token 能量的敏感性")
    print("=" * 96)
    full_raw, _ = load(CASB / "power_log_load.csv")
    triton_raw, _ = load(CASB / "power_log_dsa_triton.csv")
    if full_raw is not None and triton_raw is not None:
        fm, _ = plateau(full_raw)
        tm, _ = plateau(triton_raw)
        full_tps, dsa_tps = 49.9, 43.5
        print(f"{'口径':<34}{'full W':>10}{'bridge W':>10}"
              f"{'full J/tok':>13}{'bridge J/tok':>14}{'比值':>9}")
        print("-" * 96)
        for name, fw, bw in (
            ("均值 raw  (先前用的口径)", full_raw.mean(), triton_raw.mean()),
            ("均值 /1.023 校准 (论文口径)", full_raw.mean() / 1.023,
             triton_raw.mean() / 1.023),
            ("平台段 raw", fm, tm),
            ("平台段 /1.023", fm / 1.023, tm / 1.023),
        ):
            fj, bj = fw / full_tps, bw / dsa_tps
            print(f"{name:<34}{fw:>10.2f}{bw:>10.2f}{fj:>13.4f}{bj:>14.4f}"
                  f"{bj / fj:>8.4f}x")

    print()
    print("判读：")
    print("  · 若「平台占比」接近 100%，说明整窗都在负载态，均值≈负载功率，原结论成立；")
    print("  · 若平台占比明显 < 100%，说明窗口混入了空转，均值被稀释，")
    print("    需要按平台段重算——并且两个模式必须用**同一口径**才可比。")


if __name__ == "__main__":
    main()
