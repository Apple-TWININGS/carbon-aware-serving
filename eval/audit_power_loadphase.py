"""按「负载段 / 空转段」切分功耗日志，得到可比的口径。

动机
----
前一步发现：`power_log_load.csv`（full）几乎全程满载，而
`power_log_dsa_triton.csv` 有约 17% 的样本接近空闲（P10=70W vs P50=184W）。
**两个测量的占空比不同，直接比均值是无效的** —— 这正是「省电 10.9%」的来源。

本脚本按阈值把每条日志切成负载段与空转段，只用**负载段**重算功率，
从而得到可比的口径。
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CASB = ROOT / "casb-real"

FULL_TPS, DSA_TPS = 49.9, 43.5
CAL = 1.023
IDLE_THR = 100.0          # W（raw）：低于此视为空转

LOGS = [
    ("full       (满载)", "power_log_load.csv"),
    ("DSA-Triton (run1)", "measurements_dsa_triton/2026-09-09T065041Z/power_log.csv"),
    ("DSA-Triton (run2)", "measurements_dsa_triton/2026-09-09T065715Z/power_log.csv"),
    ("DSA-Triton (汇总)", "power_log_dsa_triton.csv"),
    ("DSA-SDPA?  (run3)", "measurements_dsa/2026-09-09T055537Z/power_log.csv"),
    ("DSA-SDPA?  (run1)", "measurements_dsa/2026-09-09T054356Z/power_log.csv"),
]


def load(path: Path):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None, None, None
    key = next((k for k in rows[0] if "power" in k.lower()), None)
    if key is None:
        return None, None, None
    # 只解析功率列。时间列可能含空值且本分析不需要，故不解析。
    p = np.array([float(r[key]) for r in rows if r.get(key) not in (None, "")])
    return p, np.arange(len(p), dtype=float), key


def stats(p: np.ndarray) -> dict:
    loaded = p[p >= IDLE_THR]
    idle = p[p < IDLE_THR]
    return {
        "n": len(p),
        "mean_all": p.mean(),
        "loaded_frac": len(loaded) / len(p),
        "loaded_mean": loaded.mean() if len(loaded) else float("nan"),
        "loaded_median": np.median(loaded) if len(loaded) else float("nan"),
        "idle_mean": idle.mean() if len(idle) else float("nan"),
    }


def main() -> None:
    print("=" * 104)
    print("按负载/空转切分后的功耗（raw W；除以 1.023 得校准值）")
    print("=" * 104)
    print(f"{'日志':<22}{'n':>5}{'全窗均值':>10}{'负载占比':>10}"
          f"{'负载均值':>10}{'负载中位':>10}{'空转均值':>10}")
    print("-" * 104)
    got = {}
    for label, rel in LOGS:
        f = CASB / rel
        if not f.exists():
            print(f"{label:<22}  (缺失)")
            continue
        p, _, _ = load(f)
        s = stats(p)
        got[label] = s
        print(f"{label:<22}{s['n']:>5}{s['mean_all']:>10.2f}"
              f"{s['loaded_frac']:>9.0%}{s['loaded_mean']:>10.2f}"
              f"{s['loaded_median']:>10.2f}{s['idle_mean']:>10.2f}")

    if "full       (满载)" not in got:
        return
    full = got["full       (满载)"]

    print()
    print("=" * 104)
    print("每 token 能量（只用同一口径的负载功率；这是结论的关键）")
    print("=" * 104)
    print(f"{'口径':<40}{'full W':>10}{'bridge W':>11}"
          f"{'full J/tok':>13}{'br J/tok':>12}{'比值':>10}")
    print("-" * 104)

    def row(name, fw_raw, bw_raw):
        fw, bw = fw_raw / CAL, bw_raw / CAL
        fj, bj = fw / FULL_TPS, bw / DSA_TPS
        print(f"{name:<40}{fw:>10.2f}{bw:>11.2f}{fj:>13.4f}{bj:>12.4f}"
              f"{bj / fj:>9.4f}x")

    # 1) 先前论文口径：两个全窗均值的校准值
    dsa = got.get("DSA-Triton (汇总)")
    if dsa:
        row("先前口径：全窗均值（占空比未对齐）",
            full["mean_all"], dsa["mean_all"])
    # 2) 同口径：两者的负载段均值
    for lab in ("DSA-Triton (run1)", "DSA-Triton (run2)", "DSA-Triton (汇总)"):
        if lab in got:
            row(f"负载段均值 — {lab}", full["loaded_mean"], got[lab]["loaded_mean"])
    # 3) 同口径：负载段中位数（对尖峰更稳健）
    for lab in ("DSA-Triton (run1)", "DSA-Triton (run2)"):
        if lab in got:
            row(f"负载段中位 — {lab}", full["loaded_median"],
                got[lab]["loaded_median"])

    print()
    print("判读要点：")
    print("  · 先前口径把 bridge 的**空转稀释均值**(164W) 与 full 的**满载均值**(182W) 相比，")
    print("    得到「省电 10.9%」——但这是占空比差异，不是效率差异。")
    print("  · 只用负载段相比，功率差远小于 10.9%，而吞吐仍低 12.8%，")
    print("    因此**每 token 能量只会更差**。")


if __name__ == "__main__":
    main()
