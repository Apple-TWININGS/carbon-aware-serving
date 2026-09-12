"""时间平移（deferral）能省多少碳？—— 严格版

修正说明
--------
上一版把「窗口长度」与「执行时长」混为一谈，并且报告的是**全年取最小**——
那等于假设把全部工作塞进全年碳排放最低的那一个 30min 槽里，不是可实现的政策。
这与本仓库被批评的「用估计值当实测」是同一类错误，所以必须改对。

正确的问题
----------
  工作量需要 D 个连续槽执行；
  可以等待，但必须在 W 个槽的窗口内完成（W ≥ D）；
  在每个 W 窗口内，把 D 槽放在该窗口碳强度最低的位置。

报告两个口径：
  · **最优单窗口**（乐观下界）：全年所有 W 窗口里最好的那一个
  · **平均**（现实）：所有 W 窗口的平均节约 —— 这才是策略的可期望表现
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CARBON = ROOT / "data" / "carbon" / "uk_2024_full.csv"


def load_carbon() -> np.ndarray:
    with CARBON.open(encoding="utf-8") as f:
        return np.array([float(r["carbon_intensity_gco2_kwh"])
                         for r in csv.DictReader(f)])


def best_in_windows(c: np.ndarray, D: int, W: int) -> np.ndarray:
    """对每个长度 W 的窗口，返回其中长度 D 的最优（最低均值）连续段均值。"""
    csum = np.concatenate([[0.0], np.cumsum(c)])
    starts = np.arange(0, len(c) - W + 1)
    best = np.empty(len(starts))
    for i, s in enumerate(starts):
        # 窗口 [s, s+W) 内所有长度 D 的段
        seg = csum[s + D:s + W + 1] - csum[s:s + W + 1 - D]
        best[i] = seg.min() / D
    return best


def main() -> None:
    c = load_carbon()
    mean_all = c.mean()
    print("真实 UK 碳强度: n=%d (30min 槽 ≈ %.0f 天)  mean=%.1f  min=%.1f  max=%.1f"
          % (len(c), len(c) * 0.5 / 24, mean_all, c.min(), c.max()))
    print()

    D = 1          # 工作量：1 个槽（自包含；比例结论与 D 无关）
    print(f"工作量 D = {D} 槽（{D*0.5:.1f} 小时执行时间）")
    print()
    print(f"{'可等待 W':>10}{'W(小时)':>10}{'最优单窗口省':>16}"
          f"{'平均省':>12}{'P10':>10}{'P90':>10}")
    print("-" * 60)
    for W in (1, 2, 4, 8, 24, 48, 168, 336):
        b = best_in_windows(c, D, W)
        sav = 1 - b / mean_all
        print(f"{W:>9} 槽{W*0.5:>10.1f}{sav.max():>15.1%}"
              f"{sav.mean():>11.1%}{np.percentile(sav,10):>10.1%}"
              f"{np.percentile(sav,90):>10.1%}")

    print()
    print("对照：CASB 当前报告（用**实测**功耗重算）")
    print("  bridge 每 token 能量比 full 高 2.2% → bridge 本身不省能量")
    print("  实测功耗下 CASB 省碳 0.98%~1.17%")


if __name__ == "__main__":
    main()
