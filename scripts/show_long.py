"""打印长视界闭环产物，并**对照视界窗口自身**的碳统计。

存在的理由：remote/serve_closed_loop.py 计算 c_mean/c_lo 时只切了轨迹起点
（`carbon[off_pts:]`），没有切到 H_sim 结束，所以产物里的 carbon_mean 是
「偏移之后到轨迹末尾」的均值。本脚本把两个口径并排打出来，把这个偏差量化。
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

DT_SIM = 1800.0


def show(path: Path) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    print("=" * 78)
    print(f"{path.name}")
    print("=" * 78)
    for k in ("policy", "horizon_h", "lam", "compression", "trace_offset_h",
              "urgent_frac", "deadline_urgent_h", "deadline_patient_h"):
        if k in d:
            print(f"  {k:>22} = {d[k]}")
    print(f"  {'tokens_served':>22} = {d['tokens_served']}")
    print(f"  {'tokens_target':>22} = {d['tokens_target']:.0f}"
          f"   完成度 {d['tokens_served'] / max(d['tokens_target'], 1):.1%}")
    print(f"  {'cycles':>22} = {d['cycles']}")

    vals = C.load_carbon()["values"]
    off_pts = int(d["trace_offset_h"] * 3600.0 / DT_SIM)
    horizon_pts = int(d["horizon_h"] * 3600.0 / DT_SIM)

    # 口径 1：脚本实际用的（偏移 → 轨迹末尾）
    rem = vals[off_pts:]
    # 口径 2：视界窗口自身（偏移 → 偏移 + H_sim）
    win = vals[off_pts: off_pts + horizon_pts]

    c_mean_code = d.get("carbon_mean")
    print()
    print(f"  {'碳统计口径':<34}{'mean':>10}{'q35':>10}")
    print("  " + "-" * 54)
    print(f"  {'脚本实际用的（偏移→轨迹末尾）':<34}{statistics.fmean(rem):>10.2f}"
          f"{statistics.quantiles(rem, n=100)[34]:>10.2f}")
    print(f"  {'视界窗口自身（偏移→+H_sim）':<34}{statistics.fmean(win):>10.2f}"
          f"{statistics.quantiles(win, n=100)[34]:>10.2f}")
    print(f"  {'产物里记录的 carbon_mean':<34}{c_mean_code:>10.2f}" if c_mean_code else "")
    if c_mean_code and len(win) > 1:
        m_win = statistics.fmean(win)
        print()
        print(f"  → 产物记录的 mean 与**视界窗口**均值相差 "
              f"{c_mean_code - m_win:+.2f}（{(c_mean_code / m_win - 1):+.1%}）")
        print(f"  → 待机碳项 C_standby = P_floor·(H_sim−ON)·c_mean/J_PER_KWH，"
              f"mean 高估 {(c_mean_code / m_win - 1):+.1%} 直接传导到 gCO2/Mtok")

    for sect in ("measured", "projected"):
        v = d[sect]
        print()
        print(f"  [{sect}]")
        for k in ("E_total_J", "E_active_J", "E_idle_J", "on_real_s",
                  "active_s", "duty", "gco2", "J_per_token", "gco2_per_mtok"):
            if k in v:
                print(f"    {k:>14} = {v[k]:,.4f}")
        if "note" in v:
            print(f"    {'note':>14}   {v['note']}")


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
    paths = [Path(a) for a in sys.argv[1:]]
    if not paths:
        paths = sorted((ROOT / "data/results").glob("long_*.json"))
    for p in paths:
        if p.is_file():
            show(p)
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
