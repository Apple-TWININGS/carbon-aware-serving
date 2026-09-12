"""把闭环产物的折算口径更正补进去，保留原始观测以便审计。

背景：第一版 `serve_closed_loop.py` 的折算公式是「实测待机能耗 × C」，被闭环实测
证否——它等价于 H_sim − ON_real×C，而真实部署是 H_sim − ON_real，
本配置下低估待机 1.48×。

按本仓库的惯例：**原始观测保留不动**（`projected` 原样留作审计），
另加 `projected_corrected` 并注明口径。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

J_PER_KWH = 3.6e6
P = ROOT / "data/results/closed_loop_a800.json"


def main() -> int:
    d = json.loads(P.read_text(encoding="utf-8"))
    Cx = d["compression"]
    H_sim = d["horizon_h"] * 3600.0
    on_real = sum(c["real_s"] for c in d["cycle_detail"])
    tokens = d["tokens_served"]
    e_active = d["measured"]["E_active_J"]
    c_mean = d["carbon_mean"]
    floor = C.POWER_STATES_W["floor_W"]

    e_idle_wrong = d["measured"]["E_idle_J"] * Cx
    e_idle_right = floor * max(H_sim - on_real, 0.0)
    g_active = d["projected"]["gco2"] - d["projected"]["E_idle_J"] * c_mean / J_PER_KWH
    g_right = g_active + e_idle_right * c_mean / J_PER_KWH

    d["projected"]["formula"] = "E_idle_measured × C（已证否）"
    d["projected"]["why_wrong"] = (
        "等价于 H_sim − ON_real×C，而真实部署是 H_sim − ON_real；"
        f"本配置下低估待机 {e_idle_right / e_idle_wrong:.2f}×。"
        "根因：压缩不改变真实的 ON 时长（冷启动就是 11.55 秒），"
        "但它让同样长度的 ON 覆盖 C 倍的模拟时间，故 ON 不该被缩放。"
    )
    d["projected_corrected"] = {
        "E_total_J": e_active + e_idle_right,
        "E_active_J": e_active,
        "E_idle_J": e_idle_right,
        "gco2": g_right,
        "on_real_s": on_real,
        "J_per_token": (e_active + e_idle_right) / tokens,
        "gco2_per_mtok": g_right / tokens * 1e6,
        "formula": "E_idle = P_floor × (H_sim − ON_real)；ON_real 不随压缩缩放",
        "note": "待机按视界倒推；ON_real 取实测各周期真实时长之和",
    }
    P.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")

    v = d["projected_corrected"]
    print(f"[patch] {P.relative_to(ROOT)}")
    print(f"  projected（原始，已证否）: {d['projected']['J_per_token']:.4f} J/token, "
          f"{d['projected']['gco2_per_mtok']:.2f} gCO2/1Mtok")
    print(f"  projected_corrected      : {v['J_per_token']:.4f} J/token, "
          f"{v['gco2_per_mtok']:.2f} gCO2/1Mtok")
    print(f"  低估倍数 {e_idle_right / e_idle_wrong:.2f}×")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
