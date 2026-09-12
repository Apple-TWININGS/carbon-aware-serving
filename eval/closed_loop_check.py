"""对照闭环实测与模型预测，并修正模型里被实测暴露的一个缺陷。

闭环暴露的模型缺陷
------------------
`eval/scale_to_zero.py` 把 ON 窗口时长写成

    w = λ·S / thr                       （只含"服务时间"）

**漏掉了冷启动本身占用的时间**。真实 ON 窗口是

    w = T_cold + λ·S / thr

在冷启动 11.55 s、窗口间隔数小时的配置下，冷启动占 ON 窗口的大头，于是
待机时长被高估、模型给出的能耗偏低。闭环实测把这个差距量化了出来。

两类待机必须分清
----------------
  duty cycle     容器内可做到：销毁 CUDA 上下文 → 待机 45.67 W
  scale-to-zero  需要释放实例 → 待机 ≈ 0 W（**容器内无法验证**）

闭环只能跑到前者，因此：

  · 闭环实测 → 验证 duty cycle 通道
  · 减掉待机能耗 → 得到 scale-to-zero 的**外推**（不是实测，必须标注）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

J_PER_KWH = 3.6e6


def corrected_duty_model(*, lam: float, spacing_s: float, t_cold: float,
                         p_floor: float, p_active: float, thr: float,
                         e_cold: float) -> dict:
    """含冷启动时长的占空比模型（修正后的口径）。"""
    t_serve = lam * spacing_s / thr
    on_s = min(t_cold + t_serve, spacing_s)
    off_s = max(spacing_s - on_s, 0.0)
    tokens = lam * spacing_s
    e_on = p_active * on_s + e_cold
    e_off = p_floor * off_s
    return {"on_s": on_s, "off_s": off_s, "t_serve_s": t_serve,
            "on_fraction": on_s / spacing_s,
            "off_fraction": off_s / spacing_s,
            "tokens": tokens,
            "E_on_J": e_on, "E_off_J": e_off, "E_total_J": e_on + e_off,
            "J_per_token": (e_on + e_off) / max(tokens, 1e-9),
            "J_per_token_no_standby": e_on / max(tokens, 1e-9)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "data/results/closed_loop_a800.json"))
    ap.add_argument("--sweep", default=str(ROOT / "data/results/sweep_ext_a800.json"))
    args = ap.parse_args()

    p = Path(args.run)
    if not p.exists():
        raise SystemExit(f"缺少闭环产物 {p.relative_to(ROOT)}")
    d = json.loads(p.read_text(encoding="utf-8"))

    print("=" * 78)
    print(f"闭环实测 vs 模型预测 —— 策略 {d['policy']}")
    print("=" * 78)
    print(f"  模拟视界 {d['horizon_h']:.0f}h  λ={d['lam']:.1f} tok/s  "
          f"压缩 {d['compression']:.0f}×  真实 {d['real_s']:.0f}s")
    print(f"  服务 {d['tokens_served']} / 目标 {d['tokens_target']:.0f} token，"
          f"{d['cycles']} 个窗口")

    C = d["compression"]
    H_sim = d["horizon_h"] * 3600.0
    cyc = d["cycle_detail"]
    on_real = sum(c["real_s"] for c in cyc)
    if len(cyc) >= 2:
        import statistics
        spacing = statistics.median(
            b["sim_start"] - a["sim_start"] for a, b in zip(cyc, cyc[1:]))
    else:
        spacing = H_sim
    carbon_wake = [c["carbon_at_wake"] for c in cyc]
    print(f"  窗口间隔（中位）{spacing / 3600:.2f} 模拟小时；"
          f"ON 真实总时长 {on_real:.1f}s")
    print(f"  唤醒碳强度 {carbon_wake}（轨迹均值 {d['carbon_mean']:.1f}，"
          f"阈值 {d['carbon_threshold']:.1f}）")

    p_floor = C.POWER_STATES_W["floor_W"] if False else None
    from eval import canonical as CAN
    p_floor = CAN.POWER_STATES_W["floor_W"]

    # ---- 正确的折算 ----
    # 关键：压缩不改变**真实**的 ON 时长（冷启动就是 11.55 秒），
    # 但它让同样长度的 ON 覆盖 C 倍的模拟时间。因此待机时长
    # **不能**用「实测待机 × C」推，那会低估：
    #   实测待机 × C = (H_sim/C − ON_real) × C = H_sim − ON_real×C
    # 而真实部署是 H_sim − ON_real。两者差 ON_real×(C−1)。
    e_active = d["measured"]["E_active_J"]
    e_idle_measured = d["measured"]["E_idle_J"]
    e_idle_wrong = e_idle_measured * C                      # 原脚本的做法
    e_idle_right = p_floor * max(H_sim - on_real, 0.0)      # 正确
    tokens = d["tokens_served"]
    c_mean = d["carbon_mean"]
    g_active = d["projected"]["gco2"] - d["projected"]["E_idle_J"] * c_mean / J_PER_KWH
    proj_wrong = (e_active + e_idle_wrong) / tokens
    proj_right = (e_active + e_idle_right) / tokens
    g_right = (g_active + e_idle_right * c_mean / J_PER_KWH) / tokens * 1e6

    print(f"\n  {'口径':<26}{'J/token':>11}{'gCO2/1Mtok':>13}")
    print("  " + "-" * 50)
    print(f"  {'闭环实测(压缩内)':<26}{d['measured']['J_per_token']:>11.4f}"
          f"{d['measured']['gco2_per_mtok']:>13.2f}")
    print(f"  {'折算·原公式(错)':<26}{proj_wrong:>11.4f}"
          f"{d['projected']['gco2_per_mtok']:>13.2f}   ← 低估待机 "
          f"{e_idle_right / max(e_idle_wrong, 1e-9):.2f}×")
    print(f"  {'折算·修正后':<26}{proj_right:>11.4f}{g_right:>13.2f}")

    # ---- 修正后的模型预测（同一场景，单位统一到真实秒）----
    from eval.elasticity import interp, load_sweep
    sweep = load_sweep(Path(args.sweep))
    pb = interp(sweep["points"], sweep["points"][-1]["batch"])
    t_cold = CAN.WAKE_TIERS["L0_fresh"]["T_s"]
    e_cold = CAN.WAKE_TIERS["L0_fresh"]["E_extra_J"]
    per_cycle_tok = (d["tokens_served"] / max(len(cyc), 1))
    t_serve = per_cycle_tok / pb["tok_per_s"]
    on_model = t_cold + t_serve
    e_on_cycle = pb["load_W"] * on_model + e_cold
    e_off_cycle = p_floor * max(spacing - on_model, 0.0)
    model_jtok = (e_on_cycle + e_off_cycle) / per_cycle_tok
    print(f"  {'模型(含冷启动时长)':<26}{model_jtok:>11.4f}")
    print(f"\n  修正后实测/模型 = {proj_right / model_jtok:.3f}"
          f"（误差 {(proj_right / model_jtok - 1):+.1%}）")
    print(f"  模型 ON = {on_model:.1f}s/周期（冷启动 {t_cold:.2f}s + 服务 "
          f"{t_serve:.2f}s），间隔 {spacing:.0f}s")

    # ---- scale-to-zero 外推 ----
    print("\n" + "=" * 78)
    print("scale-to-zero 外推（**不是实测**：容器内无法释放实例）")
    print("=" * 78)
    no_sb = e_active / tokens
    g_act = g_active / tokens * 1e6
    print(f"  duty cycle 实测（待机 {p_floor:.2f} W）: "
          f"{proj_right:.4f} J/token, {g_right:.2f} gCO2/1Mtok")
    print(f"  外推（standby→0）                    : "
          f"{no_sb:.4f} J/token, {g_act:.2f} gCO2/1Mtok")
    print(f"\n  容器内能验证的上限就是 duty cycle：销毁 CUDA 上下文把待机压到")
    print(f"  {CAN.CONTEXT_FLOOR_W:.2f} W（残余仅 {CAN.CONTEXT_RESIDUAL_W:.2f} W）。")
    print(f"  真正的 scale-to-zero 需要释放实例（待机遇 0），"
          f"那要云控制台/API，**无法从容器内完成**——")
    print(f"  这是本工作如实标注的最后一个缺口。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
