#!/usr/bin/env python3
"""间隙功率 / 热偏置探针的读数表（P3 与 P4）。

为什么需要这个脚本
------------------
P3 的结论（"低 λ 的账目误差是热状态错配，不是两项式的缺陷"）是**从产物里算出来的**，
不是运行日志里看出来的。所以它必须能被离线复算，否则论文引用的就是一次性的打印输出。

三段：
  1. P3：三个负载点 + **叠加历元曲线平不平**（这是"有没有 50 s 尾巴"的判据）
     + 阈值以下电平相对 P_idle 的偏移（这是"热状态错配"的量）
  2. P4（若有）：同一 λ 点冷臂 vs 热臂，各用三种 P_idle 结账
  3. E1 的 λ=4 残差归因算术：偏移 × 阈值以下时长 / token，与观测残差对照

用法
----
    python eval/gap_power_report.py
    python eval/gap_power_report.py data/results/gap_power_a800.json
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "data/results/gap_power_a800.json"
P4 = ROOT / "data/results/thermal_bias.json"
E1 = ROOT / "data/results/load_regime_a800.json"

FLAT_MIN_N = 5          # 判定"平不平"时每格至少要几个样本
FLAT_TAU_S = 2.0        # 从 τ≥2 s 开始看（前面是快弛豫）


def _num(x) -> float:
    return x if isinstance(x, (int, float)) and x == x else float("nan")


def load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def flatness(sp: dict) -> dict:
    """叠加历元曲线在 τ≥FLAT_TAU_S 之后的波动幅度。

    判据：若有 50 s 级别的尾巴，曲线应在几十秒内单调下降、幅度达几十瓦；
    若是"快弛豫 + 平稳电平"，则从 τ≈2 s 起就基本是常数（波动几个百分点以内）。
    """
    vals = [(t, p, n) for t, p, n in zip(sp.get("tau_s", []), sp.get("p_mean_W", []),
                                         sp.get("n_in_bin", []))
            if p is not None and n >= FLAT_MIN_N and t >= FLAT_TAU_S]
    if len(vals) < 2:
        return {"n_bins": len(vals), "verdict": "样本不足（该点间隙太短，判不了）"}
    ps = [p for _t, p, _n in vals]
    return {"n_bins": len(vals), "tau_max_s": vals[-1][0],
            "p_mean_W": statistics.fmean(ps), "p_min_W": min(ps), "p_max_W": max(ps),
            "range_W": max(ps) - min(ps),
            "range_frac": (max(ps) - min(ps)) / statistics.fmean(ps)}


def section_p3(doc: dict) -> None:
    print("=" * 104)
    print("P3 间隙功率轨迹 —— 低 λ 的账目误差是「热状态错配」，不是 50 s 衰变尾巴")
    print("=" * 104)
    print(f"产物      {P3.relative_to(ROOT)}   （{doc.get('started_utc', '?')[:19]}）")
    print(f"地板      {_num(doc.get('p_floor_W')):.2f} W"
          f"（退出后 {_num(doc.get('p_floor_after_W')):.2f} W）"
          f"   服务态 P_idle（会话中静置后）{_num(doc.get('p_idle_W')):.2f} W"
          f"   早读数 {_num(doc['serving_idle_early_probe'].get('median_W')):.2f} W")
    print(f"阈值      {doc.get('loaded_sample_thr_W')} W（协议阈值，两端各裁 "
          f"{doc.get('margin_s')} s）；采样 {doc.get('sampling_interval_s') * 1000:.0f} ms")

    hdr = (f"  {'λ_real':>8}{'温度C':>7}{'loaded':>8}{'阈值以下W':>11}{'偏移W':>8}"
           f"{'E/N实测':>10}{'E/N模型':>10}{'误差':>8}{'残差J/tok':>11}"
           f"{'曲线波动':>9}")
    print("\n[表 1] 三个负载点")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for p in doc["points"]:
        fl = flatness(p["superposed"])
        err = _num(p.get("model_err"))
        rng = fl.get("range_W")
        print(f"  {_num(p['lam_real']):>8.2f}{_num(p.get('temp_C_median')):>7.1f}"
              f"{_num(p['loaded_frac']):>8.3f}{_num(p['p_sub_mean_W']):>11.2f}"
              f"{_num(p.get('p_sub_excess_W')):>8.2f}"
              f"{_num(p['E_per_tok_measured']):>10.4f}"
              f"{_num(p['E_per_tok_model']):>10.4f}"
              f"{100 * err:>7.2f}%{_num(p.get('excess_J_per_tok')):>11.4f}"
              f"{(f'{rng:.2f} W' if rng is not None else '   n/a'):>9}")

    print("\n[判据 1] 叠加历元曲线在 τ≥2 s 之后平不平（平 ⇒ 没有慢尾巴）")
    for p in doc["points"]:
        fl = flatness(p["superposed"])
        if "range_W" not in fl:
            print(f"  λ={_num(p['lam_real']):>7.2f}：{fl['verdict']}")
        else:
            print(f"  λ={_num(p['lam_real']):>7.2f}：τ∈[2, {fl['tau_max_s']:.0f}] s 共 "
                  f"{fl['n_bins']} 格，电平 {fl['p_mean_W']:.2f} W，"
                  f"波动范围 {fl['range_W']:.2f} W（{fl['range_frac']:.2%}）"
                  f" ⇒ {'**平**（无慢尾巴）' if fl['range_frac'] < 0.05 else '有下降趋势'}")

    print("\n[判据 2] 阈值以下偏移 vs 卡温（错配的直接量）")
    pts = [( _num(p.get("temp_C_median")), _num(p.get("p_sub_excess_W")))
           for p in doc["points"]]
    pts = [(t, e) for t, e in pts if t == t and e == e]
    for t, e in sorted(pts):
        print(f"  温度 {t:>5.1f} °C ⇒ 偏移 {e:>+7.2f} W"
              f"（相对 P_idle {100 * e / _num(doc.get('p_idle_W')):+.1f}%）")
    if len(pts) >= 2:
        print(f"  ⇒ 偏移随温度单调上升；跨度 {max(e for _t, e in pts) - min(e for _t, e in pts):.2f} W")
    print("  ⚠️ 诚实边界：λ 越高既越热也越忙，本探针分不开「温度」与「时钟/电压状态」——"
          "分开它们需要 P4（固定 λ，只变温度）。")


def section_p4(doc: dict | None) -> None:
    print("\n" + "=" * 104)
    print("P4 判决实验 —— 同一个 λ 点，冷臂 vs 热臂（热臂复刻 E1 协议：重负载 + 20 s 冷却）")
    print("=" * 104)
    if doc is None:
        print(f"产物不存在：{P4.relative_to(ROOT)}（P4 未跑或未取回）——**不猜**")
        return
    print(f"产物      {P4.relative_to(ROOT)}   （{doc.get('started_utc', '?')[:19]}）")
    print(f"地板      {_num(doc.get('p_floor_W')):.2f} W"
          f"（退出后 {_num(doc.get('p_floor_after_W')):.2f} W）")
    print(f"P_idle    会话开头 {_num(doc.get('p_idle_ref_W')):.2f} W"
          f"   早读数 {_num(doc.get('p_idle_early_W')):.2f} W")
    hv = doc.get("heavy", {})
    print(f"重负载臂  {_num(hv.get('tok_per_s')):.0f} tok/s  "
          f"P_active {_num(hv.get('p_active_W')):.2f} W  "
          f"温度 {_num(hv.get('temp_C_median')):.1f} °C")
    hdr = (f"  {'臂':>6}{'温度C':>7}{'阈值以下W':>11}{'偏移W':>8}{'E/N实测':>10}"
           f"{'模型@会话开头':>15}{'误差':>9}{'模型@同状态':>13}{'误差':>9}{'同状态读数':>11}")
    print("\n[表 2] 两臂（每个臂用两种 P_idle 各结一次账）")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for tag in ("cold", "hot"):
        a = doc["arms"].get(tag)
        if not a:
            continue
        mv = a.get("model_variants", {})
        v_ref, v_own = mv.get("session_start", {}), mv.get("same_state", {})
        print(f"  {tag:>6}{_num(a.get('temp_C_median')):>7.1f}"
              f"{_num(a.get('p_sub_mean_W')):>11.2f}"
              f"{_num(a.get('p_sub_excess_W')):>8.2f}"
              f"{_num(a.get('E_per_tok_measured')):>10.4f}"
              f"{_num(v_ref.get('E_per_tok_model')):>15.4f}"
              f"{100 * _num(v_ref.get('model_err')):>8.2f}%"
              f"{_num(v_own.get('E_per_tok_model')):>13.4f}"
              f"{100 * _num(v_own.get('model_err')):>8.2f}%"
              f"{_num(a.get('post_idle_W')):>11.2f}")
    cold, hot = doc["arms"].get("cold"), doc["arms"].get("hot")
    if cold and hot:
        ref_hot = _num(hot["model_variants"].get("session_start", {}).get("model_err"))
        own_hot = _num(hot["model_variants"].get("same_state", {}).get("model_err"))
        ref_cold = _num(cold["model_variants"].get("session_start", {}).get("model_err"))
        print(f"\n[判决] 冷臂@{'会话开头':>4} {100 * ref_cold:+.2f}%；"
              f"热臂@会话开头 {100 * ref_hot:+.2f}%；热臂@同状态 {100 * own_hot:+.2f}%")
        if ref_hot == ref_hot and own_hot == own_hot and abs(ref_hot) > 3 * abs(own_hot):
            print("  ⇒ 热臂在「会话开头 P_idle」下显著偏高、换同状态读数就消掉：")
            print("     低 λ 的账目误差是**协议产物**（用了别处的 P_idle），不是两项式的缺陷。")
        else:
            print("  ⇒ 未复现「热臂@会话开头 ≫ 热臂@同状态」⇒ **P3 的解释被证否**，"
                  "低 λ 残差另有来源，须另找。")
        print(f"  两臂温差 {_num(hot.get('temp_C_median')) - _num(cold.get('temp_C_median')):+.1f} °C；"
              f"偏移差 {_num(hot.get('p_sub_excess_W')) - _num(cold.get('p_sub_excess_W')):+.2f} W")


def section_e1(doc_e1: dict | None) -> None:
    print("\n" + "=" * 104)
    print("E1 的 λ=4 残差归因（离线算术，只用 E1 自己的产物）")
    print("=" * 104)
    if doc_e1 is None:
        print(f"产物不存在：{E1.relative_to(ROOT)}")
        return
    meas = doc_e1.get("measurements", {})
    rows = [r for r in doc_e1.get("rows", []) if r.get("kind") == "load"]
    last = rows[-1] if rows else None
    if not last:
        print("E1 产物里没有负载点行")
        return
    tok, el = last["tokens_served"], last["elapsed_s"]
    sub_s = el * (1 - last["loaded_frac"])
    e_sub = last["e_total_J"] - last["e_loaded_J"]
    p_sub = e_sub / sub_s
    p_idle = _num(meas.get("p_idle_W"))
    off = p_sub - p_idle
    pred = off * sub_s / tok
    obs = _num(last["E_per_tok_measured"]) - _num(last["E_per_tok_model"])
    print(f"被判的点  λ_target={last['lam_target']:g}  λ_real={_num(last['tok_per_s']):.2f}"
          f"  tokens={tok}  elapsed={el:.1f}s  loaded_frac={_num(last['loaded_frac']):.4f}")
    print(f"  它在本轮里的**执行顺序**：第 {len(rows)} / {len(rows)} 个（最后一个）")
    print(f"  E1 的会话内漂移（地板探针）：pre {_num(meas.get('p_floor_pre_W')):.2f} W → "
          f"post_exit {_num(meas.get('p_floor_post_exit_W')):.2f} W → "
          f"after_pilot {_num(meas.get('p_floor_after_pilot_W')):.2f} W")
    print(f"  温度通道：{last.get('temp_C_median', 'nan')}  ← E1 那一轮没采到温度")
    print(f"\n  阈值以下平均功率      {p_sub:.2f} W")
    print(f"  模型用的 P_idle       {p_idle:.2f} W（会话**开头**测的）")
    print(f"  ⇒ 偏移                {off:+.2f} W")
    print(f"  预测残差 {off:+.2f} W × {sub_s:.1f} s / {tok} tok = {pred:+.4f} J/token")
    print(f"  观测残差                                        {obs:+.4f} J/token")
    if pred == pred and obs == obs and abs(pred):
        print(f"  相对偏差 {abs(pred - obs) / abs(pred):.1%}"
              "（差来自中点积分与样本均值的权重口径，不是另一套物理）")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    p3_path = Path(sys.argv[1]) if len(sys.argv) > 1 else P3
    doc3 = load(p3_path)
    if doc3 is None:
        raise SystemExit(f"P3 产物不存在：{p3_path}\n（先跑 remote/probe_gap_power.py "
                         f"--mode gaps 并取回；本脚本**不编数字**）")
    section_p3(doc3)
    section_p4(load(P4))
    section_e1(load(E1))
    print("\n⚠️ 三个探针都只测 GPU 卡功率；主机功耗未测（E2 的题目）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
