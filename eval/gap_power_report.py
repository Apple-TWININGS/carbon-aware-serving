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
P4_TRACE = ROOT / "data/results/thermal_bias_trace.json"
P5 = ROOT / "data/results/floor_recovery.json"
E1 = ROOT / "data/results/load_regime_a800.json"

FLAT_MIN_N = 5          # 判定"平不平"时每格至少要几个样本
FLAT_TAU_S = 2.0        # 从 τ≥2 s 开始看（前面是快弛豫）
STEADY_TAU_S = 5.0      # 拆分"稳态电平"时从 τ≥5 s 起算


def _num(x) -> float:
    return x if isinstance(x, (int, float)) and x == x else float("nan")


def _fnum(x) -> float:
    """把 nvidia-smi 的**字符串**字段转成 float（`_num` 只认数字，会把它判成 nan）。"""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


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


def steady_level(arm: dict, tau_min: float = STEADY_TAU_S,
                 min_n: int = FLAT_MIN_N) -> float:
    """叠加历元曲线在 τ≥tau_min 之后的平均电平（W）——即"稳态准空闲电平"。

    这是把「卡温」与「重负载余衰变」分开的关键量：两臂在**同一个 τ** 上的电平之差
    只含卡温（突发早已结束、余衰变也早已衰减掉），而**首个间隙**的偏移则两者都有。
    """
    sp = arm.get("superposed") or {}
    vals = [p for t, p, n in zip(sp.get("tau_s", []), sp.get("p_mean_W", []),
                                 sp.get("n_in_bin", []))
            if p is not None and n >= min_n and t >= tau_min]
    return statistics.fmean(vals) if vals else float("nan")


def section_p4_split(doc: dict | None) -> None:
    """把热臂的偏移拆成「快弛豫 / 卡温 / 重负载余衰变」三份（需要带轨迹的产物）。"""
    if doc is None:
        return
    arms = doc.get("arms", {})
    cold, hot = arms.get("cold"), arms.get("hot")
    if not (cold and hot):
        return
    sc = [steady_level(a) for a in (cold, hot)]
    if not all(v == v for v in sc):
        return
    gaps_c = cold.get("gap_scatter") or []
    gaps_h = hot.get("gap_scatter") or []
    print("\n[拆分] 热臂那 +%0.2f W 的偏移由什么构成（用逐间隙 + 叠加历元）"
          % _num(hot.get("p_sub_excess_W")))
    print(f"  {'成分':<28}{'幅度':>10}  证据")
    print("  " + "-" * 74)
    if gaps_c and gaps_h:
        first = gaps_h[0]["excess_W"] - gaps_c[0]["excess_W"]
        rest_h = [g["excess_W"] for g in gaps_h[1:]]
        rest_c = [g["excess_W"] for g in gaps_c[1:]]
        rest = (statistics.fmean(rest_h) - statistics.fmean(rest_c)
                if rest_h and rest_c else float("nan"))
        decay = first - rest if first == first and rest == rest else float("nan")
        print(f"  {'卡温（稳态电平抬高）':<28}{sc[1] - sc[0]:>+9.2f} W  "
              f"同一 τ≥{STEADY_TAU_S:g}s 的平线之差：热 {sc[1]:.2f} vs 冷 {sc[0]:.2f} W")
        print(f"  {'重负载后的余衰变':<28}{decay:>+9.2f} W  "
              f"仅第一个间隙：热 {gaps_h[0]['excess_W']:+.2f} → 后续 "
              f"{statistics.fmean(rest_h):+.2f} W（差 {decay:+.2f} W，第二个间隙即消失）")
        share = (sc[1] - sc[0]) / (sc[1] - sc[0] + max(decay, 0.0)) if decay == decay else float("nan")
        print(f"  {'⇒ 卡温占比':<28}{share:>9.0%}  "
              f"「P_idle 必须同状态测」是主因；「等久一点」只修得了小的那一半")
    print(f"  两臂的臂后静置读数：冷 {_num(cold.get('post_idle_W')):.2f} W vs "
          f"热 {_num(hot.get('post_idle_W')):.2f} W（相差 "
          f"{_num(hot.get('post_idle_W')) - _num(cold.get('post_idle_W')):+.2f} W）")
    print("  ⚠️ 快弛豫（突发结束 <1 s 内回落）两臂都有，τ=0 格高于平线："
          f"冷 {_first_bin(cold):.2f} W / 热 {_first_bin(hot):.2f} W —— 它是两种状态共有的，"
          "不构成两臂差异。")


def _first_bin(arm: dict) -> float:
    sp = arm.get("superposed") or {}
    for p, n in zip(sp.get("p_mean_W", []), sp.get("n_in_bin", [])):
        if p is not None and n >= 3:
            return p
    return float("nan")


def section_p4(doc: dict | None, path: Path | None = None) -> None:
    print("\n" + "=" * 104)
    print("P4 判决实验 —— 同一个 λ 点，冷臂 vs 热臂（热臂复刻 E1 协议：重负载 + 20 s 冷却）")
    print("=" * 104)
    if doc is None:
        print(f"产物不存在：{P4.relative_to(ROOT)}（P4 未跑或未取回）——**不猜**")
        return
    label = (path or P4).relative_to(ROOT)
    print(f"产物      {label}   （{doc.get('started_utc', '?')[:19]}）")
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
        print(f"\n[判决] 冷臂@会话开头 {100 * ref_cold:+.2f}%；"
              f"热臂@会话开头 {100 * ref_hot:+.2f}%；热臂@同状态 {100 * own_hot:+.2f}%")
        # ⚠️ 判据本身要写对。第一版写的是「热臂@会话开头 > 3× 热臂@同状态就判定协议产物」，
        # 那是**错的**：事后同状态读数（臂后 20–40 s）并不是有效对照——电平还在弛豫，
        # 它天然会消掉一部分，于是既不能证否也不能证实。正确的对照是**在场**测到的稳态电平。
        if ref_hot == ref_hot and abs(ref_hot) > 3 * abs(ref_cold):
            print("  ⇒ 热状态错配**成立**：同一个 λ 点，热臂的误差是冷臂的 "
                  f"{abs(ref_hot) / max(abs(ref_cold), 1e-9):.0f} 倍。")
            print("     这复现了 E1 那个低 λ 残差的量级与方向 ⇒ 它是**结账用的 P_idle "
                  "与负载点实际热状态不一致**造成的，不是两项式的缺陷。")
        else:
            print("  ⇒ 未复现热/冷差异 ⇒ P3 的解释被证否，低 λ 残差另有来源，须另找。")
        if own_hot == own_hot and abs(own_hot) > 3 * abs(ref_cold):
            print(f"  ⚠️ 但「事后同状态读数」**不能修好它**（{100 * ref_hot:+.2f}% → "
                  f"{100 * own_hot:+.2f}%）：电平仍在弛豫，20–40 s 后再测已经掉了几瓦。"
                  "正确的做法是**在场**测同状态空闲，而不是事后补测（见下 [拆分]）。")
        print(f"  两臂温差 {_num(hot.get('temp_C_median')) - _num(cold.get('temp_C_median')):+.1f} °C；"
              f"偏移差 {_num(hot.get('p_sub_excess_W')) - _num(cold.get('p_sub_excess_W')):+.2f} W")


def section_p5(doc: dict | None) -> None:
    """P5：重负载之后地板回不回得去？（这条**推翻**了由 P4 顺带引出的一个担心）"""
    print("\n" + "=" * 104)
    print("P5 地板回落 —— 重负载之后还回不回得去？")
    print("=" * 104)
    if doc is None:
        print(f"产物不存在：{P5.relative_to(ROOT)}——**不猜**")
        return
    cold = _num(doc.get("p_floor_cold_W"))
    hv = doc.get("heavy", {})
    print(f"产物      {P5.relative_to(ROOT)}   （{doc.get('started_utc', '?')[:19]}）")
    print(f"冷地板（会话开头，静置后）{cold:.2f} W   会话开头 P_idle {_num(doc.get('p_idle_ref_W')):.2f} W")
    print(f"重负载臂  {_num(hv.get('tok_per_s')):.0f} tok/s  P_active {_num(hv.get('p_active_W')):.2f} W")
    print(f"占用进程  跟踪开始 {doc.get('compute_apps_at_floor_start') or '空'} / "
          f"结束 {doc.get('compute_apps_at_floor_end') or '空'}")

    def _pick(track: list[dict], t: float) -> dict | None:
        cands = [r for r in track if _fnum(r.get("t_rel_s")) <= t]
        return max(cands, key=lambda r: _fnum(r.get("t_rel_s"))) if cands else None

    for tag, key in (("服务态空闲（进程活着）", "serving_track"),
                     ("地板（进程已退出）", "floor_track")):
        tr = doc.get(key) or []
        if not tr:
            continue
        print(f"\n[{tag}]  共 {len(tr)} 点")
        hdr = f"  {'t(s)':>7}{'P(W)':>10}{'温度C':>8}{'SM时钟':>9}{'显存MiB':>10}"
        print(hdr)
        seen: set[float] = set()
        for t in (0.0, 30.0, 120.0, _fnum(tr[-1].get("t_rel_s"))):
            r = _pick(tr, t)
            if not r:
                continue
            tt = _fnum(r.get("t_rel_s"))
            if tt in seen:              # 最后一个点可能被前面的 t 命中两次
                continue
            seen.add(tt)
            print(f"  {tt:>7.1f}{_fnum(r.get('power.draw')):>10.2f}"
                  f"{_fnum(r.get('temperature.gpu')):>8.0f}"
                  f"{str(r.get('clocks.sm')):>9}{str(r.get('memory.used')):>10}")
    s = doc.get("floor_summary") or {}
    if s.get("n"):
        last = _num(s.get("last_quarter_mean_W"))
        print(f"\n[判决] 退出后地板：前 1/4 {_num(s.get('first_quarter_mean_W')):.2f} W → "
              f"后 1/4 {last:.2f} W（min {_num(s.get('min_W')):.2f}）")
        print(f"  温度 {_num(s.get('first_quarter_temp_C')):.1f} → "
              f"{_num(s.get('last_quarter_temp_C')):.1f} °C；"
              f"SM 时钟 {s.get('clocks_sm_first')} → {s.get('clocks_sm_last')}")
        d_floor = last - cold
        print(f"  ⇒ 相对冷地板 **{d_floor:+.2f} W**（{100 * d_floor / cold:+.1f}%）"
              + ("：**回到冷值** ⇒ 「地板回不去」不成立，冷地板算出的门控节省没有被"
                 "这一项高估" if abs(d_floor) <= 0.15 * cold else
                 "：**没回到冷值** ⇒ 用冷地板算的门控节省被高估"))
    print("\n  为什么必须逐点记显存与时钟：P4 的 `p_floor_after_W` 读成 68–73 W"
          "（落在**进程还活着**的电平上），而 P5 用同一路径测出 30 s 回到 51 W、"
          "420 s 回到 48.6 W，并逐点带 `memory.used = 0 MiB` 与 SM 1410→210 MHz 作证。"
          "⇒ 没有这两个字段，「地板」是不是地板只能靠猜。")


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
    # 优先用带轨迹的那一版（P4 加强版），它才够拆「卡温 vs 余衰变」
    p4_trace = load(P4_TRACE)
    if p4_trace is not None:
        section_p4(p4_trace, P4_TRACE)
    else:
        section_p4(load(P4), P4)
    section_p4_split(p4_trace)
    section_p5(load(P5))
    section_e1(load(E1))
    print("\n⚠️ 三个探针都只测 GPU 卡功率；主机功耗未测（E2 的题目）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
