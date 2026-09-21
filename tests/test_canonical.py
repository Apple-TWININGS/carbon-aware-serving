"""守卫 `eval/canonical.py` 的口径一致性。

这些测试的存在理由：本仓库此前把同一批数字手抄在多处，口径修正只改了其中一两处，
于是 `README` 说 full=178.1 W 而回放脚本说 189.36 W，两者都自称「实测」。

因此关键测试是 `test_load_phase_matches_raw_logs`：它**从原始功耗日志重算**负载段
均值，与 `canonical.LOAD_PHASE_RAW_W` 比对。任何一次口径漂移或手抄错误都会让它变红。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402


def loaded_mean(path: Path, thr: float = C.IDLE_THR_RAW_W) -> float:
    """从原始功耗日志重算「负载段均值」。"""
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    key = next(k for k in rows[0] if "power" in k.lower())
    p = [float(r[key]) for r in rows if r.get(key) not in (None, "")]
    loaded = [v for v in p if v >= thr]
    assert loaded, f"{path.name}: 没有样本超过 {thr} W"
    return sum(loaded) / len(loaded)


@pytest.mark.parametrize("mode,path", [
    ("full", C.P_FULL_LOG),
    ("bridge", C.P_BRIDGE_LOG),
])
def test_load_phase_matches_raw_logs(mode: str, path: Path) -> None:
    """负载段均值必须能从原始日志重算出来（0.01 W 容差）。

    **这里不能 skip。** 两条日志都已入库，因此「文件不在本机」只可能意味着
    检出不完整或有人删了证据——那是**失败**，不是可跳过的情形。
    在 CI 上静默跳过，等于这个守卫根本不存在。
    """
    if not path.exists():
        pytest.fail(
            f"原始功耗日志缺失: {path}——它已入库，缺了说明检出不完整或证据被删"
        )
    recomputed = loaded_mean(path)
    assert recomputed == pytest.approx(C.LOAD_PHASE_RAW_W[mode], abs=0.01), (
        f"{mode}: canonical 写的是 {C.LOAD_PHASE_RAW_W[mode]:.2f} W，"
        f"但 {path.name} 重算是 {recomputed:.2f} W"
    )


def test_calibrated_is_raw_over_cal() -> None:
    for mode, raw in C.LOAD_PHASE_RAW_W.items():
        assert C.LOAD_PHASE_CAL_W[mode] == pytest.approx(raw / C.CAL, rel=1e-12)


def test_energy_per_token_is_power_over_throughput() -> None:
    for mode in C.LOAD_PHASE_RAW_W:
        expect = C.LOAD_PHASE_CAL_W[mode] / C.THROUGHPUT_TOK_S[mode]
        assert C.ENERGY_PER_TOKEN_J[mode] == pytest.approx(expect, rel=1e-12)
    # 关键结论：负载段校正后 bridge 每 token 更耗能
    assert C.BRIDGE_ENERGY_PENALTY > 0, "bridge 应比 full 每 token 更耗能"
    assert C.BRIDGE_ENERGY_PENALTY == pytest.approx(0.098, abs=0.005)


def test_load_phase_differs_from_superseded_window_mean() -> None:
    """负载段口径必须真的不同于被取代的全窗均值，否则「修正」是假的。"""
    assert C.LOAD_PHASE_CAL_W["full"] != pytest.approx(
        C.SUPERSEDED["power.full_window_mean_calibrated_W"]["value"], abs=0.5)
    assert C.LOAD_PHASE_CAL_W["bridge"] != pytest.approx(
        C.SUPERSEDED["power.bridge_window_mean_calibrated_W"]["value"], abs=0.5)


def test_superseded_entries_are_complete() -> None:
    """每条被取代的值都要注明取代者与原因，否则审计不了。"""
    assert C.SUPERSEDED, "SUPERSEDED 不应为空"
    for key, entry in C.SUPERSEDED.items():
        for field in ("value", "replaced_by", "why"):
            assert entry.get(field) not in (None, ""), f"{key} 缺 {field}"


def test_idle_baselines_are_distinct_and_ordered() -> None:
    """四个空闲口径必须互不相同，且物理上自洽（有上下文 > 无上下文）。"""
    s = C.POWER_STATES_W
    assert s["floor_W"] < s["idle_context_W"], "无上下文应低于有上下文"
    assert s["floor_W"] < s["idle_serving_W"]
    assert s["idle_prectx_W"] < s["idle_serving_W"], (
        "pre-context 空闲低于服务态空闲；若相等说明测量没区分这两个状态"
    )
    assert len(set(s.values())) == len(s), "四个空闲口径不应有重复值"


def test_lever_batch_dominates_everything_else() -> None:
    """A 部分的核心断言：batch 是一阶杠杆，其余旋钮都在 ±15% 内。"""
    r = C.lever_ranges()
    assert "batch" in r
    assert r["batch"] > 50, f"batch 动态范围应远超其它旋钮，实测 {r['batch']:.1f}×"
    for name, factor in r.items():
        if name == "batch":
            continue
        assert abs(factor - 1.0) < 0.20, (
            f"{name} 声称是小杠杆，但实测 {factor:.3f}× 偏离 1 超过 20%"
        )


def test_throughput_penalty_uses_the_measured_artifact() -> None:
    """吞吐惩罚必须以**同会话实测产物**为准，而不是那对没有凭证的引用值。

    为什么改掉原来那条: 它断言的是 `1 - 43.5/49.9 == 12.8%` —— 而
    REPRODUCIBILITY.md §5 自己写着 bridge 的 43.5「没有任何测量产物」。
    **守卫守住了假数，比不守更糟**: 它会让下一个人以为这个值有证据支持。
    现在改为: 惩罚从 data/results/bridge_vs_full.json 现算，并要求它显著不同于旧值。
    """
    s = C.bridge_vs_full()["summary"]
    for ctx in ("256", "2048"):
        drop = 1 - s[ctx]["triton"]["tok_per_s_median"] / s[ctx]["full"]["tok_per_s_median"]
        assert 0.30 < drop < 0.36, (
            f"ctx={ctx} 的实测吞吐惩罚 {drop:.4f} 不在 REPRODUCIBILITY §5 记录的区间内"
            "（文档: −32.6% ~ −33.0%）")
    assert C.bridge_throughput_penalty(2048) == pytest.approx(0.326, abs=0.01)
    assert C.bridge_energy_per_token_penalty(256) == pytest.approx(0.214, abs=0.01)
    assert C.bridge_energy_per_token_penalty(2048) == pytest.approx(0.314, abs=0.01)
    # 旧引用值必须与实测值**明显不同**, 否则这条守卫就没有意义
    assert C.LEGACY_THROUGHPUT_PENALTY < 0.20 < C.bridge_throughput_penalty(2048)


def test_referenced_throughput_artifact_is_committed() -> None:
    """吞吐实测凭证必须真的在库里（曾躺在仓库之外，是本仓库最贵的一次断链）。"""
    assert C.P_BRIDGE_VS_FULL.exists(), (
        "缺少 %s —— 这份凭证曾长期不在库内，导致 canonical 只能引用一个无产物的值"
        % C.P_BRIDGE_VS_FULL.relative_to(C.ROOT))


def test_new_wake_artifacts_exist() -> None:
    for p in (C.P_WAKE_VARIANTS, C.P_WAKE_FAST):
        assert p.exists(), f"缺少唤醒凭据 {p.relative_to(ROOT)}"
    for name in ("power_cap_a800.json", "capability_probe_a800.json"):
        p = ROOT / "data/results" / name
        assert p.exists(), f"缺少 {name}"


def test_artifacts_exist() -> None:
    for p in (C.P_TRACE, C.P_SWEEP, C.P_STATES, C.P_WAKE, C.P_CONS, C.P_CURVE):
        assert p.exists(), f"缺少产物 {p.relative_to(ROOT)}（复现凭据必须入库）"
    cold = ROOT / "data/results/coldstart_a800.json"
    assert cold.exists(), "缺少冷启动凭据（σ→1 通道的全部依据）"


def test_wake_tiers_are_ordered_and_consistent() -> None:
    """三层唤醒的 T 与 E 必须单调：保留得越多，醒来越快越省。"""
    t = C.WAKE_TIERS
    assert t["L2_sleeper"]["T_s"] < t["L1_inproc"]["T_s"] < t["L0_fresh"]["T_s"]
    assert (t["L2_sleeper"]["E_extra_J"] < t["L1_inproc"]["E_extra_J"]
            < t["L0_fresh"]["E_extra_J"])


def test_wake_tiers_match_their_artifacts() -> None:
    """canonical 里的分层常量必须能从凭据文件重算出来。"""
    import json

    d = json.loads(C.P_WAKE_VARIANTS.read_text(encoding="utf-8"))
    rs = sorted(r["wall_s"] for r in d["runs"] if r["variant"] == "nvme_cold")
    assert rs, "凭据里没有 nvme_cold 行"
    t_med = rs[len(rs) // 2]
    assert t_med == pytest.approx(C.WAKE_TIERS["L0_fresh"]["T_s"], abs=0.05), (
        f"L0 fresh 的 T_cold 应为 {t_med:.2f}s，canonical 写的是 "
        f"{C.WAKE_TIERS['L0_fresh']['T_s']}"
    )

    f = json.loads(C.P_WAKE_FAST.read_text(encoding="utf-8"))
    ws = sorted(c["wake_s"] for c in f["cycles"])
    assert ws, "fast_wake 凭据里没有周期"
    assert ws[len(ws) // 2] == pytest.approx(
        C.WAKE_TIERS["L2_sleeper"]["T_s"], abs=0.05)


def test_coldstart_decomposition_sums_to_total() -> None:
    """阶段分解必须与实测总时间吻合，否则分解是编的。"""
    total = C.WAKE_TIERS["L0_fresh"]["T_s"]
    s = sum(C.COLDSTART_PHASES_S.values())
    assert s == pytest.approx(total, abs=0.15), (
        f"阶段之和 {s:.2f}s 与总时间 {total:.2f}s 不符"
    )
    # 与 GPU 直接相关的部分必须是少数 —— 这是 sleeper 形态成立的全部依据
    gpu = C.COLDSTART_PHASES_S["cuda_context"]
    assert gpu / total < 0.05, (
        f"CUDA 上下文占 {gpu / total:.1%}，若它变大则 sleeper 的立论需要重写"
    )


def test_sleeper_is_not_better_at_every_budget() -> None:
    """sleeper 只在 D ≥ T_cold(fresh) 时最优；低于它，短唤醒反而更耗能。

    这是本工作一个反直觉的结论，因此必须有测试钉住，避免被后续改动无声抹平。
    """
    sys.path.insert(0, str(ROOT))
    from eval.wake_tiers import best_tier, load_tiers

    tiers = load_tiers()
    if len(tiers) < 3:
        pytest.skip("缺少三层唤醒凭据")
    lam = 4.0
    # 大预算：sleeper 应胜出
    big = best_tier(tiers, 300.0, lam)
    assert big["id"] == "L2_sleeper", f"D=300s 时最优应为 sleeper，实测 {big['id']}"
    # 零预算：sleeper 不应胜出（短唤醒把能量压进更短时间）
    zero = best_tier(tiers, 0.0, lam)
    assert zero["id"] != "L2_sleeper", (
        "D=0 时 sleeper 不应最优——若它最优，说明 E/T 的反转关系没被捕捉"
    )


def test_context_residual_invalidates_the_sleeper_tier() -> None:
    """sleeper 层级被实测推翻：CUDA 上下文残余无法在进程内回收。

    这是本工作第 4 次「工具的失败/假设被当成世界的属性」——前三次是静默的，
    这一次是一个**设计假设**被测量直接证否。必须由测试钉住，
    否则后续改动可能把 L2 重新当成有效的 σ 层级。
    """
    assert C.WAKE_TIERS["L2_sleeper"]["sigma_valid"] is False, (
        "L2 sleeper 对 σ 框架无效（持有 CUDA 上下文，待机 66 W 而非地板）"
    )
    assert C.WAKE_TIERS["L0_fresh"]["sigma_valid"] is True
    assert C.CONTEXT_RESIDUAL_W > 15.0, (
        f"上下文残余仅 {C.CONTEXT_RESIDUAL_W:.2f} W，若这么小则 sleeper 可能有效，"
        f"该结论需重测"
    )
    # 只有进程退出才能回到地板
    assert C.CONTEXT_FLOOR_W < 50.0


def test_closed_loop_model_matches_measurement() -> None:
    """闭环实测必须与模型吻合（±15%），否则模型不能用。

    这是论文 §7.1 承认的「未做端到端闭环部署」缺口的补丁：
    模型不再只是从参数导出，而是与真跑的服务对过账。
    """
    import json

    p = ROOT / "data/results/closed_loop_a800.json"
    if not p.exists():
        pytest.skip("缺少闭环凭据")
    d = json.loads(p.read_text(encoding="utf-8"))
    C_ = d["compression"]
    H_sim = d["horizon_h"] * 3600.0
    on_real = sum(c["real_s"] for c in d["cycle_detail"])
    e_active = d["measured"]["E_active_J"]
    tokens = d["tokens_served"]

    floor = C.POWER_STATES_W["floor_W"]
    e_idle = floor * max(H_sim - on_real, 0.0)
    measured_jtok = (e_active + e_idle) / tokens

    from eval.elasticity import interp, load_sweep
    sweep = load_sweep(ROOT / "data/results/sweep_ext_a800.json")
    pb = interp(sweep["points"], sweep["points"][-1]["batch"])
    per_cycle = tokens / max(len(d["cycle_detail"]), 1)
    t_cold = C.WAKE_TIERS["L0_fresh"]["T_s"]
    e_cold = C.WAKE_TIERS["L0_fresh"]["E_extra_J"]
    on_model = t_cold + per_cycle / pb["tok_per_s"]
    spacing = 8193.0
    model_jtok = (pb["load_W"] * on_model + e_cold
                  + floor * max(spacing - on_model, 0.0)) / per_cycle

    err = measured_jtok / model_jtok - 1
    assert abs(err) < 0.15, (
        f"闭环实测 {measured_jtok:.3f} J/token 与模型 {model_jtok:.3f} 相差 "
        f"{err:+.1%}，超出 ±15%"
    )


def test_compression_projection_formula() -> None:
    """压缩折算必须用 P_floor×(H_sim−ON_real)，不能用「实测待机×C」。

    后者是第一版的写法，被闭环实测证否：两者相差 ON_real×(C−1)，
    本配置下低估待机 1.48×。这条测试防止公式回退。
    """
    import json

    p = ROOT / "data/results/closed_loop_a800.json"
    if not p.exists():
        pytest.skip("缺少闭环凭据")
    d = json.loads(p.read_text(encoding="utf-8"))
    C_ = d["compression"]
    H_sim = d["horizon_h"] * 3600.0
    on_real = sum(c["real_s"] for c in d["cycle_detail"])
    e_idle_measured = d["measured"]["E_idle_J"]
    e_active = d["measured"]["E_active_J"]
    tokens = d["tokens_served"]
    floor = C.POWER_STATES_W["floor_W"]

    wrong = e_idle_measured * C_
    right = floor * max(H_sim - on_real, 0.0)
    assert right > wrong * 1.2, (
        f"正确公式 {right:.0f} J 与错误公式 {wrong:.0f} J 应显著不同——"
        f"若接近，说明该场景下压缩失真不大，本测试失去意义"
    )
    # 原始观测保留，更正块必须存在且注明口径
    assert d["projected_corrected"]["formula"].startswith("E_idle = P_floor"), (
        "更正块必须写明公式，否则读者无法判断用的是哪个口径"
    )
    assert d["projected_corrected"]["J_per_token"] == pytest.approx(
        right / tokens + e_active / tokens, rel=1e-6)
    assert d["projected"]["why_wrong"], "被证否的旧口径必须在产物里说明原因"


def test_remote_floor_constants_match_canonical() -> None:
    """**所有**远端脚本里的地板常量必须与 canonical 一致。

    远端脚本无法 import 本地 canonical，只能写常量。这类「远程副本」正是本仓库
    反复漂移的来源——一次自检发现 4 个脚本仍写着 48.53，而 canonical 已是 45.67：

        remote/measure_coldstart.py            def energy(..., floor_W = 48.53)
        remote/measure_coldstart_variants.py   FLOOR_W = 48.53
        remote/measure_fast_wake.py            FLOOR_W = 48.53
        remote/measure_wake_cost.py            floor = 48.53

    单点守卫（只查 serve_closed_loop.py）抓不到它们，所以这里改成**扫整个 remote/**。
    每个脚本各自测自己的地板才是彻底做法，但在那之前至少要让它们不许互相矛盾。
    """
    import re

    expect = C.POWER_STATES_W["floor_W"]
    # 覆盖四种写法：FLOOR_W = x / floor_W = x / floor = x / floor_W: float = x
    # ⚠️ 第一版漏了裸 `floor`（measure_wake_cost.py 用的是这个名字），
    # 于是计数断言先于不匹配断言触发——反向对照红了，但红在错的地方。
    pat = re.compile(r"(?:^\s*(?:FLOOR_W|floor_W|floor)\s*=\s*"
                     r"|floor_W:\s*float\s*=\s*)([\d.]+)", re.MULTILINE)
    checked = 0
    bad: list[str] = []
    for p in sorted((ROOT / "remote").glob("*.py")):
        src = p.read_text(encoding="utf-8")
        for m in pat.finditer(src):
            checked += 1
            v = float(m.group(1))
            if abs(v - expect) > 1e-6:
                line = src[:m.start()].count("\n") + 1
                bad.append(f"  {p.name}:{line}  {m.group(1)}  (canonical {expect})")
    assert checked >= 5, (
        f"只匹配到 {checked} 处地板常量（应 ≥5），正则可能失效了——"
        f"**守卫失效比守卫报错更危险**，所以这里用计数兜底"
    )
    assert not bad, "远端脚本的地板常量与 canonical 不一致：\n" + "\n".join(bad)


# 其它必须与 canonical 保持一致的物理量：(显示名, 期望值, 正则——**必须带一个捕获组**)
PHYSICAL_DUPLICATES: list[tuple[str, float, str]] = [
    ("服务态空闲 W", C.POWER_STATES_W["idle_serving_W"],
     r"^\s*(?:DEFAULT_IDLE|idle_W)\s*=\s*([\d.]+)"),
    ("地板 W", C.POWER_STATES_W["floor_W"],
     r"^\s*(?:DEFAULT_PSLEEP|floor|FLOOR_W)\s*=\s*([\d.]+)"),
    ("full 吞吐 tok/s", C.THROUGHPUT_TOK_S["full"],
     r"^\s*(?:FULL_TPS|TPS_FULL)\s*[,=]\s*([\d.]+)"),
    ("bridge 吞吐 tok/s", C.THROUGHPUT_TOK_S["bridge"],
     r"^\s*(?:DSA_TPS|TPS_BRIDGE)\s*[,=]\s*([\d.]+)"),
    ("功耗计校准", C.CAL, r"^\s*CAL\s*=\s*([\d.]+)"),
]


def test_physical_duplicates_match_canonical() -> None:
    """扫描仓库里「同一物理量的第二份拷贝」，逐类与 canonical 比对。

    这是 scripts/audit_hardcoded.py 的**可执行版本**：审计器可以随时跑、给人看，
    但只有测试才能保证它每次都被跑。

    为什么值得守：本会话已因这类重复出过至少四次事故——
      · 地板常量脚本写 45.67、canonical 写 48.53 → 闭环折算差 24.9 gCO2/1Mtok
      · `DEFAULT_PSLEEP = 48.53` 在 flexibility_curve.py 里留了很久，那是废弃值
      · 审计脚本在建立 CUDA 上下文前测空闲 → Δe 被高估 17%
      · 文档里的旧数字被手抄到 4 处，修正只改了一两处
    """
    import re

    bad: list[str] = []
    checked = 0
    for label, expect, pattern in PHYSICAL_DUPLICATES:
        pat = re.compile(pattern, re.MULTILINE)
        for d in ("eval", "remote", "scripts", "casb"):
            for p in sorted((ROOT / d).rglob("*.py")):
                if "__pycache__" in str(p) or p.name == "canonical.py":
                    continue
                src = p.read_text(encoding="utf-8")
                for m in pat.finditer(src):
                    checked += 1
                    got = float(m.group(1))
                    if abs(got - expect) > 1e-6:
                        line = src[:m.start()].count("\n") + 1
                        bad.append(f"  [{label}] {p.relative_to(ROOT)}:{line}  "
                                   f"{got}  (canonical {expect})")
    assert checked >= 6, (
        f"只匹配到 {checked} 处物理量副本（应 ≥6）——正则失效会让这条守卫静默变空"
    )
    assert not bad, "物理量与 canonical 不一致：\n" + "\n".join(bad)


def test_closed_loop_constants_match_artifacts() -> None:
    """canonical 的闭环常量必须与两个凭据文件一致（防止手抄漂移）。"""
    import json

    a = ROOT / "data/results/cl_duty_a800.json"
    b = ROOT / "data/results/cl_stz_a800.json"
    if not (a.exists() and b.exists()):
        pytest.skip("缺少闭环对照凭据")
    for key, path in (("always_on_duty", a), ("scale_to_zero", b)):
        d = json.loads(path.read_text(encoding="utf-8"))
        want = C.CLOSED_LOOP[key]
        assert len(d["cycle_detail"]) == want["cycles"], f"{key} 窗口数不符"
        assert d["tokens_served"] == want["tokens"], f"{key} token 数不符"
        got = [round(c["carbon_at_wake"]) for c in d["cycle_detail"]]
        assert got == want["wake_carbon"], f"{key} 唤醒碳强度不符：{got}"
        assert d["projected"]["gco2_per_mtok"] == pytest.approx(
            want["gco2_per_mtok"], abs=0.5), f"{key} gCO2/1Mtok 不符"


def test_closed_loop_policies_actually_differ() -> None:
    """两个策略必须跑出**不同**的结果——否则对照没有判别力。

    这是被真实 bug 教训过的：第一版用「pending<=0 时重置 oldest_sim」近似最老请求年龄，
    但 worker 执行期间到达的 token 让 pending 永不归零，age 退化成"已过时间"，
    `age >= deadline` 在截止期后永久为真，碳感知策略被静默降级成碳盲策略——
    两次运行**逐周期完全相同**。靠"结果一模一样"才发现。

    另一层：固定视界也会让对照退化（愿意等待的策略服务更少 token）。
    因此还要求两个策略的完成率都足够高。
    """
    import json

    a = ROOT / "data/results/cl_duty_a800.json"
    b = ROOT / "data/results/cl_stz_a800.json"
    if not (a.exists() and b.exists()):
        pytest.skip("缺少闭环对照凭据")
    da = json.loads(a.read_text(encoding="utf-8"))
    db = json.loads(b.read_text(encoding="utf-8"))

    wa = [round(c["carbon_at_wake"]) for c in da["cycle_detail"]]
    wb = [round(c["carbon_at_wake"]) for c in db["cycle_detail"]]
    assert wa != wb, (
        f"两个策略的唤醒序列完全相同 {wa}——碳感知没有生效，对照无判别力"
    )
    # 两者都必须服务掉绝大部分 arrival，否则 gCO2/token 不可比
    for d in (da, db):
        done = d["tokens_served"] / d["tokens_target"]
        assert done > 0.90, (
            f"{d['policy']} 只服务了 {done:.1%}，低于 90%——"
            f"固定视界会让愿意等待的策略吃亏，对照不公平"
        )


def test_closed_loop_carbon_aware_does_not_beat_duty_on_carbon() -> None:
    """如实记录一个不利于预期的结论：碳感知没选到更干净的时段。

    在该 deadline/batch 配置下，`scale_to_zero` 跳过了 c=151 的窗口，
    却被 6h 截止期逼着在 c=204 唤醒——token 加权的唤醒碳强度反而**更高**。
    它的 5% 收益来自「服务了更多 token 从而摊薄待机」，不是碳选择。

    本测试钉住这个事实，防止后续改动把它悄悄"修正"成好消息。
    """
    import json

    a = ROOT / "data/results/cl_duty_a800.json"
    b = ROOT / "data/results/cl_stz_a800.json"
    if not (a.exists() and b.exists()):
        pytest.skip("缺少闭环对照凭据")

    def wt(path):
        d = json.loads(path.read_text(encoding="utf-8"))
        wakes = [c["carbon_at_wake"] for c in d["cycle_detail"]]
        toks = [c["tokens"] for c in d["cycle_detail"]]
        return sum(w * t for w, t in zip(wakes, toks)) / sum(toks)

    w_duty, w_stz = wt(a), wt(b)
    # 若将来改了配置使碳感知真的选到更干净时段，这条断言会失败，
    # 那时应更新本测试并说明配置差异——而不是删掉它。
    assert w_stz > w_duty, (
        f"token 加权唤醒碳强度 duty={w_duty:.1f} stz={w_stz:.1f}："
        f"若 stz 已低于 duty，说明配置变了，需重新表述该结论"
    )
    # 但总账仍应更好（靠 token 数），否则整条通道没意义
    ga = json.loads(a.read_text(encoding="utf-8"))["projected"]["gco2_per_mtok"]
    gb = json.loads(b.read_text(encoding="utf-8"))["projected"]["gco2_per_mtok"]
    assert gb < ga, "scale_to_zero 的 gCO2/1Mtok 应优于 duty"


def test_deadline_sweep_constants_match_artifact() -> None:
    """截止期扫描的常量必须与凭据一致。"""
    import json

    p = ROOT / "data/results/deadline_sweep_a800.json"
    if not p.exists():
        pytest.skip("缺少截止期扫描凭据")
    d = json.loads(p.read_text(encoding="utf-8"))
    by_name = {r["_name"]: r for r in d["runs"]}
    for row in C.DEADLINE_SWEEP["rows"]:
        assert row["name"] in by_name, f"凭据里没有 {row['name']}"
        r = by_name[row["name"]]
        assert len(r["cycle_detail"]) == row["cycles"], f"{row['name']} 窗口数不符"
        assert r["tokens_served"] == row["tokens"], f"{row['name']} token 数不符"
        assert r["projected"]["gco2_per_mtok"] == pytest.approx(
            row["gco2_per_mtok"], abs=0.5), f"{row['name']} gCO2/1Mtok 不符"


def test_carbon_selection_and_total_are_anticorrelated() -> None:
    """如实记录反直觉结论：碳选择与总账（按 per-token 口径）反向。

    D=0.5h 时 token 加权唤醒碳强度最低（−17.7%，碳选择最成功），
    但总 gCO2/1Mtok 最差（436.26 vs 基线 387.10）。

    ⚠️ 读法已更正（见 canonical.DEADLINE_SWEEP 注释与 PAPER.md §5.5）：固定视界上的
    总能耗几乎相同（991 488 vs 993 793 J，0.23%），per-token 的差异来自**完成度**
    （76 544 vs 86 400 token），按统一目标折算后全程只差 0.37%。本测试钉住的是
    **原始产物里的那条关系**，不是「短 D 的代价」这一解释。

    以及：上一轮在另一个窗口上观察到的 5.1% 优势**未复现**（本窗口最好 −0.6%）。
    两条都钉住，防止后续改动把它们悄悄"修正"成好消息。
    """
    rows = C.DEADLINE_SWEEP["rows"]
    assert len(rows) >= 3
    by_name = {r["name"]: r for r in rows}
    base = by_name["duty"]

    # 碳选择最好的一行
    best_sel = min((r for r in rows if r["name"] != "duty"),
                   key=lambda r: r["weighted_wake_carbon"])
    # 总账最好的一行
    best_tot = min((r for r in rows if r["name"] != "duty"),
                   key=lambda r: r["gco2_per_mtok"])
    assert best_sel["name"] != best_tot["name"], (
        "碳选择最优与总账最优落在同一行——反向关系不成立，需重新表述"
    )
    assert best_sel["weighted_wake_carbon"] < base["weighted_wake_carbon"], (
        "最短 D 应选到更干净的时段"
    )
    assert best_sel["gco2_per_mtok"] > base["gco2_per_mtok"], (
        "碳选择最优的那一行总账应更差——这正是反向关系的核心"
    )
    assert not C.DEADLINE_SWEEP["round2_advantage_replicated"], (
        "若 5.1% 优势已复现，本条结论需重写"
    )
    assert best_tot["gco2_per_mtok"] > base["gco2_per_mtok"] * 0.99, (
        "最优配置应基本是持平而非显著更优"
    )


def test_replication_matches_artifacts() -> None:
    """跨卡复现常量必须与两份凭据自洽。

    这是本仓库唯一一次**跨物理实例**的复现检验：全部结论产自一张 A800，
    第二张克隆机到手后重跑同一套扫描。若有人改了其中一份凭据而忘了另一份，
    这条会红。
    """
    import json

    p2 = ROOT / "data/results/sweep_ext_rep2_a800.json"
    if not p2.exists():
        pytest.fail("缺少第二张卡的凭据 sweep_ext_rep2_a800.json——复现检验不能静默跳过")

    def span(path: Path) -> float:
        rs = json.loads(path.read_text(encoding="utf-8"))["rows"]
        base = C.REPLICATION["baseline_W"]

        def find(b: int) -> dict:
            for r in rs:
                if r["kind"] == "batch" and r["dtype"] == "bfloat16" \
                        and int(r["batch"]) == b:
                    return r
            raise AssertionError(f"{path.name} 里没有 bf16 B={b}")

        d1 = (find(1)["load_W"] - base) / find(1)["tok_per_s"]
        d2 = (find(256)["load_W"] - base) / find(256)["tok_per_s"]
        return d1 / d2

    s1 = span(ROOT / "data/results/sweep_ext_a800.json")
    s2 = span(p2)
    assert s1 == pytest.approx(C.REPLICATION["batch_span"]["card1"], abs=0.1)
    assert s2 == pytest.approx(C.REPLICATION["batch_span"]["card2"], abs=0.1)

    rel = s2 / s1 - 1
    assert abs(rel) < 0.10, (
        f"两卡 batch 跨度相差 {rel:+.1%}，超出 ±10%——"
        f"结构性结论不再可复现，需重新表述"
    )
    assert C.REPLICATION["structural_conclusions_replicate"] is True
    # 绝对值必须按卡标定，因为两卡的空闲地板不同
    idle = C.REPLICATION["precontext_idle_W"]
    assert abs(idle["card1"] - idle["card2"]) > 1.0, (
        "两卡 pre-context 空闲若几乎相同，则「必须按卡标定」这条结论不成立"
    )


def test_power_cap_is_queryable_but_not_settable() -> None:
    """功率封顶：接口可查询、不可设置。两次更正后的准确结论。

    本仓库曾记「接口不可用」（解析失败），又一度更正为「接口存在」，
    最终实测是 **Insufficient Permissions**。三者只有最后一个是准确的。
    """
    import json

    d = json.loads((ROOT / "data/results/power_cap_a800.json").read_text(encoding="utf-8"))
    info = d.get("limit_info", {})
    assert info.get("min") and info.get("max"), "应能查询到 min/max 功率上限"
    assert info["min"] < info["max"], "最小上限应小于最大上限"
    # 所有设置尝试都必须失败
    assert d.get("rows") == [], (
        "若 rows 非空，说明有设置成功的上限——那本仓库的「不可用」结论需重写"
    )
    probe = json.loads(
        (ROOT / "data/results/capability_probe_a800.json").read_text(encoding="utf-8"))
    assert "docker" in probe.get("虚拟化类型", "").lower(), (
        "探测应识别出容器环境——这是「权限不足」结论的依据"
    )


def test_coldstart_is_cheap_enough_to_be_viable() -> None:
    """scale-to-zero 通道成立的前提：冷启动代价足够小。

    若 T_cold 或 E_cold 太大，σ→1 这条路就不成立，§5.6 的结论随之失效。
    本测试把这个前提钉住，避免结论在无人察觉时失去依据。
    """
    import json

    d = json.loads((ROOT / "data/results/coldstart_a800.json").read_text(encoding="utf-8"))
    cold = [r for r in d["runs"] if r["mode"] == "cold"]
    assert cold, "没有 cold 模式的冷启动测量"
    ts = sorted(r["t_cold_s"] for r in cold)
    es = sorted(r["E_extra_J"] for r in cold)
    t_med, e_med = ts[len(ts) // 2], es[len(es) // 2]
    assert t_med < 30.0, f"cold 中位 T_cold = {t_med:.1f}s 过大，scale-to-zero 不再可行"
    assert e_med < 500.0, f"cold 中位 E_cold = {e_med:.1f}J 过大"
    # 首次运行含 sync 假象，必须如实记录一个更大的最大值（否则掩饰了测量噪声）
    assert max(ts) > t_med, "cold 运行的耗时应有散布；全等说明只测了一次"


def test_warm_coldstart_is_faster_than_cold() -> None:
    """warm 应快于 cold，否则说明 drop_caches 没生效。"""
    import json

    d = json.loads((ROOT / "data/results/coldstart_a800.json").read_text(encoding="utf-8"))
    def med(mode: str) -> float:
        xs = sorted(r["t_cold_s"] for r in d["runs"] if r["mode"] == mode)
        return xs[len(xs) // 2] if xs else float("nan")
    assert med("warm") < med("cold"), (
        f"warm={med('warm'):.2f}s 应小于 cold={med('cold'):.2f}s"
    )


def test_idle_baseline_is_per_gpu_not_per_model() -> None:
    """Consolidation 通道的全部前提：空闲基线是每卡的。

    idle_sharing()[K] = P_idle(K) / (K · P_idle(1))：
      1.0  = 空闲随模型数线性增长（不共享，consolidation 无收益）
      1/K  = 空闲完全共享（每租户空闲成本摊薄为 1/K）

    实测应贴近 1/K 而远离 1.0。
    """
    share = C.idle_sharing()
    assert 1 in share
    assert share[1] == pytest.approx(1.0, abs=1e-9)
    for K, ratio in share.items():
        if K == 1:
            continue
        ideal = 1.0 / K                      # 完全共享
        assert ratio < ideal * 1.15, (
            f"K={K}：共享比 {ratio:.4f} 明显高于完全共享的 {ideal:.4f}，"
            f"说明空闲在模型间有额外开销"
        )
        assert ratio < 0.75, (
            f"K={K}：共享比 {ratio:.4f} 接近 1，说明空闲基本不共享"
        )


def test_consolidation_idle_growth_is_small() -> None:
    """K 从 1 到最大值，空闲功率增长应远小于线性。"""
    c = C.load_consolidation()
    kmax = max(c["idle_W"])
    growth = c["idle_W"][kmax] / c["idle_W"][1]
    assert growth < 1.30, f"K={kmax} 的空闲功率是 K=1 的 {growth:.2f} 倍，过高"
    # 显存必须是线性的（证明模型确实都加载了，不是测量假象）
    mem_growth = c["mem_MiB"][kmax] / c["mem_MiB"][1]
    assert mem_growth == pytest.approx(kmax, rel=0.15), (
        f"显存应随 K 线性增长，实测 {mem_growth:.2f}×（K={kmax}）——"
        f"若显存没涨，说明模型没有真的常驻，空闲共享的结论不成立"
    )


def test_carbon_trace_summary_matches_file() -> None:
    c = C.load_carbon()
    assert c["n"] == 17537
    assert c["mean"] == pytest.approx(125.1, abs=0.1)
    assert c["min"] == pytest.approx(14.0, abs=0.1)
    assert c["max"] == pytest.approx(303.0, abs=0.1)
