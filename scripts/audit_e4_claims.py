"""审 E4 的数：三个被改动的结论到底成不成立。

三个疑点：
 A. 门控节省：E4 用**每个重复自测**的空闲/地板，而这些值比同会话标定高 3–5 W。
    若地板被系统性抬高了，"gated" 就偏高、节省就偏低。
 B. 「三路径 0.03% 一致」被否：E4 拿**会话地板重算的闭环**（46.62 W）
    去比**每重复地板算的门控模型**（~50 W）——两边地板基准不同。若统一基准，
    二者是否重新吻合？
 C. 分辨底线 7.4%：E4 把 power_states 的 S_process_start=48.53 W 算进"同一逻辑状态"，
    而 canonical 明确说那是**另一个逻辑状态**（进程启动 vs 进程退出），不可直接比较。
    剔除后同一状态的散布是多少？
"""
import json
import statistics as st

from eval import canonical as C

d = json.load(open("data/results/repeat_a800.json", encoding="utf-8"))
rows = d["rows"]
lam = 4.0

print("=" * 78)
print("A. 每重复自测的空闲/地板 vs 会话标定")
print("=" * 78)
grid = [r for r in rows if r["kind"] == "delta_e" or
        (r["kind"] == "energy_per_token" and r.get("unit_kind") == "grid")]
# 每重复的 (p_idle, p_floor)
per_rep: dict[int, dict] = {}
for r in rows:
    if r.get("p_idle_W") and r.get("p_floor_W"):
        rep = r.get("rep")
        per_rep.setdefault(rep, {})["p_idle"] = r["p_idle_W"]
        per_rep[rep]["p_floor"] = r["p_floor_W"]
print(f"{'rep':>3}{'p_idle':>10}{'p_floor':>10}")
for rep in sorted(per_rep):
    print(f"{rep:>3}{per_rep[rep]['p_idle']:>10.2f}{per_rep[rep]['p_floor']:>10.2f}")
cal = d["calibration"]["states"]
sess_idle = cal["serving"]["median_W"]
sess_floor = cal["process_exit_floor"]["median_W"]
print(f"\n会话标定: serving={sess_idle:.2f} W  floor={sess_floor:.2f} W")
pis = [v["p_idle"] for v in per_rep.values()]
pfs = [v["p_floor"] for v in per_rep.values()]
print(f"每重复均值: serving={st.mean(pis):.2f} W (+{st.mean(pis)-sess_idle:+.2f})  "
      f"floor={st.mean(pfs):.2f} W (+{st.mean(pfs)-sess_floor:+.2f})")

print()
print("=" * 78)
print("B. 门控节省：三种地板基准")
print("=" * 78)
e_rows = [r for r in rows if r["kind"] == "energy_per_token"]
de_by_rep = {r["rep"]: r["delta_e"] for r in rows if r["kind"] == "delta_e"
             and r.get("batch") == 256}


def saving(p_idle: float, p_floor: float, de: float) -> float:
    on = p_idle / lam + de
    ga = p_floor / lam + de
    return 1 - ga / on


print(f"{'基准':<34}{'always-on':>11}{'gated':>9}{'节省':>9}")
for label, pid, pf in [
    ("每重复自测（E4 实际用的）", st.mean(pis), st.mean(pfs)),
    ("会话标定", sess_idle, sess_floor),
    ("canonical（论文用的那对）", C.POWER_STATES_W["idle_serving_W"],
     C.POWER_STATES_W["floor_W"]),
    ("会话服务态 + canonical 地板", sess_idle, C.POWER_STATES_W["floor_W"]),
]:
    de = st.mean(list(de_by_rep.values()))
    on, ga = pid / lam + de, pf / lam + de
    print(f"{label:<34}{on:>11.3f}{ga:>9.3f}{saving(pid, pf, de):>9.2%}")

print()
print("=" * 78)
print("C. 闭环 vs 门控模型：统一地板基准后还差多少")
print("=" * 78)
cl = [r for r in rows if r["kind"] == "total_carbon"]
# 闭环每行的 E_active 与 on_real（与地板无关的量）
cl_act = st.mean([r["E_active_J"] for r in cl])
cl_on = st.mean([r["on_real_s"] for r in cl])
cl_tok = st.mean([r["tokens"] for r in cl])
h_sim = 24 * 3600.0
print(f"闭环 5 次：E_active 均值 {cl_act:.0f} J，ON_real 均值 {cl_on:.1f} s，"
      f"token {cl_tok:.0f}")
print(f"（闭环自身 as-run 地板 = {cl[0]['p_floor_as_run_W']} W）\n")
print(f"{'统一地板':<14}{'闭环 J/token':>14}{'门控模型 J/token':>18}{'差':>10}{'相对':>9}")
for label, fl in [("canonical 45.67", 45.67), ("会话 46.62", sess_floor),
                  ("每重复均值 %.2f" % st.mean(pfs), st.mean(pfs))]:
    e_idle = fl * max(h_sim - cl_on, 0.0)
    cl_j = (cl_act + e_idle) / cl_tok
    ga_j = fl / lam + st.mean(list(de_by_rep.values()))
    print(f"{label:<14}{cl_j:>14.4f}{ga_j:>18.4f}{cl_j-ga_j:>10.4f}"
          f"{(cl_j/ga_j-1):>9.3%}")

print()
print("=" * 78)
print("D. 分辨底线：剔掉'另一个逻辑状态'之后")
print("=" * 78)
groups = {
    "serving": [68.98, 66.35, 67.15, 66.65],
    "process_exit_floor（含 48.53）": [45.67, 45.09, 48.53, 46.92, 46.62],
    "process_exit_floor（剔除 48.53）": [45.67, 45.09, 46.92, 46.62],
    "context_only": [70.00, 65.62, 67.44, 67.05],
    "pre_context": [45.18, 45.18, 46.61, 46.43],
}
for k, v in groups.items():
    m = st.mean(v)
    print(f"{k:<34} n={len(v)}  均值 {m:6.2f}  "
          f"散布 {(max(v)-min(v))/m:6.2%}  sd {st.stdev(v)/m:6.2%}")
