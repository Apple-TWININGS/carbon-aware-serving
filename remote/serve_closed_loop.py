#!/usr/bin/env python3
"""闭环 scale-to-zero 服务：真实 worker 进程 + 真实功耗 + 真实碳轨迹。

补上论文 §7.1 承认的缺口
------------------------
此前所有 scale-to-zero 结论都是**从实测参数导出的模型**，没有跑过真正的服务。
本脚本跑真闭环：

    · 控制器按 **真实 UK 碳轨迹**（压缩后的模拟时钟）决定何时开窗口
    · 每个窗口 **spawn 一个真实的 worker 进程** 服务积压，服务完**退出**
    · 全程用 nvidia-smi 采样 GPU 功耗
    · 端到端算出 gCO2/token

为什么 worker 必须退出
----------------------
`remote/measure_context_residual.py` 实测：CUDA 上下文本身值 **20.98 W**，
`.to('cpu') + empty_cache() + gc + ipc_collect` 全部穷尽后，功率仍是 66.07 W，
而进程退出后立刻回到 45.67 W。**σ→1 只能靠进程退出。**
因此本脚本不做「常驻 sleeper」，每轮 worker 都是新进程、服务完即死。

时间模型（关键，必须讲清楚）
----------------------------
模拟时钟 `t_sim` 以压缩因子 C 快于真实时钟。碳强度取自真实轨迹的 `t_sim` 位置。

**压缩会按比例缩小待机能耗**：真实部署里机器在 H_sim 内一直待机，而压缩跑只经历
H_real = H_sim/C 的真实时间，故测得的待机能耗小了 C 倍。因此本脚本同时给两套账：

  (a) 实测：压缩跑里实际观测到的能量与碳
  (b) 折算：把待机能耗乘以 C，得到 H_sim 真实部署的等效值；
            活跃能量**不**缩放（同样的活已经干完了）

(b) 是应引用的口径，(a) 是它的原始观测，两者都写入产物。

策略
----
  always_on_duty  worker 每轮退出；**只要积压够一个满批就醒**（碳盲）
  scale_to_zero   worker 每轮退出；**等到碳强度够低才醒**，或逼近截止期才醒
  （always_on_immediate / B=1 在压缩下吞吐不够，无法真实跑，用实测 Δe 建模对照）

用法
----
    python serve_closed_loop.py --policy scale_to_zero --horizon-h 24 \
        --lam 4 --compression 180 --out .../closed_loop.json
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

TRACE = "/root/autodl-tmp/lever_audit/uk_2024_full.csv"
MODEL = "/root/autodl-tmp/models/Qwen2.5-7B-Instruct"
QUERY = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"]
TOKENS_PER_REQ = 128
MAX_BATCH = 256
J_PER_KWH = 3.6e6

# 把实测功率切成「可门控待机」与「活跃」的阈值。
# 必须与 eval/canonical.py 的 GATEABLE_SPLIT_W 一致（由
# tests/test_gateable_split.py 守卫，含反向对照）。
#
# ⚠️ 这个数此前在本文件里**出现两次**（第 392 行判待机、第 421 行判活跃碳），
# 两处都写裸字面量 60.0。它们必须永远相等，否则待能与活跃碳的切分不一致，
# 账目会静默错掉。现在只留这一个定义，两处都引用它。
#
# 它的含义不是「多少瓦算空闲」，而是「进程还在不在」——回地板只能靠进程退出，
# 所以「可门控」与「进程已退出」是同一件事。实测两簇功率分得很开：
# 无上下文 45.09/45.67 W vs 仅建上下文 65.62 W，阈值落在其间即可。
GATEABLE_SPLIT_W = 60.0


# ---------------------------------------------------------------------------
# worker：一个真实的服务进程，服务完即退出
# ---------------------------------------------------------------------------

def worker(n_req: int, model: str) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(
        model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    m.eval()
    prompt = ("Explain in detail why the sky appears blue, covering Rayleigh "
              "scattering and the solar spectrum. Be thorough.")
    done = 0
    while done < n_req:
        b = min(MAX_BATCH, n_req - done)
        enc = tok([prompt] * b, return_tensors="pt", padding=True).to("cuda:0")
        n_in = int(enc["input_ids"].shape[1])
        with torch.no_grad():
            out = m.generate(**enc, max_new_tokens=TOKENS_PER_REQ, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        done += b
        del out, enc
    torch.cuda.synchronize()
    sys.stdout.write(f"@@WORKER@@{done}\n")
    return 0


# ---------------------------------------------------------------------------
# 控制器
# ---------------------------------------------------------------------------

class Sampler:
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()

    def _loop(self):
        while not self._stop.is_set():
            try:
                v = float(subprocess.run(QUERY, capture_output=True, text=True,
                                         timeout=5).stdout.strip().splitlines()[0])
                self.samples.append((time.time(), v))
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self):
        self.samples.clear(); self._stop.clear()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._stop.set()


def load_trace(path: str) -> list[float]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return [float(r["carbon_intensity_gco2_kwh"]) for r in csv.DictReader(fh)]


def main() -> int:
    if "--worker" in sys.argv:
        i = sys.argv.index("--worker")
        return worker(int(sys.argv[i + 1]), sys.argv[i + 2])

    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["always_on_duty", "scale_to_zero"],
                    default="scale_to_zero")
    ap.add_argument("--horizon-h", type=float, default=24.0)
    ap.add_argument("--lam", type=float, default=4.0, help="模拟 token 到达率")
    ap.add_argument("--compression", type=float, default=180.0)
    ap.add_argument("--trace", default=TRACE)
    ap.add_argument("--trace-offset-h", type=float, default=0.0,
                    help="轨迹起点偏移（模拟小时）。默认 0；挑有判别力的段见 "
                         "eval/pick_trace_window.py")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--deadline-h", type=float, default=6.0, help="请求最大等待（模拟小时）")
    # ---- 异质 deadline（默认关闭，保持与既有结果可比）----
    #
    # 动机：第 3 轮的截止期扫描发现「碳选择与总账反向」——D 越小唤醒碳强度选得越好，
    # 但总 gCO2/token 更差（短 D = 频繁小批 = 冷启动摊不回来）。
    #
    # 那个反相关的机制是：**同一批工作既要等低碳、又要摊薄冷启动**，两个目标绑在
    # 同一根绳上。若把到达分成两类——急件 deadline 短、慢件 deadline 长——就有机会
    # 解耦：急件走小批立即发（不挑碳），慢件攒大批等低碳（挑碳）。
    #
    # 本组参数测的正是这个假设能否翻正上面的负结果。
    ap.add_argument("--urgent-frac", type=float, default=0.0,
                    help="到达中「急件」的 token 占比；0 = 关闭（均质，与既有结果可比）")
    ap.add_argument("--deadline-urgent-h", type=float, default=0.5)
    ap.add_argument("--deadline-patient-h", type=float, default=6.0)
    ap.add_argument("--carbon-q", type=float, default=0.35,
                    help="scale_to_zero 的碳强度分位阈值")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/closed_loop.json")
    args = ap.parse_args()

    DT_SIM = 1800.0
    H_sim = args.horizon_h * 3600.0
    C = args.compression
    H_real = H_sim / C

    carbon = load_trace(args.trace)
    off_pts = int(args.trace_offset_h * 3600.0 / DT_SIM)
    carbon = carbon[off_pts:]
    if len(carbon) < 2:
        raise SystemExit("轨迹偏移超出范围")

    # ⚠️ 统计口径必须限定在**视界窗口**内，不能是「偏移 → 轨迹末尾」。
    #
    # 此前这里直接对 `carbon`（偏移之后直到轨迹末尾）求 mean/分位数，于是：
    #   · c_mean 成了视界之外的长期均值，而待机碳项
    #       C_standby = P_floor·(H_sim − ON_real)·c_mean/J_PER_KWH
    #     用的正是它 —— 物理上待机只铺满视界，必须用视界内均值。
    #     实测（偏移 1995h / 24h）：记录值 119.01 vs 视界真值 109.81，**偏高 8.4%**，
    #     直接传导到 gCO2/Mtok（388.40 应为 358.5 量级）。
    #   · c_lo（scale_to_zero 的唤醒阈值）也一并失真：85.00 vs 视界 q35 = 49.15。
    # 注：循环查表仍用 `carbon`（含视界之后的排空阶段），只有统计改用 `carbon_win`，
    # 这样修复不改变排空阶段的行为，只纠正账目口径。
    h_pts = int(round(H_sim / DT_SIM))
    carbon_win = carbon[:h_pts] if h_pts >= 2 else carbon
    c_lo = statistics.quantiles(carbon_win, n=100)[int(args.carbon_q * 100) - 1]
    c_mean = statistics.fmean(carbon_win)
    # 如实记录另一个口径，便于审计时直接看到差异，而不是靠事后复算。
    c_mean_remainder = statistics.fmean(carbon)

    # 一个满批对应的请求数与 token 数
    batch_tokens = MAX_BATCH * TOKENS_PER_REQ
    deadline_sim = args.deadline_h * 3600.0

    print("=" * 78)
    print(f"闭环 scale-to-zero —— 策略 {args.policy}")
    print("=" * 78)
    print(f"  模拟视界 {args.horizon_h:.0f}h  λ={args.lam:.1f} tok/s  "
          f"压缩 {C:.0f}×  → 真实时长 {H_real:.0f}s")
    print(f"  真实到达率 {args.lam * C:.0f} tok/s；总 token "
          f"{args.lam * H_sim:.0f}")
    print(f"  碳轨迹 mean={c_mean:.1f}（视界窗口内）  阈值(q={args.carbon_q:.2f})={c_lo:.1f} gCO2/kWh"
          f"   [对照：偏移→末尾 mean={c_mean_remainder:.1f}]")
    print(f"  起点偏移 {args.trace_offset_h:.0f}h")
    print(f"  截止期 {args.deadline_h:.0f} 模拟小时；满批 {batch_tokens} token\n",
          flush=True)

    sampler = Sampler()
    sampler.start()
    t0 = time.time()
    # 持久化队列：FIFO 的 (到达模拟时刻, token 数) 分块。
    #
    # ⚠️ 第一版只维护一个 pending 标量，并用「pending<=0 时把 oldest_sim 设为当前时刻」
    # 来近似最老请求的年龄。那是错的：worker 执行期间到达的 token 会让 pending
    # **永远回不到 0**，于是 oldest_sim 从不重置，age 退化成"已过时间"，
    # `age >= deadline` 在 6 小时后永久为真 —— 碳感知策略被静默降级成碳盲策略，
    # 两次运行结果完全相同。这个 bug 正是靠"两个策略结果一模一样"暴露出来的。
    # 现在用真正的 FIFO：age 取自队列头部那个分块的到达时刻。
    from collections import deque
    # 每个分块 = [到达模拟时刻, 自己的截止期(sim), token 数, 是否急件]
    queue: deque[list[float]] = deque()
    q_tokens = 0.0
    served = 0
    cycles: list[dict] = []
    timeline: list[dict] = []
    last_sim = 0.0
    last_log = -1e9
    hetero = args.urgent_frac > 0.0
    d_urgent = args.deadline_urgent_h * 3600.0
    d_patient = args.deadline_patient_h * 3600.0

    while True:
        t_real = time.time() - t0
        t_sim = t_real * C
        # 终止条件：既过了视界，**且队列已排空**。
        #
        # ⚠️ 只看 t_sim >= H_sim 是错的：愿意等待的碳感知策略会把工作推到视界之外，
        # 于是它服务的 token 更少、待机摊到更少的 token 上，gCO2/token 反而更差
        # （实测 663.98 vs 399.20）。那是**对照不公平**，不是策略更差。
        # 必须让两个策略服务同样多的 arrival 才能比。
        if t_sim >= H_sim and q_tokens <= 0:
            break
        if t_sim >= H_sim * 3.0:          # 兜底，防止 deadline 配置导致永远排不空
            print(f"  [warn] 视界 3× 仍未排空，剩余 {q_tokens:.0f} token，提前结束")
            break
        dt_sim = t_sim - last_sim
        last_sim = t_sim
        # 到达在视界处停止；之后只是把积压排空。这样两个策略服务同样的 arrival 总数。
        arrived = args.lam * dt_sim if t_sim <= H_sim else 0.0
        if arrived > 0:
            if hetero:
                # 按占比切出「急件」与「慢件」两股到达流，各带自己的截止期
                urgent = arrived * args.urgent_frac
                if urgent > 0:
                    queue.append([t_sim, t_sim + d_urgent, urgent, 1.0])
                if arrived - urgent > 0:
                    queue.append([t_sim, t_sim + d_patient, arrived - urgent, 0.0])
            else:
                queue.append([t_sim, t_sim + deadline_sim, arrived, 0.0])
            q_tokens += arrived
        pending = q_tokens
        idx = min(int(t_sim / DT_SIM), len(carbon) - 1)
        c_now = carbon[idx]
        age = (t_sim - queue[0][0]) if queue else 0.0
        # 最紧迫的余量：负值表示已经超期
        slack = min((blk[1] - t_sim) for blk in queue) if queue else float("inf")
        # 急件积压（异质模式下才有意义）
        urg_tokens = sum(blk[2] for blk in queue if blk[3] == 1.0) if hetero else 0.0

        if pending > 0 and t_sim - last_log >= H_sim / 40:
            last_log = t_sim
            timeline.append({"t_sim": t_sim, "carbon": c_now,
                             "pending": pending, "age": age})

        wake = False
        if pending > 0:
            # ⚠️ 唤醒条件此前写成「先凑满一个满批，再考虑截止期」。那是错的：
            # 当 D 小于满批形成时间时，截止期永远轮不到生效，扫描 D 就没有意义。
            # 正确语义：**两个策略都必须尊重截止期**（那是工作负载的硬约束），
            # 区别只在碳感知策略会**额外**等到碳强度够低：
            #   duty: 满批即醒，或截止期到
            #   stz : 满批**且**碳低才醒，或截止期到
            #
            # ⚠️ 还必须处理**排空阶段**：到达在视界处停止后，剩余量可能长期小于满批，
            # 若仍要求满批就会永远不醒（实测：6h 视界下卡在剩余 20836 token，
            # 一直到 3× 视界兜底才退出，完成率只有 75.9%）。
            # 视界结束后立即排空，两个策略一视同仁。
            deadline_hit = age >= deadline_sim
            batch_full = pending >= batch_tokens
            draining = t_sim > H_sim
            # 唤醒后**服务多少**，与「为何唤醒」绑定。
            # 第一版不管为什么醒都服务整条队列，结果急件每 0.8h 逼出一次唤醒、
            # 每次都把慢件一起抽干 —— 慢件永远攒不起来，异质 deadline 退化成
            # 「短 D 小批」，唤醒碳强度反而更脏（实测 121/166/175/164）。
            # 现在：急件驱动的唤醒**只走急件**，慢件留在队列里继续等低碳。
            serve_urgent_only = False
            if draining:
                wake = True
            elif hetero:
                if slack <= 0:
                    wake = True
                    serve_urgent_only = urg_tokens < pending - 1e-9
                elif urg_tokens >= batch_tokens and c_now <= c_lo:
                    wake = True                      # 急件够批且碳低 → 一起走
                elif urg_tokens >= batch_tokens and slack <= d_urgent * 0.5:
                    wake = True
                    serve_urgent_only = True         # 急件等不下去了，只放急件
                elif pending >= batch_tokens and c_now <= c_lo:
                    wake = True                      # 只剩慢件，等到了低碳
            elif args.policy == "always_on_duty":
                wake = batch_full or deadline_hit
            else:
                wake = (batch_full and c_now <= c_lo) or deadline_hit
        if wake:
            # 要服务的 token 数：急件驱动的唤醒只放急件，其余情况放全部
            want = urg_tokens if serve_urgent_only else pending
            n_req = int(want // TOKENS_PER_REQ)
            n_req = max(1, min(n_req, 4096))
            w0 = time.time()
            p = subprocess.run([sys.executable, __file__, "--worker", str(n_req),
                                args.model], capture_output=True, text=True,
                               timeout=1800)
            w1 = time.time()
            got = 0
            for line in p.stdout.splitlines():
                if line.startswith("@@WORKER@@"):
                    got = int(line[len("@@WORKER@@"):])
            if got == 0:
                print(f"  [warn] worker 未产出: {p.stderr[-200:]}")
            produced = got * TOKENS_PER_REQ
            served += produced
            # FIFO 消费。分块结构是 [到达时刻, 截止期, token 数, 是否急件]，
            # **token 数在索引 2**。
            #
            # ⚠️ 这里踩过一次坑：改分块结构时忘了同步改消费逻辑，于是 `blk[1]`
            # 被当成 token 数消费——而那已经是截止期。结果每次服务后该块的截止期
            # 被写坏、块永远不被弹出（因为 blk[1] 不会降到 0），`slack` 随之变成
            # 垃圾值。表现是「跑得通、结果看着合理，但 deadline 逻辑是坏的」。
            left = float(produced)
            keep: deque[list[float]] = deque()
            while queue:
                blk = queue.popleft()
                if left <= 1e-9:
                    keep.append(blk)
                    continue
                if serve_urgent_only and blk[3] != 1.0:
                    keep.append(blk)                 # 慢件原样留下继续攒
                    continue
                take = min(blk[2], left)
                blk[2] -= take
                left -= take
                q_tokens -= take
                if blk[2] > 1e-9:
                    keep.append(blk)                 # 没取完，留回队头
            keep.extend(queue)
            queue = keep
            sim_start = (w0 - t0) * C
            sim_end = (w1 - t0) * C
            cyc = {"cycle": len(cycles), "real_s": w1 - w0,
                   "sim_start": sim_start, "sim_end": sim_end,
                   "req": got, "tokens": produced,
                   "carbon_at_wake": c_now, "pending_before": pending,
                   "age_before": age}
            cycles.append(cyc)
            print(f"  周期 {len(cycles):>2}: t_sim={sim_start / 3600:>5.2f}h  "
                  f"c={c_now:>6.1f}  批 {got:>4} req / {produced:>7} tok  "
                  f"真实 {w1 - w0:>5.2f}s  age={age / 3600:.2f}h", flush=True)
        time.sleep(0.05)

    sampler.stop()
    time.sleep(0.5)

    # ---- 账目 ----
    samples = sampler.samples
    if len(samples) < 2:
        raise SystemExit("功率采样不足")
    e_total = 0.0
    e_idle = 0.0
    carbon_raw = 0.0                 # 实测（压缩跑内）
    active_s = 0.0
    for (ta, pa), (tb, pb) in zip(samples, samples[1:]):
        dt = tb - ta
        p_mid = 0.5 * (pa + pb)
        e = p_mid * dt
        e_total += e
        idx = min(int(((ta - t0) * C) / DT_SIM), len(carbon) - 1)
        carbon_raw += e * carbon[idx] / J_PER_KWH
        if p_mid < GATEABLE_SPLIT_W:   # 视为可门控待机（进程已退出、无上下文）
            e_idle += e
        else:
            active_s += dt
    e_active = e_total - e_idle
    tokens = served
    on_real_s = sum(c["real_s"] for c in cycles)
    # 地板值必须与 eval/canonical.py 的 POWER_STATES_W["floor_W"] 一致。
    # 本脚本在远端跑，无法 import 本地 canonical，故只能写常量——
    # 由 tests/test_canonical.py::test_remote_floor_matches_canonical 守卫两者一致。
    # 此前这里写 45.67 而 canonical 写 48.53，闭环折算相差 24.9 gCO2/1Mtok。
    floor_W = 45.67

    # 折算到 H_sim 的真实部署。
    #
    # ⚠️ 这里不能用「实测待机能耗 × C」——那是第一版的写法，被闭环实测证否：
    #   实测待机 × C = (H_sim/C − ON_real) × C = H_sim − ON_real×C
    #   而真实部署是 H_sim − ON_real
    #   两者差 ON_real×(C−1)，本配置下低估待机 1.48×。
    # 根因：**压缩不改变真实的 ON 时长**（冷启动就是 11.55 秒），但它让同样长度的
    # ON 覆盖 C 倍的模拟时间。所以 ON 时长**不该**被缩放，待机要按视界倒推。
    h_sim = H_sim
    e_idle_sim = floor_W * max(h_sim - on_real_s, 0.0)
    e_sim = e_active + e_idle_sim
    # 活跃碳：按活跃样本的碳强度加权；待机碳：真实部署里待机铺满整个视界 → 用均值
    carbon_active = 0.0
    for (ta, pa), (tb, pb) in zip(samples, samples[1:]):
        dt = tb - ta
        p_mid = 0.5 * (pa + pb)
        if p_mid >= GATEABLE_SPLIT_W:
            idx = min(int(((ta - t0) * C) / DT_SIM), len(carbon) - 1)
            carbon_active += p_mid * dt * carbon[idx] / J_PER_KWH
    carbon_sim = carbon_active + e_idle_sim * c_mean / J_PER_KWH
    proj_note = ("待机按 P_floor × (H_sim − ON_real) 倒推；"
                 "ON_real 不随压缩缩放（压缩不改变真实的冷启动时长）")

    res = {
        "policy": args.policy, "horizon_h": args.horizon_h, "lam": args.lam,
        "compression": C, "real_s": time.time() - t0,
        "trace_offset_h": args.trace_offset_h,
        "deadline_h": args.deadline_h, "carbon_q": args.carbon_q,
        # 异质 deadline 的配置要记全，否则事后无法从产物判断某个配置到底跑的是什么
        # （早期产物只记了 deadline_h，判定「对照是否真的不同」只能退回行为证据）。
        "urgent_frac": args.urgent_frac,
        "deadline_urgent_h": args.deadline_urgent_h,
        "deadline_patient_h": args.deadline_patient_h,
        "tokens_served": tokens, "tokens_target": args.lam * H_sim,
        "cycles": len(cycles), "cycle_detail": cycles, "timeline": timeline,
        # c_mean 是**视界窗口**均值（待机碳项的物理口径）；
        # c_mean_remainder 是「偏移→轨迹末尾」均值，仅留存作审计对照，不得用于结论。
        "carbon_mean": c_mean, "carbon_threshold": c_lo,
        "carbon_mean_remainder": c_mean_remainder,
        "carbon_basis": "horizon_window",
        "measured": {                       # (a) 压缩跑内的真实观测
            "E_total_J": e_total, "E_active_J": e_active, "E_idle_J": e_idle,
            "active_s": active_s, "duty": active_s / max(time.time() - t0, 1e-9),
            "gco2": carbon_raw,
        },
        "projected": {                      # (b) 折算到 H_sim 的真实部署
            "E_total_J": e_sim, "E_active_J": e_active, "E_idle_J": e_idle_sim,
            "gco2": carbon_sim, "on_real_s": on_real_s, "note": proj_note,
        },
    }
    for k, v in (("measured", res["measured"]), ("projected", res["projected"])):
        v["J_per_token"] = v["E_total_J"] / max(tokens, 1)
        v["gco2_per_mtok"] = v["gco2"] / max(tokens, 1) * 1e6

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n" + "=" * 78)
    print("结果")
    print("=" * 78)
    print(f"  服务 token {tokens} / 目标 {args.lam * H_sim:.0f}"
          f"（{tokens / max(args.lam * H_sim, 1):.1%}）  窗口 {len(cycles)} 个")
    print(f"  占空比 {res['measured']['duty']:.1%}（活跃 {active_s:.1f}s / "
          f"{res['real_s']:.1f}s）")
    print(f"\n  {'口径':<12}{'E_total J':>12}{'J/token':>11}{'gCO2':>11}"
          f"{'gCO2/1Mtok':>13}")
    print("  " + "-" * 59)
    for name in ("measured", "projected"):
        v = res[name]
        print(f"  {name:<12}{v['E_total_J']:>12.1f}{v['J_per_token']:>11.4f}"
              f"{v['gco2']:>11.4f}{v['gco2_per_mtok']:>13.2f}")
    print(f"\n  折算口径的待机能耗 ×{C:.0f}（压缩按比例缩小了真实待机时长）")
    print(f"[write] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
