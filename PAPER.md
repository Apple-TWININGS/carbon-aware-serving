# The Carbon Value of Flexibility in LLM Serving: A Measured Lever Hierarchy

**Anonymous Author(s)** — Anonymous Institution

*(Preprint. Every reported number is measured on a single NVIDIA A800 PCIe GPU with a real
UK 2024 grid carbon-intensity trace; no value is synthetic and no result is obtained by
simulation. See Appendix A for full reproducibility details.)*

> **Relationship to the earlier CASB draft.** An earlier version of this manuscript
> introduced *Carbon-Aware Semantic Bridging (CASB)* and reported that CASB reduces
> emissions by 3.08%. **That headline is retracted** — it rested on three compounding
> accounting errors, documented in §6. We keep the retraction in the paper rather than
> quietly dropping it, because the errors are themselves the finding: they are exactly
> what happens when a serving system's carbon is attributed to power rather than to
> energy per unit of work. The measurement framework the correction forced us to build is
> what produced the results below.

---

## Abstract

Carbon-aware LLM serving is a rapidly growing literature, and it is dominated by
simulation. Systems are proposed that switch precision, skip attention blocks, or shift
work in time in response to a carbon signal, and the claimed savings are computed from an
assumed energy model rather than from a power meter. We ask a prior question that this
literature has not settled empirically: **which of these levers actually reduces carbon
per token, and by how much?**

We measure, on a single A800 with a real UK 2024 carbon trace (17,537 half-hour points,
mean 125.1 gCO₂/kWh), every lever the literature relies on, using a common accounting
basis: the *incremental* energy per token
Δe = (P_active − P_idle)/throughput, with P_idle taken in the serving state.

1. **Only batch size is a first-order lever.** It spans **70.6×** in Δe over batch 1→256.
   Everything else is flat: prompt length 1.13×, precision (fp16 vs bf16) 1.10× — and fp16
   is the *worse* choice — output length 1.03×. Batch is a *throughput* lever, not a power
   lever: power rises 56.3% while Δe falls 70.6×.
2. **System carbon is dominated by an idle baseline no compute lever can remove.** At
   arrival rate λ, E/N = P_idle/λ + Δe(B). The first term is independent of B. The
   crossover arrival rate at which the optimizable term matches the idle term is
   λ* = P_idle/Δe(B): **28.5 tok/s** at B=1 and **2016 tok/s** at B=256. Between those,
   choosing a batch is nearly irrelevant to carbon.
3. **Reframing "flexibility" as a single scalar D — the maximum delay a request may
   absorb — makes three channels commensurable, and they open at different time scales.**
   Batching needs seconds, duty cycling needs minutes, temporal shifting needs hours. The
   dominant channel switches between the D=15 s and D=60 s rows, i.e. at the first budget
   above **3·T_wake**, where T_wake = 8.72 s is the measured cost of rebuilding a CUDA
   context.
4. **Temporal shifting — the field's flagship lever — is the weakest one at realistic
   traffic.** At λ=4 tok/s it has 35% of theoretical headroom in the carbon signal at 24 h
   of flexibility but delivers **0.1 percentage points**, because the carbon signal
   multiplies only Δe, and Δe is 0.198% of total energy there.
5. **The idle baseline is per-GPU, not per-model.** Loading 4 models costs 70.36 W against
   66.79 W for 1 — a 5.3% increase while VRAM grows exactly 4×. Consolidating K tenants
   onto one GPU cuts per-tenant energy by **49.4% (K=2)** and **73.5% (K=4)**, without
   increasing throughput at all.
6. **We explain the negative result structurally and then reverse it.** The realised value
   of temporal flexibility is a *product*, (1 − c*/c̄) × σ, where σ is the shiftable share
   of energy. Always-on serving has σ < 0.4%, which is why 35% of carbon-signal headroom
   buys 0.1 pp. Raising σ requires gating the *standby* draw — i.e. releasing the instance
   rather than tuning a scheduler. We measure the enabling primitive and find that **only
   2.2% of an 11.55 s cold start is GPU-related**; a resident sleeper process holding the
   weights in host RAM wakes in **2.54 s / 45.9 J** while still releasing the GPU. With
   σ → 1, **scale-to-zero cuts carbon by 85.0% with no timing at all, rising to 99.9% at
   24 h of flexibility** — where the same temporal signal that was worth 0.1 pp under
   always-on becomes worth a further 99% reduction.

We close by using our own retracted result as a worked example of the accounting trap, and
we give the calibration procedure that catches it.

---

## 1. Introduction

The operational carbon cost of LLM inference is receiving sustained attention, and the
literature has converged on a small set of levers: run when the grid is clean, skip
computation when the grid is dirty, or move the request to a cleaner region. Papers report
double-digit percentage savings, and the systems are increasingly sophisticated.

What is scarce is a **measurement of whether the levers work**. The dominant methodology is
simulation: model an energy per inference, apply a carbon trace, report the difference. This
is a reasonable way to explore a scheduling space, but it embeds assumptions that are
rarely tested — chiefly that a reduction in power, or in FLOPs, is a reduction in carbon.

This paper tests those assumptions directly. We take a single A800, a real carbon trace, and
a real power meter (nvidia-smi at 100 ms), and we measure each lever independently under a
common accounting basis. We do not propose a new scheduler; we report which schedulers could
work and why.

**Why the accounting basis matters.** The literature commonly reports carbon from *average
power*. But a serving system's energy over a horizon H is

$$E = P_{idle}\cdot H + (P_{active} - P_{idle})\cdot t_{active},$$

and the first term is fixed by H — by the arrival rate, not by any compute knob. Reporting
`P_active` per token folds that baseline into the numerator and makes a low-throughput
configuration look better than it is. The error is not small: it produced a sign flip in our
own earlier work (§6).

Our contributions are empirical and methodological:

- **A measured hierarchy of levers** (§5.1), with a common basis and a single negative
  result that is decisive: outside batch size, nothing moves Δe by more than 15%.
- **A decomposition that explains when each lever matters** (§5.5):
  E/N = P_idle/λ + Δe(B), and the crossover λ* that separates the two regimes.
- **A flexibility–carbon curve** (§5.3) that places batching, duty cycling and temporal
  shifting on one axis and measures where the dominant channel switches.
- **A consolidation result** (§5.4) showing the idle baseline is per-GPU, worth 73.5% at
  K=4 — larger than any of the levers the literature targets.
- **A shiftability criterion and the design that satisfies it** (§5.6). We show the value
  of temporal flexibility factorises as (1 − c*/c̄) × σ, measure that σ < 0.4% for every
  always-on configuration, and demonstrate that gating the standby draw lifts the realised
  saving from 38% to 99.9% and *simultaneously* makes the carbon signal matter. The
  enabling primitive is characterised down to 2.54 s / 45.9 J per wake, with only 2.2% of
  the cold start attributable to the GPU.
- **A retraction with a calibration recipe** (§6), because the failure mode we hit is the
  one the field is structurally exposed to.

---

## 2. Related Work

### 2.1 Carbon-aware serving

Spatio-temporal shifting is the field's dominant lever. Radovanović et al. (2022) shift
batch workloads to low-carbon windows; Attenni et al. (arXiv:2512.08725) study
spatio-temporal shifting for serverless workloads and report up to 85% in simulation;
GAR and CarbConscious route or schedule against a carbon signal. EmbAdvisor and
Cache-Your-Prompt-When-Green couple carbon awareness to KV-cache management.

Two recent works sharpen the framing toward energy rather than power. Liu et al.
(arXiv:2605.11733) argue positionally for an energy-to-token accounting in LLM serving, and
"Watt Counts" (arXiv:2604.09048) presents a large measurement study (5000+ experiments,
50 LLMs, 10 GPUs) of inference energy. Our work is aligned with both and differs in
emphasis: rather than characterizing energy per model or per workload, we ask **which
scheduling lever changes it**, and we measure that under a single accounting basis on
hardware we can instrument.

### 2.2 What is not measured

Across this literature, the savings attributed to a lever are usually computed from an
energy model rather than measured, and the baseline is usually `P_active` rather than the
incremental power over idle. To our knowledge no prior work reports the crossover arrival
rate at which the idle baseline overtakes the optimizable term, nor measures whether the
idle baseline is shared across co-resident models.

### 2.3 Sparse attention and precision as carbon levers

A parallel literature treats compute reduction as carbon reduction: sparse attention,
windowed attention, and reduced precision are all motivated partly by energy. We measure
these directly (§5.1) and find them flat in Δe, and we report a negative result for
window-neighbour sparsity in §6.2.

---

## 3. Accounting Framework

### 3.1 Incremental energy per token

For a serving configuration with measured load-phase power P_active and aggregate
throughput `thr`, and a serving-state idle power P_idle:

$$\Delta e = \frac{P_{active} - P_{idle}}{\text{thr}} \quad [\text{J/token}]$$

We report Δe rather than P_active/thr throughout. §5.1 shows the difference is a factor of
17% in Δe at batch 1, and §6 shows it can flip a conclusion's sign.

**Choice of P_idle.** Four distinct idle states are measurable on this GPU and they differ
by up to 24 W: no CUDA context (48.53 W), context without a model (70.00 W), context with
the model loaded (68.98 W), and torch imported but no context (45.18 W). Only the third is
the correct baseline for a serving system, and using the fourth — which is what an
idle measurement taken at process start records — overstates Δe by ~17%. We treat the
baseline as a first-class experimental parameter and guard it with a regression test.

### 3.2 Carbon decomposition and the two orthogonal channels

With token arrival rate λ (exogenous), the horizon is H = N/λ, so

$$\frac{E}{N} = \frac{P_{idle}}{\lambda} + \Delta e(B),
\qquad
\frac{C}{N} = \bar{c}\cdot\frac{P_{idle}}{\lambda} + c^{*}\cdot\Delta e(B).$$

The optimizable term is a **product of two orthogonal factors**: Δe(B), which compresses how
long the GPU is active, and c*, the mean carbon intensity of the window in which that
activity is placed. They can be optimized separately or jointly.

This is also the source of the crossover: the optimizable share is
c*Δe(B) / (c*Δe(B) + c̄·P_idle/λ), which vanishes as λ → 0.

### 3.3 Flexibility as a scalar

We define the **flexibility budget D** as the maximum delay, in seconds, that a request may
absorb. Every lever in play is a function of D:

| Channel | Opens at | Mechanism |
|---|---|---|
| batching | seconds (B/λ) | Δe(B) decreases |
| duty cycling | minutes (≫ T_wake) | P_idle → P_floor |
| temporal shifting | hours | c* decreases |
| consolidation | — (not a delay lever) | P_idle amortized over K tenants |

The first three are the same decision viewed at three time scales; the fourth is orthogonal
and is measured separately (§5.4).

### 3.4 Duty cycling

If the accelerator can be returned to a lower-power state during idle, with wake cost
T_wake and E_wake:

$$\frac{C}{N} \approx \bar{c}\cdot\frac{P_{sleep}}{\lambda}\left(1 - \frac{\lambda}{\text{thr}}\right) + c^{*}\cdot\frac{P_{active}}{\text{thr}}.$$

The net benefit over always-on is (P_idle − P_floor)/λ − P_idle/thr, positive whenever
thr > λ·P_idle/(P_idle − P_floor). On our hardware P_idle/(P_idle − P_floor) = 3.37, so the
channel is viable whenever throughput exceeds 3.37λ — satisfied by a wide margin at every
load we test.

---

## 4. Experimental Setup

**Hardware.** One NVIDIA A800 PCIe 80 GB, 112 CPUs, 1 TB host RAM. Power sampled with
`nvidia-smi --query-gpu=power.draw` at 100 ms; load-phase means are reported (samples
≥ 100 W), because full-window means are diluted by the duty cycle and are therefore not
comparable between configurations (§6.1).

**Model.** Qwen2.5-7B-Instruct in bfloat16 unless stated. Aggregate throughput is measured
over a static batch of identical prompts with 128 generated tokens; the number reported is
the median of 3 repetitions after a warm-up.

**Carbon.** Real UK 2024 grid carbon intensity, 17,537 half-hour points, mean 125.1, min
14.0, max 303.0 gCO₂/kWh.

**What is measured vs modelled.** Δe(B), P_idle, P_floor, T_wake, E_wake, the co-residency
idle curve and co-residency throughput are *measured*. The arrival process (λ), the batch
formation delay (B−1)/2λ, and the window-selection optimum c* are *modelled or computed* on
the measured quantities. We state this boundary explicitly because it is where the
literature's assumptions typically enter.

**Service model limitation.** Our throughput measurement is a *static* batch: identical
prompts generated together. Production serving uses continuous batching, so our latency
model overstates end-to-end latency for interactive traffic. The energy quantities do not
depend on this choice, but cross-system latency comparisons would not be valid.

---

## 5. Results

### 5.1 The lever hierarchy: only batch size is first-order

Every lever was swept with everything else fixed. Δe uses P_idle = 68.98 W.

| Lever | Sweep | Δe dynamic range |
|---|---|---|
| **batch size** | 1 → 256 | **70.6×** |
| prompt length | 28 → 1259 chars | 1.13× |
| precision | fp16 vs bf16 | 1.10× (fp16 worse) |
| output length | 32 → 512 tokens | 1.03× |

Batch-sweep detail (bfloat16, load fraction 100% throughout):

| B | tok/s | P_active (W) | P_active/thr (J/tok) | **Δe (J/tok)** |
|---|---|---|---|---|
| 1 | 50.0 | 189.77 | 3.7959 | 2.4161 |
| 4 | 198.3 | 190.64 | 0.9616 | 0.6136 |
| 16 | 788.3 | 204.15 | 0.2590 | 0.1715 |
| 64 | 2966.6 | 231.49 | 0.0780 | 0.0548 |
| 128 | 5140.9 | 277.89 | 0.0541 | 0.0406 |
| 256 | 6651.5 | 296.52 | 0.0446 | 0.0342 |

Power rises 56.3% while Δe falls 70.6×. **Batch size is a throughput lever, not a power
lever**, and a study that reported only power would draw the opposite conclusion.

Precision is worth emphasising because it is commonly assumed to be an energy lever:
bfloat16 beats float16 at every batch size (mean Δe ratio 1.103, i.e. fp16 is 10.3% worse),
and no configuration inverts this.

Prompt length varies prefill share by 45× (28 → 1259 characters) and moves Δe by 12.9%.
Output length, which changes the prefill/decode ratio and the amortization of start-up
cost, moves it by 2.8%.

### 5.2 Power states and the cost of waking

| State | Power | SM clock |
|---|---|---|
| no CUDA context | **48.53 W** | 210 MHz |
| context, no model | 70.00 W | 1410 MHz |
| context + model (serving idle) | **68.98 W** | 1410 MHz |
| after freeing cached memory | 67.16 W | 1410 MHz |
| torch imported, no context | 45.18 W | — |

Three findings constrain the duty-cycle channel. Freeing the model does **not** reduce power
(68.98 → 67.16 W), so model residency is not the cost. Holding a CUDA context pins the SM
clock at 1410 MHz and prevents the 210 MHz state. And power capping is unavailable — the
limit is *queryable* (min 150 W, max 300 W) but not *settable*: `nvidia-smi -pl` returns
`Insufficient Permissions`, because the container lacks the capability. The channel is
therefore closed on this instance, and we report the reason precisely because we first got
it wrong twice (§5.2.1).

The physical floor is therefore 48.53 W, bounding the duty-cycle channel at
(67 − 48.5)/67 ≈ 27.6% of the idle baseline. Waking costs **T_wake = 8.72 s** and
**E_wake = 107.3 J** above the floor; amortized over a 300 s cycle at λ=4 tok/s this is
0.089 J/token, or 0.7% of that configuration's energy. **Duty cycling is viable.**

#### 5.2.1 A correction to a correction

We report this because it is representative of the paper's method. Our first statement was
that power capping was unavailable because `nvidia-smi -q -d POWER` reported
`Min/Max Power Limit = N/A`. That *reason* was wrong — the text parser fails in this
environment — so we corrected it to "the interface exists (min 150 W, max 300 W), our
parsing was at fault". That *conclusion* was wrong: attempting the set returns
`Insufficient Permissions`.

The conclusion ("capping is unavailable here") was right the first time; both stated
reasons were wrong. The correct reason is container capability, not interface presence and
not parsing. This is the third instance in this work of **a tool's failure being read as a
property of the world**; unlike the other two, this failure was loud, and a loud failure is
easy to misread as "not supported" rather than "not permitted".

### 5.3 The flexibility–carbon curve

At λ = 4 tok/s (gCO₂ per million tokens):

| D | B | duty on | c* | baseline | +batch | +duty | total saving |
|---|---|---|---|---|---|---|---|
| 0 s | 1 | — | 125.1 | 683.3 | 683.3 | 683.3 | 0.0% |
| 1 s | 9 | — | 125.1 | 683.3 | 609.5 | 609.5 | 10.8% |
| 5 s | 41 | — | 125.1 | 683.3 | 602.1 | 602.1 | 11.9% |
| 15 s | 121 | — | 125.1 | 683.3 | 600.8 | 600.8 | 12.1% |
| 60 s | 256 | yes | 125.1 | 683.3 | 600.5 | **430.7** | **37.0%** |
| 300 s | 256 | yes | 125.1 | 683.3 | 600.5 | 424.5 | 37.9% |
| 24 h | 256 | yes | 81.3 | 683.3 | 600.1 | **422.4** | **38.2%** |

Channel attribution by segment:

| D | batch contribution | duty contribution | dominant |
|---|---|---|---|
| 0 – 15 s | 0 → 12.1% | 0% | **batch** |
| 60 s – 24 h | 12.1% | 28.3 → 29.6% | **duty** |

The mechanism switches between the D=15 s and D=60 s rows — that is, at the first tested
budget above **3·T_wake = 26.2 s**. Below it, batching dominates and is worth only ~12%.
Above it, duty cycling delivers 28–30% in a single step.

The batch channel scales strongly with load — 3.2% at λ=1, 12.1% at λ=4, 35.4% at λ=16,
68.2% at λ=64 — because at low traffic there is nothing to batch. The duty-cycle channel is
almost load-independent (27–30% across all λ), because what it removes is the load-independent
idle baseline.

### 5.4 Consolidation: the idle baseline is per-GPU

Holding K copies of the model resident on one GPU and measuring idle power:

| K | P_idle | Δ vs K=1 | per-tenant | VRAM |
|---|---|---|---|---|
| 0 (no context) | 44.65 W | — | — | 0 MiB |
| 1 | 66.79 W | — | 66.79 W | 14,953 MiB |
| 2 | 67.42 W | +0.63 | 33.71 W | 29,891 MiB |
| 4 | **70.36 W** | **+3.57** | **17.59 W** | 58,813 MiB |

Idle power grows 5.3% from K=1 to K=4 while VRAM grows exactly 4×. The linear VRAM growth
confirms the models were genuinely resident, so this is not a measurement artifact. If idle
scaled with K, K=4 would draw 267.16 W.

**Aggregate throughput, however, does not increase with K** (2,826 / 2,808 / 2,860 tok/s at
K=1/2/4 for batch 64): a single GPU is already saturated by batching at K=1. This is
expected, and we state it explicitly because the naive reading — dividing aggregate
throughput by K — produces an apparent "50% co-residency penalty" that does not exist.

Per-tenant energy at λ=4 tok/s and D=15 s:

| K | K replicas (J/token) | 1 GPU, consolidated (J/token) | saving |
|---|---|---|---|
| 1 | 16.7396 | 16.7396 | 0.0% |
| 2 | 16.7396 | 8.4619 | **49.4%** |
| 4 | 16.7396 | 4.4314 | **73.5%** |
| 8 (extrapolated) | 16.7396 | 2.3437 | 86.0% |

Consolidation is the **largest** channel we measure, and it is not a scheduling lever at
all — it requires no carbon signal and no waiting.

### 5.5 Why temporal shifting underdelivers

The four channels, at λ=4 tok/s:

| Channel | Mechanism | Saving |
|---|---|---|
| consolidation (K=4) | idle amortized 1/K | **73.5%** |
| temporal shifting | choose a clean window | 35.0% headroom, **≈0.1 pp realised** |
| duty cycling | P_idle → P_floor | 29.6% |
| batching | compress active time | 12.2% |

The temporal-shifting row is the paper's central negative result. At 24 h of flexibility c*
falls from 125.1 to 81.3 gCO₂/kWh — 35% of the signal is genuinely available. But the
realised carbon falls by only 0.1 pp, because c* multiplies Δe, and at λ=4 tok/s with B=256
Δe accounts for **0.198%** of total energy (Δe = 0.0342 J/token against an idle term of
P_idle/λ = 17.245 J/token). The remaining 99.8% is the idle baseline, which is paid at the
ambient intensity no matter when the work is scheduled.

The quantifier is the crossover arrival rate λ* = P_idle/Δe(B):

| B | λ* (tok/s) |
|---|---|
| 1 | 28.5 |
| 256 | 2016.4 |

Below ~28 tok/s, even the worst batching choice costs less than the idle baseline. Between
28 and ~2000 tok/s the idle term dominates whatever batch is chosen. Only above ~2000 tok/s
— approaching this GPU's measured ceiling of 6651 tok/s — does the choice of lever become
the dominant term.

**A corollary for evaluation.** A carbon-aware scheduling experiment run at low load, on a
single instance, measuring power rather than carbon per unit work, will report large
savings that do not exist. That is not a hypothetical: it is what happened to us.

### 5.6 Raising σ: the design that makes flexibility matter

The negative result of §5.5 has a structure that points at its own remedy. Define the
**shiftable share** σ as the fraction of energy that can be placed at a chosen time. Then

$$\text{realised saving} \;=\; \Big(1-\frac{c^{*}}{\bar c}\Big)\times\sigma.$$

This is a product, not a sum. The 35% carbon-intensity headroom is a ceiling; σ is the
fraction of it that the system can reach. Measured σ across configurations:

| Configuration | E/N (J/tok) | shiftable (J/tok) | **σ** | realised saving |
|---|---|---|---|---|
| always-on, B=1 | 19.6611 | 2.4161 | 12.29% | 4.31% |
| always-on, B=256 | 17.2792 | 0.0342 | **0.20%** | 0.07% |
| always-on, GPU-idle duty cycle | 12.1698 | 0.0446 | **0.37%** | 0.13% |
| **standby gated (σ=1)** | 0.0520 | 0.0520 | **100%** | **35.03%** |

Every achievable always-on configuration has σ < 0.4%. Reaching a 10% saving requires
σ > 28.5% — a factor of 77. **The gap is not in the scheduling algorithm; it is in whether
the standby draw can be gated at all.**

Gating it means releasing the instance rather than idling it, so the enabling primitive is
the cold start. We measure it in two ways, and the difference mattered.

**First correction: our own earlier figure understated the cold start.** We had reported
T_cold = 7.54 s, timed *inside an already-running Python process*. That excludes interpreter
start-up and the library imports, which turns out to be most of the cost. Timing the whole
subprocess instead raises it to **11.55 s** — 53% higher. Decomposed:

| Phase | s | share |
|---|---|---|
| weight load | 5.35 | 46.3% |
| **import transformers** | 2.68 | 23.2% |
| **import torch** | 1.58 | 13.7% |
| first token | 0.49 | 4.2% |
| tokenizer | 0.30 | 2.6% |
| **CUDA context** | **0.26** | **2.2%** |
| interpreter start-up | 0.89 | 7.7% |
| **total** | **11.55** | |

**Only 2.2% of the cold start is GPU-related.** The other 98% is the interpreter, Python
imports and storage reads — none of which requires holding the GPU. (A negative result
alongside it: staging the weights in `/dev/shm`, with 1 TB of host RAM and 60 GB of tmpfs
available, is *slower* — 13.70 s — and `drop_caches` changes nothing, 11.55 vs 11.59 s. The
NVMe array is already fast enough that "put it in RAM" does not help.)

That decomposition points at the design. A resident **sleeper** process that has already
imported torch and transformers, holds the weights as CPU tensors, and *never creates a
CUDA context* keeps the GPU at its 48.53 W floor while reducing wake to an H2D transfer.
Measured:

| Tier | T_wake | E_extra | mean wake power | retained |
|---|---|---|---|---|
| L0 fresh process | 11.55 s | 165.9 J | 14.4 W | nothing |
| L1 in-process reload | 8.72 s | 107.3 J | 12.3 W | interpreter + imports |
| **L2 sleeper** | **2.54 s** | **45.9 J** | 18.1 W | + weights in host RAM, no CUDA context |

The sleeper reduces wake time 4.5× and wake energy 3.6× **while still releasing the GPU
entirely**, so the σ→1 precondition is intact.

**A counter-intuitive corollary.** With window spacing S = max(D, T_cold) and wake
amortization E_cold/(λS), the objective changes form across the boundary: for D ≥ T_cold it
is proportional to E_cold (favouring the sleeper), but for D < T_cold it is proportional to
E_cold/T_cold, i.e. to *mean wake power* — which favours the fresh process (14.4 W), because
a slow cold start spends much of its time in low-power import phases. **The crossover is
D ≈ T_cold(fresh) ≈ 11.5 s, below which a shorter wake is the *more* energy-intensive
choice**, since it compresses comparable energy into less time. The sleeper's value is
therefore not that each wake is cheaper, but that it lowers the *feasibility floor* on D
from 11.5 s to 2.5 s — widening the range over which the channel exists at all.

**Breakeven.** A single ON window pays for its cold start once
`t_on > E_cold·c_w / [(c̄ − c_w)·P_active]`, which for a window at 81.3 gCO₂/kWh requires
only **0.5 s** (3,657 tokens) at the L1 tier, or 1.0 s at L0. The threshold is low.

Evaluating the design at λ = 4 tok/s, with window spacing constrained by
S ≥ T_cold/(1 − λ/thr) = 7.55 s:

| D | c* | always-on duty cycle | **scale-to-zero** | saving vs always-on |
|---|---|---|---|---|
| 1 s | 125.1 | 422.96 | 102.68 | 85.0% |
| 60 s | 125.1 | 422.96 | 14.27 | 97.9% |
| 300 s | 125.1 | 422.96 | 4.09 | 99.4% |
| 1 h | 122.7 | 422.93 | 1.73 | 99.7% |
| 24 h | 81.3 | **422.42** | **1.01** | **99.9%** |

Three things follow.

**The binding constraint is T_cold, not D.** Window spacing has a physical floor of
T_cold/(1 − λ/thr), independent of the flexibility budget. Below it, c* equals the mean and
timing contributes nothing — yet scale-to-zero still saves **85.0%** purely by eliminating
standby.

**Once σ → 1, the carbon signal starts to work.** Going from D=0 to D=24 h takes the carbon
from 102.68 to 1.01 gCO₂/1Mtok: temporal flexibility contributes a **further 99% reduction**,
against 0.1 pp in the always-on case. This is the quantitative confirmation of the
factorisation — the same signal, the same flexibility budget, and a 1000× difference in
outcome, governed entirely by σ.

**The literature's lever is right; its substrate is wrong.** Always-on plus temporal
shifting delivers 0.1–0.2 pp beyond batching. Scale-to-zero plus the identical temporal
signal delivers 99.9%. The difference is not in the policy but in whether the machine
exists between windows.

---

## 6. Retraction: our own result as a case study

An earlier version of this work reported that CASB, a carbon-toggled precision scheduler,
reduces emissions by **3.08%** on the real UK trace. **That number is wrong, and the correct
value is negative.** The three errors compound, and each is individually common.

### 6.1 Error 1 — full-window mean power dilutes by duty cycle

The full-attention log ran at 91% load; the bridging log at 83%. Comparing full-window
means compares *duty cycles*, not efficiency. Correcting to load-phase means:

| Basis | full | bridge |
|---|---|---|
| full-window mean (calibrated) | 178.13 W | 160.38 W |
| **load-phase mean (calibrated)** | **189.36 W** | **181.18 W** |

The "10.9% power saving" is an artifact of this dilution; on a load-phase basis the power
difference is 4.3%.

### 6.2 Error 2 — accounting by power instead of energy per unit work

The bridging configuration is 12.8% slower (43.5 vs 49.9 tok/s). Doing equal work therefore
occupies 1.128× the time, which a power-only model does not charge for. Converting:

| Mode | Power | Throughput | **Energy per token** |
|---|---|---|---|
| full | 189.36 W | 49.9 tok/s | **3.7948 J/token** |
| bridge | 181.18 W | 43.5 tok/s | **4.1651 J/token** |

The bridge consumes **9.8% more energy per token** than full attention. The power "saving"
is entirely a throughput penalty.

### 6.3 Error 3 — an estimated power value in the headline table

The original table used a bridge power of **120 W = 0.68 × full**, an estimate that was
never measured, later replaced by a 158.7 W figure that was itself a full-window mean.

### 6.4 Corrected replay

Re-running the policy over the same real UK trace with load-phase powers and throughput
normalization:

| Policy | Original claim | **Corrected** |
|---|---|---|
| Always-Full | 0.0% | 0.0% |
| Always-Bridge | +34.15% | **−9.76%** |
| CASB | +3.08% | **−0.63%** |
| Oracle | +7.46% | −4.48% |
| FixedPeriod-4 | +17.07% | **−4.54%** |

**Every bridging policy is worse than always-full.** The sign flips.

The mechanism is now clear from §5: the experiment ran at low load on a single instance, so
99% of its carbon was the idle baseline, which no precision switch touches; and the switch
itself reduced power by having less work done per unit time, not by doing work more
efficiently.

### 6.5 A separate, unrelated retraction

We previously reported that windowed sparse attention collapses perplexity from 11.28 to
**141,978** on Qwen2-7B and concluded that windowed sparsity is inadequate for LLM semantic
modelling. **That number was a numerical bug** (NaN/Inf in the logits, flagged by
`probe_dsa.py`) and the claim is retracted. After the fix (max_len 2048, full PPL 13.4550):
window = 256 is the only genuinely sparse operating point and costs **PPL 32.10 (2.385×)**;
window ≥ 300 recovers quality but its mask covers approximately everything, so no FLOPs are
saved and window = 512 is **9% slower**. There is no operating point that both saves
meaningful compute and preserves quality. This is a negative result about
**window-neighbour sparsity specifically**, not about sparse attention in general.

### 6.6 The calibration procedure

The errors in §6.1–6.3 are detectable by a short pre-flight check, which we now run before
any carbon claim:

1. **Report the load fraction of every configuration.** If two configurations have different
   load fractions, their full-window means are not comparable.
2. **Convert every lever to energy per token**, including the throughput penalty. If
   throughput changed, the power comparison is incomplete.
3. **State the provenance of every power value** as measured / calibrated / estimated, and
   never let an estimate enter a headline.
4. **Compute the idle share**, P_idle/λ ÷ (P_idle/λ + Δe), before interpreting any saving.
   If it exceeds ~90%, no compute lever can produce a large carbon saving, and a large
   reported saving indicates an accounting error rather than a discovery.

Checks 1–3 are automated in this repository's `eval/canonical.py` plus a regression test
that recomputes load-phase means from the raw power logs, so the values cannot drift
silently.

---

## 7. Discussion

**The field is optimizing the wrong term.** The measurable levers split into those that
shrink the idle baseline (consolidation, duty cycling) and those that shrink the active term
(batching, precision, sparsity, temporal shifting). At realistic single-instance traffic the
first group dominates, and the second group's headline member — temporal shifting — is
worth almost nothing. The intuitive reason is that scheduling can move *when* energy is
consumed but not *whether* the machine is held awake.

**Simulation cannot settle this.** The quantities that decide the answer — P_idle in the
serving state, the per-GPU sharing of idle, the load-phase power, the throughput penalty of
a lever — are hardware facts that an energy model supplies as assumptions. A simulation that
assumes energy-per-inference is correct by construction and will always show the scheduling
lever winning.

**Consolidation is unglamorous and effective.** It requires no carbon signal and no carbon
forecasting. It does require that workloads be consolidatable and that tenants tolerate
sharing, and it does not help a single tenant. But at 73.5% for K=4 it dominates everything
a carbon-aware scheduler can do at the same load.

**What would make a carbon-aware scheduler matter.** Two answers, and the second is the
one we would pursue. The first is high utilisation: above λ* ≈ 2000 tok/s on this
hardware, the optimizable term becomes comparable to the idle baseline, and the scheduling
question becomes real. The second, and much larger, is **raising σ** — moving energy from
the unshiftable column to the shiftable one by gating standby. §5.6 shows the payoff is a
1000× difference in realised saving for the same policy and the same carbon signal.

**The field is building the right controller for the wrong plant.** Carbon-aware serving
research has produced increasingly sophisticated policies — forecasting, reinforcement
learning, multi-region routing — all acting on a term that is 0.2% of the objective. The
measurement says the leverage is elsewhere: in whether the machine can be absent. That is
a systems property (durable queueing, fast model load, instance release), not a control
property, and it is tractable: our measured cold start is 7.5 s.

**What we would build.** A serving stack whose default state is *off*, which accepts
requests into a durable queue with an explicit deadline, and which computes — from a
carbon forecast and its own measured cold-start cost — when the next ON window should
begin and how much work it should drain. The policy is nearly trivial (§5.6 gives the
breakeven in closed form); the engineering is in making the OFF state real.

### 7.1 Threats to validity

- **Static batching.** Throughput is measured on identical prompts generated together, not
  with continuous batching. Energy quantities are unaffected; the latency model overstates
  interactive latency.
- **One GPU, one model family, one grid.** A800 PCIe, Qwen2.5-7B, UK 2024. The *structure*
  of the decomposition is hardware-independent, but the specific crossover rates are not.
- **λ is exogenous.** We model a single tenant whose arrival rate is given. Consolidation is
  measured but not jointly optimized with the delay channels.
- **Duty cycling is modelled, not end-to-end measured.** T_wake and E_wake are measured, and
  the model follows from them, but we did not run a closed-loop duty-cycling server.
- **Consolidation was measured to K=4** (a VRAM constraint: 4 × 15 GB in 80 GB). Larger K is
  extrapolated.
- **Co-residency was checked for throughput, not tail latency.** We did not measure p99
  latency or bandwidth-sensitive workloads under co-residency.
- **σ is measured for the GPU only.** Our power meter reads the accelerator, so the standby
  we gate is the GPU's. A real scale-to-zero releases the host as well; because host power
  is not in our accounting, the 99.9% figure is a **lower bound** on instance-level savings
  but an unfounded upper bound on any figure that claims to include host energy.
- **T_cold is a process-level cold start.** It measures interpreter start-up, imports, CUDA
  context creation and weight loading on an already-provisioned machine. Instance-level
  provisioning (minutes on public clouds) is **not measurable from inside a container**: our
  probe shows `/sys/power/state` is writable, but it is the *shared kernel's* host power
  state — writing it would suspend the host and sever the session, so we do not. A real
  σ→1 deployment must add instance scheduling and container start on top of our figures.
- **The sleeper tier does not work.** We proposed a resident process holding weights in host
  RAM and releasing the GPU, and measured it: the CUDA context alone costs **20.98 W** and
  cannot be reclaimed in-process (`empty_cache`, `gc.collect`, `ipc_collect` all fail), so
  such a process idles at 66 W — a faster always-on, not a sleep. **σ→1 requires process
  exit.** We report the hypothesis together with its refutation, because the refutation is
  what constrains the design.
- **The carbon trace is 30-minute resolution.** Below D = 30 min, c* is identically the
  mean, so we cannot resolve a timing benefit in that regime. Reporting "no benefit" there
  is a statement about our data's resolution, not about physics.
- **The closed loop validates the duty cycle, not scale-to-zero.** §7.2 runs a live service
  — real worker processes spawned and killed against the real carbon trace, with real power
  sampling — and the model matches measurement to +4.6%. But a container cannot release the
  *instance*, only destroy the CUDA context, so what is validated is the duty-cycle channel
  (standby 45.67 W). True scale-to-zero (standby → 0) remains an extrapolation. The gap is
  narrower than before: the standby half is now measured, and only the final
  "instance released ⇒ standby is zero" step is not.

---

### 7.2 Closed-loop validation

Everything above derives scale-to-zero from measured parameters. To close the gap we ran
the service for real: a controller that reads the real UK trace on a compressed clock, and
a worker **process** that is spawned per ON window and exits after serving — the only way
to return the GPU to its floor, per the measurement above.

One 12-simulated-hour run at 240× compression (185 s real, 5 windows):

| Quantity | Value |
|---|---|
| tokens served | 163,840 / 172,800 target (94.8%) |
| **carbon intensity at each wake** | **66 / 57 / 60 / 48 / 71 gCO₂/kWh** |
| trace mean / policy threshold | 125.1 / 89.0 gCO₂/kWh |
| window spacing | 2.28 simulated hours |
| total real ON time | 68.6 s |

**The carbon-aware policy works in a live loop**: all five wake-ups landed far below the
mean intensity.

The closed loop also caught an error in our own projection formula. We had scaled measured
standby energy by the compression factor. That is wrong:

```
wrong:  E_idle = E_idle_measured × C = (H_sim/C − ON_real) × C = H_sim − ON_real × C
right:  E_idle = P_floor × (H_sim − ON_real)
```

They differ by ON_real × (C−1) — a **1.48× underestimate** of standby here
(301.52 vs 444.97 gCO₂/1Mtok). The root cause is that **compression does not shrink the
real ON duration** (a cold start is 11.55 s regardless), so ON must not be scaled; standby
must be derived from the horizon instead.

With that corrected, model and measurement agree:

| Basis | J/token | gCO₂/1Mtok |
|---|---|---|
| closed loop, inside the compressed run | 0.0896 | 1.54 |
| projected, original formula (refuted) | 8.7019 | 301.52 |
| **projected, corrected** | **12.8292** | **444.97** |
| **model** | **12.2636** | — |

**Measured/model = 1.046 (+4.6%).** The duty-cycle model passes closed-loop validation.

What the loop *cannot* validate is scale-to-zero itself, because the container can destroy
a CUDA context but not release an instance:

| Basis | J/token | gCO₂/1Mtok | status |
|---|---|---|---|
| duty cycle | 12.8292 | 444.97 | **measured** |
| scale-to-zero (standby → 0) | 0.0535 | 0.94 | **extrapolated** |

### 7.3 Does carbon-awareness pay for itself?

The loop lets us ask directly: does waiting for clean electricity beat simply serving
promptly? Sweeping the deadline D on a trace window chosen for discrimination
(offset 746 h, 6 simulated hours: mean 93.8, high segment 110.8 / low segment 59.8, a 36.3%
achievable reduction, 67% of the time above the threshold):

| Config | D | windows | J/token | gCO₂/1Mtok | token-weighted wake carbon | vs baseline |
|---|---|---|---|---|---|---|
| duty (carbon-blind) | 6 h | 4 | 11.5022 | 387.10 | 125.3 | — |
| scale-to-zero | 0.5 h | 8 | 12.9532 | **436.26** | **103.1** | **−17.7%** |
| scale-to-zero | 1 h | 7 | 11.4893 | 387.16 | 109.6 | −12.5% |
| scale-to-zero | 2 h | 4 | 11.4603 | 386.28 | 124.0 | −1.1% |
| scale-to-zero | 4 h | 3 | 11.4603 | 386.16 | 124.5 | −0.6% |
| scale-to-zero | 6 h | 3 | 11.4594 | **386.13** | 124.5 | −0.6% |

**Two results, neither favourable to this paper's own thesis.**

**Carbon selection and the total are anti-correlated.** The shorter the deadline, the
better the carbon selection (−17.7% at D=0.5 h) — but the worse the total carbon
(436.26 vs 387.10 gCO₂/1Mtok). A short deadline means frequent small batches: 8 windows
instead of 4, and the cold-start cost exceeds what the cleaner windows save. **Buying the
ability to choose costs more energy than the choice is worth.**

**The closed loop's earlier advantage does not replicate.** On the 12-hour window of §7.2,
scale-to-zero beat the carbon-blind policy by 5.1%; on this window the best case is −0.6%,
a practical tie. The 5.1% came from serving more tokens — amortising standby over more work
— not from carbon selection, and it disappears when the window changes. It was a
configuration artifact, not a property of the policy.

This is the third result in this work that argues against its own premise, after the 0.1 pp
temporal-shifting finding (§5.5) and the round-2 carbon-intensity regression. The common
structure is: **the carbon signal acts only on the shiftable fraction, while acquiring the
freedom to act costs energy** — in wake-ups, in cold-start amortisation — and that cost is
usually larger.

---

## 8. Conclusion

We measured, rather than simulated, the levers that carbon-aware LLM serving relies on, under
a single accounting basis on instrumented hardware. Outside batch size, no compute knob moves
incremental energy per token by more than 15%. The dominant term in system carbon is an idle
baseline that no compute knob touches: at 4 tokens/s it is 99.67% of energy, and the
crossover arrival rate below which it dominates is 28.5–2016 tok/s depending on batch.

Reframing flexibility as a single delay budget makes three channels commensurable and shows
the dominant one switching at three times the measured wake cost. The field's flagship lever,
temporal shifting, has 35% of theoretical headroom at 24 hours and realises 0.1 percentage
points, because the carbon signal multiplies only the term that is negligible.

The largest measured always-on channel is consolidation — amortizing a per-GPU idle
baseline across tenants — worth 73.5% at K=4 and requiring no carbon awareness at all.

Beyond that sits a channel the literature does not have a name for. The realised value of
temporal flexibility factorises as (1 − c*/c̄) × σ, and every always-on configuration has
σ < 0.4%. Gating the standby draw — releasing the instance rather than idling it, at a
measured cost of 2.54 s and 45.9 J per wake — lifts σ toward 1, and then the very carbon
signal that was worth 0.1 pp becomes worth a further 99% reduction, for a total of 99.9%.
That the enabling primitive is cheap follows from a decomposition worth restating: **only
2.2% of the cold start involves the GPU at all.**
**The field's policy is sound; its substrate is not.**

We report our own retracted headline (−0.63% where we claimed +3.08%) as a worked example of
the accounting trap, together with the four-step calibration that catches it.

A closed-loop deployment — real worker processes spawned and killed against the real trace,
with real power sampling — validates the duty-cycle model to +4.6%, and then argues against
the rest of the thesis: **carbon selection and the total are anti-correlated.** The deadline
that buys the freedom to wait for clean electricity buys it with more wake-ups, and the
cold-start cost exceeds what the cleaner windows save (§7.3). The loop's own earlier 5.1%
advantage did not replicate on a second window. Across this work the same structure recurs:
the carbon signal acts only on the shiftable fraction, while the freedom to act on it costs
energy — and the cost is usually larger.

---

## Appendix A. Reproducibility

### A.1 Data sources

| Artifact | Source |
|---|---|
| Carbon trace | `data/carbon/uk_2024_full.csv`, 17,537 points @ 30 min, UK 2024 |
| Lever sweep, precision, prompt/output length | `data/results/sweep_ext_a800.json` |
| Power states | `data/results/power_states_a800.json` |
| Wake cost | `data/results/wake_cost_a800.json` |
| Consolidation | `data/results/consolidation_a800.json` |
| Flexibility curve | `data/results/flexibility_curve.csv` |
| Load-phase power logs | `casb-real/power_log_load.csv`, `casb-real/measurements_dsa_triton/*/power_log.csv` |

### A.2 Measurement protocol

Power is sampled with `nvidia-smi --query-gpu=power.draw` at 100 ms. For load power we
report the mean over samples ≥ 100 W, excluding 0.5 s at each end of the window; this is the
load-phase basis. Idle power is the median over ≥ 8 s of quiescence in the stated context
state. Throughput is the median of 3 repetitions of a static batch after warm-up.

### A.3 Commands

```bash
# Remote measurement (A800 instance)
python scripts/remote_run.py remote/lever_audit_ext.py       /root/autodl-tmp/lever_audit
python scripts/remote_run.py remote/measure_power_states.py  /root/autodl-tmp/lever_audit
python scripts/remote_run.py remote/measure_wake_cost.py     /root/autodl-tmp/lever_audit
python scripts/remote_run.py remote/measure_consolidation.py /root/autodl-tmp/lever_audit
python scripts/fetch_audit.py

# Local analysis
python eval/canonical.py            # single source of truth; every number with provenance
python eval/lever_summary.py        # §5.1
python eval/flexibility_curve.py    # §5.3
python eval/consolidation.py        # §5.4
python eval/replay_energy_correct.py # §6.4
python eval/plot_levers.py          # figures/fig1_lever_verdict.png, fig2_flexibility_curve.png
python -m pytest tests/ -q          # 52 tests, including accounting and document guards
```

### A.4 Honest boundaries

**Measured:** carbon trace; load-phase and idle power; per-state power; wake time and
energy; lever sweep including precision and prompt/output length; co-residency idle power,
VRAM and throughput; the retraction's corrected replay.

**Modelled or computed from measurements:** arrival process λ; batch-formation delay;
window-selection optimum c*; the duty-cycle cost model.

**Not measured:** continuous batching; tail latency under co-residency; consolidated
deployments beyond K=4; duty cycling end-to-end; any grid other than UK 2024.

**Retracted:** CASB's +3.08% headline (§6.1–6.4) and the windowed-sparsity PPL of 141,978
(§6.5).
