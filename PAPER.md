# Selection Only Multiplies the Shiftable Share: A Measured Lever Hierarchy for Carbon-Aware LLM Serving

**Anonymous Author(s)** — Anonymous Institution

*(Preprint. Every number is measured on a single NVIDIA A800 PCIe GPU against a real UK 2024
grid carbon-intensity trace, unless it is explicitly labelled as computed from measurements or
as an extrapolation. The boundary is stated in §4.6 and again in Appendix A.4.)*

> **Relationship to the earlier CASB draft.** An earlier version of this manuscript reported
> that a carbon-toggled precision scheduler reduced emissions by 3.08%. **That headline is
> retracted** (§6): it compounded three accounting errors, each individually common, and the
> corrected value is negative. We keep the retraction in the paper because the errors are the
> same failure the field is structurally exposed to, and because the correction is what forced
> the framework below.

---

## Abstract

Carbon-aware LLM serving is a large and mostly simulated literature. Systems shift work in
time, switch precision, skip attention blocks, or route across regions in response to a carbon
signal, and the reported savings are computed from an energy model rather than from a power
meter. We measure every lever this literature relies on — on one A800, against a real UK 2024
trace (17,537 half-hour points, mean 125.1 gCO₂/kWh) — under a single accounting basis:
incremental energy per token, Δe = (P_active − P_idle)/throughput, with P_idle taken in the
serving state.

The result is a decomposition that decides which levers can matter at all. With arrival rate λ,

$$\frac{C}{N} = \bar{c}\cdot\frac{P_{idle}}{\lambda} + c^{*}\cdot\Delta e(B),$$

the only term a scheduler can touch is a **product**: the carbon intensity c* of the window it
chooses, times the share σ of energy that can be moved at all. **Realised saving =
(1 − c*/c̄) × σ.** Selection and shiftability are multiplicative, and for every always-on
configuration that batches its traffic, **σ < 0.4%** at λ = 4 tok/s — and it is a function of λ,
rising to 50% at λ* (§7). That one number explains all four findings.

1. **Only batch size is a first-order lever** — 70.6× in Δe over B = 1 → 256, against 1.13× for
   prompt length, 1.10× for precision (fp16 is the *worse* choice) and 1.03× for output length —
   and batch is a **throughput** lever, not a power lever: power rises 56.3% while Δe falls
   70.6×. Because the unoptimizable term is P_idle/λ, there is a crossover arrival rate
   λ* = P_idle/Δe(B): **28.5 tok/s** at B=1 and **2016.4 tok/s** at B=256. Below the first,
   nothing a compute knob does is worth much; between them, the idle baseline dominates whatever
   knob is chosen.
2. **Temporal shifting — the field's flagship lever — is the weakest one.** At λ = 4 tok/s it has
   35% of headroom in the carbon signal at 24 h of flexibility and delivers **0.06 percentage
   points**, because the carbon signal multiplies only the placeable energy, which at λ = 4 tok/s
   is **0.198%** of the total.
   We confirm this end-to-end rather than by arithmetic: in a live service, sweeping the request
   deadline from 0.5 h to 6 h changes the carbon intensity at which work is actually done by
   **17.7%** and the total energy the horizon consumes by **0.37%**.
3. **The levers that do move σ are capacity decisions, not control decisions, and we measure
   both.** The idle baseline is **per-GPU, not per-model**: four co-resident models cost 70.36 W
   against 66.79 W for one while VRAM grows exactly 4×, worth **73.5%** per tenant at K=4 with
   no carbon signal and no throughput penalty. Gating the standby by **exiting the worker
   process** — which measurement shows is the only way to return the accelerator to its floor — is
   worth **28.6% of GPU energy** over five repetitions (95% CI 27.2–30.0%; §4.5) — an upper bound
   on the node-level figure, because our meter reads the accelerator and not the host (§3.5).
4. **The step that would make the carbon signal matter is the one step we cannot measure.**
   Lifting σ toward 1 requires the *instance* to be released so standby reaches zero. From
   inside a container we can measure the process-exit floor (45.67 W) but not instance release,
   so we report the σ → 1 scenario explicitly as **conditional**, and we state plainly that the
   field's headline claims depend on exactly this assumption.

We close with the accounting trap that produced our own retracted headline (−0.63% where we
claimed +3.08%) and the four-check pre-flight procedure that catches it.

---

## 1. Introduction

The operational carbon cost of LLM inference is receiving sustained attention, and the
literature has converged on a small set of levers: run when the grid is clean, skip computation
when the grid is dirty, or move the request to a cleaner region. Papers report double-digit
percentage savings, and the systems grow steadily more sophisticated — forecasting,
reinforcement learning, multi-region routing.

What is scarce is a **measurement of whether the levers work**. The dominant methodology is
simulation: model an energy per inference, apply a carbon trace, report the difference. That is
a reasonable way to explore a scheduling space, but it embeds two assumptions that are rarely
tested — that average power is a proxy for energy per unit of work, and that the scheduling
variable is a large share of the objective.

This paper tests both. We take a single A800, a real carbon trace and a power meter
(nvidia-smi at 100 ms), and we measure each lever independently under one accounting basis. We
do not propose a new scheduler; we report which schedulers *could* work and why not.

**Why the accounting basis matters.** A serving system's energy over a horizon H is

$$E = P_{idle}\cdot H + (P_{active} - P_{idle})\cdot t_{active},$$

and the first term is fixed by H — that is, by the arrival rate, not by any compute knob.
Reporting `P_active` per token folds that baseline into the numerator and makes a low-throughput
configuration look better than it is. The error is not small: it flipped the sign of our own
earlier result (§6).

**Why the decomposition matters.** Once the idle term is separated, the optimizable part is not
a sum of independent effects but the product c*·Δe. Any policy that acts on *when* work runs
therefore acts on a term that is scaled by σ, the share of energy that can be moved. Reading σ
off the hardware changes the conclusion about which research direction is worth pursuing, and
that is the contribution here.

Our contributions are empirical and methodological:

- **A measured hierarchy of levers** (§5.1): outside batch size, nothing moves Δe by more than
  15%.
- **A decomposition with a crossover rate** (§3.2, §5.3): E/N = P_idle/λ + Δe(B), and the λ*
  that separates the two regimes.
- **A flexibility–carbon curve** (§5.3) placing batching, duty cycling and temporal shifting on
  one axis (the deadline budget D) and measuring where the dominant channel switches.
- **A consolidation result** (§5.4): the idle baseline is per-GPU, worth 73.5% per tenant at K=4
  — larger than every lever the field targets, and it requires no carbon awareness.
- **A measured σ, and therefore a bound on carbon-aware scheduling** (§5.5). σ < 0.4% for every
  batched always-on configuration at λ = 4 tok/s; a live-loop sweep confirms that a 17.7%
  improvement in carbon *selection* moves the horizon's total energy by 0.37%.
- **The design that does raise σ, measured end-to-end** (§5.6): process-exit gating, worth 28.6%
  [27.2, 30.0]% across five repetitions and validated as a live service (a repeated closed-loop
  campaign, §4.5), together with the graceful-sleep design that measurement refuted and the
  cold-start decomposition (only 2.2% of it involves the GPU).
- **A retraction with a calibration recipe** (§6), because the failure mode we hit is the one
  the field is structurally exposed to.

---

## 2. Related work

### 2.1 Carbon-aware serving

Spatio-temporal shifting is the field's dominant lever. Radovanović et al. (2022) shift batch
workloads to low-carbon windows; Attenni et al. (arXiv:2512.08725) study spatio-temporal
shifting for serverless workloads and report up to 85% in simulation; GAR and CarbConscious
route or schedule against a carbon signal. EmbAdvisor and "Cache Your Prompt When It's Green"
couple carbon awareness to KV-cache management.

Two recent works sharpen the framing toward energy rather than power. Liu et al.
(arXiv:2605.11733) argue for an energy-to-token accounting in LLM serving, and "Watt Counts"
(arXiv:2604.09048) presents a large measurement study (5000+ experiments, 50 LLMs, 10 GPUs) of
inference energy. We are aligned with both and differ in emphasis: rather than characterising
energy per model or per workload, we ask **which scheduling lever changes it**, and we measure
that under a single accounting basis on hardware we can instrument.

### 2.2 What is not measured

Across this literature the saving attributed to a lever is usually computed from an energy
model rather than measured, and the baseline is usually `P_active` rather than the incremental
power over idle. To our knowledge no prior work reports the crossover arrival rate at which the
idle baseline overtakes the optimizable term, measures whether that baseline is shared across
co-resident models, or reports the shiftable share σ that bounds what any carbon-aware policy
can deliver.

### 2.3 Compute reduction as carbon reduction

A parallel literature treats compute reduction as carbon reduction: sparse attention, windowed
attention and reduced precision are all motivated partly by energy. We measure these directly
(§5.1) and find them flat in Δe. Precision deserves emphasis because it is the most commonly
assumed energy lever: bfloat16 beats float16 at every batch size we tested (mean Δe ratio 1.103,
so fp16 is 10.3% worse) and no configuration inverts this.

---

## 3. Accounting framework

### 3.1 Incremental energy per token

For a serving configuration with measured **load-phase** power P_active, aggregate throughput
`thr`, and serving-state idle power P_idle:

$$\Delta e = \frac{P_{active} - P_{idle}}{\text{thr}} \quad [\text{J/token}]$$

We report Δe rather than P_active/thr throughout — at batch 1 the two differ by a factor of 1.57
(3.7959 vs 2.4161 J/token) — and the *baseline* choice is the sharper trap: §6 shows it can flip a
conclusion's sign.

**Choice of P_idle.** Four idle states are measurable on this GPU and they differ by up to 25 W:
no CUDA context (45.67 W), context without a model (70.00 W), context with the model loaded
(68.98 W), and torch imported but no context (45.18 W). Only the third is the correct baseline
for a serving system; using the fourth — which is what an idle measurement taken at process
start records — overstates Δe by about 20%. We treat the baseline as a first-class experimental
parameter and guard it with a regression test.

### 3.2 The decomposition and the crossover rate

With token arrival rate λ (exogenous), the horizon is H = N/λ, so

$$\frac{E}{N} = \frac{P_{idle}}{\lambda} + \Delta e(B),
\qquad
\frac{C}{N} = \bar{c}\cdot\frac{P_{idle}}{\lambda} + c^{*}\cdot\Delta e(B).$$

The first term does not depend on any decision: it is the GPU being awake for H. The
optimizable share is c*Δe/(c*Δe + c̄·P_idle/λ), which vanishes as λ → 0, and the crossover
arrival rate at which the two terms are equal is

$$\lambda^{*} = \frac{P_{idle}}{\Delta e(B)}.$$

### 3.3 Flexibility as a scalar

We define the **flexibility budget D** as the maximum delay, in seconds, that a request may
absorb. Every delay-shaped lever is a function of D, and they open at different scales:

| Channel | Opens at | Mechanism |
|---|---|---|
| batching | seconds (B/λ) | Δe(B) decreases |
| duty cycling / gating | minutes (≫ T_wake) | P_idle → P_floor |
| temporal shifting | hours | c* decreases |
| consolidation | — (not a delay lever) | P_idle amortized over K tenants |

The first three are one decision viewed at three time scales; the fourth is orthogonal and is
measured separately (§5.4).

### 3.4 Selection × shiftability

Any policy that reacts to the carbon signal can only move the energy that is *placeable*. Write
σ for the shiftable share of energy, c* for the mean intensity at which that share is actually
placed, and c̄ for the mean intensity of the horizon. Then

$$\text{realised saving} \;=\; \Big(1-\frac{c^{*}}{\bar c}\Big)\times\sigma .$$

The first factor is what a forecaster or a controller can influence; the second is a property of
the *plant*, not of the policy. This is a product, not a sum — which is why a 35% improvement in
selection can be worth nothing at all. §5.5 measures σ; §5.6 measures the one design we found
that raises it.

### 3.5 What this accounting excludes: the host

Every number in this paper is **GPU-only**, because our meter is `nvidia-smi` reading the
accelerator. A deployment's energy is

$$E_{node} = E_{gpu} + E_{host}, \qquad
E_{gpu} = P_{idle}\cdot H + (P_{active} - P_{idle})\cdot t_{active},$$

and the second term is measured here while the first is not. This matters specifically for the
paper's positive claim, so we state it before making it: **gating the accelerator's standby
removes `(P_idle − P_floor)·H` of *GPU* energy. If the host keeps running the queue — which is
exactly what a durable-queue service must do — the host's draw is unchanged, and the node-level
saving is the GPU's saving scaled by the GPU's share of node energy:**

| P_host (assumed) | P_node idle | GPU share | node-level saving (vs 28.6% GPU-only, §4.5) |
|---|---|---|---|
| 0 W (GPU only, what we measure) | 69.0 W | 100.0% | **28.6%** |
| 20 W | 89.0 W | 77.5% | 26.2% |
| 40 W | 109.0 W | 63.3% | 21.4% |
| 80 W | 149.0 W | 46.3% | 15.6% |
| 150 W | 219.0 W | 31.5% | 10.6% |

These rows are arithmetic on a parameter we did **not** measure; a serving host idle at 40 W
would turn our 28.6% into 22%, and at 80 W into 13%. Two consequences run through the rest of the
paper. First, every saving we report is an **upper bound on node-level saving** unless the host
is also taken off the clock — this is the opposite of the "lower bound" phrasing an earlier draft
of this work used, and it is the single largest correction in this revision. Second, the σ → 1
argument of §5.7 is conditional twice over: standby must reach zero *and* the host must stop
drawing. Measuring the host needs a meter we do not have in a container; §A.5 specifies the
experiment (E2) that closes it.

### 3.6 Duty cycling

If the accelerator can be returned to a lower-power state during idle, with wake cost T_wake
and E_wake, the standing cost falls from P_idle to P_floor. The net benefit over always-on is
(P_idle − P_floor)/λ − P_idle/thr, positive whenever thr > λ·P_idle/(P_idle − P_floor). On our
hardware P_idle/(P_idle − P_floor) = 2.96, so the channel is viable whenever throughput exceeds
2.96λ — satisfied by a wide margin at every load we test. The fraction of the idle term that
gating can remove is (P_idle − P_floor)/P_idle = **33.8%** on canonical's idle pair
(68.98/45.67 W) — but that pair is the most favourable of the ones measured, and §4.5's
repetitions put the achievable saving at 28.6%.

Whether that state is reachable at all is an empirical question, and the answer on this
platform is restrictive: as §5.2 shows, the floor is reachable **only by process exit**.

---

## 4. Experimental setup

### 4.1 Hardware and measurement

One machine: an NVIDIA A800 PCIe 80 GB with 1 TB of host RAM. Power is sampled with
`nvidia-smi --query-gpu=power.draw` at 100 ms. Load-phase means are reported (samples ≥ 100 W,
0.5 s trimmed at each end), because full-window means are diluted by the duty cycle and are
therefore not comparable between configurations (§6.1).

### 4.2 Model and service model

Qwen2.5-7B-Instruct in bfloat16 unless stated. Aggregate throughput is measured over a static
batch of identical prompts generating 128 tokens; the reported number is the median of 3
repetitions after warm-up.

**Service-model limitation.** Our throughput measurement is a *static* batch: identical prompts
generated together. Production serving uses continuous batching, so our latency model overstates
end-to-end latency for interactive traffic. The energy quantities do not depend on this choice,
but cross-system latency comparisons would not be valid.

### 4.3 Carbon trace

Real UK 2024 grid carbon intensity, 17,537 half-hour points, mean 125.1, min 14.0, max
303.0 gCO₂/kWh.

### 4.5 Uncertainty and repeatability: measured, not assumed

**Every result in this paper except this section is a single run per configuration.** The 24 h,
12 h and deadline-sweep service runs are one run each; the lever sweeps are one measurement per
point. We therefore ran a repeatability campaign (**E4**, `remote/repeat_and_ci.py`: n = 5
independent repetitions per configuration in a seeded-randomised order, two sessions on the same
instance, 35 rows) and report what the setup can and cannot resolve.

#### 4.5.1 What the repeats measured

| Quantity | Mean | 95% CI | sd | Resolvable? |
|---|---|---|---|---|
| Δe(B=1) | 2.514 | [2.463, 2.565] | 0.041 | yes |
| Δe(B=16) | 0.1686 | [0.1650, 0.1722] | 0.0029 | yes |
| Δe(B=64) | 0.05388 | [0.05342, 0.05433] | 0.00037 | yes |
| Δe(B=256) | 0.03357 | [0.03316, 0.03399] | 0.00033 | yes |
| **batch lever span Δe(1)/Δe(256)** | **74.9×** | **[72.8, 76.9]** | 1.66 | yes |
| always-on, J/token | 17.586 | [17.011, 18.161] | 0.463 | yes |
| gated, J/token | 12.550 | [12.371, 12.730] | 0.145 | yes |
| closed loop, J/token | 11.690 | [11.683, 11.697] | 0.006 | yes |
| Δe share of energy, λ=4, B=256 | 0.191% | [0.183%, 0.200%] | — | yes (order of magnitude) |
| **gating saving vs always-on** | **28.6%** | **[27.2%, 30.0%]** | 1.1 pp | yes |

Three consequences. The first two **revise claims made elsewhere in this paper**, and §5.1, §5.2
and §5.6 now carry the revised values.

**The lever hierarchy reproduces; its point estimate shifts.** The batch span over five
repetitions is **74.9× [72.8, 76.9]** against 70.6× from the original static sweep: the same
structure — two orders of magnitude against 1.13× for the next lever — but 6% higher, with the CI
excluding 70.6×. Per-point Δe moves a few percent as well: Δe(B=1) 2.514 [2.463, 2.565] vs 2.4161
(+4.0%), Δe(B=256) 0.03357 [0.03316, 0.03399] vs 0.0342 (−1.8%). The *hierarchy* is stable across
session and driver; the *absolute values* are not.

**The gating saving is 28.6%, not 33.7%.** The gateable fraction is
(P_idle − P_floor)/P_idle, and that ratio depends on which session's idle pair is used. Canonical's
pair (68.98 / 45.67 W) gives 33.8%; this session's calibration gives
(66.65 − 46.62)/66.65 = **30.0%**; and the five repetitions, each with its own measured idle and
floor, give **28.6% [27.2%, 30.0%]**. The 33.7% quoted in earlier versions used the most favourable
of the available pairs. **The revised headline is 29%**, and it is the only gating number this
paper should be cited for.

**"Three routes agree to 0.03%" does not survive repetition.** That claim compared a two-term
model, a σ analysis and a closed-loop run — but all three were evaluated with the *same* floor
constant (45.67 W), so they were never three independent measurements. Recomputed with the
session's own floor, the live closed loop (11.690 [11.683, 11.697]) and the gated model
(12.550 [12.371, 12.730]) differ by **−0.86 J/token, −6.85% [−1.04, −0.68]** — 48× larger than the
0.03% the earlier draft claimed as agreement. The defensible statement is narrower: the model and
the live loop agree only when they are given the same floor, and they differ by ~7% when each uses
its own. §5.6 is rewritten accordingly.

#### 4.5.2 The resolution floor

Repeatability is bounded by the idle-state measurement, not by statistics. **The same logical idle
state, measured in different sessions and by different scripts, spreads far more than repetitions
within one session do:**

| Logical state | Values seen (n) | Cross-session spread | Within-session sd (n=5) |
|---|---|---|---|
| serving idle | 68.98, 66.35, 67.15, 66.65 W (4) | **3.9%** | 1.15% (always-on) |
| process-exit floor | 45.67, 45.09, 48.53, 46.92, 46.62 W (5) | **7.4%** | 0.69% (gated) |
| context-only | 70.00, 65.62, 67.44, 67.05 W (4) | **6.5%** | — |
| pre-context | 45.18, 45.18, 46.61, 46.43 W (4) | **3.1%** | — |

Any single-run comparison whose effect is smaller than the spread of its dominant idle term is not
resolvable: quantities dominated by the serving idle carry a ~4% floor, and floor-dominated
quantities (gating, the closed loop's standby term) carry a **~7%** floor — not the ~3% an earlier
draft asserted. The sub-percent numbers this paper quotes are therefore **consistency checks, not
measurements**:

| Claim | Value | Can this setup resolve it? |
|---|---|---|
| batch lever vs everything else | 74.9× [72.8, 76.9] | **Yes** — CI ±2.8%, and two orders from 1 |
| Δe share at λ=4, B=256 | 0.191% [0.183%, 0.200%] | **Yes** — two orders from 100% |
| gating vs always-on | 28.6% [27.2%, 30.0%] | **Yes** — 4× the floor |
| consolidation K=4 | 73.5% (single run, not repeated) | **No** — no interval exists for it |
| selection improves while the total does not | 17.7% vs 0.37% (single runs) | Marginal — each is below the floor, but the *contrast* is 50× |
| three-route agreement on gated J/token | −6.85% [−1.04, −0.68] J/token | **No** — the claimed 0.03% is 48× finer than our resolution on this difference |
| 24 h live-loop spread across duty cycles | not repeated (one deadline/window configuration) | **No** |
| time-selection contribution | 0.06 pp (single run) | **No** — below the floor |
| carbon-aware vs carbon-blind selection | +15.5% (one repeat of one policy) | **No** — cannot resolve the 0.6–5% range |

`eval/uncertainty.py` regenerates both tables from `data/results/repeat_a800.json`; every number
in this section is printed by that script rather than hand-copied.

### 4.6 What is measured and what is not

**Measured:** load-phase and idle power in every stated context state; per-state power; wake
time and wake energy; the lever sweep including precision, prompt length and output length; the
cold-start phase decomposition; co-residency idle power, VRAM and throughput; the closed-loop
service run, including its per-window power and carbon.

**Modelled** (computed from measured quantities): the arrival process λ; the batch-formation
delay (B−1)/2λ; the window-selection optimum c*; the duty-cycle cost that follows from measured
P_floor, T_wake and E_wake on the trace.

**Not measured:** continuous batching; tail latency under co-residency; consolidated
deployments beyond K=4; *instance-level* standby and cold start; any grid other than UK 2024.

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

Power rises 56.3% while Δe falls 70.6×. **Batch size is a throughput lever, not a power lever**,
and a study that reported only power would draw the opposite conclusion.

The remaining levers are flat for interpretable reasons. Prompt length varies the prefill share
by 45× (28 → 1259 characters) and moves Δe by 12.9%. Output length, which changes the
prefill/decode ratio and the amortization of start-up cost, moves it by 2.8%. Precision is
discussed in §2.3.

These sweeps were repeated on a second physical A800: the span (70.6× vs 69.3×), the ordering
and the *direction* of every lever reproduce, while the absolute Δe values require per-card
calibration because the floor itself differs by about 1.7 W between cards. The structure is a
property of the accounting; the constants are a property of the card.

**Caveat on what this hierarchy is a hierarchy of.** Every row above is measured on *static*
batches of identical prompts — our service model, not a production one (§4.2). Continuous batching
reaches concurrency differently, and three levers that matter in practice are not tested here at
all: fp8/int8 weights, KV-cache quantization, and speculative decoding. The claim this table
supports is therefore narrow and we state it narrowly: *under a static-batch service model on this
hardware, Δe is dominated by batch size and nothing else moves it by more than 15%.* Whether that
verdict survives a real serving stack is an open measurement; E3 (§A.5) specifies it.

### 5.2 Power states, the gateable margin, and the cost of waking

| State | Power | SM clock |
|---|---|---|
| no CUDA context, process exited (context-residual session) | **45.67 W** | — |
| no CUDA context, process start (power-states session) | 48.53 W | 210 MHz |
| context, no model | 70.00 W | 1410 MHz |
| context + model (serving idle) | **68.98 W** | 1410 MHz |
| after freeing cached memory | 67.16 W | 1410 MHz |
| torch imported, no context | 45.18 W | — |

The two floor rows are two measurement sessions, not a disagreement: 48.53 W is what the card
draws at process start, 45.67 W what it returns to after the process that held the context exits.
We use 45.67 W throughout, because it is the state a gated service actually reaches.

Four findings constrain the gating channel. Freeing the model does **not** reduce power
(68.98 → 67.16 W), so model residency is not the cost. Holding a CUDA context pins the SM clock
at 1410 MHz and prevents the 210 MHz state. Power capping is unavailable on this instance: the
limit is queryable (min 150 W, max 300 W) but the set attempt failed with `Insufficient
Permissions` — a container capability, recorded in the run log rather than in a stored artifact
(`LEVER_AUDIT.md` §B.1). And the channel from P_idle to P_floor is closed *except* by releasing
the context, which the only way we measured to do is to exit the process.

The physical floor is therefore 45.67 W, so gating removes **33.8%** of the serving idle
baseline: from 68.98 W to 45.67 W. At λ = 4 tok/s and B = 256 that is a total energy change from
17.2792 to 11.4552 J/token. **All of these are GPU-only figures**, and — more importantly — they
are what this *idle pair* implies, not what repeated measurement delivers: with each of five
repetitions carrying its own measured idle and floor, the saving is **28.6% [27.2%, 30.0%]**
(§4.5). We therefore quote **~29%** as the gating saving from here on, and §3.5 scales *that* to
a node, where it is an upper bound on the node-level saving. Gating is the largest energy lever available to a single tenant on a single
accelerator — consolidation exceeds it (§5.4) but requires other tenants to share the card — and
§5.6 validates it in a live service.

Waking costs T_wake = 8.72 s and E_wake = 107.3 J above the 48.53 W process-start floor of that
measurement (≈132 J above the 45.67 W floor); amortized over a 300 s cycle at λ = 4 tok/s that is
≈0.1 J/token, under 1% of that configuration's energy. **Duty cycling is viable.**

### 5.3 The flexibility–carbon curve

At λ = 4 tok/s (gCO₂ per million tokens). Duty rows use the canonical 45.67 W process-exit floor
of §5.2, so this table and the σ analysis of §5.5 now share one basis.

| D | B | duty on | c* | baseline | +batch | +duty | total saving |
|---|---|---|---|---|---|---|---|
| 0 s | 1 | — | 125.1 | 683.3 | 683.3 | 683.3 | 0.0% |
| 1 s | 9 | — | 125.1 | 683.3 | 609.5 | 609.5 | 10.8% |
| 5 s | 41 | — | 125.1 | 683.3 | 602.1 | 602.1 | 11.9% |
| 15 s | 121 | — | 125.1 | 683.3 | 600.8 | 600.8 | 12.1% |
| 60 s | 256 | yes | 125.1 | 683.3 | 600.5 | **405.9** | **40.6%** |
| 300 s | 256 | yes | 125.1 | 683.3 | 600.5 | 399.7 | 41.5% |
| 24 h | 256 | yes | 81.3 | 683.3 | 600.1 | **397.6** | **41.8%** |

Channel attribution by segment:

| D | batch contribution | duty contribution | dominant |
|---|---|---|---|
| 0 – 15 s | 0 → 12.1% | 0% | **batch** |
| 60 s – 24 h | 12.1% | 32.4 → 33.7% | **duty** |

The mechanism switches between the D=15 s and D=60 s rows — that is, at the first tested budget
above **3·T_wake = 26.2 s**. Below it, batching dominates and is worth only ~12%. Above it,
gating delivers 32–34% in a single step.

The two channels scale differently with load, and that difference is the point. The batch channel
grows with traffic — 3.4% at λ=1, 12.2% at λ=4, 35.6% at λ=16, 68.5% at λ=64 — because at low
traffic there is nothing to batch. The gating channel is almost load-independent (33.6–33.8% at
24 h across that whole range), because what it removes is the load-independent idle baseline.

**And the third channel barely appears at all.** At 24 h of flexibility c* falls from 125.1 to
81.3 gCO₂/kWh — a genuine 35% of the signal — and holding the batch column fixed, the realised
carbon falls by **0.4 gCO₂ per million tokens, or 0.06 percentage points of the baseline**.
§5.5 explains why, and shows it is not a modelling artefact.

### 5.4 Consolidation: the idle baseline is per-GPU

Holding K copies of the model resident on one GPU and measuring idle power:

| K | P_idle | Δ vs K=1 | per-tenant | VRAM |
|---|---|---|---|---|
| 0 (no context) | 44.65 W | — | — | 0 MiB |
| 1 | 66.79 W | — | 66.79 W | 14,953 MiB |
| 2 | 67.42 W | +0.63 | 33.71 W | 29,891 MiB |
| 4 | **70.36 W** | **+3.57** | **17.59 W** | 58,813 MiB |

Idle power grows 5.3% from K=1 to K=4 while VRAM grows exactly 4×. The linear VRAM growth
confirms the models were genuinely resident, so this is not a measurement artefact. If idle
scaled with K, K=4 would draw 267.16 W. (These absolute levels come from their own session and
sit about 2 W below §5.2's; the saving below is computed from ratios within the session, so it
does not depend on that difference.)

Per-tenant energy at λ=4 tok/s and D=15 s:

| K | K replicas (J/token) | 1 GPU, consolidated (J/token) | saving |
|---|---|---|---|
| 1 | 16.7396 | 16.7396 | 0.0% |
| 2 | 16.7396 | 8.4619 | **49.4%** |
| 4 | 16.7396 | 4.4314 | **73.5%** |
| 8 (extrapolated) | 16.7396 | 2.3437 | 86.0% |

**Aggregate throughput, however, does not increase with K** (2,826.3 / 2,808.4 / 2,859.5 tok/s at
K=1/2/4 for batch 64 — ratios within 1% of unity). A single GPU is already saturated by batching
at K=1. We state this explicitly because the naive reading — dividing aggregate throughput by K —
produces an apparent "50% co-residency penalty" that does not exist. Consolidation's benefit is
**not throughput; it is idle amortization**, and it belongs in the same table as the gating
channel because it removes the same baseline by a different route: 73.5% per tenant at K=4,
with no carbon signal, no queueing, and no cold start.

One caveat is structural, not quantitative: consolidation and gating are partly **substitutes**.
A card shared by K tenants is, by construction, awake for K tenants' traffic; it is the single
tenant with bursty demand that benefits most from being able to disappear.

### 5.5 Why temporal shifting underdelivers: σ is measured, not assumed

The four channels at λ = 4 tok/s:

| Channel | Mechanism | Saving |
|---|---|---|
| consolidation (K=4) | idle amortized 1/K | **73.5%** |
| gating (process exit) | P_idle → P_floor | **28.6%** [27.2, 30.0] (of GPU energy) |
| batching | compress active time | 12.2% |
| temporal selection | choose a clean window | 35.0% headroom, **0.06 pp realised** |

The last row is the paper's central negative result. At 24 h of flexibility, c* falls from 125.1
to 81.3 gCO₂/kWh, but the realised carbon falls by 0.06 pp (0.4 gCO₂/1Mtok), because c*
multiplies only the placeable energy and at λ = 4 tok/s with B = 256, Δe = 0.0342 J/token
against an idle term of P_idle/λ = 17.245 J/token: **Δe is 0.198% of total energy**. The
remaining 99.8% is the idle baseline, paid at the ambient intensity no matter when the work is
scheduled.

Measuring σ directly across configurations, with realised saving = (1 − c*/c̄)×σ:

| Configuration | E/N (J/tok) | shiftable (J/tok) | **σ** | realised saving |
|---|---|---|---|---|
| always-on, B=1 | 19.6611 | 2.4161 | 12.29% | 4.31% |
| always-on, B=256 | 17.2792 | 0.0342 | **0.20%** | 0.07% |
| always-on + GPU-idle duty cycle | 11.4552 | 0.0446 | **0.39%** | 0.14% |
| standby gated and instance released (σ=1) | 0.6926 | 0.6926 | **100%** | 35.03% |

Three readings. The B=1 row looks large only because its denominator is inflated: its throughput
is 0.8% of B=256's, so E/N rises to 19.6611 J/token while the *absolute* shiftable quantity does
not grow. Every batched always-on configuration has **σ < 0.4%** at this load. And even gating the
standby — §5.2's ~29% energy win — leaves σ at 0.39%, because what remains (the 45.67 W card
floor) is still 99.7% of energy.

**A note on the "shiftable" column, because it is not the same quantity in every row.** While the
machine stays on, only Δe can be placed (the idle term is paid whenever work runs), so σ uses
Δe. Once the standby is gated, the timing of the *whole active energy* is chosen, so σ uses
P_active/thr. That is the σ distinction itself, and the flexibility curve of §5.3 applies it
inside a single model: its batch rows place Δe at c*, its duty rows place the active energy.

The last row is a **construction, not a deployment**: it assumes standby is zero and amortizes a
full cold start over a single batch, so its 0.6926 J/token is dominated by wake energy
(165.9 J / 256 tokens). It is in the table to show what σ → 1 would be *worth* — the full 35% of
headroom — and §5.7 explains why we cannot claim it as a result.

The quantifier that ties this to load is λ* = P_idle/Δe(B): **28.5 tok/s** at B=1 and **2016.4
tok/s** at B=256, against a measured throughput ceiling of 6651 tok/s. Below ~28 tok/s the worst
batching choice costs less than the idle baseline; between 28 and ~2000 tok/s the idle term
dominates whatever is chosen. Only approaching the hardware ceiling does the choice of lever
become the dominant term.

**Does this survive contact with a live service?** We ran one: a controller that reads the real
UK trace on a compressed clock, and a worker **process** that is spawned per ON window and exits
after serving — the only way to return the GPU to its floor.

The sharpest test is a 24-simulated-hour run at 240× compression (offset 1995 h; window mean
109.8, threshold 49.1) in which the deadlines given to requests force the duty cycle to change:

| Configuration | completion | windows | duty cycle | ON time | J/token | **J/token\*** | wake carbon |
|---|---|---|---|---|---|---|---|
| all patient (D=6 h) | 100.0% | 8 | 27.5% | 127.6 s | 11.455 | 11.455 | 123.6 |
| all urgent (D=0.5 h) | 98.8% | 31 | 78.0% | 370.8 s | 11.610 | **11.473** | 110.8 |
| 30% urgent | 98.8% | 32 | 79.1% | 413.0 s | 11.623 | **11.481** | 119.5 |
| 50% urgent | 98.9% | 32 | 80.0% | 408.8 s | 11.606 | **11.477** | 116.1 |

`*` normalised to a common token target, which removes a completion difference: standby is paid
over the whole horizon however many tokens were served.

The duty cycle nearly triples (27.5% → 80%), the window count quadruples, and **energy per token
moves by 0.2%** (11.4548 → 11.4805 J/token). The mechanism is arithmetic rather than policy: the
standby term is P_floor·(H − ON), so at H = 86,400 s and P_floor = 45.67 W the *entire* 285 s
swing in ON time moves only 13 kJ of standby (which the extra active energy largely gives back),
and the measured horizon totals differ by 8.9 kJ — 0.22% of the 3.96 MJ the horizon costs. There
is almost nothing for a scheduler to win, however well it schedules.

A second window (offset 746 h, 6 simulated hours, 240×) sweeps the deadline from 0.5 h to 6 h and
shows both halves of the law: selection improves, and it buys nothing. ⚠️ **Caveat:** this sweep
(and the 12 h run cited below) was produced by the pre-fix version of the controller, which
computed its wake threshold on the off-by-basis carbon mean the repository's own audit
(`FORMULA_AUDIT.md`, F1) documents; the fix changes *which* windows open. Its energy and selection
columns are quoted here as measured, and the invariance they show is reproduced post-fix by the
24 h experiment above.

| Config | D | windows | tokens | total energy (J) | J/token | **J/token\*** | wake carbon |
|---|---|---|---|---|---|---|---|
| gated, carbon-blind | 6 h | 4 | 86,400 | 993,793 | 11.5022 | 11.5022 | 125.3 |
| gated, carbon-aware | 0.5 h | 8 | 76,544 | 991,488 | 12.9532 | **11.4756** | **103.1** |
| gated, carbon-aware | 1 h | 7 | 86,272 | 991,207 | 11.4893 | 11.4723 | 109.6 |
| gated, carbon-aware | 2 h | 4 | 86,400 | 990,169 | 11.4603 | 11.4603 | 124.0 |
| gated, carbon-aware | 4 h | 3 | 86,400 | 990,168 | 11.4603 | 11.4603 | 124.5 |
| gated, carbon-aware | 6 h | 3 | 86,400 | 990,092 | 11.4594 | 11.4594 | 124.5 |

**Total energy consumed over the fixed horizon varies by 0.37%** across a 12× range of deadline
and a 2.7× range of window counts (990,092 to 993,793 J; 0.14% across the carbon-aware arms
alone), while the carbon intensity actually selected varies by **17.7%** (103.1 vs 125.3 gCO₂/kWh
at wake). The selection is real; the payoff is bounded by σ, and σ is 0.39%. Note that the
D=0.5 h arm's apparent 12.6% penalty per token is a *completion* difference — it serves 11.4%
fewer tokens and therefore amortizes the same standby over less work — not a cost of flexibility.
This is check 4 of §6.3 in action on our own data: the total, not the per-token average, is what
decides.

Selection is also unstable. On a third window (offset 1999 h, 12 simulated hours) the
carbon-aware policy's token-weighted wake intensity was **worse** than the carbon-blind policy's —
117.1 against 101.4 gCO₂/kWh — and the 5% total advantage it appeared to hold came from serving
more tokens, not from choosing better hours: a 6 h deadline pushed its picks into a late window
at c=204 gCO₂/kWh, where it served 74,368 tokens against the blind policy's 32,768 in its own
dirtiest window (c=202), so the token weighting — not the window choice — moved the number. A
signal that can be read does not imply a signal that can be *acted on*.

### 5.6 Raising σ: the design that works, and the one that does not

If the value of temporal flexibility is a product with σ, the useful research question is what
raises σ. We measured two candidate designs and report both outcomes.

**What works: process-exit gating.** §5.2 established that the floor is reachable only by exiting
the process. A service that spawns a worker per ON window and exits after draining therefore
attains P_floor, and its energy per token is predicted by the two-term model of §3.2 with no
free parameters:

| Basis | J/token |
|---|---|
| model: P_floor/λ + Δe(B=256), λ=4, canonical floor 45.67 W | 11.4517 |
| σ analysis, same configuration (`eval/shiftability.py`) | 11.4552 |
| live closed loop, as run (floor 45.67 W, one run) | 11.4548 |
| **live closed loop, five repetitions, session floor 46.62 W** | **11.690 [11.683, 11.697]** |
| **gated two-term model, five repetitions** | **12.550 [12.371, 12.730]** |

The first three rows agree to 0.03% — but they share the same floor constant, so this is one
calculation evaluated three ways, not three measurements: an earlier draft of this work reported
it as independent confirmation, and **repetition refutes that reading.** With each construction
using its own measured floor, the live loop and the gated model differ by
**−0.86 J/token = −6.85% [−1.04, −0.68]** — a difference 48× larger than the 0.03% claimed as
agreement (§4.5). What survives is narrower and better: **the gating design is validated as a
live service** (a repeated closed-loop campaign, §4.5), and its saving is **28.6% [27.2, 30.0]**
of GPU energy rather than the 33.7% this paper previously quoted.

**What does not work: a graceful-sleep process.** Since the GPU is only 2.2% of the cold start
(below), the natural design is a resident process that has already imported torch and
transformers, keeps the weights as CPU tensors, releases device memory, and never holds a CUDA
context — so the card could sit at its floor while a wake costs only an H2D transfer (measured at
2.54 s). **Measurement refuted it.** A parent process sampling power across a child's
staged operations shows that a CUDA context costs **20.5 W** (context only, 65.62 W against a
45.09 W floor) and that **20.98 W of it cannot be reclaimed in-process**: model resident 66.35 W,
`.to('cpu')` plus `empty_cache()` 66.07 W, and every in-process remedy exhausted 66.07 W — while
process exit returns to 45.67 W. A graceful-sleep process idles at 66 W, which is a *faster
always-on*, not a sleep: σ is unchanged. We report the hypothesis with its refutation because the
refutation is what constrains the design: **σ can only be raised by not having a process at
all.**

**The enabling primitive is cheap, and the decomposition explains why.** Timing the full
subprocess — not, as we first did, a region inside an already-running interpreter, which
understated the cold start by 53% — gives T_cold = 11.55 s:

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

**Only 2.2% of the cold start is GPU-related**; the rest is interpreter, Python imports and
storage reads. That is why a wake is affordable in the first place. A negative result alongside
it: staging the weights in `/dev/shm`, with 1 TB of host RAM available, is *slower* (13.70 s vs
11.55 s) — the NVMe array is already fast enough that "put it in RAM" does not help.

A single ON window pays for its cold start once
`t_on > E_cold·c_w / [(c̄ − c_w)·P_active]`, which for a window at 81.3 gCO₂/kWh requires about
**1 s** of ON time at the tested batch throughput (1.0 s at the L0 tier as measured, ≈1.2 s if the
cold-start energy is charged against the 45.67 W floor). The threshold is low; the constraint is
not energy but the deadline the workload can accept.

### 5.7 The one step we cannot measure, and what depends on it

σ → 1 requires standby to reach zero, and standby reaches zero only when the *instance* is
released — a cloud control-plane action. Everything measured above is confined to the inside of
a container, where the smallest achievable standby is the card's own floor, 45.67 W. Instance
provisioning (minutes, on public clouds) is not measurable from inside either: our probe shows
`/sys/power/state` is writable, but it is the *shared kernel's* host power state, and writing it
would suspend the host and sever the session, so we do not.

This is not a minor gap, and we state it as the paper's main open boundary. Under a container
gated to P_floor, σ = 0.39% and the carbon signal is worth 0.06 pp. Under the assumption that
instance release makes standby zero, the same signal is worth its full 35% of headroom (§5.5's
last row) — and the entire case for signal-driven scheduling rests on that assumption. Two
consequences follow for how the field should report results:

1. **A carbon-aware serving result should state its σ.** If σ is below 1%, the reported saving is
   dominated by whatever else changed between the two configurations — which is precisely the
   error §6 documents.
2. **The measurement that matters is at instance level.** Container-level instrumentation cannot
   settle whether the flagship lever is real. We report the quantity we can measure
   (28.6% from gating to the floor, §4.5) and label the rest as conditional rather than as a result.

---

## 6. Retraction: our own result as a case study

An earlier version of this work reported that CASB, a carbon-toggled precision scheduler,
reduces emissions by **3.08%** on the real UK trace. **That number is wrong, and the correct
value is negative.** The three errors compound, and each is individually common.

### 6.1 The three errors

| Basis | full | bridge |
|---|---|---|
| full-window mean (calibrated) | 178.13 W | 160.38 W |
| **load-phase mean (calibrated)** | **189.36 W** | **181.18 W** |

**Error 1 — full-window mean power dilutes by duty cycle.** The full-attention log ran at 91%
load and the bridging log at 83%, so comparing full-window means compares *duty cycles*, not
efficiency. The "10.9% power saving" is an artefact; on a load-phase basis the difference is
4.3%. **Error 2 — accounting by power instead of energy per unit of work.** The bridging
configuration is 12.8% slower (43.5 vs 49.9 tok/s), so equal work occupies 1.147× the time,
which a power-only model does not charge for: 3.7947 J/token for full against **4.1651 J/token**
for bridge — 9.8% *more* energy per token. The power "saving" is entirely a throughput penalty.
**Error 3 — an estimated power value in a headline table.** The original table used a bridge
power of 120 W = 0.68 × full, an estimate that was never measured; it was later replaced by a
full-window mean that was itself not comparable.

### 6.2 Corrected replay

Re-running the policy over the same real UK trace with load-phase powers and throughput
normalization:

| Policy | Original claim | **Corrected** |
|---|---|---|
| Always-Full | 0.0% | 0.0% |
| Always-Bridge | +34.15% | **−9.76%** |
| CASB | +3.08% | **−0.63%** |
| Oracle | +7.46% | −4.48% |
| FixedPeriod-4 | +17.07% | **−4.54%** |

**Every bridging policy is worse than always-full.** The sign flips. The mechanism is now clear
from §5: the experiment ran at low load on a single instance, so almost all of its carbon was the
idle baseline, which no precision switch touches — and the switch itself reduced power by doing
less work per unit time, not by doing work more efficiently. This is the paper's own σ argument,
applied to itself: it is the worked example of the trap, and the reason the framework of §3.4 is
worth the trouble.

### 6.3 The calibration procedure

These errors are detectable by a short pre-flight check, which we now run before any carbon
claim:

1. **Report the load fraction of every configuration.** If two configurations have different
   load fractions, their full-window means are not comparable.
2. **Convert every lever to energy per token**, including the throughput penalty. If throughput
   changed, the power comparison is incomplete.
3. **State the provenance of every power value** as measured / calibrated / estimated, and never
   let an estimate enter a headline.
4. **Compute σ (or at least the idle share) before interpreting any saving.** If σ is below a few
   percent, no policy acting on the carbon signal can produce a large saving, and a large
   reported saving indicates an accounting error rather than a discovery.

Checks 1–3 are automated in this repository's `eval/canonical.py`, whose values are recomputed
from the raw power logs by a regression test so that they cannot drift silently; check 4 is the
reason the rest of this paper is organised the way it is.

---

## 7. Discussion

**The field is optimizing the small factor of a product.** Selection and shiftability multiply.
The literature has produced increasingly sophisticated ways to improve selection — forecasting,
reinforcement learning, multi-region routing — while σ, the factor they multiply, is measured at
0.2–0.4% in the always-on, low-λ regime where single-instance deployments actually run. A 35%
better window choice is worth 0.06 pp. This is not a claim that forecasting is useless; it is a
claim about where the leverage is.

**What actually moves σ is capacity, not control.** Two measured levers raise it: consolidate
tenants onto one card (73.5% per tenant at K=4, requiring no carbon signal and no waiting), or
get out of the way entirely between windows (28.6%, requiring a durable queue and a 11.55 s cold
start that is only 2.2% GPU). Both are availability decisions. Neither is a scheduling policy,
and neither needs a carbon forecast to be worth doing.

**Simulation cannot settle this.** The quantities that decide the answer — P_idle in the serving
state, the per-GPU sharing of idle, the load-phase power, the throughput penalty of a lever, and
the shiftable share σ — are hardware facts that an energy model supplies as assumptions. A
simulation that assumes energy-per-inference is correct by construction and will always show the
scheduling lever winning.

**The field is building the right controller for the wrong plant.** That remains our summary,
with one correction the measurements force: the plant cannot be fixed from inside a container
either. The step that would make the controller matter — standby going to zero — is an
instance-level property, and the honest research agenda has two branches: measure it, or accept
that the practical levers are sharing and releasing capacity.

**Where the signal would matter again — and how to get there.** λ* = P_idle/Δe(B) does not only
bound the idle baseline; it also marks a change of regime for the whole question. At λ = 4 tok/s
the optimizable share is 0.198%. At λ = λ* = 2016.4 tok/s it is 50% by definition, and at this
GPU's measured ceiling (6651 tok/s) it is 77%. **Above λ*, carbon-aware serving is a scheduling
problem again**, in the form the literature assumes: batch choice, duty cycle and window selection
are all first-order, and a controller has something to control. λ* is reachable in deployment by
the very lever §5.4 measures — putting more tenants' traffic on one card — so the two halves of
this paper meet: consolidation raises σ *and* moves the workload into the regime where σ > 0.5.
We do not claim measurements there (every closed-loop run in this work sits at λ = 4 tok/s, two
to three orders of magnitude below λ*), and we state it as the next experiment we would run
rather than as a result.

**What we would build.** A serving stack whose default state is *off*, which accepts requests
into a durable queue with an explicit deadline, and which computes from a carbon forecast and its
own measured cold-start cost when the next ON window should begin. The policy is nearly trivial
(the breakeven is 1.0 s of ON time); the engineering is in making the OFF state real. We would
expect it to deliver the ~29% that gating is worth and no more, until the instance itself can be
released.

### 7.1 Threats to validity

- **Static batching.** Throughput is measured on identical prompts generated together. Energy
  quantities are unaffected; the latency model overstates interactive latency.
- **One GPU family, one model, one grid.** A800 PCIe, Qwen2.5-7B, UK 2024. The *structure* of the
  decomposition is hardware-independent and replicated across two physical cards (§5.1), but the
  constants — floors, crossovers — are not.
- **λ is exogenous.** We model a single tenant whose arrival rate is given. Consolidation is
  measured but not jointly optimized with the delay channels.
- **Gating is validated; instance release is not.** §5.7. The 28.6% is measured; σ → 1 is an
  assumption we label as one.
- **The carbon trace is 30-minute resolution.** Below D = 30 min, c* is identically the mean, so
  we cannot resolve a timing benefit in that regime. Reporting "no benefit" there is a statement
  about our data's resolution, not about physics.
- **The deadlock we did not break.** `/sys/power/state` is writable from this container, but it
  refers to the shared kernel's host state; we did not write it, and we flag that the resulting
  inability to measure instance-level standby is a limitation of container-level research as
  such, not just of this experiment.
- **Consolidation was measured to K=4** (a VRAM constraint: 4 × 15 GB in 80 GB); larger K is
  extrapolated. Co-residency was checked for throughput, not tail latency.
- **σ is measured for the GPU only, and gating's saving is GPU-only.** Our power meter reads the
  accelerator, so the standby we gate is the GPU's. A scale-to-zero service must keep a host
  alive to hold the queue, and that host's draw is not in our accounting (§3.5): our 28.6% is an
  **upper bound** on the node-level saving, not a lower bound. With a 40 W host it would be 21%.
  This is the largest single limitation of the paper and E2 (§A.5) is specified to close it.
- **Single-run precision.** §4.5: differences below ~3% of energy are not resolvable with this
  measurement chain, and the paper's sub-percent numbers are model-vs-run consistency checks
  rather than measured differences.
- **Static batching bounds the lever hierarchy claim.** §5.1's hierarchy is measured on static
  batches of identical prompts. Production serving uses continuous batching, which changes the
  *mechanism* by which concurrency is reached; the hierarchy should be re-measured under a real
  serving stack before it is used to dismiss precision, sparsity or KV-cache levers. E3 (§A.5)
  specifies that sweep, including fp8/int8 and KV-cache quantization, which this version does not
  test at all.

---

## 8. Conclusion

We measured, rather than simulated, the levers that carbon-aware LLM serving relies on, under a
single accounting basis on instrumented hardware.

Outside batch size, no compute knob moves incremental energy per token by more than 15%, and
even batch is a throughput lever rather than a carbon lever. The dominant term in system carbon
is an idle baseline no compute knob touches: at 4 tok/s it is 99.8% of energy, and the crossover
arrival rate below which it dominates is 28.5 to 2016.4 tok/s depending on batch.

Because the optimizable term is a product — the intensity of the chosen window times the
shiftable share of energy — a policy's value is bounded by σ, not by the quality of its forecast.
At λ = 4 tok/s we measure σ < 0.4% for every batched always-on configuration, and confirm it in a
live service: sweeping flexibility by 12× improves the carbon intensity actually selected by
17.7% while total energy over the horizon moves by 0.37%.

The levers that do move σ are capacity decisions and we measured two. Consolidation amortizes a
per-GPU idle baseline across tenants, worth 73.5% at K=4 with no carbon signal and no waiting.
Process-exit gating reaches the card floor and is worth **28.6% [27.2, 30.0] of GPU energy** over
five repetitions — an upper bound on the node-level figure, since the host that holds the queue is
not in our meter (§3.5) — with a cold start that is 11.55 s and only 2.2% GPU. (An earlier draft
quoted 33.7% and a 0.03% agreement between three constructions that in fact shared one floor
constant; §4.5 and §5.6 correct both.)

The step that would let the carbon signal matter — standby going to zero when the instance is
released — is the one step container-level instrumentation cannot measure, and we say so, because
the field's headline numbers depend on it. **Selection only multiplies the shiftable share; the
work is in the share.**

We report our own retracted headline (−0.63% where we claimed +3.08%) as a worked example of the
accounting trap, together with the four-step calibration that catches it.

---

## Appendix A. Reproducibility

### A.1 Data sources

| Artefact | Source |
|---|---|
| Carbon trace | `data/carbon/uk_2024_full.csv`, 17,537 points @ 30 min, UK 2024 |
| Lever sweep, precision, prompt/output length | `data/results/sweep_ext_a800.json`, `sweep_ext_rep2_a800.json` |
| Power states | `data/results/power_states_a800.json` |
| Wake cost and cold-start variants | `data/results/wake_cost_a800.json`, `coldstart_variants_a800.json` |
| Context residual (refutes graceful sleep) | `data/results/context_residual_a800.json` |
| Consolidation | `data/results/consolidation_a800.json` |
| Flexibility curve | `data/results/flexibility_curve.csv` |
| Closed loop (24 h, 12 h) and deadline sweep | `data/results/long_*.json`, `closed_loop_a800.json`, `cl_duty_a800.json`, `cl_stz_a800.json`, `deadline_sweep_a800.json` |
| Load-phase power logs | `casb-real/power_log_load.csv`, `casb-real/measurements_dsa_triton/*/power_log.csv` |

### A.2 Measurement protocol

Power is sampled with `nvidia-smi --query-gpu=power.draw` at 100 ms. For load power we report the
mean over samples ≥ 100 W, excluding 0.5 s at each end of the window. Idle power is the median
over ≥ 8 s of quiescence in the stated context state. Throughput is the median of 3 repetitions
of a static batch after warm-up. Closed-loop runs use a compressed simulated clock (240×), and
standby energy is derived from the horizon, `E_idle = P_floor·(H_sim − ON_real)`, **not** by
scaling measured standby by the compression factor: compression does not shorten a real cold
start, so the ON duration must not be scaled.

### A.3 Commands

```bash
# Remote measurement (A800 instance)
python scripts/remote_run.py remote/lever_audit_ext.py         /root/autodl-tmp/lever_audit
python scripts/remote_run.py remote/measure_power_states.py    /root/autodl-tmp/lever_audit
python scripts/remote_run.py remote/measure_wake_cost.py       /root/autodl-tmp/lever_audit
python scripts/remote_run.py remote/measure_consolidation.py   /root/autodl-tmp/lever_audit
python scripts/remote_run.py remote/measure_coldstart_variants.py /root/autodl-tmp/lever_audit
python scripts/remote_run.py remote/measure_context_residual.py   /root/autodl-tmp/lever_audit
python scripts/remote_run.py remote/serve_closed_loop.py       /root/autodl-tmp/lever_audit
python scripts/fetch_audit.py

# Local analysis
python eval/canonical.py             # single source of truth; every number with provenance
python eval/lever_summary.py         # §5.1
python eval/flexibility_curve.py     # §5.3
python eval/consolidation.py         # §5.4
python eval/shiftability.py          # §5.5 (sigma)
python eval/wake_tiers.py            # §5.2 (wake cost by tier)
python eval/long_horizon_check.py    # §5.5 (live-loop normalised columns)
python eval/replay_energy_correct.py # §6.2
python -m pytest tests/ -q           # accounting, document and consistency guards
```

### A.4 Honest boundaries

**Measured:** carbon trace; load-phase and idle power in each context state; wake time and
energy; the lever sweep including precision and prompt/output length; the cold-start phase
decomposition; context residual power; co-residency idle power, VRAM and throughput; the
closed-loop service runs and the deadline sweep; the retraction's corrected replay.

**Modelled from measurements:** arrival process λ; batch-formation delay; the duty-cycle cost
model; the window-selection optimum c*; the σ of each configuration.

**Not measured:** continuous batching; tail latency under co-residency; consolidated deployments
beyond K=4; instance-level standby and instance-level cold start; **the host's power draw**;
any grid other than UK 2024.

**Conditional, not measured:** the σ → 1 scenario in §5.5 and §5.7 (standby = 0 via instance
release), and the K=8 consolidation row of §5.4.

### A.5 Experiments specified but not run in this version

This revision replaces four claims' worth of extrapolation with four specified experiments. Each
is written as code in this repository, none has been executed at the time of writing, and each
carries the acceptance criterion that would decide between the paper's thesis and its refutation.
Full protocols, cost estimates and reporting requirements are in [`EXPERIMENTS.md`](EXPERIMENTS.md).

| # | Experiment | Code | Decides |
|---|---|---|---|
| **E1** | High-λ regime sweep: measure σ(λ) from λ = 4 to the throughput ceiling with a Poisson arrival process, and run a carbon-aware vs carbon-blind policy at both ends | `remote/sweep_load_regime.py`, `eval/sigma_curve.py` | Whether the paper's central negative result is a property of *flexibility in general* or only of the low-utilisation regime it was measured in. Acceptance: total carbon differs by <1% at λ=4 and >5% at λ ≈ λ*; the σ(λ) curve is the paper's headline figure either way. |
| **E2** | Node-level power and instance release: meter the *host* as well as the GPU (wall meter, IPMI/Redfish, or a two-week gated-vs-always-on A/B read from a provider's carbon report) | `remote/measure_node_power.py`, `eval/node_power_report.py` | The size of §3.5's host correction. Acceptance: node-level gating saving reported with its host term; if the host does not sleep, the paper's 28.6% becomes the 10–25% range of §3.5 and must be restated as such. |
| **E3** | Lever hierarchy under a real serving stack: vLLM with continuous batching, re-running §5.1 and adding fp8/int8 and KV-cache quantization | `remote/serve_vllm_levers.py`, `eval/vllm_lever_summary.py` | Whether §5.1's hierarchy — and therefore the paper's dismissal of precision as a lever — survives production batching. Acceptance: if any non-batch lever exceeds 20% of Δe under vLLM, §5.1's "no first-order lever outside batch" must be scoped to static batching or withdrawn. |
| **E4** | Repeatability: n ≥ 5 independent runs per configuration with a single-session idle calibration, reporting confidence intervals | `remote/repeat_and_ci.py`, `eval/uncertainty.py` | The resolution floor of §4.5. Acceptance: replaces §4.5's "not resolvable" rows with measured CIs; any claim whose CI spans zero is reported as a null result. |

**Retracted:** CASB's +3.08% headline (§6.1–6.2). An earlier draft also retracted a perplexity
figure for windowed sparse attention; that result is not about carbon and lives in
`DSA_BASELINE.md`.
