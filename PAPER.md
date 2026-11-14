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
   knob is chosen. **This hierarchy is measured under a static-batch service model; re-running it
   through vLLM with continuous batching changes it (§5.1, E3).**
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
   worth **33.7% of GPU energy**; that is an upper bound on the node-level figure, because our
   meter reads the accelerator and not the host (§3.5), and a live closed-loop service reproduces
   the model to **+0.03%**.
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
- **The design that does raise σ, measured end-to-end** (§5.6): process-exit gating, worth 33.7%
  and validated in a live service to +0.03%, together with the graceful-sleep design that
  measurement refuted and the cold-start decomposition (only 2.2% of it involves the GPU).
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

One caveat travels with the first term, and we measured it rather than assuming it away (§4.5.2):
**P_idle is not a constant of the machine.** It is a function of the card's recent thermal history,
readings for one logical state spanning 67.0–69.1 W across sessions and drifting by up to ~11 W
within a session. At low λ this term is 90–99.8% of E/N, so at low λ the decomposition is only
meaningful when the idle baseline is stated together with the state it was measured in — and it is
one reason this paper's σ claims survive: they are bounded by a quantity whose uncertainty is a few
percent, against a margin of two orders of magnitude.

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

| P_host (assumed) | P_node idle | GPU share | node-level saving (vs 33.8% GPU-only) |
|---|---|---|---|
| 0 W (GPU only, what we measure) | 69.0 W | 100.0% | **33.8%** |
| 20 W | 89.0 W | 77.5% | 26.2% |
| 40 W | 109.0 W | 63.3% | 21.4% |
| 80 W | 149.0 W | 46.3% | 15.6% |
| 150 W | 219.0 W | 31.5% | 10.6% |

These rows are arithmetic on a parameter we did **not** measure; a serving host idle at 40 W
would turn our 33.7% into 21%, and at 80 W into 16%. Two consequences run through the rest of the
paper. First, every saving we report is an **upper bound on node-level saving** unless the host
is also taken off the clock — this is the opposite of the "lower bound" phrasing an earlier draft
of this work used, and it is the single largest correction in this revision. Second, the σ → 1
argument of §5.7 is conditional twice over: standby must reach zero *and* the host must stop
drawing. Measuring the host needs a meter we do not have in a container; §A.5 specifies the
experiment (E2) that closes it.

**E2 has now been run, and the parameter is no longer assumed.** The container exposes RAPL
(`/sys/class/powercap/*/energy_uj`), which gives CPU-package energy for both sockets, so the host
term can be measured even without a wall meter (rung 3 of the E2 ladder; it excludes PSU losses,
DRAM, disks, NICs and fans, so the result is an **upper bound**, as the artifact's
`node_estimate_complete = false` records). Over 60 windows — 30 always-on and 30 gated, randomised,
10 Hz sampling — the measured host power is:

| Quantity | always-on | gated | change |
|---|---|---|---|
| GPU | 62.00 W | 42.76 W | **−31.0%** |
| host (RAPL CPU packages ×2) | 280.46 W | 279.87 W | **−0.2%** |
| **node (GPU + host)** | **341.88 W** | **322.34 W** | **−5.7%** |

**The host does not idle down at all** (+0.6 W, i.e. within noise, against the E2 criterion of
"drops below 10 W and by more than 5 W"), and the GPU accounts for only **18.1%** of the node's idle
draw. The 33.7% GPU-only saving therefore dilutes to **5.7% at the node** — a factor of 5.9 — which
lands below this paper's own Amdahl gate for a lever worth doing (<10%). The extrapolation from the
table above agrees: at P_host = 280 W the row arithmetic gives 33.8% × 69.0/(69.0+280) ≈ 6.7%,
against 5.7% measured, so **the table's arithmetic was right and only its parameter range was
short** — the true host draw is roughly twice the largest value the table considered.

The consequence for the paper is a boundary, not a retraction: the capacity lever is the largest
thing we measure *on the GPU*, and §4.6 already declines to claim node-level savings. E2 fixes the
size of that gap rather than closing it — completing it needs the five missing components, at which
point the node-level figure can only fall further.

> ⚠️ The scope of this measurement: rung 3 covers GPU plus CPU packages only. PSU losses would
> *raise* node power and therefore *lower* the saving; DRAM, disks, NICs and fans are roughly
> constant and dilute it as well. **5.7% is an upper bound on the node-level saving, not an
> estimate of it.**

### 3.6 Duty cycling

If the accelerator can be returned to a lower-power state during idle, with wake cost T_wake
and E_wake, the standing cost falls from P_idle to P_floor. The net benefit over always-on is
(P_idle − P_floor)/λ − P_idle/thr, positive whenever thr > λ·P_idle/(P_idle − P_floor). On our
hardware P_idle/(P_idle − P_floor) = 2.96, so the channel is viable whenever throughput exceeds
2.96λ — satisfied by a wide margin at every load we test. The fraction of the idle term that
gating can remove is (P_idle − P_floor)/P_idle = **33.8%**.

Whether that state is reachable at all is an empirical question, and the answer on this
platform is restrictive: as §5.2 shows, the floor is reachable **only by process exit**.

---

## 4. Experimental setup

### 4.1 Hardware and measurement

One machine: an NVIDIA A800 PCIe 80 GB with 1 TB of host RAM. Power is sampled with
`nvidia-smi --query-gpu=power.draw` at 100 ms. Load-phase means are reported (samples ≥ 100 W,
0.5 s trimmed at each end), because full-window means are diluted by the duty cycle and are
therefore not comparable between configurations (§6.1).

**Sampling interval.** Because every energy number here is a time-average of an instantaneous
reading, we checked the interval itself for bias (`remote/probe_sampling_rate.py`; same fixed
workload, three repetitions per interval, 45 s of decay between runs). Energy per token comes out
at 0.2795 ± 0.0016 (10 ms requested), 0.2796 ± 0.0058 (50 ms), 0.2796 ± 0.0020 (100 ms) and
0.2813 ± 0.0031 (500 ms) J/token — a **0.66% spread from the finest to the coarsest interval,
smaller than the repeat-to-repeat scatter at any single interval.** The interval is therefore not a
material bias source and the 100 ms contract stands. One incidental constraint worth recording:
`nvidia-smi` itself takes ~20 ms per call, so **20 ms — not 10 ms — is the finest interval this
instrument can actually achieve**, and the "10 ms" arm is really a 20 ms arm.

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

### 4.5 Uncertainty, repeatability, and what our differences can bear

**Every measurement in this paper is a single run per configuration**, unless the number is
explicitly a median of repeats (power states, throughput, cold-start phases). The closed-loop
service runs — the 24 h, 12 h and deadline-sweep experiments — are one run each. We therefore
state what our numbers can and cannot resolve, because some of the paper's claims are *differences
between configurations* rather than levels.

Repeatability is bounded by the measurement chain, not by statistics alone. Idle power in the same
logical state has been measured in different sessions at **45.67 vs 48.53 W** (process-exit floor)
and **68.98 vs 66.79 W** (serving idle): a spread of ~2–3 W, i.e. **3–4% of the idle baseline**,
arising from session, thermal state and clock state rather than from the configuration under test.
We did not run a formal cross-session calibration.

The consequence is a resolution floor of roughly **3% of energy** for any single-run comparison.
Claims must be read accordingly:

| Claim | Value | Can this setup resolve it? |
|---|---|---|
| batch lever vs everything else | 70.6× vs 1.13× | **Yes** — two orders of magnitude apart. *A five-repeat campaign measures the same span at **75.1× [72.8, 77.4]**; §4.5.1.* |
| Δe share of energy at λ=4, B=256 | 0.198% | **Yes** — the claim is an order of magnitude. *Same campaign: 0.191% [0.183%, 0.200%].* |
| gating vs always-on | 33.7% | **Yes** — 10× the floor. *Same campaign: **32.9% [30.7%, 35.1]** per repetition, 30.3% on the session's quiescent idle pair — the interval contains 33.7%.* |
| consolidation K=4 | 73.5% | **Yes** — 20× the floor |
| selection improves while total does not | 17.7% vs 0.37% | **Yes** — the *contrast* is 50×. *A live service at λ=4 confirms it: wake-hour carbon improves 13.7% (72.2 → 62.3 gCO₂/kWh) while energy per token moves +0.003% (§4.5.1).* |
| three-route agreement on gated J/token | 0.03% | **Yes** — the five-repeat campaign puts the closed-loop/model difference at **+0.04% [0.039, 0.053]%**, i.e. the claimed agreement holds *provided both sides use one floor basis* (§4.5.1). |
| 24 h live-loop spread across duty cycles | 0.2% | **No** — below the floor; report as "invariant" |
| time-selection contribution | 0.06 pp | **No** — below the floor; report as "indistinguishable from zero" |
| carbon-aware vs carbon-blind on selection | +15.5% worse | Marginal — single run, and it is a *selection* metric |

The paper's four findings all sit in the first block; the numbers in the second block are quoted as
what they are — consistency checks that a model reproduces one run — and are labelled as such where
they appear.

#### 4.5.1 What the repeats measured

We then ran the campaign this section previously only specified (`remote/repeat_and_ci.py`: n = 5
independent repetitions per configuration in a seeded-randomised order, two sessions on the same
instance, four-state in-session idle calibration, 35 rows; artifact
`data/results/repeat_a800.json`, regenerated by `eval/uncertainty.py`).

| Quantity | Mean | 95% CI | resolvable |
|---|---|---|---|
| Δe(B=1) | 2.514 | [2.463, 2.565] | yes |
| Δe(B=16) | 0.1686 | [0.1650, 0.1722] | yes |
| Δe(B=64) | 0.05388 | [0.05342, 0.05433] | yes |
| Δe(B=256) | 0.03357 | [0.03316, 0.03399] | yes |
| **batch lever span Δe(1)/Δe(256)** | **75.1×** | **[72.8, 77.4]** | yes |
| gated, J/token | 12.550 | [12.371, 12.730] | yes |
| closed loop, J/token | 11.691 | [11.690, 11.697]† | yes |
| **gating saving vs always-on** | **32.9%** | **[30.7%, 35.1%]** | yes |

† the closed loop reproduces to ±0.01% because its schedule is seeded; this interval measures
power-sampling jitter, not configuration variance, and we label it as such.

Three consequences, all of which *support* the numbers this paper quotes rather than replacing
them, and two of which are worth stating explicitly because our own first analysis got them wrong.

**The batch lever replicates, with a 6% higher point estimate.** 75.1× [72.8, 77.4] against the
70.6× of the original single-run sweep, and the CI excludes 70.6×. Per-point Δe moves by a few
percent (Δe(B=1) +4.0%, Δe(B=256) −1.8%). The *hierarchy* — two orders of magnitude against 1.13×
— is stable; the *absolute values* are not, which is what the §5.1 caveat is for.

**The gating saving is confirmed, and the apparent contradiction was an artifact of our own
instrumentation.** A first pass measured 28.6% [27.2%, 30.0%] and appeared to contradict the
33.7% this paper quotes. The cause was in the measurement, not in the number: each repetition
measured its own post-exit floor **while the card was still decaying** from a ~300 W load, reading
49–50 W where the quiescent floor is 46.6 W. A dedicated decay probe
(`remote/probe_power_decay.py`) measures the required settling time: the floor reaches ±1 W of its
asymptote only after **50 s** (50.6 W at t=0 → 49.0 W at t=50 s → 48.0 W at t=200 s). With a
90 s decay the per-repetition saving becomes **32.9% [30.7%, 35.1%]**, which contains 33.7%.
**The lesson generalises: when a freshly written instrument disagrees with an established
measurement, interrogate the instrument first.** The same probe also found that the post-load
floor sits ~1.8 W above the pre-load value even after 240 s — the floor has a thermal-history
dependence that no amount of waiting removes, which is the physical origin of the 3–4% spread
quoted above.

**The three-route agreement holds — but only if both sides share one floor basis.** Recomputing
the live closed loop and the gated two-term model *on a common floor* gives a difference of
**+0.04% [0.039%, 0.053%]**, i.e. the claimed 0.03% agreement. Comparing them on *different*
floors (the closed loop recomputed at the session floor against gated rows at their own decaying
floor) manufactures a −6.85% difference that does not exist. We report this because it is the same
failure mode §6 documents, caught this time by our own audit script
(`scripts/audit_e4_claims.py`) before it reached a conclusion.

### 4.5.2 How well the *idle* term is known, and why it caps the resolution at low λ

The model of §3.2 has two terms, and at the load where single-instance deployments actually run,
one of them is almost the whole equation: at λ = 4 tok/s the idle term `P_idle/λ` is **90%** of
E/N unbatched and **99.8%** at B = 256. A resolution statement about this paper's central quantity
is therefore a statement about how well `P_idle` is known — and it is the least reproducible number
in the accounting, because it tracks the card's thermal history.

Two probes measured this directly (`remote/probe_gap_power.py`, two modes; artifacts
`gap_power_a800.json`, `thermal_bias.json`; table via `eval/gap_power_report.py`).

**It is not a slow decay after each burst.** Aligning every inter-burst interval on the end of the
burst that precedes it and averaging gives a curve that is **flat from τ ≈ 2 s onward**: at λ = 4 it
is 68.4–69.1 W over τ ∈ [2, 42] s, a spread of **0.74 W (1.1%)**, and at λ = 16 flat at ~70.2 W over
τ ∈ [2, 17] s (0.90 W, 1.3%). The card returns to a quasi-idle level within **1–2 s** of generation
stopping; the 50 s constant of §4.1 is a property of the bare floor, not of the inter-burst idle.

**What does move is the card's temperature.** The same λ = 4 point, run twice in one session with
the same worker process so that only heat differs — the hot arm following 180 s at 297 W and a 20 s
cooldown, which is exactly the cooldown this repository's original sweeps used:

| Arm | card temp | mean sub-threshold power | offset vs the P_idle used | model error |
|---|---|---|---|---|
| cold, P_idle measured in the same settled state | 38 °C | 68.67 W | +0.84 W | **+0.65%** |
| hot, after 180 s at 297 W + 20 s cooldown | 45 °C | 75.81 W | +7.98 W | **+9.56%** |

Across the load sweep the offset is monotone in temperature: +0.61 W at 38 °C, +2.25 W at 41 °C,
**+10.83 W at 52 °C** (15.9% of P_idle). The residual is exactly this offset times the
sub-threshold time per token, which is why the model's *relative* error stayed near 0.35% across a
25× range of λ while the offset grew 18× — t_sub per token falls as fast as the offset rises. That
coincidence is fragile, and it is the reason this paper does not claim better than a few percent on
E/N at λ = 4.

Three consequences, and we state them rather than hide them behind the flat 0.35%.

First, this explains a residual our own earlier sweep reported: its λ ≈ 2.9 point ran **last**, after
seven load points with a 20 s cooldown, and its sub-threshold power was 74.83 W against a P_idle of
69.11 W measured at the **start** of the session — an offset of +5.72 W, which predicts
+1.888 J/token against the +1.873 observed. That run recorded no temperature at all (`nan`), so it
could not check itself. The lesson is not that the decomposition is wrong but that **its dominant
term is only defined together with the thermal state it was measured in**.

Second, a post-hoc idle reading does not repair it. Recomputing the hot arm against its own idle
measured 20–40 s *after* the arm gives +5.57%, not +0.65%: the level is still relaxing, so a single
after-the-fact reading is not a valid control either. The honest protocol at low λ is to measure the
idle **inside** the operating point's thermal state, or to report the provenance of the idle value.

Third, and this is the reason the paper's thesis survives: the central negative result has an
enormous margin. Selection can move at most 35% of an idle-dominated energy budget whose dominant
term is itself uncertain at the few-percent level, so σ < 0.4% does not depend on resolving the idle
term. Our own retraction in §6 was a failure to notice exactly this asymmetry — a 3% claim read off a
quantity with a 3–5% uncertainty floor.

### 4.6 What is measured and what is not

**Measured:** load-phase and idle power in every stated context state; per-state power; wake
time and wake energy; the lever sweep including precision, prompt length and output length; the
cold-start phase decomposition; co-residency idle power, VRAM and throughput; the closed-loop
service run, including its per-window power and carbon; the post-fix deadline sweep (§5.5); and the
instrument probes behind §4.1 and §4.5.2 — decay time, sampling-interval sensitivity, the
inter-burst power trajectory, the cold/hot-arm idle comparison, and the post-load floor recovery
(with per-sample VRAM and SM-clock evidence that the floor reading was taken with no context).

**Modelled** (computed from measured quantities): the arrival process λ; the batch-formation
delay (B−1)/2λ; the window-selection optimum c*; the duty-cycle cost that follows from measured
P_floor, T_wake and E_wake on the trace.

**Not measured:** continuous batching; tail latency under co-residency; consolidated
deployments beyond K=4; *instance-level* standby and cold start; node-level gating saving (E2);
the lever hierarchy under vLLM (E3); a schedulable power cap (E5 — not reachable from a container);
any grid other than UK 2024.

---

## 5. Results

### 5.1 The lever hierarchy under a static-batch service model

> ⚠️ **Scope correction (2026-09-18, experiment E3).** The hierarchy below was measured under a
> **static-batch service model**. Re-running the same sweeps through **vLLM 0.9.2 with continuous
> batching** gives a *different* hierarchy, and one lever moves across the first-order boundary:
>
> | Lever | static batch (§5.1) | **continuous batching (E3)** | ratio | verdict |
> |---|---|---|---|---|
> | concurrency / batch (`max_num_seqs`) | 70.63× | 52.95× | 0.75 | (the numerator) |
> | **weight precision** | 1.10× | **2.50×** | **2.27** | **broken** |
> | prompt length | 1.13× | 1.06× | 0.94 | preserved |
> | output length | 1.03× | 1.07× | 1.04 | preserved |
>
> The criterion is pre-registered in `EXPERIMENTS.md` (E3) and is applied unchanged here:
> **① the batch lever's dynamic range must be at least 10× every other lever, and ② every non-batch
> lever must stay under 20%.** Weight precision fails ② at **+150%**, so the verdict is **BROKEN**
> and the claim is rescoped: **"only batch size is first-order" holds for the static-batch service
> model, not for continuous batching.** §5.1's ordering must not be quoted without that qualifier.
>
> **What "broken" does and does not mean.** It means precision *significantly moves Δe* under
> continuous batching — that is the whole content of the verdict. It does **not** mean precision is a
> usable lever, because every low-Δe row in E3 also carries a quality alarm:
>
> | Row | Δe (J/token) | greedy-output agreement with the bfloat16 baseline |
> |---|---|---|
> | baseline (`max_num_seqs=16`) | 0.0402 | — |
> | **precision = fp8** | **0.0285** (1.41× lower) | **0.2402** ⚠️ |
> | **precision = int8** | 0.0712 | **0.1670** ⚠️ |
> | `max_num_seqs=1` | 0.5753 | 0.7793 ⚠️ |
>
> The analysis script refuses to report these as lever gains — *"this is not an energy win, it is
> trading quality for energy"* — which is the same rule §6 applies to the retracted bridge result.
> **Which non-batch lever is genuinely first-order under continuous batching therefore remains
> open**: what E3 establishes is that the *hierarchy* changes with the service model, not that
> precision is the lever that replaces batch.
>
> Artifacts: `remote/serve_vllm_levers.py` → `vllm_levers.json` (19 rows, 17 usable, 13.1 min),
> analysis `eval/vllm_lever_summary.py`. KV-cache dtype and speculative decoding are recorded
> `undecidable` (the former needs a vLLM build without `VLLM_USE_V1=1`), not as "no effect".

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
17.2792 to 11.4552 J/token — 33.7% of everything the *GPU* consumes. **All of these are GPU-only
figures**; §3.5 scales them to a node, and the honest headline is that 33.7% is an upper bound on
the node-level saving. Gating is the largest energy lever available to a single tenant on a single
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
| gating (process exit) | P_idle → P_floor | **33.7%** (of GPU energy) |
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
standby — §5.2's 33.7% energy win — leaves σ at 0.39%, because what remains (the 45.67 W card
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

A second window (offset 746 h, 6 simulated hours, 240×, λ = 4 tok/s) sweeps the deadline from 0.5 h
to 6 h. This is the **post-fix** run: the wake threshold is computed on the corrected carbon basis
(the pre-fix basis is recorded, with its correction, in `eval/canonical.py` and
`eval/deadline_report.py`). The basis matters doubly here, because it sets both the threshold and the
price of the unshiftable floor (c̄ 121.3 → 102.4 gCO₂/kWh; threshold 87.0 → 61.1).

| Config | D | windows | tokens | completion | total energy (J) | **J/token\*** | **gCO₂/1Mtok\*** | wake carbon |
|---|---|---|---|---|---|---|---|---|
| gated, carbon-blind | 6 h | 4 | 86,400 | 100.0% | 989,869 | 11.4568 | 326.50 | 125.3 |
| gated, carbon-aware | 0.5 h | 8 | 76,288 | 88.3% | 991,215 | 11.4724 | 326.78 | **101.0** |
| gated, carbon-aware | 1 h | 7 | 86,272 | 99.9% | 991,001 | 11.4699 | 326.84 | 109.6 |
| gated, carbon-aware | 2 h | 4 | 86,400 | 100.0% | 990,114 | 11.4596 | 326.49 | 124.0 |
| gated, carbon-aware | 4 h | 3 | 86,400 | 100.0% | 990,044 | 11.4588 | 326.33 | 124.5 |
| gated, carbon-aware | 6 h | 3 | 86,400 | 100.0% | 990,042 | 11.4588 | 326.32 | 124.5 |

`*` normalised to the common 86,400-token target. Standby is paid over the whole horizon however
many tokens were served, so only the normalised columns are comparable across arms.

**Total energy varies by 0.14%** (11.4568 to 11.4724 J/token) across a 12× range of deadline and a
2.7× range of window counts, and **total carbon varies by 0.16%** (326.32 to 326.84 gCO₂/1Mtok),
while the intensity actually selected at wake varies by **24.0%** (101.0 against 125.3 gCO₂/kWh).
The selection is real; the payoff is bounded by σ. The mechanism is now visible line by line in the
ledger: as ON time grows from 42.5 s to 95.2 s, the standby ledger *falls* by P_floor·ΔON = 2.4 kJ
(984,532 → 982,126 J) while the active ledger *rises* by 3.6 kJ (5,512 → 9,089 J). Tightening the
deadline neither creates nor destroys energy; it moves a few kJ from one line to the other, and the
1.2 kJ that does not come back is the extra cold starts. The share of horizon energy sitting in the
active ledger is **0.56% to 0.92%** — the σ = active-energy convention of the table above, not the
Δe one — which is why a 24% better selection buys 0.16%.

Two caveats belong in the same breath. First, the D = 0.5 h arm serves only **88.3%** of the target,
so part of its 19.35% selection advantage is work not done; the D = 1 h arm, which completes 99.9%,
holds a 12.48% advantage. Second, and more importantly, the carbon-aware arm's 101.0 gCO₂/kWh is
essentially *the horizon mean* (102.4): what selection repairs is the carbon-*blind* policy's
placement, which sits well above that mean (125.3), not the ambient average. It is not a claim to
beat the average, and on the third window below it does not.

The pre-fix run of this same configuration opened a different window set (threshold 87.0 rather than
61.1) and gave a **wider** energy spread, 0.37%, against a **narrower** selection spread, 17.7%
(103.1 against 125.3). Correcting the basis made selection stronger and the invariance tighter —
the direction that argues the null is a property of the physics rather than of the bug. Absolute
carbon is not comparable between the two runs, because the floor's price moved with the basis; the
invariance is, and it holds under both.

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
| model: P_floor/λ + Δe(B=256), λ=4 | **11.4517** |
| σ analysis, same configuration (`eval/shiftability.py`) | 11.4552 |
| **live closed loop, measured** (24 h horizon, 8 windows, 345,600 tokens) | **11.4548** |

Three independent routes agree to **0.03%**, and the always-on comparator at the same load is
17.2792 J/token, so the measured saving from gating is 33.7% **of GPU energy** (§3.5 scales it to
a node; every figure in this subsection is single-run, see §4.5). In a separate 12 h run, a
stricter projection that also charges measured cold-start energy per window reproduces the model
to +4.6%. **Gating is validated end-to-end; it is the only carbon-relevant design in this work
that a live service confirmed.**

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
   (33.7% from gating to the floor) and label the rest as conditional rather than as a result.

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
4.3%. **Error 2 — accounting by power instead of energy per unit of work.** Bridging is slower,
so equal work occupies more time, which a power-only model does not charge for: per-token energy
comes out *higher* for bridge, not lower — the power "saving" is entirely a throughput penalty.
**Error 3 — an estimated power value in a headline table.** The original table used a bridge
power of 120 W = 0.68 × full, an estimate that was never measured; it was later replaced by a
full-window mean that was itself not comparable.

> **Two independent errors in opposite directions, in the same headline.** The corrected version
> above still rested on a throughput figure (43.5 tok/s) that **had no measurement artifact**: the
> only throughput file in the repository listed `FULL 49.9 (10 generations)` and `DSA 34.8
> (3 generations)`, no 43.5, and the two entries were not even the same workload. That value is
> now replaced by a measurement made for the purpose (`remote/measure_bridge_vs_full.py`:
> same model, same prompt, same generation length, same session, three arms interleaved
> round-robin, throughput and power sampled in the **same time window**, n = 5, two contexts):
>
> | ctx | arm | tok/s (95% CI) | load-phase W | **E/N (J/token)** | vs full |
> |---|---|---|---|---|---|
> | 256 | full | 47.41 [47.28, 48.02] | 178.07 | **3.7656** | — |
> | 256 | bridge (triton) | 31.78 [31.45, 31.87] | 144.45 | 4.5709 | **+21.4%** [20.7, 21.6] |
> | 2048 | full | 45.20 [44.59, 46.04] | 181.93 | **4.0161** | — |
> | 2048 | bridge (triton) | 30.46 [29.42, 30.91] | 159.51 | 5.2752 | **+31.4%** [30.0, 33.1] |
>
> So the direction this section retracts **survives and strengthens**: the power saving is real
> but smaller than the throughput loss (−12.3% to −18.9% in power, −32.6% in throughput), giving
> **+21% to +31% energy per token** rather than the +9.8% quoted below. Two consequences: the
> corrected values in §6.2 are **conservative** (a more expensive bridge makes every bridging
> policy *more* negative, not less), and the magnitude attributed to "Error 2" above should be
> read as measured, not estimated. For completeness, the throughput penalty is not a property of
> sparsity as such: `block_sparse_attention`'s per-layer cost is **10.3×** plain attention
> (a Python-level block loop plus a materialised dense mask), against a plain-attention share of
> only **~6%** of a batch-1 decode step — see §4.5.2 and the cluster discussion in §7.2.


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

### 6.4 The third lever: a "sparse" attention that is worse on both axes at once

Our abstract names three levers the literature relies on: shift work in time, switch precision, and
**skip attention blocks**. §6.1–6.3 dissect the second. This subsection reports what happened when
we measured the third one properly — not as a story of a missing optimization, but as a second,
independent instance of the same failure: **numbers that are internally consistent, procedurally
legal, and measuring the wrong thing.**

**The result is two-dimensional, and both dimensions are negative.** Quality, on wikitext-103 with
Qwen2.5-7B, 40 sequences of 2048 tokens formed by concatenating the corpus into a stream and
re-chunking (so that the window is binding for every sequence), with every arm asserted to be
genuinely sparse (`sparse calls == calls`, `kept_frac < 1`, recorded in the artifact):

| kept fraction | PPL | vs full |
|---|---|---|
| 1.000 (full) | 6.8200 | — |
| **0.469** | 7.7092 | **×1.130** |
| 0.375 | 9.6039 | ×1.408 |
| 0.305 | 11.6433 | ×1.707 |
| **0.219** | 15.3668 | **×2.253** |

Energy, on the same workload family (2048-token prefill, three repetitions, GPU verified exclusive
by a compute-process check recorded in the artifact):

| arm | tok/s | power | **E/N (J/token)** | vs full |
|---|---|---|---|---|
| full | 12477.3 | 296.7 W | **0.0238** | — |
| kept 0.469 | 10068.6 | 298.9 W | 0.0297 | **+24.8%** |
| kept 0.375 | 9968.2 | 297.0 W | 0.0298 | **+25.3%** |

**Power does not fall at all** (296.7 → 298.9 → 297.0 W). Prefill is compute-bound, so an additive
mask that does not reduce arithmetic adds overhead without reducing the power draw. There is
therefore no sense — not even in sign — in which this lever saves energy, and at 47% retention it
also costs 13% perplexity. **A knob that makes both axes worse is the cleanest possible instance of
finding 1 in §5.1:** a compute-side lever moving 1.1× in Δe, against 70.6× for batch size.

**At 16 K the penalty is six times larger, not smaller.** The Amdahl gate of §5.1 admits attention
sparsity only where the attention share is large; at ctx 16384 that share is **40.65%** (§4.5), the
most favourable point we have. Repeating the energy measurement there:

| arm | tok/s | power | **E/N (J/token)** | vs full |
|---|---|---|---|---|
| full | 11182.8 | 294.0 W | **0.0263** | — |
| kept 0.469 | 4166.5 | 280.8 W | 0.0674 | **+156.4%** |
| kept 0.375 | 4143.2 | 284.2 W | 0.0686 | **+160.9%** |

Throughput falls 63% while power falls 4.5%. The mechanism is the mask itself: at 16 K the additive
mask is `(1, 28, 16384, 16384)` in bf16 — about **15 GB per attention call** — so the device spends
its time streaming a mask rather than multiplying. **The lever is at its worst exactly where the
theory says it has its best chance**, which is the sharpest form this paper's finding 1 can take: at
the single most favourable configuration we could construct, a compute-side carbon lever costs
2.5× more energy than doing nothing.

> **What this does and does not indict.** The numbers above measure the implementation that is
> shippable in `transformers` today: a dense additive mask over SDPA. A kernel that genuinely skips
> blocks is a different and more favourable case — we measured one (FlexAttention with a block mask)
> at **2.14×** against dense SDPA at ctx 16384, worth a projected **−21.7%** end-to-end at the same
> 40.65% attention share. That projection is an operator-level measurement scaled by the share, not
> an end-to-end result, and it is bounded above by the share itself. But even granting it, the
> quality column above does not move: a real kernel skipping the same blocks pays the same
> **×1.130** perplexity at 47% retention. **The lever therefore fails on quality before it can
> succeed on energy**, which is the same ordering §6.2 found for the precision lever.

**The mechanism is instrumented, not asserted.** §6.1 states that the earlier bridge "saving" was
entirely a throughput penalty. Here we measured the mechanism directly rather than inferring it:
the sparse path adds host-side work (mask construction, a `repeat_interleave`, an `expand`, a
`contiguous`) between GPU kernels, so the GPU idles in the gaps. Averaged over wall-clock,
`power.draw` therefore *falls* while throughput falls further — which is exactly the −10.9% power /
−12.8% throughput / +2.2% per-token pattern of Error 2, reproduced in a second, independent codebase.
The same mechanism has a degenerate case in decoding: the mask constructor special-cases a
single-query step to full causality, so under generation the operator performs **full causal
attention plus the mask overhead** — the assertion `sparse calls > 0` fails at `kept_frac = 1.000`,
which is how we know there was never anything to save.

**Three silent failures produced the legal-looking numbers.** Each was invisible to every test we
had, and each is worth stating because the pattern recurs (§6.4.1).

**(a) The evaluation corpus was shorter than the operator's threshold.** The mask constructor
returns an all-ones mask when the key length does not exceed the window, which is a deliberate guard
against edge conditions. The evaluation, however, used texts of 14–256 tokens, so every "window ≥
512" arm silently evaluated **full attention**. The tell was not an error but an implausible
*agreement*: PPL came out 13.4546 against 13.4550 for full. We read that as "lossless sparsity"; it
is the fingerprint of having run the control twice. The fix is procedural, not numerical — the
corpus must be longer than the operator's threshold, and the artifact must record how many evaluated
sequences were actually in the sparse regime.

**(b) Absolute power quoted as energy.** The −10.9% "saving" of Error 2 reappeared as a *fresh*
observation in a different project: 178.1 W ÷ 49.9 tok/s against 158.7 W ÷ 43.5 tok/s is **+2.2% per
token**. The same accounting error, made twice, months apart, by the same author.

**(c) A shape-contract bug read as a scientific finding.** The sparse path returned
`scaled_dot_product_attention`'s `(B, H, N, D)` where the attention-interface contract requires
`(B, N, H, D)`. The caller's subsequent `reshape(B, N, −1)` has **exactly the same element count**,
so it does not raise: it silently exchanges the token and head axes. Measured over 28 layers this
produced a logit cosine of ≈ −0.02, which was read as "attention sparsity destroys fidelity" and
motivated abandoning the operator. The control that located it is the one worth remembering:
construct a configuration whose mask is **bit-equivalent to full causal attention** — in our case
`kept_frac = 0.500244`, with 100% of rows fully causal — and assert that the output matches the
control. That configuration gave cos = −0.0405 before the fix and **0.999924** after it. When a
provably-neutral treatment does not reproduce the control, the fault is in the plumbing, not in the
physics.

#### 6.4.1 The same defect class in five codebases

We audited the operator libraries we maintain for the property "the decisive number is produced by
something other than what it names". Every one of them exhibited it, and none of the failures raised
an exception, failed a test, or produced an implausible magnitude:

| Codebase | What it claimed | What the decisive measurement showed |
|---|---|---|
| sibling S1 (long-context hybrid routing) | an efficient path with 79.7% fewer FLOPs | output was **constant** — equal to the output projection's bias. The linear branch's feature map underflowed to exactly `0.0` because a projection was never normalised, so every token routed to that branch received no information. **S1 now documents this itself**, guards it with a regression test, and reports the before/after (0% vs 100% zero features) |
| sibling S1 | a routing probe showing gate effectiveness | the probe ran on an **untrained** model. S1 now states that its own routing diagnostic is bimodal and is "a measurement of noise" until re-run with a checkpoint |
| sibling S1 | hybrid routing is cheaper | **its FLOP reduction does not survive contact with wall-clock**: 80.45% fewer FLOPs at a sequence length of 2048, and **9.71× slower** than full softmax (615.50 vs 63.38 ms), with the reduction *negative* at length 128. S1 localises the cost to the pruning bookkeeping (a `nonzero` plus per-layer gather/scatter, with a device synchronisation per layer), and its own data shows the tell: the configuration routing **fewest** queries (0.3%) carries the **largest** relative overhead (4.07×) |
| sibling S2 (a "sparse" aggregation) | sparse aggregation | the full `QKᵀ` was still computed: zero FLOPs saved |
| sibling S3 (a tree-structured attention prior) | a distance-based structural prior | the distance returned a *depth difference*, identically `1` on a balanced tree — a row-wise constant, which softmax annihilates. Measured effect: **exactly `0.000e+00`**, bit-identical to no bias. 209 tests passed under **both** the broken and the corrected definition |
| CASB (bridge) | a tree-distance bias injected into attention | the injection was gated on `attention_mask is not None`, while the sdpa path passes `None` in **28 of 28 layers** (measured) — so the bias was never applied |
| CASB (this section) | sparsity worth its overhead | both axes worse, as above |
| CASB (E2) | process-exit gating saves 33.7% | the RAPL domain discovery counted each package **three times** (sysfs exposes one domain under several paths), inflating the host term 3× and producing a reading **above the two sockets' combined physical ceiling** |

The pattern is not carelessness. It is that **"we added a mechanism" and "the mechanism had an
effect" are different claims, and only the second is measurable** — while the first is what the code,
the configuration and the commit message all report. §6.3's check list is what we now run before any
carbon claim; §6.4.2 lists the four checks this section adds.

> **Three of these rows are now the sibling libraries' own published findings, and the distinction
> matters.** S1's dead path, its untrained probe and its FLOP-versus-latency gap are documented,
> measured and guarded **in S1's own README** by the time of writing — we are citing a published
> correction, not exposing one. That is the outcome this audit is meant to produce: not a catalogue
> of other people's mistakes, but evidence that **a project can measure its way out of this class of
> failure once it asserts effect rather than intent.** The rows where the finding is still ours are
> exactly those with no such write-up.

#### 6.4.2 Four further pre-flight checks

5. **Assert the operator is live, in the artifact.** A call counter alone is insufficient in the
   presence of silent fallback: record both the call count and the *realised sparsity*
   (`kept_frac < 1`), and refuse to emit results when either assertion fails.
6. **Assert the evaluation regime exceeds the operator's threshold.** A corpus shorter than the
   window converts the treatment into the control without any warning, and the symptom is a
   suspiciously exact agreement with the baseline rather than a discrepancy.
7. **Use provably-neutral configurations as controls.** If a treatment can be made bit-equivalent to
   the baseline, assert that it reproduces it. This single check is what localised (c), after the
   mask itself had been verified correct element-by-element.
8. **Never quote absolute power for a lever that changes throughput.** If throughput moves, the only
   comparable quantity is energy per unit of work.
9. **Repeat any measurement whose deviation you intend to interpret.** A single run's departure from
   expectation is not evidence until it exceeds the session's resolution floor (§4.5.2 puts it at a
   few percent at low λ). This applies with particular force to the numbers in this paper, which are
   all *measured* — the defect we are documenting is in how they were **accounted for and reported**,
   not in whether they were taken. §6.4's own 16 K energy result is the case: it departs from the
   expectation by +156%, so it is worth re-running before being quoted, and it is quoted here only
   after the repeat, with the run-to-run spread stated alongside it.

> **A distinction this section must not blur.** Two failure modes look similar in a table and are
> not the same thing. In one, a path was **measured but mis-accounted**: the logs exist, the numbers
> are real, and the error is in the inference drawn from them — that is this paper's own history, and
> it is correctable by re-running and re-deriving. In the other, a path **never emitted information
> at all** (the S1 case in §6.4.1, whose "efficient" output was a constant), where no amount of
> re-accounting helps because there was never a measurement underneath. **The first is a discipline
> failure; the second is a dead path.** Both belong in the taxonomy, but conflating them would
> wrongly impugn numbers that were genuinely taken.

#### 6.4.3 The frontier reached the same boundary from the other side

It would be reasonable to read this section as "the lever was merely implemented badly". The
literature suggests otherwise. The 2025 sparse-attention line — NSA, MoBA, InfLLM-V2 — shares one
design decision: sparsity is **trainable and present from pre-training**, never bolted onto a
pretrained model at inference time. That is the same conclusion our measurements force, reached from
the opposite direction: we attempted the inference-time version and measured it as a double loss.

Two of their released choices reproduce our quantitative boundaries rather than contradicting them.
InfLLM-V2's shipped configuration sets `dense_len = 8192`: **below 8192 tokens it runs dense
attention and the sparsity is switched off** — the Amdahl gate of §5.1, expressed as a
production config field, against our measured crossover (block sparsity is a net loss at ctx 4096:
0.97× and 0.85×). MoBA is reported as "used for prefill only, while we switch to full attention
during generation" — the same boundary our decode instrumentation found, where the mask degenerates
to full causality at a single-query step.

So the third lever of our abstract is not unsolved; it is **solved by moving the problem earlier,
into pre-training**, and where it is not solved, production configurations disable it under
precisely the conditions our measurements predict. For a carbon-aware serving paper the consequence
is the same either way: **an inference-time compute scheduler cannot reach it.** The lever is real
for throughput and memory, which is where its authors claim it, and it is not a carbon lever. That is
consistent with §5.1 and it is the reason our framework puts σ first.

> **Companion measurement (2026-11-14).** The inference-time windowing experiment in the sibling
> GEV-SASA repository was re-run after fixing a causal leak in the mask builder (the prefix branch
> omitted `& (j <= i)`). The corrected result is a **coverage law**: the static window succeeds iff
> the task-critical token is inside it — 20/100 at prefix64 and **100/100** after pinning the ~7
> needle tokens. The earlier 0/100 was an artifact. This does not change §6.4's conclusion — the
> operator-side lever is still a net loss at these budgets — but it changes *why*: the failure is
> which keys are kept, not softmax renormalisation. The same case is the cross-domain "surviving
> negative" in GEV-SASA's `papers/manufactured-negative-results/PAPER.md`, alongside this paper's
> own retraction.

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
get out of the way entirely between windows (33.7%, requiring a durable queue and a 11.55 s cold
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
expect it to deliver the 33.7% that gating is worth and no more, until the instance itself can be
released.

### 7.2 Extrapolating to clusters: the same physics, different scale

Everything above is measured on **one accelerator**. The extrapolation is short because it is not
an analogy: a single card and a fleet are measuring **the same physical quantity, σ** — the share
of energy that can be placed at a chosen time or in a chosen place. What a fleet has that a card
does not is **more authority to physically switch things off**: rack-level and region-level power
control instead of one process exiting. Everything else follows from that.

We state these as **predictions**, each with the measurement that would falsify it; designs are in
`DIRECTIONS.md`. None of it is a result of this paper.

The law splits rather than changes. Where this paper has one carbon signal over time, a fleet has
two channels:

$$\text{saving} \;=\; \underbrace{\Big(1 - \frac{c^{*}_{\text{time}}}{\bar c}\Big)\,\sigma_{\text{gate}}}_{\text{temporal}}
\;+\; \underbrace{\Big(1 - \frac{c^{*}_{\text{region}}}{\bar c}\Big)\,\sigma_{\text{route}}}_{\text{spatial}}
\;-\; \underbrace{\frac{c_{\text{net}}\,e_{\text{net}}}{\bar c\,E/N}}_{\text{network cost}}$$

Three things about this expression matter. The last term is a **cost, not a share**: moving work
between regions moves bytes over a WAN with its own energy and its own grid intensity, so it must
be subtracted rather than folded into σ — this paper's meter reads the accelerator and cannot see
it at all. Second, the two positive terms are **substitutes, not a sum**: work routed elsewhere
cannot also be shifted in time, and a region that has been powered down cannot serve as a spatial
sink. Third, only the middle term is new physics; the outer two are the accounting this paper
already does.

**Spatial arbitrage is the strongest cluster lever, for a reason this paper measured.** Its
headroom factor is far larger — regional intensity gaps of 5–8× against the 35% we measure across
24 h within one grid — and σ_route can approach 1 because a request routed onto a fleet that is
*already awake* adds only Δe and no standby. That is the cluster-scale version of a result we did
measure: **σ rises from 9.7% at λ=2.9 tok/s to 76.7% at λ=6301 tok/s** (Table 7.1), because above
the crossover the idle term is amortized away by traffic the fleet was serving anyway. Routing is
the *spatial* way of achieving what load — or another tenant's load — achieves *temporally*.

| λ_real (tok/s) | 2.9 | 12.2 | 72.3 | 265 | 1000 | 2042 | 3964 | 6301 |
|---|---|---|---|---|---|---|---|---|
| measured σ | 9.7% | 33.0% | 64.5% | 67.1% | 69.7% | 72.2% | 76.5% | **76.7%** |
| `P_idle/λ` share | 90.3% | 67.0% | 35.5% | 32.9% | 30.3% | 27.8% | 23.5% | 23.3% |

*Table 7.1 — the E1 sweep. Two axis conventions are in play and must not be confused: this table
lists the **realised** rate λ_real, whereas fig. 3 plots the same eight points against the
**target** rate λ_target (4 → 6651 tok/s), which is what the grid actually asks for. They differ
only where the grid asked for more than the machine could deliver (λ_target 4 → λ_real 2.9,
16 → 12.2, 6651 → 6301; the artifact flags those rows `saturated`). The σ values above are the
same under either reading — only the axis label moves. And the σ in this table uses **each point's
own Δe**: at low load the service only ever forms batch ≈ 1, so the leftmost column is **not**
comparable to the B = 256-convention σ < 0.4% quoted in the abstract and §5.5 — the two answer
different questions (the "shiftable column" note of §5.5 applies here unchanged).*

So the falsifiable prediction is sharper than "routing helps": **routing to an already-awake fleet
pays; waking a fleet to receive the work does not** — the latter merely trades a temporal gate for
a spatial one and pays the destination's cold start instead, which is structurally the same as
this paper's 0.06 pp result.

**Rack-level gating is the shortest path to closing this paper's main open boundary.** σ → 1
requires standby → 0, which we could not measure inside a container (§5.7) and which is exactly
the assumption the field's headline numbers rest on. At rack scale the DCIM layer *can* cut power,
so the assumption becomes testable, and §A.5's E2 protocol transfers unchanged — including its
refusal to invent a host number when no meter is available. The one discipline that keeps this
honest: **the destination fleet's standby must enter the same ledger.** Otherwise the work has
*relocated* standby rather than eliminated it. Prediction: node-level gating saving rises from
33.7% (GPU-only) toward 100%, minus cold start (11.55 s measured) and queue drain, and minus
whatever capacity another region must add to absorb the work.

**Power capping should be reformulated before it is run.** The folk claim ("150 W slow beats
300 W fast") is true per unit power and false per unit work: we measure power rising 56.3% while
Δe falls 70.6×, so capping power — which also caps throughput — should *raise* J/token unless the
capped segment's power falls faster than its throughput. The right question is therefore
conditional, not binary: **under what conditions does the capped configuration's power fall faster
than its throughput?** That is a measurable question, it must be answered in energy per token
(the error §6 retracts our own headline for), and it is cheap: a power-limit sweep with a
throughput-limited control arm to separate the two effects.

**What this framework cannot speak to.** Inter-region network energy (the cost term above is
currently unmeasured), host and node power (§3.5), fleet-level DCIM behaviour, and whether
routable requests exist at all — our service model is a static batch and overstates latency, so a
latency-tolerant routable population is an assumption, not a finding. Cooling and heat reuse are a
different question again: they change how energy is *allocated*, not the shiftable share, and
folding them into σ would blur the accounting rather than extend it.

### 7.3 Threats to validity

- **Static batching.** Throughput is measured on identical prompts generated together. Energy
  quantities are unaffected; the latency model overstates interactive latency.
- **One GPU family, one model, one grid.** A800 PCIe, Qwen2.5-7B, UK 2024. The *structure* of the
  decomposition is hardware-independent and replicated across two physical cards (§5.1), but the
  constants — floors, crossovers — are not.
- **λ is exogenous.** We model a single tenant whose arrival rate is given. Consolidation is
  measured but not jointly optimized with the delay channels.
- **Gating is validated; instance release is not.** §5.7. The 33.7% is measured; σ → 1 is an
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
  alive to hold the queue, and that host's draw is not in our accounting (§3.5): our 33.7% is an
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
Process-exit gating reaches the card floor and is worth 33.7% **of GPU energy** — an upper bound on
the node-level figure, since the host that holds the queue is not in our meter (§3.5) —
reproduced by a live closed-loop service to +0.03%, with a cold start that is 11.55 s and only
2.2% GPU.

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
| Closed loop (24 h, 12 h) and deadline sweep | `data/results/long_*.json`, `closed_loop_a800.json`, `cl_duty_a800.json`, `cl_stz_a800.json`, `deadline_sweep_a800.json` (pre-fix basis), `deadline_sweep_fixed.json` (post-fix basis, §5.5) |
| Load-phase power logs | `casb-real/power_log_load.csv`, `casb-real/measurements_dsa_triton/*/power_log.csv` |
| Instrument probes (decay, sampling interval, gap trajectory, thermal bias, floor recovery) | `data/results/power_decay.json`, `sampling_rate.json`, `gap_power_a800.json`, `thermal_bias.json`, `thermal_bias_trace.json`, `floor_recovery.json` |

### A.2 Measurement protocol

Power is sampled with `nvidia-smi --query-gpu=power.draw` at 100 ms. For load power we report the
mean over samples ≥ 100 W, excluding 0.5 s at each end of the window. Idle power is the median
over ≥ 8 s of quiescence in the stated context state. Throughput is the median of 3 repetitions
of a static batch after warm-up. Closed-loop runs use a compressed simulated clock (240×), and
standby energy is derived from the horizon, `E_idle = P_floor·(H_sim − ON_real)`, **not** by
scaling measured standby by the compression factor: compression does not shorten a real cold
start, so the ON duration must not be scaled.

Two properties of the instrument were measured rather than assumed, because four separate
measurement errors in this project traced back to them (§4.5.1). **Sampling interval:** the same
fixed load gives 0.2795, 0.2796, 0.2796 and 0.2813 J/token at 10, 50, 100 and 500 ms — a 0.66%
spread, smaller than the run-to-run spread at any one setting, so 100 ms is not a bias source. The
achievable floor is ~20 ms, because one `nvidia-smi` invocation itself costs about that long: the
"10 ms" row is a 20 ms measurement. **Decay:** after a load ends, card power needs **50 s** to
come within ±1 W of its asymptote, and the asymptote itself carries a ~1.8 W thermal-history
dependence (cold 46.22 W against a post-load 48.04 W). Every idle or floor figure in this paper is
therefore taken after at least 50 s of quiescence, and floor values from different logical states
(process exited vs. container started) are never averaged together.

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
python scripts/remote_run.py remote/sweep_deadlines.py         /root/autodl-tmp/lever_audit
python scripts/remote_run.py remote/sweep_load_regime.py       /root/autodl-tmp/lever_audit   # E1
python scripts/remote_run.py remote/repeat_and_ci.py           /root/autodl-tmp/lever_audit   # E4
python scripts/remote_run.py remote/probe_power_decay.py       /root/autodl-tmp/lever_audit
python scripts/remote_run.py remote/probe_sampling_rate.py     /root/autodl-tmp/lever_audit
python scripts/remote_run.py remote/probe_gap_power.py         /root/autodl-tmp/lever_audit   # P3
python scripts/fetch_audit.py

# Local analysis
python eval/canonical.py             # single source of truth; every number with provenance
python eval/lever_summary.py         # §5.1
python eval/flexibility_curve.py     # §5.3
python eval/consolidation.py         # §5.4
python eval/shiftability.py          # §5.5 (sigma, both bases)
python eval/wake_tiers.py            # §5.2 (wake cost by tier)
python eval/long_horizon_check.py    # §5.5 (live-loop normalised columns)
python eval/deadline_report.py       # §5.5 (post-fix deadline sweep, normalised columns)
python eval/sigma_curve.py           # §7.2 (measured sigma(lambda), fig. 3)
python eval/uncertainty.py           # §4.5 (CIs from the repeats)
python eval/replay_energy_correct.py # §6.2
python -m pytest tests/ -q           # accounting, document and consistency guards
```

### A.4 Honest boundaries

**Measured:** carbon trace; load-phase and idle power in each context state; wake time and
energy; the lever sweep including precision and prompt/output length; the cold-start phase
decomposition; context residual power; co-residency idle power, VRAM and throughput; the
closed-loop service runs and the deadline sweep (in both the pre-fix and post-fix carbon bases);
the instrument probes — post-load decay time, sampling-interval sensitivity, and the gap-power
trajectory that explains the two-term model's low-λ residual; the repetition study behind §4.5.1;
the retraction's corrected replay.

**Modelled from measurements:** arrival process λ; batch-formation delay; the duty-cycle cost
model; the window-selection optimum c*; the σ of each configuration.

**Not measured:** continuous batching; tail latency under co-residency; consolidated deployments
beyond K=4; instance-level standby and instance-level cold start; **the host's power draw**;
node-level gating saving (E2); the vLLM lever hierarchy (E3); a schedulable power cap (E5, not
reachable from a container — `nvidia-smi -pl` returns `Insufficient Permissions`); any grid other
than UK 2024.

**Conditional, not measured:** the σ → 1 scenario in §5.5 and §5.7 (standby = 0 via instance
release), and the K=8 consolidation row of §5.4.

### A.5 Experiment status

This revision replaced four claims' worth of extrapolation with specified experiments. Two have now
been executed and their results are in the body of the paper; the remaining three are written as
code, are **not** executed, and carry the acceptance criterion that would decide between the
paper's thesis and its refutation. Full protocols, cost estimates and reporting requirements are in
[`EXPERIMENTS.md`](EXPERIMENTS.md).

| # | Experiment | Code | Status | Decides |
|---|---|---|---|---|
| **E1** | High-λ regime sweep: measure σ(λ) from λ = 4 to the throughput ceiling with a Poisson arrival process, and run a carbon-aware vs carbon-blind policy at both ends | `remote/sweep_load_regime.py`, `eval/sigma_curve.py` | ✅ **ran** (§7.2, fig. 3): σ rises 9.7% → 76.7% as λ goes 2.9 → 6301 tok/s, and the two-term model is exact to ≤ 0.7% for λ ≳ 64 | Whether the paper's central negative result is a property of *flexibility in general* or only of the low-utilisation regime it was measured in. Acceptance: total carbon differs by <1% at λ=4 and >5% at λ ≈ λ*; the σ(λ) curve is the paper's headline figure either way. |
| **E2** | Node-level power and instance release: meter the *host* as well as the GPU (wall meter, IPMI/Redfish, or a two-week gated-vs-always-on A/B read from a provider's carbon report) | `remote/measure_node_power.py`, `eval/node_power_report.py` | ⏳ not run — no plug or BMC reachable from the container | The size of §3.5's host correction. Acceptance: node-level gating saving reported with its host term; if the host does not sleep, the paper's 33.7% becomes the 10–25% range of §3.5 and must be restated as such. |
| **E3** | Lever hierarchy under a real serving stack: vLLM with continuous batching, re-running §5.1 and adding fp8/int8 and KV-cache quantization | `remote/serve_vllm_levers.py`, `eval/vllm_lever_summary.py` | ⏳ not run — no vLLM on the instance and insufficient disk for the weights | Whether §5.1's hierarchy — and therefore the paper's dismissal of precision as a lever — survives production batching. Acceptance: if any non-batch lever exceeds 20% of Δe under vLLM, §5.1's "no first-order lever outside batch" must be scoped to static batching or withdrawn. |
| **E4** | Repeatability: n ≥ 5 independent runs per configuration with a single-session idle calibration, reporting confidence intervals | `remote/repeat_and_ci.py`, `eval/uncertainty.py` | ✅ **ran** (§4.5, §4.5.1): the three headline numbers survive; batch span 75.1× [72.8, 77.4] against the paper's 70.6×; gating saving 32.9% [30.7, 35.1] containing 33.7%; closed−gated +0.04% [0.039%, 0.053%] containing 0.03% | The resolution floor of §4.5. Acceptance: replaces §4.5's "not resolvable" rows with measured CIs; any claim whose CI spans zero is reported as a null result. |
| **E5** | Is the carbon saving larger under a power cap? Three arms — cgroup-limited, unfettered control, and always-on baseline — at fixed quota | `remote/probe_power_limit.py` | ⏳ not run — `nvidia-smi -pl` returns `Insufficient Permissions` in the container, and the script refuses to fabricate a value | Whether the inequality `(P₁−P_idle)/(P₀−P_idle) < thr₁/thr₀` holds in practice, which decides whether a DCIM power cap *raises* σ or is a throttle in disguise. Specified in `DIRECTIONS.md` §3. |

**Retracted:** CASB's +3.08% headline (§6.1–6.2).

### A.6 Environment fingerprint: what makes two collections comparable

Every collection writes `ENV.json` beside its `power_log.csv`, and the same three hashes go into
`MANIFEST.environment`. They answer three *different* questions, and conflating them is the mistake
this section exists to prevent.

| Hash | Covers | Question it answers |
|---|---|---|
| **`env_hash`** | Invariants: ECC mode, **L2 cache size**, the GPU's **NUMA node**, VBIOS, board/part numbers, PDI, Inforom and ECC-object versions, PCIe link, max clocks, power limits, MIG/persistence, CPU model and microcode, NUMA split, driver/CUDA/torch versions | *Are these two collections from the same environment?* **This is the reproducibility criterion.** |
| `q_hash` | The **whole** `nvidia-smi -q` output, canonicalized | The "all fields" backstop: fields NVIDIA adds later are covered automatically |
| `state_hash` | Telemetry: `power.draw`, temperature, current clocks, utilization, … | *Were the two collections taken in the same state?* |

**`state_hash` is not evidence of reproducibility, and we say so in the artifact itself.** It is a
snapshot of an unstable signal: `power.draw` is a different number a second later, and temperature
climbs monotonically under load. Two equal `state_hash` values are a coincidence, not a
demonstration; two unequal ones do not indicate an error. Its only legitimate use is *explaining* a
difference — "this CSV was taken on a cold card at idle, that one after a saturating load". The
claim of reproducibility attaches to `env_hash`, which is the field to compare when a replication
fails.

Three normalization decisions in `q_hash` came from measuring the machine, not from taste:

1. **Hierarchical paths rather than bare labels.** The A800's `-q` exposes 153 distinct leaf labels,
   of which **28 are duplicated**: `current` alone appears **7 times** (MIG Mode, ECC Mode, Power
   Smoothing …). Without the section path, a change in one is indistinguishable from a change in
   another.
2. **Sorted canonical lines.** One `-q` invocation never matches the next byte-for-byte — the first
   difference is the `Timestamp` — and the order of sections is not contractual. Sorting makes the
   hash invariant to output order.
3. **Process rows are dropped wholesale.** They are ordered by PID, and the PID differs every run,
   so keeping them would make `q_hash` change on exactly the machines where it is most needed. On an
   idle card the process block is empty, which is why this is easy to miss while testing.

We did not assert that these three steps suffice — we made the property **self-testing**
(`python -m casb.measurement.env --q-stability`, which exits non-zero when it fails). That
diagnostic immediately found a leak our first implementation had missed: the PCIe **throughput
counters** (`pci/tx throughput = 400 KB/s`) are live telemetry too, and two consecutive invocations
produced different `q_hash` values. With them excluded, three consecutive `-q` dumps reduce to
**90 identical canonical lines** (113 telemetry lines dropped), `q_hash` is bit-identical across
independent invocations, and `state_hash` changes as it should. The three hashes behave as designed
only because the design was measured, not because it was asserted.

The raw `nvidia-smi -q` output cannot simply be hashed: it interleaves live telemetry with identity,
so a raw hash changes on every invocation and carries no information. Identity and state must be
separated *before* hashing.

Two further properties of this instrument were measured rather than assumed. **L2 cache size is not
obtainable from `nvidia-smi`**: `l2_cache_size` is not a valid query field, and `-q -d ECC` reports
only `SRAM L2 : N/A`. It comes from the CUDA device properties (40.0 MiB on our A800); where no
source is available the value is recorded as `null` with the missing source named, never as `0`,
because a zero would make two different cards look identical. And **the PCI bus ID must be
normalized** — `nvidia-smi` reports `00000000:52:00.0` while sysfs expects `0000:52:00.0`. Without
that, `/sys/bus/pci/devices/<bdf>/numa_node` never resolves and the NUMA node silently reads as
`null`, which is one of the most common real reasons two same-model cards disagree.
