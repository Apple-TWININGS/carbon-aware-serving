**English** · [中文](README.zh-CN.md)

# carbon-aware-serving (CASB)

> **How to read this README**: **30 seconds** = the figure and the conclusions in this section; **5 minutes** = the §0 table + §1 + §3 + §4 + §10;
> **full** = everything + [`PAPER.md`](PAPER.md).

## 30-second version

**What I did.** On a single NVIDIA A800, I measured every knob of "carbon-aware LLM serving" —
a real UK 2024 carbon-intensity trace (17,537 half-hour points), `nvidia-smi` power sampling at 100 ms,
6 real-machine experiments + 5 methodological probes, 67 measured artifacts, test guards watching every number.

**Conclusion.** The field's consensus is "move the work to when the grid is clean." Measurement splits it into a product:

$$\text{actual saving} \;=\; \underbrace{(1-c^*/\bar c)}_{\text{choice: carbon-intensity headroom}}\times\underbrace{\sigma}_{\text{shiftable energy share}}$$

The carbon-intensity headroom is real at **35%**, but at the real deployment point (λ=4 tok/s, "batch and then stay on") **σ is only 0.198%** —
that 35% of headroom cashes in only **0.06 percentage points**. **The bottleneck is not the policy, it is the shiftable share.**
What actually raises σ is a **capacity decision**, and both routes have been measured: co-residency (**73.5%** per tenant) and
process-exit gating (**33.7%**, GPU scope).

**Evidence.** Every number carries the script that produced it and its convention; `eval/canonical.py` is the **single source of truth**;
the tests are all green (`pytest tests/ -q` → **761 passed**, 0 skipped, re-check it yourself);
the full paper is in [`PAPER.md`](PAPER.md) (including one self-retraction).

![σ(λ) measured phase diagram](figures/fig3_sigma_curve.png)

*fig3: the σ(λ) phase diagram (measured in E1) — λ swept from 4 to the throughput ceiling of 6651 tok/s, 8 scattered points, each one a real-machine measurement,
not a fit. This figure has three easy misreadings, so let me state them up front:*

1. **Both λ\* are drawn, and they are not the same thing.** `λ*_{B=1}=28.5 tok/s` is the boundary of the batch≈1 regime,
   `λ*=2016 tok/s` is the boundary of the B=256 regime — **λ\* depends on batch, so any citation must say which regime** (the two differ by 71×).
   The measured points use each point's own Δe, which crosses 50% at **λ≈34** (on the figure's x-axis, i.e. the λ_target convention;
   `PAPER.md` Table 7.1 switches to λ_real, writing the same batch of points as 2.9 → 6301): that is 1.2× away from `λ*_{B=1}`,
   so the figure does not say that the scattered points cross 50% at the 28.5 position.
2. **The green circles and the blue line do not coincide at low load — that is a convention difference, not a model error.** The green circles use each point's own Δe
   (at low load the server naturally only batches to batch≈1, which inflates Δe by two orders of magnitude), while the blue line fixes Δe at the canonical
   Δe(B=256). **The two answer different questions and cannot be compared against each other.**
3. **There is only one red square, because it is not a policy curve** — it is a single σ back-solved from the closed-loop
   contrast between the two strategies "carbon-blind vs carbon-aware"; the two strategies are indistinguishable on this term, so two points cannot be drawn.


---

## 0. What I did

| # | What I did | Key conclusion | Code / artifact |
|---|---|---|---|
| 1 | **Unify the lever convention on Δe** (incremental energy `(P_act−P_idle)/throughput`), so the 4 knobs are adjudicated on one table | Only batch is a first-order lever (70.6×); the rest are ≤1.13×. **Significance**: common optimizations such as changing dtype or tuning the prompt are void in the σ dimension; and the only lever, batch, is a **throughput** lever, not a time-selection lever | `remote/lever_audit_batch.py`, `eval/lever_summary.py` |
| 2 | **Split "carbon saving" into headroom × σ**, and measure σ — turning a field claim into a hardware parameter | At λ=4, σ = **0.198%**; only above λ* does it return to 50%+ | `eval/shiftability.py`, `eval/sigma.py` |
| 3 | **Measure the σ(λ) phase diagram**: λ from 4 up to the throughput ceiling of 6651 tok/s, 8 load points | σ rises from 9.7% to **76.7%** (two orders of magnitude, all of them measured points) | `remote/sweep_load_regime.py` → `figures/fig3_sigma_curve.png` |
| 4 | **Run a closed-loop service for 24 simulated hours**: real processes, real power meter, 240× time compression | The duty cycle ×3, per-token energy moves only **0.2%** | `remote/serve_closed_loop.py`, `eval/long_horizon_check.py` |
| 5 | **Measure the two capacity levers that actually raise σ** | Co-residency K=4 gives **73.5%** per tenant; process-exit gating gives **33.7%** (**both are capacity decisions, not control decisions**) | `eval/consolidation.py`, `remote/measure_context_residual.py` |
| 6 | **Build the convention layer and the regression guards**: every number has exactly one source, and any drift turns red | 28 test modules **all pass**; CI does not allow any test to skip silently (missing credentials must fail, not skip) | `eval/canonical.py`, `tests/`, `.github/workflows/verify.yml` |
| 7 | **Retract and correct my own earlier headline** (CASB +3.08% → **−0.63%**), keeping the correction process as method | Three convention errors → one reusable acceptance checklist | `PAPER.md` §6, [`LEVER_AUDIT.md`](LEVER_AUDIT.md) |

**Measured/probe overview** (all run on real hardware, artifacts in `data/results/`, 67 in total):

| Experiment | What was measured | Conclusion | **Meaning for the main conclusion** |
|---|---|---|---|
| **E1** σ(λ) phase diagram | λ = 4 → 6651 tok/s, 8 load points (Poisson arrivals) | σ **9.7% → 76.7%**; the two-term model is accurate to ≤0.7% for λ≳64 | Shows σ rises with load: **above λ\* the carbon signal becomes first-order again**; the λ=4 conclusion is a property of the low-load regime, not a general one |
| **E4** repeatability | n=5, 2 sessions | batch spread 75.1× [72.8, 77.4]; gating 32.9% [30.7, 35.1], the interval contains 33.7% | Shows the three headline numbers **are not the luck of a single run** — it replaces "precision claims" with intervals |
| Deadline sweep | deadline 0.5 h → 6 h | wake-up carbon intensity improves by **24.0%**, total carbon moves only **0.16%** | **Live-loop evidence for the main conclusion**: the choice is real, but it cannot be cashed in |
| Co-residency | K = 1 / 2 / 4 models on the same card | **73.5%** idle per tenant, throughput unchanged, GPU memory strictly linear | Shows that **raising σ is a capacity matter** — and it needs no carbon signal at all |
| Cold-start breakdown | 11.55 s timed segment by segment | **only 2.2% is directly GPU-related** | Explains why gating is cheap — the wake-up cost is basically not on the GPU |
| Closed-loop service | 24 simulated hours / 345,600 tokens | matches the model to **0.03%** | Shows the model **is not a paper derivation** — it accounts correctly for a real run |
| **P1–P5** methodological probes | floor recovery 50 s, sampling rate 10–500 ms differs by 0.66%, card-temperature bias +0.65%/+9.56%, the floor does come back | all written into the measurement protocol | Shows **the measurement itself is reliable**, and gives the physical resolution floor at low λ |

**Engineering scale**: `remote/` 24 scripts / 9,526 lines (the A800 real-machine harness) · `eval/` 35 scripts / 7,262 lines
(the convention layer and plotting) · `scripts/` 30 scripts / 3,114 lines (collection and the remote channel) · `tests/` 28 modules
(assertion counts above, reconciled by guards) · `casb/` 18 modules / 1,441 lines (core library) · `data/results/` 67 measured artifacts.

**Author and division of labour**: a single-person project. `git shortlog -sn` has exactly one line (every commit in this repository comes from the same author);
all real-machine experiments, the measurement protocol, the convention layer and the test guards were done by the author.
The raw measurement logs, the environment fingerprint and every artifact are in the repository (`casb-real/`, `data/`).

---

## 1. Main result: choice × shiftable share

**Conclusion: at λ=4 tok/s, 99.8% of the energy consumption has nothing to do with "when it runs."**

System carbon is dominated by the **idle baseline**, and that is not set by any knob:

$$E/N = P_{idle}/\lambda + \Delta e(B)$$

The first term is decided only by the arrival rate λ. The critical arrival rate is `λ* = P_idle/Δe(B)`:

| B | λ* (tok/s) |
|---|---|
| 1 | **28.5** |
| 256 | **2016.4** |

At λ=4 tok/s and B=256, Δe = 0.0342 J/token, while the idle term P_idle/λ = **17.245 J/token** —
**Δe is only 0.198% of total energy consumption**. The remaining 99.8% is paid at the ambient carbon intensity whenever it runs.

So the decision "when to run" can move only that 0.198%. **This is the arithmetic origin of the whole conclusion** (derivation in `PAPER.md` §3).

> **This is not to say that carbon-aware scheduling should not be done**, but that at λ=4, a **real operating point**, its payoff ceiling is locked by σ
> — even with perfect forecasting, scheduling and cross-region routing, you can only collect part of that 0.198%.
> For this to become meaningful again, the only way is to **first raise σ**, and that is exactly the question that §5's phase diagram and §4's two levers answer.

## 2. Only batch is a first-order lever

**Conclusion: outside batch there is no first-order lever; and batch is a throughput lever, not a power lever.**

Putting every knob on the same convention (`Δe = (P_act − P_idle)/throughput`, baseline = **serving-state** idle 68.98 W):

| Knob | Dynamic range |
|---|---|
| **batch 1 → 256** | **70.6×** |
| prompt length 28 → 1259 characters | 1.13× |
| dtype (bf16 vs fp16) | 1.10× (**fp16 is worse**) |
| generation length 32 → 512 tokens | 1.03× |

Power +56.3%, yet Δe falls 70.6× — so the phrase "saves power" is misleading here.
Precision in particular deserves emphasis: **bf16 beats fp16 at every batch size**; there is no "switch to fp16 to save power."
Re-running the same sweep on a second physical A800 reproduces the spread (70.6× vs 69.3×), the ranking and the direction.

> ⚠️ This table holds only for a **static-batch** service model; this repository has **not measured** fp8/int8 or KV quantization at all (that is E3's topic).

## 3. Time-shifting is real, but it cannot be cashed in (live-loop measurement)

**Conclusion: the duty cycle rises nearly 3×, yet per-token energy moves only 0.2%.**

A closed-loop service for 24 simulated hours, 240× compression, with really running processes; only the deadline is changed, forcing the duty cycle to vary
(the `J/token\*` starred column = a comparable convention **after rescaling to the same token target**; footnote below the table):

| Configuration | Completion | Windows | Duty cycle | ON duration | J/token | **J/token\*** |
|---|---|---|---|---|---|---|
| all patient (D=6h) | 100.0% | 8 | 27.5% | 127.6 s | 11.455 | 11.455 |
| all urgent (D=0.5h) | 98.8% | 31 | 78.0% | 370.8 s | 11.610 | **11.473** |
| 30% urgent | 98.8% | 32 | 79.1% | 413.0 s | 11.623 | **11.481** |
| 50% urgent | 98.9% | 32 | 80.0% | 408.8 s | 11.606 | **11.477** |

The mechanism is arithmetic: the standby term is `P_floor × (H − ON)`; with H = 86 400 s, moving ON by 285 s shifts only
13 kJ of standby, and the measured total energy over the horizon differs by just **8.9 kJ = 0.22%**.

> ⚠️ **Read two caveats before the table below**: **D=0.5h only completes 88.3%**, so part of its selection advantage
> is **work that was not done**; and the 101.0 that carbon-aware selection lands on is essentially the **horizon mean 102.4** — what it fixes is the carbon-blind arm's
> positional problem of "choosing above the mean", **not** a claim to beat the ambient mean.

Switching to a second window (offset 746 h / 6 h) and sweeping the deadline, both ends were measured on the corrected carbon convention:

| Configuration | D | Windows | Completion | Total energy (J) | J/target tok\* | gCO₂/1Mtok\* | Wake-up carbon |
|---|---|---|---|---|---|---|---|
| Carbon-blind | 6h | 4 | 100.0% | 989 869 | 11.4568 | 326.50 | 125.3 |
| Carbon-aware | 0.5h | 8 | 88.3% | 991 215 | 11.4724 | 326.78 | **101.0** |
| Carbon-aware | 6h | 3 | 100.0% | 990 042 | 11.4588 | 326.32 | 124.5 |

- The choice (carbon intensity at wake-up time) **improves by 24.0%** (101.0 vs 125.3),
- but after rescaling to the same token target **total energy moves only 0.14% and total carbon only 0.16%**.

> The `\*` columns' convention: **standby is charged over the entire horizon, so only the normalized columns are comparable.**
> "J/token" = total ÷ tokens **actually served**, so putting arms with different completion side by side is unfair;
> "J/target tok\*" = total ÷ the **common 86 400-token target**, which is the one same ruler.

## 4. What moves is capacity: two measured levers

**Conclusion: everything that raises σ is a capacity decision, and one of the two needs no carbon signal at all.**

**(a) Co-residency — the idle baseline is per card, not per model:**

| K | P_idle | Idle per tenant | Saving per tenant (J/token convention) |
|---|---|---|---|
| 1 | 66.79 W | 66.79 W | — |
| 2 | 67.42 W | 33.71 W | 49.4% |
| 4 | **70.36 W** | **17.59 W** | **73.5%** |

From K=1 to K=4, idle power rises only **5.3%**, while **GPU memory grows strictly linearly** (14 953 → 58 813 MiB).
But **co-residency does not raise throughput** (at B=64 the aggregate throughput across the three K values varies by only 1.8%): the gain is **not in throughput, it is in idle amortization**.
Reading it as "co-residency loses 50%" is an artifact created by dividing aggregate throughput by K.

**The cost side of that gain (measured, `remote/measure_coresidency_p99.py`).** An energy benefit with no
stated latency cost would be the same "benefit only" claim this repository criticises elsewhere, so
K=1 vs K=2 was measured with two independent worker processes on one card, same per-instance request
rate, same prompt and generation length:

| K | p50 | p95 | **p99** | Power | **J/token** |
|---|---|---|---|---|---|
| 1 | 1.284 s | 1.309 s | **1.667 s** | 186.3 W | **3.90390** |
| 2 | 2.184 s | 2.197 s | **2.540 s** | 219.7 W | **3.84807** |
| change | **+70.1%** | +67.8% | **+52.4%** | — | **−1.43%** |

Aggregate throughput does rise (47.7 → 57.1 tok/s, **+19.7%**), but **each tenant's tail latency
degrades 52% to save 1.4% of energy per token.** So co-residency pays for the *idle baseline* — which
is per card, not per model — and therefore pays off when tenants are bursty and their active phases
interleave. **When tenants are concurrently active, you pay 52% of p99 for 1.4%.** Tenant overlap is
the parameter to ask about before consolidating.

**(b) Process-exit gating — the only way back to the floor:**

| Stage | Median power |
|---|---|
| No CUDA context | 45.09 W |
| Context created only | 65.62 W |
| Model in GPU memory | 66.35 W |
| `.to('cpu') + empty_cache()` | 66.07 W |
| **After process exit** | **45.67 W** |

**Those ~21 W cannot be reclaimed inside the process** — so the design "gracefully sleep a resident process" is **falsified** by measurement
(it is only a faster always-on, not a sleep). σ can only be raised by **not holding a process**.

Gating lowers serving-state idle from 68.98 W to 45.67 W (removing **33.8%**). Three independent paths give the same per-token energy:

| Convention | J/token |
|---|---|
| Model `P_floor/λ + Δe(B=256)`, λ=4 | **11.4517** |
| σ analysis (`eval/shiftability.py`) | 11.4552 |
| **Closed-loop measurement** (24 h / 8 windows / 345 600 tokens) | **11.4548** |

**Consistent to 0.03%**, while always-on at the same load is 17.2792 J/token — **a gating value of 33.7%**.
In the 11.55 s cold-start breakdown **only 2.2% is directly GPU-related** (weight loading 46.3%,
`import transformers` 23.2%, `import torch` 13.7%, CUDA context 0.26 s); that is why wake-up is cheap.

> ⚠️ **This 33.7% is a GPU-scope number, and it is an upper bound on the node-level saving.** The power meter reads the accelerator card,
> whereas a "default off" service must keep a host running to queue processes.
>
> **Now measured (E2, 60 windows = 30 always-on + 30 gated, 10 Hz sampling, randomized order)**:
>
> | Convention | Always-on | Gated | Saving |
> |---|---|---|---|
> | GPU level | 62.00 W | 42.76 W | **31.0%** |
> | Host (RAPL package ×2) | 280.46 W | 279.87 W | **−0.2%** |
> | Node level (GPU + CPU package) | 341.88 W | 322.34 W | **5.7%** |
>
> **The host does not drop a single watt while gated** (Δ = +0.6 W, the criterion "did it come down" = **False**); the GPU is only
> **18.1%** of node idle. The node-level 5.7% is an **upper bound** (`node_estimate_complete = false`; PSU losses, DRAM,
> disk, NIC and fans are missing — adding them can only make it smaller). ⇒ By this repository's own Amdahl gate (<10% ⇒ don't do it),
> **the node-level capacity side falls in the "don't do it" region**, pending a re-judgement once those five items are complete.
> Artifact: `remote/measure_node_power.py` → `node_power_a800.json`, analysis `eval/node_power_report.py`.
>
> One negative result along the way: putting the weights on `/dev/shm` is **slower** (13.70 s vs 11.55 s) — NVMe is already fast enough.

## 5. The σ(λ) phase diagram: above λ*, the carbon signal matters again

**Conclusion: the same "carbon-aware" proposition is an illusion at λ=4 and true above λ=2000.**

| λ (tok/s) | Idle term (J/tok) | **Optimizable share σ** |
|---|---|---|
| 4 (every live-loop experiment in this repository) | 17.245 | **0.198%** |
| 2016.4 (= λ*, B=256) | 0.0342 | **50%** |
| 6651 (measured throughput ceiling) | 0.0104 | **76.7%** |

**Above λ*, carbon-aware serving becomes a scheduling problem again** — batch, duty cycle and time selection all return to first order.
And λ* is exactly reachable with the lever from §4(a): **put more tenants' traffic onto one card**.

> **This is the only place in the whole document where "one lever solves two things at once"**: co-residency both dilutes the idle baseline (raising σ)
> and pushes λ past λ* (making the carbon signal first-order again). The two halves meet here, which is why it is the structural conclusion of the document
> and not just one more optimization trick.

⚠️ But this repository's **live-loop policy comparison** still sits only at λ=4 tok/s; a policy comparison at λ≈2016 is **honestly judged infeasible**
(a 1 h horizon has only 2 carbon-trace points, threshold = mean, no discriminative power). High λ has phase-diagram points only, **no live-loop comparison**.

## 6. The one boundary: the step that cannot be measured inside a container

**Conclusion: the field's claim that "carbon-aware scheduling works" rests on an assumption that cannot be measured inside a container.**

σ→1 requires standby to go to zero, and standby going to zero requires **releasing the instance** — that is a cloud control-plane action, **not measurable inside a container**.
The smallest standby reachable inside a container is the card's own floor of 45.67 W (σ = 0.39%).
So the paper writes it as a conditional (the 35% headroom only cashes in at σ=1); **writing it as a result would become our next error**.

---

## 7. How to run

```bash
pytest tests/ -q                   # convention guards, doc-number guards, review-blocker guards, artifact-contract guards,
                                   # figure-caption guards, file-encoding-integrity guards
python eval/canonical.py           # single source of truth: every number comes with its producing script and convention
python eval/lever_summary.py       # lever adjudication (only batch is first-order)
python eval/shiftability.py        # σ and "actual saving = headroom × σ"
python eval/sigma_curve.py         # E1 measured σ(λ) phase diagram → figures/fig3_sigma_curve.png
python eval/long_horizon_check.py  # live-loop measurement: duty cycle ×3, J/token moves only 0.2%
python eval/deadline_report.py     # deadline sweep (corrected convention)
python eval/uncertainty.py         # confidence intervals from the E4 repeat runs
python eval/consolidation.py       # the idle baseline is per card
python eval/plot_levers.py         # plotting → figures/fig{1,2}_*.png

# real-machine experiments and probes: this machine can run --dry-run (prints the plan, criteria and cost estimate without touching the GPU)
python remote/sweep_load_regime.py --dry-run                 # E1 σ(λ) phase diagram (run)
python remote/repeat_and_ci.py --dry-run                     # E4 repeatability and calibration (run)
python remote/probe_power_decay.py --dry-run                 # P1 how long the return to the floor takes (run: 50 s)
python remote/probe_sampling_rate.py --dry-run               # P2 sampling-rate sensitivity (run: 0.66%)
python remote/probe_gap_power.py --dry-run                   # P3 gap trace (run)
python remote/probe_gap_power.py --dry-run --mode thermal    # P4 cold/hot arms (run)
```

**Layout**

- `casb/`          core library: policy / bridging / grid signal / energy metering / guardrail
- `eval/`          offline analysis and plotting (every number is read live from `data/results/`, never hand-copied)
- `remote/`        the A800 real-machine measurement harness (load sweep / power states / wake-up / co-residency / closed-loop serving)
- `scripts/`       data collection / carbon-intensity download / remote execution and retrieval
- `figures/`       paper figures (fig1 lever adjudication, fig2 flexibility–carbon curve, fig3 σ(λ) phase diagram)
- `tests/`         regression tests and doc-number guards (any convention drift turns red immediately)

Real-machine steps are in [`RUN_ON_A800.md`](RUN_ON_A800.md), the data-source inventory in
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), the full paper in [`PAPER.md`](PAPER.md).

## 8. Honest boundaries

**Conclusion: the credibility of this work comes from its boundaries being written more clearly than its conclusions.**

- **Real**: carbon intensity (the full UK 2024 set, 17 537 points / 30 min), power (A800 `nvidia-smi` sampled at 100 ms),
  PPL/MMLU, the lever sweep, power states and wake-up cost, co-residency, closed-loop serving measurement.
- **GPU only**: every saving is **GPU scope**. **Host power is not on the books**, so the 33.7% for gating is an
  **upper bound** on the node-level saving (21% if the host idles at 40 W).
- **Single run**: each configuration was basically run once; the idle of the same logical state differs by 2–3 W between sessions
  (about 3–4% of the idle baseline). Therefore **energy differences below about 3% are not resolvable** —
  0.03% / 0.2% / 0.06 pp are all to be read as "consistency check between the model and a single run", not as measured differences
  (`PAPER.md` §4.5 has a point-by-point table).
- **Model simplifications (flagged)**: the service model is **static batch** (same prompt, same length), not continuous
  batching, so latency is **overestimated**; λ is an exogenous constant (single tenant, single instance); the duty cycle assumes requests can be buffered.
- **Modelled, not measured**: λ, batch-accumulation latency, the window-optimal c\*, the duty-cycle cost model, and σ for each configuration.
- **Not measured**: continuous batching; tail latency under co-residency; co-residency for K>4; **instance-level** standby and cold start;
  **host power**; grids other than the UK.

## 9. Beyond the boundary: three experiments not yet run

**Conclusion: I know what I do not know, and I know how to measure it.**

| Experiment | Code | Status / blocking reason (all of them specific) |
|---|---|---|
| **E2** node-level power | `remote/measure_node_power.py` / `eval/node_power_report.py` | 🟢 **Run (2026-09-18)**: RAPL is **readable** inside the A800 container (rung 3, two sockets) ⇒ the earlier blocker "no socket/BMC inside the container" is lifted. Artifact `node_power.json` |
| **E6** the cost side of co-residency (p99) | `remote/measure_coresidency_p99.py` | 🟢 **Run (2026-09-18)**: K=1 vs K=2 with independent subprocesses gives p99 **+52.4%**, p50 +70.1%, for **−1.43%** J/token. Both pre-registered predictions held; the trade is badly asymmetric — see §4 |
| **E7** Barnes-Hut vs exact N-body, in energy | `remote/measure_barnes_hut_energy.py` | 🟢 **Run (2026-09-18)**: at N=8192, θ=0.5 (rel err 0.28%) HMMP uses **0.374×** the energy of brute force; the saving grows with N (2048: 0.885× → 8192: 0.374×). **The physics-field recommendation survives** — see §11 |
| **E3** vLLM level | `remote/serve_vllm_levers.py` / `eval/vllm_lever_summary.py` | 🔴 **Run (2026-09-18) — VERDICT: BROKEN.** Under continuous batching **weight precision becomes a 2.50× lever** (static-batch §5.1 measured 1.10×), so the claim "only batch is first-order" must be rescoped to *the static-batch service model*. vLLM 0.9.2 needed `transformers==4.51.3` (the 5.17 name clash on `aimv2`). See §2 and PAPER §5.1 |
| **E5** DCIM power capping | `remote/probe_power_limit.py` | 🔴 Still blocked: `nvidia-smi -pl` returns `Insufficient Permissions` (also as root). **New fact: this machine caps at 300 W, min 150 W** |

**E6's two falsifiable predictions (written down before measuring)**:

> **P1 latency**: co-residency's p99 **must** get worse (contention for SM / memory bandwidth / L2). If it barely moves ⇒
> "packing multiple tenants onto one card" is close to free in latency terms ⇒ **strengthens** the paper's capacity-side conclusion.
> **P2 energy**: co-residency's GPU-scope J/token **must** improve (the idle baseline is amortized). If it does **not** improve ⇒
> "co-residency saves 73.5%" does not hold in the **concurrency** sense (as opposed to "turning off idle instances") ⇒ **weakens** the front-page lever,
> and must be written honestly into §5.4 and §8.
>
> **An experiment that measures only one side is not an experiment**, so E6 measures both directions.

Protocol, criteria and "how the paper is written if the result is negative" are in [`EXPERIMENTS.md`](EXPERIMENTS.md).
The ranking of the four cluster-side directions (geographic arbitrage, rack-level gating, DCIM power capping, large-scale time shifting) and their
**falsifiable predictions** are in [`DIRECTIONS.md`](DIRECTIONS.md) — in one sentence: **the cluster does not overturn σ,
the cluster only raises σ in a different way**.

---

## 10. Method and self-audit

This section is for reviewers, not for the front page.

**Where this repository came from (one retraction).** It started as CASB — a scheduler that switches between Full Attention and an approximate bridge
according to the carbon signal, claiming a carbon saving of **3.08%**. **That number is retracted**: the bridge power used an estimate that was never measured, the "power saving" was really a duty-cycle difference, and it was computed by power meter rather than per-token energy. After correction the sign flips
(CASB **−0.63%**, Always-Bridge **−9.76%**; every bridge policy is worse than Always-Full).
The full post-mortem is in `PAPER.md` §6 and [`LEVER_AUDIT.md`](LEVER_AUDIT.md).

**Accounting precision at low λ: the largest term is the hardest to reproduce.** At λ=4 the idle term accounts for **90%** (unbatched) to **99.8%** (B=256),
so the error on that term is the error of the whole ledger. **The real variable is how hot the card is** — the same λ=4 point run twice
(both arms sharing the same worker process and differing only in temperature, which makes it a controlled variable):
the cold arm (38 °C) settled its account with the session-start P_idle and was off by **+0.65%**, the hot arm (45 °C, immediately after 180 s @ 297 W of heavy load)
by **+9.56%**. The offset decomposes into **card temperature +4.83 W (66%) + heavy-load residual decay +2.46 W (34%)**.

⇒ **`E/N = P_idle/λ + Δe` holds algebraically, but its dominant term depends on the card's thermal history, and thermal history is not a constant.**
The resolution floor of **a few percentage points** at λ=4 is physical, not instrument noise. Read-out: `python eval/gap_power_report.py`.
**This strengthens rather than weakens the main conclusion**: even the denominator carries a few percent of uncertainty, while the
margin by which "the choice cannot be cashed in" holds is more than 100× — the conclusion is completely insensitive to denominator error.

**Convention discipline.** The idle of the same logical state has a session-specific measured value in four different artifacts (66.79 / 67.83 / 68.98 / 69.11 W),
so any percentage must state where its `P_idle` comes from. **The rule for citing σ, in one line, is**:

> **σ(B, P_idle, throughput)** — change any one of the three arguments and σ can differ by tens of times; **cross-configuration comparison is forbidden**.
> Reporting σ requires reporting the triplet with it, and the interface of `eval/sigma.py` **enforces** this (`tests/test_sigma_triplet.py` guards it).

**Every key turn is left behind in the commit history** (each step came with a guard, so it cannot silently regress):

| Turn | commit | Guard it left behind |
|---|---|---|
| Establish the single source of truth `eval/canonical.py` | `fb0ee04` | `tests/test_canonical.py` — recomputed and checked against the raw power logs |
| Retract the bridge headline, switch to the load-phase per-token-energy convention | `b78cbd8` | repository-wide guard on old-convention numbers (`e1cdc1c`) |
| Demote the README's old headline to a counter-example | `ca378f3` | `tests/test_docs_consistency.py` |
| Add "the host is not on the books; 33.7% is a node-level upper bound" | `a940816` | `tests/test_paper_boundaries.py` |
| Retract three wrong "corrections" — it was a bug in the new harness, not a problem with the old data | `ef8f0ac` | `--floor-decay-s 90` written into the default protocol |
| P5: the floor does come back (overturning my own worry) | `7b4507c` | `idle_window()` must record GPU memory and SM clock to prove itself |
| σ goes from arithmetic to a measured phase diagram | `79fe68a` | `tests/test_sigma_triplet.py` (enforces the triplet) |
| CI gate: a reverse control caught a **completely inert** guard | `9ff357d` | `.github/workflows/verify.yml` (no silent skips allowed) |

**This repository's self-audit is checking one specific thing**: **"a mechanism was added" and "the mechanism actually did something" are two different things**,
and the code, the config and the commit message all report the former. What it checks is its own three cases:

| Claim | Decisive number (re-runnable) |
|---|---|
| the bridge injected a tree-distance bias | the injection was blocked by `if attention_mask is not None`, and the sdpa path passes **`None` in 28/28 layers** (measured) ⇒ that branch was never entered |
| gating saves 33.7% | the RAPL domains **appear three times** under sysfs via three paths, so summing made the host 3× too high; the corrected node-level numbers are in §4 |
| sparsity buys savings | **quality and energy get worse on both axes at once** (see below) |

**The full anatomy of the "skip attention blocks" lever** (`PAPER.md` §6.4; wikitext-103, Qwen2.5-7B, 40 samples × 2048):

| Keep fraction | PPL | vs full | Power | **J/token** |
|---|---|---|---|---|
| 1.000 (full) | 6.8200 | — | 296.7 W | **0.0238** |
| 0.4925 | 7.1974 | **×1.055** | — | — |
| 0.469 | 7.7092 | **×1.130** | 298.9 W | **+24.8%** |
| 0.219 | 15.3668 | **×2.253** | — | — |

**The fidelity cost depends strongly on context length, and that reverses the verdict at 16 K.** The
causal mask caps the keep fraction at **0.5002** on any sequence, so the whole RETENTION axis is
0–50%. At ctx 2048 the curve is monotone and steep (0.4925→×1.055, 0.4827→×1.091, 0.4691→×1.130,
0.4515→×1.175, 0.4300→×1.233, 0.4046→×1.307), but **the same retention is much cheaper at 16 K**:

| keep fraction | PPL vs full @ ctx 2048 | PPL vs full @ **ctx 16384** |
|---|---|---|
| ~0.492 | ×1.055 | **×1.022** |
| ~0.469 | ×1.130 | **×1.046** ← crosses the ≤×1.05 bar |
| ~0.375 | ×1.408 | **×1.169** |

(16 K arms: full PPL 6.2211; w=14336/12288/8192 → 6.3608 / 6.5080 / 7.2705 over 4 × 16384 tokens,
6/6 assertions passed, every arm genuinely sparse.) The mechanism is straightforward: retaining 47%
at 16 K still keeps ≈7700 tokens, where at 2048 it keeps ≈960.

**So the honest verdict splits in two.** The quality bar (PPL ≤ ×1.05) **is met at ctx ≥ 16 K at
≈0.47 retention**; the energy bar (J/token ≤ full) is **not**, and the blocker is the
*implementation* rather than the algorithm — the shipped dense additive mask costs **+156.4%
J/token** at 16 K because it materialises `(1, 28, 16384, 16384)` bf16 ≈ 15 GB per call. The lever
is **not "algorithmically impossible"; it is "not shippable in `transformers` today"** — and
re-measuring the energy with a genuinely block-skipping kernel is the open experiment. An earlier
draft of this README generalised "no acceptable operating point" beyond ctx 2048; that
over-extrapolation is corrected here.

**Power does not drop at all** (prefill is compute-bound; the mask saves no power and only adds overhead) ⇒ **quality and energy get worse at the same time**,
so it is not even a saving in sign. This is the counter-example to "only batch is a first-order lever" (§2).

**And where it should in theory win, it loses the worst.** The Amdahl gate says attention sparsity can only pay off when the share is large;
at ctx 16384 the share is **40.65%** (the measured maximum). Re-measured there:

| arm | tok/s | Power | **J/token** | vs full |
|---|---|---|---|---|
| full | 11182.8 | 294.0 W | **0.0263** | — |
| keep 0.469 | 4166.5 | 280.8 W | 0.0674 | **+156.4%** |
| keep 0.375 | 4143.2 | 284.2 W | 0.0686 | **+160.9%** |

**Throughput collapses by 63%, power drops only 4.5% ⇒ per-token energy +156%.** The mechanism is the mask itself: at 16k that additive mask is
`(1,28,16384,16384)` bf16 ≈ **15 GB per call**, and the GPU is moving the mask rather than doing matmuls.
**This is the sharpest way to state this document's conclusion: on the most favourable configuration we could construct, the compute-side carbon lever is 2.5× more expensive than doing nothing.**

**How this operator acceptance procedure came about (each item corresponds to a reproducible pitfall):**

1. **The evaluation corpus must be longer than the operator's threshold.** Otherwise the mask falls back to full connectivity on short sequences,
   **turning the treatment group into the control group**, and the symptom is not an error but **suspicious agreement**: PPL 13.4546 vs full 13.4550.
2. **Report E/N, not absolute power.** Low power ≠ saved energy: power −10.9% corresponds to **2.2% more energy per token**
   (old convention, superseded; the canonical load-phase values in this repository are full 189.36 W / bridge 181.18 W).
3. **Assert the shape contract.** When the operator returns `(B,H,N,D)` while the contract requires `(B,N,H,D)`, the caller's `reshape(B,N,-1)`
   **does not raise, because the element count happens to match**, and the token axis and the head axis are silently swapped.
   **Localization technique**: construct a configuration whose mask is **bit-for-bit equivalent to full causal**, and assert that it must reproduce the baseline —
   before the fix cos = −0.0405, after the fix **0.999924**. **When a provably neutral treatment does not reproduce the baseline, the fault is in the pipeline, not in the physics.**

**From this, four executable checks were fixed in place** (all of them landed in code and artifacts): the operator must **prove it took effect**
(`kept_frac < 1` + call count > 0, written into the artifact); the evaluation corpus must **exceed the operator's threshold**;
whenever a **provably neutral configuration** can be used as a control group, use it; **never report absolute power for a lever that changes throughput**.

**A fifth (added 2026-09-18): for a result that deviates clearly, run it several times before concluding.** A single deviation from expectation is not evidence
unless it exceeds the session resolution floor (a few percentage points at low λ). This applies especially to this repository — **the numbers here were all really measured**;
what gets fixed is **the accounting and the reporting**, not "whether it was measured". The 16k result in §6.4 is the example:
it deviates from expectation by **+156%**, so citing it requires a re-run, reported together with the **run-to-run dispersion**.

> **A distinction that must not be blurred.** "Measured but mis-accounted" and "that path never produced information at all" look alike in a table,
> but they are not the same thing: in the former the logs exist, the numbers are real, and the error is in the inference — **it can be corrected by re-running and re-deriving**;
> the latter cannot be saved by re-accounting, because underneath there never was a measurement. **The former is a lapse of discipline; the latter is a dead end.**
> This repository's history belongs to the former — the numbers here were all really measured, and what got fixed is the accounting and the reporting.

**The field's frontier hit the same boundary from the other side.** The 2025 sparse-attention line (NSA / MoBA / InfLLM-V2)
shares one decision: sparsity **must be trainable, present from pre-training**, rather than welded onto a pre-trained model at inference time —
which is exactly the conclusion our measurements forced out from the opposite direction. And their shipping choices directly reproduce our quantity boundary:
**InfLLM-V2's factory `config.json` says `dense_len = 8192` (below that length it runs dense)**,
while our measured crossover is at ctx 4096 (0.97× / 0.85×); **MoBA explicitly says "prefill only, switch back to full attention during generation"**,
which is exactly the `Nq==1 → full causal` degeneration we measured in decode.
**So this lever is not unsolved — it was moved into pre-training and solved there; and where it is not solved, production configurations
turn it off exactly where our gate predicts.**

**The same discipline runs across four operator libraries.** What is in this repository is not a
one-off: the same form of measurement — every number carries an artifact, every boundary is stated,
every self-overturned conclusion is kept — is applied to the author's four operator libraries, and
**each library documents its own measured boundaries**, including where its design intent did not
hold:

| Library | What its own measurement documents record |
|---|---|
| **CASB** (this repo) | the retracted 3.08% headline; the σ(λ) phase diagram; both capacity levers; and the five pre-flight checks in §10 |
| **GEV-SASA** | `MEASUREMENTS.md`, `MEASUREMENTS_CROSSARCH.md`, `MEASUREMENTS_TRANSITION.md`, `PROVENANCE.md`, `FORMULA_AUDIT.md` |
| **HCG** | six engineering findings, including that its linear branch was numerically dead before 2026-09, that its FLOP reduction does not yet translate into wall-clock speedup, and that its routing probe currently measures noise |
| **long_output_inference** | A800 calibration (decode 21.18 ms, prefill(2048) 186.0 ms, chunk coefficient 0.0997 ms/token) plus a CI drift guard that **fails the build** if the documented numbers stop matching what the code produces |

**What that is evidence of:** the method **transfers across codebases** — it is not an artefact of
one repository. The shared property is not "no defects"; it is that **every measurement carries its
artifact, every boundary is written down, and every conclusion the author had to overturn is still
on the record.**

---

## 11. Sparsification in three fields: a comparison table

This section answers a cross-project question: **can sparsification save anything, and what does that depend on?** The answer is not "it depends on the algorithm"
but on **the nature of the field** plus one measurable gate. Every "measured value" carries its artifact; cells without an artifact say "not measured".

**First, the most important distinction (revised 2026-09-18): there are two levers here, with different scopes.**

| | Operator side (compute less) | Capacity side (make the machine absent) |
|---|---|---|
| What it saves | the FLOPs and energy of each token/frame | machine time occupied by a whole tenant/process |
| What it depends on | **the nature of the field** (a provable approximation / a measurable saturation) | **a scheduling decision, independent of the field** |
| Physical field / signal field | ✅ | ✅ |
| Semantic field (LLM) | ❌ **measured negative across the board** (table below) | ✅ **73.5% / 33.7%, the largest item in this repository** |
| Does it need a new kernel? | Yes | **No** |

"Carbon saving can only be done in multimodal" **holds — but only for the operator side**; the capacity side is independent of the field, requires no operator,
and only requires the machine to actually be idle. And the reason multimodal is the only battlefield on the operator side is a **mechanism**, not a coincidence:
image/video tokens push prefill past 16k, and the attention share then crosses the 30% line of the Amdahl gate
(measured at batch=1: from 27.33% at ctx 4096 to **40.65%** at 16384), while a text LLM on the same hardware never reaches that line.

| Dimension | Physical field (cosmology / HMMP) | Semantic field (LLM) | Signal field (diffusion / video / brain) |
|---|---|---|---|
| Basic unit | particle / mass | token | patch / frame / ROI |
| Interaction | gravity, long-range but decaying as `1/r²` | attention, **long-range and distance-independent** | local correlation, less relevant the farther away |
| Where the redundancy is | the far field can be approximated by a multipole expansion | semantic redundancy (low-order statistics cannot capture it) | signal redundancy (variance / difference energy can capture it) |
| **Basis for sparsifiability** | **the physical approximation has an error bound** (provable) | **no error bound**; a clean measurement now exists: after fixing a causal mask leak, static windowing is a **coverage** pattern, not a renormalisation failure — 20/100 at prefix64 and 100/100 once the task keys are pinned (GEV-SASA, `papers/coverage-law`); the earlier 0/100 was an artifact | signal saturation (measured), no error bound; and **the structure really exists and is being thrown away** — the sibling repository TAG ran 360 inferences on Qwen2.5-VL-7B: after shuffling the frame order, `p_true = 0.000` vs `p_presentation = 1.000`, and the model transcribes the frames in the given order |
| Cost of sparsification | bounded: **full operator vs brute-force exact N-body, global relative error 0.001996, cos 0.999998** (N=2000, θ=0.5); zero violations over 16.7M particles | **power −12.3%, throughput −32.6% ⇒ E/N +21~31%**; real block sparsity at 16k is only **2.14×**, and **a net loss at 4k and below** (0.97× / 0.85×) | end-to-end **not measured** |
| The operator to use | Barnes-Hut multipole expansion, exact near field + truncated far field | four-operator minimization / KV cache / quantization / **capacity (co-residency, gating)** | CGA concentration gate, DAC temporal saturation gate, block-banded sparsity, QUBO frame selection |
| **The operator not to use** | signal-level sparsification | **signal-level sparsification**: window=16 throws away **59.2%** of attention mass; within-window V cosine **0.217** (not redundant); **materializing the mask into a dense additive mask** (turns off the fused backend, measured **27–38.7× slower**) | Barnes-Hut |
| Main measurement | relative error / bound looseness | **E/N + throughput + fidelity** | skip rate + quality + **end-to-end throughput** |
| Criterion | zero violations | **CI excludes 0**, both contexts in the same direction | skip rate / quality / throughput **all reported together** |

> **Companion measurement (2026-11-14).** The semantic-field row now cites a clean version of the
> windowing experiment. GEV-SASA fixed a causal leak in its mask builder (the prefix branch omitted
> `& (j <= i)`), re-ran retrieval on Qwen2.5-7B / Llama-3.1-8B / Mistral-7B, and found a **coverage
> law**: a static window succeeds iff the task-critical token is inside it (20/100 at prefix64;
> 100/100 after pinning the ~7 needle tokens). The 0/100 result was an artifact. The same case is
> the cross-domain "surviving negative" in GEV-SASA's
> `papers/manufactured-negative-results/PAPER.md`, alongside this CASB retraction.

**Turning "what to measure" into numbers** (all with artifacts):

| Conclusion | Value | Read-out |
|---|---|---|
| **End-to-end attention share** (the Amdahl gate's input) | b1: 25.14 / 27.33 / **40.65%** (ctx 1024/4096/16384); b8: 19.05 / 23.24 / **39.05%** | `remote/probe_attention_share.py` |
| How much of a **batch=1 decode step** LLM attention takes | **~6%** (1.3 ms / 22 ms) | `remote/probe_bridge_overhead.py` |
| Implementation overhead of the same sparsification | `block_sparse_attention` **10.3×** naive attention / layer | same |
| The bridge's per-token energy (n=5, two contexts) | **+21.4% / +31.4%**, CI excludes 0 | `remote/measure_bridge_vs_full.py` |
| **Current "sparse" path vs bare dense SDPA** | **27× slower** at 4k, **38.7× slower** at 16k — a dense additive mask, **not a single FLOP saved** | `remote/proto_prefill_blocksparse.py` |
| **True block sparsity (FlexAttention)** | **2.14×** at 16k (end-to-end projection −21.7%); **net loss at 4k** (0.97× / 0.85×) | same |
| The shortcut "don't materialize the causal mask" | **falsified**: the default sdpa path **does not materialize it anyway** (`mask_none_frac = 1.0`), the gain is recorded as **1.00×** | `remote/measure_l1_mask_free.py` |
| Is the **seam** of the DSA sparse path clean? | control group (window ≥ Nk) `max\|Δ\| = 0.0000e+00` — **bit-for-bit identical, no seam problem** | `remote/probe_dsa_interface_live.py` |
| Why the **fidelity** of the DSA sparse path collapses | `cos ≈ −0.02` **and independent of window** (identical at 1024/512/256) ⇒ a mask-construction bug dominates: of 2048 rows, **1364 rows** are opened up entirely to full causal | same + local mask dissection |
| Trigger rate of the CGA gate on real LLM attention | **17.4%** of rows cross 0.85 | `remote/probe_attention_geometry.py` |
| Precondition of the CGA substitute `out = V.mean()` | within-window V cosine **0.217** ⇒ the precondition does not hold | same |
| Mass thrown away by SASA `window=16` | **59.2%** | same |
| **True quality cost of DSA sparsity** (wikitext-103, Qwen2.5-7B, 40 samples × 2048 tokens, each verified truly sparse) | keep 47% → PPL **×1.130**; 38% → **×1.408**; 31% → **×1.707**; 22% → **×2.253** (full PPL 6.8200) | `remote/measure_dsa_ppl.py` |
| **Energy cost of DSA sparsity** (wikitext-103, Qwen2.5-7B, 40×2048 prefill, **E/N only**) | keep 47% → **+23.3% J/token** (12480.0 → 10081.0 tok/s, power only 296.5 → 295.4 W); keep 38% → **+26.0%** | `remote/measure_dsa_energy.py` |
| The earlier conclusion that the same operator was "quality-lossless" | **old convention, superseded**: the evaluation corpus was only 14–256 tokens, and `Nk <= window` made the mask **fall back to full connectivity**; "PPL 13.4546 vs full 13.4550, difference 0.0004" is exactly the fingerprint of "what was computed is full", not evidence of no loss | same (guards `really_sparse` + `kept_frac<1`) |
| The same operator's earlier "saves power −10.9%" conclusion | **old convention, superseded**: that was absolute power, not per-token energy. 178.1 W ÷ 49.9 tok/s = **3.569 J/token** vs 158.7 W ÷ 43.5 tok/s = **3.648 J/token** ⇒ **2.2% more energy per token** (the canonical load-phase values in this repository are full 189.36 W / bridge 181.18 W, see §6). For the conclusion after switching to measured E/N, see the previous row | same + the E/N convention in §6 of this document |
| **Double defeat, settled** | text attention window sparsity: keep 47% ⇒ **+13.0% PPL and +23.3% J/token**; keep 22% ⇒ **+125% PPL**. **Quality and energy get worse simultaneously**; there is no acceptable sweet spot | the two rows above + the Amdahl gate (16k ceiling −21.7%, net loss below 4k) |

**Cross-repository independent corroboration (sibling repository `long_output_inference`, also measured on an A800, aligned 2026-09-18)**

| Conclusion | Value | Relation to this document |
|---|---|---|
| Decode-step latency is **almost flat** in context length | 21.18 ms (2K) vs 21.20 ms (8K) — "16 GiB of weights dominate the memory traffic, 1 GiB of KV is noise" | **independently reproduces** this document's "decode is weight-bandwidth-bound" (this document's convention: 14 GB/step vs KV 117 MB/step) |
| What KV optimization buys | **concurrency and capacity, not per-step latency** | consistent with this document's conclusion on quantization (GPU memory 14.19→5.18 G, cold start only −1%) |
| Share of prefill in end-to-end for long-output workloads | **0.1%** (2048-in / 8192-out; decode is 99.9%) | ⇒ attention sparsification has **no room at all** in that workload (the Amdahl gate wants >30%) |
| The measures that actually win, and their gains | scheduling (short-request P99 **−51.2%**), prefill/decode disaggregation (total decode time **−42.9%**, P99 **−55.7%**) | ⇒ the semantic field's gains come from the **capacity/scheduling side**, not the operator side |
| eager vs SDPA attention implementation overhead | **3.09×** (batch 8, ctx 4096, 71.22 ms) | shows that "using a fused kernel" really is worth money — but **the default path already uses one** (see the falsification in the L1 row above) |

> **Discipline for citing sibling-repository numbers.** This table **no longer cites** the DSA-HMMP `TRITON_RESULTS.md`
> "kernel 12.89× → end-to-end 1.04×" — that repository's main README §6.9 explicitly retires that family of numbers
> ("must not be cited as a performance result", because on a real fp16 DiT their own sparse kernel is
> **1.82× slower than FlashAttention**, and the 2.56× on fp32 is a **weak-baseline artifact**).
> It cites their **current** convention instead: under an equal-FLOPs budget, **skipping whole heads loses 10–50× less fidelity than sparse bands do**.
> Lesson: **before citing an external number you must check the other side's current README, not just its docs/.**

> **A methodological conclusion (more important than any number above).** The DSA sparsity line stepped into three pits in a row,
> all with **the same shape: the number looks entirely legitimate, but it measures something else** —
> ① the evaluation corpus was too short ⇒ `Nk <= window` fell back to full connectivity ⇒ "PPL lossless";
> ② absolute power masquerading as per-token energy ⇒ "saves 10.9%" (actually **+2.2% J/token**);
> ③ the operator missed one `transpose(1, 2)` ⇒ the token axis and the head axis were silently swapped ⇒ cos ≈ 0, read as
> "sparsity destroys fidelity" (the measured true root cause; the mask itself is bit-for-bit correct).
> **Therefore every new sparsity/quantization conclusion in this repository must first pass the "idling guard"**: `kept_frac < 1`,
> `get_call_count() > 0`, and printing `sparsely_verified` in the log. Any sparsity conclusion without a guard is void.

> **The Amdahl gate (an executable criterion, `remote/probe_attention_share.py`)**: the end-to-end share of the part being sparsified
> **< 10% ⇒ don't do it**; 10–30% ⇒ only an implementation with zero accounting overhead can possibly be net positive; > 30% is where it deserves to be a first-class measure.
> Corollary: **doing attention sparsification on batch=1 decode cannot win mathematically** (share 6%, and KV is only 0.8% of the bytes
> while weights are 99%); **the battlefield is prefill / long context**. The investment order, ranked by share, is
> **capacity side (73.5% / 33.7%) > weight side (quantization / speculative decoding) > long-context attention**.

**In one sentence**: what can be saved is never the act of "sparsifying", but **doing one whole computational unit less**;
and in measurement, what eats the gains is almost always **implementation overhead**, not the algorithm.

**A second sentence (added 2026-09-18)**: **carbon saving on the operator side is a question about the nature of the field; carbon saving on the capacity side is not.**
The former measures negative across the board in the semantic field (the share is blocked by the Amdahl gate, fidelity collapses outright under windowing),
so it only has a foothold in physical and signal fields (multimodal / long prefill);
the latter needs no operator and no carbon signal, and only requires the machine to actually be idle — and it is the largest item in this repository.

---

**Closing line**: choice only multiplies the shiftable share; the bottleneck is the share, not the policy.
The way to raise σ is always "make the machine really absent" — in time that is called gating, in space it is called "route to a fleet that is already awake".

**And "make the machine really absent" is a capacity decision, not a control decision — which is exactly where this document disagrees with the field's consensus**:
the field is optimizing "when to run" (control); measurement says that can move only 0.198%; what can be moved is "whether the machine is there" (capacity).
