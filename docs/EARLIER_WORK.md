# Voyager: earlier work

This page holds earlier work that was on the front page until January 1, 2027. The findings are word for
word as they were there. The current work is the simulated worm,
[`worm302/`](../worm302). The fruit fly results here come from computer experiments on a
published wiring map, compared with published measurements.

## What it covered

1. **Fly connectome reconstruction.** Reproduce a published whole-brain *Drosophila* connectome
   simulation (the Shiu et al. leaky-integrate-and-fire model, 127,400 neurons / 14.69 M edges)
   and characterize what structure does and does not determine about dynamics.
2. **Biologically-grounded plasticity (a unified local rule).** On the **real** mushroom-body
   wiring, let the circuit change its own synapses via a local, dopamine-gated, three-factor rule
   — no global backpropagation — and test it against published fly-plasticity measurements.

> **What this release is, in one line.** A **reproducible, agent-native neuroscience research
> platform**: an agent (or a person) can clone the repo, read one entry-point doc, discover the
> tooling, retrieve an evidence-backed claim, and reproduce a small experiment end-to-end. The
> reviewed scientific findings in this repo — the scoped positive results, the **preserved
> negatives**, the SynPhys and reconstruction-gap work — are included as **evidence of the
> platform's rigor**, not as headline discoveries. In particular the R2 individual-specificity
> result is a *scoped, independently-reviewed within-dataset* finding; its attempted cross-dataset
> generalization **failed independent review and that failure is shown openly** (see
> [`experiments/EXP-LONGITUDINAL-INDIV/R2_CROSSDATASET_INDREVIEW.md`](../experiments/EXP-LONGITUDINAL-INDIV/R2_CROSSDATASET_INDREVIEW.md))
> — transparency, not a breakthrough claim.

> **Start here (v0.1).** New readers and agents: begin with **[`AGENTS.md`](../AGENTS.md)** — the
> agent-native entry point (discover the tooling, retrieve an evidence-backed claim and trace it to
> a public source, reproduce an experiment). Then:
> **[`RELEASE_NOTES_v0.1.md`](../RELEASE_NOTES_v0.1.md)** (what v0.1 is, platform-central) ·
> **[`docs/SCIENTIFIC_FINDINGS_v0.1.md`](SCIENTIFIC_FINDINGS_v0.1.md)** (the five
> independently-reviewed, scoped claims — negatives included) ·
> **[`experiments/EXP-REPRO-DEMO/`](../experiments/EXP-REPRO-DEMO)** (reproduce a result in < 1 minute,
> CPU-only). The R2 individual-specificity finding is **confirmed within one dataset** (DANDI:001676);
> its **cross-dataset generalization was tested and downgraded** (DANDI:001431 = PARTIAL /
> rate-carried, **not** confirmed general) and that downgrade is shown openly.

> **Earlier exploratory context (retired framing).** Prior iterations of this project were
> organized around three speculative "tracks" (bottom-up biophysics, top-down human fMRI,
> multiscale convergence) oriented toward the whole-brain-emulation question. Some of that
> exploratory code still lives under `experiments/` (e.g. `EXP-GN*`, `EXP-TB*`, `EXP-TC*`,
> `EXP-NF*`) and on the scoreboard with its honest (often null) results. The **current** program
> is narrower and more grounded: the simulated worm. The old "tracks / brain-uploading" framing is
> **not** Voyager's claim.

## Evidence levels (used on every claim)

Claims are tagged (see [`docs/SCOREBOARD.md`](SCOREBOARD.md) for the authoritative record):

- **reproduced reference** — reproduces a published simulation/measurement.
- **synthetic_validation** — demonstrated on a model with known synthetic ground truth (real
  structure, *modeled* function). **Not** a biological result.
- **held-out biological prediction** — predicts independent biological measurements not used in
  fitting; often **SUMMARY-LEVEL** here (see the data-access note).
- **exploratory_scaling / diagnostic** — measured exploration; no biological claim.
- **not_evaluable** — a level (usually mechanistic/E3) that cannot be scored because the ground
  truth is not independently known. Never reported as 0 or 1.

## What we have actually demonstrated (honest, traced to the scoreboard)

**Fly connectome (reproduction & dynamics)**
- The Shiu reference connectome simulation is **reproduced** (sugar-pathway activation
  ~416 k spikes/30-trial vs the paper's >400 k; byte-identical spike counts across three
  backends). *reproduced reference* — [`FLY01/02/03`](SCOREBOARD.md).
- **Firing regime is set by structure, not size**, and **matched statistical nulls never ignite**:
  degree- and E/I-preserving nulls stay silent at every scale, while the real connectome ignites
  *conditionally* on its captured recurrent core. *exploratory_scaling* — [`NSE02/NSE04`](SCOREBOARD.md).

**Mushroom-body plasticity on real wiring**
- The connectome mushroom-body circuit **learns** a dopamine-gated association on its real wiring
  (CS+ −35.9 % vs CS− −1.2 %, 28.7× discrimination; DAN-required). *synthetic_validation*
  (real structure, modeled learning) — [`FLY16`](SCOREBOARD.md).
- A **single unified, local three-factor rule** produces **bidirectional, magnitude-dependent**
  plasticity (strong boutons depress, weak boutons potentiate) and composes a second-messenger
  axis (Yamada) with a timing axis (Handler) **without regression**. *synthetic_validation* —
  [`PL02/PL09`](SCOREBOARD.md). This is *computational* learning with biologically-motivated
  rules; it is **not** fit to biology.
- **Held-out biological prediction (summary-level):** fitting the rule **only** on Yamada 2024's
  cAMP/LTD arm, it then predicts the held-out cGMP/**LTP** arm's paired-pulse-ratio *direction*
  (a decrease), observed −25 % inside the pre-registered analytic band [−87 %, −12 %].
  *held_out_biological_prediction (SUMMARY-LEVEL, qualified; N = 5–7)* — [`PL03`](SCOREBOARD.md).
  **Honest limit:** the plasticity *sign* is **encoded** via the receptor mechanism, **not**
  predicted de novo.

**The headline negative — kept prominent**
- **BV01 (independently confirmed): the *frozen* unified rule FAILS to predict Stahl 2022
  zero-shot.** Asked, with no refitting, to reproduce Stahl's compartment-graded ACh-release
  gradient (potentiation proximal → depression distal), the model produces the **wrong sign**
  (slope ≈ **+0.035** where a **negative** slope is required; bootstrap **P(slope < 0) = 0.00**)
  and misses the aversive γ2–γ3 reversal. An independent adversarial review **confirmed** the
  negative is real (faithful target, no leakage, corroborated by a separate code path). The
  failure **localizes a wrong assumption** — the same uncalibrated EM-contact count sets *both*
  the readout weight and the magnitude-sign proxy. *synthetic_validation; held_out_biological_prediction
  (summary-level) at best; e3 = not_evaluable* — [`BV01`](research/BV01_STAHL_VALIDATION.md),
  [review](research/BV01_REVIEW.md).

**Voyager-RC benchmark findings**
- **Output equivalence ≠ internal equivalence** (pooled measurement gives near-perfect held-out
  output yet weak internal recovery) — reproducible in under a minute, see the demo below.
  *synthetic_validation* — [`TC03b`](SCOREBOARD.md).
- The benchmark **distinguishes genuine learning from mere output-prediction**: a
  correct-stationary-but-wrong-*learning* model is exposed by a forgetting-curve probe.
  *synthetic_validation* — [`TC06`](SCOREBOARD.md).
- On a real human neuron (DANDI 000023 Patch-seq), **adaptation (AdEx) generalizes out-of-
  distribution where a simpler LIF does not** (spike-count MAE 3.5 vs 26.5). *held-out biological
  prediction* — [`HUM02`](SCOREBOARD.md).

**No result here demonstrates reconstruction of a real brain.** All mechanistic (E3) results are
synthetic; biological results are held-out *prediction* (often summary-level), not mechanistic
validation.

## A data-access limit we are explicit about

For all four target fly-plasticity papers (Davidson, Handler, Yamada, Stahl), **no raw/source
data is publicly retrievable** — on-request or plot-only, and the Stahl Dryad deposit is
**verified non-public**. Every biological-plasticity claim here is therefore **summary-level**
and carries that qualifier. A true raw held-out test needs the authors' data or the Dryad deposit
to be unlocked; the pipelines **auto-upgrade** to raw fidelity the moment real data is provided
(see [`docs/research/FLY_PLASTICITY_DATA.md`](research/FLY_PLASTICITY_DATA.md)).

## The fly reference model

- **The Shiu *Drosophila* reference model is MIT-licensed but is *not* bundled here.** Its clone
  lives under `external/` (git-ignored) and is pinned by revision in `data-manifests/`; obtain it
  from the upstream repository per those instructions.
