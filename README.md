# Voyager — Digital Life

**Building digital nervous systems, and testing how much of a biological circuit can be reconstructed from measurement.** *(formerly OBRI — the Open Brain Reconstruction Initiative)*

🎥 **Watch the research unfold — YouTube:** https://www.youtube.com/@voyagerneuroscience-g2s  
📄 **Media index (videos ↔ experiments):** [MEDIA_INDEX.md](MEDIA_INDEX.md)  
🌐 **Who is simulating this worm, an overview:** https://fbobe321.github.io/voyager/

---

## worm302: a digital worm with all 302 nerve cells

![The nervous system of one simulated worm. Orange cells are active, white ones have just switched on.](docs/images/worm302-nervous-system.jpg)

worm302 is a computer simulation of *C. elegans*, a worm one millimeter long. Its 302 simulated nerve cells drive a body that crawls on a simulated plate, with food, smells, salt, light and touch.

No scripted moves. The real wiring map wasn't enough by itself, so we added 42 connections between its cells. Averaged over 20 test runs, version 16 meets our own marks for 16 abilities. Until January 1, 2027 we also counted the turn after a back-up, as a 17th. A fresh check showed that the worm turns about as much without a back-up, so we took it off. The one thing timed by code is defecation, because the model has no gut. It has adult wiring and doesn't learn, and it has not been peer reviewed.

**[Paper (PDF)](https://fbobe321.github.io/voyager/paper/worm302.pdf)** · **[Paper on arXiv](https://arxiv.org/abs/2612.50854)** · **[Code, scores and limits](worm302)** · **[All videos](https://www.youtube.com/@voyagerneuroscience-g2s)**

The paper is a preprint, not peer reviewed. The PDF is version 2, which counts 16 abilities. Version 1 on arXiv said 17, because it also counted the turn after a back-up. Version 2 appears there once arXiv posts it.

![The worm backs away from a touch on the nose, with its nerve cells below. Gold cells are active.](docs/images/worm302-nose-touch.jpg)

| Watch it | Video |
|---|---|
| Turning | [A digital worm backs up, turns and heads back](https://youtu.be/iqNNqdWLBBc) |
| Nose touch | [We touched a digital worm's nose](https://youtu.be/YomxXJY71dQ) |
| Tap | [We tapped a digital worm. Watch its neurons](https://youtu.be/t4UlX_suBq4) |
| Bright light | [This digital worm hates bright light](https://youtu.be/PttKAtbCCBs) |
| Speed | [How fast is a digital worm?](https://youtu.be/3bnS1LwAy18) |
| Backing up | [Nothing touched it. Watch this digital worm back up](https://youtu.be/6bo98_MTef0) |
| Harmful chemical | [One bad drop, and this digital worm backs away](https://youtu.be/iM03W6nGZI0) |
| Food by smell | [How do digital worms find food by smell?](https://youtu.be/u73q8lDg1Xk) |
| Defecation | [Yes, even a digital worm has to go](https://youtu.be/u9NdXOuSKfk) |
| Salt | [48 digital worms, one craving: salt](https://youtu.be/j_T0zRlMEns) |
| Start here | [Start here: what is this worm?](https://youtu.be/FQOmwRKf8O4) |
| What we're doing and why | [Building a worm's nervous system in a computer: what we're doing and why](https://youtu.be/QLzwDQKfq_M) |
| All 16 abilities | [C. elegans simulation: one digital worm, 16 abilities](https://youtu.be/a_b__bspnJY) |
| Inside its nervous system | [Inside a worm brain simulation: all 302 neurons](https://youtu.be/I2khfv_b0NY) |
| Ten minutes on a plate | [Digital worm on its plate, 10 minutes, no cuts: C. elegans simulation](https://youtu.be/hBte7X6Gv8I) |
| All 302 cells | [All 302 neurons of a digital worm](https://youtu.be/a0JbolL1rRI) |
| Feel, decide, move | [Feel, decide, move: a nervous system in 3 colors](https://youtu.be/bhSNbq5GxCo) |
| One simulated cell | [Inside one simulated nerve cell](https://youtu.be/BZuZal5RLGw) |
| 3D tour | [A 3D tour inside a digital worm's nervous system](https://youtu.be/XMCpzzYj64M) |
| Lifelike worm | [This worm isn't real: a C. elegans simulation](https://youtu.be/JvTCMzrnAzg) |

**[How the videos are made](video-creation)**, with every script, prompt and program.

*Both pictures are drawn from the worm's own recorded activity. Cell shapes: Virtual Worm project, OpenWorm.*

---

## What Voyager works on now

Voyager is an open research project. It asks how much of a real nervous system can be rebuilt in a
computer, and it checks the answer against measurements from real animals.

1. **The worm.** [`worm302/`](worm302) puts all 302 nerve cells of *C. elegans* in a body on a
   simulated plate, and measures what it can and can't do.
2. **The next version.** The aim is a worm that runs on the real wiring map alone, without the 42
   connections we added, with nerve cells that behave more like living ones, and then a worm that
   learns. It isn't finished, and nothing here claims it is.
3. **The Voyager Reconstruction Challenge (Voyager-RC).** A versioned open benchmark that scores
   how much of a nervous system has been rebuilt, on three separate levels that are never merged
   into one number: its output, its function and its mechanism. See
   [`docs/OBRI_RC_SPEC.md`](docs/OBRI_RC_SPEC.md).

> **What Voyager is *not*.** Voyager has **not** achieved mind uploading, consciousness preservation,
> or biological reconstruction of any individual brain, and makes **no** such claim. It does not
> reconstruct memories, cognition, or identity. It is a reproducible, honestly-evaluated research
> project, and **negative results are kept visible**.

**Earlier work.** The project also ran computer experiments on a published fruit
fly wiring map, on learning rules and on recordings of single nerve cells. They are not the current
focus. The results, including the ones that failed, are in
[`docs/EARLIER_WORK.md`](docs/EARLIER_WORK.md).

**Where to go next:** [`AGENTS.md`](AGENTS.md) is the guide for AI agents, and
[`docs/SCOREBOARD.md`](docs/SCOREBOARD.md) is the record of many of the earlier experiments.

## Quickstart: run a small benchmark demo in under a minute

```bash
git clone https://github.com/fbobe321/voyager && cd voyager
python -m venv .venv && .venv/bin/pip install -e .   # numpy, scipy
```

**Self-contained reproducible demo** — no data, no connectome, no GPU; shows *output ≠ internal*:

```bash
.venv/bin/python experiments/EXP-REPRO-DEMO/run_demo.py
```

Expected (seed 0, fast config): held-out **output** E1 ≈ 0.95 (null 0.00) but internal
**W_corr** ≈ 0.60 — the reconstruction matches the measurement while recovering the mechanism
only weakly. The script prints a PASS/FAIL verdict against explicit thresholds. Full description,
expected output, and limitations: [`experiments/EXP-REPRO-DEMO/README.md`](experiments/EXP-REPRO-DEMO/README.md).

The larger synthetic benchmark suite (T0/T1/T3, multiple seeds, baselines, leakage check) is
[`experiments/EXP-BM01/run_suite.py`](experiments/EXP-BM01/run_suite.py).

## Data & reproducibility

- **No datasets are committed.** DANDI datasets (e.g. 000023 human Patch-seq, CC-BY-4.0) are
  fetched locally; provenance manifests live in [`data-manifests/`](data-manifests) and download
  instructions in [`docs/LIVING_DATA_INVENTORY.md`](docs/LIVING_DATA_INVENTORY.md).
- Experiments are **seeded and logged** (code revision, parameters, metrics); each prints a
  summary and writes a JSON artifact.
- The Voyager-RC benchmark ships a **downloadable local evaluator only** — there is **no hosted,
  blind leaderboard** (building one would require sandboxed execution; see the spec). We do not
  fake a blind leaderboard.

## Contributing

Voyager needs computational neuroscientists, ML researchers, data engineers, HPC folks, and
scientific reviewers. Scientific integrity is non-negotiable — held-out validation, simple
baselines, noise ceilings, uncertainty, explicit evidence levels, and **negatives that stay**.
Start with [`CONTRIBUTING.md`](CONTRIBUTING.md), [`GOVERNANCE.md`](GOVERNANCE.md), and
[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

## License & citation

[Apache-2.0](LICENSE). Please cite via [`CITATION.cff`](CITATION.cff). Voyager is independent
research and claims **no** institutional affiliation.
