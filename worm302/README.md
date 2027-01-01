# worm302: a simulated *C. elegans* with 302 neurons and a body (version 16)

A network of all 302 neurons of the adult hermaphrodite, wired from the published connectome, moves a 25-segment body on a simulated plate with food, smells, salt, CO2, light, warmth and touch. Adult wiring, learning off. Not peer reviewed.

**Paper:** [PDF](https://fbobe321.github.io/voyager/paper/worm302.pdf) · [arXiv:2612.50854](https://arxiv.org/abs/2612.50854). The paper is a preprint and has not been peer reviewed. Its first version still says 17 abilities; the count is now 16, because the turn after a back-up no longer counts.

**Read this first.** On top of the wiring map we added 42 connections by hand (`LINES.md`). They supply 79 to 95% of the drive to the command neurons, and much of the behaviour comes from them, not from the wiring. The paper and the tables here measure how much.

## What it does
Twenty fresh seeds, strict marks that we set ourselves:
- **Averaged over the 20 seeds, the measurements meet the marks of 16 abilities.** A single seed meets 15 of the 16 on average (15.2; 14 to 16). 14 abilities hold on 19 or 20 of the 20 seeds. Two are unsteady: search after food (14 of 20) and nose touch (12 of 20). 6 of 20 seeds pass all 16 at once.
- **The turn after a back-up was counted until January 1, 2027, as a 17th ability. It no longer is.** The old score compared the turn with stretches that had no back-up nearby. There were few of those, from few worms. A fresh check on the moving body (seeds 7101 to 7105) compared it with equally long stretches without a back-up: the worm changed direction by 82 degrees after a back-up and by 74 degrees without one (means of five seeds). Our mark asks for 1.5 times as much. The seeds gave 0.84 to 1.28 times, so none of the five met it. The paper and `tables.py` were made before this check and still count 17, with the turn among them.
- **Two pass marks were lowered** on December 28, 2026, after an earlier version had narrowly missed them: nose touch from 0.60 to 0.50 of trials, and backing speed from 0.10 to 0.08 mm/s. Under the first marks nose touch would fail (0.55 against 0.60) and the count would be 15, not 16. The backing speed (0.17 mm/s) would still pass.
- **With every connection between neurons at zero, 10 of the 16 still pass** on the added lines and the body alone. Back-up, food by smell, scent of other worms and speed need the connections. Slowing and nose touch are mixed.
- **Shuffled wirings do worse than none** on the touch answers.
- **One parameter set alone does not hold up:** the best set by its own selection score, without differences between worms, meets 12.0 of the 16 a seed (mean of five seeds) against 15.2 for version 16. It turned out to be the weakest of the eight when each was run alone on two seeds. Version 16 rotates eight closely related sets.

## What it does not do
- **Not claimed:** the turn after a back-up (see above), body touch (the tail answer is too weak, 7 of 20 seeds), rest when full, and body sense (fails on both seeds tested).
- **Too fast:** crawling forward it goes 0.37 mm/s, about twice a real worm, with 1.7 body waves a second against about 0.5. The speed mark is met only because it averages over back-ups and slow moments.
- **No match with recordings of real brains** (signal propagation atlas, Randi et al. 2023): +0.02 and -0.02, below the bare contact counts (+0.09). Scored on 94 of the 141 stimulated cells (84 of them responded to their own stimulus and count); the rest are held back for a later test. The earlier figures here (+0.01 and +0.02) came from runs in which all but one of the 42 added lines were missing by mistake.
- **Outside the network,** because the gut is not modelled: a fullness signal to RIS and a 47 s defecation clock.
- No ion channels, no neuropeptides, no learning, no claim about newborn worms.

## Rebuild the tables (no graphics card, no other data)
    pip install numpy
    python tables.py

It prints ten tables from `results/`: abilities over the fresh seeds and per seed, the touch control, no connections, lines taken out, neurons removed, shuffled wirings, one parameter set, speed, and body sense.

## Run the worm yourself
You need an NVIDIA card, Python 3.11 or newer, PyTorch (we used 2.6 with CUDA 12.4) and NumPy, and four input files that hold **other groups' data and are not included**:

| file | what to fetch | how to make it |
|---|---|---|
| `rb/conn_full.npz`, `rb/muscle.npz` | Cook et al. 2019, *Nature* 571:63, Supplementary Information 5, "Connectome adjacency matrices", corrected version (.xlsx) | `pip install openpyxl`, then `python inputs/build_wiring.py "<the xlsx file>"` |
| `rb/signs.npz` | nothing by hand: the rule of Fenyves et al. 2020 and the CeNGEN expression data (Taylor et al. 2021) come with the `wormneuroatlas` package | `pip install wormneuroatlas`, then `python inputs/build_signs.py` |
| `bentley2016.csv` | Bentley et al. 2016, *PLoS Comput Biol* 12:e1005283, supporting data: the monoamine connections | save here as CSV with four columns, sending neuron, receiving neuron, monoamine, receptor, and one header line; 2,626 rows |

Rebuilt this way, wiring, muscles and signs are identical to the ones we used: 3,671 chemical pairs (550 calming in the table), 1,093 electrical pairs, 95 body-wall muscles.

One run, for example the free plate with seed 7101:

    python run.py full 7101 free

`python run.py` alone lists the experiments and parts. For the shuffled wirings run `python make_shuffles.py` first. For the touch control run `innate/touchsham.py` with and without `NOSTIM=1` and compare the two `out/touch_vw.npz` files with `fair_control.py`. A run takes 5 to 30 minutes. On the same kind of card the numbers repeat exactly; other cards give slightly different worms. We used RTX 4060 Ti for the fresh seeds, no connections and the one-set test, RTX 5000 for the removed neurons, RTX 8000 for the lines taken out, and several cards for the shuffles.

## Files
- `run.py`, `tables.py`, `fair_control.py`, `make_shuffles.py`: run, tables, touch control, shuffled wirings
- `main_v16.env`: all settings of version 16, the 42 lines among them; `LINES.md`: the lines as a table; `MODEL.md`: equations, senses, body, selection
- `start63.npz`: the saved brain, 32 parameter sets of which the eight best are used; `start49b.npz`: the sets its selection started from
- `brain.py`, `rb/`: network, body, plate; `innate/`: hand-made lines, tests and measures; `wavetest.py`: the body-wave test
- `build.py`: the selection program. It also needs `rakowski.csv`, the table of removal results of Rakowski et al. 2013 (not included)
- `inputs/`: scripts that make the input files; `results/`: one JSON file an experiment, one entry a run

The code still holds older, rule-based versions of the abilities. In version 16 they are all switched off (`OFF` in `main_v16.env`); forcing every old switch off changes none of 1,510 numbers.

## Not here
The recordings, the comparison with the brain atlas (it needs the atlas data) and the tuning runs. Several hundred settings were tried on seeds 7001 and 7002 and, for the last changes, on 7011 to 7016; the fresh seeds 7101 to 7120 were not used for tuning.
