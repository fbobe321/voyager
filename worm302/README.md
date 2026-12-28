# worm302: an embodied 302-neuron *C. elegans* model (adult wiring, learning off)
Fast stage, one brain, two seeds. **Not a result yet and not peer reviewed.**

A 302-cell network, wired from the adult connectome, drives a 25-segment body on a simulated plate. Command cells, touch cells and motor cells produce crawling and back-ups; no ability rule
runs outside the cells. Still outside: the gut-full signal and the defecation clock, because the gut is not modelled. Some connections and cell properties are set by hand on top of the wiring map
(all are listed in `main_v13.env`), so this shows what the circuit can do with those additions, not that the wiring alone does it. Some of them are not in the wiring map.

## Where it stands (27 December 2026, main version 13)
| Seed | Abilities of 20, within measurement error | Strict count | Not passed |
|---|---|---|---|
| 7001 | 17 | 17 | speed, search after food, body sense |
| 7002 | 16 | 15 | speed, search after food, body sense, tap; harmful chemical passes only within measurement error |

A partial pass counts as a fail. Body sense was last tested on version 12, where it failed on both seeds. Back-ups and search are counted on the moving body: 5.0 and 5.3 reversals a minute (real worms 3.0 to 5.4).
The worm still spends almost half its time moving backward, which is why its speed over a whole run falls short.
Version 12, the first one put here, scored 15 and 16 (13 and 15 strictly). Version 13 makes the command cells need a slightly stronger signal before they switch.

## What you need to run it
`rb/conn_full.npz`, `rb/signs.npz`, `rb/muscle.npz`, `bentley2016.csv` are built from other groups' published data and are **not included**: Cook et al. 2019 (wiring and muscles), Fenyves et al. 2020 and CeNGEN (signs), Bentley et al. 2016 (monoamines).
Put them where the names say, then, from this folder, on a machine with an NVIDIA card and PyTorch:

    env $(cat main_v13.env | tr '\n' ' ') TWAVE=1 DETERMINISTIC=1 TOPN=8 python innate/scorecard.py start63.npz 7001 free

`free` is one of the parts (`free`, `food`, `grad`, `cue`); touch is `innate/touchtest.py` with `ALLON=1 TAP=1 TAILSENSE=1 HARSH_AT=0.3`. Numbers differ a little between card types. `innate/errscore.py` and `innate/readpat.py` read our own
run folders and are here to show how the counting is done. `wavetest.py` was missing from the first upload, so that one did not start.
