# worm302: an embodied 302-neuron *C. elegans* model (adult wiring, learning off)
Fast stage, one brain, two seeds. **Not a result yet and not peer reviewed.**

A 302-cell network, wired from the adult connectome, drives a 25-segment body on a simulated plate. Command cells, touch cells and motor cells produce crawling and back-ups; no ability rule
runs outside the cells. Still outside: the gut-full signal and the defecation clock, because the gut is not modelled. Some connections and cell properties are set by hand on top of the wiring map
(all are listed in `main_v12.env`), so this shows what the circuit can do with those additions, not that the wiring alone does it. Some of them are not in the wiring map.

## Where it stands (27 December 2026, main version 12)
| Seed | Abilities of 20, within measurement error | Strict count |
|---|---|---|
| 7001 | 15 | 13 |
| 7002 | 16 | 15 |

Open on both seeds: speed (it backs up about half the time), tail touch, search after food, body sense. The turn after a back-up could not be read on seed 7001.
Back-ups and search are counted on the moving body: 5.8 reversals a minute (real worms 3.0 to 5.4).

## What you need to run it
`rb/conn_full.npz`, `rb/signs.npz`, `rb/muscle.npz`, `bentley2016.csv` are built from other groups' published data and are **not included**: Cook et al. 2019 (wiring and muscles), Fenyves et al. 2020 and CeNGEN (signs), Bentley et al. 2016 (monoamines).
