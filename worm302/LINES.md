# The 42 hand-made lines of version 16

The same lines, in the same order, are the setting `WIRE` in `main_v16.env`. A cell name without L or R means both sides.

| # | From | To | Kind | Strength | Floor or threshold | Made for |
|---|---|---|---|---|---|---|
| 1 | CEP (4), ADE | MC, M3, M4 | level | 30 | 0.7 | eating |
| 2 | RIS | AVB, PVC | level | -5 | 0.2 | rest when full (does not work in this version) |
| 3 | AVL, DVB | VB10-11, VA11-12 | rise | 30 | 0 spreads | defecation |
| 4 | AVL, DVB | DB6-7, DA8-9 | rise | -30 | 0 spreads | defecation |
| 5 | AFD | AVE | rise | 15 | 0 spreads | temperature |
| 6 | ASEL | AVE | rise | -100 | 0 spreads | salt |
| 7 | ASER | AVE | rise | 100 | 0 spreads | salt |
| 8 | AFD | AVE | rise | 35 | 0 spreads | temperature |
| 9 | CEP (4), ADE | AVB, PVC | level | 0.6 | 0.35 | straight course: lifts the forward cells a little on food (+.39), holds them a little off food (-.07) |
| 10 | AWC | AVE | two-way | 1000 | none | food by smell |
| 11 | BAG | AVE | rise | 200 | 0.75 spreads | CO2 |
| 12 | AFD | AVE | rise | 50 | 0 spreads | temperature |
| 13 | ASEL | AVE | rise | -100 | 0 spreads | salt (repeat of 6) |
| 14 | ASER | AVE | rise | 100 | 0 spreads | salt (repeat of 7) |
| 15 | ALM, AVM | AVE | rise | 60 | 1 spread | front touch |
| 16 | AVA, AVE, AVD | AVA, AVE, AVD | level | 14 | 0.6 | back-up: hold |
| 17 | AVA, AVE, AVD | AVB, PVC | level | -14 | 0.3 | back-up: stops forward cells |
| 18 | ALM, AVM, ASH, FLP | AVA, AVD | rise | 350 | 1 spread | front touch, harmful chemical, light, harsh and nose touch |
| 19 | ASH | AVA, AVD | rise | 60 | 1 spread | harmful chemical, light |
| 20 | AVA, AVE, AVD | AVA, AVE, AVD | slow 0.5 s | 12 | 0.5 | back-up: start |
| 21 | AVA, AVE, AVD | AVA, AVE, AVD | slow 6 s | -12 | 0.5 | back-up: end |
| 22 | LUA | AVA, AVE, AVD | rise | -9 | 1 spread | tail touch |
| 23 | LUA | AVB, PVC | rise | 9 | 1 spread | tail touch |
| 24 | ALM, AVM | LUA | rise | -50 | 1 spread | front touch: keeps the tail route quiet |
| 25 | IL1 (6) | VB1-4, DB1-3 | rise | -100 | 1 spread | nose touch |
| 26 | RIS | AVA, AVE, AVD | slow 1 s | -10 | 0.15 | back-up: less while full |
| 27 | ADL | AVA, AVD | rise | 100 | 1 spread | scent of other worms |
| 28 | AVL, DVB | VB10-11, VA11-12 | rise | 30 | 0 spreads | defecation (repeat of 3) |
| 29 | AVL, DVB | DB6-7, DA8-9 | rise | -30 | 0 spreads | defecation (repeat of 4) |
| 30 | CEPD | AVA, AVE, AVD | slow 1 s | -20 | 0.7 | back-up: less on food |
| 31 | AVB | AVA, AVE, AVD | level | -14 | 0.2 | forward crawling holds back-ups off |
| 32 | ADE | AVA, AVE, AVD | memory 60 s | 24 | 0.3 | search after food: food memory |
| 33 | ADE | AVB, PVC | memory 60 s | -8 | 0.3 | search after food: food memory |
| 34 | ASH | AVE | rise | 100 | 1 spread | harmful chemical |
| 35 | FLP, OLQ (4) | AVE | rise | 200 | 1 spread | nose touch |
| 36 | PLM, PVM | VD1-13 | rise | 60 | 1 spread | tail touch |
| 37 | FLP, OLQ (4) | AVA, AVD | rise | 200 | 1 spread | nose touch |
| 38 | LUA | AVB, PVC | slow 1 s | 60 | 0.2 | tail touch |
| 39 | LUA | AVA, AVE, AVD | slow 1 s | -60 | 0.2 | tail touch |
| 40 | ADE | AVB, PVC | slow 3 s | -20 | 0.4 | slowing on food |
| 41 | AVA, AVE, AVD | DB1-3 | slow 2 s | 80 | 0.1 | turn after a back-up: pulse |
| 42 | AVA, AVE, AVD | DB1-3 | level | -80 | 0 | turn after a back-up: pulse |

**How to read it.** A cell name without L or R means both sides. The drive to each target = strength x the mean output of the source cells, read as follows. *Rise*: above their own 30 s average, only beyond the given number of their own spreads. *Two-way*: rise or fall against that 30 s average. *Level*: the output minus the floor, both ways (below the floor the sign turns round). *Slow n s*: the average over n s minus the floor, never below zero. *Memory 60 s*: the average over 60 s minus the floor, both ways. A negative strength calms the target. Lines 28, 29, 13 and 14 repeat 3, 4, 6 and 7, so their strengths add; lines 5, 8 and 12 also add. "Made for" is what the line was put in for; lines work together, and taking one group out costs other abilities too.
