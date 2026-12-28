# Ability 20, body sense: the held-middle test (written 27 Dec 2026 before any run)

**What a real worm does** (Wen et al. 2012, Neuron 76:750, PMC3508473, read 27 Dec): with its middle held straight in a channel over 200 microns long, the part behind bends "significantly" less; a 100 micron
channel changes nothing. With the middle held in a bend, the part behind bends the same way in proportion, slope 0.62 +- 0.03 (at least 8 worms a point). The forward (B) motor cells carry it, feeling the bend
about 200 microns ahead, head to tail. A cells, D cells and DVA are not needed. It is a forward-crawling effect.

## Is the worm given the information? YES (checked in `rb/worm.py` region() and gates(), 27 Dec)
Every B cell (DB1-7, VB1-11) feels the 5 joints just ahead of its own muscles: 5 x 40 = 200 microns, dorsal cells with + sign and ventral with -. It is on while the cell's own command cells (AVB, PVC) are on.
Strength `kp` 15 in the best setting. Nothing new has to be wired for this test. It is part of the brain as built, no Python ability rule.
Limit: the feeling was put in by hand from this same paper, so passing shows that it works in the moving body, not that the worm discovered it.

## The test (`innate/clamptest.py`, main worm, bare plate, 24 worms, seeds 7001 on .22 and 7002 on .21)
Worm crawls free for 60 s; then joints 8 to 14 (280 microns, middle) are held at a set bend, everything else moves freely; read from 65 to 245 s, only while the backward command cells are off (mean under .5).
Arms: free; middle straight; middle bent +3, -3, +6, -6 per mm; short hold (joints 11-12, 80 microns) straight. Cut worm (all feeling of its own bend off): free, straight, +6, -6.
## Pass mark (Claude's; fixed now)
1. **Held straight:** bending behind (sd over time, joints 15 to 18) at most **0.6** of the same joints in the free arm. The paper gives no number in its text, only "significantly": 0.6 is my choice.
2. **Held bent:** slope of the mean bend behind (joints 15 to 23) on the imposed bend, over all five holds, between **0.31 and 0.93** (the real 0.62, half off either way).
3. **Both sides:** mean bend behind at +6 above, and at -6 below, that of the straight hold.
4. **It is the feeling:** in the cut worm the slope is under **0.31**. If the cut worm passes 2, the test is void, whatever the intact worm does.
YES = all four on a seed; PART = 2 and 4 hold but not 1 or 3; else NO. Judged on both seeds like every other ability.
Reported beside it, no mark: bending ahead of the hold (real: goes up), the short hold (real: no change), share of time in the forward state.
## What this replaces
The 26 Dec rule for ability 20 (need, DVA reads the bend, crawl kept) read NO because DVA hardly answers to bend. DVA is not needed for this in real worms. DVA's answer stays a separate reported check
(`dvabend.py`: .37 flat, .39 crawling: weak) and does not count toward ability 20. Nothing in DVA is changed.
