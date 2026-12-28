"""innate/abilities.py : the newborn worm's whole repertoire, hand-wired .

STATUS OF EVERYTHING IN THIS FILE: FIRST DRAFT, WIRED, NOT TESTED unless its own comment says otherwise. Nothing here may be quoted as working until it has a rule written beforehand,
a control that can fail, and a watched clip (CLAUDE.md). Every strength below was set by hand, once, without a search. All are rule-based stand-ins (phase 1 of docs/voyager/INNATE_REPERTOIRE.md):
the neurons carry out the movement, a rule in this file decides when. Phase 2 replaces the rules with real cell properties.

Use:  w = Hatchling(C, dev, seed, abil='all')        or abil='backup,touch,food' ; env ABIL does the same. Each ability is one method named a<row>_<name>, row = its row in INNATE_REPERTOIRE.md.
How an ability acts: it reads WHAT ITS REAL SENSE CELLS RECEIVE from the world (s.S[name], the same signal rb/world.py hands to those cells, one 25 ms step old), and then
(Changed 2026-12-20 evening: the first draft read the cells' OUTPUT. In this network a sense cell's output is mostly driven by the rest of the brain: on a quiet plate the touch cells swung by 0.16, and the
 lawn-touch cells reported food on 57% of samples when the nose was truly on food on 6%. So the rules now take the signal at the cell's input. Named cells are still where each rule's effect belongs in phase 2.)
  s.hz(x)      makes the back-up switch flip e^x times more readily (x < 0: less)        s.trig(mask)   flips it at once
  s.stop(mask) ends a back-up                                                           s.put(cells, current)   puts current into named cells
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import os
from innate import *
import innate as _I
from world import SENSES
IDX = lambda pat: [i for i, n in enumerate(NM) if re.match(pat, n)]
SC = {k: [NM.index(c) for c in v[0]] for k, v in SENSES.items()}      # sense name -> its cells
FWD = IDX(r'AVB|PVC'); HEAD_D = IDX(r'SMDD|RMDD'); HEAD_V = IDX(r'SMDV|RMDV')
SGAIN = {kv.split('=')[0]: float(kv.split('=')[1]) for kv in os.environ.get('SGAIN', '').replace(':', ',').split(',') if '=' in kv}
class Hatchling(InnateBrain):
    ALL = []      # filled as abilities are added below
    def __init__(s, *a, abil=None, **k):
        ab = abil if abil is not None else os.environ.get('ABIL', 'all'); s.abil = list(Hatchling.ALL) if ab == 'all' else [x for x in ab.split(',') if x]; off_ = [x for x in os.environ.get('OFF', '').split(',') if x]; s.abil = [x for x in s.abil if not any(x.startswith(o) for o in off_)]      # OFF=a06,a12 is test plumbing only: leave-one-out runs
        s.ixc = {}; super().__init__(*a, **k); s.em = {}; s.st = {}; s.tt = 0.
        z = torch.zeros(s.B, device=s.dev); s.hzlog = z.clone(); s.trigger = z.bool(); s.cancel = z.bool(); s.extra = torch.zeros(s.B, len(NM), device=s.dev); s.hzmul = None; s.fired = {}
        for n in s.abil: getattr(s, n + '_init', lambda: None)()
        s.hook()
    def hook(s):      # keep a copy of what the world hands the sense cells each step
        s.S = None; orig = s.w_.sense
        def sense(*a):
            S, ev = orig(*a)
            for k_, g_ in SGAIN.items(): S[k_] = S[k_] * g_      # NEURON MOVE 2026-12-22: SGAIN=front=3,harsh=3 makes that sense's signal to its own cells stronger (the cells' input gain), for abilities whose Python rule is off
            s.S = S; return S, ev
        s.w_.sense = sense
    def plate(s):
        super().plate()
        if hasattr(s, 'em'): s.hook()
    # ---- helpers
    def kn(s, name, default):      # FIX PASS 2026-12-22: a knob is the env value, or, in innate/sweep.py, a different value for each group of worms (s.KN[name], one number per worm), so one run tries many settings
        v = getattr(s, 'KN', {}).get(name); return float(os.environ.get(name, default)) if v is None else v
    def lv(s, key): return s.S[key]      # the level the sense reports now
    def dev_(s, key, tau=10., src=None):      # the level against its own recent average (for senses that report a level, such as scent or oxygen)
        x = s.S[src or key]; a = s.em.setdefault(key, x.clone()); d = x - a; s.em[key] = a + DT3 / tau * d; return d
    def hz(s, x): s.hzlog = s.hzlog + x
    def trig(s, m, name=''):
        s.trigger = s.trigger | m
        if os.environ.get('NOFIRED') != '1': s.fired[name] = s.fired.get(name, 0.) + m.float().sum().item()
    def stop(s, m): s.cancel = s.cancel | m
    def put(s, cells, cur): key = id(cells); ix = s.ixc.get(key); ix = s.ixc[key] = (cells, torch.as_tensor(cells, device=s.dev)) if ix is None else ix; s.extra[:, ix[1]] += cur[:, None] if cur.dim() == 1 else cur
    def tick(s, M=None, learn=True):
        s.hzlog.zero_(); s.trigger = torch.zeros_like(s.trigger); s.cancel = torch.zeros_like(s.cancel); s.extra.zero_(); s.tt += DT3
        if s.tt > 5 and s.S is not None:      # let the senses settle before any rule reads them
            for n in s.abil: getattr(s, n)()
        s.hzmul = torch.exp(s.hzlog.clamp(-4, 4))
        return super().tick(M, learn)
def ability(f): Hatchling.ALL.append(f.__name__); setattr(Hatchling, f.__name__, f); return f
def init(name):
    def d(f): setattr(Hatchling, name + '_init', f); return f
    return d
# ---------------------------------------------------------------------------------------------------- the abilities, one block each, in the table's row order

TH = dict(front=.3, tail=.3, nose=.3, harsh=.3, repel=.3, light=.5)      # level of the sense signal (0 to 1, noise sd 0.05 by construction in world.py) that counts as touched, repelled, lit. Set by hand: 6 noise sd; light at half of full.
def cdev(s, key, cells, tau=10.):      # the same as dev_ for an explicit list of cells, unsigned
    k = id(cells); ix = s.ixc.get(k); ix = s.ixc[k] = (cells, torch.as_tensor(cells, device=s.dev)) if ix is None else ix; x = s.o[:, ix[1]].mean(1); a = s.em.setdefault(key, x.clone()); d = x - a; s.em[key] = a + DT3 / tau * d; return d
Hatchling.cdev = cdev
def onfood(s): return s.S['lawn'].clamp(0, 1)      # 0..1: bacteria felt at the nose (what CEP and ADE receive)
Hatchling.onfood = onfood
def steer(s, key, rise, gain):      # weathervane: when the stimulus rises while the head is swung to one side, lean the head motor cells to that side (Iino 2009). corr is a 2 s running product of "rising" and "head side"
    hb = torch.tanh(s.body.curv().float()[:, :4].mean(1) / 3); c = s.em.setdefault('steer_' + key, torch.zeros_like(hb)); c = c + DT3 / 2. * (rise * hb - c); s.em['steer_' + key] = c; s.put(HEAD_D, gain * c); s.put(HEAD_V, -gain * c)
Hatchling.steer = steer

@init('a01_straight')
def _(s): import innate; innate.TRIM_HEAD = -.5; innate.TRIM_FREEZE = float(os.environ.get('TRIM_FREEZE', 60.)); s.trim = 1.      # FIX 2026-12-20 evening: the trim is found in the first 60 s and then HELD. As a running correction it cancelled the brain's own steering to food (far worms reaching food, 3 brains: plain 0.34 to 0.66, running trim 0.29 to 0.46; held trim on start66: 0.63). TRIM_FREEZE=0 restores the running form.
#      # heading form of the trim, 12 of 12 seeded runs (SCORING_AUDIT 2026-12-20 18:36); the average-bend form (trim .5, TRIM_HEAD 0) only widened the circles
@ability
def a01_straight(s): pass      # the trim itself is part 5 of innate.py

@ability
def a02_backup(s): pass      # parts 1 and 2 of innate.py, always on in this class (LATCH=0 in the environment switches them off)

@init('a03_turn')
def _(s): s.turn = float(os.environ.get('TURN_FIX', 0.))      # FIX 2026-12-20 evening (scorecard; slow crawl): the drive is OFF. Measured (innate/recprobe.py, start66 5601): with the 2 s ventral drive the forward wave needs 6 to 7 s to return after a back-up and the worm slips backward again at +3 s; without it 4 s. The back-up alone already turns the worm (68 deg without the drive, 75 to 78 with it, turnprobe). TURN_FIX=2 restores the first draft
@ability
def a03_turn(s): pass      # part 4 of innate.py: ventral head and neck motor cells driven for 2 s after the hold

# 2026-12-21 02:05, needed by the learning test (LESSON-CEILING, 8-hour review): the rule hears each smell multiplied by that smell cell's lesson gain g2 (1 in an untaught worm, so nothing changes there). Without it a taught worm is still steered to the smell by the rule and no lesson can show (D(0) < 0.05 on all three brains).
@ability
def a04_food(s):      # world.py hands smell A to AWCL as MINUS its change and smell B to AWCR as PLUS its change, so rising food smell = -S[smellA] + S[smellB]
    lk = os.environ.get('FOOD_LINK', '1') == '1' and hasattr(s, 'g2'); rise = (-s.S['smellA'] * (s.g2[:, AWCL_] if lk else 1.) + s.S['smellB'] * (s.g2[:, AWCR_] if lk else 1.)).clamp(-1, 1) * 2; s.hz(-float(os.environ.get('FOOD_HZ', 2.)) * rise); s.steer('food', rise, float(os.environ.get('FOOD_STEER', 0.)))      # FIX 2026-12-20 evening: the hand-wired steering is OFF (was 2). start66 5601, far worms reaching food: steering +2 0.06, -2 0.11, off 0.43 (no-smell plate 0.34): it hurt with either sign; the brain steers by itself. The back-up-sooner-when-the-smell-falls part stays      # pirouette rule (falling smell: back up sooner) and steering
@ability
def a05_salt(s):
    rise = (s.S['saltup'] - s.S['saltdown']).clamp(-1, 1) * 2; s.hz(-1. * rise); s.steer('salt', rise, float(os.environ.get('SALT_STEER', 0.)))      # steering off for the same reason as for food (same steering code); not tested separately for salt

@ability
def a06_slow(s):
    f = s.onfood(); s.st['onfood'] = f; s.put(FWD, -float(os.environ.get('SLOW', 0.)) * f * (1 + s.hun))      # FIX 2026-12-21 06:01 (row 6 failed its score): the hand-made slowing is OFF (was 1). With it the worm stood still or backed out of the lawn (speed on food 0.03, 0.29, -0.05 of off food); without it the brain as built slows by itself (0.17, 0.71, 0.62; real fed worms about 0.7, Sawin 2000). The line stays because a08 and a16 read s.st['onfood']      # Sawin 2000: basal slowing on a lawn, enhanced slowing when starved

@ability
def a07_eat(s):
    e = s.kn('EAT', 1.)      # FIX PASS 2026-12-22 . EAT > 0: the rule itself sets the pumping, toward 0.9 with the nose on food and 0.15 off it (real worms pump about 5 times faster on food). 0 = as before, pumping left to the cells
    if torch.is_tensor(e) or e > 0: f = s.onfood(); s.pump = (1 - e) * s.pump + e * (s.kn('EAT_OFF', .15) + (s.kn('EAT_ON', .9) - s.kn('EAT_OFF', .15)) * f)
    s.st['pump'] = s.pump      # nothing added: rb/worm.py drives pumping from the cells' output (s.WP). Recorded here so the later test can read it

@ability
def a08_search(s):
    f = s.st.get('onfood'); f = s.onfood() if f is None else f; t = s.st.setdefault('offt', torch.full_like(f, 1e6)); t = torch.where(f > .5, torch.zeros_like(t), t + DT3); s.st['offt'] = t
    s.hz(torch.where(t < s.kn('SEARCH_T', 900.), 0 * t + s.kn('SEARCH_HZ', 3.), torch.where(t < 1e5, torch.full_like(t, -.7), torch.zeros_like(t))) * (f < .5).float())      # Gray 2005: local search, then dispersal. Worms that have not met food yet (t huge) are left alone

@ability
def a09_touch(s):
    fr = s.lv('front') > TH['front']; tl = s.lv('tail') > TH['tail']; s.st['fr'], s.st['tl'] = fr, tl; s.trig(fr & ~tl, 'front'); s.stop(tl & ~fr)
    k = s.st.setdefault('tlt', torch.zeros(s.B, device=s.dev)); k = torch.where(tl & ~fr, torch.full_like(k, 2.), k - DT3); s.st['tlt'] = k; s.put(FWD, s.kn('TAIL_FIX', 1.) * (k > 0).float())
    tg = s.kn('TAIL_GAIN', 0.)      # FORCED : for the 2 s after a tail touch the rule turns up the body's muscle drive directly by (1 + TAIL_GAIN), not through any cell; TAIL_HOLD stops back-ups from starting in those 2 s
    if torch.is_tensor(tg) or tg > 0: g0 = s.st.setdefault('gm0', s.x_['gm'].clone()); s.x_['gm'] = g0 * (1 + tg * (k > 0).float())[:, None]
    s.hz(-s.kn('TAIL_HOLD', 3.) * (k > 0).float())      # KEPT 2026-12-22: quick sweep, start63 seed 7001, 10 touches, 24 worms: speeds up 0.93 of touches against 0.56 at sham moments (without the hold 0.70 against 0.65: chance back-ups cut the speed-up short)      # Chalfie 1985. FIX 2026-12-20 evening: the hand-wired forward drive is OFF (was 2). With the tail touch delivered to the touch cells only, no push (touchtest TAILSENSE=1, start66 5601), the brain AS BUILT speeds up on 0.89 of touches against 0.47 of sham moments, and the worm with the drive on 0.72 against 0.46: the real connections already do it and the rule only got in the way. The rule keeps one job: a tail touch ends a back-up. TAIL_FIX=2 restores the first draft
    if os.environ.get('TAIL_CANCEL') == '1': s.cancel = s.cancel | (k > 0)      # headtouch branch, 23 Dec: with the command-cell trigger on (ZTRIG), the hold above only lowers the CHANCE back-ups; the cell trigger still fired after a tail touch and the speed-up was lost (-0.15 over sham). This also blocks the cell trigger for the same 2 s. Tap (a18, runs later) lifts it again when front and tail are touched together

@ability
def a10_nose(s): s.trig(s.lv('nose') > TH['nose'], 'nose'); h = s.lv('harsh') > TH['harsh']; tl = s.lv('tail') > TH['tail']; s.trig(h & ~tl, 'harsh')      # second draft 2026-12-20 evening: a harsh push follows the touch rule (front half backs the worm up, rear half speeds it forward, as in the real animal as I remember it, to verify). The first draft backed up wherever the push landed and fought the tail rule's forward drive: 0 of 12 runs.

@ability
def a11_repel(s): d = s.lv('repel'); s.trig(d > TH['repel'], 'repel'); s.hz((4. * s.dev_('repel')).clamp(-3, 3))

@ability
def a12_gas(s): s.hz((float(os.environ.get('GAS_HZ', 15.)) * s.lv('co2')).clamp(-3, 3)); s.hz((2. * s.dev_('o2up')).clamp(-3, 3)); s.hz((2. * s.dev_('o2down')).clamp(-3, 3))      # co2 is already 'rising'; oxygen as a change against its recent level, either way out of the band

@ability
def a13_temp(s): s.hz((1. * s.lv('warm')).clamp(-3, 3))      # real worms track the temperature they were raised at; the model's sense gives only warming or cooling, so this draft only avoids warming. To be redone with a set point

@ability
def a14_light(s): s.trig(s.lv('light') > TH['light'], 'light')

@ability
def a15_scent(s):      # FIX PASS 2026-12-22, same numbers as before for the old settings. SCENT_MODE 0 = slow change minus fast change, rising only (the old default) | 1 = the level itself, as the CO2 rule (old SCENT_LV=1) | 2 = plain change against the recent average (old SCENT_FAST=0) | 3 = plain change, falling only
    e = os.environ; m0 = 1. if e.get('SCENT_LV') == '1' else (2. if float(e.get('SCENT_FAST', 1.)) <= 0 else 4.); mode = s.kn('SCENT_MODE', m0); mode = mode if torch.is_tensor(mode) else torch.full((s.B,), float(mode), device=s.dev)      # KEPT 2026-12-22: mode 4, 1 s average against 10 s average, strength 200
    tau = s.kn('SCENT_TAU', 10.); fast = s.kn('SCENT_FAST', 1.); fast = fast.clamp(min=.1) if torch.is_tensor(fast) else max(fast, .1)
    lvl = s.lv('scent'); ds = s.dev_('scent', tau); df = s.dev_('scent_fast_', fast, 'scent'); x = torch.where(mode == 4, ds - df, torch.where(mode == 1, lvl, torch.where(mode == 2, ds, torch.where(mode == 3, ds.clamp(max=0), (ds - df).clamp(min=0)))))      # mode 4 = slow change minus fast change, both ways: more back-ups while the scent rises, fewer while it falls
    s.hz((s.kn('SCENT_HZ', 200.) * x).clamp(-3, 3))

RIS = IDX(r'RIS$')
@ability
def a16_rest(s):
    f = s.st.get('onfood'); f = s.onfood() if f is None else f; q = ((s.hun < float(os.environ.get('REST_HUN', .3))) & (f > .5)).float(); s.st['rest'] = q; s.put(RIS, float(os.environ.get('REST_RIS', 2.)) * q)
    if os.environ.get('REST_CELLS') != '1': s.put(FWD, -1.5 * q); s.hz(-2. * q)      # REST_CELLS=1 (23 Dec, main session): the rule only switches RIS on (fullness is a state of the gut, not of a nerve cell); what RIS then does to the forward cells is left to NPL lines from RIS
    if os.environ.get('REST_CANCEL') == '1': s.cancel = s.cancel | (q > 0)      # 12:23 review, 23 Dec (default off, like TAIL_CANCEL): s.hz above lowers only the CHANCE back-ups; with the cell trigger at ZTRIG 2.5 (marginC) the full worm on food still backed up and lost row 16b on three boxes (speed 0.022-0.030 vs bar ~0.02). This also blocks the cell trigger while the worm rests

REAR = IDX(r'DB0[67]$|VB1[01]$|DA0[89]$|VA1[12]$'); REAR_V = IDX(r'VB1[01]$|VA1[12]$'); REAR_D = IDX(r'DB0[67]$|DA0[89]$'); DEF_V = float(os.environ.get('DEF_V', 1.))      # DEF_V > 0 (2026-12-21): drive the ventral rear cells and hold the dorsal ones down by DEF_V times the drive, so the rear BENDS; with both sides driven alike the muscles pull against each other (qwen/defdiag_REPORT.md)
DEFN = IDX(r'AVL$|DVB$')
@ability
def a17_defecate(s):
    c = s.st.setdefault('clock', 47. * torch.rand(s.B, device=s.dev, generator=s.gen)); c = c + DT3 * (s.hun < .9).float(); go = (c % 47.) < 1.; s.st['clock'] = c; q = float(os.environ.get('DEF_AMP', 1.5)) * (go & (s.back <= 0 if hasattr(s, 'back') else go)).float()
    if os.environ.get('DEF_CELLS') == '1': s.put(DEFN, q)      # DEF_CELLS=1 (23 Dec, main session): the gut clock (not a nerve cell in the real worm either) only drives AVL and DVB, the two real cells that carry the step; the rear bend is left to NPL lines from AVL+DVB
    elif DEF_V > 0: s.put(REAR_V, q); s.put(REAR_D, -DEF_V * q)
    else: s.put(REAR, q)

@ability
def a18_tap(s):
    fr, tl = s.st.get('fr'), s.st.get('tl')
    if fr is None: fr = s.lv('front') > TH['front']; tl = s.lv('tail') > TH['tail']
    both = fr & tl; s.trig(both, 'tap'); s.cancel = s.cancel & ~both

def wire_parse(a):      # one WIRE line -> (src, dst, strength, mode, floor, seconds); mode: L=LEVEL, T=TWO-WAY, F=FALLS only, S=SLOW (S<seconds>:<strength>), R=plain (rises only)
    if a.split('=')[1][:1] == 'S':      # SLOW mode S<seconds>:<strength>[@floor]: current = strength x (slow average m of the source cells' output over <seconds> s, minus the floor, clamped at 0)
        sec, _, st = a.split('=')[1][1:].partition(':'); return ([n for n in a.split('>')[0].split('+') if n in NM], [n for n in a.split('>')[1].split('=')[0].split('+') if n in NM], float(st.split('@')[0]), 'S', float(st.split('@')[1]) if '@' in st else None, float(sec))
    return ([n for n in a.split('>')[0].split('+') if n in NM], [n for n in a.split('>')[1].split('=')[0].split('+') if n in NM], float(a.split('=')[1].lstrip('LTFZ').split('@')[0]), a.split('=')[1][0] if a.split('=')[1][0] in 'LTFZ' else 'R', float(a.split('@')[1]) if '@' in a else None, None)
WIRE = [wire_parse(a) for a in os.environ.get('WIRE', '').split(';') if '>' in a]      # strength may start with L (LEVEL: current = strength x the source's output itself, for a lasting state such as being on food) or T (TWO-WAY: strength x rise or fall against the source's 30 s average); F (FALLS only, beyond WIRE_SD spreads: leaving food); S (SLOW: S<seconds>:<strength>, current = strength x the slow average of the source cells' output over <seconds> s, minus the floor, clamped at 0); plain = rises only. Names not among the 302 cells are dropped
DIAL = [(int(x.split(':')[0]), x.split(':')[1].split('=')[0], [float(v) for v in x.split('=')[1].split(',')]) for x in os.environ.get('DIAL', '').split(';') if ':' in x]; DIAL_G = int(os.environ.get('G', 8))      # DIAL (25 Dec, the owner: tune like dialing a radio): '<line number in WIRE, negative counts from the end>:g=v1,v2,..' (strength) or ':t=..' (the @ value): one run, a different value per worm; worm i gets value number (i mod G) mod n, so in the touch test every stimulus group holds every value. Several entries (';') turn together. Read with innate/touchtest.py, which prints one DIAL row per value
WIRE_G2 = os.environ.get('WIRE_G2') == '1'; WIRE_SD = float(os.environ.get('WIRE_SD', 0.)); WIRE_FLOOR = float(os.environ.get('WIRE_FLOOR', 0.))      # level wires act on the source's output minus WIRE_FLOOR, either sign: below the floor the target is held down (pumping off food)
@ability
def a20_wire(s):
    """NEURON MOVE 2026-12-22: hand-made stronger connections between named real cells, for abilities whose Python rule is switched off. WIRE='ALML+ALMR+AVM>AVDL+AVDR=2;PVDL+PVDR>AVAL+AVAR=1': the target cells get a current of gain x (mean output of the source cells above its own 30 s running average). Nothing happens when WIRE is empty. Scaffolding until the brain file carries per-connection strengths."""
    # Z (25 Dec): ALL-OR-NONE line, '=Z2@2.2': the full strength while the source cells' mean output is more than @x of its own spreads above its 30 s average, else nothing. The cell-side form of the Python trigger (which flips at ZTRIG spreads): a command cell that switches on instead of grading.
    for j, (src, dst, g, md, fl, sec) in enumerate(WIRE):      # fl: this line's own floor ('=L30@.2'); None = the common WIRE_FLOOR; sec: S-mode averaging window in seconds
        o = s.o[:, [NM.index(n) for n in src]].mean(1) if not WIRE_G2 else (s.o[:, [NM.index(n) for n in src]] * s.g2[:, [NM.index(n) for n in src]]).mean(1); a = s.st.get(('wire', j))      # WIRE_G2=1 (25 Dec, 21:23 review, LEARN-NPL): each source cell's output is scaled by its own learned gain g2, as its real synapses are (rb/worm.py line 54); g2 is 1 unless a lesson runs, so every innate check is unchanged
        a = o.clone() if a is None else a + (DT3 / 30.) * (o - a); s.st[('wire', j)] = a
        if DIAL:
            if 'dial' not in s.st: ix_ = (torch.arange(o.shape[0], device=o.device) % DIAL_G) % len(DIAL[0][2]); s.st['dial'] = {(jj % len(WIRE), f_): torch.as_tensor(vv, device=o.device, dtype=o.dtype)[ix_] for jj, f_, vv in DIAL}
            g = s.st['dial'].get((j, 'g'), g); fl = s.st['dial'].get((j, 't'), fl)
        v = s.st.get(('wv', j)); v = torch.full_like(o, 1e-4) if v is None else v + (DT3 / 30.) * ((o - a) ** 2 - v); s.st[('wv', j)] = v
        if ('wd', j) not in s.st: s.st[('wd', j)] = [NM.index(n) for n in dst]
        if md == 'S':      # SLOW (24 Dec): current = strength x (slow average m of the source cells' output over sec s, minus the floor, clamped at 0); m is this line's own state in s.st[('ws', j)]
            m = s.st.get(('ws', j)); m = o.clone() if m is None else m + (DT3 / sec) * (o - m); s.st[('ws', j)] = m
            s.put(s.st[('wd', j)], g * (m - (WIRE_FLOOR if fl is None else fl)).clamp(min=0))
        else:
            sd = WIRE_SD if (fl is None or md in 'LT') else fl      # 24 Dec: on a plain or F line '@x' is that line's own threshold in spreads ('=100@2')
            s.put(s.st[('wd', j)], g * (o - (WIRE_FLOOR if fl is None else fl) if md == 'L' else (o - a) if md == 'T' else (a - o - sd * v.sqrt()).clamp(min=0) if md == 'F' else ((o - a) > sd * v.sqrt()).float() if md == 'Z' else (o - a - sd * v.sqrt()).clamp(min=0)))      # WIRE_SD (22:05): only a rise of more than WIRE_SD of the source's own spreads passes, so the source's resting flutter no longer makes the command cells noisy (that is why plain WIRE lowered every score while it did raise AVD: front +0.24, harsh +0.44 at strength 1)
