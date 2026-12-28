"""innate/innate.py : the BUILT-IN back-up circuit . Hand-wired, not evolved, not learned, never a target of search.
brain.py and rb/ are not changed: InnateBrain adds current to cells through the same `inj` every experiment already uses.

What is wired, and after what in the real worm:
 1. TAIL RHYTHM. The backward motor cells nearest the tail (A cells whose muscles sit in the last TAILN joints) feel the bend of their own region with a NEGATIVE sign, while the backward
    command cells are on. This is the mirror of what worm.py already gives the head cells (SMD, RMD, SMB: own head bend, negative) and stands for the intrinsic rhythm of A motor neurons (Gao 2018).
    worm.py's A cells already feel the 5 joints BEHIND them (positive), so a rhythm at the tail is carried forward along the body as a tail-to-head wave.
 2. COMMAND LATCH. In the brains as built the backward command cells (AVA, AVD, AVE) are graded and never switch on by themselves (output about 0.22, never above 0.45). The latch gives them the
    all-or-none switch real command cells have: at any moment the switch can flip, on average RATE times a minute (hand-set, 2.0), and e-to-the-z times more readily when their mean output is z standard deviations above its own 30 s running average
    (z limited to -3..3). Real spontaneous reversals are such chance flips of the command cells. Once flipped, the back-up is held for LATCH_S seconds
    (backward cells driven, forward cells AVB and PVC held off), followed by REFR_S seconds in which no new one starts. The trigger is the worm's own command-cell activity; nothing outside the brain starts a back-up.
Strengths are constants written here by hand. They are not parameters of any search."""
import sys, os, re
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
from brain import *
from brain import AWCL_, AWCR_
import numpy as np, torch
TAILN = int(os.environ.get('TAILN', 7)); KT = float(os.environ.get('KT', 2.0)); AMP = float(os.environ.get('AMP', 2.0))
HOMEO = os.environ.get('HOMEO', ''); HO_N = int(1200); HO_G = float(os.environ.get('HO_G', 2.)); HO_MAX = float(os.environ.get('HO_MAX', 30.))
SPLIT = float(os.environ.get('SPLIT', 0.)); ZHAZ = float(os.environ.get('ZHAZ', 0.)); ZCELL = float(os.environ.get('ZCELL', 0.)); DIFF_PVC = os.environ.get('DIFF_PVC') == '1'; ZTRIG = float(os.environ.get('ZTRIG', 0.)); ZDIFF = float(os.environ.get('ZDIFF', 0.)); ZVETO = float(os.environ.get('ZVETO', 0.)); VETO_PVC = os.environ.get('VETO_PVC') == '1'; ZFWD = float(os.environ.get('ZFWD', 0.)); FWD_S = float(os.environ.get('FWD_S', 2.)); FWD_AMP = float(os.environ.get('FWD_AMP', 4.)); RATE = float(os.environ.get('RATE', 2.0)); SEEK = float(os.environ.get('SEEK', 0.)); TURN = float(os.environ.get('TURN_AMP', 0.)); TRIM = float(os.environ.get('TRIM', 0.)); TRIM_S = float(os.environ.get('TRIM_S', 20.)); TRIM_LOCAL = os.environ.get('TRIM_LOCAL') == '1'; TRIM_FREEZE = float(os.environ.get('TRIM_FREEZE', 0.)); REB = float(os.environ.get('REB', 4.)); REB_S = float(os.environ.get('REB_S', 2.)); TRIM_HEAD = float(os.environ.get('TRIM_HEAD', 0.)); TURN_S = float(os.environ.get('TURN_S', 2.0)); SMELL_S = 10.; SMELL_FLOOR = float(os.environ.get('SMELL_FLOOR', 0.25)); AVG_S = 30.; LATCH_S = float(os.environ.get('LATCH_S', 2.8)); REFR_S = float(os.environ.get('REFR_S', 3.0)); LATCH = os.environ.get('LATCH', '1') != '0'
TAU_FIX = os.environ.get('TAU_FIX') == '1'
FOOD_IN = [float(x) for x in os.environ['FOOD_IN'].split(',')] if os.environ.get('FOOD_IN') else None      # 26 Dec : FOOD_IN=fs,fd,fh switches on brain.py's SPEC 15 input (food at the nose drives NSM by fs*(1+fh*hunger)*pumping and the dopamine cells CEP/ADE/PDE by fd), which start63's file does not carry, so hunger reaches the receptor layer. Wired worms only; the plain arm stays as built
AOSC = [float(x) for x in os.environ['AOSC'].split(',')] if os.environ.get('AOSC') else None      # 27 Dec (outside advice, Gao 2018 eLife 29915: the A-class motor cells are local rhythm generators): AOSC=g,b,T,F gives every DA and VA cell a term of its own: current g x (output - F, not below 0) minus a slow variable w that follows b x the same with time T seconds. With b above g the cell swings by itself once it is driven past F. Wired worms only; branch nopy, never a setting of main
AVA_A = [float(x) for x in os.environ['AVA_A'].split(',')] if os.environ.get('AVA_A') else None      # 27 Dec: AVA_A=chem,gap,rect: AVA's chemical connections onto the A-class motor cells times chem, its electrical contacts with them times gap; rect=1 lets current pass those contacts only from the motor cell to AVA (Liu 2017, from memory): at rest AVA drains them, a depolarised AVA cannot push them electrically
NOSTRETCH = os.environ.get('NOSTRETCH', '')      # 26 Dec, ability 20 (body sense; pass rule in MAIN.md 16:58): NOSTRETCH=all cuts the worm's feeling of its own bend (kp, ka, kh, kd, fl = 0); NOSTRETCH=head cuts only the head cells' (kh). Wired worms only; a test switch, never a setting of main
REST_FIX = [c_ for c_ in os.environ.get('REST_FIX', '').split(',') if c_]; RF_N = 800; REST_AT = float(os.environ.get('REST_AT', .23)); RF_LOGIT = float(np.log(REST_AT / (1 - REST_AT)))
KOSET = os.environ.get('KOSET', '').split('|') if os.environ.get('KOSET') else []; KO_G = int(os.environ.get('G', 8))      # KOSET='|AVAL+AVAR|AVBL+AVBR' : one run, worm groups with different cells silenced (output held at 0 every step); worm i gets set number (i mod G) mod n; the first, empty, set is the intact worm
BACK_AT = float(os.environ.get('BACK_AT', 0.)); HAZ_CELLS = os.environ.get('HAZ_CELLS', ''); HAZ_GAIN = float(os.environ.get('HAZ_GAIN', 0.)); HAZ_FLOOR = float(os.environ.get('HAZ_FLOOR', 0.)); HAZ_MIN = float(os.environ.get('HAZ_MIN', -3.)); ZFLOOR = float(os.environ.get('ZFLOOR', 0.))      # 12:23 review 2026-12-24 (experiments/FOOD-BACKUPS): floor on the spread the cell trigger divides by, so flutter alone cannot reach ZTRIG; 0 = unchanged (1e-3)
ZEND = float(os.environ.get('ZEND', 0.)); END_CELLS = os.environ.get('END_CELLS', 'PVCL+PVCR'); END_HOLD = float(os.environ.get('END_HOLD', 2.))      # 8-hour review 2026-12-23, TAIL-END: see the ZEND block in tick()
BK = [i for i, n in enumerate(NM) if re.match(r'AV[ADE]', n)]; FWC = [i for i, n in enumerate(NM) if re.match(r'AVB|PVC', n)]
def tailfield():      # per cell, the signed mean bend of the last TAILN joints; nonzero only for A cells whose muscles sit there
    W = Z['W'][BWI]; R = Z['row'][BWI]; dv = Z['dv'][BWI]; P = np.zeros((N, NJ), 'f4')
    for i, n in enumerate(NM):
        w = W[:, i]
        if not w.sum() or not re.match(r'[DV]A\d', n): continue
        c = (w * R).sum() / w.sum(); sd = np.sign((w * dv).sum())
        if c >= NJ - TAILN: P[i, NJ - TAILN:] = sd / TAILN
    return P
PT = tailfield(); TAILCELLS = [NM[i] for i in np.flatnonzero(np.abs(PT).sum(1))]
TV = [i for i, n in enumerate(NM) if re.match(r'SMDV|RIV|VB0?[12]$', n)]; TD = [i for i, n in enumerate(NM) if re.match(r'SMDD', n)]      # ventral side driven, dorsal side held down, during the turn
DORS = [i for i, n in enumerate(NM) if re.match(r'D[AB]\d', n)]; VENT = [i for i, n in enumerate(NM) if re.match(r'V[AB]\d', n)]
def localfield():      # per excitatory motor cell, the signed mean bend of the joints within 2 of its own muscles' centre
    W = Z['W'][BWI]; R = Z['row'][BWI]; dv = Z['dv'][BWI]; P = np.zeros((N, NJ), 'f4'); q = np.arange(NJ)
    for i, n in enumerate(NM):
        w = W[:, i]
        if not w.sum() or not re.match(r'[DV][AB]\d|AS\d|SMD|SMB|RMD', n): continue
        c = (w * R).sum() / w.sum(); sd = np.sign((w * dv).sum()); m = np.abs(q - c) <= 2
        if m.sum(): P[i, m] = sd / m.sum()
    return P
PLOC = localfield()
RF_IX = [NM.index(c_) for c_ in REST_FIX]
class InnateBrain(Brain):
    def __init__(s, *a, kt=None, clamp=None, seek=None, turn=None, trim=None, **k):
        super().__init__(*a, **k)
        if getattr(s, 'abil', None) and float(os.environ.get('FOOD_AWA', 0)): s.SI = s.SI.clone(); s.SI[[KEY.index('smellA'), KEY.index('smellB')], :] += float(os.environ['FOOD_AWA']) * torch.as_tensor([n_ in ('AWAL', 'AWAR') for n_ in NM], device=s.dev).float()      # 27 Dec 20:00 : food smell into AWA too (a rise in either smell excites it); without this only AWC smells food. A test switch
        if getattr(s, 'abil', None) and os.environ.get('PCUT'): s.P = s.P * torch.as_tensor([not re.match(os.environ['PCUT'] + '$', n_) for n_ in NM], device=s.dev)[:, None]      # 27 Dec: these cells (regex) do not feel their bend; held-straight test only
        s.PT = torch.as_tensor(PT, device=s.dev); s.kt = torch.full((s.B, 1), KT, device=s.dev) if kt is None else torch.as_tensor(kt, device=s.dev).float()[:, None]
        s.on = torch.zeros(s.B, device=s.dev); s.refr = torch.zeros(s.B, device=s.dev); s.clamp = clamp; s.ext = None; s.nlatch = torch.zeros(s.B, device=s.dev); s.avg = torch.zeros(s.B, device=s.dev); s.var = torch.full((s.B,), 1e-2, device=s.dev); s.age = 0.; s.seek = SEEK if seek is None else seek; s.turn = TURN if turn is None else turn; s.trim = TRIM if trim is None else trim; s.tint = torch.zeros(s.B, device=s.dev); s.tloc = torch.zeros(s.B, NJ, device=s.dev); s.PL = torch.as_tensor(PLOC, device=s.dev); s.tleft = torch.zeros(s.B, device=s.dev); s.sm = None; s.sv = None; s.gen = torch.Generator(device=s.dev); s.gen.manual_seed(int(a[2]) + 777); s.iBK = torch.as_tensor(BK, device=s.dev); s.iFWC = torch.as_tensor(FWC, device=s.dev); s.iTV = torch.as_tensor(TV, device=s.dev); s.iTD = torch.as_tensor(TD, device=s.dev); s.iDORS = torch.as_tensor(DORS, device=s.dev); s.iVENT = torch.as_tensor(VENT, device=s.dev)
    def tick(s, M=None, learn=True):
        if KOSET:
            if not hasattr(s, 'ko_m'):
                s.ko_m = torch.ones_like(s.o); ix_ = (torch.arange(s.B, device=s.dev) % KO_G) % len(KOSET)
                for i_, c_ in enumerate(KOSET):
                    for n_ in [x for x in c_.split('+') if x in NM]: s.ko_m[ix_ == i_, NM.index(n_)] = 0
            s.o = s.o * s.ko_m
        bk = s.o[:, s.iBK].mean(1) if not SPLIT else s.o[:, [NM.index(n) for n in ('AVAL', 'AVAR', 'AVDL', 'AVDR')]].mean(1)      # SPLIT=1 (23 Dec 06:35, steer branch): two jobs for two cell groups. The touch trigger (and the plain back-up chance's z) reads AVA and AVD only; the steering senses are wired into AVE, and the back-up CHANCE follows AVE alone (below). With everything in one six-cell mean, steering currents either drowned touch or were too diluted to steer
        if s.clamp is not None: back = s.clamp      # worms x 1, 0 or 1: the experimenter holds the back-up (probe only)
        elif LATCH:
            quiet = (s.on <= 0) & (s.refr <= 0); a = DT3 / AVG_S; s.age += DT3
            if s.age < 2 * DT3: s.avg = bk.clone()
            dv = bk - s.avg; s.avg = torch.where(quiet, s.avg + a * dv, s.avg); s.var = torch.where(quiet, s.var + a * (dv * dv - s.var), s.var)      # running average and spread of the command cells, frozen while a back-up is held
            if ZDIFF > 0:      # NEURON MOVE 2026-12-22 21:45 (8-hour review): the cell trigger reads backward minus ZDIFF x forward command cells (AVA/AVD/AVE against AVB/PVC), its own running average and spread; tail touch drives PVC through PLM's contacts, front touch inhibits AVB/PVC. 0 = unchanged
                q_ = bk - ZDIFF * (s.o[:, [NM.index('PVCL'), NM.index('PVCR')]].mean(1) if DIFF_PVC else s.o[:, s.iFWC].mean(1))      # DIFF_PVC=1 (main session 21:58): PVC alone; front and harsh touch lower PVC (-0.17, -0.22), nose barely moves it
                if s.age < 2 * DT3 or not hasattr(s, 'qavg'): s.qavg = q_.clone(); s.qvar = torch.full_like(q_, 1e-2)
                dq_ = q_ - s.qavg; s.qavg = torch.where(quiet, s.qavg + a * dq_, s.qavg); s.qvar = torch.where(quiet, s.qvar + a * (dq_ * dq_ - s.qvar), s.qvar); zt_ = dq_ / s.qvar.sqrt().clamp(min=1e-3)
            else: zt_ = dv / s.var.sqrt().clamp(min=max(1e-3, ZFLOOR))
            if ZCELL > 0:      # NEURON MOVE 2026-12-22 21:45: the cell trigger also flips when ANY ONE backward command cell (AVA, AVD, AVE, left or right) rises ZCELL spreads above its own running average; front touch reaches mainly AVD, and the mean over six cells waters that down. 0 = off
                oc_ = s.o[:, s.iBK]
                if s.age < 2 * DT3 or not hasattr(s, 'cavg'): s.cavg = oc_.clone(); s.cvar = torch.full_like(oc_, 1e-2)
                dc_ = oc_ - s.cavg; qc_ = quiet[:, None]; s.cavg = torch.where(qc_, s.cavg + a * dc_, s.cavg); s.cvar = torch.where(qc_, s.cvar + a * (dc_ * dc_ - s.cvar), s.cvar)
                zt_ = torch.maximum(zt_, (dc_ / s.cvar.sqrt().clamp(min=1e-3)).max(1).values * (ZTRIG / ZCELL))
            if ZVETO > 0 or ZFWD > 0:      # NEURON MOVE 2026-12-22 21:40 (8-hour review): FORWARD VETO. The cell trigger may flip only while the forward command cells (AVB, PVC) are NOT above their own running average by ZVETO spreads (tail touch drives PVC through PLM; the forward and backward command cells hold each other off). 0 = off
                if not hasattr(s, 'iPVC'): s.iPVC = torch.as_tensor([i for i, n in enumerate(NM) if n.startswith('PVC')], device=s.dev)
                f_ = s.o[:, s.iPVC].mean(1) if VETO_PVC else s.o[:, s.iFWC].mean(1)      # VETO_PVC=1 (review 21:50): PVC alone; Qwen cmdresp: tail touch raises PVC +0.32 but AVB only +0.04
                if s.age < 2 * DT3 or not hasattr(s, 'favg'): s.favg = f_.clone(); s.fvar = torch.full_like(f_, 1e-2)
                df_ = f_ - s.favg; s.favg = torch.where(quiet, s.favg + a * df_, s.favg); s.fvar = torch.where(quiet, s.fvar + a * (df_ * df_ - s.fvar), s.fvar); s.zf_ = df_ / s.fvar.sqrt().clamp(min=1e-3); veto_ = (s.zf_ > ZVETO) if ZVETO > 0 else torch.zeros_like(dv, dtype=torch.bool)
            else: veto_ = torch.zeros_like(dv, dtype=torch.bool)
            zc = (dv / s.var.sqrt().clamp(min=1e-3)).clamp(-3, 3); haz = RATE / 60 * DT3 * torch.exp(zc - .5)      # chance of switching in this step: RATE a minute on average, higher when the command cells are above their own average (e to the z)
            if SPLIT:
                e_ = s.o[:, [NM.index('AVEL'), NM.index('AVER')]].mean(1)
                if not hasattr(s, 'eavg'): s.eavg = e_.clone(); s.evar = torch.full_like(e_, 1e-2)
                de_ = e_ - s.eavg; s.eavg = torch.where(quiet, s.eavg + a * de_, s.eavg); s.evar = torch.where(quiet, s.evar + a * (de_ * de_ - s.evar), s.evar); haz = haz * torch.exp((SPLIT * de_ / s.evar.sqrt().clamp(min=1e-3)).clamp(-3, 3) - (dv / s.var.sqrt().clamp(min=1e-3)).clamp(-3, 3))      # the chance follows AVE (SPLIT = how steeply) instead of AVA/AVD
            if s.seek != 0:      # 3: FOOD SEEKING, hand-wired. The two food-smell cells (AWCL for smell A, wired +; AWCR for smell B, wired - in this model) tell whether the smell at the nose is rising or falling. Falling smell makes the back-up switch flip more readily, rising smell less: the real worm's "pirouette" rule (Pierce-Shimomura 1999; AWC to AIB/AIY to the command cells, Gray 2005)
                sg = torch.stack([-s.o[:, AWCL_], -s.o[:, AWCR_]], 1)      # up = that smell rising. CORRECTED 2026-12-20 16:20: in this model BOTH cells go up when their smell FALLS (world.py gives smell A as -change into AWCL with weight +1, smell B as +change into AWCR with weight -1). The first version had AWCL the wrong way round, so the 15:36 diagnostic ran the rule correctly for smell-B worms and reversed for smell-A worms, in both the SEEK and ANTI arms.
                if s.sm is None: s.sm = sg.clone(); s.sv = torch.full_like(sg, 1e-4)
                ds = sg - s.sm; b_ = DT3 / SMELL_S; s.sm = s.sm + b_ * ds; s.sv = s.sv + (DT3 / AVG_S) * (ds * ds - s.sv); rise = (ds / s.sv.sqrt().clamp(min=SMELL_FLOOR)).clamp(-3, 3).sum(1).clamp(-3, 3)
                haz = haz * torch.exp(-s.seek * rise); s.rise = rise
            if getattr(s, 'hzmul', None) is not None: haz = haz * s.hzmul      # hooks for innate/abilities.py: other senses make the switch flip more or less readily,
            if HAZ_CELLS:      # 24 Dec 23:05 (search after food into cells): the chance of a back-up also follows the LEVEL of named cells above a floor (HAZ_GAIN x (their mean output - HAZ_FLOOR)); the rise-against-own-average readers above cannot see a drive that lasts minutes. Off by default (HAZ_CELLS empty): worm unchanged
                if not hasattr(s, 'hz_i'): s.hz_i = torch.as_tensor([NM.index(n) for n in HAZ_CELLS.split('+')], device=s.dev)
                haz = haz * torch.exp((HAZ_GAIN * (s.o[:, s.hz_i].mean(1) - HAZ_FLOOR)).clamp(HAZ_MIN, 3))      # HAZ_MIN=0 (25 Dec 10:55): the reader only ever RAISES the chance, so a worm whose cells sit at rest is exactly the main worm
            if ZHAZ > 0: haz = haz * torch.exp((ZHAZ * zt_).clamp(-3, 3))      # NEURON MOVE 2026-12-22 22:30: the CHANCE of a back-up follows the backward command cells themselves (ZHAZ x their rise in spreads above their own average). With a sense's Python rule off (OFF=a05,a12,a13,a15...), salt, CO2, temperature and scent can then steer only through the real connections from their sense cells to AVA, AVD, AVE. 0 = off
            start = (torch.rand(s.B, device=s.dev, generator=s.gen) < haz) & quiet & (s.age > AVG_S)
            if getattr(s, 'trigger', None) is not None: start = start | (s.trigger & quiet)      # or flip it at once (touch, harmful chemical, light),
            if ZTRIG > 0: start = start | ((zt_ > ZTRIG) & ~veto_ & quiet & (s.age > AVG_S))      # 2026-12-20 22:05, first step of moving the triggers into real connections: the switch also flips when the backward command cells themselves rise ZTRIG spreads above their own running average. With this on and the Python triggers off (OFF=a09,a10,...), a touch can only start a back-up through the real connections from the touch cells to AVA, AVD, AVE. Off by default (ZTRIG=0): the frozen worm is unchanged.
            if getattr(s, 'cancel', None) is not None: s.on = torch.where(s.cancel, torch.zeros_like(s.on), s.on); start = start & ~s.cancel      # or end a back-up (tail touch)
            if ZEND > 0:      # 8-hour review 2026-12-23 06:45 (experiments/TAIL-END/SPEC.md): the CELL version of the tail rule's cancel + hold. A fast (0.2 s) minus slow (2 s) trace of END_CELLS (default PVC, which PLM drives); when it rises ZEND of its own spread, a held back-up ends and none starts for END_HOLD s. 0 = off, worm unchanged
                if not hasattr(s, 'zn_i'): s.zn_i = torch.as_tensor([NM.index(n) for n in END_CELLS.split('+')], device=s.dev)
                zn_ = s.o[:, s.zn_i].mean(1)
                if not hasattr(s, 'zn_f'): s.zn_f = zn_.clone(); s.zn_s = zn_.clone(); s.zn_v = torch.full_like(zn_, 1e-4); s.zn_h = torch.zeros_like(zn_)
                s.zn_f = s.zn_f + (DT3 / .2) * (zn_ - s.zn_f); s.zn_s = s.zn_s + (DT3 / 2.) * (zn_ - s.zn_s); zd_ = s.zn_f - s.zn_s; s.zn_v = s.zn_v + (DT3 / AVG_S) * (zd_ * zd_ - s.zn_v)
                zgo_ = (zd_ / s.zn_v.sqrt().clamp(min=1e-4) > ZEND) & (s.age > AVG_S); s.zn_h = torch.where(zgo_, torch.full_like(s.zn_h, END_HOLD), s.zn_h - DT3)
                s.on = torch.where(zgo_, torch.zeros_like(s.on), s.on); start = start & ~(s.zn_h > 0)
            s.nlatch += start.float(); s.on = torch.where(start, torch.full_like(s.on, LATCH_S), s.on - DT3); s.refr = torch.where(start, torch.full_like(s.on, LATCH_S + REFR_S), s.refr - DT3); back = (s.on > 0).float()[:, None]
        elif BACK_AT > 0: back = (s.o[:, s.iBK].mean(1) > BACK_AT).float()[:, None]      # 25 Dec: with the Python block off (LATCH=0) the back-up state is READ from the backward command cells: on while their mean output is above BACK_AT. Nothing is pushed into them here (no trigger, no chance flip, no hold); the flag only lets the tail rhythm, the turn and the scoring know that the cells are on. Without it the tail rhythm never runs and no cell activity can reverse the body
        else: back = torch.zeros(s.B, 1, device=s.dev)
        I = s.z() if s.ext is None else s.ext.clone()
        if LATCH or s.clamp is not None: I[:, s.iBK] += AMP * back; I[:, s.iFWC] -= AMP * back      # 2: hold the command state
        if REB != 0:      # 2b, 2026-12-20 evening (fix for the slow crawl; scorecard): REBOUND. For REB_S seconds after a hold ends the forward command cells (AVB, PVC) get +REB and the backward ones -REB, so forward crawling restarts at once instead of 4 to 5 s later. A rule standing in for the rebound of a cell released from inhibition.
            pb = getattr(s, 'pb_', None); en = (pb > 0) & (back[:, 0] <= 0) if pb is not None else torch.zeros(s.B, dtype=torch.bool, device=s.dev); s.pb_ = back[:, 0].clone()
            s.rleft = torch.where(en, torch.full_like(back[:, 0], REB_S), getattr(s, 'rleft', torch.zeros_like(back[:, 0])) - DT3); rg = (s.rleft > 0).float()[:, None] * REB; I[:, s.iFWC] += rg; I[:, s.iBK] -= rg
        if ZFWD > 0 and hasattr(s, 'zf_'):      # NEURON MOVE 2026-12-22 21:55 (8-hour review): FORWARD BURST, the forward twin of the back-up latch. When the forward command cells (PVC alone with VETO_PVC=1) rise ZFWD spreads above their own average and no back-up is held, the forward command cells get +FWD_AMP (backward -FWD_AMP) for FWD_S seconds: tail touch -> PLM -> PVC -> faster forward crawl. 0 = off
            go_ = (s.zf_ > ZFWD) & (back[:, 0] <= 0) & (s.age > AVG_S) & (getattr(s, 'fleft', torch.zeros_like(back[:, 0])) <= -FWD_S)
            s.fleft = torch.where(go_, torch.full_like(back[:, 0], FWD_S), getattr(s, 'fleft', torch.zeros_like(back[:, 0])) - DT3); fg = ((s.fleft > 0) & (back[:, 0] <= 0)).float()[:, None] * FWD_AMP; I[:, s.iFWC] += fg; I[:, s.iBK] -= fg
        g = back      # the tail rhythm runs only while the back-up is held, so forward crawling is the unmodified brain
        I += -s.kt * g * ((s.body.curv() / 10) @ s.PT.T)      # 1: tail rhythm
        if s.turn != 0:      # 4: THE TURN AFTER A BACK-UP, hand-wired. For TURN_S seconds after the hold ends, the ventral head and neck motor cells (SMDV, RIV, and the first ventral B cells) are driven and the dorsal ones (SMDD) held down, so the head swings deep to the ventral side and the worm sets off in a new direction: the real worm's omega turn (Gray 2005: RIV, SMD)
            ended = (s.prevback > 0) & (back[:, 0] <= 0) if hasattr(s, 'prevback') else torch.zeros(s.B, dtype=torch.bool, device=s.dev)
            s.tleft = torch.where(ended, torch.full_like(s.tleft, TURN_S), s.tleft - DT3); tg = (s.tleft > 0).float()[:, None] * s.turn
            I[:, s.iTV] += tg; I[:, s.iTD] -= tg; s.prevback = back[:, 0].clone(); s.turning = tg[:, 0]
        if s.trim != 0:      # 5: HOLDING A STRAIGHT COURSE, hand-wired, PARTIAL. The brains as built carry a standing ventral bend and crawl in 3 to 4 mm circles (LOOKED_AT 8). A slow trim (TRIM_S seconds) adds up the body's average signed bend and leans the dorsal body motor cells (DB, DA) against the ventral ones (VB, VA) until the average is zero. On the diagnostic seed this widened the circles to 6 to 7 mm and did not stop them. A second form (one trim per joint, TRIM_LOCAL=1) ran away and stopped the crawl; it is kept only so the failure can be reproduced. A rule, not cells.
            if TRIM_HEAD != 0:      # third form, 2026-12-20 evening: trim on the measured turning of the course itself (the body axis's heading), not on the average bend. TRIM_HEAD is the sign and scale. A rule, not cells: a worm has no compass.
                q_ = s.body.pts(); ax_ = q_[:, 0] - q_[:, -1]; hd = torch.atan2(ax_[:, 1], ax_[:, 0]); d_ = torch.zeros_like(hd) if getattr(s, 'phd', None) is None else torch.atan2(torch.sin(hd - s.phd), torch.cos(hd - s.phd)); s.phd = hd
                s.tage = getattr(s, 'tage', 0.) + DT3
                if os.environ.get('TRIM_CONST'): s.tint = torch.full_like(s.tint, float(os.environ['TRIM_CONST']))      # 23 Dec (main session): ONE fixed number for every worm, no 60 s search: a standing difference in resting drive between the dorsal and ventral motor cells, a property of the cells
                elif TRIM_FREEZE <= 0 or s.tage <= TRIM_FREEZE: s.tint = (s.tint + TRIM_HEAD * d_ / TRIM_S).clamp(-8, 8)      # TRIM_FREEZE > 0: the trim is found in the first TRIM_FREEZE seconds of life and then held fixed, so it removes the standing bend but cannot fight later steering
                tb = (-s.trim * s.tint)[:, None]; I[:, s.iDORS] += tb; I[:, s.iVENT] -= tb
            elif TRIM_LOCAL: s.tloc = (s.tloc + DT3 / TRIM_S * s.body.curv().float()).clamp(-8, 8); I += -s.trim * (s.tloc @ s.PL.T)
            else: s.tint = (s.tint + DT3 / TRIM_S * s.body.curv().float().mean(1)).clamp(-8, 8); tb = (-s.trim * s.tint)[:, None]; I[:, s.iDORS] += tb; I[:, s.iVENT] -= tb
        if os.environ.get('KT_CELL'): I += -float(os.environ['KT_CELL']) * torch.sigmoid(10 * (s.o @ s.G.T - .5)) * ((s.body.curv() / 10) @ s.PT.T)      # 27 Dec, branch nopy: the tail A cells feel their own region's bend with the opposite sign (the form of the Python tail rhythm), but switched on by each cell's own contacts with the command cells (the brain's stretch gate), not by the Python back-up flag. A hand-set cell property; biology uncertain
        if getattr(s, 'ao_', False):
            if AOSC: x_ = (s.o[:, s.iO_] - AOSC[3]).clamp(min=0); I[:, s.iO_] += AOSC[0] * x_ - s.aw_; s.aw_ = s.aw_ + (AOSC[1] * x_ - s.aw_) * (DT3 / AOSC[2])
            if AVA_A and getattr(s, 'rp_', None) is not None: d_ = (s.v[:, s.rp_[1]] - s.v[:, s.rp_[0]]).clamp(min=0) * s.gj[:, s.rp_[2]]; I.index_add_(1, s.rp_[0], -d_); I.index_add_(1, s.rp_[1], d_)
        if getattr(s, 'extra', None) is not None: I = I + s.extra      # currents the other abilities put into named cells
        s.inj = I; s.back = back[:, 0]
        if NOSTRETCH and not hasattr(s, 'ns_') and getattr(s, 'abil', None):
            s.ns_ = 1; s.x_['kh'] = s.x_['kh'] * 0
            if NOSTRETCH == 'all': s.x_['kp'] = s.x_['kp'] * 0; s.x_['ka'] = s.x_['ka'] * 0; s.c['kd'] = s.c['kd'] * 0; s.c['fl'] = s.c['fl'] * 0
        if os.environ.get('KA_X') and not hasattr(s, 'kax_') and getattr(s, 'abil', None): s.kax_ = True; s.x_['ka'] = s.x_['ka'] * float(os.environ['KA_X'])      # 27 Dec, branch nopy: the brain's own stretch feeling of the A-class motor cells (each feels the joints behind it), times KA_X: the cell-side form of the Python tail rhythm. Wired worms only
        if os.environ.get('KP_X') and not hasattr(s, 'kpx_') and getattr(s, 'abil', None): s.x_['kp'] = s.x_['kp'] * float(os.environ['KP_X']); s.kpx_ = 1      # 27 Dec: strength of the forward (B) cells' feeling of the bend ahead (body sense test read slope 1.71 against the real .62)
        if (AOSC or AVA_A) and not hasattr(s, 'ao_') and getattr(s, 'abil', None):
            s.ao_ = True; iA_ = [i for i, n in enumerate(NM) if re.match(r'[DV]A\d', n)]; iO_ = [i for i, n in enumerate(NM) if re.match(os.environ.get('AOSC_CELLS', r'[DV]A\d'), n)]; s.iO_ = torch.as_tensor(iO_, device=s.dev); s.aw_ = torch.zeros(s.B, len(iO_), device=s.dev); iV_ = [NM.index('AVAL'), NM.index('AVAR')]; s.iA_ = torch.as_tensor(iA_, device=s.dev)      # AOSC_CELLS (regex, default all A-class): which cells carry the rhythm term, e.g. the tail ones only
            if AVA_A:
                tA_ = torch.as_tensor(iA_, device=s.dev); tV_ = torch.as_tensor(iV_, device=s.dev); m_ = torch.isin(s.fr, tV_) & torch.isin(s.to, tA_); s.g0 = s.g0.clone(); s.g0[..., m_] = s.g0[..., m_] * AVA_A[0]; s.W_ = s.g0 * s.s * s.h
                ga_A = torch.isin(s.ga, tA_) & torch.isin(s.gb, tV_); gb_A = torch.isin(s.gb, tA_) & torch.isin(s.ga, tV_); gm_ = ga_A | gb_A; s.gj = s.gj.clone(); s.gj[:, gm_] = s.gj[:, gm_] * AVA_A[1]; s.gs = s.z().index_add(1, s.ga, s.gj).index_add(1, s.gb, s.gj)
                s.rp_ = (torch.where(ga_A, s.ga, s.gb)[gm_], torch.where(ga_A, s.gb, s.ga)[gm_], gm_) if len(AVA_A) > 2 and AVA_A[2] else None; print('AVA_A', int(m_.sum()), 'chemical,', int(gm_.sum()), 'electrical contacts changed', flush=True)
        if FOOD_IN and 'fs' not in s.c and getattr(s, 'abil', None): s.c.update({k_: torch.full((s.B, 1), v_, device=s.dev) for k_, v_ in zip(('fs', 'fd', 'fh'), FOOD_IN)})
        if TAU_FIX and not hasattr(s, 'tf_'):      # 26 Dec : PLM and PVM take the front touch cell ALM's class slowness (w_tau 5 s and 21 s against 0.11 s made them saturate for 20 s after one touch); input gain left as built
            from live0 import CI as CI_, CLS as CLS_
            for c_ in ('PLML', 'PLMR', 'PVM'): i_ = NM.index(c_); s.tau[:, i_] = s.tau[:, i_] / s.w['w_tau'][:, int(CI_[i_])] * s.w['w_tau'][:, CLS_.index('ALM')]
            s.tf_ = 1
        ev_ = super().tick(M, learn)
        if REST_FIX and s.k <= RF_N:      # 26 Dec : cells that sit at full output all the time (PLM, PVM) get a normal resting level. Over seconds 10 to 20 of life the cell's own drive is averaged, then its threshold is set once so that this drive gives output REST_AT (default .23, where the front touch cell ALM rests). Nothing else of the cell changes
            if not hasattr(s, 'rf_'): s.rf_ = torch.zeros(s.B, len(RF_IX), device=s.dev); s.rfn_ = 0
            if s.k > RF_N // 2: s.rf_ += s.v[:, RF_IX]; s.rfn_ += 1
            if s.k == RF_N and s.rfn_:
                B_ = [getattr(sys.modules[c_.__module__], 'BETA') for c_ in type(s).__mro__ if hasattr(sys.modules.get(c_.__module__), 'BETA')][0]
                g_ = torch.broadcast_to(B_ * s.ln.exp(), s.v.shape)[:, RF_IX]; th_ = torch.broadcast_to(s.th, s.v.shape).clone(); th_[:, RF_IX] = s.rf_ / s.rfn_ - RF_LOGIT / g_; s.th = th_
        if HOMEO and s.k <= HO_N:      # 27 Dec 19:25 (signal check, sigcheck.py): cells whose drive never comes near their release threshold (AWA, AIY, AIZ, AIB, PDE) or that hardly answer (DVA) pass nothing on. Once, over seconds 10 to 30 of life,
            # the cell's own drive is averaged (mean and spread in time); then its threshold is set one spread above that mean and its steepness to HO_G per spread (never less steep than before, at most HO_MAX times). A cell property, no ability rule
            if not hasattr(s, 'ho_'): s.hx_ = [NM.index(c_) for c_ in HOMEO.split('+')]; s.ho_ = [torch.zeros(s.B, len(s.hx_), device=s.dev) for _ in (0, 1)]; s.hn_ = 0
            if s.k > HO_N // 3: v_ = s.v[:, s.hx_]; s.ho_[0] += v_; s.ho_[1] += v_ ** 2; s.hn_ += 1
            if s.k == HO_N and s.hn_:
                B_ = [getattr(sys.modules[c_.__module__], 'BETA') for c_ in type(s).__mro__ if hasattr(sys.modules.get(c_.__module__), 'BETA')][0]
                m_ = s.ho_[0] / s.hn_; sd_ = (s.ho_[1] / s.hn_ - m_ ** 2).clamp(min=1e-10).sqrt(); ln_ = torch.broadcast_to(s.ln, s.v.shape).clone(); l0_ = ln_[:, s.hx_]
                ln_[:, s.hx_] = (HO_G / sd_ / B_).log().clamp(min=l0_, max=l0_ + math.log(HO_MAX)); th_ = torch.broadcast_to(s.th, s.v.shape).clone(); th_[:, s.hx_] = m_ + sd_; s.th, s.ln = th_, ln_
        return ev_
