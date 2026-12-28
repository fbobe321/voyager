"""innate/touchtest.py <npz> <seed> : the escape responses of the hand-wired worm, tested. Prints one line 'RESULT {json}'.
Abilities on: back-up switch, gentle touch (9), nose and harsh touch (10), harmful chemical (11), light (14), tap (18). Everything else off, so only these are judged.
Plate: bare, quiet (no chance touches, repellent spot and lamp parked far away). 48 worms, 6 groups of 8, each group gets ONE kind of stimulus, every 20 s, 9 times, from 60 s:
  front  gentle touch at 0.2 of the body        tail   gentle touch at 0.8        nose   touch at the tip        harsh  a 12 uN push mid-body
  repel  the repellent spot put under the nose for 1 s        light  the lamp put over the nose for 1 s
Arms on the same seed: WIRED (abilities on) and PLAIN (brain as built, no hand wiring). SHAM = the same moments in the same worms' own run 10 s after each stimulus (nothing applied).
Per stimulus: 'backs' = the body centre moves tail-first by more than 0.02 mm/s on average from 0.5 to 2.5 s after onset AND the wave runs tail to head on at least a third of those samples (TWAVE test).
For tail touch the response is forward speed in that window above the 2 s before by 0.02 mm/s, and no back-up."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); A = sys.argv[:]; sys.argv = ['x']
from abilities import *
import innate as I_
# TAP=1 (2026-12-20 evening, the owner: score all 18): a seventh group gets a tap = the front touch AND, written into the sense signal by this script, the same signal on the tail touch cells at the same moment. The plate itself cannot touch two places at once; the plate code is not changed
# HARSH_AT: where on the body the harsh push lands (0 head, 1 tail; .5 in the first runs, which the plate reads as the rear half). TAILSENSE=1: the tail touch is delivered to the tail touch cells only (signal 0.9 for 0.5 s), with NO push on the body, so a speed-up cannot be the push itself
SCAN = os.environ.get('SCAN') == '1'
PROBE = [c_ for c_ in os.environ.get('PROBE', '').split(',') if c_]
f, seed = A[1], int(A[2]); G = int(os.environ.get('G', 8)); DIAL = os.environ.get('DIAL', '') or ('0:ko=' + ','.join(k or 'intact' for k in os.environ['KOSET'].split('|')) if os.environ.get('KOSET') else ''); TAP = os.environ.get('TAP') == '1'; HARSH_AT = float(os.environ.get('HARSH_AT', .5)); TAILSENSE = os.environ.get('TAILSENSE') == '1'; KINDS = ['front', 'tail', 'nose', 'harsh', 'repel', 'light'] + (['tap'] if TAP else []); W = G * len(KINDS); dev = 'cuda'
Z_ = np.load(HERE + '/' + f); o = np.argsort(-Z_['s'])[:int(os.environ.get('TOPN', 1))]; C = {k: Z_[k][o][np.arange(W) % len(o)].copy() for k in Z_.files if k in ALLP or k in WIDE or k in ('ag', 'at')}
grp = torch.arange(W, device=dev) // G; R = {}; SAVE = os.environ.get('SAVE'); PTS = []      # SAVE=<file>: also keep the WIRED worms' body points, 55 to 110 s (first three stimuli at 60, 80, 100 s), for looking; scoring is untouched
for arm in (('WIRED',) if DIAL else ('WIRED', 'PLAIN')):      # DIAL (25 Dec): one value per worm of the dialled NPL line(s), see abilities.py; the plain arm is skipped and one row per value is printed
    I_.LATCH = arm == 'WIRED' and os.environ.get('LATCH', '1') != '0'; w = Hatchling(C, dev, seed, abil=('all' if os.environ.get('ALLON') == '1' else 'a02_backup,a09_touch,a10_nose,a11_repel,a14_light,a18_tap') if arm == 'WIRED' else '', off=('scent', 'warm'), share=1, kt=None if arm == 'WIRED' else np.zeros(W, 'f4'))
    V = w.w_; V.often = 0.; V.food[:] = 0; V.hat[:] = 0; V.source = lambda: torch.zeros(W, 5, GR, GR, device=dev); V.show(); V.av = {}; FAR = torch.full((W, 1, 2), -500., device=dev); V.rep = FAR.repeat(1, 2, 1).clone(); V.lamp = FAR.clone()
    TS = [False]
    if TAP or TAILSENSE:
        _sense = V.sense
        def sense2(*a_, **k_):
            S_, ev_ = _sense(*a_, **k_); m_ = (grp == 6).float(); S_['tail'] = torch.maximum(S_['tail'], m_ * S_['front'])
            if TAILSENSE and TS[0]: S_['tail'] = torch.maximum(S_['tail'], .9 * (grp == 1).float())
            return S_, ev_
        V.sense = sense2
    SC_ = {}
    PACC = {c_: [torch.zeros(W, device=dev) for _ in range(3)] for c_ in PROBE}; PN = [0, 0, 0]
    vel, WD, KB = [], [], []; pc = None; T = 60 + 20 * 9 + 12
    for k in range(int(T / DT3)):
        t = k * DT3; ph = (t - 60) % 20
        if t >= 60 and t < 60 + 20 * 9:
            if abs(ph) < DT3 / 2:      # onset
                V.left = torch.where((grp < 4) | (grp == 6), torch.full_like(V.left, .5), V.left); V.where = torch.tensor([.2, .8, .03, HARSH_AT, 0, 0, .2], device=dev)[grp]; V.force = torch.tensor([3., 0. if TAILSENSE else 3., 3., 12., 0, 0, 3.], device=dev)[grp]
            TS[0] = ph < .5
            nose = w.body.nose()
            if ph < 1.: V.rep = torch.where((grp == 4)[:, None, None], nose[:, None].repeat(1, 2, 1), FAR.repeat(1, 2, 1)); V.lamp = torch.where((grp == 5)[:, None, None], nose[:, None], FAR)
            else: V.rep = FAR.repeat(1, 2, 1).clone(); V.lamp = FAR.clone()
        w.tick(learn=False)
        if SCAN and 30 <= t < 60:      # 26 Dec: resting scan of all cells (no stimulus yet): mean and spread over time of every cell's output
            if 'n' not in SC_: SC_.update(n=0, a=torch.zeros_like(w.o), b=torch.zeros_like(w.o))
            SC_['n'] += 1; SC_['a'] += w.o; SC_['b'] += w.o ** 2
        if PROBE and t >= 60 and t < 60 + 20 * 9:      # 26 Dec diagnostic: mean output of the named cells per stimulus group, in the 3 s before a stimulus, the first second of it and seconds 1 to 3
            wn_ = 0 if ph >= 17 else 1 if ph < 1 else 2 if ph < 3 else None
            if wn_ is not None:
                for c_ in PROBE: PACC[c_][wn_] += w.o[:, I_.NM.index(c_)]
                PN[wn_] += 1
        if DIAL:      # for the dial rows: share of time the back-up state is on, mean and highest output of the backward command cells
            ob_ = w.o[:, w.iBK].mean(1); bf_ = getattr(w, 'back', torch.zeros_like(ob_))
            if k == 0: ACC = [torch.zeros_like(ob_), torch.zeros_like(ob_), torch.zeros_like(ob_)]
            ACC[0] += bf_; ACC[1] += ob_; ACC[2] = torch.maximum(ACC[2], ob_)
        if k % 4 == 0:
            q = w.body.pts(); ax = q[:, 0] - q[:, -1]; c = q.mean(1)
            vel.append((((c - pc) * ax).sum(-1) / ax.norm(dim=-1).clamp(min=.1) / .1).cpu().numpy() if pc is not None else np.zeros(W)); pc = c
            if SAVE and arm == 'WIRED' and 55 <= t < 110: PTS.append(q.half().cpu().numpy())
            cu = w.body.curv().float(); KB.append(cu); KB = KB[-WAVEBUF:]; WD.append(wavedir_buf(KB).cpu().numpy())
    vel, WD = np.array(vel), np.array(WD); out = {}
    for gi, kind in enumerate(KINDS):
        ws = slice(gi * G, gi * G + G); r = {}
        for lab, off in (('stim', 0.), ('sham', 10.)):
            bk, fw, dv, tf_, rw_, vv_, ws_, wf_ = [], [], [], [], [], [], [], []
            for n in range(9):
                i0 = int(round((60 + 20 * n + off) * 10)); a, b = i0 + 5, i0 + 25; v1 = vel[a:b, ws].mean(0); v0 = vel[i0 - 20:i0, ws].mean(0); back = (v1 < -.02) & ((WD[a:b, ws] == -1).mean(0) >= 1 / 3)
                bk.append(back); fw.append((v1 - v0 > .02) & ~back); dv.append(v1 - v0); tf_.append(v1 < -.02); rw_.append((WD[a:b, ws] == -1).mean(0) >= 1 / 3); vv_.append(v1); ws_.append([float((WD[i0 + x_:i0 + y_, ws] == -1).mean()) for x_, y_ in ((0, 5), (5, 15), (15, 25), (25, 45))]); wf_.append([float((WD[i0 + x_:i0 + y_, ws] == 1).mean()) for x_, y_ in ((0, 5), (5, 15), (15, 25), (25, 45))])
            r[lab] = dict(backs=float(np.mean(bk)), speeds_up=float(np.mean(fw)), dv=float(np.mean(dv)), tailfirst=float(np.mean(tf_)), revwave=float(np.mean(rw_)), v1=float(np.mean(vv_)), wave_back=[round(float(x_), 3) for x_ in np.mean(ws_, 0)], wave_fwd=[round(float(x_), 3) for x_ in np.mean(wf_, 0)])      # wave_back / wave_fwd: share of samples with the wave running tail-to-head / head-to-tail in 0-0.5, 0.5-1.5, 1.5-2.5, 2.5-4.5 s after onset      # 26 Dec: the two halves of the back-up test separately (moves tail-first; wave reversed) and the mean speed in the window
        out[kind] = r
    R[arm] = out
    if SCAN and SC_:
        m_ = (SC_['a'] / SC_['n']); sd_ = ((SC_['b'] / SC_['n'] - m_ ** 2).clamp(min=0) ** .5).mean(0).cpu().numpy(); m_ = m_.mean(0).cpu().numpy()
        print('SCAN', arm, 'stuck high (mean > .97, spread < .02):', ' '.join(f"{I_.NM[i]} {m_[i]:.2f}" for i in np.argsort(-m_) if m_[i] > .97 and sd_[i] < .02), flush=True)
        print('SCAN', arm, 'high (mean .90 to .97):', ' '.join(f"{I_.NM[i]} {m_[i]:.2f}" for i in np.argsort(-m_) if .9 < m_[i] <= .97), flush=True)
        print('SCAN', arm, 'silent (mean < .01):', ' '.join(I_.NM[i] for i in np.argsort(m_) if m_[i] < .01), flush=True)
    if PROBE:
        for c_ in PROBE: print('PROBE', arm, c_, ' | '.join(f"{kind} " + ' '.join(f"{float((PACC[c_][i_][torch.arange(W, device=dev) // G == gi]).mean() / max(PN[i_], 1)):.2f}" for i_ in range(3)) for gi, kind in enumerate(KINDS)), '(before, first s, s 1-3)', flush=True)
    if DIAL:
        vals = [x.split('=')[1].split(',') for x in DIAL.split(';') if ':' in x]; nv = len(vals[0]); pos = np.arange(W) % G % nv
        for vi in range(nv):
            cells = []
            for gi, kind in enumerate(KINDS):
                m = (np.arange(W) // G == gi) & (pos == vi); rr = {}
                for lab, off in (('stim', 0.), ('sham', 10.)):
                    bk, dv = [], []
                    for n in range(9):
                        i0 = int(round((60 + 20 * n + off) * 10)); a, b = i0 + 5, i0 + 25; v1 = vel[a:b, m].mean(0); v0 = vel[i0 - 20:i0, m].mean(0); bk.append((v1 < -.02) & ((WD[a:b, m] == -1).mean(0) >= 1 / 3)); dv.append(v1 - v0)
                    rr[lab] = (float(np.mean(bk)), float(np.mean(dv)))
                cells.append(f"{kind} {rr['stim'][0]:.2f}" + (f" dv{rr['stim'][1] - rr['sham'][1]:+.2f}" if kind == 'tail' else ''))
            mm = pos == vi; sham = float(np.mean([((vel[int((70 + 20 * n) * 10) + 5:int((70 + 20 * n) * 10) + 25, mm].mean(0) < -.02) & ((WD[int((70 + 20 * n) * 10) + 5:int((70 + 20 * n) * 10) + 25, mm] == -1).mean(0) >= 1 / 3)).mean() for n in range(9)]))
            print('DIAL ' + ' / '.join(v[vi] for v in vals) + ' | ' + ' | '.join(cells) + f' | sham {sham:.2f} | speed 20-60 s {float(vel[200:600, mm].mean()):.3f} | back on {float(ACC[0].cpu().numpy()[mm].mean() / (k + 1)):.3f} of the time | command cells mean {float(ACC[1].cpu().numpy()[mm].mean() / (k + 1)):.2f} max {float(ACC[2].cpu().numpy()[mm].mean()):.2f} | n {int(m.sum())} x 9', flush=True)
    print(arm, ' | '.join(f"{k}: backs {v['stim']['backs']:.2f} (sham {v['sham']['backs']:.2f}), speeds up {v['stim']['speeds_up']:.2f} (sham {v['sham']['speeds_up']:.2f})" for k, v in out.items()), flush=True)
if SAVE: np.savez_compressed(SAVE, pts=np.array(PTS), t0=55., dt=.1, kinds=KINDS, G=G, vel=vel, wd=WD)
print('RESULT ' + json.dumps(dict(file=f, seed=seed, TH=TH, allon=os.environ.get('ALLON') == '1', part='touch', harsh_at=HARSH_AT, tailsense=TAILSENSE, **R)))
