"""Runs and measures: scorecard.py <settings.npz> <seed> <free|food|grad|cue>. Prints one RESULT line."""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
A = sys.argv[:]
sys.argv = ['x']
from abilities import *
import innate as I_
BSENSE = os.environ.get('BSENSE') == '1'
PROBE = [c_ for c_ in os.environ.get('PROBE', '').split('+') if c_]
NOCUE_WIRE = os.environ.get('NOCUE_WIRE')
WIRE0 = list(sys.modules['abilities'].WIRE)
HUN0 = float(os.environ['HUN0']) if os.environ.get('HUN0') else None
f, seed, part = (A[1], int(A[2]), A[3])
dev = 'cuda'
W = int(os.environ.get('WN', 24 if part == 'free' else 48))
Z_ = np.load(HERE + '/' + f)
o = np.argsort(-Z_['s'])[:int(os.environ.get('TOPN', 1))]
C = {k: Z_[k][o][np.arange(W) % len(o)].copy() for k in Z_.files if k in ALLP or k in WIDE or k in ('ag', 'at')}
R = {}
wrap = lambda a: np.abs(np.degrees(np.arctan2(np.sin(a), np.cos(a))))
if part == 'grad':
    CUE = ('a05_salt', 'a12_gas', 'a13_temp', 'a15_scent', 'a20_wire')
    for arm in ('ALL', 'NOCUE', 'PLAIN'):
        if NOCUE_WIRE and arm == 'NOCUE':
            sys.modules['abilities'].WIRE = [wire_parse(a) for a in NOCUE_WIRE.split(';') if '>' in a]
            NOC = ','.join((x for x in Hatchling.ALL if x not in CUE or x == 'a20_wire'))
        else:
            sys.modules['abilities'].WIRE = WIRE0
            NOC = ','.join((x for x in Hatchling.ALL if x not in CUE))
        I_.LATCH = arm != 'PLAIN' and os.environ.get('LATCH', '1') != '0'
        w = Hatchling(C, dev, seed, abil='' if arm == 'PLAIN' else 'all' if arm == 'ALL' else NOC, kt=None if arm != 'PLAIN' else np.zeros(W, 'f4'))
        V = w.w_
        V.often = 0.0
        X = []
        for k in range(int(600.0 / DT3)):
            w.tick(learn=False)
            if k % 40 == 0 and k * DT3 >= 30:
                nose = w.body.nose()
                F_ = V.at(nose[:, None])
                X.append(torch.stack([F_[:, 4, 0], 0.04 + F_[:, 2, 0], F_[:, 3, 0], 20 + ((nose - SIZE / 2) * V.tdir).sum(-1)], 1).cpu().numpy())
        X = np.array(X)
        n1 = int(30 / (40 * DT3))
        n2 = int(120 / (40 * DT3))
        d = X[-n2:].mean(0) - X[:n1].mean(0)
        R[arm] = {k: dict(change=float(d[:, i].mean()), se=float(d[:, i].std() / W ** 0.5), start=float(X[:n1, :, i].mean())) for i, k in enumerate(('salt', 'co2', 'scent', 'temp'))}
        print(arm, json.dumps(R[arm]), flush=True)
    print('RESULT ' + json.dumps(dict(file=f, seed=seed, part=part, allon=True, **{'nocue_wire': NOCUE_WIRE} if NOCUE_WIRE else {}, **R)))
    sys.exit(0)
if part == 'cue':
    CUE = ('a05_salt', 'a12_gas', 'a13_temp', 'a15_scent', 'a20_wire')
    qq = (torch.arange(GR, device=dev) + 0.5) * DX
    for cue, fi, amp, sig in [c for c in (('co2', 2, 1.0, 10.0), ('scent', 3, 2.0, 6.0)) if os.environ.get('CUE_ONLY', c[0]) == c[0]]:
        hill = amp * torch.exp(-0.5 * ((qq[:, None] - SIZE / 2) ** 2 + (qq[None, :] - SIZE / 2) ** 2) / sig ** 2)
        for arm in ('ALL', 'NOCUE', 'PLAIN'):
            if NOCUE_WIRE and arm == 'NOCUE':
                sys.modules['abilities'].WIRE = [wire_parse(a) for a in NOCUE_WIRE.split(';') if '>' in a]
                NOC = ','.join((x for x in Hatchling.ALL if x not in CUE or x == 'a20_wire'))
            else:
                sys.modules['abilities'].WIRE = WIRE0
                NOC = ','.join((x for x in Hatchling.ALL if x not in CUE))
            I_.LATCH = arm != 'PLAIN' and os.environ.get('LATCH', '1') != '0'
            w = Hatchling(C, dev, seed, abil='' if arm == 'PLAIN' else 'all' if arm == 'ALL' else NOC, kt=None if arm != 'PLAIN' else np.zeros(W, 'f4'))
            V = w.w_
            V.often = 0.0

            def show(V=V, fi=fi, hill=hill):
                V.map = torch.cat([V.C.T @ V.hat @ V.C, V.food[:, None]], 1).clamp(min=0)
                V.map[:, fi] = hill
            V.food[:] = 0
            V.hat[:] = 0
            V.source = lambda: torch.zeros(W, 5, GR, GR, device=dev)
            FAR = torch.full((W, 1, 2), -500.0, device=dev)
            V.rep = FAR.repeat(1, 2, 1).clone()
            V.lamp = FAR.clone()
            V.tdir[:] = 0
            V.show = show
            V.show()
            V.av = {}
            X = []
            PO_ = []
            for k in range(int(600.0 / DT3)):
                w.tick(learn=False)
                if PROBE and arm == 'ALL' and (k % 40 == 0) and (k * DT3 >= 30):
                    PO_.append(w.o[:, [I_.NM.index(c_) for c_ in PROBE]].float().cpu().numpy())
                if k % 40 == 0 and k * DT3 >= 30:
                    nose = w.body.nose()
                    X.append(torch.stack([V.at(nose[:, None])[:, fi, 0], (nose - SIZE / 2).norm(dim=-1)], 1).cpu().numpy())
            if PROBE and arm == 'ALL':
                P_ = np.array(PO_)[1:]
                dl_ = np.diff(np.array(X)[:, :, 0], axis=0)
                lv_ = np.array(X)[1:, :, 0]
                up_, dn_ = (dl_ > 0.0001, dl_ < -0.0001)
                for i_, c_ in enumerate(PROBE):
                    print('PROBE', cue, c_, f'level rising {P_[:, :, i_][up_].mean():.3f} | falling {P_[:, :, i_][dn_].mean():.3f} | flat {P_[:, :, i_][~up_ & ~dn_].mean():.3f} | high level (top quarter) {P_[:, :, i_][lv_ >= np.quantile(lv_, 0.75)].mean():.3f} | low (bottom quarter) {P_[:, :, i_][lv_ <= np.quantile(lv_, 0.25)].mean():.3f} | corr with level {np.corrcoef(P_[:, :, i_].ravel(), lv_.ravel())[0, 1]:+.2f}', flush=True)
            X = np.array(X)
            n1 = int(30 / (40 * DT3))
            n2 = int(300 / (40 * DT3))
            d = X[-n2:].mean(0) - X[:n1].mean(0)
            R.setdefault(arm, {})[cue] = dict(change=float(d[:, 0].mean()), se=float(d[:, 0].std() / W ** 0.5), start=float(X[:n1, :, 0].mean()), end=float(X[-n2:, :, 0].mean()), dist_change=float(d[:, 1].mean()))
            print(cue, arm, json.dumps(R[arm][cue]), flush=True)
    print('RESULT ' + json.dumps(dict(file=f, seed=seed, part=part, allon=True, **{'nocue_wire': NOCUE_WIRE} if NOCUE_WIRE else {}, **R)))
    sys.exit(0)
for arm in ('ALL', 'PLAIN') if part == 'free' else ('ALL', 'PLAIN', 'ALLFLAT'):
    I_.LATCH = arm != 'PLAIN' and os.environ.get('LATCH', '1') != '0'
    w = Hatchling(C, dev, seed, abil='' if arm == 'PLAIN' else 'all', kt=None if arm != 'PLAIN' else np.zeros(W, 'f4'))
    V = w.w_
    V.often = 0.0
    if HUN0 is not None:
        w.hun[:] = HUN0
    if part == 'free':
        V.food[:] = 0
        V.hat[:] = 0
        V.source = lambda: torch.zeros(W, 5, GR, GR, device=dev)
        V.show()
        V.av = {}
        FAR = torch.full((W, 1, 2), -500.0, device=dev)
        V.rep = FAR.repeat(1, 2, 1).clone()
        V.lamp = FAR.clone()
    if arm == 'ALLFLAT':
        V.hat[:, :3] = 0
        V.source = lambda: torch.zeros(W, 5, GR, GR, device=dev)
        V.show()
        V.av = {}
    on0 = torch.tanh(2 * V.food.clone()) > 0.3
    j = torch.arange(W, device=dev)
    T0, T1 = (60.0, 360.0) if part == 'free' else (30.0, float(os.environ.get('FOOD_T', 600.0)))
    vel, WD, KB, HD, ON, CN, RB, GO, LW, PU, RS = ([], [], [], [], [], [], [], [], [], [], [])
    pc = None
    n0 = None
    PQ_ = []
    BS_ = []
    for k in range(int(T1 / DT3)):
        w.tick(learn=False)
        if k % 4 == 0 and k * DT3 >= T0:
            q = w.body.pts()
            ax = q[:, 0] - q[:, -1]
            c = q.mean(1)
            cu = w.body.curv().float()
            KB.append(cu)
            KB = KB[-WAVEBUF:]
            WD.append(wavedir_buf(KB).cpu().numpy())
            vel.append((((c - pc) * ax).sum(-1) / ax.norm(dim=-1).clamp(min=0.1) / 0.1).cpu().numpy() if pc is not None else np.zeros(W))
            pc = c
            HD.append(torch.atan2(ax[:, 1], ax[:, 0]).cpu().numpy())
            ON.append((w.on > 0 if I_.LATCH or not hasattr(w, 'back') else w.back > 0).cpu().numpy() if hasattr(w, 'on') else np.zeros(W, bool))
            CN.append(c.cpu().numpy())
            RB.append(cu[:, -5:].abs().mean(1).cpu().numpy())
            ck = w.st.get('clock')
            GO.append((ck % 47.0 < 1.0).cpu().numpy() if ck is not None else np.zeros(W, bool))
            nose = w.body.nose()
            nz = (nose / DX).long().clamp(0, GR - 1)
            LW.append(on0[j, nz[:, 0], nz[:, 1]].cpu().numpy())
            PU.append(w.pump.cpu().numpy().reshape(W))
            r_ = w.st.get('rest')
            RS.append(r_.cpu().numpy() if r_ is not None else np.zeros(W))
            if n0 is None:
                n0 = nose.clone()
            if BSENSE and arm == 'ALL':
                BS_.append(np.stack([cu.abs().mean(1).cpu().numpy(), w.o[:, I_.NM.index('DVA')].float().cpu().numpy()]))
            if PROBE and arm == 'ALL':
                PQ_.append(w.o[:, [I_.NM.index(c_) for c_ in PROBE]].half().cpu().numpy())
    vel, WD, HD, ON, CN, RB, GO, LW, PU, RS = map(np.array, (vel, WD, HD, ON, CN, RB, GO, LW, PU, RS))
    r = {}
    n = len(vel)
    mins = (T1 - T0) / 60
    d = np.diff(np.r_[np.zeros((1, W)), ON.astype(int)], axis=0)
    starts = [(i, x) for i, x in zip(*np.where(d == 1))]
    ends = {x: [] for x in range(W)}
    r['speed'] = float(vel.mean())
    r['fwd_wave'] = float(np.mean(WD == 1))
    r['backups_per_min'] = len(starts) / W / mins
    if True:
        nwv_, duw_, ivw_ = (0, [], [])
        vs_ = np.apply_along_axis(lambda x_: np.convolve(x_, np.ones(10) / 10, 'same'), 0, vel)
        rv_ = vs_ < -0.02
        du_, iv_, nrev_ = ([], [], 0)
        wst_ = np.zeros(vel.shape, bool)
        for x_ in range(W):
            e_ = np.diff(np.r_[0, rv_[:, x_].astype(int), 0])
            s0_, s1_ = (np.where(e_ == 1)[0], np.where(e_ == -1)[0])
            k_ = s1_ - s0_ >= 5
            s0_, s1_ = (s0_[k_], s1_[k_])
            rv_[:, x_] = False
            for a_, b_ in zip(s0_, s1_):
                rv_[a_:b_, x_] = True
            nrev_ += len(s0_)
            du_ += list((s1_ - s0_) * 0.1)
            iv_ += list(np.diff(s0_) * 0.1)
            wv_ = np.array([np.mean(WD[a_:b_, x_] == -1) >= 0.5 for a_, b_ in zip(s0_, s1_)], bool)
            nwv_ += int(wv_.sum())
            wst_[s0_[wv_], x_] = True
            duw_ += list(((s1_ - s0_) * 0.1)[wv_])
            ivw_ += list(np.diff(s0_[wv_]) * 0.1)
        r['revbody'] = dict(waved_per_min=nwv_ / W / mins, waved_dur_median=float(np.median(duw_)) if duw_ else None, waved_next_median=float(np.median(ivw_)) if ivw_ else None, per_min=nrev_ / W / mins, dur_median=float(np.median(du_)) if du_ else None, dur_mean=float(np.mean(du_)) if du_ else None, next_median=float(np.median(iv_)) if iv_ else None, back_wave=float(np.mean(WD[rv_] == -1)) if rv_.any() else None, share_backing=float(rv_.mean()), speed_backing=float(vel[rv_].mean()) if rv_.any() else None, speed_forward=float(vel[~rv_].mean()))
        print('REVBODY', part, arm, json.dumps({k_: round(v_, 3) if v_ is not None else None for k_, v_ in r['revbody'].items()}), flush=True)
    if PROBE and arm == 'ALL':
        P_ = np.array(PQ_).astype('f4')
        met_ = np.maximum.accumulate(LW, 0)
        left_ = met_ & ~LW
        tl_ = np.zeros(LW.shape)
        for i_ in range(1, len(LW)):
            tl_[i_] = np.where(LW[i_], 0, tl_[i_ - 1] + 0.1)
        early_ = left_ & (tl_ <= 60)
        late_ = left_ & (tl_ > 60)
        never_ = ~met_
        trn_ = np.abs(np.angle(np.exp(1j * np.diff(HD, axis=0, prepend=HD[:1]))))
        for i_, c_ in enumerate(PROBE):
            x_ = P_[:, :, i_]
            f_ = lambda m_: f'{x_[m_].mean():.3f}' if m_.any() else '  -  '
            print('PROBE', part, c_, f'all {x_.mean():.3f} | backing {f_(ON)} | not backing {f_(~ON)} | on food {f_(LW)} | first 60 s after leaving {f_(early_)} | later after leaving {f_(late_)} | never met food {f_(never_)} | corr with turning {np.corrcoef(x_.ravel(), trn_.ravel())[0, 1]:+.2f}', flush=True)
        print('PROBE', part, f"rear bend (mean abs curvature of the last 5 joints): backing {(RB[ON].mean() if ON.any() else 0):.2f} | not backing {RB[~ON].mean():.2f} | in the clock's second {(RB[GO].mean() if GO.any() else 0):.2f} | all {RB.mean():.2f}", flush=True)
        print('PROBE', part, 'share of samples: on food', f'{LW.mean():.2f} first 60 s after leaving {early_.mean():.2f} later {late_.mean():.2f} never met {never_.mean():.2f}; backing share there: {(ON[LW].mean() if LW.any() else 0):.2f} {(ON[early_].mean() if early_.any() else 0):.2f} {(ON[late_].mean() if late_.any() else 0):.2f} {(ON[never_].mean() if never_.any() else 0):.2f}', flush=True)
    if BSENSE and arm == 'ALL':
        b_ = np.array(BS_)
        bd_, dv_ = (b_[:, 0].ravel(), b_[:, 1].ravel())
        hi_, lo_ = (bd_ >= np.quantile(bd_, 0.75), bd_ <= np.quantile(bd_, 0.25))
        print('BSENSE', part, json.dumps(dict(dva_most_bent=float(dv_[hi_].mean()), dva_least_bent=float(dv_[lo_].mean()), diff=float(dv_[hi_].mean() - dv_[lo_].mean()), corr=float(np.corrcoef(bd_, dv_)[0, 1]), bend_mean=float(bd_.mean()))), flush=True)
    vs1_ = np.linalg.norm(CN[10:] - CN[:-10], axis=-1)
    r['still_share'] = float((vs1_ < 0.02).mean())
    r['speed_moving'] = float(vs1_[vs1_ >= 0.02].mean()) if (vs1_ >= 0.02).any() else 0.0
    r['still_worms'] = float(((vs1_ < 0.02).mean(0) > 0.5).mean())
    if part == 'food' and len(LW) == len(CN):
        f_ = LW[5:5 + len(vs1_)].astype(bool)
        r['abs_speed_on'] = float(vs1_[f_].mean()) if f_.any() else None
        r['still_on'] = float((vs1_[f_] < 0.02).mean()) if f_.any() else None
        r['abs_speed_off'] = float(vs1_[~f_].mean())
        r['still_off'] = float((vs1_[~f_] < 0.02).mean())
    print('STILL', part, arm, f"still {r['still_share']:.2f} speed when moving {r['speed_moving']:.3f} worms still over half the time {r['still_worms']:.2f}", flush=True)
    if part == 'free':
        C2 = CN[::20]
        path = np.linalg.norm(np.diff(C2, axis=0), axis=-1).sum(0)
        net = np.linalg.norm(C2[-1] - C2[0], axis=-1)
        r['straightness'] = float(np.median(net / np.maximum(path, 1e-06)))
        r['start_to_end_mm'] = float(np.median(net))
        r['path_mm'] = float(np.median(path))
        rst, rec = ([], [])
        for x in range(W):
            idx = np.where(ON[:, x])[0]
            cuts = [0] + [i for i in idx] + [n]
            prev = -60
            for i in list(idx) + [n]:
                a0 = prev + 60
                if i - a0 >= 200:
                    seg = CN[a0:i:20, x]
                    pth = np.linalg.norm(np.diff(seg, axis=0), axis=-1).sum()
                    rst.append(np.linalg.norm(seg[-1] - seg[0]) / max(pth, 1e-06))
                prev = i
        for i, x in starts:
            e = i
            while e < n and ON[e, x]:
                e += 1
            if e + 40 < n and (not ON[e:e + 40, x].any()):
                rec.append(np.mean(WD[e + 10:e + 40, x] == 1))
        r.update(run_straightness=float(np.median(rst)) if rst else None, n_runs=len(rst), recovery_fwd_wave=float(np.mean(rec)) if rec else None)
        hw, hv, turn, sham = ([], [], [], [])
        for i, x in starts:
            e = i
            while e < n and ON[e, x]:
                e += 1
            if e - i > 12:
                hw.append(np.mean(WD[i + 10:e, x] == -1))
                hv.append(vel[i + 10:e, x].mean())
            if i >= 20 and e + 60 < n:
                turn.append(wrap(HD[e + 60, x] - HD[i - 20, x]))
        rs = np.random.RandomState(seed)
        busy = np.zeros((n, W), bool)
        for i, x in starts:
            busy[max(0, i - 150):i + 250, x] = True
        for _ in range(4000):
            i, x = (rs.randint(20, n - 110), rs.randint(W))
            if not busy[i - 20:i + 110, x].any():
                sham.append(wrap(HD[i + 88, x] - HD[i - 20, x]))
        r.update(hold_back_wave=float(np.mean(hw)) if hw else None, hold_speed=float(np.mean(hv)) if hv else None, n_holds=len(hw), turn_deg=float(np.median(turn)) if turn else None, turn_sham_deg=float(np.median(sham)) if sham else None, n_turn=len(turn), n_sham=len(sham))
        g = GO & ~ON
        later = np.roll(g, 50, axis=0)
        later[:50] = False
        r.update(defec_rear_bend=float(RB[g].mean()) if g.any() else None, defec_rear_bend_5s_later=float(RB[later & ~ON].mean()) if later.any() else None, defec_events=int((np.diff(g.astype(int), axis=0) == 1).sum()))
    else:

        def dist(p):
            out = []
            for i in range(W):
                m = on0[i].nonzero().float()
                c = (m + 0.5) * DX
                out.append(((c - p[i][None]) ** 2).sum(-1).min().sqrt() if len(c) else torch.tensor(float('nan'), device=dev))
            return torch.stack(out).cpu().numpy()
        far = dist(n0) > 3.0
        reached = LW.any(0)
        fwd = ~ON
        if os.environ.get('SAVE'):
            k8 = np.where(far)[0][:8]
            np.savez_compressed(os.environ['SAVE'] + f'_{arm}.npz', cn=CN[::10][:, k8].astype('f4'), n0=n0.cpu().numpy()[k8], lawn=on0[k8].cpu().numpy(), reached=reached[k8], idx=k8, dx=DX)
        r.update(far_n=int(far.sum()), far_reached=float(reached[far].mean()) if far.any() else None, time_on_food=float(LW.mean()), speed_on=float(vel[LW & fwd].mean()) if (LW & fwd).any() else None, speed_off=float(vel[~LW & fwd].mean()), pump_on=float(PU[LW].mean()) if LW.any() else None, pump_off=float(PU[~LW].mean()), rest_share=float(RS.mean()), rest_on_food=float(RS[LW].mean()) if LW.any() else None, hunger_end=float(w.hun.mean().item()))
        met = np.maximum.accumulate(LW, axis=0)
        since = np.full((n, W), 1000000000.0)
        for x in range(W):
            last = -1000000000.0
            for i in range(n):
                if LW[i, x]:
                    last = i
                since[i, x] = (i - last) / 10.0
        st = d == 1
        a = ~LW & met & (since <= 120)
        b = ~LW & ~met
        r.update(backups_after_leaving=float(st[a].sum() / max(a.sum(), 1) * 600) if a.any() else None, backups_never_met=float(st[b].sum() / max(b.sum(), 1) * 600) if b.any() else None, after_leaving_s=float(a.sum() / 10.0), waved_after_leaving=float(wst_[a].sum() / max(a.sum(), 1) * 600) if a.any() else None, waved_never_met=float(wst_[b].sum() / max(b.sum(), 1) * 600) if b.any() else None)
    R[arm] = r
    print(arm, json.dumps(r), flush=True)
print('RESULT ' + json.dumps(dict(file=f, seed=seed, part='sated' if HUN0 is not None else part, hun0=HUN0, allon=True, fired={k: int(v) for k, v in w.fired.items()} if hasattr(w, 'fired') else {}, **R)))
