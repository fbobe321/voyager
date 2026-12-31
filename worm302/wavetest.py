"""Which way does the body wave run? Test on the last frames of the body bend; a rigid body fails it."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
TW_W = 20
TW_LO = 4
TW_HI = 20
TW_NBC = 0.0
TW_AMP = 1.6
TW_RHO = 0.25
TW_GAP = 8
TW_WID = 0.076
L_, NS_ = (1.0, 25)
SEG = L_ / NS_

def _pear(U, V, ax):
    M = 1
    for a in ax:
        M *= U.shape[a]
    su, sv = (U.sum(ax), V.sum(ax))
    cu = (U * U).sum(ax) - su * su / M
    cv = (V * V).sum(ax) - sv * sv / M
    cuv = (U * V).sum(ax) - su * sv / M
    d = np.sqrt(np.maximum(cu, 0) * np.maximum(cv, 0))
    return np.where(d > 1e-12, cuv / np.maximum(d, 1e-30), 0.0)

def centreline(c):
    c = np.asarray(c, 'f8')
    th = np.concatenate([np.zeros(c.shape[:-1] + (1,)), np.cumsum(c * SEG, -1)], -1)
    d = np.stack([np.cos(th), np.sin(th)], -1)
    cum = np.cumsum(d, -2)
    p = np.zeros_like(d)
    p[..., 1:, :] = SEG * (cum[..., :-1, :] - 0.5 * d[..., :1, :] + 0.5 * d[..., 1:, :])
    return p

def selfmin(c, gap=TW_GAP):
    p = centreline(c)
    d = np.linalg.norm(p[..., :, None, :] - p[..., None, :, :], axis=-1)
    n = d.shape[-1]
    i, j = np.indices((n, n))
    m = np.abs(i - j) >= gap
    return np.where(m, d, np.inf).min((-2, -1))

def twave(c, W=TW_W, lo=TW_LO, hi=TW_HI, dt=0.1, full=False):
    c = np.asarray(c, 'f8')
    T, J = c.shape
    j = np.arange(lo, min(hi, J))
    out = np.zeros(T)
    st = {k: np.full(T, np.nan) for k in ('amp', 'nbc', 'rho', 'c')}
    if T >= W and len(j) >= 3:
        from numpy.lib.stride_tricks import sliding_window_view as swv
        Wn = np.ascontiguousarray(swv(c, W, axis=0).transpose(0, 2, 1))
        Kd = Wn - Wn.mean(1, keepdims=True)
        Z = Kd[:, :, j]
        amp = Z.std((1, 2))
        nbc = _pear(Z[:, :, :-1], Z[:, :, 1:], (1, 2))
        g = (Kd[:, :, j + 1] - Kd[:, :, j - 1]) / 2.0
        h = (Kd[:, 2:][:, :, j] - Kd[:, :-2][:, :, j]) / (2 * dt)
        g = g[:, 1:-1]
        rho = _pear(h, -g, (1, 2))
        sg = (g * g).sum((1, 2))
        spd = np.where(sg > 1e-12, -(h * g).sum((1, 2)) / np.maximum(sg, 1e-30), 0.0)
        sm = selfmin(c)[W - 1:]
        ok = (nbc > TW_NBC) & (amp >= TW_AMP) & (np.abs(rho) >= TW_RHO) & (sm >= TW_WID)
        out[W - 1:] = np.where(ok, np.sign(rho), 0.0)
        for k, v in (('amp', amp), ('nbc', nbc), ('rho', rho), ('c', spd)):
            st[k][W - 1:] = v
        st['sm'] = np.full(T, np.nan)
        st['sm'][W - 1:] = sm
    return (out, st) if full else out

def wavedir_t(K, lo=TW_LO, hi=TW_HI, dt=0.1):
    import torch as _t
    if len(K) < TW_W:
        return _t.zeros(K[-1].shape[0], device=K[-1].device)
    X = _t.stack(K[-TW_W:], 0)
    Kd = X - X.mean(0, keepdim=True)
    j = _t.arange(lo, min(hi, X.shape[2]), device=X.device)
    Z = Kd[:, :, j]
    amp = Z.permute(1, 0, 2).flatten(1).std(1, unbiased=False)

    def pear(U, V):
        U = U - U.mean(1, keepdim=True)
        V = V - V.mean(1, keepdim=True)
        d = (U.pow(2).sum(1) * V.pow(2).sum(1)).sqrt()
        return _t.where(d > 1e-12, (U * V).sum(1) / d.clamp(min=1e-30), _t.zeros_like(d))
    nbc = pear(Z[:, :, :-1].permute(1, 0, 2).flatten(1), Z[:, :, 1:].permute(1, 0, 2).flatten(1))
    g = ((Kd[:, :, j + 1] - Kd[:, :, j - 1]) / 2.0)[1:-1]
    h = (Kd[2:][:, :, j] - Kd[:-2][:, :, j]) / (2 * dt)
    G = g.permute(1, 0, 2).flatten(1)
    H = h.permute(1, 0, 2).flatten(1)
    rho = pear(H, -G)
    th = _t.cat([_t.zeros_like(X[-1, :, :1]), (X[-1] * SEG).cumsum(1)], 1)
    d_ = _t.stack([th.cos(), th.sin()], -1)
    cu = d_.cumsum(1)
    p = _t.zeros_like(d_)
    p[:, 1:] = SEG * (cu[:, :-1] - 0.5 * d_[:, :1] + 0.5 * d_[:, 1:])
    dd = (p[:, :, None] - p[:, None]).norm(dim=-1)
    n_ = p.shape[1]
    i_ = _t.arange(n_, device=X.device)
    msk = (i_[:, None] - i_[None]).abs() >= TW_GAP
    sm = _t.where(msk, dd, _t.full_like(dd, 1000000000.0)).amin((1, 2))
    ok = (nbc > TW_NBC) & (amp >= TW_AMP) & (rho.abs() >= TW_RHO) & (sm >= TW_WID)
    return _t.where(ok, rho.sign(), _t.zeros_like(rho))

def keep_share(wd_stretch, share):
    q = np.asarray(wd_stretch)
    return len(q) > 0 and (q == -1).sum() >= share * len(q)

def bout_curve(v, wd, thr=0.05, dt=0.1, win=1.0, shares=None):
    v = np.asarray(v, 'f8')
    wd = np.asarray(wd)
    T, B = v.shape
    w = int(round(win / dt))
    if w > 1:
        k = np.ones(w) / w
        v = np.stack([np.convolve(v[:, b], k, 'same') for b in range(B)], 1)
    s = np.where(v >= thr, 1, np.where(v <= -thr, -1, 0))
    runs = []
    for b in range(B):
        x = s[:, b]
        e = np.flatnonzero(np.diff(np.r_[0, x == -1, 0]))
        for i0, i1 in zip(e[::2], e[1::2]):
            runs.append((i1 - i0, wd[i0:i1, b]))
    if shares is None:
        shares = [0.0] + list(np.arange(0.05, 1.0001, 0.05))
    rows = []
    for f in shares:
        kept = [n for n, q in runs if (q == -1).sum() >= max(1, np.ceil(f * n))]
        rows.append((f, len(kept), sum((1 for n in kept if n >= 1 / dt)), float(np.mean([n * dt for n in kept])) if kept else float('nan')))
    return (rows, runs)

def _load(tag):
    return np.load(HERE + 'out/looked/tel_%s_start66_4101.npz' % tag)

def _pct(x, label, w=4):
    return ('  %-' + str(w) + 's min %+.3f  p1 %+.3f  p5 %+.3f  med %+.3f  p95 %+.3f  p99 %+.3f  max %+.3f') % (label, x.min(), np.percentile(x, 1), np.percentile(x, 5), np.median(x), np.percentile(x, 95), np.percentile(x, 99), x.max())

def _collect(tag):
    Z = _load(tag)
    c = Z['curv'].astype('f4')
    acc = {k: [] for k in ('amp', 'nbc', 'rho', 'c', 'sm')}
    dirs = []
    for b in range(c.shape[1]):
        d, st = twave(c[:, b], full=True)
        m = ~np.isnan(st['amp'])
        for k in acc:
            acc[k].append(st[k][m])
        dirs.append(d)
    return (Z, {k: np.concatenate(v) for k, v in acc.items()}, np.stack(dirs, 1))

def _equal_error(free, held, lo, hi, n=2001):
    gr = np.linspace(lo, hi, n)
    e1 = np.array([(free < t).mean() for t in gr])
    e2 = np.array([(held >= t).mean() for t in gr])
    i = int(np.abs(e1 - e2).argmin())
    return (gr[i], e1[i], e2[i])

def _synthetic():
    rng = np.random.default_rng(7)
    T, J = (200, 24)
    jj = np.arange(J)[None]
    tt = np.arange(T)[:, None] * 0.1
    lam, f = (27.6, 0.635)
    free = _load('free')['curv'].astype('f4')[:, 7]
    wrinkle = free[:40].mean(0) - np.convolve(np.r_[free[:40].mean(0)[:1].repeat(1), free[:40].mean(0), free[:40].mean(0)[-1:].repeat(1)], np.ones(3) / 3, 'valid')
    cases = []
    base = 4.0 * np.sin(2 * np.pi * (jj / lam - f * tt))
    cases.append(('ideal wave, head->tail', base, +1))
    cases.append(('ideal wave, tail->head', 4.0 * np.sin(2 * np.pi * (jj / lam + f * tt)), -1))
    cases.append(("ideal wave + the body's own wrinkle", base + wrinkle[None], +1))
    cases.append(('standing wave, no travel', 4.0 * np.sin(2 * np.pi * jj / lam) * np.cos(2 * np.pi * f * tt), 0))
    cases.append(('frozen real shape', np.repeat(free[600:601], T, 0), 0))
    cases.append(('frozen real shape + 0.3/mm noise', np.repeat(free[600:601], T, 0) + 0.3 * rng.standard_normal((T, J)), 0))
    cases.append(('white-noise curvature, 4/mm', 4.0 * rng.standard_normal((T, J)), 0))
    cases.append(('frozen wrinkle alone, x3', 3 * np.tile(wrinkle, (T, 1)), 0))
    cases.append(('closed ring held still', np.full((T, J), 2 * np.pi / L_), 0))
    cases.append(('closed ring, slowly tightening', np.linspace(0.8, 1.2, T)[:, None] * np.full((1, J), 2 * np.pi / L_), 0))
    return cases

def selftest():
    dt = 0.1
    print('=' * 100)
    print('wavetest.py --test   |  a TEMPORAL wave test for KNOCKOUT-302')
    print('window %d frames (%.1f s)   joints %d..%d   nbc > %.2f   amp >= %.2f /mm   |rho| >= %.2f' % (TW_W, TW_W * dt, TW_LO, TW_HI - 1, TW_NBC, TW_AMP, TW_RHO))
    print('coil veto: no two body points >= %d segments apart closer than %.3f mm' % (TW_GAP, TW_WID))
    print('=' * 100)
    print('\n--- 1. the two ground-truth recordings ---------------------------------------------')
    S = {}
    for tag in ('free', 'held'):
        Z, s, d = _collect(tag)
        S[tag] = (Z, s, d)
        good = ~np.isnan(np.concatenate([np.full(TW_W - 1, np.nan), np.zeros(len(Z['curv']) - TW_W + 1)]))
        n = (len(Z['curv']) - TW_W + 1) * Z['curv'].shape[1]
        p = d[TW_W - 1:] != 0
        print('%s  (PIN %.0f, %d worms x %d windows = %d)' % (tag, float(Z['PIN']), Z['curv'].shape[1], len(Z['curv']) - TW_W + 1, n))
        print(_pct(s['amp'], 'amp'), '\n' + _pct(s['nbc'], 'nbc'), '\n' + _pct(s['rho'], 'rho'), '\n' + _pct(s['sm'], 'self'))
        print('   PASS SHARE  %.4f      (of those, read as a back-up %.4f)' % (p.mean(), (d[TW_W - 1:] == -1).mean()))
        print('   per clause: nbc>%.2f %.4f | amp>=%.2f %.4f | |rho|>=%.2f %.4f | not lying on itself %.4f' % (TW_NBC, (s['nbc'] > TW_NBC).mean(), TW_AMP, (s['amp'] >= TW_AMP).mean(), TW_RHO, (np.abs(s['rho']) >= TW_RHO).mean(), (s['sm'] >= TW_WID).mean()))
        print('   wave speed c (joints/s): median %+.2f  (+ = toward the tail)' % np.median(s['c']))
    print('\n--- 2. how the thresholds were chosen ----------------------------------------------')
    fs, hs = (S['free'][1], S['held'][1])
    g0, g1 = (fs['nbc'].min(), hs['nbc'].max())
    print('nbc : the two recordings do not overlap at all — free min %+.4f, held max %+.4f.' % (g0, g1))
    print('      Any value in that gap separates them perfectly; the midpoint is %+.4f, so the bar is' % ((g0 + g1) / 2))
    print('      set at 0, which is also the only value with a meaning of its own: neighbouring joints')
    print('      must move together rather than oppositely. Nothing was fitted.')
    for k, lab, lo, hi in (('amp', 'amp ', 0.5, 2.5), ('rho', 'rho ', 0.0, 0.8)):
        a = np.abs(fs[k]) if k == 'rho' else fs[k]
        b = np.abs(hs[k]) if k == 'rho' else hs[k]
        t, e1, e2 = _equal_error(a, b, lo, hi)
        print('%s: the two overlap, so the bar is the EQUAL-ERROR point — the one value at which the' % lab)
        print('      crawling worm is refused as often as the rigid rod is admitted: %.3f (free refused' % t)
        print('      %.4f, held admitted %.4f). Used rounded to %.2f.' % (e1, e2, TW_AMP if k == 'amp' else TW_RHO))
    print('coil: the bar is the animal itself — its own thickness (%.3f mm, the width render.py draws)' % TW_WID)
    print('      over a span of at least a third of the body (%d of 24 joints), which is the loop the' % TW_GAP)
    print('      observer watched close. Not a fitted number either.')
    print('\n--- 3. the watched coil (LOOKED_AT entry 4) ----------------------------------------')
    Zf = S['free'][0]
    c17 = Zf['curv'].astype('f4')[:, 17]
    d17, s17 = twave(c17, full=True)
    sm17 = selfmin(c17)
    seg = []
    i = int(196.0 / dt)
    while i < int(201.6 / dt):
        if d17[i] == 0:
            k = i
            while k < len(d17) and d17[k] == 0:
                k += 1
            seg.append((i * dt, k * dt))
            i = k
        else:
            i += 1
    print('worm 17: the eye says the ring is a complete closed circle by 197.3 s and open again by 200.9 s.')
    print('         the NSC>=2 gate refuses only 198.1-199.9 s (about a second late).')
    print('         this test refuses: ' + ', '.join(('%.1f-%.1f s' % q for q in seg)))
    first = next((t for t in np.arange(196.0, 201.5, dt) if d17[int(round(t / dt))] == 0), None)
    print('         FIRST refusal %.1f s — %.1f s before the eye saw the ring close, %.1f s before the old gate.' % (first, 197.3 - first, 198.1 - first))
    print('         frame by frame through the close:')
    print('           t      self(mm)  amp   nbc     rho    verdict   refused by')
    for t in np.arange(196.6, 197.81, dt):
        k = int(round(t / dt))
        why = []
        if not sm17[k] >= TW_WID:
            why.append('coil')
        if not s17['nbc'][k] > TW_NBC:
            why.append('nbc')
        if not s17['amp'][k] >= TW_AMP:
            why.append('amp')
        if not abs(s17['rho'][k]) >= TW_RHO:
            why.append('rho')
        print('           %.1f    %.3f    %.2f  %+.3f  %+.3f   %s     %s' % (t, sm17[k], s17['amp'][k], s17['nbc'][k], s17['rho'][k], 'wave' if d17[k] else 'FAIL', ','.join(why)))
    P = Zf['pts'].astype('f4')[:, 17]
    pr = centreline(c17)
    dd = np.linalg.norm(pr[:, :, None, :] - pr[:, None, :, :], axis=-1)
    n_ = dd.shape[-1]
    i_, j_ = np.indices((n_, n_))
    smr = np.where(np.abs(i_ - j_) >= TW_GAP, dd, np.inf).min((-2, -1))
    ddp = np.linalg.norm(P[:, :, None, :] - P[:, None, :, :], axis=-1)
    smp = np.where(np.abs(i_ - j_) >= TW_GAP, ddp, np.inf).min((-2, -1))
    print('         coil veto cross-check: the centreline rebuilt from curvature alone vs the recorded')
    print('         pts() — correlation of the two self-distances %.4f, mean difference %.4f mm.' % (np.corrcoef(smr, smp)[0, 1], np.abs(smr - smp).mean()))
    print('\n--- 4. trivial baselines built by hand ---------------------------------------------')
    print('   %-38s %-10s %-8s %-8s %-8s %s' % ('case', 'want', 'amp', 'nbc', 'rho', 'got'))
    bad = 0
    for name, c, want in _synthetic():
        d, st = twave(c, full=True)
        got = d[TW_W - 1:]
        v = int(np.sign(np.median(got))) if (got != 0).mean() > 0.5 else 0
        ok = v == want
        bad += not ok
        k = TW_W + 20
        print('   %-38s %-10s %+8.2f %+8.3f %+8.3f %s %s' % (name, {1: 'wave +1', -1: 'wave -1', 0: 'no wave'}[want], st['amp'][k], st['nbc'][k], st['rho'][k], {1: 'wave +1', -1: 'wave -1', 0: 'no wave'}[v], 'ok' if ok else '<-- WRONG'))
    print('   %d of %d hand-built baselines answered as they should' % (len(_synthetic()) - bad, len(_synthetic())))
    print('\n--- 5. the bouts() share curve, on the free recording -------------------------------')
    Zf = S['free'][0]
    off = int(Zf['off'])
    v = Zf['vel']
    T = len(v)
    B = v.shape[1]
    wd_new = S['free'][2][off:off + T]
    wd_old = Zf['wd']
    mins = B * T * dt / 60.0
    for lab, wd in (('OLD gate (brain.wavedir, NSC>=2)', wd_old), ('THIS temporal test', wd_new)):
        rows, runs = bout_curve(v, wd)
        print('\n   %s   (%d backward-velocity stretches, %.1f worm-minutes)' % (lab, len(runs), mins))
        print('   required share   kept   of them >= 1 s   mean length s   >=1 s per worm-minute')
        for f, k, k1, ml in rows:
            print('   %-16s %-6d %-16d %-15s %.3f' % ('1 sample' if f == 0 else '%3.0f%%' % (f * 100), k, k1, '%.2f' % ml if ml == ml else '-', k1 / mins))
        kept_old = [q for n, q in runs if (q == -1).sum() > (q == 1).sum()]
        if kept_old:
            print('   what the OLD rule keeps: %d stretches, whose samples carry the wave mean %.3f / median %.3f / worst %.3f of the time' % (len(kept_old), float(np.mean([(q == -1).mean() for q in kept_old])), float(np.median([(q == -1).mean() for q in kept_old])), float(np.min([(q == -1).mean() for q in kept_old]))))
    print('\n--- 6. what share a stretch that REALLY carries a wave shows ------------------------')
    print('   The backward stretches give no positive example to calibrate against (see section 5).')
    print('   The FORWARD stretches do: the free worm crawls forward most of the run, and the test is')
    print('   symmetric in direction by construction (the verdict is the sign of rho). So the bar for')
    print('   "most of the stretch carries the wave" is read off forward stretches of this same')
    print('   recording, which are the ground truth for a stretch that genuinely does carry one.')
    w = int(round(1.0 / dt))
    k_ = np.ones(w) / w
    vs = np.stack([np.convolve(v[:, b], k_, 'same') for b in range(B)], 1)
    s_ = np.where(vs >= 0.05, 1, np.where(vs <= -0.05, -1, 0))
    for sgn, nm in ((1, 'forward'), (-1, 'backward')):
        sh = []
        for b in range(B):
            x = s_[:, b]
            e = np.flatnonzero(np.diff(np.r_[0, x == sgn, 0]))
            for i0, i1 in zip(e[::2], e[1::2]):
                if i1 - i0 >= 1 / dt:
                    sh.append((wd_new[i0:i1, b] == sgn).mean())
        sh = np.array(sh)
        if len(sh):
            print('   %s stretches >= 1 s (%d of them): share carrying the wave p5 %.3f  p25 %.3f  median %.3f  p75 %.3f  max %.3f' % (nm, len(sh), np.percentile(sh, 5), np.percentile(sh, 25), np.median(sh), np.percentile(sh, 75), sh.max()))
            for bar in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                print('       a bar of %3.0f%% would admit %.3f of them' % (bar * 100, (sh >= bar).mean()))
        else:
            print('   %s stretches >= 1 s: none' % nm)
    print('\n--- 7. the free recording played BACKWARDS ------------------------------------------')
    print('   The run holds no genuine reversal to use as a positive control for the back-up branch.')
    print('   Running the same recorded bodies backwards in time makes one: the body wave then travels')
    print('   tail-to-head, which is exactly what a reversal is, on real simulated body data rather')
    print('   than a hand-built wave. The test must read it as a back-up on the same share of samples')
    print('   that it reads the forward original as a forward crawl.')
    cr = Zf['curv'].astype('f4')[::-1].copy()
    Dr = np.stack([twave(cr[:, b]) for b in range(cr.shape[1])], 1)
    print('   time-reversed free run: pass share %.4f, and of the frames that pass, read as a BACK-UP %.4f' % ((Dr[TW_W - 1:] != 0).mean(), (Dr[TW_W - 1:] == -1).mean() / max((Dr[TW_W - 1:] != 0).mean(), 1e-09)))
    wdr = Dr[::-1][off:off + T]
    sh = []
    for b in range(B):
        x = s_[:, b]
        e = np.flatnonzero(np.diff(np.r_[0, x == 1, 0]))
        for i0, i1 in zip(e[::2], e[1::2]):
            if i1 - i0 >= 1 / dt:
                sh.append((wdr[i0:i1, b] == -1).mean())
    sh = np.array(sh)
    print('   on the %d forward stretches >= 1 s, played backwards, the share of samples read as a back-up is p5 %.3f  median %.3f  max %.3f' % (len(sh), np.percentile(sh, 5), np.median(sh), sh.max()))
    for bar in (0.3, 0.5, 0.7):
        print('       a bar of %3.0f%% would admit %.3f of these genuine (time-reversed) reversals' % (bar * 100, (sh >= bar).mean()))
    print('\n' + '=' * 100)
    return bad
if __name__ == '__main__':
    if '--test' in sys.argv:
        sys.exit(1 if selftest() else 0)
    print(__doc__)
