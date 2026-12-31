"""Selection of the network settings without gradients. Needs rakowski.csv (see README). Usage: build.py <seed> <sets> <generations> <start.npz> amine bare"""
import sys, json
ARG = sys.argv[:]
from brain import *
SHUFKO = int(os.environ.get('SHUFKO', '0'))
NOCUT = os.environ.get('NOCUT', '0') != '0'
DIRNZ = os.environ.get('DIRNZ', '1') != '0'
REAL = [l.strip().split(',') for l in open(HERE + 'rakowski.csv')][1:]
RV = {r[0]: np.array(r[2:], float)[::2] for r in REAL}
RE = {r[0]: np.array(r[2:], float)[1::2] for r in REAL}
ONE = ['ASH', 'AVA', 'AVB', 'AVD', 'DVA', 'PVC']
COMBO = [k for k in RV if '+' in k]

def real(k):
    k = '+'.join(k)
    d = RV[k] - RV['intact']
    r = RV[k] / RV['intact']
    sig = (abs(d) > 2 * np.hypot(RE[k], RE['intact'])) & ((r > 1.25) | (r < 0.8))
    return (np.where(sig, np.log(r), 0.0), np.sign(d) * sig)

def dofloor(rows, t=None):
    if t is None:
        t = np.stack([real(r)[0] for r in rows[1:] if r != ['PVP']])
    return float(1 - np.abs(np.clip(t, -1.2, 1.2)).mean() / 0.6)

def free(C, seed, rows, W, T0=45, T1=225, dev='cuda'):
    S = len(C['gx'])
    R = len(rows)
    n = S * R * W
    i = np.tile(np.repeat(np.arange(S), W), R)
    w = Brain({k: v[i] for k, v in C.items()}, dev, seed, cut=None if NOCUT else cutmask([rows[r] for r in np.repeat(np.arange(R), S * W)], n), off=('repel', 'light', 'warm', 'scent'), share=S * W)
    V = w.w_
    V.often = 0.0
    V.food[:] = 0
    V.hat[:] = 0
    V.source = lambda: torch.zeros(n, 5, GR, GR, device=dev)
    V.show()
    V.av = {}
    H_, v, B, TR = ([], [], [], [])
    KB = []
    WD = []
    for k in range(int(T1 / DT3)):
        if k % 4 == 0:
            H_.append(w.body.pts().mean(1))
            H_ = H_[-3:]
        w.tick(learn=False)
        if k % 4 == 0 and k * DT3 >= T0:
            q = w.body.pts()
            ax = q[:, 0] - q[:, -1]
            v.append((((H_[-1] - H_[0]) * ax).sum(-1) / ax.norm(dim=-1).clamp(min=0.1) / 0.2).half())
            cu = w.body.curv().float()
            B.append(cu[:S * W].half())
            KB.append(cu)
            KB = KB[-WAVEBUF:]
            WD.append(wavedir_buf(KB))
            t_ = q[:S * W, 0] - q[:S * W, -1]
            k % 40 == 0 and TR.append(torch.atan2(t_[:, 1], t_[:, 0]))
    v = torch.stack(v).float()
    bad = ~torch.isfinite(v).all(0)
    v = torch.nan_to_num(v).cpu().numpy()
    K_ = torch.stack(B).float()
    f = v[:, :S * W] > 0.05
    nw, ag, hz = [q.cpu().numpy().reshape(S, W) for q in waves(torch.nan_to_num(K_))]
    be = K_.abs().mean((0, 2)).cpu().numpy().reshape(S, W)
    m = bouts(v, wd=torch.stack(WD).cpu().numpy())
    m[:, bad.cpu().numpy()] = np.nan
    TR = torch.stack(TR)
    ux, uy = [torch.stack([g_(TR)[i:len(TR) - 3 + i] for i in range(4)]).mean(0) for g_ in (torch.cos, torch.sin)]
    tu = (ux[8:] * ux[:-8] + uy[8:] * uy[:-8] < 0).float().mean(0).cpu().numpy().reshape(S, W)
    return (m.reshape(6, R, S, W).transpose(0, 2, 1, 3), dict(tu=tu, nw=nw, ag=ag, be=be, tr=TR.cpu().numpy()), v)

def food(C, seed, W, T=600, dev='cuda', rounds=4, cut=None, flat=False):
    S = len(C['gx'])
    n = S * W
    w = Brain({k: np.repeat(v, W, 0) for k, v in C.items()}, dev, seed, **{} if cut is None else dict(cut=cut))
    V = w.w_
    V.often = 0.0
    j = torch.arange(n, device=dev)
    isA = (j % 2 == 0).float()
    sw = V.isA != isA
    V.hat[sw] = V.hat[sw][:, [1, 0, 2, 3, 4]]
    V.isA = isA
    V.show()
    V.av = {}
    f0 = V.food.clone()
    if flat:
        V.hat[:, :3] = 0
        V.source = lambda: torch.zeros(n, 5, GR, GR, device=dev)
        V.show()
        V.av = {}
    z = lambda: torch.zeros(n, device=dev)
    up, way, fo = (z(), z(), z())
    N_ = 0
    x0 = w.body.pts().mean(1)
    for k in range(int(T / DT3)):
        w.tick(learn=False)
        if k % 20 == 19:
            x = w.body.pts().mean(1)
            d = x - x0
            if k * DT3 > 30:
                od = V.map[:, 0] + V.map[:, 1]
                q = (x0 / DX).long().clamp(1, GR - 2)
                g = torch.stack([od[j, q[:, 0] + 1, q[:, 1]] - od[j, q[:, 0] - 1, q[:, 1]], od[j, q[:, 0], q[:, 1] + 1] - od[j, q[:, 0], q[:, 1] - 1]], -1)
                m = g.norm(dim=-1)
                nz = (w.body.nose() / DX).long().clamp(0, GR - 1)
                L = (torch.tanh(2 * f0[j, nz[:, 0], nz[:, 1]]) > 0.3).float()
                fo += L
                up += (d * g).sum(-1) / m.clamp(min=1e-09) * (m > 0.0001) * (1 - L)
                way += d.norm(dim=-1) * (1 - L)
                N_ += 1
            x0 = x
    st = lambda t: int(round(t / DT3))
    A = torch.zeros(3 * rounds, 2, n, device=dev)
    p = w.body.pts().mean(1)
    for k in range(st(6 * 3 * rounds)):
        e, r = divmod(k, st(6))
        kind = e % 3
        if kind < 2 and r == st(2):
            V.left = 0.5 + z()
            V.where = z() + (0.2 if kind == 0 else 0.8)
            V.force = 3 + z()
        w.tick(learn=False)
        if k % 10 == 9:
            q = w.body.pts()
            ax = q[:, 0] - q[:, -1]
            v = ((q.mean(1) - p) * ax / ax.norm(dim=-1, keepdim=True).clamp(min=0.1)).sum(-1) / (10 * DT3)
            p = q.mean(1)
            t = r * DT3 - 2
            A[e, 0] += v / 8 * (t < 0)
            A[e, 1] += v / 8 * (0.5 <= t < 2.5)
    A = torch.nan_to_num(A).cpu().numpy()
    b, a = (A[:, 0], A[:, 1])
    i = np.arange(3 * rounds) % 3
    hd = (a < -0.02) & (b > 0)
    tl = a - b > 0.02
    sh = lambda x: x.reshape(S, W)
    c = sh(torch.nan_to_num(up / way.clamp(min=1e-06)).cpu().numpy())
    fo = sh((fo / N_).cpu().numpy())
    return dict(cA=c[:, ::2].mean(1), cB=c[:, 1::2].mean(1), fA=fo[:, ::2].mean(1), fB=fo[:, 1::2].mean(1), head=sh(hd[i == 0].mean(0) - hd[i == 2].mean(0)).mean(1), tail=sh(tl[i == 1].mean(0) - tl[i == 2].mean(0)).mean(1), dh=sh((a - b)[i == 0].mean(0) - (a - b)[i == 2].mean(0)).mean(1), dt=sh((a - b)[i == 1].mean(0) - (a - b)[i == 2].mean(0)).mean(1))
C_ = np.array([0.05, 0.05, 0.05, 0.1])
TURN = os.environ.get('TURN', '1') != '0'
GATE0 = os.environ.get('GATE0') == '1'
NOKO = os.environ.get('NOKO') == '1'
PVP = os.environ.get('EXTRA_PVP') == '1'
PVPSYM = os.environ.get('PVPSYM', '0') != '0'

def score(M, X, F, rows, v=None):
    with np.errstate(all='ignore'):
        g = np.nan_to_num(np.nanmean(M[:4], 3)).transpose(1, 2, 0)
    sp = np.nan_to_num(M[5, :, 0].mean(1), nan=-1)
    long_ = np.nan_to_num(M[4, :, 0].mean(1))
    lr = np.log((g + C_) / (RV['intact'] + C_))[:, 0]
    P = {}
    P['intact'] = 1 - np.clip(abs(lr), 0, 2).mean(1)
    P['backs up'] = np.clip(long_ / 1.0, 0, 1) - np.clip(long_ / 4.05 - 1.5, 0, 1)
    P['crawl'] = np.clip(sp / 0.1, 0, 1) - 5 * np.maximum(sp - 0.2, 0) + 0.5 * np.clip(np.nan_to_num(X['ag'].mean(1)) / 0.8, 0, 1) * np.clip(1 - np.maximum(0.8 - X['nw'].mean(1), np.maximum(X['nw'].mean(1) - 2.2, 0)) / 0.5, -1, 1) - 0.5 + np.clip(np.nan_to_num(X['be'].mean(1)) / 3.2, 0, 1) * 0.5 - 0.1 * np.maximum(np.nan_to_num(X['be'].mean(1), nan=99) - 7, 0)
    nR_ = 1 + len(ONE)
    KO_ = [r for r in rows[1:] if r != ['PVP']]
    sel = [i + 1 for i, r in enumerate(rows[1:]) if r != ['PVP']]
    d = np.log((g + C_) / (g[:, :1] + C_))[:, [i - 1 for i in sel]]
    t = np.stack([real(r)[0] for r in KO_])
    sg = np.stack([real(r)[1] for r in KO_])
    if SHUFKO:
        _r = np.random.default_rng(SHUFKO)
        _f = t.shape
        t = _r.permutation(t.reshape(-1)).reshape(_f)
        sg = _r.permutation(sg.reshape(-1)).reshape(_f)
    P['removals'] = 1 - abs(np.clip(d, -1.2, 1.2) - np.clip(t, -1.2, 1.2)).mean((1, 2)) / 0.6
    P['dir'] = ((np.sign(d) * (abs(d) > 0.3) == sg) & (sg != 0)).sum((1, 2)) / max(int((sg != 0).sum()), 1) if DIRNZ else (np.sign(d) * (abs(d) > 0.3) == sg).mean((1, 2))
    P['touch'] = 0.5 * np.clip(F['head'] / 0.8, -1, 1) + 0.5 * np.clip(F['tail'] / 0.5, -1, 1)
    c = lambda x: np.clip(x / 0.15, -1, 1)
    P['smell'] = 0.35 * c(F['cA']) + 0.65 * c(F['cB']) if False else 0.5 * np.minimum(c(F['cA']), c(F['cB'])) + 0.25 * (c(F['cA']) + c(F['cB']))
    P['turn'] = np.clip(np.nan_to_num(X['tu'].mean(1)) / 0.05, 0, 1)
    if PVP and v is not None:
        S_ = len(P['turn'])
        W_ = v.shape[1] // (len(rows) * S_)
        sh = lambda r: np.array([(v[:, (r * S_ + j) * W_:(r * S_ + j + 1) * W_] <= -0.05).mean() for j in range(S_)])
        spd = lambda r: np.array([(lambda x: float(np.nanmean(x[x >= 0.05])) if (x >= 0.05).any() else np.nan)(v[:, (r * S_ + j) * W_:(r * S_ + j + 1) * W_]) for j in range(S_)])
        rb = sh(nR_) / np.maximum(sh(0), 1e-06)
        rs = np.nan_to_num(spd(nR_) / np.maximum(spd(0), 1e-09), nan=1.0)
        lo = -1.0 if PVPSYM else 0.0
        P['pvp'] = 0.5 * np.clip((rb - 1) / 1.38, lo, 1) + 0.5 * np.clip((1 - rs) / 0.26, lo, 1)
        P['pvp unclipped'] = 0.5 * (rb - 1) / 1.38 + 0.5 * (1 - rs) / 0.26
    s = 1.5 * P['intact'] + P['backs up'] + 1.5 * P['crawl'] + (0 if NOKO else 4) * P['removals'] + (P['turn'] if TURN else 0) + 1.5 * P['touch'] + 1.5 * P['smell'] + (P['pvp'] if 'pvp' in P else 0)
    fr_, bk_ = (np.nan_to_num(np.nanmean(M[0, :, 0], 1)), np.nan_to_num(np.nanmean(M[1, :, 0], 1)))
    P['forward run'] = fr_
    P['backward run'] = bk_
    if GATE0:
        s = np.where((fr_ >= 4) & (fr_ <= 20) & (bk_ >= 1.5) & (bk_ <= 5), s, -99)
    return (np.where(np.isfinite(s), s, -99), P)
if __name__ == '__main__':
    seed, S, G = [int(x) for x in ARG[1:4]]
    AM = 'amine' in ARG[5:]
    BARE = 'bare' in ARG[5:]
    W = 8
    rg = np.random.default_rng(seed)
    NCMB = int(os.environ.get('NCMB', '4'))
    rows = [None] + [[c] for c in ONE] + ([['PVP']] if PVP else [])
    names = ['intact'] + ONE + (['PVP'] if PVP else [])
    t0 = time.time()
    os.makedirs(HERE + 'out', exist_ok=True)
    C = {}
    Zs = [np.load(f) for f in ARG[4].split(',')]
    top = [(Z, j) for Z in Zs for j in np.argsort(-Z['s'])[:8]]
    pick = [top[i % len(top)] for i in range(S)]
    KW = WIDE[:-1]
    nc = len(CLS)
    for k in list(RG):
        C[k] = np.array([Z[k][j] if k in Z.files else Z['kp'][j] if k == 'ka' else 0.1 for Z, j in pick], 'f4')
    for k in NEWP:
        C[k] = np.array([Z[k][j] if k in Z.files else np.exp(rg.uniform(*np.log(NEWP[k]))) for Z, j in pick], 'f4')
    for k in WIDE:
        C[k] = np.array([Z[k][j] if k in Z.files else np.ones(nc) for Z, j in pick], 'f4')
    C['etaS'] = np.zeros(S, 'f4')
    if AM:
        C['ag'] = np.array([Z['ag'][j] if 'ag' in Z.files else 0.1 * rg.standard_normal(len(AK)) for Z, j in pick], 'f4')
        C['at'] = np.array([Z['at'][j] if 'at' in Z.files else np.exp(rg.uniform(np.log(2), np.log(60), len(AK))) for Z, j in pick], 'f4')

    def mutate(C, idx, p, sd):
        for k in KW:
            x = C[k][idx]
            C[k][idx] = np.clip(x * np.exp((rg.random(x.shape) < p) * sd * rg.standard_normal(x.shape)), 0.05, 300 if k == 'w_gap' else 40)
        for k, (a, b) in ALLP.items():
            x = C[k][idx]
            C[k][idx] = np.clip(x * np.exp((rg.random(x.shape) < 2 * p) * sd * rg.standard_normal(x.shape)), a / (3 if k not in NEWP else 2), b * (3 if k not in NEWP else 2))
        if AM:
            x = C['ag'][idx]
            C['ag'][idx] = np.clip(x + (rg.random(x.shape) < 2 * p) * 0.3 * sd * rg.standard_normal(x.shape), -2, 2)
            x = C['at'][idx]
            C['at'][idx] = np.clip(x * np.exp((rg.random(x.shape) < 2 * p) * sd * rg.standard_normal(x.shape)), 0.5, 300)
    n0 = len(top)
    mutate(C, np.arange(n0, S), 0.15, 0.6)
    sm, ct = (np.zeros(S), np.zeros(S))
    LOG = []
    print('do-nothing P[removals] zero point (SCORING_AUDIT, the moving floor): 6 singles only %+.3f, all %d combinations only %+.3f, this run draws NCMB=%d combinations a generation so its floor is printed on every generation line below. The term is a distance: a brain whose removals do nothing scores the floor, not 0.' % (dofloor([None] + [[c] for c in ONE]), len(COMBO), dofloor([None] + [c.split('+') for c in COMBO]), NCMB), flush=True)
    for g in range(G):
        cmb = [COMBO[i] for i in rg.choice(len(COMBO), min(NCMB, len(COMBO)), replace=False)] if NCMB else []
        rows_g = rows + [c.split('+') for c in cmb]
        M, X, vv = free(C, seed * 1000 + g, rows_g, W)
        F = {k: np.zeros(S) for k in ('cA', 'cB', 'fA', 'fB', 'head', 'tail', 'dh', 'dt')} if BARE else food(C, seed * 1000 + 500 + g, W)
        s, P = score(M, X, F, rows_g, vv)
        sm += s
        ct += 1
        fit = sm / ct - 0.3 / np.sqrt(ct)
        o = np.argsort(-fit)
        q = S // 4
        e = o[:q]
        LOG.append([float(P[k][e].mean()) for k in P] + [float(s.mean())])
        gi = np.nan_to_num(np.nanmean(M[:4, e, 0], 2)).mean(1)
        print('gen %d %d s | all %.2f best quarter %.2f | %s | intact fwd %.1f back %.2f stop %.2f s rev %.1f, long back-ups %.1f a min, speed %.2f bend %.1f | climb A %.3f B %.3f touch head %.2f tail %.2f | oldest %d | do-nothing removals %+.3f (%d rows)' % (g, time.time() - t0, s.mean(), s[e].mean(), ' '.join(('%s %.2f' % (k, P[k][e].mean()) for k in P)), *gi, np.nanmean(M[4, e, 0]), np.nanmean(M[5, e, 0]), X['be'][e].mean(), F['cA'][e].mean(), F['cB'][e].mean(), F['head'][e].mean(), F['tail'][e].mean(), ct.max(), dofloor(rows_g), len([r for r in rows_g[1:] if r != ['PVP']])), flush=True)
        f = HERE + f'out/build_{seed}'
        np.savez(f + '.tmp.npz', s=fit, n=ct, log=np.array(LOG), parts=np.array(list(P)), P=np.array([P[k] for k in P]), **C)
        os.replace(f + '.tmp.npz', f + '.npz')
        if g == G - 1:
            break
        D = {k: v.copy() for k, v in C.items()}
        new = o[q:]
        pa = e[rg.integers(0, q, len(new))]
        pb = e[rg.integers(0, q, len(new))]
        mix = rg.random(len(new)) < 0.4
        for k in C:
            x = D[k][pa].copy()
            y = D[k][pb]
            m = (rg.random(x.shape) < 0.5) & mix.reshape((-1,) + (1,) * (x.ndim - 1))
            C[k][new] = np.where(m, y, x)
        big = rg.random(len(new)) < 0.2
        mutate(C, new[~big], 0.08, 0.35)
        mutate(C, new[big], 0.2, 0.8)
        sm[new] = 0
        ct[new] = 0
    print('BUILD_DONE', flush=True)
