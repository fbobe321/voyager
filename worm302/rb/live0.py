"""Neurons, chemical and electrical connections, signs, individual differences. Reads conn_full.npz and signs.npz."""
import os, re, sys, math, time, torch, numpy as np
from plate import *
torch.set_grad_enabled(False)
H = os.path.dirname(os.path.abspath(__file__)) + '/'
K = np.load(H + os.environ.get('CONN', 'conn_full.npz'))
NM = [str(x) for x in K['names']]
N = 302
BETA = 5.0
DT2 = 0.25
ix = lambda *a: [NM.index(x) for x in a]
to, fr = np.nonzero(K['chem'])
ga, gb = np.nonzero(np.triu(K['gap']))
pc = np.sqrt(K['chem'])
pc = (pc / np.maximum(pc.sum(1, keepdims=True), 1e-09))[to, fr]
g_ = K['gap']
pg = (g_ / np.maximum(np.sqrt(g_.sum(1, keepdims=True) * g_.sum(1)), 1e-09))[ga, gb]
E = len(to)
DETERMINISTIC = os.environ.get('DETERMINISTIC', '0') not in ('', '0')
if DETERMINISTIC:

    def _exact(f):

        def g(*a, **k):
            p, w = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
            torch.use_deterministic_algorithms(True)
            try:
                return f(*a, **k)
            finally:
                torch.use_deterministic_algorithms(p, warn_only=w)
        return g
    for _n in ('index_add', 'index_add_', 'index_put', 'index_put_'):
        setattr(torch.Tensor, _n, _exact(getattr(torch.Tensor, _n)))

def signs():
    T = np.load(H + os.environ.get('SIGNS', 'signs.npz'))
    P = lambda q: re.sub('([A-Z])0+(\\d)', '\\1\\2', q)
    NP = [P(q) for q in NM]
    nm = [P(str(x)) for x in T['names']]
    d = {(nm[a], nm[b]): int(s) for a, b, s in zip(T['pre'], T['post'], T['sign'])}
    B = dict(zip(nm, T['signB']))
    return (np.array([d.get((NP[f], NP[t]), int(B[NP[f]])) for t, f in zip(to, fr)]), np.mean([(NP[f], NP[t]) in d for t, f in zip(to, fr)]))
SG, COVER = signs()
for a_, b_ in ((('ALM', 'AVM'), ('AVB', 'PVC')), (('PLM',), ('AVA', 'AVD')), (('AIY',), ('AIZ',)), (('RIM',), ('AVB',))) + (() if os.environ.get('OLDSIGN') else ((('AVA',), ('AVB',)), (('AVB',), ('AVA',)))) + (((('PVC',), ('AVA', 'AVD', 'AVE')),) if os.environ.get('PVCSIGN') == '1' else ()):
    SG[[NM[f].startswith(a_) and NM[t].startswith(b_) for t, f in zip(to, fr)]] = -1
AW, AWB, TO, BK, FO = (ix('AWCL'), ix('AWAL', 'AWAR'), ix('ALML', 'ALMR', 'AVM'), ix('AVAL', 'AVAR', 'AVDL', 'AVDR', 'AVEL', 'AVER'), ix('AVBL', 'AVBR', 'PVCL', 'PVCR'))
RANGE = dict(gx=(1, 8), gi=(0.5, 8), gj=(0.1, 1.5), tau=(0.3, 6), b=(0.1, 1), ta=(3, 30), q=(0.005, 0.5), ks=(0.3, 6), lev=(0.1, 0.5), Th=(600, 7200), eta=(0.0001, 0.3), te=(0.5, 10), tq=(5, 60), tM=(5, 120), td=(1800, 36000), Tc=(3600, 72000), kM=(1, 10), tb=(0.5, 4), tn=(0.25, 6), pw=(0.5, 1.2), sdt=(0.04, 0.25))

def classes():
    S = set(NM)
    o = []
    for n in NM:
        m = re.match('^(VA|VB|VC|VD|DA|DB|DD|AS)0*\\d+$', n)
        c = m.group(1) if m else n
        if not m:
            if n[-1] in 'LR' and n[:-1] + 'LR'['RL'.index(n[-1])] in S:
                c = n[:-1]
            if c != n and c[-1] in 'DV' and any((c[:-1] + 'DV'['VD'.index(c[-1])] + x in S for x in 'LR')):
                c = c[:-1]
            elif c == n and n[-1] in 'DV' and (n[:-1] + 'DV'['VD'.index(n[-1])] in S):
                c = n[:-1]
        o.append(c)
    u = sorted(set(o))
    return (u, np.array([u.index(c) for c in o]))
CLS, CI = classes()
WIDE = ('w_out', 'w_lev', 'w_tau', 'w_th', 'w_in', 'w_gap', 'w_eta')

def draw(n, seed):
    r = np.random.default_rng(seed)
    return {k: np.exp(r.uniform(np.log(a), np.log(b), n)).astype('f4') for k, (a, b) in RANGE.items()}

class Live:

    def __init__(s, c, dev, seed):
        L = lambda a: torch.tensor(a, device=dev)
        s.dev = dev
        s.B = B = len(c['gx'])
        s.L = lambda a: torch.tensor(a, device=dev)
        s.w = {k: torch.as_tensor(c[k], device=dev).float() if k in c else torch.ones(B, len(CLS), device=dev) for k in WIDE}
        s.c = {k: torch.as_tensor(v, device=dev).float()[:, None] for k, v in c.items() if k not in WIDE}
        c = s.c
        s.r = torch.Generator(dev).manual_seed(seed)
        s.to, s.fr, s.ga, s.gb = (L(to), L(fr), L(ga), L(gb))
        j = lambda n: torch.exp(0.1 * torch.randn(B, n, device=dev, generator=s.r))
        s.jg, s.jj, s.jt = (j(E), j(len(ga)), j(N))
        s.ln = torch.zeros(B, N, device=dev)
        s.build()
        s.th = 0.3 * j(N) * s.w['w_th'][:, s.L(CI)]
        s.mb = torch.zeros(B, device=dev)
        s.nz = torch.zeros(B, N, device=dev)
        s.h = torch.ones(B, E, device=dev)
        s.s = torch.ones(B, E, device=dev)
        s.el = torch.zeros(B, E, device=dev)
        s.rest = 0.2
        s.wipe()

    def plain(s):
        c = s.c
        ex = s.L(SG > 0)
        cp = s.L(K['chem'][to, fr]).float() ** c['pw']
        cp = cp / torch.zeros(s.B, N, device=s.dev).index_add(1, s.to, cp)[:, s.to]
        i = s.L(CI)
        return (cp * torch.where(ex, c['gx'], c['gi']) * s.w['w_out'][:, i[s.fr]], s.L(pg).float() * c['gj'] * (s.w['w_gap'][:, i[s.ga]] * s.w['w_gap'][:, i[s.gb]]).sqrt(), c['tau'] * s.w['w_tau'][:, i])

    def build(s):
        i = s.L(CI)
        s.e = torch.where(s.L(SG > 0), 1.0, -0.5)
        g, q, t = s.plain()
        s.g0, s.gj, s.tau = (g * s.jg, q * s.jj, (t * s.jt).clamp(min=0.1))
        s.gs = s.z().index_add(1, s.ga, s.gj).index_add(1, s.gb, s.gj)
        s.lev = (s.c['lev'] * s.w['w_lev'][:, i]).clamp(0.02, 0.9)
        s.etaE = s.c['eta'] * s.w['w_eta'][:, i[s.fr]]

    def z(s):
        return torch.zeros(s.B, N, device=s.dev)

    def wipe(s):
        s.v = 0.5 * torch.rand(s.B, N, device=s.dev, generator=s.r)
        s.a = s.z()
        s.m = torch.sigmoid(BETA * s.ln.exp() * (s.v - s.th))
        s.x = s.m.clone()
        s.lA = s.lB = None
        s.el.zero_()
        s.by = torch.zeros(s.B, device=s.dev)

    def frame(s, cA, cB, touch, M, youth=1.0, learn=True):
        c = s.c
        if s.lA is None:
            s.lA, s.lB = (cA.clone(), cB.clone())
        f = lambda q, l: torch.tanh(12 * (q - l) / (l + 0.1))
        I = s.z()
        k = c['ks']
        I[:, AW] = -k * f(cA, s.lA)[:, None]
        I[:, AWB] = k * f(cB, s.lB)[:, None]
        I[:, TO] = k * touch[:, None]
        s.lA += DT / 5 * (cA - s.lA)
        s.lB += DT / 5 * (cB - s.lB)
        w = s.g0 * s.s * s.h
        kn = torch.exp(-DT / c['tn'])
        s.nz = s.nz * kn + (1 - kn ** 2) ** 0.5 * torch.randn(s.v.shape, device=s.dev, generator=s.r)
        I = I + c['q'] * s.nz
        for _ in range(2):
            o = torch.sigmoid(BETA * s.ln.exp() * (s.v - s.th))
            y = w * o[:, s.fr]
            ge = s.z().index_add_(1, s.to, y)
            cur = s.z().index_add_(1, s.to, y * s.e).index_add_(1, s.ga, s.gj * s.v[:, s.gb]).index_add_(1, s.gb, s.gj * s.v[:, s.ga])
            tot = 1 + ge + s.gs
            vi = (s.rest + I + cur - s.a) / tot
            s.v = vi + (s.v - vi) * torch.exp(-DT2 * tot / s.tau)
            o = torch.sigmoid(BETA * s.ln.exp() * (s.v - s.th))
            s.a += (c['b'] * o - s.a) * (1 - torch.exp(-DT2 / c['ta']))
        s.x += (o - s.x) * (DT / (DT + 0.7))
        d = o - s.m
        px = s.x - s.m
        s.m += d * (DT / c['tq'])
        s.el += px[:, s.fr] * d[:, s.to] * DT - s.el * (DT / (DT + c['te']))
        bal = s.v[:, BK].mean(1) - s.v[:, FO].mean(1)
        s.by += (bal - s.by) * (1 - torch.exp(-DT / c['tb'][:, 0]))
        out = s.by - s.mb
        if learn:
            s.h = (s.h + s.etaE * M[:, None] * s.el * DT - (s.h - 1) * (DT / c['td'])).clamp_(0, 3)
            k = DT / c['Tc']
            s.s = (s.s + k * s.s * (s.h - 1)).clamp_(0.02, 5)
            yt = youth[:, None] if torch.is_tensor(youth) else youth
            s.th += DT / c['Th'] * yt * (o - s.lev)
            s.th.clamp_(-1, 2)
            s.ln += DT / c['Th'] * yt * (1 - (d / c['sdt']) ** 2).clamp(min=-5)
            s.ln.clamp_(-2, 3)
            s.mb += DT / c['Th'][:, 0] * youth * ((out > 0).float() - 0.15)
        return out
REW = os.environ.get('REW', 'change')

def feel(b, S, c):
    if S is None:
        S = dict(c=c.clone(), m=0 * c if REW == 'change' else c.clone())
    if REW == 'change':
        v = (400 * (c - S['c']) / (c + 0.1)).clamp(-3, 3)
        M = torch.tanh(0.3 * b.c['kM'][:, 0] * (v - S['m']))
        S['m'] = S['m'] + (1 - torch.exp(-6 * DT / b.c['tM'][:, 0])) * (v - S['m'])
    else:
        M = torch.tanh(b.c['kM'][:, 0] * (c - S['m']))
        S['m'] = S['m'] + DT / b.c['tM'][:, 0] * (c - S['m'])
    S['c'] = c.clone()
    return (M, S)
if __name__ == '__main__':
    seed, S, W, HR = [int(x) for x in sys.argv[1:5]]
    dev = 'cuda'
    R = draw(S, seed) if len(sys.argv) < 6 else {k: v for k, v in np.load(sys.argv[5]).items() if k in RANGE}
    S = len(R['gx'])
    B = S * W
    b = Live({k: np.repeat(v, W) for k, v in R.items()}, dev, seed)
    r = torch.Generator(dev).manual_seed(seed + 10 ** 6)
    gid = torch.arange(B, device=dev)
    yo = gid % W >= W // 2
    src = torch.where(yo, gid - W // 2, gid)
    PL = 1200
    t0 = time.time()
    LOG = []
    TAG = os.environ.get('TAG', '')
    print('signs from the table for %.2f of connections, calming %.2f' % (COVER, (SG < 0).mean()), flush=True)
    acc = lambda: torch.zeros(9, B, device=dev)
    Q = acc()
    ar = torch.zeros(B, device=dev)
    for p in range(HR * 6):
        f = make_field(B, r, dev)
        w = init(f, 1, r)
        sm = torch.rand(B, device=dev, generator=r) < 0.5
        b.wipe()
        z = torch.zeros(B, device=dev)
        left = z.clone()
        back0 = torch.zeros(B, dtype=torch.bool, device=dev)
        ok = back0.clone()
        fwd = back0.clone()
        pain = z.clone()
        ar = None
        youth = 10.0 if p < 12 else 1.0
        for t in range(PL):
            c, g = smell(f, w['pos'])
            c, g = (c[:, 0], g[:, 0])
            a = g.norm(dim=-1)
            u = (g * torch.stack([w['head'][:, 0].cos(), w['head'][:, 0].sin()], -1)).sum(-1) / a.clamp(min=1e-12) * (a > 0.0001)
            start = (torch.rand(B, device=dev, generator=r) < DT / 100) & (left <= -6)
            left = torch.where(start, 4.0, left - 1)
            fwd = torch.where(start, ~back0, fwd)
            ok = ok & ~start
            M, ar = feel(b, ar, c)
            M = torch.where(pain > 0, -1.0, M)
            pain = pain - 1
            M = M[src]
            M = M * (t >= 20)
            x = b.frame(torch.where(sm, z, c), torch.where(sm, c, z), (left > 2).float(), M, youth)
            k = x > 0
            ok = ok | k & (left > 0)
            end = left == 1
            pain = torch.where(end & ~ok, 4.0, pain)
            climb = u * (1 - 2 * k.float())
            if t >= 40:
                Q += torch.stack([climb * ~sm, (~sm).float(), climb * sm, sm.float(), k.float(), (k != back0).float(), z + 1, (end & fwd & ok).float(), (end & fwd).float()])
            back0 = k
            w = move(w, k[:, None], z[:, None], r)
        if p % 12 == 11 or p == HR * 6 - 1:
            q = Q.cpu().numpy()
            Q = acc()
            o = np.stack([q[0] / np.maximum(q[1], 1), q[2] / np.maximum(q[3], 1), q[4] / q[6], q[5] / q[6], q[7] / np.maximum(q[8], 1)])
            LOG.append(o)
            G = o.reshape(5, S, W)
            rl, yk = (G[:, :, :W // 2].mean(2), G[:, :, W // 2:].mean(2))
            live = (rl[2] > 0.05) & (rl[2] < 0.35) & (rl[3] < 0.1)
            sc = np.minimum(rl[0], rl[1])
            od = np.argsort(-np.where(live, sc, -9))[:4]
            print('%d h %d s | alive %d of %d | median climb %.3f %.3f yoked %.3f %.3f | best:' % ((p + 1) // 6, time.time() - t0, live.sum(), S, *np.median(rl[:2], 1), *np.median(yk[:2], 1)), ' ; '.join(('set %d A %.3f B %.3f (yoked %.3f %.3f) back %.2f switch %.3f touch %.2f' % (i, rl[0, i], rl[1, i], yk[0, i], yk[1, i], *rl[2:, i]) for i in od)), '| synapses moved %.2f GB %.1f' % (float(((b.s * b.h - 1).abs() > 0.1).float().mean()), torch.cuda.max_memory_allocated() / 1000000000.0), flush=True)
            np.savez(H + f'out/life_{seed}{TAG}.npz', log=np.array(LOG), W=W, **R)
            torch.save({k: getattr(b, k).half().cpu() if k in ('s', 'h', 'g0', 'gj', 'tau') else getattr(b, k).cpu() for k in ('s', 'h', 'g0', 'gj', 'tau', 'th', 'mb', 'ln')}, H + f'out/worms_{seed}{TAG}.pt')
    print('LIFE_DONE', round(time.time() - t0), 's', flush=True)
