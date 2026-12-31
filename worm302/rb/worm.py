"""Neurons, muscles, body and senses put together; one step is 25 ms. Reads muscle.npz."""
import os, sys, time, math, numpy as np, torch
from live0 import *
from body import Body, NJ
from world import *
Z = np.load(H + 'muscle.npz')
MN = [str(x) for x in Z['names']]
BWI = np.flatnonzero(Z['row'] >= 0)
PHI = np.array([i for i, m in enumerate(MN) if m.startswith('pm')])
GABA = [i for i, n in enumerate(NM) if re.match('(DD|VD)\\d|RME|RIS|AVL|DVB|RIM', n)]
MS = np.ones(N)
MS[GABA] = -1
DT3 = 0.025
EV = 10

def region():
    W = Z['W'][BWI]
    R = Z['row'][BWI]
    dv = Z['dv'][BWI]
    P = np.zeros((N, NJ))
    K = np.zeros(N, int)
    for i, n in enumerate(NM):
        w = W[:, i]
        if not w.sum():
            continue
        c = (w * R).sum() / w.sum()
        sd = np.sign((w * dv).sum())
        if re.match('[DV]B\\d', n):
            q = np.arange(NJ)
            m = (q < c) & (q >= c - 5)
            K[i] = 0
        elif re.match('[DV]A\\d', n):
            q = np.arange(NJ)
            m = (q > c) & (q <= c + 5)
            K[i] = 1
        elif re.match('SMD|RMD|SMB', n):
            m = np.arange(NJ) < 7
            K[i] = 2
        else:
            continue
        if m.sum():
            P[i, m] = sd / m.sum()
    return (P, K)
PR, PK = region()

def gates():
    G = np.zeros((N, N))
    c = [i for i, n in enumerate(NM) if re.match('AV[ABDE]|PVC', n)]
    M = K['chem'] + K['gap']
    for i in np.flatnonzero(PK < 2):
        if np.abs(PR[i]).sum():
            G[i, c] = M[i, c] / max(M[i, c].sum(), 1e-09)
    return G
PG = gates()
FORGET = float(os.environ.get('FORGET', 0))
OWN_T = float(os.environ.get('RULE_OWN', 0))
HOLD = float(os.environ.get('HOLD', 0))
GMID = float(os.environ.get('GMID', '0.5'))
EXTRA = dict(kp=(0.1, 5), ka=(0.1, 5), kh=(0.1, 5), gm=(0.5, 10), tf=(0.02, 0.5))

class Worm(Live):

    def __init__(s, c, dev, seed, wseed=None, off=()):
        c = dict(c)
        c.setdefault('ka', c['kp'])
        c.setdefault('etaS', 0 * np.asarray(c['kp']))
        s.x_ = {k: torch.as_tensor(c[k], device=dev).float()[:, None] for k in EXTRA}
        super().__init__({k: v for k, v in c.items() if k not in EXTRA}, dev, seed)
        f = lambda a: torch.as_tensor(a, device=dev, dtype=torch.float32)
        W = Z['W'][BWI]
        s.WM = f((W / W.sum(1, keepdims=True) * MS).T)
        p = Z['W'][PHI]
        s.WP = f((p / p.sum(1, keepdims=True).clip(1)).mean(0))
        s.P = f(PR)
        s.G = f(PG)
        s.kind = torch.as_tensor(PK, device=dev)
        row = Z['row'][BWI]
        dv = Z['dv'][BWI]
        m = np.zeros((95, NJ * 2))
        m[np.arange(95), row * 2 + (dv < 0)] = 1
        s.RM = f(m / m.sum(0, keepdims=True).clip(1))
        mot = np.array([bool(re.match('[DV][ABD]\\d|AS\\d|SMD|RMD|SMB|SAB|RIV|RME|AV[ABDE]|PVC', n)) for n in NM])
        s.tau = torch.where(torch.as_tensor(mot, device=dev), s.x_['tf'] * s.jt, s.tau)
        s.src = None
        s.ci = s.L(CI)
        s.inj = 0.0
        s.o = s.z()
        s.idx = [(k, s.L([NM.index(x) for x in SENSES[k][0]])) for k in KEY]
        s.off = off
        s.I = s.z()
        s.sd = s.c['sdt'].expand(s.B, N).clone()
        s.avI = torch.zeros(s.B, device=dev)
        s.hun = 0.5 + s.avI
        s.avB = s.avI.clone()
        s.GOOD = s.L([NM.index(x) for x in SENSES['lawn'][0] + SENSES['lawnmid'][0] + SENSES['eat'][0] * 3])
        s.BAD = s.L([NM.index(x) for x in ('ASHL', 'ASHR', 'PVDL', 'PVDR')])
        s.k = 0
        s.SI = torch.zeros(len(KEY), N, device=dev)
        for j, (k, i) in enumerate(s.idx):
            s.SI[j, i] = 1.0
        s.X, s.Xb, s.rb, s.age = (s.z(), s.z(), torch.zeros(s.B, device=dev), 0.0)
        s.pG, s.pX, s.pW = (s.z(), s.z(), s.z() + 0.001)
        s.g2 = s.z() + 1
        s.pt = 0.0
        s.LV = [(k, s.L([NM.index(x) for x in c_]), b_) for k, c_, b_ in (('A', ('AWCL', 'AWCR'), 0.02), ('B', ('AWAL', 'AWAR'), 0.02), ('S', ('ASEL', 'ASER'), 1.0))]
        s.SMC = torch.as_tensor(np.array([bool(re.match('AW[AC][LR]|ASE[LR]', n)) for n in NM]), device=dev).float()[s.fr]
        s.plate()

    def plate(s):
        a = 2 * math.pi * torch.rand(s.B, device=s.dev, generator=s.r)
        s.w_ = World(s.B, s.dev, s.r, s.off)
        s.body = Body(s.B, s.dev, SIZE * (0.1 + 0.8 * torch.rand(s.B, 2, device=s.dev, generator=s.r)), a)
        s.wipe()
        s.pt = 0.0
        s.pump = torch.zeros(s.B, device=s.dev)
        s.W_ = s.g0 * s.s * s.h
        s.S_ = torch.zeros(s.B, N, device=s.dev)

    def settle(s, T=300):
        a, v, n = (s.z(), s.z(), 0)
        for k in range(int(T / DT3)):
            s.tick(learn=False)
            if k * DT3 >= 60 and k % EV == 0:
                a += s.o
                v += (s.o - s.m) ** 2
                n += 1
        s.lev = (a / n).clamp(0.02, 0.98)
        s.sd = (v / n).sqrt().clamp(min=0.02)

    def tick(s, M=None, learn=True):
        c = s.c
        x = s.x_
        S, ev = s.w_.sense(s.body, s.pump, DT3)
        I = c['ks'] * (torch.stack([S[k] for k in KEY], 1) @ s.SI) * s.w['w_in'][:, s.ci]
        cur = s.body.curv() / 10
        st = cur @ s.P.T
        gt = torch.where((s.kind == 2) | (s.G.sum(1) <= 0), 1.0, torch.sigmoid(10 * (s.o @ s.G.T - GMID)))
        st = st if HOLD else st * gt
        I = I + st * torch.where(s.kind == 2, -x['kh'], torch.where(s.kind == 1, x['ka'], x['kp']))
        kn = torch.exp(-DT3 / c['tn'])
        s.nz = s.nz * kn + (1 - kn ** 2) ** 0.5 * torch.randn(s.v.shape, device=s.dev, generator=s.r)
        I = I + c['q'] * s.nz + s.inj - (HOLD * (1 - gt) if HOLD else 0.0)
        gain = BETA * s.ln.exp()
        o = torch.sigmoid(gain * (s.v - s.th))
        o = o if getattr(s, 'ko_m', None) is None else o * s.ko_m
        y = s.W_ * o[:, s.fr]
        ge = s.z().index_add_(1, s.to, y)
        cu = s.z().index_add_(1, s.to, y * s.e).index_add_(1, s.ga, s.gj * s.v[:, s.gb]).index_add_(1, s.gb, s.gj * s.v[:, s.ga])
        tot = 1 + ge + s.gs
        vi = (s.rest + I + cu - s.a) / tot
        s.v = vi + (s.v - vi) * torch.exp(-DT3 * tot / s.tau)
        o = torch.sigmoid(gain * (s.v - s.th))
        o = o if getattr(s, 'ko_m', None) is None else o * s.ko_m
        s.a += (c['b'] * o - s.a) * (DT3 / c['ta'])
        mus = (x['gm'] * (o @ s.WM)).clamp(0, 1)
        s.mus = mus
        s.pump += (torch.tanh(4 * (o @ s.WP)) - s.pump) * (DT3 / 0.5)
        s.body.step((mus @ s.RM).view(s.B, NJ, 2), DT3, ev['push'], ev['drag'])
        s.S_ += o
        s.k += 1
        s.o = o
        e = ev['bite']
        s.hun = (s.hun + DT3 * ((1 - s.hun) / 1800 - e * s.hun / 300)).clamp(0, 1)
        good = o[:, s.GOOD].mean(1)
        bad = o[:, s.BAD].mean(1)
        s.avI += (good - s.avI) * DT3 / 60
        s.avB += (bad - s.avB) * DT3 / 60
        if M is None:
            M = torch.tanh(c['kM'][:, 0] * ((good - s.avI) * (0.3 + s.hun) - (bad - s.avB)))
        s.M = M.clamp(-1, 1)
        s.M = s.M if s.src is None else s.M[s.src]
        if s.k % EV == 0:
            o = s.S_ / EV
            s.S_.zero_()
            D = DT3 * EV
            s.x += (o - s.x) * (D / (D + 0.7))
            d = o - s.m
            px = s.x - s.m
            s.m += d * (D / c['tq'])
            s.el += px[:, s.fr] * d[:, s.to] * D - s.el * (D / (D + c['te']))
            s.age += D
            s.pt += D
            lv = s.z()
            for q, j, b_ in s.LV:
                u = s.w_.av[q]
                lv[:, j] = (u / (u + 5 * b_))[:, None]
            s.X += (lv - s.X) * (D / 60)
            s.Xb += (s.X - s.Xb) * (D / min(300.0, s.pt + 30))
            R = good - s.rb
            s.rb += R * (D / min(1800.0, s.age + 60))
            R = R * (0.3 + s.hun)
            R = R if s.src is None else R[s.src]
            if OWN_T:
                p = (lv > 0.02).float()
                k_ = D / OWN_T
                G_ = (good if s.src is None else good[s.src])[:, None]
                hu = (0.3 + (s.hun if s.src is None else s.hun[s.src]))[:, None]
                s.pG += (p * G_ - s.pG) * k_
                s.pX += (p * s.X - s.pX) * k_
                s.pW += (p - s.pW) * k_
                q_ = s.pW.clamp(min=0.001)
                U_ = p * (G_ - s.pG / q_) * hu * 10 * (s.X - s.pX / q_)
                if FORGET:
                    if learn:
                        s.g2 = (s.g2 + (c['etaS'] * U_ * D if s.age > 600 and s.pt > 120 else 0.0) - (s.g2 - 1) * (D / (3600 * FORGET))).clamp(0.2, 5)
                        s.s = torch.where(s.SMC > 0, s.g2[:, s.fr], s.s)
                        s.W_ = s.g0 * s.s * s.h
                elif learn and s.age > 600 and (s.pt > 120):
                    s.h += c['etaS'] * U_[:, s.fr] * s.SMC * D
            elif learn and s.age > 600 and (s.pt > 120):
                s.h += c['etaS'] * R[:, None] * (10 * (s.X - s.Xb)[:, s.fr]) * s.SMC * D
            if learn:
                s.h = (s.h + s.etaE * s.M[:, None] * s.el * D - (s.h - 1) * (D / c['td'])).clamp_(0, 3)
                k = D / c['Tc']
                s.s = (s.s + k * s.s * (s.h - 1)).clamp_(0.02, 5)
                s.W_ = s.g0 * s.s * s.h
                s.th += D / c['Th'] * (o - s.lev)
                s.th.clamp_(-1, 9)
                s.ln += D / c['Th'] * (1 - (d / s.sd) ** 2).clamp(min=-5)
                s.ln.clamp_(-2, 3)
        return ev

def draws(n, seed):
    r = np.random.default_rng(seed + 77)
    return dict(draw(n, seed), **{k: np.exp(r.uniform(np.log(a), np.log(b), n)).astype('f4') for k, (a, b) in EXTRA.items()})
if __name__ == '__main__':
    dev = sys.argv[1]
    for B in [int(x) for x in sys.argv[2:]]:
        w = Worm(draws(B, 1), dev, 1)
        [w.tick() for _ in range(20)]
        sy = (lambda: torch.cuda.synchronize()) if dev == 'cuda' else lambda: None
        sy()
        t = time.time()
        n = 200 if dev == 'cuda' else 40
        [w.tick() for _ in range(n)]
        sy()
        t = (time.time() - t) / n
        print(f'{B} worms: {1000 * t:.2f} ms per 25 ms step = {DT3 / t:.1f} x real time, {B * DT3 / t:.0f} worm-seconds per second', f'GB {torch.cuda.max_memory_allocated() / 1000000000.0:.2f}' if dev == 'cuda' else '', 'finite', bool(torch.isfinite(w.v).all() and torch.isfinite(w.body.th).all()), '| speed-free check: largest bend %.1f /mm' % float(w.body.curv().abs().max()), flush=True)
