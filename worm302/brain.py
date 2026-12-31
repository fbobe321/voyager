"""The network of 302 neurons with its monoamine layer, command-cell terms and cell removal. Builds on rb/worm.py."""
import sys, os, csv
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
RB = HERE + 'rb/'
sys.path[:0] = [RB, HERE]
A_ = sys.argv[:]
sys.argv = ['x']
from crawl import *
import worm as _w
sys.argv = A_
NEWP = dict(fl=(0.002, 0.05), cq=(0.1, 3), ct=(0.5, 8), kd=(0.05, 3), ss=(0.01, 3), sf=(0.01, 3), st=(0.5, 20), pl=(0.1, 4), pf=(0.1, 4), po=(0.25, 0.7), pt=(2, 40), cg=(1, 8), fs=(0.05, 3), fd=(0.05, 3), fh=(0.05, 3))
ALLP = dict(RG, **NEWP)
CMD = [i for i, n in enumerate(NM) if re.match('AV[ABDE]|PVC', n)]
DVA = NM.index('DVA')
AWCL_, AWCR_ = (NM.index('AWCL'), NM.index('AWCR'))
NSM = [i for i, n in enumerate(NM) if n.startswith('NSM')]
DOPA = [i for i, n in enumerate(NM) if re.match('CEP|ADE|PDE', n)]

def amines():
    R = {}
    for r in csv.DictReader(open(HERE + 'bentley2016.csv'), fieldnames=None):
        q = list(r.values())
        a, b, ch, rec = [str(x).strip() for x in q[:4]]
        if a in NM and b in NM:
            R.setdefault((ch, rec), (set(), set()))
            R[ch, rec][0].add(NM.index(a))
            R[ch, rec][1].add(NM.index(b))
    k = sorted(R)
    S = np.zeros((len(k), N), 'f4')
    T = S.copy()
    for j, x in enumerate(k):
        S[j, list(R[x][0])] = 1 / len(R[x][0])
        T[j, list(R[x][1])] = 1
    return (k, S, T)
AK, AS_, AT_ = amines()
CALM = np.array([r in ('mod-1', 'lgc-55', 'lgc-53') for _, r in AK])

class Brain(Worm):

    def __init__(s, c, dev, seed, cut=None, off=(), share=None):
        c = dict(c)
        ag, at = (c.pop('ag', None), c.pop('at', None))
        super().__init__(c, dev, seed, off=off)
        if share:
            for k in ('jg', 'jj', 'jt'):
                x = getattr(s, k)
                x[:] = x[:share].repeat((s.B // share,) + (1,) * (x.dim() - 1))
            s.th[:] = s.th[:share].repeat(s.B // share, 1) / s.w['w_th'][:share, s.ci].repeat(s.B // share, 1) * s.w['w_th'][:, s.ci]
            s.build()
            mot = torch.as_tensor([bool(re.match('[DV][ABD]\\d|AS\\d|SMD|RMD|SMB|SAB|RIV|RME|AV[ABDE]|PVC', n)) for n in NM], device=dev)
            s.tau = torch.where(mot, s.x_['tf'] * s.jt, s.tau)
        s.cut = None
        if cut is not None:
            s.cut = u = torch.as_tensor(cut, device=dev)
            s.th = torch.where(u, 1000000.0, s.th)
            s.gj = torch.where(u[:, s.ga] | u[:, s.gb], 0.0, s.gj)
            s.gs = s.z().index_add(1, s.ga, s.gj).index_add(1, s.gb, s.gj)
        s.SI[KEY.index('smellA')] = 0.0
        s.SI[KEY.index('smellB')] = 0.0
        s.SI[KEY.index('smellA'), AWCL_] = 1.0
        s.SI[KEY.index('smellB'), AWCR_] = -1.0
        s.cn = torch.zeros(s.B, len(CMD), device=dev)
        s.sw = torch.zeros(s.B, len(CMD), device=dev)
        if 'cg' in s.c:
            s.ln[:, CMD] = s.ln[:, CMD] + s.c['cg'].log()
        s.pool = None
        s.G0 = s.G
        s.wo = torch.ones(s.B, len(CMD), device=dev)
        s.FW = torch.as_tensor([bool(re.match('AVB|PVC', NM[i])) for i in CMD], device=dev)
        s.plate()
        AGCAP = float(os.environ.get('AGCAP', '0'))
        if ag is not None:
            f = lambda a: torch.as_tensor(a, device=dev).float()
            g_ = np.where(CALM, -abs(ag), ag)
            if AGCAP > 0:
                g_ = AGCAP * np.tanh(g_ / AGCAP)
            s.ag, s.at, s.AS, s.AT = (f(g_), f(at), f(AS_), f(AT_))
            s.pool = torch.zeros(s.B, len(AK), device=dev)
        s.iCMD = torch.as_tensor(CMD, device=dev)
        s.iNSM = torch.as_tensor(NSM, device=dev)
        s.iDOPA = torch.as_tensor(DOPA, device=dev)

    def tick(s, M=None, learn=True):
        u = s.inj
        c = s.c
        k = torch.exp(-DT3 / c['ct'])
        s.cn = s.cn * k + c['cq'] * (1 - k ** 2) ** 0.5 * torch.randn(s.cn.shape, device=s.dev, generator=s.r)
        I = s.z() + u
        I[:, s.iCMD] += s.cn
        if 'ss' in c:
            s.sw += (s.o[:, s.iCMD] - s.sw) * (DT3 / c['st']).clamp(max=1)
            I[:, s.iCMD] += torch.where(s.FW, c['sf'], c['ss']) * s.sw
        if 'pl' in c:
            on = torch.sigmoid(20 * (s.o[:, s.iCMD] - c['po']))
            s.wo += (1 - on - s.wo) * (DT3 / c['pt'])
            I[:, s.iCMD] += torch.where(s.FW, c['pf'], c['pl']) * on * s.wo
        if 'fs' in c:
            fo = s.w_.at(s.body.nose()[:, None])[:, 5, 0].clamp(0, 2)
            I[:, s.iNSM] += (c['fs'][:, 0] * (1 + c['fh'][:, 0] * s.hun) * fo * s.pump)[:, None]
            I[:, s.iDOPA] += (c['fd'][:, 0] * fo)[:, None]
        cur = s.body.curv() / 10
        I[:, DVA] += c['kd'][:, 0] * cur.abs().mean(1)
        st = cur @ s.P.T
        gate = (s.kind < 2) & (s.G.sum(1) > 0)
        gt = torch.sigmoid(10 * (s.o @ s.G.T - GMID))
        I += torch.where(gate, c['fl'] * (1 - gt) * st * torch.where(s.kind == 1, s.x_['ka'], s.x_['kp']), 0.0)
        s.inj = I
        d = 0.0
        if s.pool is not None:
            s.pool += (s.o @ s.AS.T - s.pool) * (DT3 / s.at).clamp(max=1)
            d = s.ag * s.pool @ s.AT
            s.th = s.th - d
        ev = super().tick(M, learn)
        s.inj = u
        if s.pool is not None:
            s.th = s.th + d
        return ev

def cutmask(rows, n):
    m = np.zeros((n, N), bool)
    for i, r in enumerate(rows):
        if r:
            assert all((c in CLS for c in r)), r
            m[i] = np.isin(CI, [CLS.index(c) for c in r])
    return m
WIN = float(os.environ.get('BOUTWIN', 1.0))
GMID = float(os.environ.get('GMID', '0.5'))
WAVEGATE = os.environ.get('WAVEGATE', '1') != '0'
WAVEGATE_NOTE = None
NSC = int(os.environ.get('NSC', '2'))
TWAVE = os.environ.get('TWAVE', '0') != '0'
BSHARE = float(os.environ.get('BSHARE', '0.5'))
from wavetest import wavedir_t, TW_W
WAVEBUF = TW_W if TWAVE else 3

def wavedir_buf(KB):
    if len(KB) < WAVEBUF:
        return torch.zeros(KB[-1].shape[0], device=KB[-1].device)
    return wavedir_t(KB) if TWAVE else wavedir(KB[-1], KB[0])

def wavedir(a, b, lo=4, hi=20, mx=4, rmin=0.5):
    import torch as _t
    j = _t.arange(lo, min(hi, a.shape[1]), device=a.device)
    A = a[:, j]
    A = A - A.mean(1, keepdim=True)
    sa = A.pow(2).sum(1).sqrt()
    R = []
    for sft in range(-mx, mx + 1):
        jj = j - sft
        if jj.min() < 0 or jj.max() >= b.shape[1]:
            R.append(_t.full_like(sa, -2.0))
            continue
        B_ = b[:, jj]
        B_ = B_ - B_.mean(1, keepdim=True)
        sb = B_.pow(2).sum(1).sqrt()
        ok = (sa > 1e-09) & (sb > 1e-09)
        R.append(_t.where(ok, (A * B_).sum(1) / (sa * sb).clamp(min=1e-12), _t.full_like(sa, -2.0)))
    R = _t.stack(R, 1)
    best = R.argmax(1) - mx
    br = R.max(1).values
    if NSC > 0:

        def _sc(X):
            d = X.abs().mean(1, keepdim=True).clamp(min=1e-12) * 0.1
            g = _t.where(X > d, 1.0, _t.where(X < -d, -1.0, 0.0))
            c = _t.zeros(X.shape[0], device=X.device)
            last = _t.zeros_like(c)
            for k in range(g.shape[1]):
                gk = g[:, k]
                c = c + ((gk != 0) & (last != 0) & (gk != last)).float()
                last = _t.where(gk != 0, gk, last)
            return c
        wave = (_sc(a[:, j]) >= NSC) & (_sc(b[:, j]) >= NSC)
        br = _t.where(wave, br, _t.full_like(br, -2.0))
    return _t.where((br >= rmin) & (best != 0), best.sign().float(), _t.zeros_like(br))

def bouts(v, thr=0.05, dt=0.1, win=None, wd=None):
    T, B = v.shape
    w = int(round((WIN if win is None else win) / dt))
    if w > 1:
        k = np.ones(w) / w
        v = np.stack([np.convolve(v[:, b], k, 'same') for b in range(B)], 1)
    s = np.where(v >= thr, 1, np.where(v <= -thr, -1, 0))
    O = np.zeros((6, B))
    if wd is not None and WAVEGATE:
        wd = np.asarray(wd)[:T]
        for b in range(B):
            x = s[:, b]
            e = np.flatnonzero(np.diff(np.r_[0, x == -1, 0]))
            for i0, i1 in zip(e[::2], e[1::2]):
                q = wd[i0:i1, b]
                if (q == -1).sum() < max(1, int(np.ceil(BSHARE * len(q)))) if TWAVE else (q == -1).sum() <= (q == 1).sum():
                    s[i0:i1, b] = 0
    st = np.concatenate([np.ones((1, B), bool), s[1:] != s[:-1]])
    for j, q in enumerate((1, -1, 0)):
        m = s == q
        k = (st & m).sum(0)
        O[j] = np.where(k > 0, m.sum(0) * dt / np.maximum(k, 1), np.nan)
    for b in range(B):
        x = s[:, b]
        y = x[x != 0]
        O[3, b] = ((y[:-1] == 1) & (y[1:] == -1)).sum() / (T * dt / 60)
        e = np.flatnonzero(np.diff(np.r_[0, x == -1, 0]))
        O[4, b] = (e[1::2] - e[::2] >= 1 / dt).sum() / (T * dt / 60)
    O[5] = np.where((s == 1).any(0), np.where(s == 1, v, 0).sum(0) / np.maximum((s == 1).sum(0), 1), 0)
    return O
