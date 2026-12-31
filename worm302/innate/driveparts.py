"""Size of every current into the command neurons. driveparts.py <seed> <bare|food|lawn>"""
import sys, os, re, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
A = sys.argv[:]
sys.argv = ['x']
from abilities import *
import abilities as Q
W = 16
Z_ = np.load(HERE + '/start63.npz')
o = np.argsort(-Z_['s'])[:8]
C = {k: Z_[k][o][np.arange(W) % 8].copy() for k in Z_.files if k in ALLP or k in WIDE or k in ('ag', 'at')}
w = Hatchling(C, 'cuda', int(A[1]), abil='all', kt=None)
V = w.w_
V.often = 0.0
if A[2] == 'bare':
    V.food[:] = 0
    V.hat[:] = 0
    V.source = lambda: torch.zeros(W, 5, GR, GR, device='cuda')
    V.show()
    V.av = {}
if A[2] == 'lawn':
    V.food[:] = 1.0
    V.show()
import brain as B
CM = B.CMD
cm = torch.tensor(CM, device='cuda')
own = [j for j, l in enumerate(Q.WIRE) if set(l[0]) <= {NM[i] for i in CM} and set(l[1]) <= {NM[i] for i in CM}]
S = {}
n = 0
put0 = w.put
cur = {}
import innate as I_
F = {}

def spy(cells, c):
    z = F.setdefault(id(cells), None)
    cur.setdefault('all', []).append((cells, c))
    put0(cells, c)
w.put = spy
add = lambda k, x: S.__setitem__(k, S.get(k, 0) + x[:, cm].abs().mean(0))
on = off = 0
X = [0, 0]
nx = [0, 0]
AD = [NM.index(x) for x in ('ADEL', 'ADER')]
CE = [NM.index(x) for x in ('CEPDL', 'CEPDR', 'CEPVL', 'CEPVR', 'ADEL', 'ADER')]
for k in range(int(100 / DT3)):
    o0, v0, sw0, wo0 = (w.o.clone(), w.v.clone(), w.sw.clone(), w.wo.clone())
    cur.clear()
    w.tick(learn=False)
    if k * DT3 < 20 or k % 4:
        continue
    nl = len(Q.WIRE)
    P = cur.get('all', [])[-nl:]
    a, b = (w.z(), w.z())
    for j, (cells, c) in enumerate(P):
        t = a if j in own else b
        t[:, cells] += c[:, None]
    y = w.W_ * o0[:, w.fr]
    ch = w.z().index_add_(1, w.to, y * w.e)
    gp = w.z().index_add_(1, w.ga, w.gj * (v0[:, w.gb] - v0[:, w.ga])).index_add_(1, w.gb, w.gj * (v0[:, w.ga] - v0[:, w.gb]))
    fb = w.z()
    fb[:, cm] = torch.where(w.FW, w.c['sf'], w.c['ss']) * w.sw
    pl = w.z()
    pl[:, cm] = torch.where(w.FW, w.c['pf'], w.c['pl']) * torch.sigmoid(20 * (o0[:, cm] - w.c['po'])) * w.wo
    no = w.z()
    no[:, cm] = w.cn
    sh = w.ag * w.pool @ w.AT
    for q, x in (('lines from other cells', b), ('lines among command cells', a), ('chemical contacts', ch), ('electrical contacts', gp), ('own feedback', fb), ('plateau', pl), ('slow noise', no), ('monoamine threshold shift', sh)):
        add(q, x)
    n += 1
    f = torch.tanh(2 * V.at(w.body.nose()[:, None])[:, 5, 0]) > 0.3
    x9 = w.o[:, CE].mean(1)
    for i_, m in ((0, ~f), (1, f)):
        if m.any():
            X[i_] += float(x9[m].sum())
            nx[i_] += int(m.sum())
print('seed', A[1], A[2], '| lines among command cells:', [j + 1 for j in own], '| samples', n)
G = ('AVA', 'AVE', 'AVD', 'AVB', 'PVC')
print(f"{'':28}" + ''.join((f'{g:>9}' for g in G)))
for q, x in S.items():
    x = (x / n).cpu().numpy()
    print(f'{q:28}' + ''.join((f'{np.mean([x[i] for i, c in enumerate(CM) if NM[c].startswith(g)]):9.3f}' for g in G)))
print('CEP and ADE output off food %.3f (n %d), on food %.3f (n %d): line 9 gives %+.3f and %+.3f' % (X[0] / max(nx[0], 1), nx[0], X[1] / max(nx[1], 1), nx[1], 0.6 * (X[0] / max(nx[0], 1) - 0.35), 0.6 * (X[1] / max(nx[1], 1) - 0.35)))
