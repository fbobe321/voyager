"""innate/sigcheck.py <npz> <seed> : the signal check (the idea of such a check is credited to the r-elegans project, github.com/nih-niddk-mbs/r-elegans; no code of theirs is used). For each cell on the paths of the open abilities: its voltage, its release threshold, how steep it
is, how much it lets through, and how much that changes, while crawling forward, while backing, and at tail touch. A cell is flagged STUCK LOW (output under .05 and hardly moving), STUCK HIGH (over .95) or FLAT
(spread under .03). Reads only."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); A = sys.argv[:]; sys.argv = ['x']
from abilities import *
import innate as I_
f, seed = A[1], int(A[2]); dev = 'cuda'; W = 24; Z_ = np.load(HERE + '/' + f); o = np.argsort(-Z_['s'])[:int(os.environ.get('TOPN', 1))]; C = {k: Z_[k][o][np.arange(W) % len(o)].copy() for k in Z_.files if k in ALLP or k in WIDE or k in ('ag', 'at')}
P = dict(search='AWCL AWCR AWAL AWAR ASKL ASKR CEPDL CEPDR ADEL PDEL AIBL AIBR AIYL AIZL RIML RIMR RIS', tail='PLML PLMR PVM LUAL LUAR PVCL PVCR PVDL', speed='AVBL AVBR DB01 DB02 DB03 DB04 DB05 DB06 DB07 VB01 VB03 VB05 VB08 VB11 DD02 VD05', body='DVA DB04 DB07 VB08 VB11 DA04 DA07 DA08 DA09 VA04 VA10 VA11 VA12', command='AVAL AVAR AVDL AVDR AVEL AVER')
N_ = sorted({c for v in P.values() for c in v.split()}); ix = [I_.NM.index(c) for c in N_]; I_.LATCH = os.environ.get('LATCH', '1') != '0'; w = Hatchling(C, dev, seed, abil='all'); V = w.w_; V.often = 0.
V.food[:] = 0; V.hat[:] = 0; V.source = lambda: torch.zeros(W, 5, GR, GR, device=dev); V.show(); V.av = {}; V.rep = torch.full((W, 2, 2), -500., device=dev); V.lamp = torch.full((W, 1, 2), -500., device=dev); V.tdir[:] = 0
bk = [I_.NM.index(c) for c in ('AVAL', 'AVAR', 'AVEL', 'AVER', 'AVDL', 'AVDR')]; O, U, B = [], [], []
for k in range(int(240 / DT3)):
    w.tick(learn=False)
    if k % 4 == 0 and k * DT3 >= 60: O.append(w.o[:, ix].float().cpu().numpy()); U.append(w.v[:, ix].float().cpu().numpy()); B.append((w.o[:, bk].mean(1) > .5).cpu().numpy())
O, U, B = map(np.array, (O, U, B)); th = w.th.expand(W, -1)[:, ix].mean(0).cpu().numpy(); g = (I_.BETA * w.ln.exp() if hasattr(I_, 'BETA') else w.ln.exp()).expand(W, -1)[:, ix].mean(0).cpu().numpy(); R = {}
print('cell      voltage  threshold  gap/spread  steep | out fwd  out back  spread(time) | flag')
for pth, cells in P.items():
    print('--', pth)
    for c in cells.split():
        i = N_.index(c); a = O[:, :, i]; sd = float(a.std(0).mean()); m = float(a.mean()); fw, bw = float(a[~B].mean()), float(a[B].mean()); v = float(U[:, :, i].mean()); vs = float(U[:, :, i].std(0).mean())
        fl = 'STUCK LOW' if m < .05 and sd < .03 else 'STUCK HIGH' if m > .95 and sd < .03 else 'FLAT' if sd < .03 else ''; R[c] = dict(v=v, th=float(th[i]), v_sd=vs, steep=float(g[i]), fwd=fw, back=bw, sd=sd, flag=fl)
        print(f'{c:6s} {v:9.3f} {th[i]:9.3f} {(v - th[i]) / max(vs, 1e-6):9.1f} {g[i]:8.1f} | {fw:7.3f} {bw:8.3f} {sd:10.3f} | {fl}')
print('RESULT ' + json.dumps(R))
