"""innate/dvabend.py <npz> <seed> : what DVA says about the bend . A measurement, no pass mark.
The brain runs as in the scorecard's quiet plate. FREE: the real body's bend. Then the bend the brain FEELS is replaced (the body still moves, so nothing else is changed): flat, held to one side, held to the
other, a travelling wave of the same size, and a slow ramp from flat to twice that size. Prints DVA's mean output (0..1), and the signed mean bend beside the mean size of the bend."""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); A = sys.argv[:]; sys.argv = ['x']
from abilities import *
import innate as I_
f, seed = A[1], int(A[2]); dev = 'cuda'; W = 24; Z_ = np.load(HERE + '/' + f); o = np.argsort(-Z_['s'])[:int(os.environ.get('TOPN', 1))]
C = {k: Z_[k][o][np.arange(W) % len(o)].copy() for k in Z_.files if k in ALLP or k in WIDE or k in ('ag', 'at')}; D = I_.NM.index('DVA'); R = {}; amp = None
for arm in ('free', 'flat', 'hold+', 'hold-', 'wave', 'ramp'):
    I_.LATCH = os.environ.get('LATCH', '1') != '0'; w = Hatchling(C, dev, seed, abil='all'); V = w.w_; V.often = 0.
    V.food[:] = 0; V.hat[:] = 0; V.source = lambda: torch.zeros(W, 5, GR, GR, device=dev); V.show(); V.av = {}; V.rep = torch.full((W, 2, 2), -500., device=dev); V.lamp = torch.full((W, 1, 2), -500., device=dev); V.tdir[:] = 0
    real = w.body.curv; now = [0.]; jt = torch.arange(24, device=dev).float()
    def felt(arm=arm, real=real, now=now, jt=jt):
        r = real(); t = now[0]
        if arm == 'free' or t < 60: return r
        one = torch.ones_like(r)
        if arm == 'flat': return 0 * one
        if arm == 'hold+': return amp * one
        if arm == 'hold-': return -amp * one
        if arm == 'wave': return (amp * math.pi / 2 * torch.sin(2 * math.pi * (1.5 * jt / 24 - .5 * t))).to(r.dtype)[None] * one
        return 2 * amp * min(1., (t - 60) / 60) * one
    w.body.curv = felt; O, S, M, T = [], [], [], []
    for k in range(int(120 / DT3)):
        now[0] = k * DT3; w.tick(learn=False)
        if k % 4 == 0 and now[0] >= 62: c = felt(); O.append(w.o[:, D].float().cpu().numpy()); S.append(c.mean(1).float().cpu().numpy()); M.append(c.abs().mean(1).float().cpu().numpy()); T.append(now[0])
    O, S, M, T = map(np.array, (O, S, M, T))
    if arm == 'free': amp = float(M.mean()); R['signed_over_size'] = float(np.abs(S).mean() / M.mean()); R['size_mean'] = amp; R['size_sd_in_time'] = float(M.std(0).mean()); R['corr_DVA_size'] = float(np.nanmean([np.corrcoef(O[:, i], M[:, i])[0, 1] for i in range(W)]))
    R[arm] = dict(DVA=float(O.mean()), sd_worms=float(O.mean(0).std()), sd_time=float(O.std(0).mean()))
    if arm == 'ramp': R[arm]['by_quarter'] = [float(x.mean()) for x in np.array_split(O, 4)]
    print(arm, R[arm], flush=True)
print('RESULT ' + json.dumps(R))
