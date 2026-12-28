"""innate/clamptest.py <npz> <seed> : ability 20, body sense, the held-middle test. Rule and marks: BODY-SENSE/SPEC.md (written first). SMOKE=1 = short run, numbers mean nothing."""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); A = sys.argv[:]; sys.argv = ['x']
from abilities import *
import innate as I_
f, seed = A[1], int(A[2]); dev = 'cuda'; W = 24; SM = os.environ.get('SMOKE') == '1'; T0, T1 = (4., 8.) if SM else (65., 245.); TC = 2. if SM else 60.
Z_ = np.load(HERE + '/' + f); o = np.argsort(-Z_['s'])[:int(os.environ.get('TOPN', 1))]; C = {k: Z_[k][o][np.arange(W) % len(o)].copy() for k in Z_.files if k in ALLP or k in WIDE or k in ('ag', 'at')}
BK = [I_.NM.index(x) for x in ('AVAL', 'AVAR', 'AVEL', 'AVER', 'AVDL', 'AVDR')]; R = {}
def hold(b, a, z, K, frac):      # joints a..z get the bend K (1/mm); the head part stays as it is, the part behind turns as a whole and keeps its own bends
    l_ = 1. / 25; cu = b.curv().clone(); cu[:, a:z + 1] = cu[:, a:z + 1] * (1 - frac) + K * frac; b.th = torch.cat([b.th[:, :1], b.th[:, :1] + torch.cumsum(cu * l_, 1)], 1)
def run(cut, a, z, K):
    I_.NOSTRETCH = 'all' if cut else NS0
    if cut: os.environ['KT_CELL'] = '0'
    else: os.environ['KT_CELL'] = KT0
    I_.LATCH = os.environ.get('LATCH', '1') != '0'; w = Hatchling(C, dev, seed, abil='all'); V = w.w_; V.often = 0.
    V.food[:] = 0; V.hat[:] = 0; V.source = lambda: torch.zeros(W, 5, GR, GR, device=dev); V.show(); V.av = {}; V.rep = torch.full((W, 2, 2), -500., device=dev); V.lamp = torch.full((W, 1, 2), -500., device=dev); V.tdir[:] = 0
    st = w.body.step; now = [0.]
    def step(*q, **k):
        u = st(*q, **k)
        if a is not None and now[0] >= TC: hold(w.body, a, z, K, min(1., (now[0] - TC) / 2.))
        return u
    w.body.step = step; X, F = [], []
    for k in range(int(T1 / DT3)):
        now[0] = k * DT3; w.tick(learn=False)
        if k % 4 == 0 and now[0] >= T0: X.append(w.body.curv().float().cpu().numpy()); F.append((w.o[:, BK].mean(1) < .5).cpu().numpy())
    X, F = np.array(X), np.array(F); n = F.sum(0); g = n >= (5 if SM else 100); sd = np.array([X[F[:, i], i].std(0) if g[i] else np.full(24, np.nan) for i in range(W)]); mn = np.array([X[F[:, i], i].mean(0) if g[i] else np.full(24, np.nan) for i in range(W)])
    q = lambda M, i, j: float(np.nanmean(M[:, i:j + 1])); return dict(sd_behind=q(sd, 15, 18), sd_ahead=q(sd, 4, 7), sd_short_behind=q(sd, 13, 16), mean_behind=q(mn, 15, 23), mean_behind_se=float(np.nanstd(np.nanmean(mn[:, 15:24], 1)) / max(g.sum(), 1) ** .5), held=q(mn, 8, 14), forward_share=float(F.mean()), worms=int(g.sum()), per_worm=np.nanmean(mn[:, 15:24], 1).round(3).tolist())
KT0 = os.environ.get('KT_CELL', '0'); NS0 = os.environ.get('NOSTRETCH', '')
if os.environ.get('CL_QUICK') == '1':      # 27 Dec 20:00: which bend line keeps the tail moving: free and held straight only, no verdict
    r = {a: run(False, *q) for a, q in (('free', (None, None, 0.)), ('straight', (8, 14, 0.)))}; [print(a, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items() if k != 'per_worm'}) for a, x in r.items()]
    print(f"QUICK straight/free behind {r['straight']['sd_behind'] / r['free']['sd_behind']:.2f} (main .99, 1.03; mark at most .6; real: drops) | behind while held {r['straight']['sd_behind']:.2f}"); sys.exit(0)
for nm, c_ in (('intact', False), ('cut', True)):
    arms = [('free', None, None, 0.), ('straight', 8, 14, 0.), ('+6', 8, 14, 6.), ('-6', 8, 14, -6.)] + ([] if c_ else [('+3', 8, 14, 3.), ('-3', 8, 14, -3.), ('short', 11, 12, 0.)]); r = {}
    for arm, a, z, K in arms: r[arm] = run(c_, a, z, K); print(nm, arm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r[arm].items() if k != 'per_worm'}, flush=True)
    H_ = [(0., 'straight'), (6., '+6'), (-6., '-6')] + ([] if c_ else [(3., '+3'), (-3., '-3')]); r['slope'] = float(np.polyfit([x for x, _ in H_], [r[y]['mean_behind'] for _, y in H_], 1)[0]); r['ratio_straight'] = r['straight']['sd_behind'] / r['free']['sd_behind']
    r['both_sides'] = bool(r['+6']['mean_behind'] > r['straight']['mean_behind'] > r['-6']['mean_behind']); r['ahead_ratio'] = r['straight']['sd_ahead'] / r['free']['sd_ahead']
    if not c_: r['short_ratio'] = r['short']['sd_short_behind'] / r['free']['sd_short_behind']
    R[nm] = r
I = R['intact']; void = not R['cut']['slope'] < .31; c1, c2, c3 = I['ratio_straight'] <= .6, .31 <= I['slope'] <= .93, I['both_sides']
R['verdict'] = 'VOID' if void else 'YES' if c1 and c2 and c3 else 'PART' if c2 else 'NO'
print(f"VERDICT 20 body sense: {R['verdict']} | straight hold {I['ratio_straight']:.2f} (at most .6) | slope {I['slope']:.2f} (.31 to .93, real .62) | both sides {c3} | cut worm slope {R['cut']['slope']:.2f} (under .31)" + (' | SMOKE, means nothing' if SM else ''))
print('RESULT ' + json.dumps(R))
