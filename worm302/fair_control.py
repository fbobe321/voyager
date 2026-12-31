"""fair_control.py <with_stimuli.npz> <without.npz> : the control for the touch test. Both files are out/touch_vw.npz of innate/touchsham.py, same seed, the second with NOSTIM=1.
For every stimulus it prints three shares: windows counted with the stimulus; the same worms 10 s later (the control used first; too low, the worm is still held off backing); and worms never stimulated, 9 windows each at random times, weighted to the same speeds in the 2 s before."""
import sys
import numpy as np
BINS = [-.02, .1, .3, .5]      # mm/s


def window(v, wave, i, w):
    after, before = v[i + 5:i + 25, w].mean(0), v[i - 20:i, w].mean(0); back = (after < -.02) & ((wave[i + 5:i + 25, w] == -1).mean(0) >= 1 / 3)
    return back, (after - before > .02) & ~back, before


def shares(stim, none):
    S, N = np.load(stim), np.load(none); kinds = [str(k) for k in S['kinds']]; G = int(S['G']); rng = np.random.default_rng(1); back, up, before = [], [], []
    for x in range(G * len(kinds)):
        for t in rng.uniform(60, 240, 9): b, u, s = window(N['WIRED_vel'], N['WIRED_wd'], int(round(t * 10)), slice(x, x + 1)); back.append(b[0]); up.append(u[0]); before.append(s[0])
    back, up, cls = np.array(back, float), np.array(up, float), np.digitize(before, BINS); out = {}
    for i, k in enumerate(kinds):
        w = slice(i * G, i * G + G); a, b = ([window(S['WIRED_vel'], S['WIRED_wd'], (60 + 20 * n + off) * 10, w) for n in range(9)] for off in (0, 10)); j, y = (1, up) if k == 'tail' else (0, back)
        p = np.bincount(np.digitize(np.concatenate([x[2] for x in a]), BINS), minlength=5) / (9. * G); r = np.array([y[cls == c].mean() if (cls == c).any() else np.nan for c in range(5)])
        out[k] = [float(np.mean([x[j] for x in a])), float(np.mean([x[j] for x in b])), float(np.nansum(p * r) / p[np.isfinite(r)].sum())]
    return out


if __name__ == '__main__':
    for k, (a, b, c) in shares(*sys.argv[1:3]).items(): print(f'{k:6} with stimulus {a:.3f}   10 s later {b:.3f}   never stimulated {c:.3f}   margin {a - c:+.3f}')
