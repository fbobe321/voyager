"""run.py : one run of the paper's experiments.

    python run.py <experiment> <seed> <part>

part: free, touch, food, sated, grad, co2, scent, or touch_none (the touch test without any stimulus)
experiment:
    full              version 16
    no_connections    every chemical and electrical connection at strength zero
    one_set           parameter set 1 only, no fixed differences between worms
    remove:<cells>    output of these cells silenced and their electrical contacts cut, e.g. remove:PLML+PLMR
    lines_out:<g>     g = all, push, steer, memory, hold, pulse, tail (the groups of hand-made lines, see GROUPS)
    shuffle:<k>       shuffled wiring 1 to 5 (make_shuffles.py first)
    flat              the real wiring with all contacts of one size (make_shuffles.py first)

Needs an NVIDIA card, PyTorch, and the four input files (README). The result is one JSON line, also written to runs/."""
import json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SCORE, TOUCH = 'innate/scorecard.py', 'innate/touchtest.py'
T = dict(ALLON=1, TAP=1, TAILSENSE=1, HARSH_AT=.3)
PARTS = {'free': (SCORE, ['free'], {}), 'food': (SCORE, ['food'], dict(WN=192)), 'sated': (SCORE, ['food'], dict(WN=192, HUN0=.05)), 'grad': (SCORE, ['grad'], dict(WN=192)),
         'co2': (SCORE, ['cue'], dict(WN=192, CUE_ONLY='co2')), 'scent': (SCORE, ['cue'], dict(WN=192, CUE_ONLY='scent')), 'touch': (TOUCH, [], T), 'touch_none': ('innate/touchsham.py', [], dict(T, NOSTIM=1))}
GROUPS = dict(all=range(1, 43), push=(17, 31), steer=(5, 6, 7, 8, 10, 11, 12, 13, 14), memory=(30, 32, 33, 40), hold=(16, 20, 21), pulse=(41, 42), tail=(22, 23, 24, 38, 39))      # line numbers as in LINES.md


def settings():
    return dict(l.strip().split('=', 1) for l in open(os.path.join(HERE, 'main_v16.env')) if '=' in l)


def variant(name):
    """Copies of the saved brain with one thing changed."""
    path = os.path.join(HERE, f'start63_{name}.npz')
    if not os.path.exists(path):
        z = dict(np.load(os.path.join(HERE, 'start63.npz')))
        if name == 'noconn':
            z.update({k: np.zeros_like(z[k]) for k in ('gx', 'gi', 'gj')})
        else:
            n = len(z['s']); j = np.argsort(-z['s'])[int(name[3:]) - 1]
            z = {k: (v[j:j + 1] if v.ndim and len(v) == n else v) for k, v in z.items()}
        np.savez(path, **z)
    return os.path.basename(path)


def main(exp, seed, part):
    kind, _, what = exp.partition(':'); script, args, extra = PARTS[part]; env = settings(); brain = 'start63.npz'; pre = []
    env.update(TWAVE=1, DETERMINISTIC=1, TOPN=8, **extra)
    if kind == 'no_connections': brain = variant('noconn')
    elif kind == 'one_set': brain = variant('set1'); pre = ['innate/nojit.py']
    elif kind == 'remove': env.update(KO1=what, KOCUT=1)
    elif kind == 'lines_out': env['WIRE'] = ';'.join(w for i, w in enumerate(env['WIRE'].split(';'), 1) if i not in GROUPS[what])
    elif kind == 'shuffle': env.update(CONN=f'shuf/conn_s{what}.npz', SIGNS=f'shuf/signs_s{what}.npz')
    elif kind == 'flat': env.update(CONN='shuf/conn_flat.npz')
    elif kind != 'full': sys.exit(__doc__)
    out = subprocess.run([sys.executable] + pre + [script, brain, str(seed)] + args, cwd=HERE, env={**os.environ, **{k: str(v) for k, v in env.items()}}, capture_output=True, text=True)
    line = [l for l in out.stdout.split('\n') if l.startswith('RESULT ')]
    if not line: sys.exit(out.stdout[-2000:] + out.stderr[-3000:])
    os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True); name = f"{exp.replace(':', '_').replace('+', '_')}_{seed}_{part}.json"
    open(os.path.join(HERE, 'runs', name), 'w').write(line[-1][7:]); print(line[-1][7:])


if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[3] not in PARTS: sys.exit(__doc__)
    main(*sys.argv[1:])
