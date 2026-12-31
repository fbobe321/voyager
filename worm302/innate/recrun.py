"""Runs another script unchanged and records body, cells and senses to out/."""
import sys, os, json, runpy, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
A = sys.argv[1:]
ARG = A[1:]
sys.argv = ['x']
import abilities as A_, torch, atexit
from abilities import Hatchling, NM, DT3
from world import KEY, SIZE
REC = []
PART = ARG[2] if len(ARG) > 2 else 'touch'
CUE = os.environ.get('CUE_ONLY', '')
TOUCH = 'touchtest' in A[0]
KINDS = ['front', 'tail', 'nose', 'harsh', 'repel', 'light', 'tap']
TK = ('front', 'tail', 'nose', 'harsh', 'repel', 'light')
n_arm = [0]
f = lambda x: x.detach().float().cpu().numpy()

class Log:

    def __init__(s, w):
        s.w = w
        s.B = w.B
        s.film = [i * 8 for i in range(s.B // 8)] if TOUCH else [int(x) for x in os.environ.get('FILM', '0').split(',')]
        s.ix = torch.as_tensor(s.film, device=w.dev)
        s.k = 0
        s.a = {k: [] for k in ('t', 'cells', 'muscles', 'body', 'pump', 'hunger', 'sense')}
        s.c = {k: [] for k in ('t', 'body', 'nose_levels', 'touch_signals', 'pump', 'hunger')}
        s.ev = []
        s.on = np.zeros(s.B, bool)
        s.rp = None
        s.start = None
        n_arm[0] += 1
        s.n = n_arm[0]

    def plate(s):
        V = s.w.w_
        return f(V.map[s.ix]).astype('f2')

    def step(s):
        w, V, ix = (s.w, s.w.w_, s.ix)
        t = (s.k + 1) * DT3
        s.k += 1
        if s.start is None:
            s.start = s.plate()
            s.tdir = f(V.tdir[ix])
            s.isA = f(V.isA)
        P = w.body.pts()
        a = s.a
        a['t'].append(t)
        a['cells'].append(f(w.o[ix]).astype('f2'))
        a['muscles'].append(f(w.mus[ix]).astype('f2'))
        a['body'].append(f(P[ix]))
        a['pump'].append(f(w.pump[ix]))
        a['hunger'].append(f(w.hun[ix]))
        a['sense'].append(f(torch.stack([w.S[k][ix] for k in KEY], 1)).astype('f2'))
        left = f(V.left) if torch.is_tensor(V.left) else np.zeros(s.B)
        on = left > 0
        new = on & ~s.on
        s.on = on
        if new.any():
            no = f(w.body.nose())
            wh, fo = (f(V.where), f(V.force))
            for j in np.flatnonzero(new):
                s.ev.append((round(t, 3), int(j), 'touch', float(wh[j]), float(fo[j]), float(no[j, 0]), float(no[j, 1])))
        q = np.concatenate([f(V.rep).reshape(s.B, -1)[:, :2], f(V.lamp).reshape(s.B, -1)[:, :2]], 1)
        if s.rp is not None:
            for nm, z in (('drop', slice(0, 2)), ('light', slice(2, 4))):
                for j in np.flatnonzero((np.abs(q[:, z] - s.rp[:, z]) > 0.5).any(1) & (q[:, z] > -100).all(1) & ~(s.rp[:, z] > -100).all(1)):
                    s.ev.append((round(t, 3), int(j), nm, 0.0, 0.0, float(q[j, z][0]), float(q[j, z][1])))
        s.rp = q
        if s.k % 4 == 0:
            no = w.body.nose()
            c = s.c
            F = V.at(no[:, None])[:, :, 0]
            T = 20 + ((no - SIZE / 2) * V.tdir).sum(-1)
            c['t'].append(t)
            c['body'].append(f(P))
            c['nose_levels'].append(f(torch.cat([F, T[:, None]], 1)))
            c['touch_signals'].append(f(torch.stack([w.S[k] for k in TK], 1)).astype('f2'))
            c['pump'].append(f(w.pump).astype('f2'))
            c['hunger'].append(f(w.hun).astype('f2'))

    def save(s):
        if not s.k:
            return
        s.end = s.plate()
        nm = f"out/rec_{PART}{('_' + CUE if CUE else '')}_{('main' if s.n == 1 else 'arm%d' % s.n)}.npz"
        os.makedirs('out', exist_ok=True)
        np.savez_compressed(nm, **{'film_' + k: np.array(v) for k, v in s.a.items()}, **{'all_' + k: np.array(v) for k, v in s.c.items()}, film_worms=np.array(s.film), film_groups=np.array(KINDS[:len(s.film)] if TOUCH else ['']), cell_names=np.array(NM), sense_names=np.array(KEY), level_names=np.array(['smellA', 'smellB', 'CO2', 'scent', 'salt', 'food', 'temperature']), touch_names=np.array(TK), plate_start=s.start, plate_end=s.end, plate_names=np.array(['smellA', 'smellB', 'CO2', 'scent', 'salt', 'food']), warm_direction=s.tdir, food_smell_is_A=s.isA, events=np.array(s.ev, dtype=[('t', 'f8'), ('worm', 'i4'), ('kind', 'U6'), ('where_0head_1tail', 'f4'), ('force_uN', 'f4'), ('x', 'f4'), ('y', 'f4')]), info=json.dumps(dict(version='main 16', seed=ARG[1], part=PART, cue=CUE, arm=s.n, abilities=s.w.abil, wire_lines=len(A_.WIRE), plate_mm=SIZE, worms=s.B, env={k: os.environ[k] for k in ('WIRE', 'OFF', 'KP_X', 'KT_CELL', 'WN', 'HUN0', 'NOCUE_WIRE') if k in os.environ}, note='the tail touch goes to the tail touch cells only (signal .9 for .5 s), without a push on the body')))
        print('REC', nm, s.k, 'steps', len(s.ev), 'events', f'{os.path.getsize(nm) / 1000000.0:.0f} MB', flush=True)
        s.k = 0
init, tick = (Hatchling.__init__, Hatchling.tick)

def init2(s, *a, **k):
    if REC:
        REC.pop().save()
    init(s, *a, **k)
    s.rec_ = Log(s) if s.abil else None
    if s.rec_:
        REC.append(s.rec_)

def tick2(s, *a, **k):
    e = tick(s, *a, **k)
    if s.rec_:
        s.rec_.step()
    return e
Hatchling.__init__, Hatchling.tick = (init2, tick2)
atexit.register(lambda: REC and REC.pop().save())
sys.argv = [A[0]] + ARG
runpy.run_path(A[0], run_name='__main__')
