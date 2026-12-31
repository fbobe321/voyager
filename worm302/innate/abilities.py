"""The hand-made lines (a20_wire), the fullness signal to RIS (a16) and the defecation clock (a17). The older rule for each ability is still in the code and switched off by OFF in main_v16.env."""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import os
from innate import *
import innate as _I
from world import SENSES
IDX = lambda pat: [i for i, n in enumerate(NM) if re.match(pat, n)]
SC = {k: [NM.index(c) for c in v[0]] for k, v in SENSES.items()}
FWD = IDX('AVB|PVC')
HEAD_D = IDX('SMDD|RMDD')
HEAD_V = IDX('SMDV|RMDV')
SGAIN = {kv.split('=')[0]: float(kv.split('=')[1]) for kv in os.environ.get('SGAIN', '').replace(':', ',').split(',') if '=' in kv}

class Hatchling(InnateBrain):
    ALL = []

    def __init__(s, *a, abil=None, **k):
        ab = abil if abil is not None else os.environ.get('ABIL', 'all')
        s.abil = list(Hatchling.ALL) if ab == 'all' else [x for x in ab.split(',') if x]
        off_ = [x for x in os.environ.get('OFF', '').split(',') if x]
        s.abil = [x for x in s.abil if not any((x.startswith(o) for o in off_))]
        s.ixc = {}
        super().__init__(*a, **k)
        s.em = {}
        s.st = {}
        s.tt = 0.0
        z = torch.zeros(s.B, device=s.dev)
        s.hzlog = z.clone()
        s.trigger = z.bool()
        s.cancel = z.bool()
        s.extra = torch.zeros(s.B, len(NM), device=s.dev)
        s.hzmul = None
        s.fired = {}
        for n in s.abil:
            getattr(s, n + '_init', lambda: None)()
        s.hook()

    def hook(s):
        s.S = None
        orig = s.w_.sense

        def sense(*a):
            S, ev = orig(*a)
            for k_, g_ in SGAIN.items():
                S[k_] = S[k_] * g_
            s.S = S
            return (S, ev)
        s.w_.sense = sense

    def plate(s):
        super().plate()
        if hasattr(s, 'em'):
            s.hook()

    def kn(s, name, default):
        v = getattr(s, 'KN', {}).get(name)
        return float(os.environ.get(name, default)) if v is None else v

    def lv(s, key):
        return s.S[key]

    def dev_(s, key, tau=10.0, src=None):
        x = s.S[src or key]
        a = s.em.setdefault(key, x.clone())
        d = x - a
        s.em[key] = a + DT3 / tau * d
        return d

    def hz(s, x):
        s.hzlog = s.hzlog + x

    def trig(s, m, name=''):
        s.trigger = s.trigger | m
        if os.environ.get('NOFIRED') != '1':
            s.fired[name] = s.fired.get(name, 0.0) + m.float().sum().item()

    def stop(s, m):
        s.cancel = s.cancel | m

    def put(s, cells, cur):
        key = id(cells)
        ix = s.ixc.get(key)
        ix = s.ixc[key] = (cells, torch.as_tensor(cells, device=s.dev)) if ix is None else ix
        s.extra[:, ix[1]] += cur[:, None] if cur.dim() == 1 else cur

    def tick(s, M=None, learn=True):
        s.hzlog.zero_()
        s.trigger = torch.zeros_like(s.trigger)
        s.cancel = torch.zeros_like(s.cancel)
        s.extra.zero_()
        s.tt += DT3
        if s.tt > 5 and s.S is not None:
            for n in s.abil:
                getattr(s, n)()
        s.hzmul = torch.exp(s.hzlog.clamp(-4, 4))
        return super().tick(M, learn)

def ability(f):
    Hatchling.ALL.append(f.__name__)
    setattr(Hatchling, f.__name__, f)
    return f

def init(name):

    def d(f):
        setattr(Hatchling, name + '_init', f)
        return f
    return d
TH = dict(front=0.3, tail=0.3, nose=0.3, harsh=0.3, repel=0.3, light=0.5)

def cdev(s, key, cells, tau=10.0):
    k = id(cells)
    ix = s.ixc.get(k)
    ix = s.ixc[k] = (cells, torch.as_tensor(cells, device=s.dev)) if ix is None else ix
    x = s.o[:, ix[1]].mean(1)
    a = s.em.setdefault(key, x.clone())
    d = x - a
    s.em[key] = a + DT3 / tau * d
    return d
Hatchling.cdev = cdev

def onfood(s):
    return s.S['lawn'].clamp(0, 1)
Hatchling.onfood = onfood

def steer(s, key, rise, gain):
    hb = torch.tanh(s.body.curv().float()[:, :4].mean(1) / 3)
    c = s.em.setdefault('steer_' + key, torch.zeros_like(hb))
    c = c + DT3 / 2.0 * (rise * hb - c)
    s.em['steer_' + key] = c
    s.put(HEAD_D, gain * c)
    s.put(HEAD_V, -gain * c)
Hatchling.steer = steer

@init('a01_straight')
def _(s):
    import innate
    innate.TRIM_HEAD = -0.5
    innate.TRIM_FREEZE = float(os.environ.get('TRIM_FREEZE', 60.0))
    s.trim = 1.0

@ability
def a01_straight(s):
    pass

@ability
def a02_backup(s):
    pass

@init('a03_turn')
def _(s):
    s.turn = float(os.environ.get('TURN_FIX', 0.0))

@ability
def a03_turn(s):
    pass

@ability
def a04_food(s):
    lk = os.environ.get('FOOD_LINK', '1') == '1' and hasattr(s, 'g2')
    rise = (-s.S['smellA'] * (s.g2[:, AWCL_] if lk else 1.0) + s.S['smellB'] * (s.g2[:, AWCR_] if lk else 1.0)).clamp(-1, 1) * 2
    s.hz(-float(os.environ.get('FOOD_HZ', 2.0)) * rise)
    s.steer('food', rise, float(os.environ.get('FOOD_STEER', 0.0)))

@ability
def a05_salt(s):
    rise = (s.S['saltup'] - s.S['saltdown']).clamp(-1, 1) * 2
    s.hz(-1.0 * rise)
    s.steer('salt', rise, float(os.environ.get('SALT_STEER', 0.0)))

@ability
def a06_slow(s):
    f = s.onfood()
    s.st['onfood'] = f
    s.put(FWD, -float(os.environ.get('SLOW', 0.0)) * f * (1 + s.hun))

@ability
def a07_eat(s):
    e = s.kn('EAT', 1.0)
    if torch.is_tensor(e) or e > 0:
        f = s.onfood()
        s.pump = (1 - e) * s.pump + e * (s.kn('EAT_OFF', 0.15) + (s.kn('EAT_ON', 0.9) - s.kn('EAT_OFF', 0.15)) * f)
    s.st['pump'] = s.pump

@ability
def a08_search(s):
    f = s.st.get('onfood')
    f = s.onfood() if f is None else f
    t = s.st.setdefault('offt', torch.full_like(f, 1000000.0))
    t = torch.where(f > 0.5, torch.zeros_like(t), t + DT3)
    s.st['offt'] = t
    s.hz(torch.where(t < s.kn('SEARCH_T', 900.0), 0 * t + s.kn('SEARCH_HZ', 3.0), torch.where(t < 100000.0, torch.full_like(t, -0.7), torch.zeros_like(t))) * (f < 0.5).float())

@ability
def a09_touch(s):
    fr = s.lv('front') > TH['front']
    tl = s.lv('tail') > TH['tail']
    s.st['fr'], s.st['tl'] = (fr, tl)
    s.trig(fr & ~tl, 'front')
    s.stop(tl & ~fr)
    k = s.st.setdefault('tlt', torch.zeros(s.B, device=s.dev))
    k = torch.where(tl & ~fr, torch.full_like(k, 2.0), k - DT3)
    s.st['tlt'] = k
    s.put(FWD, s.kn('TAIL_FIX', 1.0) * (k > 0).float())
    tg = s.kn('TAIL_GAIN', 0.0)
    if torch.is_tensor(tg) or tg > 0:
        g0 = s.st.setdefault('gm0', s.x_['gm'].clone())
        s.x_['gm'] = g0 * (1 + tg * (k > 0).float())[:, None]
    s.hz(-s.kn('TAIL_HOLD', 3.0) * (k > 0).float())
    if os.environ.get('TAIL_CANCEL') == '1':
        s.cancel = s.cancel | (k > 0)

@ability
def a10_nose(s):
    s.trig(s.lv('nose') > TH['nose'], 'nose')
    h = s.lv('harsh') > TH['harsh']
    tl = s.lv('tail') > TH['tail']
    s.trig(h & ~tl, 'harsh')

@ability
def a11_repel(s):
    d = s.lv('repel')
    s.trig(d > TH['repel'], 'repel')
    s.hz((4.0 * s.dev_('repel')).clamp(-3, 3))

@ability
def a12_gas(s):
    s.hz((float(os.environ.get('GAS_HZ', 15.0)) * s.lv('co2')).clamp(-3, 3))
    s.hz((2.0 * s.dev_('o2up')).clamp(-3, 3))
    s.hz((2.0 * s.dev_('o2down')).clamp(-3, 3))

@ability
def a13_temp(s):
    s.hz((1.0 * s.lv('warm')).clamp(-3, 3))

@ability
def a14_light(s):
    s.trig(s.lv('light') > TH['light'], 'light')

@ability
def a15_scent(s):
    e = os.environ
    m0 = 1.0 if e.get('SCENT_LV') == '1' else 2.0 if float(e.get('SCENT_FAST', 1.0)) <= 0 else 4.0
    mode = s.kn('SCENT_MODE', m0)
    mode = mode if torch.is_tensor(mode) else torch.full((s.B,), float(mode), device=s.dev)
    tau = s.kn('SCENT_TAU', 10.0)
    fast = s.kn('SCENT_FAST', 1.0)
    fast = fast.clamp(min=0.1) if torch.is_tensor(fast) else max(fast, 0.1)
    lvl = s.lv('scent')
    ds = s.dev_('scent', tau)
    df = s.dev_('scent_fast_', fast, 'scent')
    x = torch.where(mode == 4, ds - df, torch.where(mode == 1, lvl, torch.where(mode == 2, ds, torch.where(mode == 3, ds.clamp(max=0), (ds - df).clamp(min=0)))))
    s.hz((s.kn('SCENT_HZ', 200.0) * x).clamp(-3, 3))
RIS = IDX('RIS$')

@ability
def a16_rest(s):
    f = s.st.get('onfood')
    f = s.onfood() if f is None else f
    q = ((s.hun < float(os.environ.get('REST_HUN', 0.3))) & (f > 0.5)).float()
    s.st['rest'] = q
    s.put(RIS, float(os.environ.get('REST_RIS', 2.0)) * q)
    if os.environ.get('REST_CELLS') != '1':
        s.put(FWD, -1.5 * q)
        s.hz(-2.0 * q)
    if os.environ.get('REST_CANCEL') == '1':
        s.cancel = s.cancel | (q > 0)
REAR = IDX('DB0[67]$|VB1[01]$|DA0[89]$|VA1[12]$')
REAR_V = IDX('VB1[01]$|VA1[12]$')
REAR_D = IDX('DB0[67]$|DA0[89]$')
DEF_V = float(os.environ.get('DEF_V', 1.0))
DEFN = IDX('AVL$|DVB$')

@ability
def a17_defecate(s):
    c = s.st.setdefault('clock', 47.0 * torch.rand(s.B, device=s.dev, generator=s.gen))
    c = c + DT3 * (s.hun < 0.9).float()
    go = c % 47.0 < 1.0
    s.st['clock'] = c
    q = float(os.environ.get('DEF_AMP', 1.5)) * (go & (s.back <= 0 if hasattr(s, 'back') else go)).float()
    if os.environ.get('DEF_CELLS') == '1':
        s.put(DEFN, q)
    elif DEF_V > 0:
        s.put(REAR_V, q)
        s.put(REAR_D, -DEF_V * q)
    else:
        s.put(REAR, q)

@ability
def a18_tap(s):
    fr, tl = (s.st.get('fr'), s.st.get('tl'))
    if fr is None:
        fr = s.lv('front') > TH['front']
        tl = s.lv('tail') > TH['tail']
    both = fr & tl
    s.trig(both, 'tap')
    s.cancel = s.cancel & ~both

def wire_parse(a):
    if a.split('=')[1][:1] in 'SM':
        sec, _, st = a.split('=')[1][1:].partition(':')
        return ([n for n in a.split('>')[0].split('+') if n in NM], [n for n in a.split('>')[1].split('=')[0].split('+') if n in NM], float(st.split('@')[0]), a.split('=')[1][0], float(st.split('@')[1]) if '@' in st else None, float(sec))
    return ([n for n in a.split('>')[0].split('+') if n in NM], [n for n in a.split('>')[1].split('=')[0].split('+') if n in NM], float(a.split('=')[1].lstrip('LTFZ').split('@')[0]), a.split('=')[1][0] if a.split('=')[1][0] in 'LTFZ' else 'R', float(a.split('@')[1]) if '@' in a else None, None)
WIRE = [wire_parse(a) for a in os.environ.get('WIRE', '').split(';') if '>' in a]
DIAL = [(int(x.split(':')[0]), x.split(':')[1].split('=')[0], [float(v) for v in x.split('=')[1].split(',')]) for x in os.environ.get('DIAL', '').split(';') if ':' in x]
DIAL_G = int(os.environ.get('G', 8))
WIRE_G2 = os.environ.get('WIRE_G2') == '1'
WIRE_SD = float(os.environ.get('WIRE_SD', 0.0))
WIRE_FLOOR = float(os.environ.get('WIRE_FLOOR', 0.0))

@ability
def a20_wire(s):
    for j, (src, dst, g, md, fl, sec) in enumerate(WIRE):
        o = s.o[:, [NM.index(n) for n in src]].mean(1) if not WIRE_G2 else (s.o[:, [NM.index(n) for n in src]] * s.g2[:, [NM.index(n) for n in src]]).mean(1)
        a = s.st.get(('wire', j))
        a = o.clone() if a is None else a + DT3 / 30.0 * (o - a)
        s.st['wire', j] = a
        if DIAL:
            if 'dial' not in s.st:
                ix_ = torch.arange(o.shape[0], device=o.device) % DIAL_G % len(DIAL[0][2])
                s.st['dial'] = {(jj % len(WIRE), f_): torch.as_tensor(vv, device=o.device, dtype=o.dtype)[ix_] for jj, f_, vv in DIAL}
            g = s.st['dial'].get((j, 'g'), g)
            fl = s.st['dial'].get((j, 't'), fl)
        v = s.st.get(('wv', j))
        v = torch.full_like(o, 0.0001) if v is None else v + DT3 / 30.0 * ((o - a) ** 2 - v)
        s.st['wv', j] = v
        if ('wd', j) not in s.st:
            s.st['wd', j] = [NM.index(n) for n in dst]
        if md in 'SM':
            m = s.st.get(('ws', j))
            m = o.clone() if m is None else m + DT3 / sec * (o - m)
            s.st['ws', j] = m
            u_ = m - (WIRE_FLOOR if fl is None else fl)
            s.put(s.st['wd', j], g * (u_ if md == 'M' else u_.clamp(min=0)))
        else:
            sd = WIRE_SD if fl is None or md in 'LT' else fl
            s.put(s.st['wd', j], g * (o - (WIRE_FLOOR if fl is None else fl) if md == 'L' else o - a if md == 'T' else (a - o - sd * v.sqrt()).clamp(min=0) if md == 'F' else (o - a > sd * v.sqrt()).float() if md == 'Z' else (o - a - sd * v.sqrt()).clamp(min=0)))
