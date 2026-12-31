"""Settings that act on named cells (bend feeling, tail cells, back-up state). Every switch comes from the environment; version 16 uses the ones in main_v16.env. The older rule-based switches are still in the code and are off."""
import sys, os, re
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from brain import *
from brain import AWCL_, AWCR_
import numpy as np, torch
TAILN = int(os.environ.get('TAILN', 7))
KT = float(os.environ.get('KT', 2.0))
AMP = float(os.environ.get('AMP', 2.0))
HOMEO = os.environ.get('HOMEO', '')
HO_N = int(1200)
HO_G = float(os.environ.get('HO_G', 2.0))
HO_MAX = float(os.environ.get('HO_MAX', 30.0))
SPLIT = float(os.environ.get('SPLIT', 0.0))
ZHAZ = float(os.environ.get('ZHAZ', 0.0))
ZCELL = float(os.environ.get('ZCELL', 0.0))
DIFF_PVC = os.environ.get('DIFF_PVC') == '1'
ZTRIG = float(os.environ.get('ZTRIG', 0.0))
ZDIFF = float(os.environ.get('ZDIFF', 0.0))
ZVETO = float(os.environ.get('ZVETO', 0.0))
VETO_PVC = os.environ.get('VETO_PVC') == '1'
ZFWD = float(os.environ.get('ZFWD', 0.0))
FWD_S = float(os.environ.get('FWD_S', 2.0))
FWD_AMP = float(os.environ.get('FWD_AMP', 4.0))
RATE = float(os.environ.get('RATE', 2.0))
SEEK = float(os.environ.get('SEEK', 0.0))
TURN = float(os.environ.get('TURN_AMP', 0.0))
TRIM = float(os.environ.get('TRIM', 0.0))
TRIM_S = float(os.environ.get('TRIM_S', 20.0))
TRIM_LOCAL = os.environ.get('TRIM_LOCAL') == '1'
TRIM_FREEZE = float(os.environ.get('TRIM_FREEZE', 0.0))
REB = float(os.environ.get('REB', 4.0))
REB_S = float(os.environ.get('REB_S', 2.0))
TRIM_HEAD = float(os.environ.get('TRIM_HEAD', 0.0))
TURN_S = float(os.environ.get('TURN_S', 2.0))
SMELL_S = 10.0
SMELL_FLOOR = float(os.environ.get('SMELL_FLOOR', 0.25))
AVG_S = 30.0
LATCH_S = float(os.environ.get('LATCH_S', 2.8))
REFR_S = float(os.environ.get('REFR_S', 3.0))
LATCH = os.environ.get('LATCH', '1') != '0'
TAU_FIX = os.environ.get('TAU_FIX') == '1'
FOOD_IN = [float(x) for x in os.environ['FOOD_IN'].split(',')] if os.environ.get('FOOD_IN') else None
AOSC = [float(x) for x in os.environ['AOSC'].split(',')] if os.environ.get('AOSC') else None
AVA_A = [float(x) for x in os.environ['AVA_A'].split(',')] if os.environ.get('AVA_A') else None
NOSTRETCH = os.environ.get('NOSTRETCH', '')
REST_FIX = [c_ for c_ in os.environ.get('REST_FIX', '').split(',') if c_]
RF_N = 800
REST_AT = float(os.environ.get('REST_AT', 0.23))
RF_LOGIT = float(np.log(REST_AT / (1 - REST_AT)))
KOSET = os.environ.get('KOSET', '').split('|') if os.environ.get('KOSET') else [] or ([os.environ['KO1']] if os.environ.get('KO1') else [])
KO_G = int(os.environ.get('G', 8))
BACK_AT = float(os.environ.get('BACK_AT', 0.0))
HAZ_CELLS = os.environ.get('HAZ_CELLS', '')
HAZ_GAIN = float(os.environ.get('HAZ_GAIN', 0.0))
HAZ_FLOOR = float(os.environ.get('HAZ_FLOOR', 0.0))
HAZ_MIN = float(os.environ.get('HAZ_MIN', -3.0))
ZFLOOR = float(os.environ.get('ZFLOOR', 0.0))
ZEND = float(os.environ.get('ZEND', 0.0))
END_CELLS = os.environ.get('END_CELLS', 'PVCL+PVCR')
END_HOLD = float(os.environ.get('END_HOLD', 2.0))
BK = [i for i, n in enumerate(NM) if re.match('AV[ADE]', n)]
FWC = [i for i, n in enumerate(NM) if re.match('AVB|PVC', n)]

def tailfield():
    W = Z['W'][BWI]
    R = Z['row'][BWI]
    dv = Z['dv'][BWI]
    P = np.zeros((N, NJ), 'f4')
    for i, n in enumerate(NM):
        w = W[:, i]
        if not w.sum() or not re.match('[DV]A\\d', n):
            continue
        c = (w * R).sum() / w.sum()
        sd = np.sign((w * dv).sum())
        if c >= NJ - TAILN:
            P[i, NJ - TAILN:] = sd / TAILN
    return P
PT = tailfield()
TAILCELLS = [NM[i] for i in np.flatnonzero(np.abs(PT).sum(1))]
TV = [i for i, n in enumerate(NM) if re.match('SMDV|RIV|VB0?[12]$', n)]
TD = [i for i, n in enumerate(NM) if re.match('SMDD', n)]
DORS = [i for i, n in enumerate(NM) if re.match('D[AB]\\d', n)]
VENT = [i for i, n in enumerate(NM) if re.match('V[AB]\\d', n)]

def localfield():
    W = Z['W'][BWI]
    R = Z['row'][BWI]
    dv = Z['dv'][BWI]
    P = np.zeros((N, NJ), 'f4')
    q = np.arange(NJ)
    for i, n in enumerate(NM):
        w = W[:, i]
        if not w.sum() or not re.match('[DV][AB]\\d|AS\\d|SMD|SMB|RMD', n):
            continue
        c = (w * R).sum() / w.sum()
        sd = np.sign((w * dv).sum())
        m = np.abs(q - c) <= 2
        if m.sum():
            P[i, m] = sd / m.sum()
    return P
PLOC = localfield()
RF_IX = [NM.index(c_) for c_ in REST_FIX]

class InnateBrain(Brain):

    def __init__(s, *a, kt=None, clamp=None, seek=None, turn=None, trim=None, **k):
        super().__init__(*a, **k)
        if getattr(s, 'abil', None) and float(os.environ.get('FOOD_AWA', 0)):
            s.SI = s.SI.clone()
            s.SI[[KEY.index('smellA'), KEY.index('smellB')], :] += float(os.environ['FOOD_AWA']) * torch.as_tensor([n_ in ('AWAL', 'AWAR') for n_ in NM], device=s.dev).float()
        if getattr(s, 'abil', None) and os.environ.get('PCUT'):
            s.P = s.P * torch.as_tensor([not re.match(os.environ['PCUT'] + '$', n_) for n_ in NM], device=s.dev)[:, None]
        s.PT = torch.as_tensor(PT, device=s.dev)
        s.kt = torch.full((s.B, 1), KT, device=s.dev) if kt is None else torch.as_tensor(kt, device=s.dev).float()[:, None]
        s.on = torch.zeros(s.B, device=s.dev)
        s.refr = torch.zeros(s.B, device=s.dev)
        s.clamp = clamp
        s.ext = None
        s.nlatch = torch.zeros(s.B, device=s.dev)
        s.avg = torch.zeros(s.B, device=s.dev)
        s.var = torch.full((s.B,), 0.01, device=s.dev)
        s.age = 0.0
        s.seek = SEEK if seek is None else seek
        s.turn = TURN if turn is None else turn
        s.trim = TRIM if trim is None else trim
        s.tint = torch.zeros(s.B, device=s.dev)
        s.tloc = torch.zeros(s.B, NJ, device=s.dev)
        s.PL = torch.as_tensor(PLOC, device=s.dev)
        s.tleft = torch.zeros(s.B, device=s.dev)
        s.sm = None
        s.sv = None
        s.gen = torch.Generator(device=s.dev)
        s.gen.manual_seed(int(a[2]) + 777)
        s.iBK = torch.as_tensor(BK, device=s.dev)
        s.iFWC = torch.as_tensor(FWC, device=s.dev)
        s.iTV = torch.as_tensor(TV, device=s.dev)
        s.iTD = torch.as_tensor(TD, device=s.dev)
        s.iDORS = torch.as_tensor(DORS, device=s.dev)
        s.iVENT = torch.as_tensor(VENT, device=s.dev)

    def tick(s, M=None, learn=True):
        if KOSET:
            if not hasattr(s, 'ko_m'):
                s.ko_m = torch.ones_like(s.o)
                ix_ = torch.arange(s.B, device=s.dev) % KO_G % len(KOSET)
                for i_, c_ in enumerate(KOSET):
                    for n_ in [x for x in c_.split('+') if x in NM]:
                        s.ko_m[ix_ == i_, NM.index(n_)] = 0
                if os.environ.get('KOCUT') == '1':
                    d_ = s.ko_m == 0
                    s.gj = torch.where(d_[:, s.ga] | d_[:, s.gb], torch.zeros_like(s.gj), s.gj)
                    s.gs = s.z().index_add(1, s.ga, s.gj).index_add(1, s.gb, s.gj)
            s.o = s.o * s.ko_m
        bk = s.o[:, s.iBK].mean(1) if not SPLIT else s.o[:, [NM.index(n) for n in ('AVAL', 'AVAR', 'AVDL', 'AVDR')]].mean(1)
        if s.clamp is not None:
            back = s.clamp
        elif LATCH:
            quiet = (s.on <= 0) & (s.refr <= 0)
            a = DT3 / AVG_S
            s.age += DT3
            if s.age < 2 * DT3:
                s.avg = bk.clone()
            dv = bk - s.avg
            s.avg = torch.where(quiet, s.avg + a * dv, s.avg)
            s.var = torch.where(quiet, s.var + a * (dv * dv - s.var), s.var)
            if ZDIFF > 0:
                q_ = bk - ZDIFF * (s.o[:, [NM.index('PVCL'), NM.index('PVCR')]].mean(1) if DIFF_PVC else s.o[:, s.iFWC].mean(1))
                if s.age < 2 * DT3 or not hasattr(s, 'qavg'):
                    s.qavg = q_.clone()
                    s.qvar = torch.full_like(q_, 0.01)
                dq_ = q_ - s.qavg
                s.qavg = torch.where(quiet, s.qavg + a * dq_, s.qavg)
                s.qvar = torch.where(quiet, s.qvar + a * (dq_ * dq_ - s.qvar), s.qvar)
                zt_ = dq_ / s.qvar.sqrt().clamp(min=0.001)
            else:
                zt_ = dv / s.var.sqrt().clamp(min=max(0.001, ZFLOOR))
            if ZCELL > 0:
                oc_ = s.o[:, s.iBK]
                if s.age < 2 * DT3 or not hasattr(s, 'cavg'):
                    s.cavg = oc_.clone()
                    s.cvar = torch.full_like(oc_, 0.01)
                dc_ = oc_ - s.cavg
                qc_ = quiet[:, None]
                s.cavg = torch.where(qc_, s.cavg + a * dc_, s.cavg)
                s.cvar = torch.where(qc_, s.cvar + a * (dc_ * dc_ - s.cvar), s.cvar)
                zt_ = torch.maximum(zt_, (dc_ / s.cvar.sqrt().clamp(min=0.001)).max(1).values * (ZTRIG / ZCELL))
            if ZVETO > 0 or ZFWD > 0:
                if not hasattr(s, 'iPVC'):
                    s.iPVC = torch.as_tensor([i for i, n in enumerate(NM) if n.startswith('PVC')], device=s.dev)
                f_ = s.o[:, s.iPVC].mean(1) if VETO_PVC else s.o[:, s.iFWC].mean(1)
                if s.age < 2 * DT3 or not hasattr(s, 'favg'):
                    s.favg = f_.clone()
                    s.fvar = torch.full_like(f_, 0.01)
                df_ = f_ - s.favg
                s.favg = torch.where(quiet, s.favg + a * df_, s.favg)
                s.fvar = torch.where(quiet, s.fvar + a * (df_ * df_ - s.fvar), s.fvar)
                s.zf_ = df_ / s.fvar.sqrt().clamp(min=0.001)
                veto_ = s.zf_ > ZVETO if ZVETO > 0 else torch.zeros_like(dv, dtype=torch.bool)
            else:
                veto_ = torch.zeros_like(dv, dtype=torch.bool)
            zc = (dv / s.var.sqrt().clamp(min=0.001)).clamp(-3, 3)
            haz = RATE / 60 * DT3 * torch.exp(zc - 0.5)
            if SPLIT:
                e_ = s.o[:, [NM.index('AVEL'), NM.index('AVER')]].mean(1)
                if not hasattr(s, 'eavg'):
                    s.eavg = e_.clone()
                    s.evar = torch.full_like(e_, 0.01)
                de_ = e_ - s.eavg
                s.eavg = torch.where(quiet, s.eavg + a * de_, s.eavg)
                s.evar = torch.where(quiet, s.evar + a * (de_ * de_ - s.evar), s.evar)
                haz = haz * torch.exp((SPLIT * de_ / s.evar.sqrt().clamp(min=0.001)).clamp(-3, 3) - (dv / s.var.sqrt().clamp(min=0.001)).clamp(-3, 3))
            if s.seek != 0:
                sg = torch.stack([-s.o[:, AWCL_], -s.o[:, AWCR_]], 1)
                if s.sm is None:
                    s.sm = sg.clone()
                    s.sv = torch.full_like(sg, 0.0001)
                ds = sg - s.sm
                b_ = DT3 / SMELL_S
                s.sm = s.sm + b_ * ds
                s.sv = s.sv + DT3 / AVG_S * (ds * ds - s.sv)
                rise = (ds / s.sv.sqrt().clamp(min=SMELL_FLOOR)).clamp(-3, 3).sum(1).clamp(-3, 3)
                haz = haz * torch.exp(-s.seek * rise)
                s.rise = rise
            if getattr(s, 'hzmul', None) is not None:
                haz = haz * s.hzmul
            if HAZ_CELLS:
                if not hasattr(s, 'hz_i'):
                    s.hz_i = torch.as_tensor([NM.index(n) for n in HAZ_CELLS.split('+')], device=s.dev)
                haz = haz * torch.exp((HAZ_GAIN * (s.o[:, s.hz_i].mean(1) - HAZ_FLOOR)).clamp(HAZ_MIN, 3))
            if ZHAZ > 0:
                haz = haz * torch.exp((ZHAZ * zt_).clamp(-3, 3))
            start = (torch.rand(s.B, device=s.dev, generator=s.gen) < haz) & quiet & (s.age > AVG_S)
            if getattr(s, 'trigger', None) is not None:
                start = start | s.trigger & quiet
            if ZTRIG > 0:
                start = start | (zt_ > ZTRIG) & ~veto_ & quiet & (s.age > AVG_S)
            if getattr(s, 'cancel', None) is not None:
                s.on = torch.where(s.cancel, torch.zeros_like(s.on), s.on)
                start = start & ~s.cancel
            if ZEND > 0:
                if not hasattr(s, 'zn_i'):
                    s.zn_i = torch.as_tensor([NM.index(n) for n in END_CELLS.split('+')], device=s.dev)
                zn_ = s.o[:, s.zn_i].mean(1)
                if not hasattr(s, 'zn_f'):
                    s.zn_f = zn_.clone()
                    s.zn_s = zn_.clone()
                    s.zn_v = torch.full_like(zn_, 0.0001)
                    s.zn_h = torch.zeros_like(zn_)
                s.zn_f = s.zn_f + DT3 / 0.2 * (zn_ - s.zn_f)
                s.zn_s = s.zn_s + DT3 / 2.0 * (zn_ - s.zn_s)
                zd_ = s.zn_f - s.zn_s
                s.zn_v = s.zn_v + DT3 / AVG_S * (zd_ * zd_ - s.zn_v)
                zgo_ = (zd_ / s.zn_v.sqrt().clamp(min=0.0001) > ZEND) & (s.age > AVG_S)
                s.zn_h = torch.where(zgo_, torch.full_like(s.zn_h, END_HOLD), s.zn_h - DT3)
                s.on = torch.where(zgo_, torch.zeros_like(s.on), s.on)
                start = start & ~(s.zn_h > 0)
            s.nlatch += start.float()
            s.on = torch.where(start, torch.full_like(s.on, LATCH_S), s.on - DT3)
            s.refr = torch.where(start, torch.full_like(s.on, LATCH_S + REFR_S), s.refr - DT3)
            back = (s.on > 0).float()[:, None]
        elif BACK_AT > 0:
            back = (s.o[:, s.iBK].mean(1) > BACK_AT).float()[:, None]
        else:
            back = torch.zeros(s.B, 1, device=s.dev)
        I = s.z() if s.ext is None else s.ext.clone()
        if LATCH or s.clamp is not None:
            I[:, s.iBK] += AMP * back
            I[:, s.iFWC] -= AMP * back
        if REB != 0:
            pb = getattr(s, 'pb_', None)
            en = (pb > 0) & (back[:, 0] <= 0) if pb is not None else torch.zeros(s.B, dtype=torch.bool, device=s.dev)
            s.pb_ = back[:, 0].clone()
            s.rleft = torch.where(en, torch.full_like(back[:, 0], REB_S), getattr(s, 'rleft', torch.zeros_like(back[:, 0])) - DT3)
            rg = (s.rleft > 0).float()[:, None] * REB
            I[:, s.iFWC] += rg
            I[:, s.iBK] -= rg
        if ZFWD > 0 and hasattr(s, 'zf_'):
            go_ = (s.zf_ > ZFWD) & (back[:, 0] <= 0) & (s.age > AVG_S) & (getattr(s, 'fleft', torch.zeros_like(back[:, 0])) <= -FWD_S)
            s.fleft = torch.where(go_, torch.full_like(back[:, 0], FWD_S), getattr(s, 'fleft', torch.zeros_like(back[:, 0])) - DT3)
            fg = ((s.fleft > 0) & (back[:, 0] <= 0)).float()[:, None] * FWD_AMP
            I[:, s.iFWC] += fg
            I[:, s.iBK] -= fg
        g = back
        I += -s.kt * g * (s.body.curv() / 10 @ s.PT.T)
        if s.turn != 0:
            ended = (s.prevback > 0) & (back[:, 0] <= 0) if hasattr(s, 'prevback') else torch.zeros(s.B, dtype=torch.bool, device=s.dev)
            s.tleft = torch.where(ended, torch.full_like(s.tleft, TURN_S), s.tleft - DT3)
            tg = (s.tleft > 0).float()[:, None] * s.turn
            I[:, s.iTV] += tg
            I[:, s.iTD] -= tg
            s.prevback = back[:, 0].clone()
            s.turning = tg[:, 0]
        if s.trim != 0:
            if TRIM_HEAD != 0:
                q_ = s.body.pts()
                ax_ = q_[:, 0] - q_[:, -1]
                hd = torch.atan2(ax_[:, 1], ax_[:, 0])
                d_ = torch.zeros_like(hd) if getattr(s, 'phd', None) is None else torch.atan2(torch.sin(hd - s.phd), torch.cos(hd - s.phd))
                s.phd = hd
                s.tage = getattr(s, 'tage', 0.0) + DT3
                if os.environ.get('TRIM_CONST'):
                    s.tint = torch.full_like(s.tint, float(os.environ['TRIM_CONST']))
                elif TRIM_FREEZE <= 0 or s.tage <= TRIM_FREEZE:
                    s.tint = (s.tint + TRIM_HEAD * d_ / TRIM_S).clamp(-8, 8)
                tb = (-s.trim * s.tint)[:, None]
                I[:, s.iDORS] += tb
                I[:, s.iVENT] -= tb
            elif TRIM_LOCAL:
                s.tloc = (s.tloc + DT3 / TRIM_S * s.body.curv().float()).clamp(-8, 8)
                I += -s.trim * (s.tloc @ s.PL.T)
            else:
                s.tint = (s.tint + DT3 / TRIM_S * s.body.curv().float().mean(1)).clamp(-8, 8)
                tb = (-s.trim * s.tint)[:, None]
                I[:, s.iDORS] += tb
                I[:, s.iVENT] -= tb
        if os.environ.get('KT_CELL'):
            I += -float(os.environ['KT_CELL']) * torch.sigmoid(10 * (s.o @ s.G.T - 0.5)) * (s.body.curv() / 10 @ s.PT.T)
        if os.environ.get('BT_CELL') and getattr(s, 'abil', None):
            if not hasattr(s, 'pbo_'):
                import worm as W_
                w_ = W_.Z['W'][W_.BWI]
                r_ = W_.Z['row'][W_.BWI]
                d_ = W_.Z['dv'][W_.BWI]
                m_ = np.zeros((N, W_.NJ), 'f4')
                for i_, n_ in enumerate(NM):
                    if re.match('[DV]B\\d', n_) and w_[:, i_].sum():
                        c_ = (w_[:, i_] * r_).sum() / w_[:, i_].sum()
                        q_ = np.abs(np.arange(W_.NJ) - c_) <= 2
                        m_[i_, q_] = np.sign((w_[:, i_] * d_).sum()) / q_.sum()
                s.pbo_ = torch.as_tensor(m_, device=s.dev)
                s.pbu_ = None
                print('BT_CELL on', int((np.abs(m_).sum(1) > 0).sum()), 'cells', flush=True)
            u_ = s.body.curv() / 10 @ s.pbo_.T
            du_ = 0 * u_ if s.pbu_ is None else (u_ - s.pbu_) / DT3
            s.pbu_ = u_.clone()
            y_ = u_ + float(os.environ.get('BT_B', '.046')) * du_
            I += -float(os.environ['BT_CELL']) * torch.sign(y_) * (y_.abs() - float(os.environ.get('BT_P', '1'))).clamp(min=0)
        if getattr(s, 'ao_', False):
            if AOSC:
                x_ = (s.o[:, s.iO_] - AOSC[3]).clamp(min=0)
                I[:, s.iO_] += AOSC[0] * x_ - s.aw_
                s.aw_ = s.aw_ + (AOSC[1] * x_ - s.aw_) * (DT3 / AOSC[2])
            if AVA_A and getattr(s, 'rp_', None) is not None:
                d_ = (s.v[:, s.rp_[1]] - s.v[:, s.rp_[0]]).clamp(min=0) * s.gj[:, s.rp_[2]]
                I.index_add_(1, s.rp_[0], -d_)
                I.index_add_(1, s.rp_[1], d_)
        if getattr(s, 'extra', None) is not None:
            I = I + s.extra
        s.inj = I
        s.back = back[:, 0]
        if NOSTRETCH and (not hasattr(s, 'ns_')) and getattr(s, 'abil', None):
            s.ns_ = 1
            s.x_['kh'] = s.x_['kh'] * 0
            if NOSTRETCH == 'all':
                s.x_['kp'] = s.x_['kp'] * 0
                s.x_['ka'] = s.x_['ka'] * 0
                s.c['kd'] = s.c['kd'] * 0
                s.c['fl'] = s.c['fl'] * 0
        if os.environ.get('KA_X') and (not hasattr(s, 'kax_')) and getattr(s, 'abil', None):
            s.kax_ = True
            s.x_['ka'] = s.x_['ka'] * float(os.environ['KA_X'])
        if os.environ.get('GM_X') and (not hasattr(s, 'gmx_')) and getattr(s, 'abil', None):
            s.x_['gm'] = s.x_['gm'] * float(os.environ['GM_X'])
            s.gmx_ = 1
        if os.environ.get('KP_X') and (not hasattr(s, 'kpx_')) and getattr(s, 'abil', None):
            s.x_['kp'] = s.x_['kp'] * float(os.environ['KP_X'])
            s.kpx_ = 1
        if os.environ.get('TF_X') and (not hasattr(s, 'tfx_')) and getattr(s, 'abil', None):
            s.tfx_ = 1
            s.tau = torch.where(torch.as_tensor([bool(re.match('[DV][ABD]\\d|AS\\d|SMD|RMD|SMB|SAB|RIV|RME|AV[ABDE]|PVC', n)) for n in NM], device=s.dev), s.tau * float(os.environ['TF_X']), s.tau)
        if (AOSC or AVA_A) and (not hasattr(s, 'ao_')) and getattr(s, 'abil', None):
            s.ao_ = True
            iA_ = [i for i, n in enumerate(NM) if re.match('[DV]A\\d', n)]
            iO_ = [i for i, n in enumerate(NM) if re.match(os.environ.get('AOSC_CELLS', '[DV]A\\d'), n)]
            s.iO_ = torch.as_tensor(iO_, device=s.dev)
            s.aw_ = torch.zeros(s.B, len(iO_), device=s.dev)
            iV_ = [NM.index('AVAL'), NM.index('AVAR')]
            s.iA_ = torch.as_tensor(iA_, device=s.dev)
            if AVA_A:
                tA_ = torch.as_tensor(iA_, device=s.dev)
                tV_ = torch.as_tensor(iV_, device=s.dev)
                m_ = torch.isin(s.fr, tV_) & torch.isin(s.to, tA_)
                s.g0 = s.g0.clone()
                s.g0[..., m_] = s.g0[..., m_] * AVA_A[0]
                s.W_ = s.g0 * s.s * s.h
                ga_A = torch.isin(s.ga, tA_) & torch.isin(s.gb, tV_)
                gb_A = torch.isin(s.gb, tA_) & torch.isin(s.ga, tV_)
                gm_ = ga_A | gb_A
                s.gj = s.gj.clone()
                s.gj[:, gm_] = s.gj[:, gm_] * AVA_A[1]
                s.gs = s.z().index_add(1, s.ga, s.gj).index_add(1, s.gb, s.gj)
                s.rp_ = (torch.where(ga_A, s.ga, s.gb)[gm_], torch.where(ga_A, s.gb, s.ga)[gm_], gm_) if len(AVA_A) > 2 and AVA_A[2] else None
                print('AVA_A', int(m_.sum()), 'chemical,', int(gm_.sum()), 'electrical contacts changed', flush=True)
        if FOOD_IN and 'fs' not in s.c and getattr(s, 'abil', None):
            s.c.update({k_: torch.full((s.B, 1), v_, device=s.dev) for k_, v_ in zip(('fs', 'fd', 'fh'), FOOD_IN)})
        if TAU_FIX and (not hasattr(s, 'tf_')):
            from live0 import CI as CI_, CLS as CLS_
            for c_ in ('PLML', 'PLMR', 'PVM'):
                i_ = NM.index(c_)
                s.tau[:, i_] = s.tau[:, i_] / s.w['w_tau'][:, int(CI_[i_])] * s.w['w_tau'][:, CLS_.index('ALM')]
            s.tf_ = 1
        ev_ = super().tick(M, learn)
        if REST_FIX and s.k <= RF_N:
            if not hasattr(s, 'rf_'):
                s.rf_ = torch.zeros(s.B, len(RF_IX), device=s.dev)
                s.rfn_ = 0
            if s.k > RF_N // 2:
                s.rf_ += s.v[:, RF_IX]
                s.rfn_ += 1
            if s.k == RF_N and s.rfn_:
                B_ = [getattr(sys.modules[c_.__module__], 'BETA') for c_ in type(s).__mro__ if hasattr(sys.modules.get(c_.__module__), 'BETA')][0]
                g_ = torch.broadcast_to(B_ * s.ln.exp(), s.v.shape)[:, RF_IX]
                th_ = torch.broadcast_to(s.th, s.v.shape).clone()
                th_[:, RF_IX] = s.rf_ / s.rfn_ - RF_LOGIT / g_
                s.th = th_
        if HOMEO and s.k <= HO_N:
            if not hasattr(s, 'ho_'):
                s.hx_ = [NM.index(c_) for c_ in HOMEO.split('+')]
                s.ho_ = [torch.zeros(s.B, len(s.hx_), device=s.dev) for _ in (0, 1)]
                s.hn_ = 0
            if s.k > HO_N // 3:
                v_ = s.v[:, s.hx_]
                s.ho_[0] += v_
                s.ho_[1] += v_ ** 2
                s.hn_ += 1
            if s.k == HO_N and s.hn_:
                B_ = [getattr(sys.modules[c_.__module__], 'BETA') for c_ in type(s).__mro__ if hasattr(sys.modules.get(c_.__module__), 'BETA')][0]
                m_ = s.ho_[0] / s.hn_
                sd_ = (s.ho_[1] / s.hn_ - m_ ** 2).clamp(min=1e-10).sqrt()
                ln_ = torch.broadcast_to(s.ln, s.v.shape).clone()
                l0_ = ln_[:, s.hx_]
                ln_[:, s.hx_] = (HO_G / sd_ / B_).log().clamp(min=l0_, max=l0_ + math.log(HO_MAX))
                th_ = torch.broadcast_to(s.th, s.v.shape).clone()
                th_[:, s.hx_] = m_ + sd_
                s.th, s.ln = (th_, ln_)
        return ev_
