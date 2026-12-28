"""brain.py : the knockout brain. rb/worm.py (frozen copy of REAL-BODY, 16 December) unchanged underneath; added here (SPEC.md section 7): removing or silencing cells; drifting noise of its own in every command cell; a share of stretch feeling that stays without command cells; DVA feels how much the body bends; the monoamine layer (off unless asked for). No gradients."""
import sys,os,csv; HERE=os.path.dirname(os.path.abspath(__file__))+'/'; RB=HERE+'rb/'; sys.path[:0]=[RB,HERE]; A_=sys.argv[:]; sys.argv=['x']; from crawl import *; import worm as _w; sys.argv=A_
NEWP=dict(fl=(.002,.05),cq=(.1,3),ct=(.5,8),kd=(.05,3),ss=(.01,3),sf=(.01,3),st=(.5,20),pl=(.1,4),pf=(.1,4),po=(.25,.7),pt=(2,40),cg=(1,8),fs=(.05,3),fd=(.05,3),fh=(.05,3)); ALLP=dict(RG,**NEWP)      # ss, sf, st: a command cell's own output fed back to itself, backward cells / forward cells / seconds (SPEC 13). cg: steepness of the command cells (SPEC 12). pl, pf, po, pt: plateau of backward and forward command cells, output at which it starts, seconds until it wears off (SPEC 11; 0 when a file does not have them); kept stretch share; size and memory (s) of the command cells' own noise; bend feeling of DVA
CMD=[i for i,n in enumerate(NM) if re.match(r'AV[ABDE]|PVC',n)]; DVA=NM.index('DVA'); AWCL_,AWCR_=NM.index('AWCL'),NM.index('AWCR')
NSM=[i for i,n in enumerate(NM) if n.startswith('NSM')]; DOPA=[i for i,n in enumerate(NM) if re.match(r'CEP|ADE|PDE',n)]      # SPEC 15: serotonin from NSM (food in the pharynx), dopamine from CEP, ADE, PDE (bacteria felt mechanically)
def amines():      # Bentley 2016: per receptor, who sends and who receives. Sign -1 for the calming chloride channels, +1 or -1 free for the others (sign of the strength)
    R={}
    for r in csv.DictReader(open(HERE+'bentley2016.csv'),fieldnames=None):
        q=list(r.values()); a,b,ch,rec=[str(x).strip() for x in q[:4]]
        if a in NM and b in NM: R.setdefault((ch,rec),(set(),set())); R[ch,rec][0].add(NM.index(a)); R[ch,rec][1].add(NM.index(b))
    k=sorted(R); S=np.zeros((len(k),N),'f4'); T=S.copy()
    for j,x in enumerate(k): S[j,list(R[x][0])]=1/len(R[x][0]); T[j,list(R[x][1])]=1
    return k,S,T
AK,AS_,AT_=amines(); CALM=np.array([r in('mod-1','lgc-55','lgc-53') for _,r in AK])
class Brain(Worm):
    """cut: worms x cells, True = killed (no output, no electrical contacts, no chemicals). c may hold ag, at (worms x receptors): strength and time (s) of each monoamine receptor."""
    def __init__(s,c,dev,seed,cut=None,off=(),share=None):
        c=dict(c); ag,at=c.pop('ag',None),c.pop('at',None); super().__init__(c,dev,seed,off=off)
        if share:      # worms i, i+share, i+2*share ... are twins: same differences between individuals
            for k in('jg','jj','jt'): x=getattr(s,k); x[:]=x[:share].repeat((s.B//share,)+(1,)*(x.dim()-1))
            s.th[:]=s.th[:share].repeat(s.B//share,1)/s.w['w_th'][:share,s.ci].repeat(s.B//share,1)*s.w['w_th'][:,s.ci]; s.build(); mot=torch.as_tensor([bool(re.match(r'[DV][ABD]\d|AS\d|SMD|RMD|SMB|SAB|RIV|RME|AV[ABDE]|PVC',n)) for n in NM],device=dev); s.tau=torch.where(mot,s.x_['tf']*s.jt,s.tau)
        s.cut=None
        if cut is not None: s.cut=u=torch.as_tensor(cut,device=dev); s.th=torch.where(u,1e6,s.th); s.gj=torch.where(u[:,s.ga]|u[:,s.gb],0.,s.gj); s.gs=s.z().index_add(1,s.ga,s.gj).index_add(1,s.gb,s.gj)
        s.SI[KEY.index('smellA')]=0.; s.SI[KEY.index('smellB')]=0.; s.SI[KEY.index('smellA'),AWCL_]=1.; s.SI[KEY.index('smellB'),AWCR_]=-1.      # split smells, as design 2
        s.cn=torch.zeros(s.B,len(CMD),device=dev); s.sw=torch.zeros(s.B,len(CMD),device=dev)
        if 'cg' in s.c: s.ln[:,CMD]=s.ln[:,CMD]+s.c['cg'].log()
        s.pool=None; s.G0=s.G; s.wo=torch.ones(s.B,len(CMD),device=dev); s.FW=torch.as_tensor([bool(re.match('AVB|PVC',NM[i])) for i in CMD],device=dev); s.plate()
        AGCAP=float(os.environ.get('AGCAP','0'))      # SPEC 34 (Park & Park): a saturating bound on the monoamine strengths; 0 keeps the old behaviour
        if ag is not None:
            f=lambda a:torch.as_tensor(a,device=dev).float(); g_=np.where(CALM,-abs(ag),ag)
            if AGCAP>0: g_=AGCAP*np.tanh(g_/AGCAP)      # same slope near zero, no runaway tail
            s.ag,s.at,s.AS,s.AT=f(g_),f(at),f(AS_),f(AT_); s.pool=torch.zeros(s.B,len(AK),device=dev)
        s.iCMD = torch.as_tensor(CMD, device=dev); s.iNSM = torch.as_tensor(NSM, device=dev); s.iDOPA = torch.as_tensor(DOPA, device=dev)
    def tick(s,M=None,learn=True):
        u=s.inj; c=s.c; k=torch.exp(-DT3/c['ct']); s.cn=s.cn*k+c['cq']*(1-k**2)**.5*torch.randn(s.cn.shape,device=s.dev,generator=s.r); I=s.z()+u; I[:,s.iCMD]+=s.cn
        if 'ss' in c: s.sw+=(s.o[:,s.iCMD]-s.sw)*(DT3/c['st']).clamp(max=1); I[:,s.iCMD]+=torch.where(s.FW,c['sf'],c['ss'])*s.sw
        if 'pl' in c: on=torch.sigmoid(20*(s.o[:,s.iCMD]-c['po'])); s.wo+=((1-on)-s.wo)*(DT3/c['pt']); I[:,s.iCMD]+=torch.where(s.FW,c['pf'],c['pl'])*on*s.wo
        if 'fs' in c:      # SPEC 15: food reaches the brain through NSM serotonin and CEP/ADE/PDE dopamine, and only through the receptor pool
            fo=s.w_.at(s.body.nose()[:,None])[:,5,0].clamp(0,2)
            I[:,s.iNSM]+=(c['fs'][:,0]*(1+c['fh'][:,0]*s.hun)*fo*s.pump)[:,None]; I[:,s.iDOPA]+=(c['fd'][:,0]*fo)[:,None]
        cur=s.body.curv()/10; I[:,DVA]+=c['kd'][:,0]*cur.abs().mean(1)
        st=cur@s.P.T; gate=(s.kind<2)&(s.G.sum(1)>0); gt=torch.sigmoid(10*(s.o@s.G.T-GMID)); I+=torch.where(gate,c['fl']*(1-gt)*st*torch.where(s.kind==1,s.x_['ka'],s.x_['kp']),0.)      # the part the switch takes away, times fl, given back
        s.inj=I; d=0.
        if s.pool is not None: s.pool+=(s.o@s.AS.T-s.pool)*(DT3/s.at).clamp(max=1); d=(s.ag*s.pool)@s.AT; s.th=s.th-d
        ev=super().tick(M,learn); s.inj=u
        if s.pool is not None: s.th=s.th+d
        return ev
def cutmask(rows,n):
    m=np.zeros((n,N),bool)
    for i,r in enumerate(rows):
        if r: assert all(c in CLS for c in r),r; m[i]=np.isin(CI,[CLS.index(c) for c in r])
    return m
WIN=float(os.environ.get('BOUTWIN',1.0))
GMID=float(os.environ.get('GMID','0.5'))      # SPEC 36: the midpoint of the stretch switch; 0.5 is the old behaviour
WAVEGATE=os.environ.get('WAVEGATE','1')!='0'
WAVEGATE_NOTE=None      # SPEC 35: a back-up counts only with a tail-to-head wave
NSC=int(os.environ.get('NSC','2'))      # SPEC 38: curvature sign changes a travelling wave must show; 0 = the old coil-blind gate
TWAVE=os.environ.get('TWAVE','0')!='0'      # SCORING_AUDIT 2026-12-19: the TEMPORAL wave test (wavetest.py), which a rigid rod fails on every window. DEFAULT 0 = the old instantaneous gate, exactly, so every existing number stays reproducible and paired re-scores are possible. The old gate FAILS its trivial baseline: no back-up number may be REPORTED unless it was measured with TWAVE=1.
BSHARE=float(os.environ.get('BSHARE','0.5'))      # with TWAVE=1: share of a backward stretch's OWN samples that must carry the tail-to-head wave. Pre-registered at 0.5 in SCORING_AUDIT before any re-score.
from wavetest import wavedir_t, TW_W
WAVEBUF=TW_W if TWAVE else 3      # how many curvature frames the call sites keep
def wavedir_buf(KB):      # KB = the last WAVEBUF curvature frames, oldest first
    if len(KB)<WAVEBUF: return torch.zeros(KB[-1].shape[0],device=KB[-1].device)
    return wavedir_t(KB) if TWAVE else wavedir(KB[-1],KB[0])

def wavedir(a,b,lo=4,hi=20,mx=4,rmin=.5):
    """SPEC 35. Which way the body wave moved between two curvature frames, per worm.
    a: curvature now (n, joints); b: curvature 0.2 s earlier. +1 the pattern moved toward the tail
    (a forward crawl), -1 toward the head (a true back-up), 0 no wave worth the name. Read exactly as
    BACKUP-WAVE/wave_read.py reads it: joints lo..hi-1, shifts -mx..mx, best correlation at least rmin."""
    import torch as _t
    j=_t.arange(lo,min(hi,a.shape[1]),device=a.device); A=a[:,j]; A=A-A.mean(1,keepdim=True); sa=A.pow(2).sum(1).sqrt()
    R=[]
    for sft in range(-mx,mx+1):
        jj=j-sft
        if jj.min()<0 or jj.max()>=b.shape[1]: R.append(_t.full_like(sa,-2.)); continue
        B_=b[:,jj]; B_=B_-B_.mean(1,keepdim=True); sb=B_.pow(2).sum(1).sqrt()
        ok=(sa>1e-9)&(sb>1e-9); R.append(_t.where(ok,(A*B_).sum(1)/(sa*sb).clamp(min=1e-12),_t.full_like(sa,-2.)))
    R=_t.stack(R,1); best=R.argmax(1)-mx; br=R.max(1).values
    # SPEC 38: a whole-body COIL gives the same tail-to-head shift as a travelling wave, and REV-AVA saw one counted
    # as a reversal on video. A travelling wave bends the body both ways along its length; a coil bends it one way.
    # So require at least NSC sign changes in the curvature profile of BOTH frames. Unit-free, so no threshold to tune.
    # NSC=0 restores the old (coil-blind) behaviour for a paired re-score.
    if NSC>0:
        def _sc(X):
            d=X.abs().mean(1,keepdim=True).clamp(min=1e-12)*0.1          # deadband: joints flatter than a tenth of the mean bend do not count
            g=_t.where(X>d,1.,_t.where(X<-d,-1.,0.))
            c=_t.zeros(X.shape[0],device=X.device); last=_t.zeros_like(c)
            for k in range(g.shape[1]):
                gk=g[:,k]; c=c+((gk!=0)&(last!=0)&(gk!=last)).float(); last=_t.where(gk!=0,gk,last)
            return c
        wave=(_sc(a[:,j])>=NSC)&(_sc(b[:,j])>=NSC)          # RAW curvature, not mean-subtracted: subtracting the mean
                                                            # makes even a one-way coil cross zero, which hid the coil
                                                            # in the first version of this gate (caught in test)
        br=_t.where(wave,br,_t.full_like(br,-2.))
    return _t.where((br>=rmin)&(best!=0),best.sign().float(),_t.zeros_like(br))

def bouts(v,thr=.05,dt=.1,win=None,wd=None):      # v: time x worms (mm/s along the body). Mean length (s) of forward, backward, resting stretches; changes forward to backward a minute; backward stretches of 1 s or more a minute. Same definitions as KO-BASE/score.py
    T,B=v.shape; w=int(round((WIN if win is None else win)/dt))
    if w>1: k=np.ones(w)/w; v=np.stack([np.convolve(v[:,b],k,'same') for b in range(B)],1)      # SPEC 13 fault 1: average over 1 s first, else one slow sample ends a run
    s=np.where(v>=thr,1,np.where(v<=-thr,-1,0)); O=np.zeros((6,B))
    if wd is not None and WAVEGATE:      # SPEC 35: a stretch of backward velocity whose wave is not tail-to-head is rest, not a back-up
        wd=np.asarray(wd)[:T]
        for b in range(B):
            x=s[:,b]; e=np.flatnonzero(np.diff(np.r_[0,x==-1,0]))
            for i0,i1 in zip(e[::2],e[1::2]):
                q=wd[i0:i1,b]
                if ((q==-1).sum() < max(1,int(np.ceil(BSHARE*len(q))))) if TWAVE else ((q==-1).sum() <= (q==1).sum()): s[i0:i1,b]=0
    st=np.concatenate([np.ones((1,B),bool),s[1:]!=s[:-1]])
    for j,q in enumerate((1,-1,0)): m=s==q; k=(st&m).sum(0); O[j]=np.where(k>0,m.sum(0)*dt/np.maximum(k,1),np.nan)
    for b in range(B): x=s[:,b]; y=x[x!=0]; O[3,b]=((y[:-1]==1)&(y[1:]==-1)).sum()/(T*dt/60); e=np.flatnonzero(np.diff(np.r_[0,x==-1,0])); O[4,b]=((e[1::2]-e[::2])>=1/dt).sum()/(T*dt/60)
    O[5]=np.where((s==1).any(0),np.where(s==1,v,0).sum(0)/np.maximum((s==1).sum(0),1),0); return O
