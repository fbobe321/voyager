"""The 3D hologram tour: all 302 nerve cells turning slowly as the main picture, the worm itself small in the corner, both from one recorded nose touch.
Cell shapes: Virtual Worm atlas, bent onto the recorded body. Every glow is a recorded level; it reaches the far ends of a cell a moment later, for display.
usage: python3 hologram.py OUT.mp4 | python3 hologram.py OUT stills 1,2,3
settings: HV=1080x1920 upright, TE length in seconds, A0 first view angle, SPIN degrees a second, CUTS [[film second, seconds from the touch, speed],...], OPENING=1 leaves out the closing lines (it then opens long video 3)"""
import sys,os,subprocess,math,json,hashlib,numpy as np,cv2,skia
OUT=sys.argv[1]; WH=os.environ.get('HV','1920x1080'); os.environ['WV']=WH
from multiprocessing import Pool
import wormviz as V; from wormviz import HOME,Rec,Z,text,wrap,ease,fade,P,WHITE,TEAL,GOLD,ORANGE,font
cv2.setNumThreads(1); W,H=V.W,V.H; FPS=30; TALL=H>W
R=Rec(HOME+'recordings/v16_nose.npz','nose'); E0=R.ev[3][0]; NOSE=np.array(R.ev[3][1:]); G=R.group
# ---- cells in body coordinates: how far along (0 head, 1 tail), belly-back offset, left-right offset, in microns
zn={str(n):i for i,n in enumerate(Z['names'])}; o=np.array([zn[n] for n in R.names]); inv=np.argsort(o)   # atlas cell -> recording cell
p,q=Z['p'].astype('f8'),Z['q'].astype('f8'); cell=inv[Z['idx']]; soma=Z['soma'][o].astype('f8'); Y0,Y1=p[:,1].min(),p[:,1].max(); LEN=Y1-Y0
g=np.linspace(Y0,Y1,61); mid=np.array([[np.median([z[:,k].min(),z[:,k].max()]) if len(z:=p[abs(p[:,1]-y)<14]) else np.nan for k in(0,2)] for y in g])
for k in(0,1): ok=~np.isnan(mid[:,k]); mid[:,k]=np.interp(g,g[ok],mid[ok,k]); mid[:,k]=np.convolve(np.pad(mid[:,k],3,'edge'),np.ones(7)/7,'valid')
def bc(v): return np.c_[(v[:,1]-Y0)/LEN,v[:,2]-np.interp(v[:,1],g,mid[:,1]),v[:,0]-np.interp(v[:,1],g,mid[:,0])]
PB,QB,SB=bc(p),bc(q),bc(soma[:,:3]); RAD=np.clip(soma[:,3]/2,1.2,4)
u_=np.linspace(0,1,40); prof=36*np.minimum(1,np.minimum((u_/.09+.03)**.42,((1-u_)/.28+.01)**.75))      # skin rings, for the outline only
an=np.linspace(0,2*math.pi,25); RI=np.concatenate([np.c_[np.full(24,u),r*np.cos(an[:-1]),r*np.sin(an[:-1])] for u,r in zip(u_,prof)]); RJ=np.concatenate([np.c_[np.full(24,u),r*np.cos(an[1:]),r*np.sin(an[1:])] for u,r in zip(u_,prof)])
ln=[(u_[k],prof[k],u_[k+1],prof[k+1],a) for k in range(39) for a in an[:-1:4]]; LI=np.array([[a,b*math.cos(t),b*math.sin(t)] for a,b,_,_,t in ln]); LJ=np.array([[a,b*math.cos(t),b*math.sin(t)] for _,_,a,b,t in ln])
# ---- world: microns, the atlas pose, x along the body (head left), y across, z belly to back. How far each piece lies from its cell body, along the cell.
wp=lambda v:np.c_[v[:,1]-(Y0+Y1)/2,v[:,0],v[:,2]]
PW,QW,SW=wp(p),wp(q),wp(soma[:,:3]); KL=1.
def fromsoma():
    import heapq; D=np.zeros(len(p))
    for c in range(302):
        k=np.flatnonzero(cell==c); key={}; adj={}
        f=lambda v:key.setdefault(tuple(np.round(v,1)),len(key)); e=[(f(p[a]),f(q[a]),float(np.linalg.norm(p[a]-q[a]))) for a in k]; pts=np.array(list(key)); 
        for a,b,l in e: adj.setdefault(a,[]).append((b,l)); adj.setdefault(b,[]).append((a,l))
        d=np.full(len(key),np.inf); left=set(range(len(key))); off=0.
        while left:                                  # pieces that do not touch are joined at the nearest point
            lf=list(left); done=[x for x in range(len(key)) if x not in left]
            if not done: st=lf[int(np.argmin(np.linalg.norm(pts[lf]-soma[c,:3],axis=1)))]; d[st]=0
            else: dm=np.linalg.norm(pts[lf][:,None]-pts[done][None],axis=2); u,v=np.unravel_index(dm.argmin(),dm.shape); st=lf[u]; d[st]=d[done[v]]+dm[u,v]
            h=[(d[st],st)]
            while h:
                x,u=heapq.heappop(h)
                if x>d[u] : continue
                left.discard(u)
                for v,l in adj.get(u,[]):
                    if x+l<d[v]: d[v]=x+l; heapq.heappush(h,(d[v],v))
            left.discard(st)
        for a,(x,y,l) in zip(k,e): D[a]=(d[x]+d[y])/2
    return D
fn=HOME+'work/distances.npy'
if not os.path.exists(fn): np.save(fn,fromsoma())
DS=np.load(fn)
curve=lambda B:np.c_[B[:,0]*LEN-LEN/2,B[:,2]+np.interp(B[:,0]*LEN+Y0,g,mid[:,0]),B[:,1]+np.interp(B[:,0]*LEN+Y0,g,mid[:,1])]
RIw,RJw,LIw,LJw=(curve(x) for x in(RI,RJ,LI,LJ))
# ---- time: real speed, slowing into the touch, 20 times slower, back to real speed
# cuts: (film start, recording start, speed): 2x on the whole system, 3x close to the head, the touch again 10 times slower, 2x on the way out
E0=R.ev[3][0]; CUTS=json.loads(os.environ['CUTS']) if 'CUTS' in os.environ else [(0,-17.2,2.),(9.6,2.,3.) ,(18.2,-.12,.1),(29.2,.98,2.)]
T_END=float(os.environ.get('TE','38')); NF=int(T_END*FPS); tt=np.arange(NF)/FPS
def cut(t): return [k for k in range(len(CUTS)) if CUTS[k][0]<=t+1e-6][-1]
CI=np.array([cut(t) for t in tt]); rate=np.array([CUTS[k][2] for k in CI]); S=np.array([E0+CUTS[k][1]+(t-CUTS[k][0])*CUTS[k][2] for t,k in zip(tt,CI)])
# ---- camera: (film time, place along the body, distance, height angle); it turns at one slow steady speed
RING=(-268-Y0)/LEN
KC=[(0,.50,1350,14),(3,.50,960,13),(7.6,.47,860,14),(11.5,RING+.01,250,12),(17.8,RING,205,16),(20.,RING-.035,175,10),(23.,RING,165,14),(28.8,RING+.02,215,18),(32.6,.45,900,20),(40,.5,1060,22)]
if TALL: KC=[(a,b,c*(1.62 if c>600 else 1.25),d) for a,b,c,d in KC]
def key(k):
    x=np.array([a[0] for a in KC],float); y=np.array([a[k] for a in KC],float); y=np.log(y) if k==2 else y; v=np.interp(tt,x,y); w=np.hanning(47); w/=w.sum(); v=np.convolve(np.pad(v,23,'edge'),w,'valid'); return np.exp(v) if k==2 else v
CU,CD,CE=(key(k) for k in(1,2,3)); CA=float(os.environ.get('A0','-46'))+tt*float(os.environ.get('SPIN','9.5'))+np.where(CI==len(CUTS)-1,62.,0.)   # the view jumps once, at the last cut, to end on a side view
uc=np.linspace(0,1,121); CC=curve(np.c_[uc,np.zeros(121),np.zeros(121)]); tg=np.stack([np.interp(CU,uc,CC[:,k]) for k in range(3)],1)
FOC=1500.*(H/1080 if not TALL else 1.0); FLOOR=-190.
rng=np.random.default_rng(3); DUST=rng.uniform(-1,1,(900,3))*np.array([2600,2600,700])+np.array([0,0,450])
SM=np.convolve(R.v,np.ones(20)/20,'same')
class Cam:
    def __init__(s,n):
        a,e=math.radians(CA[n]),math.radians(CE[n]); s.t=tg[n]; d=np.array([math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)]); s.p=s.t+d*CD[n]; f=-d; r=np.cross(f,[0,0,1.]); r/=np.linalg.norm(r); s.B=np.stack([r,np.cross(r,f),f])
    def __call__(s,X): v=(X-s.p)@s.B.T; z=np.maximum(v[:,2],1e-3); return np.c_[W/2+v[:,0]/z*FOC,H/2-v[:,1]/z*FOC],v[:,2]
def lines(L,cam,A,B,val,near=14.,wd_=1.,lo=0,NEAR=None,foc=None):
    """draw 3D segments; nearer ones thicker; val 0 to 255. The closest go to a layer that gets blurred, like a lens would."""
    a,za=cam(A); b,zb=cam(B); ok=(za>near)&(zb>near)&(np.maximum(a[:,0],b[:,0])>-200)&(np.minimum(a[:,0],b[:,0])<W+200)&(np.maximum(a[:,1],b[:,1])>-200)&(np.minimum(a[:,1],b[:,1])<H+200)&(val>2)
    if not ok.any(): return
    a,b,z,v=a[ok],b[ok],(za[ok]+zb[ok])/2,val[ok]; a=np.clip(a,-4000,6000); b=np.clip(b,-4000,6000); fog=np.clip(1.25-z/(CDN[0]*2.6+700),.18,1); v=v*fog; t=np.clip(wd_*FOC/z,1,26); tb=np.clip(np.round(t),1,26).astype(int); vb=np.clip((v/16).astype(int),0,15); nr=(z<foc*.42) if NEAR is not None else np.zeros(len(z),bool)
    pts=(np.stack([a,b],1)*16).astype(np.int32)
    for vv in range(16):
        for tk in np.unique(tb[vb==vv]):
            for isn in(0,1):
                m=(vb==vv)&(tb==tk)&(nr==bool(isn))
                if m.any(): cv2.polylines(NEAR if isn else L,list(pts[m][:,:,None,:]),False,int(min(255,vv*16+15)),int(tk),cv2.LINE_AA,4)
def balls(L,cam,X,rad,val,near=10.):
    a,z=cam(X)
    for k in np.argsort(val):
        if z[k]>near and val[k]>3 and -100<a[k,0]<W+100 and -100<a[k,1]<H+100: fog=float(np.clip(1.25-z[k]/(CDN[0]*2.6+700),.18,1)); cv2.circle(L,(int(a[k,0]*16),int(a[k,1]*16)),int(max(1.3,rad[k]*FOC/z[k])*16),int(min(255,val[k]*fog)),-1,cv2.LINE_AA,4)
def blur(L,s):
    k=max(1,int(s/3)); d=cv2.resize(L,(W//k,H//k),interpolation=cv2.INTER_AREA) if k>1 else L; d=cv2.GaussianBlur(d.astype('f4'),(0,0),s/k); return cv2.resize(d,(W,H),interpolation=cv2.INTER_LINEAR) if k>1 else d
CDN=[1000.]
LABEL=[('IL1','feels the touch',['IL1L','IL1R','IL1DL','IL1DR','IL1VL','IL1VR'],GOLD,20.3,23.6,(-1,-1)),('AVA, AVD','back up',['AVAL','AVAR','AVDL','AVDR'],ORANGE,21.7,28.8,(1,-1)),('AVB','forward: goes dark',['AVBL','AVBR'],(150,200,225),22.8,28.8,(1,1))]
act=lambda s:np.clip((R.at(R.cells,s)-.12)/.88,0,1)
NB=16
def levels(n):
    """recorded level for every piece of every cell, reaching the far ends of a cell a moment later, and how much of it is new"""
    s,r=S[n],rate[n]; lag=(.10+.10*min(r,3.))*DS/800.; dt=max(lag.max(),1e-3)/(NB-1); b=np.clip((lag/dt+.5).astype(int),0,NB-1); w=.03+.22*r if r>1 else .06
    A=np.stack([act(s-k*dt) for k in range(NB)]); O=np.stack([act(s-k*dt-w) for k in range(NB)]); O2=np.stack([act(s-k*dt-w/2) for k in range(NB)]); new=np.clip(A-np.minimum(O,O2),0,1); return A[b,cell],new[b,cell],A[0],new[0]
def world(n):
    s=S[n]; t=tt[n]; CDN[0]=CD[n]; cam=Cam(n); lv,nw,A,NW=levels(n); grow=float(np.clip((t-.4)/2.8,0,1.2)); a,b,so=PW,QW,SW; rev=lambda x:np.clip((grow-x)*9,0,1); edge=lambda x:np.exp(-((x-grow)*16)**2)*(grow<1.15)
    dim,ac,near,anear,fla=(np.zeros((H,W),np.uint8) for _ in range(5)); foc=CD[n]
    lines(dim,cam,a,b,(66+160*edge(PB[:,0]))*rev(PB[:,0]),wd_=.34,NEAR=near,foc=foc); balls(dim,cam,so,RAD*.72,(92-50*A)*rev(SB[:,0]))
    skin=np.zeros((H,W),np.uint8); k=float(np.clip((CD[n]-120)/400,.12,1)); lines(skin,cam,RIw,RJw,(34*k+130*edge(RI[:,0]))*rev(RI[:,0]),wd_=.22); lines(skin,cam,LIw,LJw,(26*k)*rev(LI[:,0]),wd_=.22)
    w=lv>.05; lines(ac,cam,a[w],b[w],225*lv[w]**.9*rev(PB[w,0]),wd_=.46,NEAR=anear,foc=foc); balls(ac,cam,so,RAD*.95,np.where(A>.05,240*A**.8,0)*rev(SB[:,0]))
    w=nw>.08; lines(fla,cam,a[w],b[w],255*nw[w]**.7*rev(PB[w,0]),wd_=.8); balls(fla,cam,so,RAD*1.3,np.where(NW>.08,255*NW**.7,0)*rev(SB[:,0]))
    # floor: the plate under the worm, a 0.1 mm grid, the path so far, and a soft reflection
    fl=np.zeros((H,W),np.uint8); cx,cy=np.round(cam.t[:2]/100)*100; gx=np.arange(-26,27)*100.; seg=np.arange(-26,26)*100.
    X,Y=np.meshgrid(gx,seg); P1=np.concatenate([np.c_[X.ravel()+cx,Y.ravel()+cy],np.c_[Y.ravel()+cx,X.ravel()+cy]]); P2=np.concatenate([np.c_[X.ravel()+cx,Y.ravel()+cy+100],np.c_[Y.ravel()+cx+100,X.ravel()+cy]]); md=np.linalg.norm((P1+P2)/2-cam.t[:2],axis=1); ff=float(np.clip((CD[n]-260)/500,0,1))*min(1,t/2.)
    f3=lambda v:np.c_[v,np.full(len(v),FLOOR)]; lines(fl,cam,f3(P1),f3(P2),ff*np.clip(62*(1-md/2300),0,62),wd_=.5)
    rf=np.zeros((H,W),np.uint8); fa=a.copy(); fb=b.copy(); fa[:,2]=2*FLOOR-fa[:,2]; fb[:,2]=2*FLOOR-fb[:,2]
    if ff>0: lines(rf,cam,fa[::2],fb[::2],ff*(26+130*lv[::2])*rev(PB[::2,0]),wd_=.6)
    du,dz=cam(DUST+np.array([*cam.t[:2],0])); dl=np.zeros((H,W),np.uint8)
    for (x,y),z in zip(du,dz):
        if z>60 and 0<x<W and 0<y<H: cv2.circle(dl,(int(x*16),int(y*16)),int(np.clip(1500/z,.7,3)*16),int(np.clip(90000/z,20,90)),-1,cv2.LINE_AA,4)
    im=np.zeros((H,W,3),'f4'); add=lambda L,c,g=1.:np.add(im,(L.astype('f4')*g/255)[:,:,None]*np.array(c,'f4'),out=im)
    yy=np.linspace(0,1,H)[:,None,None]; im+=np.array([5,9,20],'f4')+np.array([6,13,26],'f4')*np.exp(-((yy-.45)/.35)**2)
    add(blur(rf,7),(80,150,190),.75); add(fl,(60,150,190),.8); add(blur(fl,5),(40,120,170),.5); add(dl,(120,180,220),.5)
    add(skin,(90,190,230),.75); add(dim,(64,150,215),.66); add(blur(dim,4),(40,120,200),.5); add(blur(near,10),(70,150,210),.75)
    ac=ac.astype('f4'); add(ac,(255,148,32),.92); add(blur(ac,3.),(255,130,24),.55); add(blur(ac,13),(255,110,20),.42); add(blur(ac,44),(255,96,20),.26); add(blur(anear,11),(255,130,30),.8)
    add(fla,(255,232,190),1.5); add(blur(fla,4),(255,214,140),1.2); add(blur(fla,16),(255,180,90),1.0); add(blur(fla,52),(255,150,60),.75)
    u=s-E0
    if -.01<u<.45 and rate[n]<1:                                             # the touch, at the tip of the nose
        X=np.array([[PW[:,0].min()-4,0,CC[0,2]]]); xy,z=cam(X); tl=np.zeros((H,W),np.uint8)
        for d_ in(0,.07,.14):
            if u>d_: cv2.circle(tl,(int(xy[0,0]*16),int(xy[0,1]*16)),int((3+(u-d_)*150)*FOC/z[0]*16),int(max(0,200*(1-(u-d_)/.3))),max(1,int(1.2*FOC/z[0])),cv2.LINE_AA,4)
        add(tl,(235,245,255),.8); add(blur(tl,9),(190,220,255),.8)
    im*=(.975+.025*np.sin(np.arange(H)*2.1+t*9.))[:,None,None]                    # faint scan lines
    m_=im.max(2,keepdims=True); im=im*(255*(1-np.exp(-m_/190))/np.maximum(m_,1e-3)); im+=.35*np.clip(m_-330,0,300)*.5; return np.clip(im,0,255).astype(np.uint8),cam,so
CAPS=json.loads(os.environ['CAPS']) if 'CAPS' in os.environ else [(.8,4.7,'The nervous system of one simulated worm.'),(5.0,9.3,'Orange = active. White = just switched on.'),(10.0,14.3,'2 of every 3 nerve cells sit in the front fifth.'),(14.6,17.9,'Too fast to follow.'),(18.6,21.4,'So here is a touch on the nose, slowed down.'),(21.7,24.9,'The back-up cells switch on.'),(25.1,28.9,'The forward cells go dark.'),(29.5,33.2,'And the worm backs away.')]
VOICE=[(.7,'This is the nervous system of one simulated worm, at twice its real speed.'),(5.75,'In the corner is the worm itself, at the same moment.'),(9.9,'Two of every three nerve cells are packed into the front fifth of its body.'),(14.6,'At three times the speed, the signals pass too fast to follow.'),(18.5,'So let us slow down a touch on the nose.'),(21.7,'The back-up cells switch on.'),(25.0,'The forward cells go dark.'),(29.5,'And the worm backs away.')]
PIP=(W-48-400,H-48-262,400,262) if not TALL else (W/2-230,1225,460,300)
PL=V.Plate(R,*PIP); NVP=V.Nerves(R.names)
def frame(n):
    im,cam,so=world(n); t=tt[n]; s=S[n]; rgba=np.dstack([im,np.full((H,W),255,np.uint8)]).copy(); sf=skia.Surface(W,H); c=sf.getCanvas(); c.drawImage(skia.Image.fromarray(rgba,skia.kRGBA_8888_ColorType),0,0); fi=min(1,t/.8); r=rate[n]
    if TALL: c.drawRect(skia.Rect(0,1010,W,H),skia.Paint(Shader=skia.GradientShader.MakeLinear([(0,1010),(0,1190)],[V.col((4,8,18),0),V.col((4,8,18),.86)])))
    if not TALL: c.drawRect(skia.Rect(0,H-190,W,H),skia.Paint(Shader=skia.GradientShader.MakeLinear([(0,H-190),(0,H-60)],[V.col((4,8,18),0),V.col((4,8,18),.8)])))
    text(c,'Simulated worm',W-48 if not TALL else W/2,62 if not TALL else 205,26 if not TALL else 30,color=(200,210,226),a=.9*fi,align='r' if not TALL else 'c',w='Medium')
    x,y,w,h=PIP; bx=skia.RRect.MakeRectXY(skia.Rect(x,y,x+w,y+h),16,16); c.save(); c.clipRRect(bx,True); c.drawRect(skia.Rect(x,y,x+w,y+h),P((5,10,24),.94*fi,cap=False)); PL.draw(c,s,235,nv=NVP,act=act(s),a=fi,trail=12,scale_bar=False,mark=r<1); c.restore(); c.drawRRect(bx,P((110,150,190),.6*fi,1.6))
    text(c,'the worm, same moment',x+w/2,y-12 if not TALL else y+h+40,22 if not TALL else 32,color=(200,210,226),a=.95*fi,align='c',w='Medium')
    sp=f'{r:.0f}x speed' if r>=1 else f'{1/r:.0f}x slower'; k=CUTS[CI[n]][0]; pop=1+.25*math.exp(-(t-k)*5); f0=font(52*pop,'Bold')
    if not TALL: text(c,sp,48,H-52,52*pop,color=TEAL if r>=1 else GOLD,a=fi,w='Bold')
    else: text(c,sp,W/2,1185,56*pop,color=TEAL if r>=1 else GOLD,a=fi,align='c',w='Bold')
    for l1,l2,cs,C,a0,a1,(sx,sy) in LABEL:
        a=fade(t,a0,a1,.35)
        if a>0:
            pts,z=cam(so[[R.ix[k] for k in cs]]); px0,py0=pts.mean(0); lx,ly=np.clip(px0+sx*(360 if not TALL else 260),(170 if not TALL else 190),W-(720 if not TALL else 240)),np.clip(py0+sy*(270 if not TALL else 330),180 if not TALL else 520,H-(250 if not TALL else 860))
            for (px,py) in pts: c.drawLine(float(px),float(py),float(lx),float(ly+(16 if sy<0 else -(46 if not TALL else 84))),P(C,.45*a,1.6 if not TALL else 3)); c.drawCircle(float(px),float(py),13,P(C,.8*a,2))
            text(c,l1,float(lx),float(ly-(22 if not TALL else 34)),38 if not TALL else 62,color=C,a=a,align='c',w='Bold'); text(c,l2,float(lx),float(ly+8),24 if not TALL else 40,a=.95*a,align='c',w='Medium' if not TALL else 'SemiBold')
    for a0,a1,l in CAPS:
        a=fade(t,a0,a1,.3)
        if a>0:
            if TALL: [text(c,q_,W/2,300+k*70,58,a=a,align='c',w='Bold') for k,q_ in enumerate(wrap(l,58,920,'Bold'))]
            else: text(c,l,W/2,H-58,42,a=a,align='c')
    e=float(ease((t-(T_END-4.6))/.8)); g_=1-e
    if e>0 and 'OPENING' not in os.environ:
        if TALL: text(c,'Drawn from its own recorded activity.',W/2,320,44,a=e,align='c',w='Bold'); text(c,'github.com/fbobe321/voyager',W/2,390,46,color=TEAL,a=e,align='c',w='Bold')
        else: text(c,'Drawn from its own recorded activity.',W/2,H-98,36,a=e,align='c',w='Medium'); text(c,'github.com/fbobe321/voyager',W/2,H-50,40,color=TEAL,a=e,align='c',w='Bold')
    text(c,'Cell shapes: OpenWorm. Light runs along each cell for display.',48 if not TALL else W/2,H-20 if not TALL else 1640,18 if not TALL else 23,color=(150,170,195),a=.75*fi,align='l' if not TALL else 'c',w='Medium')
    k=min([1.,t/.9,max(0,(T_END-t)/.7)]+[max(.0,abs(t-c0)/.22) for c0,_,_ in CUTS[1:]])
    if k<1: c.drawRect(skia.Rect(0,0,W,H),P((3,6,14),(1-k)*(1 if t<1 or t>T_END-1 else .8),cap=False))
    return sf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
def part(z):
    k,a,b=z; f=f'{OUT}.{k}.mp4'; pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','medium','-crf','16','-pix_fmt','yuv420p','-threads','1',f],stdin=subprocess.PIPE)
    for n in range(a,b): pr.stdin.write(frame(n).tobytes())
    pr.stdin.close(); pr.wait(); return f
def sound(fn,T,VO,cuts):
    import soundfile as sf
    vf=lambda l:HOME+'work/voice/'+hashlib.md5(('L.95'+l).encode()).hexdigest()[:12]+'.wav'; need=[l for _,l in VO if not os.path.exists(vf(l))]
    if need:
        from kokoro_onnx import Kokoro
        kk=Kokoro(HOME+'voice-model/kokoro-v1.0.onnx',HOME+'voice-model/voices-v1.0.bin')
        for l in need: a_,sr=kk.create(l,voice='af_heart',speed=.95,lang='en-us'); sf.write(vf(l),a_,sr)
    SR=48000; M=HOME+'music/'; rd=lambda f:np.frombuffer(subprocess.run(['ffmpeg','-nostdin','-v','error','-i',f,'-f','f32le','-ac','2','-ar',str(SR),'-'],capture_output=True).stdout,'f4').reshape(-1,2).astype(float)
    n=int(T*SR); th=rd(M+'voyager-theme-sample.mp3')[:n]; bed=np.zeros((n,2)); bed[:len(th)]=th; vo=np.zeros(n); t=np.arange(n)/SR; end=0
    for o,l in VO: a=rd(vf(l))[:,0]; i=int(o*SR); m=min(len(a),n-i); vo[i:i+m]+=a[:m]; print(o,round(o+len(a)/SR,2),l,'OVERLAP' if o<end else ''); end=o+len(a)/SR
    env=np.convolve(np.abs(vo),np.ones(SR//5)/(SR//5),'same'); dk=np.convolve(np.clip(env/.03,0,1),np.ones(SR//3)/(SR//3),'same'); x=bed*(.6*(1-.6*dk)*np.minimum(1,np.minimum(t/.3,(T-t)/2.)))[:,None]+vo[:,None]
    for o in cuts:                                   # a low swell at each change of speed
        k=np.arange(int(1.3*SR))/SR; h=np.sin(2*np.pi*(46*k+14*(1-np.exp(-k*6))/6))*np.minimum(1,k/.12)*np.exp(-k*2.6)*.4; i=int((o-.1)*SR); m=min(len(h),n-i); x[i:i+m]+=h[:m,None]
    sf.write(fn,x/max(1,abs(x).max()/.89),SR)
if __name__=='__main__':
    if len(sys.argv)>3:
        import time
        for s_ in sys.argv[3].split(','): t0=time.time(); skia.Image.fromarray(frame(int(float(s_)*FPS)),skia.kRGBA_8888_ColorType).save(f'{OUT}_{s_}.png'); print(s_,round(S[int(float(s_)*FPS)]-E0,3),round(time.time()-t0,2),'s')
    else:
        json.dump(dict(len=NF/FPS,vo=[(o,hashlib.md5(('L.95'+l).encode()).hexdigest()[:12]+'.wav',l) for o,l in VOICE],hits=[c[0] for c in CUTS[1:]]),open(OUT+'.json','w')); sound(OUT+'.wav',T_END,VOICE,[c[0] for c in CUTS[1:]]); KN=24; e=np.linspace(0,NF,KN+1).astype(int)
        with Pool(4) as pl: fs=pl.map(part,[(k,e[k],e[k+1]) for k in range(KN)],chunksize=1)
        open(OUT+'.txt','w').write(''.join(f"file '{os.path.abspath(f)}'\n" for f in fs)); subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',OUT+'.txt','-i',OUT+'.wav','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-ar','48000','-af','loudnorm=I=-15:TP=-1.5:LRA=11','-movflags','+faststart',OUT],check=True); [os.remove(f) for f in fs+[OUT+'.txt']]
