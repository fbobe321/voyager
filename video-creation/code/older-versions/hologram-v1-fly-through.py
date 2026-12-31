"""A flight through the worm's nervous system, drawn as a hologram. Cell shapes: Virtual Worm atlas, wrapped onto the recorded body. Brightness and movement: the version 16 nose touch recording.
usage: python3 hologram.py OUT [stills 1,2,3]"""
import sys,os,subprocess,math,json,hashlib,numpy as np,cv2,skia
sys.argv0=sys.argv[:]; OUT=sys.argv[1]; WH=os.environ.get('HV','1920x1080'); os.environ['WV']=WH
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
# ---- world: microns, x to the right along the body at the touch (head left), y across, z up
b0=R.at(R.body,E0); d0=b0[0]-b0[-1]; th=math.pi-math.atan2(d0[1],d0[0]); ROT=np.array([[math.cos(th),-math.sin(th)],[math.sin(th),math.cos(th)]]); C0=b0.mean(0)
wd=lambda x:((np.asarray(x)-C0)@ROT.T)*1000.
def midline(s,n=241):
    b=wd(R.at(R.body,s)); b=np.vstack([b[0]+.5*(b[0]-b[1]),b[1:-1],b[-1]+.5*(b[-1]-b[-2])]); m=V.spline(b,n); t=np.gradient(m,axis=0); t/=np.linalg.norm(t,axis=1,keepdims=True); return m,np.c_[-t[:,1],t[:,0]]
KL=np.linalg.norm(np.diff(midline(E0)[0],axis=0),axis=1).sum()/LEN
def place(B,m,n):
    x=np.clip(B[:,0],0,1)*(len(m)-1); i=np.clip(x.astype(int),0,len(m)-2); f=(x-i)[:,None]; c=m[i]*(1-f)+m[i+1]*f; nn=n[i]*(1-f)+n[i+1]*f; return np.c_[c+nn*B[:,1:2]*KL,B[:,2]*KL]
# ---- time: real speed, slowing into the touch, 20 times slower, back to real speed
SLOW=20.
KT=[(0,1.),(7.4,1.),(10.6,1/SLOW),(22.6,1/SLOW),(25.4,1.),(99,1.)]
T_END=float(os.environ.get('TE','38')); NF=int(T_END*FPS); tt=np.arange(NF)/FPS
rate=np.interp(tt,[a for a,_ in KT],[math.log(b) for _,b in KT]); rate=np.exp(rate); S=np.cumsum(rate)/FPS
TOUCH=13.0; S=S-S[int(TOUCH*FPS)]+E0           # the touch falls at this second of the film
# ---- camera, in the worm's own frame: (time, place along the body, distance, turn, height angle)
KC=[(0,.50,1750,58,10),(7.5,.47,1080,12,16),(11.2,.10,300,-28,12),(13.0,.015,150,-48,8),(15.2,.03,125,-30,10),(17.6,.095,118,2,16),(21.8,.115,175,28,20),(23.2,.16,300,34,22),(27.5,.48,1080,18,30),(33,.5,1350,-14,36),(40,.5,1700,-30,38)]
if TALL: KC=[(a,b,c*1.75 if c>600 else c*1.25,d+(62 if c>600 else 0),e+8*(c>600)) for a,b,c,d,e in KC]
def key(k):
    x=np.array([a[0] for a in KC],float); y=np.array([a[k] for a in KC],float); y=np.log(y) if k==2 else y; v=np.interp(tt,x,y); w=np.hanning(47); w/=w.sum(); v=np.convolve(np.pad(v,23,'edge'),w,'valid'); return np.exp(v) if k==2 else v
CU,CD,CA,CE=(key(k) for k in(1,2,3,4))
tg=[]
for n in range(NF): m,_=midline(S[n],121); x=CU[n]*120; i=min(119,int(x)); tg.append(m[i]*(1-x+i)+m[i+1]*(x-i))
w=np.hanning(39); w/=w.sum(); tg=np.array(tg); tg=np.stack([np.convolve(np.pad(tg[:,k],19,'edge'),w,'valid') for k in(0,1)],1)
FOC=1500.*(H/1080 if not TALL else 1.0); FLOOR=-150.
rng=np.random.default_rng(3); DUST=rng.uniform(-1,1,(900,3))*np.array([2600,2600,700])+np.array([0,0,450])
SM=np.convolve(R.v,np.ones(20)/20,'same')
class Cam:
    def __init__(s,n):
        a,e=math.radians(CA[n]),math.radians(CE[n]); s.t=np.array([*tg[n],0.]); d=np.array([math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)]); s.p=s.t+d*CD[n]; f=-d; r=np.cross(f,[0,0,1.]); r/=np.linalg.norm(r); s.B=np.stack([r,np.cross(r,f),f])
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
LABEL=[('IL1','feels the touch',['IL1L','IL1R','IL1DL','IL1DR','IL1VL','IL1VR'],GOLD,13.2+20*.13,17.4,(-1,-1)),('AVA, AVD','back up',['AVAL','AVAR','AVDL','AVDR'],ORANGE,13.0+20*.24,22.9,(1,-1)),('AVB','forward: goes dark',['AVBL','AVBR'],(150,200,225),18.7,22.9,(1,1))]
act=lambda s:np.clip((R.at(R.cells,s)-.12)/.88,0,1)
def world(n):
    s=S[n]; t=tt[n]; CDN[0]=CD[n]; cam=Cam(n); m,nn=midline(s); A=act(s); grow=float(np.clip((t-.5)/3.2,0,1.2))        # the light runs down the body once at the start
    a,b,so=place(PB,m,nn),place(QB,m,nn),place(SB,m,nn); rev=lambda x:np.clip((grow-x)*9,0,1)
    dim,ac,near,anear=(np.zeros((H,W),np.uint8) for _ in range(4)); lv=A[cell]; foc=CD[n]; edge=lambda x:np.exp(-((x-grow)*16)**2)*(grow<1.15)
    lines(dim,cam,a,b,(74+150*edge(PB[:,0]))*rev(PB[:,0]),wd_=.42,NEAR=near,foc=foc); balls(dim,cam,so,RAD*KL*.9,105*rev(SB[:,0]))
    skin=np.zeros((H,W),np.uint8); k=float(np.clip((CD[n]-150)/500,.0,1)); lines(skin,cam,place(RI,m,nn),place(RJ,m,nn),(34*k+120*edge(RI[:,0]))*rev(RI[:,0]),wd_=.25); lines(skin,cam,place(LI,m,nn),place(LJ,m,nn),(26*k)*rev(LI[:,0]),wd_=.25)
    w=(lv>.05); lines(ac,cam,a[w],b[w],255*lv[w]**.8*rev(PB[w,0]),wd_=.62,NEAR=anear,foc=foc); balls(ac,cam,so,RAD*KL*1.25,np.where(A>.05,255*A**.7,0)*rev(SB[:,0]))
    # floor: the plate under the worm, a 0.1 mm grid, the path so far, and a soft reflection
    fl=np.zeros((H,W),np.uint8); cx,cy=np.round(cam.t[:2]/100)*100; gx=np.arange(-26,27)*100.; seg=np.arange(-26,26)*100.
    X,Y=np.meshgrid(gx,seg); P1=np.concatenate([np.c_[X.ravel()+cx,Y.ravel()+cy],np.c_[Y.ravel()+cx,X.ravel()+cy]]); P2=np.concatenate([np.c_[X.ravel()+cx,Y.ravel()+cy+100],np.c_[Y.ravel()+cx+100,X.ravel()+cy]]); md=np.linalg.norm((P1+P2)/2-cam.t[:2],axis=1); ff=float(np.clip((CD[n]-260)/500,0,1))*min(1,t/2.)
    f3=lambda v:np.c_[v,np.full(len(v),FLOOR)]; lines(fl,cam,f3(P1),f3(P2),ff*np.clip(62*(1-md/2300),0,62),wd_=.5)
    i=int(np.searchsorted(R.t,s)); i0=max(0,i-280); T=wd(R.c[i0:i+1:4]); tr=np.zeros((H,W),np.uint8); bk=np.zeros((H,W),np.uint8)
    if len(T)>2 and ff>0:
        kb=np.array([SM[min(i,i0+4*j)]<-.03 for j in range(len(T)-1)]); vv=ff*190*(np.arange(len(T)-1)/len(T))**1.1
        for L,mm in((tr,~kb),(bk,kb)):
            if mm.any(): lines(L,cam,f3(T[:-1][mm]),f3(T[1:][mm]),vv[mm],wd_=1.6)
    rf=np.zeros((H,W),np.uint8); fa=a.copy(); fb=b.copy(); fa[:,2]=2*FLOOR-fa[:,2]; fb[:,2]=2*FLOOR-fb[:,2]
    if ff>0: lines(rf,cam,fa[::2],fb[::2],ff*(26+130*lv[::2])*rev(PB[::2,0]),wd_=.6)
    du,dz=cam(DUST+np.array([*cam.t[:2],0])); dl=np.zeros((H,W),np.uint8)
    for (x,y),z in zip(du,dz):
        if z>60 and 0<x<W and 0<y<H: cv2.circle(dl,(int(x*16),int(y*16)),int(np.clip(1500/z,.7,3)*16),int(np.clip(90000/z,20,90)),-1,cv2.LINE_AA,4)
    im=np.zeros((H,W,3),'f4'); add=lambda L,c,g=1.:np.add(im,(L.astype('f4')*g/255)[:,:,None]*np.array(c,'f4'),out=im)
    yy=np.linspace(0,1,H)[:,None,None]; im+=np.array([5,9,20],'f4')+np.array([6,13,26],'f4')*np.exp(-((yy-.45)/.35)**2)
    add(blur(rf,7),(80,150,190),.75); add(fl,(60,150,190),.8); add(blur(fl,5),(40,120,170),.5); add(tr,TEAL,.8); add(blur(tr,8),TEAL,.6); add(bk,ORANGE,1.); add(blur(bk,8),ORANGE,.9); add(dl,(120,180,220),.5)
    add(skin,(90,190,230),.75); add(dim,(84,170,225),.72); add(blur(dim,4),(50,130,200),.55); add(blur(near,9),(70,150,210),.7)
    ac=ac.astype('f4'); add(ac,(255,205,120),1.05); add(blur(ac,3.5),(255,180,80),.75); add(blur(ac,14),(255,150,50),.6); add(blur(ac,46),(255,130,40),.42); add(blur(anear,11),(255,170,70),.9)
    # the touch: a soft white ripple at the nose, at the recorded place and time
    u=s-E0
    if -.02<u<.5:
        X=np.array([[*wd(NOSE),0.]]); xy,z=cam(X); tl=np.zeros((H,W),np.uint8)
        for d_ in(0,.05,.10):
            if u>d_: cv2.circle(tl,(int(xy[0,0]*16),int(xy[0,1]*16)),int((8+(u-d_)*260)*FOC/z[0]*16/3.2),int(max(0,210*(1-(u-d_)/.34))),max(1,int(2.2*FOC/z[0]/3)),cv2.LINE_AA,4)
        add(tl,(235,245,255),.9); add(blur(tl,9),(190,220,255),.9)
    im*=(.975+.025*np.sin(np.arange(H)*2.1+t*9.))[:,None,None]                    # faint scan lines
    im=255*(1-np.exp(-im/205)); im*=1.06; return np.clip(im,0,255).astype(np.uint8),cam,so
CAPS=json.loads(os.environ['CAPS']) if 'CAPS' in os.environ else [(.8,4.6,'The nervous system of one simulated worm.'),(5.0,9.2,'302 nerve cells. Gold means active right now.'),(13.0,16.6,'Something touches its nose.'),(17.2,20.0,'The back-up cells switch on.'),(20.2,23.4,'The forward cells go dark.'),(25.2,31.,'And the whole worm backs away.')]
def frame(n):
    im,cam,so=world(n); t=tt[n]; rgba=np.dstack([im,np.full((H,W),255,np.uint8)]).copy(); sf=skia.Surface(W,H); c=sf.getCanvas(); c.drawImage(skia.Image.fromarray(rgba,skia.kRGBA_8888_ColorType),0,0)
    sp=rate[n]; lab='real speed' if sp>.97 else '20 times slower' if sp<1/19. else 'slowing down' if t<12 else 'back to real speed'
    fi=min(1,t/.8); 
    if TALL: text(c,'Simulated worm, '+lab,W/2,205,30,color=(200,210,226),a=.9*fi,align='c',w='Medium')
    else: text(c,'Simulated worm, '+lab,W-48,62,26,color=(200,210,226),a=.9*fi,align='r',w='Medium')
    for l1,l2,cs,C,a0,a1,(sx,sy) in LABEL:
        a=fade(t,a0,a1,.35)
        if a>0:
            pts,z=cam(so[[R.ix[k] for k in cs]]); x,y=pts.mean(0); lx,ly=np.clip(x+sx*(330 if not TALL else 250),(150 if not TALL else 200),W-(220 if not TALL else 230)),np.clip(y+sy*(250 if not TALL else 330),170 if not TALL else 480,H-(230 if not TALL else 520))
            for (px,py) in pts: c.drawLine(float(px),float(py),float(lx),float(ly+(16 if sy<0 else -46)),P(C,.45*a,1.6)); c.drawCircle(float(px),float(py),13,P(C,.8*a,2))
            text(c,l1,float(lx),float(ly-22),38,color=C,a=a,align='c',w='Bold'); text(c,l2,float(lx),float(ly+8),24,a=.95*a,align='c',w='Medium')
    for a0,a1,l in CAPS:
        a=fade(t,a0,a1,.35)
        if a>0:
            if TALL: 
                for k,q_ in enumerate(wrap(l,62,900)): text(c,q_,W/2,320+k*74,62,a=a,align='c',w='Bold')
            else: text(c,l,W/2,1010,48,a=a,align='c')
    e=float(ease((t-(T_END-6.2))/1.))
    if e>0: y=(H/2-60 if not TALL else 420); text(c,'A simulation, drawn from its own recorded activity.',W/2,(985 if not TALL else 1330),34 if not TALL else 34,a=e,align='c',w='Medium'); text(c,'github.com/fbobe321/voyager',W/2,(1035 if not TALL else 1400),40 if not TALL else 48,color=TEAL,a=e,align='c',w='Bold')
    text(c,'Cell shapes: OpenWorm, wrapped onto the simulated body for display.',48 if not TALL else W/2,H-28 if not TALL else 1700,19 if not TALL else 23,color=(150,170,195),a=.7*fi*(1-e),align='l' if not TALL else 'c',w='Medium')
    k=min(1.,t/.9,max(0,(T_END-t)/.7)); 
    if k<1: c.drawRect(skia.Rect(0,0,W,H),P((3,6,14),1-k,cap=False))
    return sf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
def part(z):
    k,a,b=z; f=f'{OUT}.{k}.mp4'; pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','medium','-crf','16','-pix_fmt','yuv420p','-threads','1',f],stdin=subprocess.PIPE)
    for n in range(a,b): pr.stdin.write(frame(n).tobytes())
    pr.stdin.close(); pr.wait(); return f
if __name__=='__main__':
    if len(sys.argv)>3:
        import time
        for s_ in sys.argv[3].split(','): t0=time.time(); skia.Image.fromarray(frame(int(float(s_)*FPS)),skia.kRGBA_8888_ColorType).save(f'{OUT}_{s_}.png'); print(s_,round(S[int(float(s_)*FPS)]-E0,3),round(time.time()-t0,2),'s')
    else:
        KN=16; e=np.linspace(0,NF,KN+1).astype(int)
        with Pool(4) as pl: fs=pl.map(part,[(k,e[k],e[k+1]) for k in range(KN)],chunksize=1)
        open(OUT+'.txt','w').write(''.join(f"file '{os.path.abspath(f)}'\n" for f in fs)); subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',OUT+'.txt','-c','copy',OUT],check=True); [os.remove(f) for f in fs+[OUT+'.txt']]
