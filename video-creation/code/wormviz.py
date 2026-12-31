"""Draws the Voyager worm videos from a version 16 recording. Used by every other script here. Every glow is a recorded value."""
import numpy as np, skia, json, math
import os
HOME=os.environ.get('WORM_VIDEOS',os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/'        # the video-creation folder; set WORM_VIDEOS to use another one
W,H=map(int,os.environ.get('WV','1920x1080').split('x'))
F='/usr/share/fonts/opentype/inter/'
_tf={}
def font(size,w='SemiBold',disp=False):
    k=('InterDisplay-' if disp else 'Inter-')+w
    if k not in _tf: _tf[k]=skia.Typeface.MakeFromFile(F+k+'.otf')
    f=skia.Font(_tf[k],size); f.setSubpixel(True); f.setEdging(skia.Font.Edging.kAntiAlias); return f
NAVY=(6,11,24); TEAL=(63,208,201); GOLD=(255,190,70); GRAY=(120,134,160); ORANGE=(255,138,80); WHITE=(240,244,250)
def col(c,a=1.): return skia.Color(int(c[0]),int(c[1]),int(c[2]),int(max(0,min(1,a))*255))
def P(c,a=1.,w=None,blur=0,cap=True,add=False):
    p=skia.Paint(Color=col(c,a),AntiAlias=True)
    if w is not None: p.setStyle(skia.Paint.kStroke_Style); p.setStrokeWidth(w)
    if cap: p.setStrokeCap(skia.Paint.kRound_Cap); p.setStrokeJoin(skia.Paint.kRound_Join)
    if blur: p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle,blur))
    if add: p.setBlendMode(skia.BlendMode.kPlus)
    return p
def ease(x): x=np.clip(x,0,1); return x*x*(3-2*x)
def fade(t,a,b,d=.4): return float(ease((t-a)/d)*ease((b-t)/d))
def text(c,s,x,y,size,color=WHITE,a=1.,w='SemiBold',align='l',disp=False,shadow=True):
    f=font(size,w,disp); m=f.measureText(s); x0=x-(m if align=='r' else m/2 if align=='c' else 0)
    if shadow: c.drawString(s,x0,y+1,f,P((0,0,0),.75*a,blur=5))
    c.drawString(s,x0,y,f,P(color,a)); return m
def wrap(s,size,width,w='SemiBold'):
    f=font(size,w); out=[];cur=''
    for k in s.split():
        n=(cur+' '+k).strip()
        if f.measureText(n)>width and cur: out.append(cur);cur=k
        else: cur=n
    return out+[cur]
class Rec:
    def __init__(s,path,group=None):
        if isinstance(path,(list,tuple)):       # a long run in parts: join the film_ arrays
            D=[np.load(p,allow_pickle=False) for p in path]
            class J(dict):
                files=property(lambda q:list(q))
            d=J({k:(np.concatenate([x[k] for x in D]) if k.startswith('film_') and D[0][k].ndim and D[0][k].shape[0]==len(D[0]['film_t']) else D[0][k]) for k in D[0].files})
        else: d=np.load(path,allow_pickle=False)
        s.d=d; g=[str(x) for x in d['film_groups']] if 'film_groups' in d.files else ['']
        i=g.index(group) if group and len(g)>1 else 0
        def get(k):
            a=d[k]; a=a[:,i] if a.ndim==(4 if k=='film_body' else 3) else a
            a=a.astype('f4')
            if k+'_scale' in d.files: a=a*float(d[k+'_scale'])
            if k+'_offset' in d.files: a=a+float(d[k+'_offset'])
            return a
        s.t=d['film_t'].astype('f8'); s.cells=get('film_cells'); s.body=get('film_body')
        s.names=[str(x) for x in d['cell_names']]; s.ix={n:k for k,n in enumerate(s.names)}
        s.info=json.loads(str(d['info'])); s.test='TEST' in str(s.info.get('version','')).upper()
        s.ev=[]
        if 'events' in d.files:
            w=int(d['film_worms'][i]) if 'film_worms' in d.files else int(d['film_worm']) if 'film_worm' in d.files else None
            s.ev=[(float(e['t']),float(e['x']),float(e['y'])) for e in d['events'] if w is None or int(e['worm'])==w]
        s.c=s.body.mean(1)
        ax=s.body[:,0]-s.body[:,-1]; ax/=np.maximum(np.linalg.norm(ax,axis=1,keepdims=True),.1); k=10
        dc=np.zeros_like(s.c); dc[k:]=(s.c[k:]-s.c[:-k])/(k*.025); s.v=(dc*ax).sum(1)
        q=np.ones(41)/41; pad=np.pad(s.c,((20,20),(0,0)),'edge'); s.cam=np.stack([np.convolve(pad[:,j],q,'valid') for j in (0,1)],1)
        pad=np.pad(s.cam,((40,40),(0,0)),'edge'); q=np.ones(81)/81; s.cam=np.stack([np.convolve(pad[:,j],q,'valid') for j in (0,1)],1)
    def at(s,a,t):
        x=np.interp(t,s.t,np.arange(len(s.t))); i=int(x); j=min(i+1,len(s.t)-1); f=x-i; return a[i]*(1-f)+a[j]*f
    def group(s,p): return [k for n,k in s.ix.items() if any(n==q or (n.startswith(q) and n[len(q):] in('L','R','DL','DR','VL','VR')) for q in p.split(','))]
Z=np.load(HOME+'cell-shapes/neurons3d.npz'); 
class Nerves:
    """All 302 cells, each with its own traced shape (Virtual Worm, public domain)."""
    def __init__(s,names):
        zn={str(n):i for i,n in enumerate(Z['names'])}; s.o=[zn[n] for n in names]
        c=np.array([0,49,0],'f4'); f=lambda a:(a[:,[1,2,0]]-c[[1,2,0]])*np.array([1,1,1],'f4')  # x along body (head left), y up=dorsal, z depth
        p,q=f(Z['p']),f(Z['q']); s.soma=f(Z['soma'][:,:3])[s.o]; s.rad=Z['soma'][s.o,3]/2; idx=Z['idx']
        s.seg=[(p[idx==i],q[idx==i]) for i in s.o]
        g=np.linspace(-400,400,81); M=[(lambda z:(np.median([z.min(),z.max()]),max(12,(z.max()-z.min())/2)) if len(z) else (np.nan,12))(p[abs(p[:,0]-k)<10,1]) for k in g]; M=np.array(M); ok=~np.isnan(M[:,0])
        s.lat=np.clip((s.soma[:,1]-np.interp(s.soma[:,0],g[ok],M[ok,0]))/np.interp(s.soma[:,0],g[ok],M[ok,1]),-1,1)*.62
    def _paths(s,rot):
        k=round(rot,4)
        if getattr(s,'_k',None)!=k:
            cr,sr=math.cos(rot),math.sin(rot); s._k=k; s._p=[]; pr=lambda v:np.stack([v[:,0],-(v[:,1]*cr-v[:,2]*sr)],1).tolist(); s._b=skia.Path()
            for p,q in s.seg:
                x=skia.Path(); last=None
                for u,v in zip(pr(p),pr(q)):
                    if u!=last: x.moveTo(*u)
                    x.lineTo(*v); last=v
                s._p.append(x); s._b.addPath(x)
            s._s=np.array(pr(s.soma))
        return s._p,s._b,s._s
    def draw(s,canvas,act,rot,cx,cy,sc,a=1.,focus=0,dim=.16,hi=None,mark=None):
        """act: 302 levels 0 to 1; sc: pixels per micron; focus: body position (micron) at cx; hi: cells kept bright; mark: {cell: color}"""
        PP,base,so=s._paths(rot); canvas.save(); canvas.translate(cx-focus*sc,cy); canvas.scale(sc,sc)
        canvas.drawPath(base,P(GRAY,dim*a,max(.8,.32*sc)/sc))
        for i in range(len(so)): canvas.drawCircle(float(so[i,0]),float(so[i,1]),float(max(1.6,s.rad[i]*sc*.8)/sc),P(GRAY,(dim+.16)*a))
        for i in np.argsort(act):
            g=float(act[i]); k=1. if hi is None or i in hi else .35
            if g<.06: continue
            C=GOLD if not mark or i not in mark else mark[i]; pa=PP[i]
            canvas.drawPath(pa,P(C,.20*g*k*a,max(3,1.6*sc)/sc,blur=max(2.5,1.0*sc)/sc,add=True))
            canvas.drawPath(pa,P(C,.75*g*k*a,max(1.1,.5*sc)/sc,add=True))
            r=float(max(2.2,s.rad[i]*sc))/sc; x,y=map(float,so[i])
            canvas.drawCircle(x,y,r*2.2,P(C,.45*g*k*a,blur=r*1.2,add=True)); canvas.drawCircle(x,y,r,P((255,226,160),min(1,.35+g)*k*a))
        canvas.restore(); return so*sc+np.array([cx-focus*sc,cy])
_rng=np.random.default_rng(7); STARS=np.c_[_rng.random((420,2)),_rng.random((420,2))]
def bg(c,cam=(0,0),t=0,amt=1.):
    c.clear(col(NAVY))
    g=skia.GradientShader.MakeRadial((W*.5,H*.42),W*.7,[col((14,26,52),.9),col(NAVY,0)]); c.drawRect(skia.Rect(0,0,W,H),skia.Paint(Shader=g))
    for x,y,m,d in STARS:
        px=(x*W-cam[0]*(6+14*d)+t*1.2*d)%W; py=(y*H-cam[1]*(6+14*d))%H
        c.drawCircle(px,py,.6+1.1*m*m,P(WHITE,amt*(.12+.45*m*m)*(.8+.2*math.sin(t*1.3+40*m))))
def spline(p,n=121):
    k=len(p); x=np.linspace(0,k-1,n); i=np.clip(x.astype(int),0,k-2); f=(x-i)[:,None]; q=np.vstack([2*p[0]-p[1],p,2*p[-1]-p[-2]]); a,b,c,d=q[i],q[i+1],q[i+2],q[i+3]
    return .5*(2*b+(c-a)*f+(2*a-5*b+4*c-d)*f**2+(3*b-a-3*c+d)*f**3)
_u=np.linspace(0,1,121); PROF=.036*np.minimum(1,np.minimum((_u/.09+.03)**.38,((1-_u)/.30+.004)**.75))+.0015
class Plate:
    def __init__(s,rec,x=0,y=0,w=W,h=H): s.r=rec; s.b=(x,y,w,h)
    def draw(s,c,t,sc,off=(0,0),a=1.,trail=20,grid=True,cells=True,nv=None,act=None,scale_bar=True,cam=None,mark=True,tint=None):
        r=s.r; x,y,w,h=s.b; cm=r.at(r.cam,t) if cam is None else cam
        X=lambda p:np.stack([x+w/2+off[0]+(p[...,0]-cm[0])*sc,y+h/2+off[1]-(p[...,1]-cm[1])*sc],-1)
        c.save(); c.clipRect(skia.Rect(x,y,x+w,y+h))
        if grid:
            for k in range(int(cm[0]-w/sc/2)-1,int(cm[0]+w/sc/2)+2): 
                g=X(np.array([k,0.]))[0]; c.drawLine(g,y,g,y+h,P(TEAL,.055*a,1))
            for k in range(int(cm[1]-h/sc/2)-1,int(cm[1]+h/sc/2)+2): 
                g=X(np.array([0.,k]))[1]; c.drawLine(x,g,x+w,g,P(TEAL,.055*a,1))
        i=int(np.searchsorted(r.t,t)); i0=max(0,i-int(trail*40)); T=X(r.c[i0:i+1:4])
        for k in range(1,len(T)): 
            back=r.v[i0+4*k]<-.02; c.drawLine(*map(float,T[k-1]),*map(float,T[k]),P(ORANGE if back else TEAL,.5*a*(k/len(T))**1.2,3))
        b=r.at(r.body,t); b=np.vstack([b[0]+.5*(b[0]-b[1]),b[1:-1],b[-1]+.5*(b[-1]-b[-2])]); m=spline(b); q=X(m)
        d=np.gradient(q,axis=0); d/=np.linalg.norm(d,axis=1,keepdims=True); n=np.stack([-d[:,1],d[:,0]],1); wd=(PROF*sc)[:,None]
        def shape(f,o=0.):
            L=q+n*wd*(f+o); R=q-n*wd*(f-o); p=skia.Path(); V=np.vstack([L,R[::-1]]); p.moveTo(*map(float,V[0])); [p.lineTo(*map(float,v)) for v in V[1:]]; p.close(); return p
        base=tint or TEAL
        c.drawPath(shape(1.25),P(base,.35*a,blur=sc*.03))
        dark=tuple(k*.30+n_*.4 for k,n_ in zip(base,NAVY))
        c.drawPath(shape(1.),P(dark,a))
        for f,k in((.86,.45),(.66,.62),(.44,.8)): c.drawPath(shape(f,-.10),P(tuple(v*k for v in base),.55*a,blur=sc*.006))
        c.drawPath(shape(.14,-.42),P(WHITE,.35*a,blur=sc*.005))
        if cells and act is not None and nv is not None:
            yb=np.clip((nv.soma[:,0]+400)/800,0.004,.996); j=yb*120; jj=np.clip(j.astype(int),0,119); f=(j-jj)[:,None]
            ctr=q[jj]*(1-f)+q[jj+1]*f; lat=nv.lat[:,None]; Q=ctr+n[jj]*wd[jj]*lat
            for k in np.argsort(act):
                g=float(act[k]); 
                if g<.12: continue
                px,py=map(float,Q[k]); c.drawCircle(px,py,sc*.016,P(GOLD,.15*g*a,blur=sc*.010,add=True)); c.drawCircle(px,py,max(1.2,sc*.0042),P((255,220,150),.85*g*a))
        if mark:
            for e,ex,ey in r.ev:
                if -0.15<t-e<1.4:
                    p=X(np.array([ex,ey])); u=t-e; hd=q[0]
                    if u<.55:
                        k=float(ease((u+.15)/.15)); dirv=(q[0]-q[8]); dirv/=np.linalg.norm(dirv); tip=p+dirv*sc*.02+dirv*(1-k)*60; e2=tip+dirv*sc*.42
                        c.drawLine(*map(float,tip),*map(float,e2),P(WHITE,.85*a*min(1,(.55-u)/.15),3.2))
                    if u>0: 
                        for z in(0,.18):
                            if u>z: R=(u-z)*sc*.22+6; c.drawCircle(*map(float,p),R,P(WHITE,.8*a*max(0,1-(u-z)/1.2),3))
        if scale_bar:
            c.drawLine(x+w-90-sc*.5,y+h-42,x+w-90,y+h-42,P(WHITE,.8*a,3)); text(c,'0.5 mm',x+w-90-sc*.25,y+h-56,22,a=.85*a,align='c',w='Medium')
        c.restore(); return q
def lanes(c,r,rows,t,x,y,w,h,span=(1.0,4.0),a=1.,t0=None,title=None,full=1.):
    """Recorded levels of named cells, a playhead at now. rows: (label, cells, note)"""
    lo=(t-span[0]) if t0 is None else t0-span[0]; hi=lo+span[0]+span[1]; lh=h/len(rows)
    i=(r.t>=lo)&(r.t<=min(hi,t)); tt=r.t[i]
    for k,(lab,cc) in enumerate(rows):
        y0=y+lh*k; base=y0+lh*.86; amp=lh*.66
        c.drawLine(x,base,x+w,base,P(GRAY,.35*a,1))
        text(c,lab,x-18,y0+lh*.62,26,a=a,align='r')
        for z in cc:
            v=r.cells[i,z]*full; 
            if len(v)<2: continue
            p=skia.Path(); X=x+(tt-lo)/(hi-lo)*w; Y=base-np.clip(v,0,1)*amp; p.moveTo(float(X[0]),float(Y[0])); [p.lineTo(float(X[m]),float(Y[m])) for m in range(1,len(X))]
            c.drawPath(p,P(GOLD,.85*a/max(1,len(cc)**.35),2.4))
    if t0 is not None:
        X=x+span[0]/(hi-lo)*w; c.drawLine(X,y,X,y+h,P(WHITE,.55*a,2)); text(c,'touch',X,y-10,22,a=.9*a,align='c',w='Medium')
    if t<=hi: X=x+(t-lo)/(hi-lo)*w; c.drawLine(X,y,X,y+h,P(TEAL,.7*a,2))
def caption(c,s,a=1.,y=960,size=54,x=W/2,width=1500):
    if a<=0: return
    L=wrap(s,size,width)
    for k,l in enumerate(L): text(c,l,x,y-(len(L)-1-k)*size*1.22,size,a=a,align='c',w='SemiBold',disp=False)
def tag(c,a=1.,test=False,chapter=None):
    text(c,'Simulated worm',W-48,58,24,color=(200,210,226),a=.85*a,align='r',w='Medium')
    if chapter: text(c,chapter,48,62,30,a=.95*a,w='SemiBold')
    if test: text(c,'TEST PATTERN, NOT A RECORDING',W/2,H/2,64,color=(255,60,60),a=.8,align='c',w='Bold')
