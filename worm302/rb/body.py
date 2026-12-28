"""body.py : B worms as bending rods on agar, 2D (a worm on agar lies on its side and bends dorsal-ventral). mm, s, microNewton.
25 stiff segments, 24 joints; joint r carries muscle row r (left and right muscles of a side pull together). Overdamped force balance, bending solved implicitly, so steps of 25 ms are stable. Nothing moves the worm but friction of its own bending.
Drag (Boyle 2012, agar): 128 sideways, 3.2 lengthwise uN s/mm2. Bending stiffness 0.095 uN mm2 (Fang-Yen 2010). FROM MEMORY, to be checked against the papers."""
import math,torch
NS,NJ=25,24; L=1.0; l=L/NS; CN,CT,EB=128.,3.2,.095; KMAX=20.      # KMAX: curvature (1/mm) at full one-sided pull
import os; NOTRAVEL=os.environ.get('NOTRAVEL','')      # SCORING_AUDIT row 5, the travel-removing control. '' (default): nothing below is used and step() computes exactly what it always did.
# 'tread'  : physics untouched; after every step the whole body is shifted back so its centre (mean of the 25 segment middles) stays where it was. A treadmill: the agar slides under the worm. Bending and turning are the free worm's.
# 'hold'   : the centre is held by an outside force (a constraint in the force balance), the agar stays put, so the segments must slip over it. Bending stiffness and drag are untouched.
# 'iso'    : equal sideways and lengthwise drag, so bending gives no thrust. 'iso' sets lengthwise = sideways (128); 'iso:<x>' sets both to x.
# PIN in rb/world.py is NOT this control: it multiplies the whole resistance matrix, the rotational block included, and freezes the bending (LOOKED_AT entry 1).
_M=NOTRAVEL.split(':')[0]; assert _M in('','tread','hold','iso'),NOTRAVEL
_CN,_CT=(CN,CT) if _M!='iso' else ((float(NOTRAVEL.split(':')[1]),)*2 if ':' in NOTRAVEL else (CN,CN))
class Body:
    def __init__(s,n,dev,pos,head,visc=.0005,dtype=torch.float32):
        s.n,s.dev,s.dt_=n,dev,dtype; s.x0=pos.to(dtype).clone(); s.th=(head[:,None]+math.pi).expand(n,NS).to(dtype).clone(); s.act=torch.zeros(n,NJ,2,device=dev,dtype=dtype); s.visc=visc      # x0: middle of segment 0 (nose end); th: direction from head to tail
        i,j=torch.arange(NS,device=dev)[:,None],torch.arange(NS,device=dev)[None]; s.W=l*torch.where((j<i)&(j>0),1.,torch.where((i>0)&((j==0)|(j==i)),.5,0.)).to(dtype)
        D=torch.zeros(NJ,NS,device=dev,dtype=dtype); k=torch.arange(NJ,device=dev); D[k,k]=-1; D[k,k+1]=1; s.D=D; s.DD=D.T@D; s.rot=torch.diag(torch.full((NS,),_CN*l**3/12,device=dev,dtype=dtype))
    def pts(s):      # middles of all segments
        d=torch.stack([s.th.cos(),s.th.sin()],-1); return s.x0[:,None]+s.W@d
    def nose(s): return s.x0-.5*l*torch.stack([s.th[:,0].cos(),s.th[:,0].sin()],-1)
    def curv(s): return (s.th[:,1:]-s.th[:,:-1])/l      # + : bent towards dorsal
    def step(s,drive,dt,push=None,drag=None):      # drive (n,24,2) dorsal, ventral, 0..1; muscles follow within 0.1 s
        s.act+=(drive-s.act)*(1-math.exp(-dt/.1)); k0=KMAX*(s.act[...,0]-s.act[...,1]); c,sn=s.th.cos(),s.th.sin(); a=s.th[:,:,None]-s.th[:,None,:]      # a: angle i - j; normal of j seen from i
        Jt=torch.cat([c[...,None],sn[...,None],a.sin()*s.W],-1)*(_CT*l)**.5; Jn=torch.cat([-sn[...,None],c[...,None],a.cos()*s.W],-1)*(_CN*l)**.5; J=torch.cat([Jt,Jn],1); A=J.mT@J; A[:,2:,2:]+=s.rot; A=A if drag is None else A*drag[:,None,None]; A[:,2:,2:]+=(dt*EB+s.visc)/l*s.DD
        q=torch.zeros(s.n,NS+2,device=s.dev,dtype=s.dt_); q[:,2:]=-(EB/l)*((s.th@s.D.T-l*k0)@s.D)
        if push is not None: q[:,:2]+=push
        if _M in('tread','hold'): return s._held(A,q,dt,c,sn)
        u=torch.cholesky_solve(q[...,None],torch.linalg.cholesky_ex(A)[0])[...,0]; s.x0+=dt*u[:,:2]; s.th+=dt*u[:,2:]; return u
    def _held(s,A,q,dt,c,sn):      # NOTRAVEL=tread or hold; never reached by default
        Lc=torch.linalg.cholesky_ex(A)[0]; c0=s.pts().mean(1)
        if _M=='hold':      # centre velocity = C u, C = [I, mean over segments of W * normal]; solve A u = q + C^T f with C u = 0
            w=s.W.mean(0); C=torch.zeros(s.n,2,NS+2,device=s.dev,dtype=s.dt_); C[:,0,0]=1; C[:,1,1]=1; C[:,0,2:]=-sn*w; C[:,1,2:]=c*w
            Y=torch.cholesky_solve(torch.cat([q[...,None],C.mT],-1),Lc); f=-torch.linalg.solve(C@Y[...,1:],(C@Y[...,:1])); u=(Y[...,:1]+Y[...,1:]@f)[...,0]; s.hold_f=f[...,0]
        else: u=torch.cholesky_solve(q[...,None],Lc)[...,0]
        s.x0+=dt*u[:,:2]; s.th+=dt*u[:,2:]; s.x0-=s.pts().mean(1)-c0; return u
if __name__=='__main__':
    import numpy as np; T=torch.float64; P=[(p,w,a) for p in(1.5,2.,3.) for w in(1.,1.5,2.) for a in(.25,.5)]; n=len(P); p,w,a=[torch.tensor(v,dtype=T)[:,None] for v in zip(*P)]; r=torch.arange(NJ,dtype=T)[None]/NJ
    for nm,dt in(('25 ms',.025),('5 ms',.005)):
        b=Body(n,'cpu',torch.zeros(n,2),torch.zeros(n),dtype=T); c0=None; K=[]
        for k in range(int(20/dt)):
            m=a*torch.sin(2*math.pi*(k*dt/p-w*r)); b.step(torch.stack([m.clamp(min=0),(-m).clamp(min=0)],-1),dt)
            if k*dt>=8 and c0 is None: c0=b.pts().mean(1).clone()
            if k*dt>=8: K.append(b.curv()[:,12].clone())
        v=(b.pts().mean(1)-c0)/12; K=torch.stack(K).abs().amax(0); print(nm); [print('  period %.1f s, %.1f waves, pull %.2f: forward %.3f mm/s, sideways %+.3f, bend at mid-body %.1f /mm'%(*P[i],v[i,0],v[i,1],K[i])) for i in range(n)]
    for nm,dr in(('both sides pull alike',lambda t:(.5,.5)),('only the dorsal side pulls',lambda t:(.5,0.))):
        b=Body(1,'cpu',torch.zeros(1,2),torch.zeros(1),dtype=T); [b.step(torch.tensor(dr(k))[None,None].expand(1,NJ,2).to(T),.025) for k in range(400)]; print(nm,'moved',b.pts().mean(1).norm().item().__round__(4),'mm, curvature',b.curv().mean().item().__round__(2))
