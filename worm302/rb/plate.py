"""LEARN-302: batched point worms on a plate with a smell. Shapes: n landscapes, m worms each. mm and seconds, one step DT. (Qwen's two drafts had wrong axes in drift and lost the worms' state; rewritten by Claude.)"""
import math,torch; DT=.5; SIZE=(90.,75.)
def make_field(n,rng,dev,dtype=torch.float32):
    r=lambda:torch.rand(n,2,generator=rng,device=dev,dtype=dtype); return dict(c=torch.stack([r()*SIZE[0],r()*SIZE[1]],-1),s=torch.stack([15+20*r(),15+20*r()],-1),h=.4+.6*r())      # 2 bumps
def smell(f,p):      # p (n,m,2) -> concentration (n,m), gradient (n,m,2)
    d=p[:,:,None]-f['c'][:,None]; s=f['s'][:,None]; e=f['h'][:,None]*torch.exp(-.5*(d/s)**2).prod(-1); return e.sum(-1),-(e[...,None]*d/s**2).sum(2)
def init(f,m,rng):
    n=len(f['h']); kw=dict(generator=rng,device=f['h'].device,dtype=f['h'].dtype); z=torch.tensor(SIZE,device=kw['device'],dtype=kw['dtype']); return dict(pos=5+torch.rand(n,m,2,**kw)*(z-10),head=torch.rand(n,m,**kw)*2*math.pi,rev=torch.zeros(n,m,device=kw['device'],dtype=torch.bool))
def move(st,back,steer,rng,speed=.15,noise=.12):      # back (n,m) bool, steer (n,m) rad/s; on going forward again a random turn around 180 degrees
    h=st['head']; N=lambda:torch.randn(h.shape,generator=rng,device=h.device,dtype=h.dtype); h=h+torch.where(st['rev']&~back,math.pi+.8*N(),0*h)+torch.where(back,0*h,steer.clamp(-.6,.6)*DT)+noise*DT**.5*N()
    sg=torch.where(back,-1.,1.).to(h.dtype)*speed*DT; q=st['pos']+sg[...,None]*torch.stack([h.cos(),h.sin()],-1); z=torch.tensor(SIZE,device=h.device,dtype=h.dtype); p=q.clamp(min=0).minimum(z); out=p!=q
    h=torch.where(out[...,0],math.pi-h,h); h=torch.where(out[...,1],-h,h); return dict(pos=p,head=h,rev=back)
def drift(P,f,per=False):      # P (n,m,T,2): movement up the gradient / distance moved, from positions once per second
    Q=P[:,:,::2]; v=Q[:,:,1:]-Q[:,:,:-1]; n,m,T,_=v.shape; g=smell(f,Q[:,:,:-1].reshape(n,m*T,2))[1].view(n,m,T,2); a=g.norm(dim=-1,keepdim=True); u=torch.where(a>1e-4,g/a.clamp(min=1e-12),0*g); k=(1,2) if per else (0,1,2); return (v*u).sum(-1).sum(k)/v.norm(dim=-1).sum(k)
if __name__=='__main__':
    dev='cpu'; rng=torch.Generator(dev).manual_seed(0); n,m,T=8,200,1200; f=make_field(n,rng,dev,torch.float64); p=torch.rand(n,50,2,dtype=torch.float64)*torch.tensor(SIZE); g=smell(f,p)[1]; e=1e-5; D=[]
    for k in (0,1): q=torch.zeros(2,dtype=torch.float64); q[k]=e; D.append((smell(f,p+q)[0]-smell(f,p-q)[0])/(2*e))
    er=float((torch.stack(D,-1)-g).abs().max()); print('gradient error',er); assert er<1e-6
    def run(up,down,steer=0.):
        st=init(f,m,rng); left=torch.zeros(n,m); c=smell(f,st['pos'])[0]; P=[]
        for t in range(T):
            P.append(st['pos']); c1,g=smell(f,st['pos']); go=torch.rand(n,m,generator=rng)<torch.where(c1<c,down,up); c=c1; left=torch.where((left<=0)&go,6.,left-1); x=st['head'].cos()*g[...,1]-st['head'].sin()*g[...,0]; st=move(st,left>0,steer*x.sign(),rng)
        P=torch.stack(P,2); assert (P>=0).all() and (P<=torch.tensor(SIZE)).all(); return float(drift(P,f))
    r=dict(blind=run(.02,.02),smeller=run(.005,.04),reversed_smeller=run(.04,.005),steerer=run(0.,0.,.5)); print(r); assert abs(r['blind'])<.03 and r['smeller']>.1 and r['reversed_smeller']<-.05 and r['steerer']>.5; print('all checks pass')
