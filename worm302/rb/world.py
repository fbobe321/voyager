"""world.py : one square lab plate (50 mm, wet agar, lid on) per worm, and what the worm's sense cells get from it. Sources and doubts: SPEC.md.
Plate: what spreads (smells A and B, CO2, scent of other worms, salt) is solved exactly on a 128 x 128 grid (0.39 mm) once a second: diffusion, loss, walls that let nothing through. Food lies on the same grid, with a thicker rim, and is eaten cell by cell.
Senses: read where the cells sit on the body, compared with the recent past where the real cell adapts, limited in strength, noisy. The worm gets nothing else: no food value, no danger value."""
import math,torch
SIZE=50.; GR=128; DX=SIZE/GR; FI=dict(odA=0,odB=1,co2=2,scent=3,salt=4); DIF=(1.,1.,16.,.02,.0015); LOSS=(1/100,1/100,1/10,1/7200,0.)      # mm2/s, 1/s. Smells: slowed by dissolving in agar, reach about 10 mm (a guess); CO2 and O2 in air; scent and salt in agar
SENSES=dict(      # name: (cells, place on body in segments)
 smellA=(('AWCL','AWCR'),0),smellB=(('AWAL','AWAR'),0),repel=(('ASHL','ASHR','AWBL','AWBR','ADLL','ADLR'),0),saltup=(('ASEL',),0),saltdown=(('ASER',),0),scent=(('ASKL','ASKR','ADLL','ADLR','ASIL','ASIR'),0),
 warm=(('AFDL','AFDR'),0),o2up=(('URXL','URXR','AQR'),0),o2tail=(('PQR',),24),o2down=(('BAGL','BAGR'),0),co2=(('BAGL','BAGR'),0),light=(('ASJL','ASJR','ASKL','ASKR','ASHL','ASHR','AWBL','AWBR'),0),
 nose=(('ASHL','ASHR','FLPL','FLPR','OLQDL','OLQDR','OLQVL','OLQVR','IL1L','IL1R','IL1DL','IL1DR','IL1VL','IL1VR'),0),front=(('ALML','ALMR','AVM'),6),tail=(('PLML','PLMR','PVM'),18),harsh=(('PVDL','PVDR','FLPL','FLPR'),12),
 lawn=(('CEPDL','CEPDR','CEPVL','CEPVR','ADEL','ADER'),0),lawnmid=(('PDEL','PDER'),12),eat=(('NSML','NSMR'),0))
KEY=list(SENSES); OTHERS=3      # other worms on the plate, as crawling scent sources only
import os; GRAZE=float(os.environ.get('GRAZE',1)); O2FLOOR=int(os.environ.get('O2FLOOR',0)); LAWN_CO2=float(os.environ.get('LAWN_CO2',.1))      # 1: low-oxygen sense never below 0; 2: low-oxygen sense off (BAG carries CO2 only)
PIN=float(os.environ.get('PIN',1))      # SCORING_AUDIT row 5: multiplies the body's resistance, so PIN>>1 gives a worm that undulates but cannot travel. 1 = no change at all.
class World:
    def __init__(s,n,dev,r,off=(),lid=True):
        s.n,s.dev,s.r,s.off=n,dev,r,off; u=lambda *a:torch.rand(n,*a,device=dev,generator=r); s.u=u; s.g=lambda *a:torch.randn(n,*a,device=dev,generator=r); pt=lambda k:SIZE*(.12+.76*u(k,2)); q=(torch.arange(GR,device=dev)+.5)*DX; s.q=q
        C=torch.cos(math.pi*torch.arange(GR,device=dev)[:,None]*(torch.arange(GR,device=dev)[None]+.5)/GR)*(2/GR)**.5; C[0]/=2**.5; s.C=C; k2=(math.pi*torch.arange(GR,device=dev)/SIZE)**2; k2=k2[:,None]+k2[None]; s.rate=torch.stack([a*k2+b for a,b in zip(DIF,LOSS)]).clamp(min=1e-9)
        c=pt(3); R=2+3*u(3,1,1); d=((q[None,None,:,None]-c[:,:,0,None,None])**2+(q[None,None,None,:]-c[:,:,1,None,None])**2)**.5; s.food=(((R-d)/.2).sigmoid()*(1+1.5*torch.exp(-.5*((d-R+.4)/.3)**2))).amax(1)      # lawns 2 to 5 mm wide in radius, rim about 2.5 times as thick
        s.full=s.food.sum((1,2)); s.isA=(u()<.5).float(); s.wet=torch.exp(.2*s.g()); s.rep=pt(2); s.lamp=pt(1); f=2*math.pi*u(); s.tdir=torch.stack([f.cos(),f.sin()],-1)*.05; s.oth=pt(OTHERS); s.oh=2*math.pi*u(OTHERS); s.t=0.; s.often=1/90; s.av={}; s.left=torch.zeros(n,device=dev); s.where=s.left.clone(); s.force=s.left.clone()
        age=(600+3000*u())[:,None,None,None]; S=s.fwd(s.source()); s.hat=S*(1-torch.exp(-s.rate*age))/s.rate; sa=pt(1)[:,0]; e=torch.exp(-.5*((q[None,:,None]-sa[:,0,None,None])**2+(q[None,None,:]-sa[:,1,None,None])**2)/25)*50; s.hat[:,4]=s.fwd(e)*torch.exp(-s.rate[4]*age[:,0]); s.show()      # the plate stood 10 to 60 minutes; salt spot up to 50 mM, 5 mm wide
    def fwd(s,x): return s.C@x@s.C.T
    def source(s):
        S=torch.zeros(s.n,5,GR,GR,device=s.dev); f=s.food; S[:,0]=f*s.isA[:,None,None]*.04; S[:,1]=f*(1-s.isA)[:,None,None]*.04; S[:,2]=f*LAWN_CO2; i=(s.oth/DX).long().clamp(0,GR-1); b=torch.arange(s.n,device=s.dev)[:,None]; S[:,3].index_put_((b,i[...,0],i[...,1]),torch.full((s.n,OTHERS),.02,device=s.dev),accumulate=True); return S
    def show(s): s.map=torch.cat([s.C.T@s.hat@s.C,s.food[:,None]],1).clamp(min=0)
    def second(s):      # once a second: spread, fade, other worms crawl on
        e=torch.exp(-s.rate); s.hat=s.hat*e+s.fwd(s.source())*(1-e)/s.rate; s.oh+=.3*s.g(OTHERS)+math.pi*(s.u(OTHERS)<.03); p=s.oth+.15*torch.stack([s.oh.cos(),s.oh.sin()],-1); s.oh=torch.where(((p<1)|(p>SIZE-1)).any(-1),s.oh+math.pi,s.oh); s.oth=p.clamp(1,SIZE-1); s.show()
    def at(s,p): g=(p/SIZE*2-1).flip(-1)[:,:,None]; return torch.nn.functional.grid_sample(s.map,g,align_corners=False,padding_mode='border')[...,0]      # (n,6,m)
    def sense(s,body,pump,dt):
        if int(s.t+dt)>int(s.t): s.second()
        s.t+=dt; P=body.pts(); nose=body.nose(); pos=torch.stack([nose,P[:,12],P[:,24]],1); F=s.at(pos); f=F[:,5]; z0=lambda v:v[:,0]
        def ad(k,x,tau,gain,base):      # change against the recent past, relative to the level
            a=s.av.setdefault(k,x.clone()); a+=(x-a)*dt/tau; return torch.tanh(gain*(x-a)/(a.abs()+base))
        thick=(f/2.5).clamp(max=1.2); o2=21-8*thick; o2=o2+0; air=.04+F[:,2]; temp=20+((pos-SIZE/2)*s.tdir[:,None]).sum(-1)      # oxygen sinks with the thickness of the lawn, lowest in the rim
        dA,dB=ad('A',F[:,0,0],5.,12,.02),ad('B',F[:,1,0],5.,12,.02); dS=ad('S',F[:,4,0],5.,12,1.); T=temp[:,0]; a=s.av.setdefault('T',T.clone()); dT=torch.tanh((T+.005*s.g()-a)/.05); a+=(T-a)*dt/10; dC=ad('C',air[:,0],5.,3,.1)
        new=(s.left<=0)&(s.u()<dt*s.often); s.where=torch.where(new,s.u(),s.where); s.force=torch.where(new,torch.exp(.7*s.g()+.7),s.force); s.left=torch.where(new,.5+0*s.left,s.left-dt); on=(s.left>0).float(); pr=torch.tanh(s.force/2)*on      # touched now and then: 0.5 s, mostly 1 to 10 uN, half strength near 1 uN
        lo,hi=(-nose).clamp(min=0),(nose-SIZE).clamp(min=0); wall=((lo+hi).sum(-1)>0).float(); D=lambda c:(nose[:,None]-c).norm(dim=-1); rep=torch.exp(-.5*(D(s.rep)/1.5)**2).sum(-1); lamp=((4-D(s.lamp)[:,0])/.3).sigmoid()
        c=dict(smellA=-dA,smellB=dB,repel=torch.tanh(2*rep),saltup=dS.clamp(min=0),saltdown=(-dS).clamp(min=0),scent=torch.tanh(F[:,3,0]/2),warm=dT,o2up=(o2[:,0]-17)/4,o2tail=(o2[:,2]-17)/4,o2down=(17-o2[:,0])/4,co2=dC.clamp(min=0),light=lamp,nose=torch.maximum(wall,pr*(s.where<.06)),front=pr*((s.where>=.06)&(s.where<.5)),tail=pr*(s.where>=.5),harsh=torch.tanh((s.force-6).clamp(min=0)/3)*on,lawn=torch.tanh(2*f[:,0]),lawnmid=torch.tanh(2*f[:,1]),eat=torch.tanh(2*f[:,0])*pump)
        bite=torch.tanh(2*f[:,0])*pump; i=(nose/DX).long().clamp(0,GR-1); b=torch.arange(s.n,device=s.dev); s.food[b,i[:,0],i[:,1]]=(s.food[b,i[:,0],i[:,1]]-bite*dt/20*GRAZE).clamp(min=0)      # GRAZE 1: a grid cell is bare after about 20 s of steady eating (our guess, far too fast); 0.01: after half an hour
        if O2FLOOR: c['o2down']=c['o2down'].clamp(min=0)*(0. if O2FLOOR==2 else 1.)      # 24 Dec: without this, oxygen above the band (bare plate) pushes BAG at -1 all the time and the CO2 signal in the same cells never shows (measured in a side test). Knob O2FLOOR=1, off by default
        c={k:(0*v if k in s.off else v)+.05*s.g() for k,v in c.items()}; fl=s.wet*(1-.2*torch.tanh(f.mean(1))); return c,dict(bite=bite,push=200*(lo-hi),drag=(fl if PIN==1 else fl*PIN),rep=rep,lamp=lamp,temp=T,o2=o2[:,0],co2=air[:,0],odor=F[:,0,0]+F[:,1,0],salt=F[:,4,0],scent=F[:,3,0],touch=on)
