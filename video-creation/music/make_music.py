"""Original signature music for the worm videos. Everything is computed here: no samples, no recordings, no existing melody.
Slow 4/4, E-flat Lydian colour, additive organ + detuned synth pad + plain sine sub, long swells, computed reverb."""
import numpy as np, sys, wave
SR=48000; rng=np.random.default_rng(302)
f=lambda m:440*2**((m-69)/12)
def env(n,a,r):
    e=np.ones(n); a=int(a*SR); r=int(r*SR); e[:a]=np.sin(np.linspace(0,np.pi/2,a))**2; e[-r:]*=np.cos(np.linspace(0,np.pi/2,r))**2; return e
def organ(m,d,a=1.2,r=1.8):
    n=int(d*SR); t=np.arange(n)/SR; x=np.zeros(n)
    for k,g in ((.5,.35),(1,1),(2,.5),(3,.22),(4,.16),(6,.05),(8,.03)):
        for dt in (-.0008,.0011): x+=g*np.sin(2*np.pi*f(m)*k*(1+dt)*t+rng.uniform(0,6.28))
    return x*env(n,a,r)*(1+.04*np.sin(2*np.pi*.7*t))
def pad(m,d,a=2.5,r=3.):
    n=int(d*SR); t=np.arange(n)/SR; L=np.zeros(n); R=np.zeros(n)
    for i,dt in enumerate((-.005,-.002,.0015,.0045)):
        x=sum(np.sin(2*np.pi*f(m)*k*(1+dt)*t+rng.uniform(0,6.28))/k**1.9 for k in range(1,8)); L+=x*(1-.25*i); R+=x*(.25+.25*i)
    e=env(n,a,r); return np.stack([L*e,R*e])
def bell(m,d=4.):
    n=int(d*SR); t=np.arange(n)/SR; x=sum(g*np.sin(2*np.pi*f(m)*k*t)*np.exp(-t*q) for k,g,q in ((1,1,.9),(2,.35,1.6),(3.01,.12,2.6),(5.02,.04,4))); a=int(.03*SR); x[:a]*=np.linspace(0,1,a); return x*env(n,.03,.6)
class Mix:
    def __init__(s,d): s.b=np.zeros((2,int(d*SR)))
    def add(s,x,t,g=1.,p=0.):
        if x.ndim==1: x=np.stack([x*np.cos((p+1)*np.pi/4),x*np.sin((p+1)*np.pi/4)])*1.2
        i=int(t*SR); n=min(x.shape[1],s.b.shape[1]-i); s.b[:,i:i+n]+=g*x[:,:n]
    def out(s,path,wet=.42,fi=.5,fo=3.):
        n=int(4.5*SR); t=np.arange(n)/SR; ir=rng.standard_normal((2,n))*np.exp(-t*1.55); ir=np.stack([np.convolve(c,np.ones(9)/9,'same') for c in ir]); ir[:,:int(.02*SR)]=0; ir/=np.sqrt((ir**2).sum(1,keepdims=True))
        N=s.b.shape[1]+n; w=np.fft.irfft(np.fft.rfft(s.b,N)*np.fft.rfft(ir,N),N)[:,:s.b.shape[1]]; y=s.b*(1-wet)+w*wet
        k=y.shape[1]; e=np.ones(k); a=int(fi*SR); r=int(fo*SR); e[:a]=np.linspace(0,1,a); e[-r:]*=np.cos(np.linspace(0,np.pi/2,r))**2; y*=e; y=np.tanh(1.1*y/np.abs(y).max())*.8
        with wave.open(path,'wb') as h: h.setnchannels(2); h.setsampwidth(2); h.setframerate(SR); h.writeframes((y.T*32767).astype('<i2').tobytes())
MOTIF=[58,65,69,74,72]      # Bb F A D C : our five signature notes
def theme(p):
    m=Mix(46); bars=[(39,(58,63,65,67)),(39,(57,60,65,67)),(36,(58,63,67,70)),(34,(58,62,65,69)),(39,(58,65,67,70))]      # Eb(add9) | F over Eb | Cm7 | Bb maj7 | Eb(add9)
    for i,(b,ch) in enumerate(bars):
        t=i*8.; g=(.35,.55,.75,1.,.8)[i]; d=10.5 if i<4 else 13
        for q in ch: m.add(pad(q,d),t,.10*g); m.add(organ(q,d,2.2,3),t,.045*g*(i>0))
        m.add(organ(b,d,1.5,3),t,.16*g); x=int(d*SR); m.add(np.sin(2*np.pi*f(b)*np.arange(x)/SR)*env(x,2,3),t,.18*g)
    for s,g,o in ((6,.10,12),(22,.15,12)):
        for k,(q,b) in enumerate(zip(MOTIF,(0,1.5,3,4,6))): m.add(bell(q+o,5),s+b,g,(-.5,.5,-.2,.3,0)[k]); m.add(organ(q+o,2.6,.5,1.4),s+b,.022*(s>10))
    m.add(bell(82,6),38,.08)
    m.out(p,fi=1.2,fo=6)
def sting(p):
    m=Mix(6)
    for q in (58,63,65,67): m.add(pad(q,6,1.,3.),0,.09); m.add(organ(q,6,1.,3),0,.03)
    m.add(organ(39,6,.8,3),0,.12)
    for k,(q,b) in enumerate(zip(MOTIF,(.3,.8,1.3,1.7,2.5))): m.add(bell(q+12,3.4),b,.17,(-.4,.4,-.2,.2,0)[k])
    m.out(p,fi=.15,fo=2.5)
theme(sys.argv[1]+'/theme.wav'); sting(sys.argv[1]+'/signature.wav')
