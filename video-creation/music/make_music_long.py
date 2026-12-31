"""Longer pieces of the chosen signature music (same notes and instruments as make_music.py): a 20 s outro and a 40 s bed that loops."""
import sys, re
import numpy as np, wave
src=open(sys.argv[2]).read(); exec(src[:src.rindex('theme(sys.argv[1]')])
out=sys.argv[1]
def render(m,path,fi,fo): m.out(path,fi=fi,fo=fo)
m=Mix(20)      # outro: the five notes once more, then rest on the home chord
for t,b,ch,d in ((0,39,(58,63,65,67),9),(7,36,(58,63,67,70),8),(13,39,(58,65,67,70),7)):
    for q in ch: m.add(pad(q,d,2.,3.),t,.09); m.add(organ(q,d,2.,3),t,.03)
    m.add(organ(b,d,1.5,3),t,.13); x=int(d*SR); m.add(np.sin(2*np.pi*f(b)*np.arange(x)/SR)*env(x,1.5,3),t,.13)
for k,(q,b) in enumerate(zip(MOTIF,(1.5,3,4.5,6,8.5))): m.add(bell(q+12,4.5),b,.15,(-.4,.4,-.2,.2,0)[k])
render(m,out+'/outro.wav',.6,5)
m=Mix(80)      # bed: two passes of five bars rendered; the second pass (40 to 80 s) holds the first one's tails, so it loops
bars=[(39,(58,63,65,67)),(39,(57,60,65,67)),(36,(58,63,67,70)),(34,(58,62,65,69)),(39,(58,65,67,70))]
for p in range(2):
    st=rng.bit_generator.state
    if p: rng.bit_generator.state=st0
    else: st0=st
    for i,(b,ch) in enumerate(bars):
        t=p*40+i*8.; d=10.5
        for q in ch: m.add(pad(q,d),t,.07); m.add(organ(q,d,2.2,3),t,.018)
        m.add(organ(b,d,1.5,3),t,.10); x=int(d*SR); m.add(np.sin(2*np.pi*f(b)*np.arange(x)/SR)*env(x,2,3),t,.11)
n=int(4.5*SR); tt=np.arange(n)/SR; ir=rng.standard_normal((2,n))*np.exp(-tt*1.55); ir=np.stack([np.convolve(c,np.ones(9)/9,'same') for c in ir]); ir/=np.sqrt((ir**2).sum(1,keepdims=True))
N=m.b.shape[1]+n; w=np.fft.irfft(np.fft.rfft(m.b,N)*np.fft.rfft(ir,N),N)[:,:m.b.shape[1]]; y=(m.b*.55+w*.45)[:,40*SR:]
# the last 10.5 s bars were cut at 80 s only in the reverb tail; blend the first 2 s of the loop with what follows it
y=np.tanh(1.1*y/np.abs(y).max())*.8
with wave.open(out+'/bed.wav','wb') as h: h.setnchannels(2); h.setsampwidth(2); h.setframerate(SR); h.writeframes((y.T*32767).astype('<i2').tobytes())
print('seam jump',float(abs(y[:,0]-y[:,-1]).max()),'level first/last second',[round(float(np.sqrt((s**2).mean())),4) for s in (y[:,:SR],y[:,-SR:])],'usual step',float(abs(np.diff(y)).max()))
