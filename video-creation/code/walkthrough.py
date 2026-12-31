"""Long video 3, the slow-motion walkthrough: the worm freezes, the view moves in on one group of cells, the voice says what they do, and it moves on.
The picture is the 3D nervous system of hologram.py, driven by the recording of each story. The order and the times come from the recordings.
usage: python3 walkthrough.py PART OUT.mp4 | python3 walkthrough.py PART OUT stills auto|1,2     PART: nose turn smell added end"""
import sys,os,json,math,hashlib,subprocess; PART,OUT=sys.argv[1],sys.argv[2]; ARGS=sys.argv[3:]; sys.argv=['hologram.py',OUT]; os.environ['WV']=os.environ['HV']='1920x1080'
from multiprocessing import Pool
import numpy as np, skia, soundfile as sf, hologram as H3, wormviz as V
from wormviz import *
FPS=30; r_=HOME+'recordings/v16_'; SUB=(170,190,214); LITE=(200,210,226)
def say(l):
    f=HOME+'work/voice/'+hashlib.md5(('L.95'+l).encode()).hexdigest()[:12]+'.wav'
    if not os.path.exists(f):
        global KK
        if 'KK' not in globals():
            from kokoro_onnx import Kokoro
            KK=Kokoro(HOME+'voice-model/kokoro-v1.0.onnx',HOME+'voice-model/voices-v1.0.bin')
        a,sr=KK.create(l,voice='af_heart',speed=.95,lang='en-us'); sf.write(f,a,sr)
    return f,sf.info(f).duration
BARE=[r_+'bare_plate_part1of2.npz',r_+'bare_plate_part2of2.npz']; FD=[r_+f'food_worm2_part{k}of3.npz' for k in(1,2,3)]
def cells(w): return [i for i,n in enumerate(R.names) if any(n==x or (n[:len(x)]==x and n[len(x):] in('L','R','V','D','DL','DR','VL','VR')) or (x in('DA','VA','DB','VB') and n[:2]==x and n[2:].isdigit()) for x in w.split(','))]
FW,BK=(120,205,235),ORANGE
# step: (seconds from the event, cells to look at or '', name on screen, color, caption, voice line). run: (speed, from, to, caption, voice line)
ST=dict(
 nose=dict(rec=(r_+'nose.npz','nose'),E=None,slow=12,title='A nose touch',spin=0.,steps=[
  (-.02,'','',WHITE,'Time stands still.','Here is a worm just before a touch on its nose. We have stopped time. In the next half second, its nervous system will notice, decide and act. Let us walk through it, one step at a time.'),
  (0.,'AVB,PVC','AVB, PVC',FW,'The forward cells are on.','Start with what it is doing now. A V B sits in the head, and P V C sits in the tail. While they are on, the worm crawls ahead.'),
  (.19,'IL1','IL1',GOLD,'The first touch cells answer.','The touch lands on the tip of the nose. These six cells, I L 1, have endings right there. A fifth of a second in, they are lighting up.'),
  (.26,'AVA,AVD,AVE','AVA, AVD, AVE',BK,'The back-up cells switch on.','Now the turning point. In less than a tenth of a second, the back-up cells go from quiet to full.'),
  (.29,'AVB,PVC','AVB, PVC',FW,'The forward cells go dark.','Look back at the forward cells. They have gone dark. The two groups hold each other down, and the back-up side has won.'),
  (.33,'ASH,FLP','ASH, FLP',GOLD,'More touch cells join in.','Only now do two more kinds of touch cells come up, A S H and F L P. They join the first ones.'),
  (.45,'DA,VA','DA, VA',BK,'The motor cells for going backward.','The signal reaches the motor cells along the body. D A and V A are the ones for going backward.')],
  runs=[(1/3,.45,2.75,'And it backs away.','And there it is. The wave along the body turns around, and the worm moves tail first.'),(1.,-1.5,4.,'Again, at full speed.','Here it is again at full speed. The decision takes less than half a second.')]),
 turn=dict(rec=(BARE,None),E=122.15,slow=12,title='A back-up and a turn',spin=-4.,steps=[
  (-.4,'AVB,PVC','AVB, PVC',FW,'Nothing touches it.','This time, nothing touches it. Here it is a moment before, crawling ahead.'),
  (.08,'AVA,AVD','AVA, AVD',BK,'The back-up cells switch on.','Then the back-up cells switch on by themselves, and the forward cells go dark.'),
  (.4,'DA,VA','DA, VA',BK,'The backward side holds.','The motor cells for going backward take over. For about eight seconds, the backward side holds.'),
  (7.85,'AVA,AVD','AVA, AVD',BK,'Eight seconds later.','Now we jump ahead to the end. The back-up cells are still on, but only just.'),
  (8.1,'AVB,PVC','AVB, PVC',FW,'The forward cells take over.','A tenth of a second later they have let go, and the forward cells take over at once.')],
  runs=[(1/3,8.1,10.9,'The front swings round.','But the body is still bent, so the front swings off in a new direction. That is how it turns.'),(1.,-1.,13.5,'Again, at full speed.','Here is the whole thing at full speed.')]),
 smell=dict(rec=(FD,None),E=53.2,slow=12,title='Finding food by smell',spin=4.,fill=[(11.5,'Now time moves again, twelve times slower than real life. Keep an eye on the head, where its smell cells sit.')],steps=[
  (-1.2,'','',WHITE,'Hungry, and looking for food.','This worm is hungry, and food is somewhere on its plate. It can not see it.'),
  (.2,'AWC','AWC',GOLD,'A smell cell answers.','This is A W C, a smell cell. It does not say where the food is. It reacts when the smell changes.'),
  (.8,'AVA','AVA',BK,'A back-up follows.','When it fires, a back-up becomes more likely. And here, half a second later, the back-up cells are on.')],
  runs=[(1/3,.8,3.4,'It stops and tries another way.','So the worm stops, backs up and tries another way.'),(1.,-2.,4.5,'Again, at full speed.','Here it is at full speed.')]))
SC=[]; VO=[]
if PART in ST:
    K=ST[PART]; R=Rec(*[x for x in K['rec'] if x is not None]); E=R.ev[3][0] if K['E'] is None else K['E']
    T=2.6; pts=[]; prev=None                                     # film time, seconds from the event, speed
    seg=[]                                                       # (film start, film end, from, to)
    first=K['steps'][0][0]; seg.append((0,T,first-.0,first))
    for u,cw,nm,C,cp,l in K['steps']:
        if prev is not None and u>prev:
            if u-prev<1.5: seg.append((T,T+max(.9,(u-prev)*K['slow']),prev,u)); T=seg[-1][1]
            else: seg.append((T,T+1.1,prev,u)); T+=1.1           # a jump ahead: the eight seconds pass in about one
        f,h=say(l); VO.append((T+.15,f,l)); seg.append((T,T+h+.6,u,u)); pts.append((T,T+h+.6,u,cw,nm,C,cp)); T+=h+.6; prev=u
    for o,l in K.get('fill',[]): VO.append((o,say(l)[0],l))         # a line over a slow stretch with nothing to point at
    VO.sort(key=lambda v:v[0])
    END=T; RN=[]
    for sp,a,b,cp,l in K['runs']: d=(b-a)/sp; f,h=say(l); VO.append((T+.4,f,l)); d=max(d,h+.9); seg.append((T,T+d,a,a+d*sp)); RN.append((T,T+d,sp,cp)); T+=d
if PART in('added','end'):
    R=Rec(BARE); E=150.; RN=[]; pts=[]; END=0.
    LL=dict(added=['No scripted moves: three hundred and two simulated nerve cells drive this worm.','The real wiring map was not enough by itself. So we added forty-two connections between its cells, drawn here as dashed lines.','They carry seventy-nine to ninety-five percent of the drive to the cells that choose forward or backward. And all of it runs through the cells you have been watching.'],
            end=['We compared this worm with recordings from real worm brains, and it does not match them yet. That is the next thing to work on.','The code is open, and the link is in the description.'])[PART]
    CP=dict(added=['302 simulated nerve cells.','42 connections we added, as dashed lines.','They carry 79 to 95% of that drive.'],end=['It does not match real recordings yet.','github.com/fbobe321/voyager'])[PART]
    T=.5; CT=[]
    for l,c_ in zip(LL,CP): f,h=say(l); VO.append((T,f,l)); CT.append((T-.1,T+h+.35,c_)); T+=h+.55
    T+=.8; seg=[(0,T,0,T)]
NF=int(T*FPS); T=NF/FPS; tt=np.arange(NF)/FPS; uu=np.interp(tt,np.ravel([[a,b-1e-4] for a,b,_,_ in seg]),np.ravel([[x,y] for _,_,x,y in seg])); rate=np.zeros(NF)
for a,b,x,y in seg: rate[(tt>=a)&(tt<b)]=(y-x)/(b-a)
# ---- the camera: the whole worm, then each group, then the whole worm again
H3.R=R; H3.E0=E if PART=='nose' else -99.; H3.tt=tt+10.; H3.S=E+uu; H3.rate=np.where(rate>1.01,rate,np.minimum(rate,1.)); H3.PIP=PIP=(W-48-400,H-48-262,400,262); PL=V.Plate(R,*PIP); NVP=V.Nerves(R.names); act=lambda s:np.clip((R.at(R.cells,s)-.12)/.88,0,1)
SWM=H3.SW; WH=(SWM[:,0].min()+SWM[:,0].max())/2; whole=(np.array([WH,0,0]),960.,14.)
def view(cw):
    if not cw: return whole
    X=SWM[cells(cw)]; m=(X.min(0)+X.max(0))/2; sp=float(np.linalg.norm(np.ptp(X,axis=0))); return (m,float(np.clip(150+1.25*sp,190,980)),13.) if sp<420 else (np.array([WH,0,0]),930.,15.)
KY=[(0,whole),(1.6,whole)]
for a,b,u,cw,nm,C,cp in pts: v=view(cw); KY+=[(a+.35,v),(b-.15,v)]
for a,b,sp,cp in RN: KY+=[(a+1.3,whole),(b,whole)]
if PART=='added': h_=(SWM[cells('AVA,AVB,ASH')].mean(0),330.,16.); KY=[(0,whole),(CT[1][0]+1.,whole),(CT[1][0]+3.5,h_),(CT[2][0]+1.,h_),(CT[2][0]+4.,whole),(T,whole)]
kx=np.maximum.accumulate([k[0] for k in KY]); w_=np.hanning(35); w_/=w_.sum(); sm=lambda y:np.convolve(np.pad(np.interp(tt,kx,y),17,'edge'),w_,'valid')
H3.tg=np.stack([sm([k[1][0][j] for k in KY]) for j in range(3)],1); H3.CD=np.exp(sm([math.log(k[1][1]) for k in KY])); H3.CE=sm([k[1][2] for k in KY]); H3.CA=(ST[PART]['spin'] if PART in ST else -5.)+46*np.sin(2*np.pi*tt/64-1.2)     # it swings slowly round the worm, and never ends up looking at it end on
if RN: H3.CA=np.where(tt>=RN[-1][0],-25+4*(tt-RN[-1][0]),H3.CA)
# ---- the group in question stays bright, the rest steps back
def weight(t):
    x=np.ones(302)
    for a,b,u,cw,nm,C,cp in pts:
        if cw: k=fade(t,a+.1,b,.5); y=np.full(302,.16); y[cells(cw)]=1.; x=x*(1-k)+y*k
    return x
lv0=H3.levels
def levels(n): lv,nw,A,NW=lv0(n); w=weight(tt[n]); return lv*w[H3.cell],nw*w[H3.cell],A*w,NW*w
H3.levels=levels
LN=[]
if PART=='added':                                                # the added connections, one line for each row of the table in the paper's code
    for x in json.load(open(HOME+'cell-shapes/added-connections.json')): a,b=[SWM[cells(','.join(q))].mean(0) for q in x]; LN.append((a,b,np.linalg.norm(a-b)<2))
def frame(n):
    im,cam,so=H3.world(n); t=tt[n]; s=E+uu[n]; r=rate[n]; sf_=skia.Surface(W,H); c=sf_.getCanvas(); c.drawImage(skia.Image.fromarray(np.dstack([im,np.full((H,W),255,np.uint8)]).copy(),skia.kRGBA_8888_ColorType),0,0); fi=min(1,t/.8)*min(1,(T-t)/.6)
    c.drawRect(skia.Rect(0,H-190,W,H),skia.Paint(Shader=skia.GradientShader.MakeLinear([(0,H-190),(0,H-60)],[V.col((4,8,18),0),V.col((4,8,18),.8)])))
    if PART=='added' and t>CT[1][0]:
        g=float(ease((t-CT[1][0]-.6)/3.))
        for k,(a,b,own) in enumerate(LN):
            if k>g*len(LN): break
            side=np.array([0,1,0])*(1 if k%2 else -1)*(14+3*(k%7)); up=np.array([0,0,1])*(16+4*(k%5)); q=np.linspace(0,1,24)[:,None]; P3=a*(1-q)+b*q+(side+up)*4*q*(1-q)*(1 if not own else .8)+(np.c_[np.sin(q*2*np.pi)*14,0*q,0*q] if own else 0); xy,z=cam(P3)
            if z.min()<20: continue
            p=skia.Path(); p.moveTo(*map(float,xy[0])); [p.lineTo(*map(float,v)) for v in xy[1:]]; pt=P((225,236,255),.8,2.6); pt.setPathEffect(skia.DashPathEffect.Make([13,9],float(-t*14))); c.drawPath(p,pt)
    text(c,'Simulated worm',W-48,62,26,color=LITE,a=.9*fi,align='r',w='Medium')
    if PART in ST: text(c,ST[PART]['title'],48,66,40,a=fi,w='Bold')
    x,y,w,h=PIP; bx=skia.RRect.MakeRectXY(skia.Rect(x,y,x+w,y+h),16,16); PART in ST and (c.save(), c.clipRRect(bx,True), c.drawRect(skia.Rect(x,y,x+w,y+h),P((5,10,24),.94*fi,cap=False)), PL.draw(c,s,235,nv=NVP,act=act(s),a=fi,trail=12,scale_bar=False,mark=PART=='nose' and r<.9), c.restore(), c.drawRRect(bx,P((110,150,190),.6*fi,1.6)), text(c,'the worm, same moment',x+w/2,y-12,22,color=LITE,a=.95*fi,align='c',w='Medium'))
    sl=[(a,b,x_,y_) for a,b,x_,y_ in seg if a<=t<b] or [seg[-1]]; a_,b_,x_,y_=sl[0]; v=(y_-x_)/(b_-a_); jump=v>1.5
    lab='time stands still' if v==0 else 'full speed' if abs(v-1)<.05 else 'jumping ahead' if jump else f'{round(1/v)}x slower'; text(c,lab,48,H-52,46,color=TEAL if abs(v-1)<.05 else GOLD,a=fi,w='Bold')
    if PART in ST and t<END: u=uu[n]; text(c,('at'+dict(nose=' the touch',turn=' the switch',smell=' the moment the smell cell fires')[PART]) if abs(u)<.005 else (f'{abs(u):.2f} s '+(('after' if u>=0 else 'before')+dict(nose=' the touch',turn=' the switch',smell=' the smell cell fires')[PART])),48,H-112,30,color=LITE,a=fi,w='Medium')
    for a,b,u,cw,nm,C,cp in pts:
        k=fade(t,a-.1,b+.1,.35)
        if k<=0: continue
        text(c,cp,W/2,H-58,42,a=k,align='c')
        if nm:
            q,z=cam(so[cells(cw)]); ok=[v for v,zz in zip(q,z) if zz>20 and -50<v[0]<W+50 and -50<v[1]<H+50]; m=np.mean(ok,axis=0) if ok else np.array([W/2,H/2]); lx,ly=float(np.clip(m[0]+(330 if m[0]<W/2 else -330),330,W-330)),float(np.clip(m[1]-300,190,430))
            for v in ok: c.drawLine(float(v[0]),float(v[1]),lx,ly+16,P(C,.45*k,1.6)); c.drawCircle(float(v[0]),float(v[1]),13,P(C,.85*k,2))
            text(c,nm,lx,ly,56,color=C,a=k,align='c',w='Bold')
    for a,b,sp,cp in RN: text(c,cp,W/2,H-58,42,a=fade(t,a+.2,b-.1,.3),align='c')
    if PART not in ST:
        for a,b,cp in CT: text(c,cp,W/2,H-58,42,color=TEAL if 'github' in cp else WHITE,a=fade(t,a,b if cp!=CP[-1] or PART=='added' else 99,.3),align='c',w='Bold' if 'github' in cp else 'SemiBold')
    text(c,'Cell shapes: OpenWorm. Light runs along each cell for display.',48,H-20,18,color=(150,170,195),a=.75*fi,w='Medium')
    if fi<1: c.drawRect(skia.Rect(0,0,W,H),P((3,6,14),1-max(0,fi),cap=False))
    return sf_.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
def part(z):
    k,a,b=z; f=f'{OUT}.{k}.mp4'; p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','medium','-crf','17','-pix_fmt','yuv420p','-threads','1',f],stdin=subprocess.PIPE)
    for n in range(a,b): p.stdin.write(frame(n).tobytes())
    p.stdin.close(); p.wait(); return f
json.dump(dict(len=T,vo=[(o,os.path.basename(f),l) for o,f,l in VO],hits=[a for a,*_ in pts[1:]]),open(OUT+'.json','w'))
if __name__=='__main__':
    if ARGS: print(PART,round(T,1),[round(p[0],1) for p in pts],[round(r[0],1) for r in RN]); [skia.Image.fromarray(frame(int(float(s)*FPS)),skia.kRGBA_8888_ColorType).save(f'{OUT}_{s}.png') for s in ([str(round((p[0]+p[1])/2,1)) for p in pts]+[str(round((p[0]+p[1])/2,1)) for p in RN] if ARGS[1]=='auto' else ARGS[1].split(','))]
    else:
        KN=max(8,NF//60); e=np.linspace(0,NF,KN+1).astype(int)
        with Pool(4) as p: fs=p.map(part,[(k,e[k],e[k+1]) for k in range(KN)],chunksize=1)
        open(OUT+'.txt','w').write(''.join(f"file '{os.path.abspath(f)}'\n" for f in fs)); subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-f','concat','-safe','0','-i',OUT+'.txt','-c','copy',OUT],check=True); [os.remove(f) for f in fs+[OUT+'.txt']]
