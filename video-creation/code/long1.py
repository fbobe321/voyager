"""Video 1, one worm and 17 abilities (1920x1080, 30 fps), one file per part. usage: python3 long1.py PART OUT [stills auto|1,2]"""
import sys,os,subprocess,hashlib; os.environ['WV']='1920x1080'
from multiprocessing import Pool
from wormviz import *
import soundfile as sf
PART,OUT=sys.argv[1],sys.argv[2]; FPS=30; r_=HOME+'recordings/v16_'; BARE=[r_+'bare_plate_part1of2.npz',r_+'bare_plate_part2of2.npz']
vf=lambda l:HOME+'work/voice/'+hashlib.md5(('L.95'+l).encode()).hexdigest()[:12]+'.wav'; KK=[]; os.makedirs(HOME+'work/voice',exist_ok=True)
def say(l):                              # makes the line if it is new, and gives its length in seconds
    if not os.path.exists(vf(l)):
        if not KK:
            from kokoro_onnx import Kokoro
            KK.append(Kokoro(HOME+'voice-model/kokoro-v1.0.onnx',HOME+'voice-model/voices-v1.0.bin'))
        a_,sr=KK[0].create(l,voice='af_heart',speed=.95,lang='en-us'); sf.write(vf(l),a_,sr)
    return sf.info(vf(l)).duration
SUB=(170,190,214); LITE=(200,210,226)
act_=lambda R,s:np.clip((R.at(R.cells,s)-.12)/.88,0,1)
NUM=dict(slow=(10,'Slowing'),eat=(11,'Eating'),search=(12,'Search after food'),speed=(1,'Speed'),straight=(2,'Straight course'),backup=(3,'Back-up'),turn=(4,'Turn'),nose=(5,'Nose touch'),tap=(6,'Tap'),repel=(7,'Harmful chemical'),light=(8,'Light'),food=(9,'Food by smell'),poop=(13,'Defecation'),salt=(14,'Salt'),warm=(15,'Temperature'),co2=(16,'Carbon dioxide'),scent=(17,'Scent of other worms'))
def head(c,a=1.,note='real speed'):
    if PART in NUM: n,l=NUM[PART]; m=text(c,l,48,66,40,a=a,w='Bold'); text(c,f'{n} of 17',48,106,26,color=SUB,a=a,w='Medium')
    text(c,'Simulated worm'+(', '+note if note else ''),W-48,62,26,color=LITE,a=.9*a,align='r',w='Medium')
def cap(c,s,a,y=1030,size=46):
    if a>0: text(c,s,W/2,y,size,a=a,align='c')
def panel(c,x,y,w,h,a): c.drawRoundRect(skia.Rect(x,y,x+w,y+h),18,18,P((8,16,34),.72*a)); c.drawRoundRect(skia.Rect(x,y,x+w,y+h),18,18,P((90,120,160),.25*a,1.2))
def shade(c,y0,y1,a=.94): c.drawRect(skia.Rect(0,y0,W,H),skia.Paint(Shader=skia.GradientShader.MakeLinear([(0,y0),(0,y1)],[col((5,9,20),0),col((5,9,20),a)])))
def cred(c,a): text(c,'All 302 nerve cells. Gold = active now',48,968,24,color=LITE,a=.9*a,w='Medium'); text(c,'Cell shapes: OpenWorm. Layout for display.',W-48,968,20,color=SUB,a=.8*a,align='r',w='Medium')
def trace(c,R,rows,s,S0,span,a,x=1430,y=140,w=440,mark=None,ml=''):
    """recorded activity of named cells from S0 on"""
    h=64+len(rows)*92; panel(c,x,y,w,h,a); text(c,'Recorded activity',x+22,y+40,24,a=a); i=(R.t>=S0)&(R.t<=max(s,S0+.03)); x0,ww=x+118,w-146
    for k,(l,cc,C) in enumerate(rows):
        b=y+64+k*92+72; text(c,l,x0-14,b-16,25,a=a,align='r'); c.drawLine(x0,b,x0+ww,b,P(GRAY,.4*a,1)); v=np.convolve(np.pad(R.cells[i][:,cc].mean(1),4,'edge'),np.ones(9)/9,'valid'); X=x0+(R.t[i]-S0)/span*ww
        if len(v)>2: p=skia.Path(); p.moveTo(x0,b); [p.lineTo(float(X[m]),float(b-v[m]*60)) for m in range(len(v))]; p.lineTo(float(X[-1]),b); p.close(); c.drawPath(p,P(C,.6*a))
    if mark is not None and s>=mark: X=x0+(mark-S0)/span*ww; c.drawLine(X,y+58,X,y+h-14,P(WHITE,.6*a,2)); text(c,ml,X+8,y+h-2-8,20,a=.9*a,w='Medium')
def real(R,S0,caps,rows,sc=560,trail=20,note='real speed',extra=None,mark=None,ml='',span=None,sp=1.,under=None):
    """the worm above, all its cells below, named cells beside it: one unbroken stretch"""
    def f(c,t,d):
        s=S0+t*sp; A=act_(R,s); a=fade(t,-1,d+9,.4) if t>.5 else float(ease(t/.4)); a*=float(ease((d-t)/.35)); cam=R.at(R.cam,s); bg(c,cam,t); (under and under(c,cam,sc,W/2-190,H/2-170,a)); Plate(R).draw(c,s,sc,off=(-190,-170),nv=NV,act=A,a=a,scale_bar=False,mark=False,trail=trail)
        if extra: extra(c,s,t,d,a,cam,sc)
        shade(c,640,740); NV.draw(c,A,.25*math.sin(t*.25),W/2,840,2.1,a=a); cred(c,a); head(c,a,note); c.drawLine(60,600,60+sc*.5,600,P(WHITE,.8*a,3)); text(c,'0.5 mm',60+sc*.25,586,22,a=.85*a,align='c',w='Medium')
        if rows: trace(c,R,rows,s,S0,(span or d)*sp,a,mark=mark,ml=ml)
        for l,x,y in caps: cap(c,l,a*((1-fade(t,y,99,.25)) if x==0 else fade(t,x,y,.25)))
    return f
def walk(R,E,FF,steps,go,rows,ml,after=3.4,tail_=3.,extra=None,lead=.12):
    """the slow-motion walkthrough: stop the moment, move in on one group of cells, say what they do, let time run a little, stop again.
    E: time of the event; steps: (seconds from E, cells to look at, name on screen, caption, voice line); go: (caption, voice line) for the run at the end. Returns (picture, length, voice lines)."""
    pts=[]; T=.35; L=[]; s0=steps[0][0]; prev=s0
    for u,cs,nm,cp,l in steps:
        T+=(u-prev)*FF if u>prev else 0; T=T+.25 if u>prev else T; h=say(l)+.55; pts.append((T,T+h,u)); L.append((T+.1,l)); T+=h; prev=u
    END=T; L.append((END+.4,go[1])); tot=END+max(after*tail_,say(go[1])+1.); GR=[[i for i,n in enumerate(R.names) if any(n==w or (n[:len(w)]==w and n[len(w):] in('L','R','V','D','DL','DR','VL','VR')) or (w in('DA','VA','DB','VB') and n[:2]==w and n[2:].isdigit()) for w in x.split(','))] for _,x,_,_,_ in steps]; uL=steps[-1][0]
    def when(t):                         # film time to seconds from the event, and whether time stands still
        if t<=pts[0][1]: return s0,True
        for k in range(1,len(pts)):
            a,b,u=pts[k]; q=pts[k-1]
            if t<a: return q[2]+(u-q[2])*(t-q[1])/(a-q[1]),False
            if t<=b: return u,True
        return uL+(t-END)/tail_,False
    ys=[Z['soma'][[list(Z['names']).index(R.names[i]) for i in g]][:,1] for g in GR]; FO=[(float((y.min()+y.max())/2),float(np.clip(1100/max(60,np.ptp(y)+110),1.38,7.2))) for y in ys]
    def f(c,t,d):
        u,still=when(t); s=E+u; A=act_(R,s); a=fade(t,0,d,.35); cam=R.at(R.cam,s); bg(c,cam,t+20); out=float(ease((t-END-.3)/1.4)); k=max([0]+[i for i in range(len(pts)) if t>=pts[i][0]-.25]); w=float(ease((t-(pts[k][0]-.25))/1.)); fo,sc=FO[k]
        if k: fo=FO[k-1][0]*(1-w)+fo*w; sc=math.exp(math.log(FO[k-1][1])*(1-w)+math.log(sc)*w)
        else: q=float(ease(t/1.1)); fo,sc=fo*q,2.1+(sc-2.1)*q
        fo*=1-out; sc=math.exp(math.log(sc)*(1-out)+math.log(2.1)*out)
        if out>0: Plate(R).draw(c,s,600,off=(-190,-160),nv=NV,act=A,a=a*out,scale_bar=False,mark=False,trail=6); (extra and extra(c,s,cam,600,a*out)); shade(c,640,740,.94*out)
        ro=.22*math.sin(t*.22); foc=[i for i in range(len(steps)) if i<=k]; hi=None if out>.5 else set(np.concatenate([GR[i] for i in foc]).tolist()); lift=1-out; S=NV._paths(ro)[2]*sc+np.array([-fo*sc,0.]); yy=float(np.mean([S[i][1] for i in GR[k]])); yp=float(np.mean([S[i][1] for i in GR[k-1]])) if k else yy; yy=yp*(1-w)+yy*w if k else yy
        c.save(); c.clipRect(skia.Rect(0,120,1400 if lift>.02 else W,985)); S=NV.draw(c,A,ro,W/2-255*lift,840-(270+yy)*lift,sc,a=a,focus=fo,hi=hi)
        for i in foc:
            if not steps[i][2]: continue
            on=i==k; b=a*lift*(float(ease((t-pts[i][0]+.1)/.35))); b*=1. if on else max(0,1-(t-pts[i+1][0]+.3)/.4); C=ORANGE if steps[i][2][:2] in('AV','DA','VA') and 'AVB' not in steps[i][2] else TEAL if 'AVB' in steps[i][2] else GOLD
            if b<=0: continue
            q=[S[j] for j in GR[i]]; mx=float(np.mean([v[0] for v in q])); lx=min(1180.,max(260.,mx+(150 if mx<700 else -150)))
            for v in q:
                if 0<v[0]<1400: c.drawLine(lx,232,float(v[0]),float(v[1]),P(C,.32*b,1.6)); c.drawCircle(float(v[0]),float(v[1]),max(9,2.6*sc),P(C,.85*b,2.4))
            text(c,steps[i][2],lx,212,44,color=C,a=b,align='c',w='Bold')
        c.restore(); trace(c,R,rows,s,E+s0-.35,uL-s0+.35+(tot-END)/tail_,a,mark=E,ml=ml); y=236+len(rows)*92
        if t<END and a>0:                # the clock: frozen, or how much slower
            panel(c,1430,y,440,150,a); text(c,f'{abs(u):.2f} s '+('after' if u>=0 else 'before'),1452,y+66,52,color=WHITE,a=a,w='Bold',disp=True); text(c,'time stands still' if still else f'{FF} times slower',1452,y+116,30,color=GOLD,a=a,w='Medium')
        head(c,a,None if t<END else f'{tail_:.0f} times slower'); cred(c,a) if out>.9 else None
        for i,(p0,p1,_) in enumerate(pts): cap(c,steps[i][3],a*fade(t,p0-.1,p1+.1,.2))
        cap(c,go[0],fade(t,END+.4,d,.25))
    return f,tot,L
def rate(R,s0,big,lines):
    """the honest number, over the crawling worm"""
    def f(c,t,d):
        a=fade(t,0,d,.4); s=s0+t; bg(c,R.at(R.cam,s),t); Plate(R).draw(c,s,430,off=(-480,0),nv=NV,act=act_(R,s),a=a,scale_bar=False,mark=False,grid=False,trail=4); head(c,a); text(c,big,1330,520,130,color=GOLD,a=a,align='c',w='Bold',disp=True)
        for k,l in enumerate(lines): text(c,l,1330,600+k*52,38,a=a*fade(t,.4,99,.4),align='c',w='Medium')
    return f
BK='AVA,AVD,AVE'; FW='AVB,PVC'
TK=dict(nose=dict(k=3,f=12,fc='IL1,FLP,ASH',row=('IL1','IL1'),c0='Something touches its nose.',pct='55%',of='of nose touches',ml='touch',g='touches',v0='Something touches its nose, and it backs away.',
  st=[(0.,FW,'AVB, PVC','The forward cells are on.','Let us stop time right at the touch, and look inside. These are the forward cells, A V B and P V C. They are on, because the worm is crawling ahead.'),
      (.19,'IL1','IL1','First, touch cells at the nose.','A fifth of a second later, the first touch cells answer. They are called I L 1, and their endings reach the very tip of the nose.'),
      (.26,BK,'AVA, AVD, AVE','Then the back-up cells.','Next come the back-up cells, A V A, A V D and A V E. They go from quiet to full strength almost at once.'),
      (.29,FW,'AVB, PVC','The forward cells go dark.','And at that same moment the forward cells go dark. The two groups hold each other down, so the worm can not try to go both ways at once.'),
      (.33,'ASH,FLP','ASH, FLP','More touch cells join in.','Two more kinds of touch cells join in, A S H and F L P.'),
      (.45,'DA,VA','DA, VA: motor cells','The motor cells for going backward.','The signal ends in the motor cells along the body. D A and V A are the ones for going backward, and now they take their turns.')],
  go=('And it backs away.','Now let it run. The wave along its body turns around, and it moves tail first.'),
  v2='We touched it nine times. Eight times it backed away. Once it was already backing up.',v3='Across twenty test runs, just over half of nose touches ended in a full back-up. This is one of the two abilities we are still working on.'),
 tap=dict(k=8,f=40,fc='ALM',row=('ALM','ALM'),c0='We tap the whole plate.',pct='78%',of='of taps',ml='tap',g='taps',v0='Now we tap the whole plate, so the worm feels it all over.',
  st=[(-.05,FW,'AVB, PVC','Just before the tap.','Just before the tap, the forward cells are on.'),
      (.01,'ALM','ALM','A touch cell reacts first.','The tap lands. A L M is a long touch cell that runs along the front half of the body, and it answers first.'),
      (.07,BK,'AVA, AVD, AVE','The back-up cells, .07 s later.','Less than a tenth of a second later, the back-up cells are at full strength.'),
      (.10,'AVB','AVB','And the forward cells go dark.','A V B, the main forward cell, has already gone dark. This is the fastest of its answers.')],
  go=('And it backs away.','And it backs away.'),v2='Nine taps, eight back-ups. The first came while it was already backing up.',v3='Across twenty test runs, it backed up after seventy-eight percent of taps.'),
 repel=dict(k=5,f=12,fc='ADL,ASH',row=('ADL','ADL'),c0='A harmful drop lands at its nose.',pct='72%',of='of harmful drops',ml='drop',g='drops',v0='A drop of something harmful lands at its nose.',
  st=[(.05,FW,'AVB, PVC','The forward cells are on.','The drop has just landed. The forward cells are still on.'),
      (.20,'ADL','ADL','A chemical-sensing cell reacts first.','A D L is a cell that senses chemicals. It is the first to notice.'),
      (.28,'ASH','ASH','Then ASH, the danger cell.','Right behind it comes A S H. You saw it with the nose touch. It answers to more than one kind of danger.'),
      (.32,BK,'AVA, AVD, AVE','The back-up cells are on too.','By now the back-up cells are on too. It is the same place where the nose touch ended up.')],
  go=('And it backs away.','So a chemical and a touch start in different cells, and end in the same move.'),v2='Nine drops, side by side.',v3='Across twenty test runs, it backed away from seventy-two percent of them.'),
 light=dict(k=3,f=12,fc='ASK,ASJ,ASH',row=('ASK','ASK'),c0='Harsh light hits its head.',pct='72%',of='of flashes',ml='light',g='flashes',v0='Harsh light hits its head. This worm has no eyes, but it still knows.',
  st=[(0.,FW,'AVB, PVC','The forward cells are on.','The light comes on while the forward cells are busy.'),
      (.18,'ASK','ASK','Light-sensing cells react first.','A S K is one of the cells that sense light, and it is first.'),
      (.31,'ASH,ASJ','ASH, ASJ','Two more cells join.','A S J and A S H follow a tenth of a second behind.'),
      (.36,BK,'AVA, AVD, AVE','The same back-up cells.','And once again the back-up cells take over.')],
  go=('And it backs away.','Three different dangers, and one way out.'),v2='Nine flashes, side by side.',v3='It backed away from seventy-two percent of flashes, across twenty test runs.'))
if PART in TK:
    K=TK[PART]; R=Rec(r_+PART+'.npz','nose' if PART=='nose' else None); NV=Nerves(R.names); E=[e[0] for e in R.ev]; XY=[e[1:] for e in R.ev]; E0=E[K['k']]; G=R.group; FF=K['f']; CMD=G(BK); FC=G(K['fc'])
    def dist(e): i=R.t.searchsorted(e); d=np.cumsum(R.v[i:i+160])*.025; return max(0,-d.min()),R.v[i-40:i].mean()
    D=[dist(e) for e in E]; ONS=float(R.t[int(np.flatnonzero((R.t>=E0-.03)&(R.cells[:,CMD[:2]].mean(1)>.5))[0])]-E0)
    def stim(c,x,y,u,sc,a=1.):
        if PART=='tap':
            for z in(0,.12,.24):
                if u>z: q=u-z; c.drawCircle(x,y,sc*.1+q*sc*1.45,P(WHITE,.65*a*max(0,1-q/.9),max(1.5,sc*.008)))
        elif PART=='light' and 0<=u<1.25: b=a*fade(u,0,1.25,.15); c.drawCircle(x,y,sc*.42,P((190,170,255),.34*b,blur=sc*.12)); c.drawCircle(x,y,sc*.16,P((225,215,255),.5*b,blur=sc*.07))
        elif PART=='repel' and 0<=u<1.6: b=a*fade(u,0,1.6,.2); c.drawCircle(x,y,sc*(.10+.10*min(1,u)),P((255,90,120),.55*b,blur=sc*.03)); c.drawCircle(x,y,sc*.07,P((255,120,140),.8*b))
        elif PART=='nose' and -.15<u<1.3:
            for z in(0,.18):
                if u>z: q=u-z; c.drawCircle(x,y,6+q*sc*.24,P(WHITE,.8*a*max(0,1-q/1.1),max(1.5,sc*.006)))
            if u<.6: q=float(ease((u+.15)/.15)); c.drawLine(x+(1-q)*sc*.1,y-(1-q)*sc*.1,x+sc*.32,y-sc*.32,P(WHITE,.85*a*min(1,(.6-u)/.15),max(1.5,sc*.006)))
    def pos(k,cam,sc,ox,oy): p=np.array(XY[k]) if PART!='tap' else R.at(R.c,E[k]); return ox+(p[0]-cam[0])*sc,oy-(p[1]-cam[1])*sc
    ex=lambda c,s,t,d,a,cam,sc:stim(c,*pos(K['k'],cam,sc,W/2-190,H/2-170),s-E0,sc,a)
    ROWS=[(K['row'][0],G(K['row'][1]),GOLD),('AVA',G('AVA'),ORANGE),('AVB',G('AVB'),TEAL)]
    def nine(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+40); u=-1+(t%6.2)
        for k,e in enumerate(E):
            x=60+(k%3)*605; y=130+(k//3)*272; panel(c,x,y,590,258,a); s=e+u; dd,pre=D[k]; odd=pre<.05 and PART in('nose','tap'); cam=R.at(R.cam,e+1.2); Plate(R,x+1,y+1,588,256).draw(c,s,218,nv=NV,act=act_(R,s),a=a*(.5 if odd else 1),trail=4,scale_bar=False,mark=False,cam=cam)
            c.save(); c.clipRect(skia.Rect(x,y,x+590,y+258)); stim(c,*pos(k,cam,218,x+295,y+129),u,218,a); c.restore(); text(c,str(k+1),x+22,y+42,30,a=a); r=float(ease((u-1.4)/.6))*a if t<5.2 else a; text(c,'was backing up' if odd else f'{dd:.1f} mm back',x+568,y+236,25,color=LITE if odd or dd<.1 else ORANGE,a=r,align='r')
        head(c,a); n=sum(1 for q,p in D if p>=.05 and q>.1); cap(c,f"{len(E)} {K['g']}, {n} back-ups." if PART in('nose','tap') else f"All {len(E)} {K['g']}, side by side.",a,y=1015)
    ex2=lambda c,s,cam,sc,a:stim(c,*pos(K['k'],cam,sc,W/2-190,H/2-160),s-E0,sc,a)
    SC=[(real(R,E0-2.4,[(K['c0'],0,3.9),('It backs away.',4.2,99)],ROWS,sc=600,extra=ex,mark=E0,ml=K['ml']),8.5,[(.4,K['v0'])]),walk(R,E0,FF,K['st'],K['go'],ROWS,K['ml'],extra=ex2),(nine,5.6,[(.3,K['v2'])]),(rate(R,E0+6,K['pct'],[K['of'],'end in a full back-up'+(', over 20 test runs')]),4.2,[(.3,K['v3'])])]
    HITS=[(0,2.4)]
if PART in('speed','straight','backup','turn','poop'):
    R=Rec(BARE); NV=Nerves(R.names); G=R.group; SM=np.convolve(R.v,np.ones(20)/20,'same'); FB=[('AVB',G('AVB'),TEAL),('AVA',G('AVA'),ORANGE)]
    def path(a0,a1,capt,q=None):
        def f(c,t,d):
            a=fade(t,0,d,.4); bg(c,(0,0),t+9); head(c,a,f'{a1-a0:.0f} seconds of its path' if a1-a0<100 else f'{(a1-a0)/60:.0f} minutes of its path'); i,j=R.t.searchsorted([a0,a1]); p=R.c[i:j:3]; sm=SM[i:j:3]; o=(p.min(0)+p.max(0))/2; pt=np.ptp(p,axis=0); z=min(1500/pt[0],720/pt[1]); X=np.stack([W/2+(p[:,0]-o[0])*z,540-(p[:,1]-o[1])*z],1); n=max(2,int(len(X)*float(ease(t/(d*.62)))))
            for k in range(1,n): c.drawLine(*map(float,X[k-1]),*map(float,X[k]),P(ORANGE if sm[k]<-.03 else TEAL,a,6))
            c.drawCircle(*map(float,X[0]),12,P(WHITE,a)); text(c,'start',float(X[0][0])+24,float(X[0][1])+10,30,a=a); c.drawCircle(*map(float,X[n-1]),9,P(GOLD,a)); text(c,'forward',W-200,980,30,color=TEAL,a=a,align='r',w='Bold'); text(c,'backward',W-48,980,30,color=ORANGE,a=a,align='r',w='Bold'); cap(c,capt,a)
        return f
if PART=='speed':
    def ex(c,s,t,d,a,cam,sc):
        for k in range(int(cam[0])-3,int(cam[0])+5): x=W/2-190+(k-cam[0])*sc; c.drawLine(x,120,x,650,P(TEAL,.16*a,2))
        for k in range(int(cam[1])-3,int(cam[1])+4):
            y=H/2-170-(k-cam[1])*sc
            if 120<y<650: c.drawLine(0,y,W,y,P(TEAL,.16*a,2))
        i,j=R.t.searchsorted([146.6,s]); m=np.linalg.norm(np.diff(R.cam[i:j+1:8],axis=0),axis=1).sum() if j>i+8 else 0; text(c,f'{m:.1f} mm',1650,480,96,color=GOLD,a=a,align='c',w='Bold',disp=True); text(c,f'in {t:.1f} seconds',1650,530,30,a=a,align='c',w='Medium')
    def bars(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+9); head(c,a,None); cap(c,'About twice as fast as a real worm.',a); u=float(ease((t-.4)/1.3))
        for y,l,v,C in((330,'This simulated worm, in millimeters a second',.37,GOLD),(600,'A real worm, about',.185,TEAL)): text(c,l,300,y,40,a=a); c.drawRoundRect(skia.Rect(300,y+34,300+2900*v*u,y+124),22,22,P(C,.9*a)); text(c,f'{v:.2f}' if v==.37 else 'half that',330+2900*v*u,y+98,58,color=C,a=a*u,w='Bold')
    SC=[(real(R,146.6,[('Each square is 1 millimeter.',0,4.6),('This is real speed.',4.9,99)],[FB[0]],sc=480,extra=ex),9.,[(.4,'First, moving. It crawls forward in one long wave, from head to tail. Each square is one millimeter.'),(6.2,'The forward cells, A V B and P V C, stay on. The motor cells along its body switch on one after another, head to tail, and that makes the wave.')]),(bars,5.5,[(.2,'On average that is about a third of a millimeter a second, about twice as fast as a real worm.')])]
if PART=='straight':
    cr=np.load(r_+'bare_plate_crowd.npz'); MM=cr['all_mid']*float(cr['all_mid_scale'])+float(cr['all_mid_offset'])
    def star(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+9); head(c,a,'24 worms, 30 seconds'); u=float(ease(t/3.2)); z=34.
        for w in range(24):
            p=MM[1200:1200+int(300*u)+2:3,w]-MM[1200,w]; h=skia.Path(); h.moveTo(W/2,540); [h.lineTo(float(W/2+x*z),float(540-y*z)) for x,y in p]; c.drawPath(h,P(TEAL,.8*a,3.4)); c.drawCircle(float(W/2+p[-1][0]*z),float(540-p[-1][1]*z),6,P(WHITE,a))
        c.drawCircle(W/2,540,11,P(WHITE,a)); c.drawLine(80,960,80+5*z,960,P(WHITE,.8*a,4)); text(c,'5 mm',80+2.5*z,944,26,a=a,align='c',w='Medium'); cap(c,'24 worms, every path drawn from one point.',a)
    SC=[(real(R,155.,[('All that swinging still gets it somewhere.',0,99)],FB,sc=480),8.,[(.4,'Its body swings from side to side. On each bend, the motor cells of one side pull while the other side lets go. And all that swinging still gets it somewhere.')]),(star,5.,[(.2,'Here are twenty-four worms over thirty seconds, every path drawn from one point. They crawl about four millimeters to end up one from the start, in the range we set from recordings of real worms.')])]
if PART=='backup':
    SC=[(real(R,288.7,[('Nothing touched it.',0,4.6),('It backs up on its own.',5.1,99)],FB,sc=560),11.5,[(.4,'Nothing touches it here.'),(5.0,'It stops, and backs up on its own.')]),
     walk(R,292.95,12,[(-.45,FW,'AVB, PVC','The forward cells are on.','Let us go back to the moment before. It is crawling ahead, and the forward cells are on.'),(.05,'AVA,AVD','AVA, AVD','The back-up cells switch on.','Then, with no touch at all, the back-up cells switch on.'),(.10,FW,'AVB, PVC','The forward cells go dark.','And the forward cells go dark. The two groups hold each other down, so only one side can win at a time.'),(.35,'DA,VA','DA, VA: motor cells','The motor cells for going backward.','The signal ends in the motor cells along the body. D A and V A are the ones for going backward, and now they take their turns.')],('The wave runs the other way.','The wave along its body turns around, and now it runs from tail to head.'),FB,'back-up'),
     (path(180,300,'Two minutes from above. Orange is backward.'),5.5,[(.3,'It does this about three times a minute, in all twenty test runs.')])]
if PART=='turn':
    SC=[(real(R,117.6,[('It stops and backs up.',5.,9.8),('Then it turns around.',12.8,15.8),('And heads back.',16.1,99)],FB,sc=430),19.4,[(5.1,'A back-up often ends in a turn.'),(12.6,'Watch the head curl. That is the turn,'),(16.,'and it heads back the way it came.')]),
     walk(R,130.15,12,[(-.12,'AVA,AVD','AVA, AVD','The end of the back-up.','Here is the end of that back-up. The back-up cells are still on.'),(.12,FW,'AVB, PVC','The forward cells take over.','Now they let go, and the forward cells take over, in about a tenth of a second.')],('The head swings round.','The body is still bent from the back-up, so when the front pushes ahead again, it swings into a new direction.'),FB,'switch',after=4.4),
     (path(116.6,136.6,'Its path from above.'),4.5,[(.3,'Turning met our mark in seventeen of twenty test runs.')])]
if PART=='poop':
    ON=[.05,44.65,91.65,138.65,185.68,232.68,279.7,326.7]
    def tl(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+9); head(c,a,'six minutes of the DVB cell'); u=float(ease(t/(d*.6))); x0,w=160,1600
        for k in range(3):
            y=360+k*230; c.drawLine(x0,y,x0+w,y,P(GRAY,.5*a,2)); text(c,f'minutes {2*k} to {2*k+2}',x0,y+44,26,color=LITE,a=a,w='Medium')
            for o in ON:
                if 120*k<=o<120*(k+1) and o<360*u+1: x=x0+(o-120*k)/120*w; c.drawLine(x,y,x,y-120,P(GOLD,a,9)); c.drawCircle(x,y-120,14,P(GOLD,a)); c.drawCircle(x,y-120,34,P(GOLD,.35*a,blur=14))
        cap(c,'Every 47 seconds.',a)
    SC=[(real(R,135.6,[('Even a simulated worm has to go.',0,2.8),('This is the moment.',3.,99)],[('DVB',[R.ix['DVB']],GOLD),('AVL',[R.ix['AVL']],GOLD)],sc=560),7.,[(.4,'Even a simulated worm has to go.'),(3.1,'This is the moment. The cell that lights up is D V B. Its partner A V L comes along more slowly, and the rear of the body squeezes.')]),(tl,7.,[(.3,'It goes every forty-seven seconds. A real worm keeps that beat in its gut. Ours has no gut yet, so code keeps the time.')])]
SN=dict(food=('food_hungry_','food',['48 hungry worms, each alone on its own plate.','Gold = on food.','The same worms, all smells taken away.'],['Now, food. Here are forty-eight hungry worms, each alone on its own plate. They follow the smell, and gold means they are on food.','These are the same worms with all smells taken away. With smell, they spent twenty-three percent of the last five minutes on food. Without it, eleven.'],''),
 salt=('salt_warmth_','salt',['48 worms, each plate with a salty spot.','Gold = saltier.','The same worms, salt sense switched off.'],['For the last four abilities, one worm is not enough, so here are forty-eight, each on its own plate. They climb toward salt.','With that sense switched off, the same worms do not climb.'],'Average salt at the nose'),
 warm=('salt_warmth_','temperature',['48 worms, each plate warmer on one side.','Blue = cooler, orange = warmer.','The same worms, temperature sense switched off.'],['Each of these plates is warmer on one side, and the worms drift toward the cooler side.','The effect is small, about a quarter of a degree, but it held in all twenty test runs.'],'Average temperature at the nose, in °C'),
 co2=('co2_','CO2',['48 worms, each plate with a CO2 source.','Orange = more gas.','The same worms, CO2 sense switched off.'],['This time each plate has a source of carbon dioxide, and they move away from it.','Without that sense, they stay in the gas much longer.'],'Average CO2 at the nose'),
 scent=('scent_','scent',['48 worms, each plate smells of other worms.','Orange = stronger scent.','The same worms, that sense switched off.'],['And last, these plates smell of other worms. They leave the scent behind.','Without that sense, they stay near it longer.'],'Average scent at the nose'))
if PART in SN:
    fn,lv,CP,VV,YL=SN[PART]; dd=[np.load(r_+fn+k+'crowd.npz') for k in('','compare_')]; M=[x['all_mid']*float(x['all_mid_scale'])+float(x['all_mid_offset']) for x in dd]; q_=[str(x) for x in dd[0]['level_names']].index(lv); LV=[x['nose_levels'].astype(float)[...,q_] for x in dd]; SH=[(v[300:]>.22).mean() for v in LV]
    BLUE=(110,170,255); hi_=np.percentile(LV[0],99) if PART=='salt' else np.percentile(LV[1],90); B0=TEAL if PART!='warm' else (150,160,180)
    def lev(v):
        if PART=='food': return (GOLD,1.) if v>.22 else (TEAL,0.)
        if PART=='warm': z=np.clip((v-20)/.8,-1,1); return (ORANGE if z>0 else BLUE,abs(float(z)))
        return (GOLD if PART=='salt' else ORANGE,float(np.clip(v/hi_,0,1)**.6))
    PRE=[[[lev(LV[g][k,w]) for k in range(600)] for w in range(48)] for g in(0,1)]; mix=lambda C,z,B:tuple(b*(1-z)+k*z for b,k in zip(B,C))
    def grid(c,g,s,x0,y0,cw,n,a,lw):
        i=max(1,int(s*10)); m=M[g][:i:20]; k1=min(599,int(s))
        for w in range(48):
            x,y=x0+(w%n)*cw,y0+(w//n)*cw; c.drawRoundRect(skia.Rect(x+3,y+3,x+cw-3,y+cw-3),8,8,P((14,28,54),.8*a)); q=np.stack([x+3+np.clip(m[:,w,0]/50,0,1)*(cw-6),y+3+(1-np.clip(m[:,w,1]/50,0,1))*(cw-6)],1); pp={}
            for k in range(1,len(q)): C,z=PRE[g][w][min(599,2*k)]; p=pp.setdefault((C,round(z*5)),skia.Path()); p.moveTo(*map(float,q[k-1])); p.lineTo(*map(float,q[k]))
            for (C,z),p in sorted(pp.items(),key=lambda v:v[0][1]): c.drawPath(p,P(mix(C,z/5,B0),(.6+.4*z/5)*a,lw*(1+1.2*z/5)))
            C,z=PRE[g][w][k1]; c.drawCircle(*map(float,q[-1]),lw*(2.2+1.2*z),P(mix(C,z,WHITE),a))
            if z>.5: c.drawCircle(*map(float,q[-1]),lw*7,P(C,.45*z*a,blur=lw*3))
    def g1(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t); s=min(600,max(1,(t-.5)*600/(d-1.6))); grid(c,0,s,168,130,132,12,a,2.); grid_y=130+4*132; head(c,a,f'about {600/(d-1.6):.0f} times faster'); text(c,f'{int(s)//60}:{int(s)%60:02d} of 10:00',W/2,740,44,color=TEAL,a=a,align='c',w='Bold'); text(c,CP[1],W/2,810,38,a=a,align='c',w='Medium')
        c.drawRoundRect(skia.Rect(560,770-14,1360,770-8),3,3,P(GRAY,.35*a)); c.drawRoundRect(skia.Rect(560,770-14,560+800*s/600,770-8),3,3,P(TEAL,.9*a)); cap(c,CP[0],a)
    def g2(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+14); s=min(600,60+t*600/4.6); head(c,a,'about 130 times faster')
        for g,x in((0,72),(1,1000)): grid(c,g,s,x,190,106,8,a,1.7); text(c,('with smell','no smells')[g] if PART=='food' else ('sense on','sense off')[g],x+424,170,34,a=a,align='c',w='Bold')
        if PART=='food':
            for g,x in((0,72),(1,1000)): text(c,f'{100*SH[g]:.0f}% of the last 5 minutes on food',x+424,905,42,color=GOLD if g==0 else LITE,a=a*float(ease((t-3.2)/.8)),align='c',w='Bold')
        else:
            x0,y0,w,h=420,870,1080,92; Y=[np.convolve(np.pad(v.mean(1),20,'edge'),np.ones(41)/41,'valid') for v in LV]; lo=0 if PART!='warm' else 19.8; up=max(y.max() for y in Y)*1.04 if PART!='warm' else 20.3; k=max(2,int(s)); text(c,YL,x0,y0-14,26,a=a,w='Medium'); c.drawLine(x0,y0+h,x0+w,y0+h,P(GRAY,.6*a,2))
            if PART=='warm': [text(c,f'{v:.1f}',x0-14,y0+h-(v-lo)/(up-lo)*h+8,22,color=LITE,a=a,align='r',w='Medium') for v in(19.8,20.2)]
            for g,C in((1,(190,200,216)),(0,GOLD)):
                p=skia.Path(); X=x0+np.arange(k)/600*w; V=y0+h-(Y[g][:k]-lo)/(up-lo)*h; p.moveTo(float(X[0]),float(V[0])); [p.lineTo(float(X[m]),float(V[m])) for m in range(1,k)]; c.drawPath(p,P(C,a,5)); text(c,'on' if g==0 else 'off',float(X[-1])+14,float(V[-1])+(18 if g==(0 if PART!='salt' else 1) else -2),28,color=C,a=a,w='Bold')
        cap(c,CP[2],a,y=1035)
    CL=dict(food=([r_+f'food_worm2_part{k}of3.npz' for k in(1,2,3)],50.,9.,1.,'AWC','A smell cell fires, and it backs up.',['How do they find it? Here is one of them, close up. The smell cell A W C does not say where the food is. It reacts when the smell changes.','When it fires, a back-up becomes more likely. Over many minutes, that is enough to bring the worm to food.']),
     salt=([r_+f'food_hungry_part{k}of3.npz' for k in(1,2,3)],222.,8.,1.,'ASER','Salt drops, ASER fires, and it backs up.',['Here is how. This worm has just crawled to where there is less salt. The cell A S E R fires when salt drops, the back-up cells answer, and it leaves that way behind.']),
     warm=([r_+f'food_hungry_part{k}of3.npz' for k in(1,2,3)],None,9.,5.,'AFD','AFD fires as it gets warmer.',['The cell behind this is A F D. It fires when things get warmer, and that makes a back-up more likely.']),
     co2=(r_+'co2_part1of3.npz',20.,9.,5.,'BAG','BAG fires while the gas gets stronger.',['Here is one of them, five times faster. The cell B A G fires while the gas is getting stronger, and that pushes the worm to back up and try another way.']),
     scent=(r_+'scent_part1of3.npz',56.,9.,5.,'ADL','ADL fires in strong scent.',['Here is one of them, five times faster. The cell A D L fires while the scent is strong, and falls quiet once the worm has left it.']))
    q0,S1,ln,sp,cl,cc,vv=CL[PART]; R=Rec(q0); NV=Nerves(R.names)
    if S1 is None: x_=dd[0]['nose_levels'].astype(float)[:,0,q_]; S1=float(np.argmax(x_[45:560]-x_[0:515]))
    one=(real(R,S1,[(cc,0,99)],[(cl,R.group(cl),GOLD),('AVA',R.group('AVA'),ORANGE)],sc=430,sp=sp,note='real speed' if sp==1 else f'{sp:.0f} times faster',trail=20*sp),ln,[((.4 if k==0 else .4),l) for k,l in enumerate(vv)])
    SC=[(g1,11.,[(.4,VV[0])]),one,(g2,7.,[(.3,VV[1])])]
if PART in('slow','eat','search','plate','ten'):
    FQ=[r_+f'food_worm2_part{k}of3.npz' for k in(1,2,3)]; R=Rec(FQ); NV=Nerves(R.names); G=R.group; SM=np.convolve(R.v,np.ones(20)/20,'same'); pm=np.load(r_+'food_worm2_plate.npz'); LW=np.tanh(2*pm['plate_end' if PART=='search' else 'plate_start'][5].astype(float)); q=np.zeros((128,128,4),np.uint8); q[...,3]=(255*LW).T[::-1]; q[...,:3]=((150,190,120)*(q[...,3:]/255.)).astype(np.uint8); LIMG=skia.Image.fromarray(np.ascontiguousarray(q),skia.kRGBA_8888_ColorType,skia.kPremul_AlphaType)
    def food(c,cam,sc,ox,oy,a): x0,y0=ox-cam[0]*sc,oy-(50-cam[1])*sc; c.drawImageRect(LIMG,skia.Rect(0,0,128,128),skia.Rect(x0,y0,x0+50*sc,y0+50*sc),skia.SamplingOptions(skia.CubicResampler.Mitchell()),skia.Paint(Alphaf=.42*a))
    pick=lambda c,s,t,d,a,cam,sc:text(c,'Picked because it finds food, as 29 of 48 did.',W-48,98,22,color=SUB,a=a,align='r',w='Medium')
    def bars2(capt,note,rows,mx,fmt='{:.2f}'):
        def f(c,t,d):
            a=fade(t,0,d,.4); bg(c,(0,0),t+9); head(c,a,None); text(c,note,300,230,32,color=LITE,a=a,w='Medium'); cap(c,capt,a); u=float(ease((t-.4)/1.3))
            for y,(l,v,C) in zip((330,600),rows): text(c,l,300,y,40,a=a); c.drawRoundRect(skia.Rect(300,y+34,300+mx*v*u,y+124),22,22,P(C,.9*a)); text(c,fmt.format(v+1e-6),330+mx*v*u,y+98,58,color=C,a=a*u,w='Bold')
        return f
if PART=='plate':                        # for long video 3: the whole way to the food, from above
    def way(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+19); text(c,'Finding food by smell',48,66,40,a=a,w='Bold'); text(c,'Simulated worm, 12 times faster',W-48,62,26,color=LITE,a=.9*a,align='r',w='Medium'); pick(c,0,t,d,a,0,0); j=int(R.t.searchsorted(140)); s=min(140.,t*12); p=R.c[:j:3]; o=(p.min(0)+p.max(0))/2; pt=np.ptp(p,axis=0); z=min(1500/pt[0],700/pt[1]); food(c,o,z,W/2,540,a); X=np.stack([W/2+(p[:,0]-o[0])*z,540-(p[:,1]-o[1])*z],1); n=max(2,int(len(X)*s/140)); sm=SM[:j:3]
        for k in range(1,n): c.drawLine(*map(float,X[k-1]),*map(float,X[k]),P(ORANGE if sm[k]<-.03 else TEAL,a,5))
        c.drawCircle(*map(float,X[0]),11,P(WHITE,a)); text(c,'start',float(X[0][0])+22,float(X[0][1])+10,28,a=a); c.drawCircle(*map(float,X[n-1]),24,P(GOLD,.3*a,blur=12)); c.drawCircle(*map(float,X[n-1]),10,P(GOLD,a)); text(c,'forward',W-200,1030,30,color=TEAL,a=a,align='r',w='Bold'); text(c,'backward',W-48,1030,30,color=ORANGE,a=a,align='r',w='Bold'); text(c,f'{int(s)//60}:{int(s)%60:02d}',48,1034,46,color=GOLD,a=a,w='Bold'); cap(c,'Again and again, until it reaches food.',a)
    SC=[(way,13.5,[(.3,'Do that again and again, and it brings the worm to food. This one took about two minutes. We picked it because it finds food, as twenty-nine of forty-eight did.')])]
if PART=='ten':                          # long video 2: the whole run, ten minutes, no cuts. (second, caption, seconds on screen, voice line)
    SAY=[(1.,'One worm, one plate, ten minutes, no cuts.',9,'One simulated worm, one plate, ten minutes, no cuts. We picked this worm because it finds food. In this run, twenty-nine of forty-eight did.'),
     (14.5,'All 302 of its nerve cells, live.',8,'At the top is the worm. Below it are all three hundred and two of its nerve cells, lit up by what they are doing at that moment.'),
     (29.8,'A back-up. AVA switched on.',5,'There is a back-up. The cell A V A switched on, and the wave along the body turned around.'),
     (41.,'It can only smell the food.',8,'It is hungry, and it can not see the food. It has a smell cell, A W C, that reacts when the smell changes.'),
     (54.6,'The smell changed, and it backed up.',5,'There. A W C fired, and half a second later it backed up.'),
     (82.,'At the edge of the food.',6,'Its nose is at the edge of the food now, and the cells that feel food are switching on.'),
     (111.,'Forward and back, again and again.',6,'It goes forward and back here, again and again.'),
     (141.,'On the food. Its throat pumps hard.',7,'Now it is on the food. Watch its throat. It pumps harder here than anywhere else on the plate.'),
     (167.,'The back-up cells stay on.',15,'The back-up cells have just switched on again, and this time they stay on. For the next five and a half minutes, this worm creeps backward. We gave it a one-minute memory of food, and on food that memory keeps pushing the back-up cells. We did not plan for this, and we left it in.'),
     (215.,'One side on, the other side dark.',9,'With A V A on, the forward cells A V B and P V C stay dark. The two sides hold each other down, so once one of them wins, it can last.'),
     (274.,'No bathroom break while it backs up.',9,'At first, it went every forty-seven seconds. Code keeps that beat, because this worm has no gut. But while the back-up cells are on, the cell that does it, D V B, stays quiet.'),
     (345.,'A slow stretch. We left it in.',6,'This stretch is slow, and we left it in.'),
     (436.,'It has left the food.',7,'It has left the food. The cells that feel food go quiet, and its throat slows down.'),
     (462.,'Still creeping backward.',6,'The back-up cells are still on, so it keeps creeping backward, away from the food.'),
     (505.5,'The back-up cells let go.',6,'And there they let go. The forward cells are back, and it crawls off.'),
     (538.,'And DVB fires again.',5,'And there is D V B again, for the first time in six minutes.'),
     (569.,'302 cells, and 42 connections we added.',29,'That was ten minutes of one simulated nervous system. No scripted moves: three hundred and two simulated nerve cells drive this worm. The real wiring map was not enough by itself, so we added forty-two connections between its cells. The code is in the description.')]
    PU=np.convolve(np.concatenate([np.load(f)['film_pump'].astype(float) for f in FQ]),np.ones(20)/20,'same'); RW=[('AWC, smell',R.cells[:,G('AWC')].mean(1),GOLD),('CEP, food',R.cells[:,G('CEP')].mean(1),GOLD),('AVB, forward',R.cells[:,G('AVB')].mean(1),TEAL),('AVA, back up',R.cells[:,G('AVA')].mean(1),ORANGE),('DVB',R.cells[:,R.ix['DVB']],WHITE),('Throat',PU,(200,170,255))]; RW=[(l,np.convolve(np.pad(v.astype(float),4,'edge'),np.ones(9)/9,'valid'),C) for l,v,C in RW]; PT=R.c[::20]; PS=SM[::20]; ALLP=Plate(R)
    def ten(c,t,d):
        s=min(t,599.9)+.03; a=fade(t,0,d,.8); A=act_(R,s); cam=R.at(R.cam,s); bg(c,cam,t); food(c,cam,430,W/2-190,H/2-170,a); ALLP.draw(c,s,430,off=(-190,-170),nv=NV,act=A,a=a,scale_bar=False,mark=False,trail=25); shade(c,640,740); NV.draw(c,A,.25*math.sin(round(t*4)/4*.12),W/2,840,2.1,a=a); cred(c,a)
        text(c,'Ten minutes on a plate',48,66,40,a=a,w='Bold'); text(c,f'{int(s)//60}:{int(s)%60:02d}',48,124,46,color=GOLD,a=a,w='Bold'); text(c,'Simulated worm, real speed, no cuts',W-48,62,26,color=LITE,a=.9*a,align='r',w='Medium'); pick(c,s,t,d,a,cam,430); c.drawLine(60,600,60+215,600,P(WHITE,.8*a,3)); text(c,'0.5 mm',60+107,586,22,a=.85*a,align='c',w='Medium')
        x,y,w,h=48,160,300,300; panel(c,x,y,w,h,a); z=w/26.; o=(PT.min(0)+PT.max(0))/2; q=lambda p:(x+w/2+(p[0]-o[0])*z,y+h/2-(p[1]-o[1])*z); c.save(); c.clipRect(skia.Rect(x,y,x+w,y+h)); food(c,o,z,x+w/2,y+h/2,a); j=int(s*2)
        for k in range(max(1,j-1200),min(j+1,len(PT))): c.drawLine(*map(float,q(PT[k-1])),*map(float,q(PT[k])),P(ORANGE if PS[k]<-.03 else TEAL,.8*a,2))
        c.drawCircle(*map(float,q(R.at(R.c,s))),6,P(GOLD,a)); c.restore(); text(c,'its path so far',x+w/2,y+h+30,22,color=LITE,a=.9*a,align='c',w='Medium')
        x,y,w=1430,130,440; h=60+len(RW)*74; panel(c,x,y,w,h,a); text(c,'Recorded activity, last 30 seconds',x+22,y+40,22,a=a); x0,ww=x+176,w-196; i=(R.t>s-30)&(R.t<=s); tx=R.t[i][::6]
        for k,(l,v,C) in enumerate(RW):
            b=y+60+k*74+60; text(c,l,x0-12,b-12,22,a=a,align='r',w='Medium'); c.drawLine(x0,b,x0+ww,b,P(GRAY,.4*a,1)); u=v[i][::6]
            if len(u)>2: X=x0+(tx-(s-30))/30*ww; p=skia.Path(); p.moveTo(float(X[0]),b); [p.lineTo(float(X[m]),float(b-u[m]*50)) for m in range(len(u))]; p.lineTo(float(X[-1]),b); p.close(); c.drawPath(p,P(C,.6*a))
        for u,cp,n_,_ in SAY: cap(c,cp,a*fade(t,u-.2,u+n_,.3))
    SC=[(ten,600.,[(u,l) for u,_,_,l in SAY])]
if PART=='slow': SC=[(real(R,133.,[('It crawls toward food.',0,3.9),('It reaches food.',4.2,6.9),('And it slows down.',7.2,99)],[('CEP',G('CEP'),GOLD),('AVB',G('AVB'),TEAL)],sc=430,under=food,extra=pick),11.5,[(.4,'This hungry worm is about to reach food. We picked it because it finds some.'),(5.6,'C E P and A D E are the cells that feel food. They switch on, a few seconds later the forward cell A V B goes dark, and the worm nearly stops.')]),(bars2('Three quarters slower on food.','Average speed over 20 test runs, millimeters a second',[('Off food',.193,TEAL),('On food',.045,GOLD)],5600),5.5,[(.2,'Over twenty test runs, it moved about three quarters slower on food than off it.')])]
if PART=='eat':
    KEY=G('MC,M3,M4'); PU=np.concatenate([np.load(f)['film_pump'].astype(float) for f in FQ])
    def throat(c,t,d):
        s=139.+min(t,99); A=act_(R,s); a=fade(t,0,d,.4); bg(c,(0,0),t+9); head(c,a); ro=.3*math.sin(t*.35); z=6.6; S=NV._paths(ro)[2]*z+np.array([285*z,0.]); mx,my=np.mean([S[k] for k in KEY],axis=0)[:2]; TH=[i for i,n in enumerate(R.names) if n[:2] in('M1','M2','M3','M4','M5','MC','MI','I1','I2','I3','I4','I5','I6') or n[:3]=='NSM']
        c.save(); c.clipRect(skia.Rect(0,120,1400,985)); S=NV.draw(c,A,ro,760-float(mx),560-float(my),z,a=a,focus=-285,hi=set(TH))
        for n,l,lx,ly in(('MCL','MC',420,240),('M3L','M3',820,240),('M4','M4',1200,240)): q=S[R.ix[n]]; c.drawLine(lx,ly+(14 if ly<500 else -36),float(q[0]),float(q[1]),P(GOLD,.6*a,2)); text(c,l,lx,ly,44,color=GOLD,a=a,align='c',w='Bold')
        c.restore(); panel(c,1430,240,440,330,a); text(c,'How hard the throat pumps',1452,284,24,a=a); g=float(np.interp(s,R.t,PU)); c.drawRoundRect(skia.Rect(1600,320,1700,540),14,14,P(GRAY,.25*a)); c.drawRoundRect(skia.Rect(1600,540-220*g,1700,540),14,14,P(ORANGE,.9*a)); text(c,f'{g:.2f}',1720,540-220*g+16,40,color=ORANGE,a=a,w='Bold'); cap(c,'The throat cells set the pumping.',a)
    SC=[(real(R,133.,[('Off food, its throat pumps slowly.',0,5.),('On food, it pumps hard.',5.4,99)],[('CEP',G('CEP'),GOLD),('MC',G('MC'),GOLD),('M3, M4',G('M3,M4'),GOLD)],sc=430,under=food,extra=pick),9.5,[(.4,'The same moment again, but now watch its throat. Off food it pumps slowly.')]),(throat,8.,[(.3,'Up close, these are the nerve cells of the throat. M C, M 3 and M 4 come on together, and they set the pumping. They hear from the same cells that felt the food.')]),(bars2('Almost 3 times as hard on food.','How hard the throat pumps, 0 to 1, over 20 test runs',[('Off food',.285,TEAL),('On food',.791,GOLD)],1500),5.5,[(.2,'It pumps almost three times as hard on food, in all twenty test runs.')])]
if PART=='search':
    def track(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+19); head(c,a,'the next 3 minutes of its path'); i,j=R.t.searchsorted([426,600]); p=R.c[i:j:3]; sm=SM[i:j:3]; o=(p.min(0)+p.max(0))/2; pt=np.ptp(p,axis=0); z=min(1500/pt[0],720/pt[1]); food(c,o,z,W/2,540,a); X=np.stack([W/2+(p[:,0]-o[0])*z,540-(p[:,1]-o[1])*z],1); n=max(2,int(len(X)*float(ease(t/(d*.7)))))
        for k in range(1,n): c.drawLine(*map(float,X[k-1]),*map(float,X[k]),P(ORANGE if sm[k]<-.03 else TEAL,a,6))
        c.drawCircle(*map(float,X[0]),12,P(WHITE,a)); text(c,'left food here',float(X[0][0])+24,float(X[0][1])+10,30,a=a); c.drawCircle(*map(float,X[n-1]),9,P(GOLD,a)); text(c,'forward',W-200,980,30,color=TEAL,a=a,align='r',w='Bold'); text(c,'backward',W-48,980,30,color=ORANGE,a=a,align='r',w='Bold'); cap(c,'Back and forth, as if looking for it.',a)
    SC=[(real(R,426.4,[('It leaves the food.',0,4.2),('And it keeps creeping backward.',4.5,99)],[('CEP',G('CEP'),GOLD),('AVA',G('AVA'),ORANGE)],sc=430,under=food,extra=pick),12.,[(.4,'Five minutes later, the same worm leaves its food.'),(4.6,'The cells that felt food go quiet, but the back-up cell A V A stays on. It was on for most of the meal, so this worm has been creeping backward, and it keeps going for more than a minute.')]),(track,6.,[(.2,'Then it goes back and forth, as if it is looking for what it lost. Orange is backward.')]),(bars2('More back-ups after losing food.','Back-ups a minute, over 20 test runs',[('Worms that just left food',4.74,ORANGE),('Worms that never found any',3.08,TEAL)],250,'{:.1f}'),6.,[(.2,'Worms that just left food back up almost five times a minute. Worms that never found any, about three. It met our mark in fourteen of twenty test runs, so this is the other one we are still working on.')])]
CH=dict(ch1=('Moving','Speed, course, back-ups and turns'),ch2=('Touch and danger','A touch, a tap, a chemical and light'),ch3=('Food','Finding it, eating it, losing it'),ch4=('Sensing its world','Salt, warmth, gas and other worms'))
def ribbon(c,t,a,y0=640,n=420):          # points of light that gather into a ribbon, our own drawing
    g=np.random.default_rng(11); u=g.random((n,4)); q=float(ease(t/3.2))
    for x,y,z,k in u:
        X=W*(x*1.1-.05); Y=y0+120*math.sin(x*5.2+.4+t*.12)+(z-.5)*70; px=(x*W*1.0+(k-.5)*700)*(1-q)+X*q; py=(y*H)*(1-q)+Y*q; C=GOLD if k<.12 else TEAL; b=a*(.35+.65*z)*(.75+.25*math.sin(t*1.7+40*k)); c.drawCircle(px,py,1.2+2.2*z,P(C,b)); (k<.35) and c.drawCircle(px,py,9,P(C,.18*b,blur=8))
if PART in CH:
    def card(c,t,d): a=fade(t,0,d,.5); bg(c,(t*3,0),t); ribbon(c,t+2.6,a*.6,760); text(c,CH[PART][0],W/2,520,110,a=a,align='c',w='Medium',disp=True); text(c,CH[PART][1],W/2,600,38,color=SUB,a=a,align='c',w='Medium')
    SC=[(card,3.,[])]
if PART in('open','title','close','outro'):
    R=Rec(r_+'nose.npz','nose'); NV=Nerves(R.names); E0=R.ev[3][0]
    def clip(R_,S0,sc,cp,stim_=None):
        def f(c,t,d):
            s=S0+t; a=1-.6*float(ease((t-d+.12)/.12)); bg(c,R_.at(R_.cam,s),t); Plate(R_).draw(c,s,sc,off=(-60 if 0 else 0,-120),nv=NV,act=act_(R_,s),a=a,scale_bar=False,mark=False,trail=16); shade(c,700,800); NV.draw(c,act_(R_,s),.2*math.sin(t+S0),W/2,850,2.0,a=a); text(c,'Simulated worm',W-48,62,26,color=LITE,a=.9,align='r',w='Medium'); cap(c,cp,a*float(ease(t/.2)))
        return f
if PART=='open':
    B=Rec(BARE); FD=Rec([r_+f'food_worm2_part{k}of3.npz' for k in(1,2,3)]); RP=Rec(r_+'repel.npz')
    L1='This is a simulated worm. It has three hundred and two nerve cells, and nobody scripts its moves.'; L2='We gave it seventeen tests. Here is every one, with a look inside at the cells that make it happen.'
    a1=max(6.2,say(L1)+.5); a2=max(6.,say(L2)+.8)
    SC=[(clip(R,E0-1.4,620,'302 simulated nerve cells'),a1/2,[(.2,L1)]),(clip(B,129.2,520,'No scripted moves'),a1/2,[]),(clip(RP,RP.ev[5][0]-.6,600,'17 tests'),a2/2,[(.1,L2)]),(clip(FD,135.4,480,'And a look inside'),a2/2,[])]
if PART=='title':
    def ttl(c,t,d): a=fade(t,-1,d,.7); bg(c,(t*4,0),t); ribbon(c,t,a); b=fade(t,1.6,d,.9); text(c,os.environ.get('TITLE','One worm, 17 abilities'),W/2,430,104,a=b,align='c',w='Medium',disp=True); text(c,'VOYAGER NEUROSCIENCE',W/2,510,34,color=SUB,a=b,align='c',w='Medium')
    SC=[(ttl,6.,[])]
if PART=='close':
    B=Rec(BARE); LL=['That is all seventeen. No scripted moves: three hundred and two simulated nerve cells drive this worm.','The real wiring map was not enough by itself, so we added forty-two connections between its cells. They carry seventy-nine to ninety-five percent of the drive to the cells that choose forward or backward.','Fifteen abilities are steady, and two we are still working on. Next, we want it to rest when it is full, and to learn.','The code is open, and the link is in the description.']; CC=['No scripted moves: 302 simulated nerve cells.','We added 42 connections between its cells.','15 are steady. 2 are still in the works.','github.com/fbobe321/voyager']
    D_=[say(l)+.7 for l in LL]; O_=[sum(D_[:k])+.4 for k in range(5)]
    def fin(c,t,d):
        a=fade(t,0,d,.6); s=150+t; bg(c,(t*2,0),t); NV.draw(c,act_(B,s),2*math.pi*t/d,W/2,470,2.35,a=a); text(c,'Simulated worm',W-48,62,26,color=LITE,a=.9*a,align='r',w='Medium'); text(c,'All 302 nerve cells. Gold = active now',48,968,24,color=LITE,a=.9*a,w='Medium'); text(c,'Cell shapes: OpenWorm. Layout for display.',W-48,968,20,color=SUB,a=.8*a,align='r',w='Medium')
        for k,l in enumerate(CC): cap(c,l,a*fade(t,O_[k]-.2,O_[k+1]-.3 if k<3 else 99,.25))
    SC=[(fin,O_[4]+.4,list(zip(O_,LL)))]
if PART=='outro':
    def out_(c,t,d): a=fade(t,0,d,.8); bg(c,(t*2,0),t); ribbon(c,t+4,a*.8,900); text(c,'Thanks for watching',150,330,72,a=a,w='Medium',disp=True); text(c,'The code',150,440,34,color=SUB,a=a,w='Medium'); text(c,'github.com/fbobe321/voyager',150,492,46,color=TEAL,a=a,w='Bold'); text(c,'The project',150,580,34,color=SUB,a=a,w='Medium'); text(c,'fbobe321.github.io/voyager',150,632,46,color=TEAL,a=a,w='Bold')
    SC=[(out_,20.,[])]
if PART in('start','why'): exec(open(os.path.dirname(os.path.abspath(__file__))+'/explain.py').read())    # the two explainer videos
HITS=globals().get('HITS',[])
VO=[]; T0=0.; out=[]
for f,b,L in SC:
    e_=0
    for o,l in L: o=max(o,e_+.15 if e_ else o); VO.append((T0+o,vf(l),l)); e_=o+say(l)
    d=max(b,e_+.7); out.append((T0,T0+d,f)); T0+=d
SC=out; T_END=round(T0*FPS)/FPS; json.dump(dict(len=T_END,vo=[(o,os.path.basename(f),l) for o,f,l in VO],hits=[SC[k][0]+x for k,x in HITS]),open(OUT+'.json','w'))
def frame(n):
    t=n/FPS; sf_=skia.Surface(W,H); c=sf_.getCanvas()
    for a,b,f in SC:
        if a<=t<b or (f is SC[-1][2] and t>=a): f(c,t-a,b-a); break
    return sf_.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
def part(z):
    k,a,b=z; f=f'{OUT}.{k}.mp4'; p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','medium','-crf','17','-pix_fmt','yuv420p','-threads','1',f],stdin=subprocess.PIPE)
    for n in range(a,b): p.stdin.write(frame(n).tobytes())
    p.stdin.close(); p.wait(); return f
if __name__=='__main__':
    if len(sys.argv)>3:
        print(PART,T_END,[(round(a,1),round(b,1)) for a,b,_ in SC]); [skia.Image.fromarray(frame(int(float(s)*FPS)),skia.kRGBA_8888_ColorType).save(f'{OUT}_{s}.png') for s in ([str(round(a+(b-a)*q,1)) for a,b,_ in SC for q in(.35,.85)] if sys.argv[4]=='auto' else sys.argv[4].split(','))]
    else:
        n=int(round(T_END*FPS)); KN=12; e=np.linspace(0,n,KN+1).astype(int)
        with Pool(4) as p: fs=p.map(part,[(k,e[k],e[k+1]) for k in range(KN)],chunksize=1)
        open(OUT+'.txt','w').write(''.join(f"file '{os.path.abspath(f)}'\n" for f in fs)); subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',OUT+'.txt','-c','copy',OUT],check=True); [os.remove(f) for f in fs+[OUT+'.txt']]
