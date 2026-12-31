"""Video 1, one worm and 17 abilities (1920x1080, 30 fps), one file per part. usage: python3 long1.py PART OUT [stills auto|1,2]"""
import sys,os,subprocess,hashlib; os.environ['WV']='1920x1080'
from multiprocessing import Pool
from wormviz import *
import soundfile as sf
PART,OUT=sys.argv[1],sys.argv[2]; FPS=30; r_=HOME+'recordings/v16_'; BARE=[r_+'bare_plate_part1of2.npz',r_+'bare_plate_part2of2.npz']
SUB=(170,190,214); LITE=(200,210,226)
act_=lambda R,s:np.clip((R.at(R.cells,s)-.12)/.88,0,1)
NUM=dict(speed=(1,'Speed'),straight=(2,'Straight course'),backup=(3,'Back-up'),turn=(4,'Turn'),nose=(5,'Nose touch'),tap=(6,'Tap'),repel=(7,'Harmful chemical'),light=(8,'Light'),food=(9,'Food by smell'),poop=(13,'Defecation'),salt=(14,'Salt'),warm=(15,'Temperature'),co2=(16,'Carbon dioxide'),scent=(17,'Scent of other worms'))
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
    h=64+len(rows)*92; panel(c,x,y,w,h,a); text(c,'Recorded activity',x+22,y+40,24,a=a); i=(R.t>=S0)&(R.t<=s); x0,ww=x+118,w-146
    for k,(l,cc,C) in enumerate(rows):
        b=y+64+k*92+72; text(c,l,x0-14,b-16,25,a=a,align='r'); c.drawLine(x0,b,x0+ww,b,P(GRAY,.4*a,1)); v=np.convolve(np.pad(R.cells[i][:,cc].mean(1),4,'edge'),np.ones(9)/9,'valid'); X=x0+(R.t[i]-S0)/span*ww
        if len(v)>2: p=skia.Path(); p.moveTo(x0,b); [p.lineTo(float(X[m]),float(b-v[m]*60)) for m in range(len(v))]; p.lineTo(float(X[-1]),b); p.close(); c.drawPath(p,P(C,.6*a))
    if mark is not None and s>=mark: X=x0+(mark-S0)/span*ww; c.drawLine(X,y+58,X,y+h-14,P(WHITE,.6*a,2)); text(c,ml,X+8,y+h-2-8,20,a=.9*a,w='Medium')
def real(R,S0,caps,rows,sc=560,trail=20,note='real speed',extra=None,mark=None,ml='',span=None):
    """the worm above, all its cells below, named cells beside it: one unbroken stretch"""
    def f(c,t,d):
        s=S0+t; A=act_(R,s); a=fade(t,-1,d+9,.4) if t>.5 else float(ease(t/.4)); a*=float(ease((d-t)/.35)); cam=R.at(R.cam,s); bg(c,cam,t); Plate(R).draw(c,s,sc,off=(-190,-170),nv=NV,act=A,a=a,scale_bar=False,mark=False,trail=trail)
        if extra: extra(c,s,t,d,a,cam,sc)
        shade(c,640,740); NV.draw(c,A,.25*math.sin(t*.25),W/2,840,2.1,a=a); cred(c,a); head(c,a,note); c.drawLine(60,600,60+sc*.5,600,P(WHITE,.8*a,3)); text(c,'0.5 mm',60+sc*.25,586,22,a=.85*a,align='c',w='Medium')
        if rows: trace(c,R,rows,s,S0,span or d,a,mark=mark,ml=ml)
        for l,x,y in caps: cap(c,l,a*((1-fade(t,y,99,.25)) if x==0 else fade(t,x,y,.25)))
    return f
def rate(R,s0,big,lines):
    """the honest number, over the crawling worm"""
    def f(c,t,d):
        a=fade(t,0,d,.4); s=s0+t; bg(c,R.at(R.cam,s),t); Plate(R).draw(c,s,430,off=(-480,0),nv=NV,act=act_(R,s),a=a,scale_bar=False,mark=False,grid=False,trail=4); head(c,a); text(c,big,1330,520,130,color=GOLD,a=a,align='c',w='Bold',disp=True)
        for k,l in enumerate(lines): text(c,l,1330,600+k*52,38,a=a*fade(t,.4,99,.4),align='c',w='Medium')
    return f
TK=dict(nose=dict(k=3,f=12,lab=[('IL1L','IL1'),('ASHL','ASH'),('FLPL','FLP')],fc='IL1,FLP,ASH',row=('IL1','IL1'),c0='Something touches its nose.',c1='Touch cells in the head react first.',pct='55%',of='of nose touches',ml='touch',g='touches',
  v=['Something touches its nose, and it backs away.','Here it is again, slowed down. Touch cells in the head react first. Then the back-up cells switch on, and the wave along its body turns around.','We touched it nine times. Eight times it backed away. Once it was already backing up.','Across twenty test runs, just over half of nose touches ended in a full back-up. This is one of the two abilities we are still working on.']),
 tap=dict(k=8,f=40,lab=[('ALML','ALM')],fc='ALM',row=('ALM','ALM'),c0='We tap the whole plate.',c1='A touch cell reacts first.',pct='78%',of='of taps',ml='tap',g='taps',
  v=['Now we tap the whole plate.','Slowed down forty times. One touch cell reacts, and the back-up cells follow in under a tenth of a second.','Nine taps, eight back-ups. The first came while it was already backing up.','Across twenty test runs, it backed up after seventy-eight percent of taps.']),
 repel=dict(k=5,f=12,lab=[('ADLL','ADL'),('ASHL','ASH')],fc='ADL,ASH',row=('ADL','ADL'),c0='A harmful drop lands at its nose.',c1='Chemical-sensing cells react first.',pct='72%',of='of harmful drops',ml='drop',g='drops',
  v=['A drop of something harmful lands at its nose.','Slowed down. Cells that sense chemicals react first, and then the back-up cells.','Nine drops, side by side.','Across twenty test runs, it backed away from seventy-two percent of them.']),
 light=dict(k=3,f=12,lab=[('ASKL','ASK'),('ASJL','ASJ')],fc='ASK,ASJ,ASH',row=('ASK','ASK'),c0='Harsh light hits its head.',c1='Light-sensing cells react first.',pct='72%',of='of flashes',ml='light',g='flashes',
  v=['Harsh light hits its head.','A different set of cells picks this up, and then the same back-up cells take over.','Nine flashes, side by side.','It backed away from seventy-two percent of flashes, across twenty test runs.']))
if PART in TK:
    K=TK[PART]; R=Rec(r_+PART+'.npz','nose' if PART=='nose' else None); NV=Nerves(R.names); E=[e[0] for e in R.ev]; XY=[e[1:] for e in R.ev]; E0=E[K['k']]; G=R.group; FF=K['f']; CMD=G('AVA,AVD,AVE'); FC=G(K['fc'])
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
    def slow(c,t,d):                     # into the head cells, then back out to the moving body
        t1=(ONS+.12)*FF+.05*FF; s=E0-.05+(t/FF if t<t1 else t1/FF+(t-t1)/3); A=act_(R,s); a=fade(t,0,d,.35); cam=R.at(R.cam,s); bg(c,cam,t+20); out=float(ease((t-t1-.6)/1.4)); inn=float(ease(t/1.1))*(1-out)
        if out>0: Plate(R).draw(c,s,640,off=(-190,-150),nv=NV,act=A,a=a*out,scale_bar=False,mark=False,trail=6); shade(c,640,740,.94*out)
        foc=(-316 if PART!='tap' else -200)*inn; sc=2.1+(4.7 if PART!='tap' else 2.1)*inn; hi=None if out>.5 else set(FC) if s<E0+ONS-.01 else set(FC+CMD)
        c.save(); c.clipRect(skia.Rect(0,120,1400 if inn>.02 else W,985)); S=NV.draw(c,A,.25*math.sin(t*.25),W/2-250*inn,840-240*inn,sc,a=a,focus=foc,hi=hi); la=a*float(ease((t-1.)/.4))*(1-out)
        one=[(n,l,0) for n,l in K['lab']]+[('AVAL','AVA',1),('AVDL','AVD',1)]
        for q,(n,l,z) in enumerate(one):
            b=la*(1. if not z else float(ease((s-E0-ONS)*FF/.35))); p=S[R.ix[n]]; lx=300+q*200; c.drawLine(lx,232,float(p[0]),float(p[1]),P(WHITE,.55*b,1.8)); text(c,l,lx,214,34,color=WHITE if not z else ORANGE,a=b,align='c')
        c.restore(); trace(c,R,ROWS,s,E0-.4,.4+t1/FF-.05+(d-t1)/3,a,mark=E0,ml=K['ml']); head(c,a,f'{FF} times slower' if t<t1 else '3 times slower'); cred(c,a) if out>.9 else None
        x=max(2.4,(ONS+.05)*FF+.1); cap(c,K['c1'],fade(t,.2,x,.2)*a); cap(c,'Then the back-up cells.',fade(t,x+.1,t1+.8,.2)); cap(c,'And it backs away.',fade(t,t1+1.,d,.25))
    def nine(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+40); u=-1+(t%6.2)
        for k,e in enumerate(E):
            x=60+(k%3)*605; y=130+(k//3)*272; panel(c,x,y,590,258,a); s=e+u; dd,pre=D[k]; odd=pre<.05 and PART in('nose','tap'); cam=R.at(R.cam,e+1.2); Plate(R,x+1,y+1,588,256).draw(c,s,218,nv=NV,act=act_(R,s),a=a*(.5 if odd else 1),trail=4,scale_bar=False,mark=False,cam=cam)
            c.save(); c.clipRect(skia.Rect(x,y,x+590,y+258)); stim(c,*pos(k,cam,218,x+295,y+129),u,218,a); c.restore(); text(c,str(k+1),x+22,y+42,30,a=a); r=float(ease((u-1.4)/.6))*a if t<5.2 else a; text(c,'was backing up' if odd else f'{dd:.1f} mm back',x+568,y+236,25,color=LITE if odd or dd<.1 else ORANGE,a=r,align='r')
        head(c,a); n=sum(1 for q,p in D if p>=.05 and q>.1); cap(c,f"{len(E)} {K['g']}, {n} back-ups." if PART in('nose','tap') else f"All {len(E)} {K['g']}, side by side.",a,y=1015)
    SC=[(real(R,E0-2.4,[(K['c0'],0,3.9),('It backs away.',4.2,99)],ROWS,sc=600,extra=ex,mark=E0,ml=K['ml']),8.5,[(.4,K['v'][0])]),(slow,(ONS+.17)*FF+6.5,[(.2,K['v'][1])]),(nine,5.6,[(.3,K['v'][2])]),(rate(R,E0+6,K['pct'],[K['of'],'end in a full back-up'+(', over 20 test runs')]),4.2,[(.3,K['v'][3])])]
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
    SC=[(real(R,146.6,[('Each square is 1 millimeter.',0,4.6),('This is real speed.',4.9,99)],[FB[0]],sc=480,extra=ex),9.,[(.4,'First, moving. It crawls forward in one long wave, from head to tail. Each square is one millimeter.')]),(bars,5.5,[(.2,'On average that is about a third of a millimeter a second, about twice as fast as a real worm.')])]
if PART=='straight':
    cr=np.load(r_+'bare_plate_crowd.npz'); MM=cr['all_mid']*float(cr['all_mid_scale'])+float(cr['all_mid_offset'])
    def star(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+9); head(c,a,'24 worms, 30 seconds'); u=float(ease(t/3.2)); z=34.
        for w in range(24):
            p=MM[1200:1200+int(300*u)+2:3,w]-MM[1200,w]; h=skia.Path(); h.moveTo(W/2,540); [h.lineTo(float(W/2+x*z),float(540-y*z)) for x,y in p]; c.drawPath(h,P(TEAL,.8*a,3.4)); c.drawCircle(float(W/2+p[-1][0]*z),float(540-p[-1][1]*z),6,P(WHITE,a))
        c.drawCircle(W/2,540,11,P(WHITE,a)); c.drawLine(80,960,80+5*z,960,P(WHITE,.8*a,4)); text(c,'5 mm',80+2.5*z,944,26,a=a,align='c',w='Medium'); cap(c,'24 worms, every path drawn from one point.',a)
    SC=[(real(R,155.,[('All that swinging still gets it somewhere.',0,99)],FB,sc=480),8.,[(.4,'Its body swings from side to side, and all that swinging still gets it somewhere.')]),(star,5.,[(.2,'Here are twenty-four worms over thirty seconds, every path drawn from one point. They crawl about four millimeters to end up one from the start, in the range we set from recordings of real worms.')])]
if PART=='backup': SC=[(real(R,288.7,[('Nothing touched it.',0,4.6),('It backs up on its own.',5.1,99)],FB,sc=560),11.5,[(.4,'Nothing touches it here.'),(5.0,'The forward cells go quiet, the back-up cells switch on, and the wave along its body runs the other way.')]),(path(180,300,'Two minutes from above. Orange is backward.'),5.5,[(.3,'It does this about three times a minute, in all twenty test runs.')])]
if PART=='turn': SC=[(real(R,117.6,[('It stops and backs up.',5.,9.8),('Then it turns around.',12.8,15.8),('And heads back.',16.1,99)],FB,sc=430),19.4,[(5.1,'A back-up often ends in a turn.'),(12.6,'Watch the head curl. That is the turn,'),(16.,'and it heads back the way it came.')]),(path(116.6,136.6,'Its path from above.'),4.5,[(.3,'Turning met our mark in seventeen of twenty test runs.')])]
if PART=='poop':
    ON=[.05,44.65,91.65,138.65,185.68,232.68,279.7,326.7]
    def tl(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+9); head(c,a,'six minutes of the DVB cell'); u=float(ease(t/(d*.6))); x0,w=160,1600
        for k in range(3):
            y=360+k*230; c.drawLine(x0,y,x0+w,y,P(GRAY,.5*a,2)); text(c,f'minutes {2*k} to {2*k+2}',x0,y+44,26,color=LITE,a=a,w='Medium')
            for o in ON:
                if 120*k<=o<120*(k+1) and o<360*u+1: x=x0+(o-120*k)/120*w; c.drawLine(x,y,x,y-120,P(GOLD,a,9)); c.drawCircle(x,y-120,14,P(GOLD,a)); c.drawCircle(x,y-120,34,P(GOLD,.35*a,blur=14))
        cap(c,'Every 47 seconds.',a)
    SC=[(real(R,135.6,[('Even a simulated worm has to go.',0,2.8),('This is the moment.',3.,99)],[('DVB',[R.ix['DVB']],GOLD)],sc=560),7.,[(.4,'Even a simulated worm has to go.'),(3.1,'This is the moment.')]),(tl,7.,[(.3,'It goes every forty-seven seconds. A real worm keeps that beat in its gut. Ours has no gut yet, so code keeps the time.')])]
SN=dict(food=('food_hungry_','food',['48 hungry worms, each alone on its own plate.','Gold = on food.','The same worms, all smells taken away.'],['Now, food. Here are forty-eight hungry worms, each alone on its own plate. They follow the smell, and gold means they are on food.','These are the same worms with all smells taken away. With smell, they spent twenty-three percent of the last five minutes on food. Without it, eleven.'],''),
 salt=('salt_warmth_','salt',['48 worms, each plate with a salty spot.','Gold = saltier.','The same worms, salt sense switched off.'],['For the last four abilities, one worm is not enough, so here are forty-eight, each on its own plate. They climb toward salt.','With that sense switched off, the same worms never get there.'],'Average salt at the nose'),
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
    SC=[(g1,11.,[(.4,VV[0])]),(g2,7.,[(.3,VV[1])])]
HITS=globals().get('HITS',[])
vf=lambda l:HOME+'work/voice/'+hashlib.md5(('L.95'+l).encode()).hexdigest()[:12]+'.wav'; need=[l for _,_,L in SC for _,l in L if not os.path.exists(vf(l))]
if need:
    from kokoro_onnx import Kokoro
    kk=Kokoro(HOME+'voice-model/kokoro-v1.0.onnx',HOME+'voice-model/voices-v1.0.bin')
    for l in need: a_,sr=kk.create(l,voice='af_heart',speed=.95,lang='en-us'); sf.write(vf(l),a_,sr)
VO=[]; T0=0.; out=[]
for f,b,L in SC:
    e_=0
    for o,l in L: o=max(o,e_+.15 if e_ else o); VO.append((T0+o,vf(l),l)); e_=o+sf.info(vf(l)).duration
    d=max(b,e_+.7); out.append((T0,T0+d,f)); T0+=d
SC=out; T_END=round(T0*FPS)/FPS; json.dump(dict(len=T_END,vo=VO,hits=[SC[k][0]+x for k,x in HITS]),open(OUT+'.json','w'))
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
