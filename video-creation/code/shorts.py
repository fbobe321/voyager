"""Every Short (1080x1920, 30 frames a second), picture, voice and music in one go.
usage: python3 shorts.py KIND OUT.mp4            KIND: nose tap repel light turn backup speed straight poop cells food salt warm co2 scent score slow eat search
       python3 shorts.py KIND OUT stills auto    test pictures only, or seconds such as 1,2.5,8 in place of auto
       python3 shorts.py KIND OUT tail OLD.mp4   redo only the last scene and the sound of a finished Short"""
import sys,os,subprocess; os.environ.setdefault('WV','1080x1920')
from multiprocessing import Pool
from wormviz import *
KIND,OUT=sys.argv[1],sys.argv[2]; FPS=30; r_=HOME+'recordings/v16_'
act_=lambda R,s:np.clip((R.at(R.cells,s)-.12)/.88,0,1)
CX=W/2
def bwrap(s,size,width,w='Bold'):          # even line lengths, no single word left over
    n=len(wrap(s,size,width,w)); q=width
    while q>200 and len(wrap(s,size,q-10,w))==n: q-=10
    return wrap(s,size,q,w)
def cap(c,s,a,y=330,size=70):
    if a>0: 
        for k,l in enumerate(bwrap(s,size,920)): text(c,l,CX,y+k*size*1.16,size,a=a,align='c',w='Bold')
def top(c,a=1.,note=None):
    text(c,'Simulated worm, real speed' if note is None else note,CX,205,30,color=(200,210,226),a=.9*a,align='c',w='Medium')
def shade(c,y0,y1,a=.9): c.drawRect(skia.Rect(0,y0,W,H),skia.Paint(Shader=skia.GradientShader.MakeLinear([(0,y0),(0,y1)],[col((5,9,20),0),col((5,9,20),a)])))
def panel(c,x,y,w,h,a): c.drawRoundRect(skia.Rect(x,y,x+w,y+h),16,16,P((8,16,34),.72*a)); c.drawRoundRect(skia.Rect(x,y,x+w,y+h),16,16,P((90,120,160),.25*a,1.2))
def cells_strip(c,A,t,cy=1200,a=1.,hi=None,rot=None):
    S=NV.draw(c,A,.25*math.sin(t*.4) if rot is None else rot,CX,cy,1.22,a=a,hi=hi); text(c,'All 302 nerve cells. Gold = active now',CX,cy+125,30,color=(210,218,232),a=.95*a,align='c',w='Medium'); text(c,'Cell shapes: OpenWorm. The layout is for display.',CX,cy+163,23,color=(170,184,206),a=.85*a,align='c',w='Medium'); return S
def end(c,t,d,R,s,l1,l2):
    a=fade(t,0,d+1,.45); bg(c,(t*1.2,0),t); PL.draw(c,s,430,off=(0,-40),nv=NV,act=act_(R,s),a=a*.95,grid=False,scale_bar=False,mark=False,trail=3)
    y=430
    for l in bwrap(l1,60,900): text(c,l,CX,y,60,a=a,align='c',w='Bold'); y+=72
    y=1180
    for l in bwrap(l2,38,900,'Medium'): text(c,l,CX,y,38,color=(200,210,226),a=a,align='c',w='Medium'); y+=50
    text(c,'github.com/fbobe321/voyager',CX,1370,50,color=TEAL,a=a,align='c',w='Bold')
def ripple(c,x,y,u,a=1.):
    for z in(0,.12,.24):
        if u>z: k=(u-z); c.drawCircle(x,y,60+k*900,P(WHITE,.65*a*max(0,1-k/.9),5))
BARE=[r_+'bare_plate_part1of2.npz',r_+'bare_plate_part2of2.npz']
HAND=''
def cred(c,a,y=1700): text(c,'Cell shapes: OpenWorm. The 3D layout is for display.',CX,y,24,color=(170,184,206),a=.9*a,align='c',w='Medium')
def endcard(R,s0,big,small,trail=3):
    def f(c,t,d):
        a=fade(t,0,d+1,.45); bg(c,(t*1.2,0),t); PL.draw(c,s0+t,430,off=(0,-40),nv=NV,act=act_(R,s0+t),a=a*.95,grid=False,scale_bar=False,mark=False,trail=trail); y=430
        for l in bwrap(big,60,900): text(c,l,CX,y,60,a=a,align='c',w='Bold'); y+=72
        y=1180
        for l in bwrap(small,38,900,'Medium'): text(c,l,CX,y,38,color=(200,210,226),a=a,align='c',w='Medium'); y+=50
        text(c,'github.com/fbobe321/voyager',CX,1395,50,color=TEAL,a=a,align='c',w='Bold')
    return f
TOUCHK=dict(
 nose=dict(k=3,f=12,first=('IL1L','IL1: touch',26,.175),v0="Something touches this simulated worm's nose.",c0='Something touches its nose.',w='nose touches',one='touch',s1='Slowed down. Touch cells in the nose react first. Then the back-up cells.',c1='Touch cells in the nose react first.',pct='55%',pc='fifty-five percent',v3='Nine touches. Eight times it backed away. Once it was already backing up.'),
 tap=dict(k=8,f=40,first=('ALML','ALM: touch',20,.0),v0="We tapped this simulated worm's plate.",c0='We tapped its plate.',w='taps',one='tap',s1='Slowed down. A touch cell reacts first. The back-up cells follow in under a tenth of a second.',c1='A touch cell reacts first.',pct='78%',pc='seventy-eight percent',v3='Nine taps, eight back-ups. The first came while it was already backing up.'),
 repel=dict(k=5,f=12,first=('ADLL','ADL: chemical',26,.15),v0='A drop of something harmful lands at its nose.',c0='A harmful drop lands at its nose.',w='harmful drops',one='drop',s1='Slowed down. Cells that sense chemicals react first. Then the back-up cells.',c1='Chemical-sensing cells react first.',pct='72%',pc='seventy-two percent',v3='Nine drops. Here is every one of them.'),
 light=dict(k=3,f=12,first=('ASKL','ASK: light',26,.10),v0='Harsh light hits this simulated worm.',c0='Harsh light hits its head.',w='flashes of light',one='flash',s1='Slowed down. Light-sensing cells react first. Then the back-up cells.',c1='Light-sensing cells react first.',pct='72%',pc='seventy-two percent',v3='Nine flashes. Here is every one of them.'))
if KIND in TOUCHK:
    K=TOUCHK[KIND]; R=Rec(r_+KIND+'.npz','nose' if KIND=='nose' else None); NV=Nerves(R.names); E=[e[0] for e in R.ev]; XY=[e[1:] for e in R.ev]; E0=E[K['k']]; G=R.group; FF=K['f']; sw=3.8
    def dist(e): i=R.t.searchsorted(e); d=np.cumsum(R.v[i:i+160])*.025; return max(0,-d.min()),R.v[i-40:i].mean()
    D=[dist(e) for e in E]; PL=Plate(R,0,0,W,H); CMD=G('AVA,AVD,AVE'); FC=G({'nose':'IL1,FLP,ASH','tap':'ALM','repel':'ADL,ASH','light':'ASK,ASJ,ASH'}[KIND])
    def stim(c,x,y,u,sc,a=1.):
        if KIND=='tap':
            for z in(0,.12,.24):
                if u>z: q=u-z; c.drawCircle(x,y,sc*.1+q*sc*1.45,P(WHITE,.65*a*max(0,1-q/.9),max(1.5,sc*.008)))
        elif KIND=='light' and 0<=u<1.25: b=a*fade(u,0,1.25,.15); c.drawCircle(x,y,sc*.42,P((190,170,255),.34*b,blur=sc*.12)); c.drawCircle(x,y,sc*.16,P((225,215,255),.5*b,blur=sc*.07))
        elif KIND=='repel' and 0<=u<1.6: b=a*fade(u,0,1.6,.2); c.drawCircle(x,y,sc*(.10+.10*min(1,u)),P((255,90,120),.55*b,blur=sc*.03)); c.drawCircle(x,y,sc*.07,P((255,120,140),.8*b))
        elif KIND=='nose' and -.15<u<1.3: 
            for z in(0,.18):
                if u>z: q=u-z; c.drawCircle(x,y,6+q*sc*.24,P(WHITE,.8*a*max(0,1-q/1.1),max(1.5,sc*.006)))
            if u<.6: q=float(ease((u+.15)/.15)); c.drawLine(x+(1-q)*60*sc/600,y-(1-q)*60*sc/600,x+sc*.32,y-sc*.32,P(WHITE,.85*a*min(1,(.6-u)/.15),max(1.5,sc*.006)))
    def at_nose(s,cam,sc,ox,oy,k): 
        p=np.array(XY[k]) if KIND!='tap' else R.at(R.c,E[k]); return ox+(p[0]-cam[0])*sc,oy-(p[1]-cam[1])*sc
    def s1(c,t,d):
        s=E0-2.2+t; A=act_(R,s); cam=R.at(R.cam,s); bg(c,cam,t); PL.draw(c,s,620,off=(0,-200),nv=NV,act=A,scale_bar=False,mark=False,trail=6); stim(c,*at_nose(s,cam,620,CX,H/2-200,K['k']),s-E0,620)
        shade(c,1000,1120); cells_strip(c,A,t); top(c); cap(c,K['c0'],1-fade(t,3.6,99,.25)); cap(c,'It backs away.',fade(t,3.9,d+1,.25))
    def s2(c,t,d):
        s=E0-.05+(t/FF if t<sw+1.4 else (sw+1.4)/FF+(t-sw-1.4)/3); A=act_(R,s); a=fade(t,0,d,.35); bg(c,R.at(R.cam,s),t+7); z=1.6; cy=1000; tf=K['first'][3]*FF+.05*FF+.15 if FF<40 else 1.2; ta=(R.t[int(np.flatnonzero((R.t>=E0-.03)&(R.cells[:,CMD[:2]].mean(1)>.5))[0])]-E0+.05)*FF+.15
        c.save(); c.translate(CX-60,cy); c.rotate(90); S=NV.draw(c,A,.3*math.sin(t*.3),0,0,z,a=a,hi=set(FC) if t<ta else set(FC+CMD)); c.restore(); Q=lambda n:(CX-60-float(S[R.ix[n]][1]),cy+float(S[R.ix[n]][0]))
        f0=K['first']; up=f0[0]!='ALML'
        for n,l,dy,b in(('AVAL','AVA: back up',90 if up else -26,fade(t,ta,d+9,.25)),('AVDL','AVD: back up',168 if up else 52,fade(t,ta,d+9,.25)),(f0[0],f0[1],f0[2]-26 if up else f0[2],fade(t,tf,d+9,.25))):
            p=Q(n); lx,ly=770,p[1]+dy; c.drawLine(p[0],p[1],lx-14,ly-10,P(WHITE,.55*b*a,2)); text(c,l,lx,ly,34,a=b*a)
        top(c,a,f'Simulated worm, {FF} times slower' if t<sw+1.4 else 'Simulated worm, 3 times slower'); cred(c,a,1680); x=max(ta,2.6)
        cap(c,K['c1'],fade(t,.2,x,.2),y=290,size=58); cap(c,'The back-up cells follow in under a tenth of a second.' if KIND=='tap' else 'Then the back-up cells.',fade(t,x+.1,d,.2),y=290,size=58)
    def s3(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+15); u=-1+(t%6.2)
        for k,e in enumerate(E):
            x=36+(k%3)*340; y=470+(k//3)*340; panel(c,x,y,328,326,a); d_,pre=D[k]; odd=pre<.05 and KIND in('tap','nose'); s=e+u; cam=R.at(R.cam,e+1.2)
            q=Plate(R,x+1,y+1,326,324); q.draw(c,s,205,nv=NV,act=act_(R,s),a=a*(.5 if odd else 1),trail=5,scale_bar=False,mark=False,cam=cam)
            c.save(); c.clipRect(skia.Rect(x,y,x+328,y+326)); stim(c,*at_nose(s,cam,205,x+164,y+163,k),u,205,a); c.restore()
            text(c,str(k+1),x+16,y+38,28,a=a); text(c,'was backing up' if odd else f'{d_:.1f} mm back',x+312,y+308,27,color=(200,210,226) if odd or d_<.1 else ORANGE,a=float(ease((u-1.4)/.6))*a if t<5.2 else a,align='r')
        top(c,a); w={'nose':'touches'}.get(KIND,K['one']+('es' if KIND=='light' else 's'))
        if KIND in('tap','nose'): cap(c,f'{len(E)} {w}, {sum(1 for d_,p in D if p>=.05 and d_>.1)} back-ups.',fade(t,.1,d,.25)); text(c,f'Number {1+[p<.05 for _,p in D].index(True)} came while it was already backing up.',CX,1530,30,color=(200,210,226),a=a*fade(t,1.,d+9,.4),align='c',w='Medium')
        else: cap(c,f'All {len(E)} {w}, side by side.',fade(t,.1,d,.25))
    SC=[(s1,6.6,[(.15,K['v0']),(4.0,'It backs away.')]),(s2,6.8,[(.15,K['s1'])]),(s3,5.4,[(.2,K['v3'])]),(endcard(R,E0+6,f"It backs up after about {K['pct']} of {K['w']}.",'That is over 20 test runs.'),5.2,[(.2,f"Across twenty test runs, it backed up after {K['pc']} of {K['w']}.")])]
    HITS=[(0,2.2),(1,.05*FF)] if KIND in('tap','nose') else [(0,2.2)]
HITS=globals().get('HITS',[])
if KIND in('turn','backup','speed','straight','poop','cells'):
    R=Rec(BARE); NV=Nerves(R.names); G=R.group; PL=Plate(R,0,0,W,H); SMV=np.convolve(R.v,np.ones(20)/20,'same')
    def twolanes(c,s,S0,span,rows,y=1360):
        i=(R.t>=S0-.1)&(R.t<=s); x0,w=300,620
        for k,(l,cc,C) in enumerate(rows):
            b=y+k*92+60; text(c,l,x0-22,b-14,31,a=.95,align='r'); c.drawLine(x0,b,x0+w,b,P(GRAY,.4,1)); v=np.convolve(np.pad(R.cells[i][:,cc].mean(1),6,'edge'),np.ones(13)/13,'valid'); X=x0+(R.t[i]-S0)/span*w
            if len(v)>2: p=skia.Path(); p.moveTo(x0,b); [p.lineTo(float(X[m]),float(b-v[m]*58)) for m in range(len(v))]; p.lineTo(float(X[-1]),b); p.close(); c.drawPath(p,P(C,.55))
    def pathview(c,a0,a1,u,a,cy=900,size=760,lw=7,start=True):
        i,j=R.t.searchsorted([a0,a1]); p=R.c[i:j:3]; sm=SMV[i:j:3]; o=(p.min(0)+p.max(0))/2; q=size/np.ptp(p,axis=0).max(); X=np.stack([CX+(p[:,0]-o[0])*q,cy-(p[:,1]-o[1])*q],1); n=max(2,int(len(X)*u))
        for k in range(1,n): c.drawLine(*map(float,X[k-1]),*map(float,X[k]),P(ORANGE if sm[k]<-.03 else TEAL,a,lw))
        c.drawCircle(*map(float,X[0]),13,P(WHITE,a)); c.drawCircle(*map(float,X[n-1]),10,P(GOLD,a)); 
        if start: text(c,'start',float(X[0][0])+30,float(X[0][1])+10,36,a=a)
        return q
    def legend(c,a,y=1440): text(c,'forward',CX-160,y,38,color=TEAL,a=a,align='c',w='Bold'); text(c,'backward',CX+160,y,38,color=ORANGE,a=a,align='c',w='Bold')
    ROWS=[('Forward cells',G('AVB'),TEAL),('Back-up cells',G('AVA'),ORANGE)]
if KIND in('turn','backup'):
    S0,L1=(117.6,19.4) if KIND=='turn' else (288.7,11.5); T1=[('Nothing touched it.',0,2.9),('It stops and backs up.',5.,9.6),('Then it turns around.',12.8,15.8),('And heads back.',16.1,99)] if KIND=='turn' else [('Nothing touched it.',0,4.6),('It backs up on its own.',5.1,99)]
    def s1(c,t,d):
        s=S0+t; A=act_(R,s); bg(c,R.at(R.cam,s),t); PL.draw(c,s,430 if KIND=='turn' else 560,off=(0,-250),nv=NV,act=A,scale_bar=False,trail=22); shade(c,960,1060); cells_strip(c,A,t,cy=1130); top(c); twolanes(c,s,S0,L1,ROWS)
        for l,x,y in T1: cap(c,l,(1-fade(t,y,99,.25)) if x==0 else fade(t,x,y,.25))
    def s2(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+19); pathview(c,*((S0-1,S0+19) if KIND=='turn' else (180,300)),float(ease(t/2.6)),a,lw=7 if KIND=='turn' else 5); legend(c,a)
        cap(c,'Its path from above.' if KIND=='turn' else 'Two minutes of its path.',a); top(c,a,'Simulated worm, 20 seconds of crawling' if KIND=='turn' else 'Simulated worm, 2 minutes of crawling')
    if KIND=='turn': SC=[(s1,L1,[(.2,'Nothing touched this simulated worm.'),(5.1,'It stops, and backs up.'),(12.9,'Then it turns around,'),(16.2,'and heads back the way it came.')]),(s2,3.6,[(.2,'Here is its path from above.')]),(endcard(R,146,'We don\u2019t count turning as an ability.','This is one moment. Over many tests, it turns no more after a back-up than at any other time.'),5.2,[(.2,'This is one moment. Over many tests, it turns no more after a back-up than at any other time. So we do not count turning as an ability.')])]
    else: SC=[(s1,L1,[(.2,'Nothing touched this simulated worm.'),(5.1,'It backs up on its own. The forward cells go quiet, and the back-up cells switch on.')]),(s2,4.6,[(.2,'Two minutes from above. Orange is where it moved backward.')]),(endcard(R,146,'It backs up about 3 times a minute.','On an empty plate, in all 20 test runs.'),5.2,[(.2,'It backs up about three times a minute, in all twenty test runs.')])]
if KIND=='speed':
    S0=146.6; C0=None
    def s1(c,t,d):
        s=S0+t; A=act_(R,s); bg(c,R.at(R.cam,s),t); cam=R.at(R.cam,s); PL.draw(c,s,430,off=(0,-250),nv=NV,act=A,scale_bar=False,trail=22)
        for k in range(int(cam[0]*1)-3,int(cam[0])+5):
            x=CX+(k-cam[0])*430; c.drawLine(x,430,x,960,P(TEAL,.16,2))
        for k in range(int(cam[1])-3,int(cam[1])+4):
            y=H/2-250-(k-cam[1])*430
            if 430<y<960: c.drawLine(0,y,W,y,P(TEAL,.16,2))
        shade(c,960,1060); cells_strip(c,A,t,cy=1130); top(c); i,j=R.t.searchsorted([S0,s]); m=np.linalg.norm(np.diff(R.cam[i:j+1:8],axis=0),axis=1).sum() if j>i+8 else 0
        text(c,f'{m:.1f} mm',CX,1470,110,color=GOLD,align='c',w='Bold',disp=True); text(c,f'in {t:.1f} seconds. Each square is 1 mm.',CX,1530,34,align='c',w='Medium'); cap(c,'How fast does it crawl?',1-fade(t,3.8,99,.25)); cap(c,'This is real speed.',fade(t,4.1,d+1,.25))
    def s2(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+9); top(c,a,'Forward speed, millimeters a second'); cap(c,'About twice as fast as a real worm.',a,y=310,size=62); u=float(ease((t-.4)/1.3))
        for y,l,v,C in((640,'This simulated worm',.37,GOLD),(920,'A real worm, about',.185,TEAL)): text(c,l,110,y,44,a=a); c.drawRoundRect(skia.Rect(110,y+34,110+1650*v*u,y+114),20,20,P(C,.9*a)); text(c,f'{v:.2f}' if v==.37 else 'half that',130+1650*v*u,y+92,52,color=C,a=a*u,w='Bold')
    SC=[(s1,8.,[(.2,'How fast does this simulated worm crawl?'),(4.1,'This is real speed. Each square is one millimeter.')]),(s2,6.5,[(.2,'On average, about zero point three seven millimeters a second. That is about twice as fast as a real worm.')]),(endcard(R,170,'It met our speed mark in all 20 test runs.','The mark averages in back-ups and slow moments.'),5.2,[(.2,'It met our speed mark in all twenty test runs, back-ups and slow moments included.')])]
if KIND=='straight':
    cr=np.load(r_+'bare_plate_crowd.npz'); MM=cr['all_mid']*float(cr['all_mid_scale'])+float(cr['all_mid_offset']); S0=146.6
    def s1(c,t,d):
        s=S0+t; A=act_(R,s); bg(c,R.at(R.cam,s),t); PL.draw(c,s,430,off=(0,-250),nv=NV,act=A,scale_bar=False,trail=22); shade(c,960,1060); cells_strip(c,A,t,cy=1130); top(c); twolanes(c,s,S0,d,ROWS); cap(c,'Where is it going?',a=1-fade(t,3.9,99,.25)); cap(c,'All that swinging still gets it somewhere.',fade(t,4.2,d+1,.25),y=310,size=62)
    def s2(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+9); u=float(ease(t/3.2)); k1=1800+int(1200*u); cy=960; q=26
        for w in range(24):
            p=MM[1200:1200+int(300*u)+2:3,w]-MM[1200,w]; h=skia.Path(); h.moveTo(CX,cy); [h.lineTo(float(CX+x*q*1.6),float(cy-y*q*1.6)) for x,y in p]; c.drawPath(h,P(TEAL if w else GOLD,.8*a,3.4 if w else 6)); c.drawCircle(float(CX+p[-1][0]*q*1.6),float(cy-p[-1][1]*q*1.6),6,P(WHITE,a))
        c.drawCircle(CX,cy,12,P(WHITE,a)); c.drawLine(CX-104,1620,CX+104,1620,P(WHITE,.8*a,4)); text(c,'5 mm, about 5 body lengths',CX,1600,30,a=a,align='c',w='Medium'); cap(c,'24 worms, 30 seconds, all from one point.',a,y=310,size=60); top(c,a,'24 simulated worms, paths lined up at the start')
    SC=[(s1,9.,[(.2,'Where is this simulated worm going?'),(4.2,'Its body swings from side to side, and it still gets somewhere.')]),(s2,5.4,[(.2,'Here are twenty-four worms over thirty seconds. They curve, they loop, and they spread out.')]),(endcard(R,170,'About as direct as a real worm.','It crawls 4 mm to end up about 1 mm from its start, in all 20 test runs.'),5.6,[(.2,'It crawls about four millimeters to end up one from its start. That is in the range we set from recordings of real worms, in all twenty test runs.')])]
if KIND=='poop':
    ON=[.05,44.65,91.65,138.65,185.68,232.68,279.7,326.7]; S0=138.65-3; DV=[R.ix['DVB'],R.ix['AVL']]
    def s1(c,t,d):
        s=S0+t; A=act_(R,s); bg(c,R.at(R.cam,s),t); PL.draw(c,s,560,off=(0,-250),nv=NV,act=A,scale_bar=False,trail=8); shade(c,960,1060); S=cells_strip(c,A,t,cy=1130); top(c); b=fade(t,2.9,5.2,.2); p=S[DV[0]]; c.drawCircle(float(p[0]),float(p[1]),46,P(GOLD,b,4)); text(c,'DVB',float(p[0])-70,float(p[1])-62,34,color=GOLD,a=b,align='c')
        cap(c,'Even a simulated worm has to go.',1-fade(t,2.8,99,.2),y=310,size=62); cap(c,'This is the moment.',fade(t,3.,d+1,.2),y=330,size=64)
    def s2(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+9); top(c,a,'Six minutes of the DVB cell'); cap(c,'Every 47 seconds.',a); u=float(ease(t/3.)); x0,w=90,900
        for k in range(3):
            y=720+k*250; c.drawLine(x0,y,x0+w,y,P(GRAY,.5*a,2)); text(c,f'minutes {2*k} to {2*k+2}',x0,y+52,30,color=(200,210,226),a=a,w='Medium')
            for o in ON:
                if 120*k<=o<120*(k+1) and o<360*u+1: x=x0+(o-120*k)/120*w; c.drawLine(x,y,x,y-130,P(GOLD,a,9)); c.drawCircle(x,y-130,14,P(GOLD,a)); c.drawCircle(x,y-130,34,P(GOLD,.35*a,blur=14))
    SC=[(s1,6.8,[(.2,'Even a simulated worm has to go.'),(3.1,'This is the moment. The cell lighting up is called D V B.')]),(s2,5.,[(.2,'It happens every forty-seven seconds.')]),(endcard(R,170,'Yes, we tested that too.','It passed in all 20 test runs.'),4.,[(.2,'Yes, we tested that too. It passed in all twenty test runs.')])]
if KIND=='cells':
    S0=116.; TT=24.
    def s1(c,t,d):
        s=S0+t; A=act_(R,s); bg(c,(t*2,0),t); z=1.55; cy=1035; c.save(); c.translate(CX-60,cy); c.rotate(90); NV.draw(c,A,2*math.pi*t/d,0,0,z,dim=.2); c.restore()
        panel(c,700,1010,330,330,1.); q=Plate(R,701,1011,328,328); q.draw(c,s,215,nv=NV,act=A,trail=8,scale_bar=False); text(c,'the worm, same moment',865,1376,25,color=(200,210,226),a=.95,align='c',w='Medium'); top(c); text(c,str(int((A>.35).sum())),865,900,84,color=GOLD,align='c',w='Bold',disp=True); text(c,'cells active now',865,944,27,align='c',w='Medium')
        for l,x,y in(('This is a whole nervous system.',0,3.7),('All 302 nerve cells of one tiny worm.',3.9,7.4),('Gold means active, straight from the simulation.',7.6,12.),('Together they move this worm.',12.2,17.6),('github.com/fbobe321/voyager',17.8,99)): cap(c,l,(1-fade(t,y,99,.2)) if x==0 else fade(t,x,y,.2),y=285,size=54)
        cred(c,1.)
    SC=[(s1,TT,[(.2,'This is a whole nervous system.'),(3.9,'All three hundred and two nerve cells of one tiny worm.'),(7.7,'Gold means a cell is active, straight from the simulation.'),(12.3,'Together they move the worm you see here.'),(18.,'The code is open. The link is in the description.')])]
if KIND in('slow','eat','search'):
    FQ=[r_+f'food_worm2_part{k}of3.npz' for k in(1,2,3)]; R=Rec(FQ); NV=Nerves(R.names); G=R.group; PL=Plate(R,0,0,W,H); zz=[np.load(f) for f in FQ]; PUMP=np.concatenate([z['film_pump'].astype(float) for z in zz]); SMV=np.convolve(R.v,np.ones(20)/20,'same')
    pm=np.load(r_+'food_worm2_plate.npz'); LAWN=pm['plate_end' if KIND=='search' else 'plate_start'][5].astype(float); LAWN=np.tanh(2*LAWN); FC_=(150,190,120)
    q=np.zeros((128,128,4),np.uint8); q[...,:3]=FC_; q[...,3]=(255*LAWN).T[::-1]; q[...,:3]=(q[...,:3]*(q[...,3:]/255.)).astype(np.uint8); LIMG=skia.Image.fromarray(np.ascontiguousarray(q),skia.kRGBA_8888_ColorType,skia.kPremul_AlphaType)
    def food(c,cam,sc,ox,oy,a):          # this worm's own food, from its own plate map
        x0,y0=ox-cam[0]*sc,oy-(50-cam[1])*sc; c.drawImageRect(LIMG,skia.Rect(0,0,128,128),skia.Rect(x0,y0,x0+50*sc,y0+50*sc),skia.SamplingOptions(skia.CubicResampler.Mitchell()),skia.Paint(Alphaf=.42*a))
    def scene(c,t,s,sc,oy,trail=22,a=1.):
        A=act_(R,s); cam=R.at(R.cam,s); bg(c,cam,t); food(c,cam,sc,CX,H/2+oy,a); PL.draw(c,s,sc,off=(0,oy),nv=NV,act=A,scale_bar=False,trail=trail,a=a); c.drawRect(skia.Rect(0,0,W,420),skia.Paint(Shader=skia.GradientShader.MakeLinear([(0,150),(0,420)],[col((5,9,20),.55),col((5,9,20),0)]))); return A
    def lanes(c,s,S0,span,rows,y=1360):
        i=(R.t>=S0-.1)&(R.t<=s); x0,w=330,600
        for k,(l,v0,C) in enumerate(rows):
            b=y+k*92+60; text(c,l,x0-22,b-14,31,a=.95,align='r'); c.drawLine(x0,b,x0+w,b,P(GRAY,.4,1)); v=np.convolve(np.pad(v0[i],6,'edge'),np.ones(13)/13,'valid'); X=x0+(R.t[i]-S0)/span*w
            if len(v)>2: p=skia.Path(); p.moveTo(x0,b); [p.lineTo(float(X[m]),float(b-v[m]*58)) for m in range(len(v))]; p.lineTo(float(X[-1]),b); p.close(); c.drawPath(p,P(C,.55))
    def going(s): return float(np.linalg.norm(R.at(R.cam,min(600,s+1.))-R.at(R.cam,s-1.)))/2      # how fast it travels, over 2 seconds
    def bars2(title,note,rows,fmt,mx):
        def f(c,t,d):
            a=fade(t,0,d,.4); bg(c,(0,0),t+9); top(c,a,note); cap(c,title,a,y=310,size=62); u=float(ease((t-.4)/1.3))
            for y,(l,v,C) in zip((640,920),rows): text(c,l,110,y,44,a=a); c.drawRoundRect(skia.Rect(110,y+34,110+mx*v*u,y+114),20,20,P(C,.9*a)); text(c,fmt.format(v+1e-6),130+mx*v*u,y+92,52,color=C,a=a*u,w='Bold')
        return f
    CR=lambda p:R.cells[:,G(p)].mean(1); PICK='We picked this worm because it finds food. 29 of 48 did.'
if KIND=='slow':
    S0=133.
    def s1(c,t,d):
        s=S0+t; A=scene(c,t,s,430,-250); shade(c,960,1060); cells_strip(c,A,t,cy=1130); top(c); text(c,PICK,CX,248,27,color=(170,184,206),align='c',w='Medium'); lanes(c,s,S0,d,[('Food cells',CR('CEP,ADE'),GOLD),('Forward cells',CR('AVB'),TEAL)]); g=np.mean([going(s-x) for x in(0,.3,.6)])
        text(c,f'{g:.2f} mm a second',CX,1585,48,color=GOLD,align='c',w='Bold'); cap(c,'It crawls toward food.',1-fade(t,3.9,99,.25)); cap(c,'It reaches food.',fade(t,4.2,6.9,.25)); cap(c,'And it slows down.',fade(t,7.2,d+1,.25))
    SC=[(s1,11.5,[(.2,'This simulated worm is hungry, and food is close.'),(4.1,'It reaches the food, and it slows down. The cells that feel food switch on, and the forward cells go quiet.')]),(bars2('Three quarters slower on food.','Average speed over 20 test runs, millimeters a second',[('Off food',.193,TEAL),('On food',.045,GOLD)],'{:.2f}',3400),5.5,[(.2,'Over twenty test runs, it moved about three quarters slower on food than off it.')]),(endcard(R,250,'It slowed down on food in all 20 test runs.','Slowing keeps it where the food is.'),5.,[(.2,'It slowed down on food in all twenty test runs.')])]
if KIND=='eat':
    S0=133.; TH=[i for i,n in enumerate(R.names) if n[:2] in('M1','M2','M3','M4','M5','MC','MI','I1','I2','I3','I4','I5','I6') or n[:3]=='NSM']; KEY=G('MC,M3,M4')
    def s1(c,t,d):
        s=S0+t; A=scene(c,t,s,430,-330); shade(c,860,960); top(c); text(c,PICK,CX,248,27,color=(170,184,206),align='c',w='Medium')
        c.save(); c.clipRect(skia.Rect(0,900,W,1330)); ro=.3*math.sin(t*.35); S=NV._paths(ro)[2]*5.2+np.array([285*5.2,0.]); mx,my=np.mean([S[k] for k in KEY],axis=0)[:2]; S=NV.draw(c,A,ro,CX-float(mx),1125-float(my),5.2,focus=-285,hi=set(TH))
        for n,lx,ly in(('MCL',250,1010),('M3L',830,1010),('M4',900,1312)): p=S[R.ix[n]]; c.drawLine(lx,ly-12+(14 if ly<1100 else -14),float(p[0]),float(p[1]),P(WHITE,.5,2)); text(c,n.rstrip('L'),lx,ly,34,align='c')
        c.restore(); text(c,'Nerve cells of the throat, close up. Gold = active now',CX,1372,30,color=(210,218,232),a=.95,align='c',w='Medium'); text(c,'Cell shapes: OpenWorm. The layout is for display.',CX,1408,23,color=(170,184,206),a=.85,align='c',w='Medium')
        lanes(c,s,S0,d,[('Throat cells',R.cells[:,KEY].mean(1),GOLD),('Pumping',PUMP,ORANGE)],y=1425); cap(c,'Its throat pumps slowly.',1-fade(t,4.4,99,.25)); cap(c,'On food, it pumps hard.',fade(t,4.7,d+1,.25))
    SC=[(s1,11.5,[(.2,'This simulated worm is about to reach food. Its throat pumps slowly.'),(4.7,'Now it is on food. The nerve cells of its throat switch on, and the throat pumps hard.')]),(bars2('Almost 3 times as hard on food.','How hard the throat pumps, 0 to 1, over 20 test runs',[('Off food',.285,TEAL),('On food',.791,GOLD)],'{:.2f}',980),5.5,[(.2,'Over twenty test runs, the throat pumped almost three times as hard on food as off it.')]),(endcard(R,250,'It ate in all 20 test runs.','Three kinds of cells drive the pump: MC, M3 and M4.'),5.,[(.2,'It ate in all twenty test runs.')])]
if KIND=='search':
    S0=426.4
    def s1(c,t,d):
        s=S0+t; A=scene(c,t,s,400,-250,trail=20); shade(c,960,1060); cells_strip(c,A,t,cy=1130); top(c); text(c,PICK,CX,248,27,color=(170,184,206),align='c',w='Medium'); lanes(c,s,S0,d,[('Food cells',CR('CEP,ADE'),GOLD),('Back-up cells',CR('AVA'),ORANGE)]); cap(c,'It leaves the food.',1-fade(t,4.2,99,.25)); cap(c,'And it keeps creeping backward.',fade(t,4.5,d+1,.25))
    def s2(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+19); i,j=R.t.searchsorted([426,600]); p=R.c[i:j:3]; sm=SMV[i:j:3]; o=(p.min(0)+p.max(0))/2; q=760/np.ptp(p,axis=0).max(); cy=900; food(c,o,q,CX,cy,a); X=np.stack([CX+(p[:,0]-o[0])*q,cy-(p[:,1]-o[1])*q],1); n=max(2,int(len(X)*float(ease(t/3.4)))); shade(c,1400,1500)
        for k in range(1,n): c.drawLine(*map(float,X[k-1]),*map(float,X[k]),P(ORANGE if sm[k]<-.03 else TEAL,a,5))
        c.drawCircle(*map(float,X[0]),13,P(WHITE,a)); text(c,'left food here',float(X[0][0])+26,float(X[0][1])+10,32,a=a); c.drawCircle(*map(float,X[n-1]),10,P(GOLD,a)); text(c,'forward',CX-160,1480,38,color=TEAL,a=a,align='c',w='Bold'); text(c,'backward',CX+160,1480,38,color=ORANGE,a=a,align='c',w='Bold'); cap(c,'Back and forth, as if looking for it.',a,size=62); top(c,a,'Simulated worm, the next 3 minutes')
    SC=[(s1,12.,[(.2,'This simulated worm was on food. Now it leaves.'),(4.6,'The food cells go quiet, but the back-up cells stay on. It crept backward for most of its meal, and it keeps going.')]),(s2,5.,[(.2,'Here are the next three minutes from above. Orange is backward.')]),(bars2('More back-ups after losing food.','Back-ups a minute, over 20 test runs',[('Worms that just left food',4.74,ORANGE),('Worms that never found any',3.08,TEAL)],'{:.1f}',150),6.,[(.2,'Worms that just left food back up almost five times a minute. Worms that never found any, about three.')]),(endcard(R,300,'It met our mark in 14 of 20 test runs.','One of the two abilities we are still working on.'),5.4,[(.2,'It met our mark in fourteen of twenty test runs. We are still working on this one.')])]
SENSE=dict(
 food=dict(f='food_hungry_',lv='food',fr='food_hungry',v=['Forty-eight hungry simulated worms, each alone on its own plate.','They follow the smell of food. Gold means on food.','Same worms, but with all smells taken away.','With smell, they spent twenty-three percent of the last five minutes on food. Without it, eleven.'],c=['48 hungry worms. Each alone on its own plate.','They follow the smell. Gold = on food.','Same worms, but all smells taken away.'],big='Smell doubled their time on food.',sm='One run of 48 worms. It met our mark in all 20 test runs.',v4='In all twenty test runs, it met our mark for finding food by smell.'),
 salt=dict(f='salt_warmth_',lv='salt',v=['Forty-eight simulated worms, each on its own plate with a patch of salt.','They climb toward it. Gold means saltier.','Same worms, but the salt sense is switched off.','With it, they end up in far saltier places.'],c=['48 worms. Each plate has a salty spot.','They climb toward it. Gold = saltier.','Same worms, salt sense switched off.'],big='They find the salt.',sm='One run of 48 worms. It met our mark in all 20 test runs.',v4='It met our mark in all twenty test runs.',y='Average salt at the nose',gold=1),
 warm=dict(f='salt_warmth_',lv='temperature',v=['Forty-eight simulated worms, on plates that are warmer on one side.','They drift toward the cooler side. Orange is warmer, blue is cooler.','Same worms, but the temperature sense is switched off.','The difference is small, about a quarter of a degree.'],c=['48 worms. Each plate is warmer on one side.','They drift to the cooler side. Blue = cooler.','Same worms, temperature sense switched off.'],big='They drift toward the cool side.',sm='One run of 48 worms. It met our mark in all 20 test runs.',v4='It met our mark in all twenty test runs.',y='Average temperature at the nose, in °C'),
 co2=dict(f='co2_',lv='CO2',v=['Forty-eight simulated worms, each on a plate with a source of carbon dioxide.','They move away from it. Orange means more gas.','Same worms, but that sense is switched off.','Without it, they stay in the gas much longer.'],c=['48 worms. Each plate has a CO2 source.','They move away from it. Orange = more gas.','Same worms, CO2 sense switched off.'],big='They get away from the gas.',sm='One run of 48 worms. It met our mark in all 20 test runs.',v4='It met our mark in all twenty test runs.',y='Average CO2 at the nose'),
 scent=dict(f='scent_',lv='scent',v=['Forty-eight simulated worms, each on a plate that smells of other worms.','They leave the scent behind. Orange means a stronger scent.','Same worms, but that sense is switched off.','Without it, they stay near the scent longer.'],c=['48 worms. Each plate smells of other worms.','They leave it behind. Orange = stronger.','Same worms, that sense switched off.'],big='They avoid the scent of other worms.',sm='One run of 48 worms. It met our mark in all 20 test runs.',v4='It met our mark in all twenty test runs.',y='Average scent at the nose'))
if KIND in SENSE:
    K=SENSE[KIND]; dd=[np.load(r_+K['f']+k+'crowd.npz') for k in('','compare_')]; M=[x['all_mid']*float(x['all_mid_scale'])+float(x['all_mid_offset']) for x in dd]; q_=[str(x) for x in dd[0]['level_names']].index(K['lv']); LV=[x['nose_levels'].astype(float)[...,q_] for x in dd]
    F=[x>.22 for x in LV]; R=Rec([r_+f'food_hungry_part{k}of3.npz' for k in(1,2,3)]) if KIND in('food','salt','warm') else Rec(r_+f'{KIND}_part1of3.npz'); NV=Nerves(R.names); PL=Plate(R,0,0,W,H); SH=[f[300:].mean() for f in F]; EV=int(F[0].any(0).sum())
    BLUE=(110,170,255); HOT=ORANGE
    hi_=np.percentile(LV[0],99) if KIND=='salt' else np.percentile(LV[1],90)
    def lev(g,k,w):                      # (color, strength 0 to 1) for one second of one worm
        v=LV[g][k,w]
        if KIND=='food': return (GOLD,1.) if v>.22 else (TEAL,0.)
        if KIND=='warm': z=np.clip((v-20)/.8,-1,1); return (HOT if z>0 else BLUE,abs(z))
        z=np.clip(v/hi_,0,1)**.6; return (GOLD if KIND=='salt' else HOT,float(z))
    def mixc(C,z,B=TEAL): return tuple(b*(1-z)+k*z for b,k in zip(B,C))
    PRE=[[[lev(g,k,w) for k in range(600)] for w in range(48)] for g in(0,1)]
    def grid(c,g,s,x0,y0,cw,n,a,lw=2.2):
        i=max(1,int(s*10)); m=M[g][:i:20]; k1=min(599,int(s))
        for w in range(48):
            x,y=x0+(w%n)*cw,y0+(w//n)*cw; c.drawRoundRect(skia.Rect(x+3,y+3,x+cw-3,y+cw-3),8,8,P((14,28,54),.8*a)); q=np.stack([x+3+np.clip(m[:,w,0]/50,0,1)*(cw-6),y+3+(1-np.clip(m[:,w,1]/50,0,1))*(cw-6)],1); pp={}
            for k in range(1,len(q)):
                C,z=PRE[g][w][min(599,2*k)]; key=(C,round(z*5)); p=pp.setdefault(key,skia.Path()); p.moveTo(*map(float,q[k-1])); p.lineTo(*map(float,q[k]))
            B=TEAL if KIND!='warm' else (150,160,180)
            for (C,z),p in sorted(pp.items(),key=lambda v:v[0][1]): c.drawPath(p,P(mixc(C,z/5,B),(.6+.4*z/5)*a,lw*(1+1.2*z/5)))
            C,z=PRE[g][w][k1]; h=z>.5; c.drawCircle(*map(float,q[-1]),lw*(2.2+1.2*z),P(mixc(C,z,WHITE),a))
            if h: c.drawCircle(*map(float,q[-1]),lw*7,P(C,.45*z*a,blur=lw*3))
    def s1(c,t,d):
        bg(c,(0,0),t); s=min(600,max(1,(t-.6)*600/(d-1.9))); a=1-fade(t,d-.3,99,.3); grid(c,0,s,39,520,167,6,a); text(c,f'{int(s)//60}:{int(s)%60:02d} of 10:00',CX,475,40,color=TEAL,a=a,align='c',w='Bold'); top(c,a,f'48 simulated worms, about {600/(d-1.9):.0f} times faster'); x=globals()['OFF2']
        cap(c,K['c'][0],1-fade(t,x-.2,99,.2),y=290,size=58); cap(c,K['c'][1],fade(t,x,99 if KIND!='food' else d-3.,.2),y=290,size=58)
        if KIND=='food': cap(c,f'{EV} of 48 found some.',fade(t,d-2.8,d,.2),y=330,size=66)
    def s2(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t+14); s=min(600,60+t*600/4.6); top(c,a,'Same worms, same plates, about 130 times faster'); cap(c,K['c'][2],a,y=290,size=58); L=('with smell','no smells') if KIND=='food' else ('sense on','sense off')
        for g,x in((0,30),(1,555)): grid(c,g,s,x,560,82,6,a,1.4); text(c,L[g],x+246,530,40,a=a,align='c',w='Bold')
        if KIND=='food':
            for g,x in((0,30),(1,555)): text(c,f'{100*SH[g]:.0f}%',x+246,1345,110,color=GOLD if g==0 else (200,210,226),a=a*float(ease((t-3.2)/.8)),align='c',w='Bold',disp=True)
            text(c,'of the last 5 minutes spent on food',CX,1410,38,a=a*fade(t,3.4,99,.4),align='c',w='Medium')
        else:                            # measured averages over the ten minutes
            x0,y0,w,h=120,1310,840,250; Y=[np.convolve(np.pad(v.mean(1),20,'edge'),np.ones(41)/41,'valid') for v in LV]; lo=0 if KIND!='warm' else 19.8; up=max(y.max() for y in Y)*1.04 if KIND!='warm' else 20.3; k=max(2,int(s)); text(c,K['y'],x0,y0-18,32,a=a,w='Medium'); c.drawLine(x0,y0+h,x0+w,y0+h,P(GRAY,.6*a,2)); text(c,'0',x0,y0+h+38,26,color=(200,210,226),a=a,w='Medium'); text(c,'10 minutes',x0+w,y0+h+38,26,color=(200,210,226),a=a,w='Medium',align='r')
            if KIND=='warm':
                for v in(19.8,20.0,20.2): yy=y0+h-(v-lo)/(up-lo)*h; c.drawLine(x0,yy,x0+w,yy,P(GRAY,.3*a,1)); text(c,f'{v:.1f}',x0-12,yy+9,24,color=(200,210,226),a=a,align='r',w='Medium')
            for g,C in((1,(190,200,216)),(0,GOLD)):
                p=skia.Path(); X=x0+np.arange(k)/600*w; V=y0+h-(Y[g][:k]-lo)/(up-lo)*h; p.moveTo(float(X[0]),float(V[0])); [p.lineTo(float(X[m]),float(V[m])) for m in range(1,k)]; c.drawPath(p,P(C,a,6)); text(c,'on' if g==0 else 'off',float(X[-1])+14,float(V[-1])+10,32,color=C,a=a,w='Bold')
    SC=[(s1,11. if KIND!='food' else 13.5,[(.2,K['v'][0]),('+.35',K['v'][1])]),(s2,8.,[(.2,K['v'][2]),('+.4',K['v'][3])]),(endcard(R,100,K['big'],K['sm']),5.4,[(.2,K['v4'])])]
if KIND=='score':
    R=Rec(BARE); NV=Nerves(R.names); PL=Plate(R,0,0,W,H)
    AB=['speed','straight course','back-up','nose touch','tap','harmful chemical','light','food by smell','slowing on food','eating','search after food','defecation','salt','temperature','CO2','scent of other worms']
    MISS={7101:['harmful chemical'],7102:['nose touch'],7103:['nose touch'],7105:['nose touch'],7107:['search after food','nose touch'],7109:['light'],7111:['nose touch'],7112:['search after food','nose touch'],7114:['nose touch'],7115:['nose touch'],7116:['search after food'],7117:['search after food'],7119:['search after food'],7120:['search after food']}
    CNT={a:sum(a not in MISS.get(k,[]) for k in range(7101,7121)) for a in AB}; assert [CNT[a] for a in AB]==[20,20,20,12,20,19,19,20,20,20,14,20,20,20,20,20]
    LAB={'defecation':'going to the toilet','slowing on food':'slowing on food','CO2':'avoiding CO2','scent of other worms':'avoiding others\u2019 scent','turn':'turning','back-up':'backing up','salt':'finding salt','temperature':'finding cooler spots'}
    def board(c,a,u,hi=None,cols=None):
        for r,ab in enumerate(AB):
            y=520+r*62; k=a*(1. if hi is None or ab in hi else .22); text(c,LAB.get(ab,ab),372,y+10,29,a=k,align='r',w='Medium')
            for q in range(20):
                if q>u*20: break
                ok=ab not in MISS.get(7101+q,[]); x=404+q*27; kk=k*(1. if cols is None or q in cols else .25); (c.drawCircle(x,y,9.5,P(GOLD,kk)) if ok else c.drawCircle(x,y,8.5,P(ORANGE,kk,3)))
            if u>=1: text(c,str(CNT[ab]),1010,y+11,30,color=GOLD if CNT[ab]>14 else ORANGE,a=k,align='r',w='Bold')
    def s1(c,t,d): a=fade(t,-1,d+9,.4); bg(c,(0,0),t); board(c,a,float(min(1,t/(d-1.2)))); top(c,1.,'One dot is one test run. Gold = met our mark'); cap(c,'16 abilities, 20 test runs.',a)
    def s2(c,t,d): bg(c,(0,0),t+7); board(c,1.,1.,['nose touch','search after food'] if t>2.2 else None); top(c,1.,'One dot is one test run. Gold = met our mark'); cap(c,'14 are steady. 2 are not.',fade(t,.05,99,.25))
    def s3(c,t,d): bg(c,(0,0),t+13); board(c,1-fade(t,d-.3,99,.3),1.,None,[q for q in range(20) if 7101+q not in MISS]); top(c,1.,'One dot is one test run. Gold = met our mark'); cap(c,'6 of 20 runs met all 16.',fade(t,.05,99,.25))
    SC=[(s1,6.,[(.2,'We tested this simulated worm twenty times, on sixteen abilities.')]),(s2,6.,[(.2,'Fourteen are steady. Two are not. Nose touch passed twelve times, and search after food fourteen.')]),(s3,4.5,[(.2,'Six of the twenty runs met all sixteen. The average run met about fifteen.')]),(endcard(R,146,'What it can\u2019t do yet','Answer a touch on the tail, turn more after a back-up, rest when full, feel its own body, or learn.'),6.,[(.2,'It still can not answer a touch on the tail well, turn more after a back-up, rest when it is full, feel its own body, or learn.')])]
if KIND[0]=='d' and KIND[1:].isdigit(): exec(open(os.path.dirname(os.path.abspath(__file__))+'/daily.py').read())     # the thirty daily Shorts: d1 to d30
# voices, then the length of every scene from the voice
import hashlib,soundfile as sf
os.makedirs(HOME+'work/voice',exist_ok=True); vf=lambda l:HOME+'work/voice/'+hashlib.md5(l.encode()).hexdigest()[:12]+'.wav'
need=[l for _,_,L in SC for _,l in L if not os.path.exists(vf(l))]
if need:
    from kokoro_onnx import Kokoro
    kk=Kokoro(HOME+'voice-model/kokoro-v1.0.onnx',HOME+'voice-model/voices-v1.0.bin')
    for l in need: a_,sr=kk.create(l,voice='af_heart',speed=1.0,lang='en-us'); sf.write(vf(l),a_,sr)
VO=[]; T0=0.; out=[]
for n_,(f,b,L) in enumerate(SC):
    e_=0
    for o,l in L:
        o=e_+float(o[1:]) if isinstance(o,str) else max(o,e_+.1 if e_ else o); 
        if n_==0 and L.index((o,l) if (o,l) in L else L[-1])==1: OFF2=o
        VO.append((T0+o,vf(l),l)); e_=o+sf.info(vf(l)).duration
    if n_==0: OFF2=VO[min(1,len(VO)-1)][0]
    d=max(b,e_+(.7 if n_==len(SC)-1 else .35)); out.append((T0,T0+d,f)); T0+=d
SC=out; T_END=round(T0*FPS)/FPS; HITS=[SC[k][0]+x for k,x in HITS]+([SC[2][0]+1] if KIND in('tap','nose') else [])
def sound():
    SR=48000; M=HOME+'music/'; rd=lambda f:np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-f','f32le','-ac','2','-ar',str(SR),'-'],capture_output=True).stdout,'f4').reshape(-1,2).astype(float)
    n=int(T_END*SR); th=rd(M+'voyager-theme-sample.mp3')[:n]; bed=np.zeros((n,2)); bed[:len(th)]=th; vo=np.zeros(n); tt=np.arange(n)/SR
    for o,f,_ in VO: a=rd(f)[:,0]; i=int(o*SR); m=min(len(a),n-i); vo[i:i+m]+=a[:m]
    env=np.convolve(np.abs(vo),np.ones(SR//5)/(SR//5),'same'); dk=np.convolve(np.clip(env/.03,0,1),np.ones(SR//3)/(SR//3),'same'); x=bed*(.5*(1-.6*dk)*np.minimum(1,np.minimum(tt/.2,(T_END-tt)/1.6)))[:,None]+vo[:,None]
    q=np.arange(int(.9*SR))/SR; hit=np.sin(2*np.pi*(62*q+18*(1-np.exp(-q*18))/18))*np.exp(-q*6.5)+.18*np.sin(2*np.pi*466.16*q)*np.exp(-q*7)
    if 'SONG' in globals(): x=SONG(n,SR,tt)*(1-.55*dk)[:,None]+vo[:,None]      # this Short brings its own sound
    for o in HITS: i=int(o*SR); m=min(len(hit),n-i); x[i:i+m]+=hit[:m,None]*.4
    sf.write(OUT+'.wav',x/max(1,abs(x).max()/.89),SR)
def frame(n):
    t=n/FPS; sf=skia.Surface(W,H); c=sf.getCanvas()
    for a,b,f in SC:
        if a<=t<b or (f is SC[-1][2] and t>=a): f(c,t-a,b-a); break
    return sf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
def part(z):
    k,a,b=z; f=f'{OUT}.{k}.mp4'
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','medium','-crf','17','-pix_fmt','yuv420p','-threads','1',f],stdin=subprocess.PIPE)
    for n in range(a,b): p.stdin.write(frame(n).tobytes())
    p.stdin.close(); p.wait(); return f
if __name__=='__main__' and len(sys.argv)>3 and sys.argv[3]=='tail':
    old=sys.argv[4]; A0=int(round(SC[-1][0]*FPS)); n=int(round(T_END*FPS)); sound(); q=['-c:v','libx264','-preset','medium','-crf','16','-pix_fmt','yuv420p','-r',str(FPS)]
    if len(SC)>1:
        subprocess.run(['ffmpeg','-v','error','-y','-i',old,'-an','-frames:v',str(A0),*q,OUT+'.h.mp4'],check=True); e=np.linspace(A0,n,5).astype(int)
        with Pool(4) as p: fs=[OUT+'.h.mp4']+p.map(part,[(k,e[k],e[k+1]) for k in range(4)],chunksize=1)
    else: subprocess.run(['ffmpeg','-v','error','-y','-i',old,'-an','-c:v','copy',OUT+'.h.mp4'],check=True); fs=[OUT+'.h.mp4']
    open(OUT+'.txt','w').write(''.join(f"file '{os.path.abspath(f)}'\n" for f in fs)); subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',OUT+'.txt','-i',OUT+'.wav','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-ar','48000','-af','loudnorm=I=-15:TP=-1.5:LRA=11','-movflags','+faststart',OUT],check=True); [os.remove(f) for f in fs+[OUT+'.txt']]
elif __name__=='__main__':
    if len(sys.argv)>3:
        print(KIND,'length',T_END,[(round(a,1),round(b,1)) for a,b,_ in SC],[round(o,1) for o,_,_ in VO])
        for s in ([str(round(a+(b-a)*q,1)) for a,b,_ in SC for q in(.3,.85)] if sys.argv[4]=='auto' else sys.argv[4].split(',')): skia.Image.fromarray(frame(int(float(s)*FPS)),skia.kRGBA_8888_ColorType).save(f'{OUT}_{s}.png')
    else:
        sound(); n=int(round(T_END*FPS)); KN=12; e=np.linspace(0,n,KN+1).astype(int)
        with Pool(4) as p: fs=p.map(part,[(k,e[k],e[k+1]) for k in range(KN)],chunksize=1)
        open(OUT+'.txt','w').write(''.join(f"file '{os.path.abspath(f)}'\n" for f in fs)); subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',OUT+'.txt','-i',OUT+'.wav','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-ar','48000','-af','loudnorm=I=-15:TP=-1.5:LRA=11','-movflags','+faststart',OUT],check=True); [os.remove(f) for f in fs+[OUT+'.txt']]
