# The two explainer videos, run by long1.py: python3 long1.py start OUT.mp4 ("Start here") and python3 long1.py why OUT.mp4 ("What we're doing and why")
B=Rec(BARE); NV=Nerves(B.names); NR=Rec(r_+'nose.npz','nose'); PB_,PN=Plate(B),Plate(NR); ADD=json.load(open(HOME+'cell-shapes/added-connections.json')); NAMES='Speed,Straight course,Back-up,Turn,Nose touch,Tap,Harmful chemical,Light,Food by smell,Slowing,Eating,Search after food,Defecation,Salt,Temperature,Carbon dioxide,Scent of other worms'.split(',')
sim=lambda c,a,s='Simulated worm':text(c,s,W-48,62,26,color=LITE,a=.9*a,align='r',w='Medium')
shape=lambda c,a:text(c,'Cell shapes: OpenWorm. Layout for display.',W-48,H-24,20,color=SUB,a=.8*a,align='r',w='Medium')
def crawl(R,PLT,S0,sc,cp,sc2=None,bar=False,oy=-40,cells=True):
    def f(c,t,d):
        s=S0+t; a=fade(t,-1 if S0<0 else 0,d,.45); z=sc if sc2 is None else math.exp(math.log(sc)+(math.log(sc2)-math.log(sc))*float(ease(t/(d*.75)))); cam=R.at(R.cam,s); bg(c,cam,t); PLT.draw(c,s,z,off=(0,oy),nv=NV if cells else None,act=act_(R,s) if cells else None,a=a,scale_bar=False,mark=False,trail=12); sim(c,a)
        if bar: c.drawLine(W/2-z/2,820,W/2+z/2,820,P(WHITE,.85*a,4)); text(c,'1 millimeter',W/2,872,36,a=a,align='c')
        for x,y,l in cp: cap(c,l,a*fade(t,x,y,.3))
    return f
_g=np.random.default_rng(3); DOT=np.zeros((H,W,4),np.uint8); _x,_y=_g.integers(760,W-60,86000),_g.integers(130,900,86000); DOT[_y,_x]=(150,190,235,200); DOTI=skia.Image.fromarray(DOT,skia.kRGBA_8888_ColorType); _w=_g.normal(size=(302,2)); _w=_w/np.linalg.norm(_w,axis=1,keepdims=True)*np.sqrt(_g.random((302,1)))*120
def count(c,t,d):
    a=fade(t,0,d,.5); bg(c,(0,0),t+4); u=float(ease((t-.2)/1.4)); v=float(ease((t-3.4)/2.2))
    for k,(x,y) in enumerate(_w[:int(302*u)]): c.drawCircle(330+float(x),500+float(y),4.2,P(GOLD,a))
    text(c,'302',330,760,90,color=GOLD,a=a*u,align='c',w='Bold'); text(c,'this worm',330,812,34,color=LITE,a=a*u,align='c',w='Medium')
    if v>0: c.save(); c.clipRect(skia.Rect(700,100,700+1200*v,930)); c.drawImage(DOTI,0,0,skia.SamplingOptions(),skia.Paint(Alphaf=a)); c.restore(); text(c,'You: about 86 billion',1310,985,50,a=a*v,align='c',w='Bold'); text(c,'Each dot here stands for a million nerve cells.',1310,1034,28,color=LITE,a=a*v,align='c',w='Medium')
def grow(cp1,cp2,s0=140.):
    def f(c,t,d):
        a=fade(t,0,d,.5); s=s0+t; k=float(ease((t-d*.52)/1.6)); bg(c,B.at(B.cam,s),t); A=act_(B,s); u=min(1,t/(d*.42)); X=120+u*(W-120)
        if k<1: c.save(); c.clipRect(skia.Rect(0,0,X,H)); NV.draw(c,A*.0+.75*np.exp(-((NV.soma[:,0]*2.2+W/2-X)/160)**2),.3*math.sin(t*.3),W/2,520,2.2,a=a*(1-k),dim=.5); c.restore(); u<1 and c.drawLine(X,250,X,790,P(TEAL,.5*a,3,blur=4))
        if k>0: PB_.draw(c,s,620,off=(0,-40),nv=NV,act=A,a=a*k,scale_bar=False,mark=False,trail=12)
        sim(c,a); shape(c,a); cap(c,cp1,a*(1-fade(t,d*.52,99,.4))); cap(c,cp2,a*fade(t,d*.55,d+1,.4))
    return f
def touch(cp):
    E0=NR.ev[3][0]
    def f(c,t,d):
        s=E0-2.2+t; a=fade(t,0,d,.35); bg(c,NR.at(NR.cam,s),t); PN.draw(c,s,560,off=(0,-170),nv=NV,act=act_(NR,s),a=a,scale_bar=False,mark=True,trail=10); shade(c,640,740); NV.draw(c,act_(NR,s),.2*math.sin(t*.3),W/2,830,2.1,a=a); sim(c,a,'Simulated worm, real speed'); shape(c,a); cap(c,cp,a)
    return f
def dashed(cp,big=None):
    CEN=[[np.mean([NV.soma[i] for i in cells_(','.join(q))],axis=0) for q in x] for x in ADD]
    def f(c,t,d):
        a=fade(t,0,d,.45); s=150+t; bg(c,(t*3,0),t); ro=.25*math.sin(t*.3); z=2.3; NV.draw(c,act_(B,s)*.55,ro,W/2,560,z,a=a); cr,sr=math.cos(ro),math.sin(ro); g=float(ease(t/2.6))
        for k,(p,q) in enumerate(CEN):
            if k>g*len(CEN): break
            P2=[(W/2+float(v[0])*z,560-float(v[1]*cr-v[2]*sr)*z) for v in(p,q)]; own=abs(P2[0][0]-P2[1][0])<3; pa=skia.Path(); pa.moveTo(*P2[0]); h=(70+16*(k%9))*(1 if k%2 else -1); pa.cubicTo(P2[0][0]-(60 if own else 0),P2[0][1]-h,P2[1][0]+(60 if own else 0),P2[1][1]-h,*P2[1]); pt=P((225,236,255),.75*a,2.6); pt.setPathEffect(skia.DashPathEffect.Make([13,9],float(-t*14))); c.drawPath(pa,pt)
        if big: u=float(ease((t-big[0])/.8)); text(c,big[1],W/2,210,110,color=GOLD,a=a*u,align='c',w='Bold'); text(c,big[2],W/2,262,32,color=LITE,a=a*u,align='c',w='Medium')
        sim(c,a); shape(c,a); cap(c,cp,a)
    return f
def cells_(w): return [i for i,n in enumerate(B.names) if any(n==x or (n[:len(x)]==x and n[len(x):] in('L','R','V','D','DL','DR','VL','VR')) for x in w.split(','))]
def names(keep=None,cp='',note='',late=0.):
    def f(c,t,d):
        a=fade(t,0,d,.45); bg(c,(t*3,0),t); 
        for k,n in enumerate(NAMES):
            x,y=200+(k//6)*560,250+(k%6)*108; b=a*float(ease((t-.12*k)/.4)); off=keep is not None and k not in keep; q=float(ease((t-late)/.8)) if off else 0; c.drawCircle(x,y-14,13,P(GRAY if off and q>.5 else TEAL,b*(1-.6*q))); text(c,n,x+36,y,42,a=b*(1-.68*q))
        text(c,note,200,150,34,color=LITE,a=a,w='Medium'); cap(c,cp,a)
    return f
ABC=[('nose.npz',3,-.5,'Nose touch'),('tap.npz',8,-.4,'Tap'),('light.npz',3,-.4,'Light')]
def quick(k):
    f_,e,o,n=ABC[k]; R_=Rec(r_+f_,'nose' if k==0 else None); PL_=Plate(R_); S0=R_.ev[e][0]+o
    def f(c,t,d): s=S0+t; bg(c,R_.at(R_.cam,s),t); PL_.draw(c,s,620,off=(0,-40),nv=NV,act=act_(R_,s),scale_bar=False,mark=k<2,trail=10); k==2 and s>S0-o and c.drawCircle(W/2+(R_.ev[e][1]-R_.at(R_.cam,s)[0])*620,H/2-40-(R_.ev[e][2]-R_.at(R_.cam,s)[1])*620,230,P((190,170,255),.4,blur=70)); sim(c,1); text(c,n,W/2,1010,60,align='c',w='Bold')
    return f
def bare(S0,n):
    def f(c,t,d): s=S0+t; bg(c,B.at(B.cam,s),t); PB_.draw(c,s,560,off=(0,-40),nv=NV,act=act_(B,s),scale_bar=False,mark=False,trail=10); sim(c,1); text(c,n,W/2,1010,60,align='c',w='Bold')
    return f
def cuts(L):
    def f(c,t,d): k=min(len(L)-1,int(t/d*len(L))); L[k](c,t-k*d/len(L),d/len(L))
    return f
if PART=='start':
    Q=['This worm is not alive. It is a computer simulation of a real animal, a tiny worm called C elegans.','The real one is about a millimeter long. It lives in soil and rotting plants, and it eats bacteria.','It gets by with just three hundred and two nerve cells. You have about eighty-six billion.','It was the first animal to have its whole nervous system mapped, cell by cell. So we put those cells in a computer, gave them a body, and set it on a plate.','When a cell lights up, it is active right then. Nobody scripts the moves. The cells switch on, and the body follows.','The map alone was not enough, so we added forty-two connections of our own. We tell you what works, and what does not.','So far it can do seventeen things, like backing away from a touch, and finding food by smell.','Pick one, and see what its nerve cells are doing.']
    SC=[(crawl(B,PB_,128.,900,[(.2,99,'A simulated worm: C. elegans')]),6.5,[(.3,Q[0])]),(crawl(B,PB_,136.,900,[(.2,99,'The real one: about 1 millimeter long')],sc2=260,bar=True),6.5,[(.2,Q[1])]),(count,7.5,[(.3,Q[2])]),(grow('Mapped cell by cell','A body, on a plate'),9.5,[(.3,Q[3])]),(touch('Gold = active right now'),8.,[(.2,Q[4])]),(dashed('42 connections we added'),7.5,[(.3,Q[5])]),(cuts([quick(0),quick(1),quick(2),bare(121.8,'Back-up')]),7.6,[(.1,Q[6])]),(names(cp='Pick one',note='17 abilities so far'),6.5,[(.6,Q[7])])]
if PART=='why':
    MISS={7101:'Harmful chemical',7102:'Turn,Nose touch',7103:'Nose touch',7105:'Nose touch',7107:'Search after food,Nose touch',7109:'Light',7111:'Turn,Nose touch',7112:'Search after food,Nose touch',7114:'Nose touch',7115:'Nose touch',7116:'Turn,Search after food',7117:'Search after food',7119:'Search after food',7120:'Search after food'}  # from the public result table
    def hd(c,a,n,l): text(c,l,48,66,40,a=a,w='Bold'); text(c,f'{n} of 7',48,106,26,color=SUB,a=a,w='Medium')
    def withhd(f,n,l):
        def g(c,t,d): f(c,t,d); hd(c,fade(t,0,d,.4),n,l)
        return g
    def bigger(c,t,d):
        a=fade(t,0,d,.5); bg(c,(t*4,0),t); g=np.random.default_rng(5); r=g.normal(size=(9000,3)); r/=np.linalg.norm(r,axis=1,keepdims=True); r*=g.random((9000,1))**(1/3); ro=t*.25
        for k,(n,R0,x) in enumerate(((302,70,300),(2000,150,760),(6500,260,1400))):
            b=a*float(ease((t-.2-1.1*k)/.8)); q=r[:n]*R0; X=x+q[:,0]*math.cos(ro)+q[:,2]*math.sin(ro); Y=520+q[:,1]; m=(GOLD,TEAL,(150,180,235))[k]; c.drawPoints(skia.Canvas.kPoints_PointMode,[skia.Point(float(u),float(v)) for u,v in zip(X,Y)],P(m,.8*b,4.5-.8*k))
        text(c,'this worm',300,660,32,color=LITE,a=a,align='c',w='Medium'); text(c,'larger and larger brains',1100,880,32,color=LITE,a=a*float(ease((t-1.5)/.8)),align='c',w='Medium'); cap(c,'Then scale up.',a); text(c,'Not to scale',W-48,H-24,20,color=SUB,a=.8*a,align='r',w='Medium')
    def bucket(c,t,d):                   # an illustration, not a recording
        a=fade(t,0,d,.45); bg(c,(0,0),t+3); x,y,r=960,500,150; T_=2.6; u=(t%T_)/T_; lv=min(1,u/.72); fire=float(np.exp(-((u-.76)/.07)**2)); g=np.random.default_rng(int(t//T_))
        for k in range(14):
            an=math.pi*(.62+.76*k/13); X,Y=x+math.cos(an)*640,y-math.sin(an-math.pi/2)*300*1.; X=x-620; Y=230+k*42; c.drawLine(X,Y,x-r,y,P(TEAL,.22*a,2)); z=(u*1.4-g.random()*.5)
            if 0<z<1: c.drawCircle(X+(x-r-X)*z,Y+(y-Y)*z,8,P(TEAL,a))
        c.drawCircle(x,y,r*(1.25+.2*fire),P(GOLD,.5*fire*a,blur=30)); c.save(); p=skia.Path(); p.addCircle(x,y,r); c.clipPath(p,True); c.drawRect(skia.Rect(x-r,y+r-2*r*(lv if u<.76 else max(0,1-(u-.76)*6)),x+r,y+r),P(GOLD,.85*a)); c.restore(); c.drawCircle(x,y,r,P(WHITE,.8*a,4)); c.drawLine(x+r,y,x+620,y,P(TEAL,.3*a,3))
        if fire>.05 or u>.76: z=min(1,max(0,(u-.76)/.2)); c.drawCircle(x+r+(620-r)*z,y,12,P(GOLD,a))
        text(c,'one cell',x,y+r+60,34,color=LITE,a=a,align='c',w='Medium'); text(c,'what the others send',x-620,860,30,color=LITE,a=a,align='c',w='Medium'); text(c,'on, or quiet',x+560,y-34,30,color=LITE,a=a,align='c',w='Medium'); text(c,'An illustration',W-48,H-24,20,color=SUB,a=.8*a,align='r',w='Medium'); cap(c,'It adds up its inputs, 40 times a second.',a)
    def nums(c,t,d):
        a=fade(t,0,d,.45); bg(c,(t*3,0),t)
        for k,(n,l) in enumerate((('3,671','pairs of cells linked by chemicals'),('1,093','pairs linked by electricity'),('95','muscles'),('1 mm','of body'))):
            b=a*float(ease((t-.3-k*(d-2.)/4)/.6)); text(c,n,760,300+k*170,120,color=(GOLD,TEAL,ORANGE,WHITE)[k],a=b,align='r',w='Bold'); text(c,l,820,290+k*170,46,a=b,w='Medium')
    def grid(c,t,d):
        a=fade(t,0,d,.45); bg(c,(0,0),t+3); u=float(ease(t/(d*.45)))*20; x0,y0=560,170
        for i,n in enumerate(NAMES):
            y=y0+i*46; text(c,n,x0-24,y+26,28,a=a,align='r',w='Medium')
            for j in range(20):
                b=float(np.clip(u-j,0,1)); m=n in MISS.get(7101+j,'').split(','); c.drawRoundRect(skia.Rect(x0+j*56,y,x0+j*56+46,y+36),7,7,P((90,104,130) if m else TEAL,a*b*(.55 if m else .9)))
        text(c,'20 test runs, one column each. Gray = it missed the mark.',x0,y0-22,26,color=LITE,a=a,w='Medium'); cap(c,'17 marks on the average of all 20. A single run: 15 to 17.',a)
    def lowered(c,t,d):
        a=fade(t,0,d,.45); bg(c,(0,0),t+6); x0,w=360,1200; y=470; g=float(ease((t-.3)/1.)); c.drawRoundRect(skia.Rect(x0,y,x0+w,y+110),20,20,P(GRAY,.25*a)); c.drawRoundRect(skia.Rect(x0,y,x0+w*.55*g,y+110),20,20,P(TEAL,.9*a)); text(c,'Nose touches that end in a full back-up: 55%',x0,y-50,42,a=a)
        for v,l,q in((.6,'first mark, 60%',1.2),(.5,'new mark, 50%',2.2)): b=a*float(ease((t-q)/.5)); X=x0+w*v; c.drawLine(X,y-24,X,y+134,P(GOLD if v==.5 else ORANGE,b,5)); text(c,l,X+(16 if v==.6 else -16),y+180,34,color=GOLD if v==.5 else ORANGE,a=b,align='l' if v==.6 else 'r')
        cap(c,'With the first mark, the count is 16.',a)
    OFF=[NAMES.index(n) for n in('Straight course','Salt','Eating','Search after food','Harmful chemical','Carbon dioxide','Temperature','Light','Defecation','Tap')]
    def rows(L,cp,link=None,mk=ORANGE):
        def f(c,t,d):
            a=fade(t,0,d,.45); s=150+t+7*len(L); bg(c,B.at(B.cam,s),t); PB_.draw(c,s,430,off=(430,270 if L else 60),nv=NV,act=act_(B,s),a=.6*a,scale_bar=False,mark=False,trail=14); sim(c,a)
            for k,(q,l) in enumerate(L): b=a*float(ease((t-q)/.5)); y=290+k*120; c.drawCircle(330,y-16,14,P(mk,b)); text(c,l,380,y,54,a=b)
            if link: b=a*float(ease((t-link[0])/.6)); text(c,link[1],330,290+len(L)*120+70,56,color=TEAL,a=b,w='Bold')
            cap(c,cp,a)
        return f
    Q=['Our goal is to represent this worm as accurately as we can, with all the data there is.','Then we want to scale up, to larger and larger brains.','We start here because this animal is small, and people have studied it for decades.','It has three hundred and two nerve cells, and there is a map of how they connect.','Each cell in the computer adds up what the others send it, forty times a second, and switches on or stays quiet.','The map gives it more than three thousand six hundred pairs of cells linked by chemicals, and about eleven hundred linked by electricity. Those cells pull on ninety-five muscles, and the muscles bend a body one millimeter long.','The map was not enough by itself. It does not say how strong each connection is. So we added forty-two connections by hand.','They carry seventy-nine to ninety-five percent of the drive to the cells that choose forward or backward. That is a lot, and we want that number to come down.','We set a mark for each ability, then run the worm twenty times on tests it was not tuned on. Averaged over those runs, it meets the marks for seventeen abilities. A single run meets fifteen to seventeen.','We lowered two of those marks along the way. With the old mark for a nose touch, the count would be sixteen.','We also try to break it. With every connection between its cells switched off, ten of the seventeen still pass, from our added lines and the body alone. That tells us which abilities really use the wiring.','Some things do not work yet. It crawls about twice as fast as a real worm. It does not answer a touch on the tail well enough, and it never rests when it is full.','It does not learn. And its cell activity does not match recordings from real worm brains yet.','Next come nerve cells that behave more like real ones, and fewer connections added by hand. After that, learning.','The code is open, and so are the misses. The links are in the description.']
    h=lambda n,l,f:withhd(f,n,l)
    SC=[(h(1,'The goal',crawl(B,PB_,128.,760,[(.2,99,'As accurate as we can make it')])),6.,[(.4,Q[0])]),(h(1,'The goal',bigger),5.5,[(.2,Q[1])]),(h(2,'Why a worm',crawl(B,PB_,150.,900,[(.2,99,'Small, and studied for decades')],sc2=260,bar=True)),6.,[(.3,Q[2])]),(h(2,'Why a worm',grow('302 nerve cells, and a map of them','302 nerve cells, and a map of them',s0=160.)),6.,[(.2,Q[3])]),(h(3,'How it is built',bucket),8.,[(.3,Q[4])]),(h(3,'How it is built',nums),13.,[(.2,Q[5])]),(h(4,'What we added',dashed('42 connections, added by hand')),8.,[(.3,Q[6])]),(h(4,'What we added',dashed('We want that number to come down.',big=(.3,'79 to 95%','of the drive to the cells that choose forward or backward'))),9.,[(.2,Q[7])]),(h(5,'How we test it',grid),12.,[(.3,Q[8])]),(h(5,'How we test it',lowered),7.,[(.2,Q[9])]),(h(5,'How we test it',names(OFF,'10 of 17 still pass with every connection off','No connections between the cells, 5 test runs',late=3.4)),12.,[(.2,Q[10])]),(h(6,'What does not work yet',rows([(2.4,'It crawls about twice as fast as a real worm.'),(5.6,'It misses too many touches on the tail.'),(8.2,'It never rests when it is full.')],'Not working yet')),10.,[(.3,Q[11])]),(h(6,'What does not work yet',rows([(.2,'It does not learn.'),(1.6,'Its cells do not match real recordings yet.')],'Not working yet')),6.,[(.2,Q[12])]),(h(7,'What comes next',rows([(.2,'More realistic nerve cells'),(3.2,'Fewer connections added by hand'),(5.6,'Then, learning')],'What comes next',mk=TEAL)),7.5,[(.2,Q[13])]),(h(7,'What comes next',rows([],'The code is open, and so are the misses.',link=(.4,'github.com/fbobe321/voyager'),mk=TEAL)),6.,[(.3,Q[14])])]
