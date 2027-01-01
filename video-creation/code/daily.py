# The thirty daily Shorts, one story and one picture each. Run by shorts.py: python3 shorts.py d1 OUT.mp4
DAY=int(KIND[1:]); R=Rec(BARE); NV=Nerves(R.names); PL=Plate(R,0,0,W,H); G=R.group; LT=(200,210,226)
def note(c,s,a,y=205): text(c,s,CX,y,30,color=LT,a=.9*a,align='c',w='Medium')
def fine(c,s,a,y=1440,size=30): [text(c,l,CX,y+k*40,size,color=LT,a=.9*a,align='c',w='Medium') for k,l in enumerate(bwrap(s,size,900,'Medium'))]
FOOD2=[r_+f'food_worm2_part{k}of3.npz' for k in(1,2,3)]
def mini(c,s,sc,oy,a=1.,trail=8,R_=None,PL_=None): (PL_ or PL).draw(c,s,sc,off=(0,oy),nv=NV,act=act_(R_ or R,s),a=a,grid=False,scale_bar=False,mark=False,trail=trail)
def path(c,q,pt): p=skia.Path(); p.moveTo(*map(float,q[0])); [p.lineTo(*map(float,v)) for v in q[1:]]; c.drawPath(p,pt)
def close(big,small,s0=None): return endcard(R,150.+(DAY*23)%170 if s0 is None else s0,big,small)
if DAY==1:                               # one nerve cell, unrolled
    i=R.ix['PVDL']; p,q=NV.seg[i]; keys={}; f_=lambda v:keys.setdefault(tuple(np.round(v,1)),len(keys)); E_=[(f_(a),f_(b)) for a,b in zip(p,q)]; N_=np.array(list(keys)); L_=np.linalg.norm(p-q,axis=1); adj={}
    for k,(a,b) in enumerate(E_): adj.setdefault(a,[]).append((b,k)); adj.setdefault(b,[]).append((a,k))
    order=[]; seen=set(); st_=[]
    for s0 in sorted(adj,key=lambda v:N_[v][0]):
        st_.append(s0)
        while st_:
            u=st_.pop()
            for v,k in sorted(adj[u],key=lambda z:-N_[z[0]][0]):
                if k not in seen: seen.add(k); order.append((u,v,k)); st_.append(v)
    TOT=L_.sum(); at=0; SEG=[]
    for u,v,k in order: SEG.append((N_[u],N_[v],at,at+L_[k])); at+=L_[k]
    A3=np.array([s[0] for s in SEG]); B3=np.array([s[1] for s in SEG]); X0=np.array([s[2] for s in SEG]); X1=np.array([s[3] for s in SEG]); BL=float(np.ptp(np.concatenate([a for a,_ in NV.seg])[:,0])); print('PVD um',TOT,'worm um',BL)
    def cell(c,t,d,part):
        a=fade(t,0 if part==0 else -1,d+9,.5); bg(c,(0,0),t+part*8); m=0. if part==0 else float(ease((t-.6)/3.6)) if part==1 else 1.; ro=.5*math.sin(t*.5)*(1-m) if part==0 else 0.; sc=1.2*(1-m)+(900/TOT)*m; cy=760; cr,sr=math.cos(ro),math.sin(ro); pr=lambda v:np.stack([CX+v[:,0]*sc,cy-(v[:,1]*cr-v[:,2]*sr)*sc],1)
        ws=sc; NV.draw(c,np.zeros(302),ro,CX,cy-(170*m if m else 0),ws,a=a*(.9 if part else 1),dim=.3); la,lb=np.stack([90+X0*900/TOT,0*X0+cy+140],1),np.stack([90+X1*900/TOT,0*X1+cy+140],1); w_=np.clip((m*1.9-X0/TOT*.9),0,1)[:,None]; w_=w_*w_*(3-2*w_); pa=pr(A3)*(1-w_)+la*w_; pb=pr(B3)*(1-w_)+lb*w_; P1=skia.Path()
        for u,v in zip(pa,pb): P1.moveTo(*map(float,u)); P1.lineTo(*map(float,v))
        c.drawPath(P1,P(GOLD,.35*a,9,blur=6)); c.drawPath(P1,P((255,222,150),a,3.2+2*m)); note(c,'The shape of a real nerve cell, from an atlas',a)
        if part==0: cap(c,'This is one nerve cell.',a)
        elif part==1: cap(c,'Now unroll it.',a)
        else: u=float(ease(t/.6)); cap(c,'4.5 mm of branches in a 1 mm worm.',a); text(c,'the worm',CX,cy-225,36,color=LT,a=u,align='c',w='Medium'); text(c,'its PVD cell, end to end',CX,cy+205,36,color=GOLD,a=u,align='c',w='SemiBold')
    SC=[(lambda c,t,d:cell(c,t,d,0),5.5,[(.2,'This is one nerve cell. It is called P V D, and it covers most of the worm like a net.')]),(lambda c,t,d:cell(c,t,d,1),5.,[(.3,'Now unroll it.')]),(lambda c,t,d:cell(c,t,d,2),6.,[(.2,'End to end, its branches reach four and a half millimeters. The worm is about one millimeter long.')]),(close('One cell can be almost all branches.','In this simulated worm, PVD feels a harsh touch.'),5.,[(.2,'In our simulated worm, this cell feels a harsh touch.')])]
if DAY==2:                               # tug of war
    A_,B_=R.cells[:,G('AVA')].mean(1),R.cells[:,G('AVB,PVC')].mean(1); k9=np.ones(9)/9; A_,B_=np.convolve(A_,k9,'same'),np.convolve(B_,k9,'same'); both=float(((R.cells[:,G('AVA')].mean(1)>.5)&(R.cells[:,G('AVB')].mean(1)>.5)).sum()*.025); print('both on, s',both); K_=np.convolve(B_-A_,np.ones(24)/24,'same')
    def rope(c,t,d,S0,sp,cp,lab=True):
        s=S0+t*sp; a=fade(t,-1,d+9,.4); bg(c,(t*2,0),t); mini(c,s,330,-250,a,trail=2); av,bv=float(np.interp(s,R.t,A_)),float(np.interp(s,R.t,B_)); kn=float(np.interp(s,R.t,K_)); y=1130; x=CX+kn*300; note(c,'Simulated worm, real speed' if sp==1 else f'Simulated worm, {sp:.0f} times faster',a)
        q=[(60+k*24,y+math.sin(k*.9+t*7)*(3+5*abs(kn))) for k in range(41)]; path(c,q,P((150,130,100),.9*a,12)); path(c,q,P((220,196,150),.9*a,5)); c.drawLine(CX,y-70,CX,y+70,P(WHITE,.5*a,3)); c.drawCircle(x,y,30,P(WHITE,.95*a)); c.drawCircle(x,y,30,P(TEAL if kn>0 else ORANGE,.8*a,8))
        for X,v,C,l1,l2 in((170,av,ORANGE,'AVA','backward'),(W-170,bv,TEAL,'AVB, PVC','forward')): c.drawCircle(X,y+150,46+34*v,P(C,.25+.6*v,blur=18)); c.drawCircle(X,y+150,46,P(C,.25+.75*v)); text(c,l1,X,y+262,44,color=C,a=a,align='c',w='Bold'); text(c,l2,X,y+306,32,color=LT,a=a,align='c',w='Medium')
        cap(c,cp,a)
    SC=[(lambda c,t,d:rope(c,t,d,119.5,1.,'Two sides fight over this worm.'),6.5,[(.2,'Two groups of nerve cells fight over this simulated worm.'),('+.3','One side pulls it forward. The other pulls it back.')]),(lambda c,t,d:rope(c,t,d,170.,6.,'They hold each other down.'),8.,[(.2,'Each side holds the other down, so one of them has to win.'),('+.4','In six minutes, A V A and A V B were both on for less than half a second.')]),(close('Only one side can win.','That is how it goes one way at a time.'),4.5,[(.2,'That is how the worm goes one way at a time.')])]
if DAY==3:                               # a wall of 302 lights
    ON=(R.cells>.5).sum(1); print('mean on',ON.mean(),ON.min(),ON.max()); od=np.argsort(NV.soma[:,0]); pos=[(120+(k%19)*46.7,560+(k//19)*46.7) for k in range(302)]
    def wall(c,t,d,S0,cp,stat=False):
        s=S0+t; a=fade(t,-1,d+9,.4); bg(c,(0,0),t+3); lv=R.at(R.cells,s); n=int((lv>.5).sum())
        for k,i in enumerate(od):
            x,y=pos[k]; v=float(lv[i]); g=v>.5; c.drawRoundRect(skia.Rect(x-17,y-17,x+17,y+17),7,7,P(GOLD if g else (60,78,112),a*(.95 if g else .35+.5*v))); g and c.drawCircle(x,y,24,P(GOLD,.3*a,blur=9))
        cap(c,cp,a); note(c,'Simulated worm, real speed',a)
        if not stat: text(c,str(n),CX-20,1430,110,color=GOLD,a=a,align='r',w='Bold'); text(c,'of 302 on',CX+10,1430,48,a=a,w='SemiBold')
        else:
            for k,(l,v) in enumerate((('lowest',ON.min()),('average',round(ON.mean())),('highest',ON.max()))): u=a*float(ease((t-.2-.9*k)/.5)); X=200+k*340; text(c,str(int(v)),X,1410,100,color=GOLD if k==1 else WHITE,a=u,align='c',w='Bold'); text(c,l,X,1460,34,color=LT,a=u,align='c',w='Medium')
    SC=[(lambda c,t,d:wall(c,t,d,116.,'How many of its 302 nerve cells are on?'),6.,[(.2,'This simulated worm has three hundred and two nerve cells. How many are on right now?')]),(lambda c,t,d:wall(c,t,d,122.,'Each light is one cell.'),6.5,[(.2,'Each light is one cell, from nose to tail. Gold means it is on.')]),(lambda c,t,d:wall(c,t,d,129.,'Most of them are quiet.',True),7.5,[(.2,'Over six minutes, about forty-two were on at a time. The lowest was eleven. The highest was a hundred and seventy-two.')]),(close('Most of it is quiet, most of the time.','A cell counts as on when its signal is above half.'),4.5,[(.2,'Most of a nervous system is quiet at any moment.')])]
if DAY==4:                               # a race of four alarms
    LAN=[]
    for f_,l,C in(('tap','a tap',WHITE),('repel','a harmful drop',(255,110,130)),('nose','a nose touch',GOLD),('light','a flash of light',(190,170,255))):
        Q=Rec(r_+f_+'.npz','nose' if f_=='nose' else None); A=Q.cells[:,Q.group('AVA')].mean(1); T=[]
        for e in Q.ev:
            i=int(np.searchsorted(Q.t,e[0])); 
            if A[max(0,i-4):i].mean()<.3 and (w:=np.flatnonzero(A[i:i+80]>.5)).size: T.append(float(Q.t[i+w[0]]-e[0]))
        LAN.append((l,C,float(np.median(T)),len(T)))
    print(LAN); SLOW=20.
    def race(c,t,d,go,cp):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+6); note(c,f'Recorded times, {SLOW:.0f} times slower' if go else 'Four alarms, one simulated worm',a); x0,x1=110,W-150; c.drawLine(x1,520,x1,1330,P(ORANGE,.9*a,6)); text(c,'back-up cells on',x1+60,1385,36,color=ORANGE,a=a,align='r',w='Bold'); u=max(0,(t-.5)/SLOW) if go else 0.
        for k,(l,C,T,n) in enumerate(LAN):
            y=600+k*200; z=min(1,u/T); x=x0+(x1-x0)*z; c.drawLine(x0,y+30,x1,y+30,P((60,78,112),.8*a,4)); c.drawLine(x0,y+30,x,y+30,P(C,.9*a,8)); c.drawCircle(x,y+30,30,P(C,.4*a,blur=14)); c.drawCircle(x,y+30,16,P(C,a)); text(c,l,x0,y-12,44,color=C,a=a,w='Bold'); z>=1 and text(c,f'{T:.2f} s'.lstrip(),x1-26,y-12,44,a=a,align='r',w='Bold')
        if go: text(c,f'{u:.2f} s',CX,1500,70,color=GOLD,a=a,align='c',w='Bold')
        cap(c,cp,a)
    SC=[(lambda c,t,d:race(c,t,d,False,'Which alarm is fastest?'),6.,[(.2,'Four things can scare this simulated worm. Which one reaches its back-up cells first?')]),(lambda c,t,d:race(c,t,d,True,'Go!'),9.,[(1.7,'The tap wins, in a twentieth of a second.'),('+.5','The others all need about a quarter of a second.')]),(close('The tap wins.','Middle time of up to nine tries each, in one simulated worm.'),4.5,[(.2,'All four end the same way. The worm backs away.')])]
if DAY==5:                               # what the cells sound like
    R=Rec(FOOD2); NV=Nerves(R.names); PL=Plate(R,0,0,W,H); G=R.group
    TR=[('AVB',G('AVB'),TEAL,466.16),('PVC',G('PVC'),TEAL,349.23),('AVA',G('AVA'),ORANGE,116.54),('AVE',G('AVE'),ORANGE,174.61),('RIM',G('RIM'),ORANGE,233.08),('AWC',[R.ix['AWCR']],GOLD,698.46),('ASEL',[R.ix['ASEL']],GOLD,932.33),('ASER',[R.ix['ASER']],GOLD,783.99),('AFD',G('AFD'),GOLD,587.33),('BAG',G('BAG'),GOLD,523.25)]; LV=[np.convolve(R.cells[:,g].mean(1),np.ones(5)/5,'same') for _,g,_,_ in TR]; S0=0.3
    def hitsof(k):
        v=LV[k]; o=[]; on=False
        for i in range(len(v)):
            if not on and v[i]>.5: on=True; o.append(float(R.t[i]))
            elif on and v[i]<.3: on=False
        return o
    ONS=[hitsof(k) for k in range(len(TR))]
    def SONG(n,SR,tt):
        x=np.zeros((n,2)); s=S0+tt
        for k,(l,g,C,f) in enumerate(TR):
            if l in('AVA','AVB'): v=np.interp(s,R.t,LV[k]); v=np.convolve(np.clip((v-.3)/.4,0,1)[::480],np.ones(9)/9,'same').repeat(480)[:n]; w=sum(np.sin(2*np.pi*f*(.5 if l=='AVB' else 1)*m*tt)/m**2 for m in(1,2,3))*.10; v=np.pad(v,(0,n-len(v))); x+=(w*v)[:,None]
            for o in ONS[k]:
                i=int((o-S0)*SR)
                if 0<=i<n: m=min(int(1.6*SR),n-i); q=np.arange(m)/SR; b=(np.sin(2*np.pi*f*q)+.35*np.sin(2*np.pi*2.01*f*q)*np.exp(-q*3))*np.exp(-q*3.2)*np.minimum(1,q/.006)*.11; pan=.5+.35*math.sin(k*2.1); x[i:i+m]+=np.stack([b*(1-pan),b*pan],1)*1.4
        return x*np.minimum(1,np.minimum(tt/.3,(tt[-1]-tt)/1.5))[:,None]
    def score(c,t,d,off,cp):
        s=S0+off+t; a=fade(t,-1,d+9,.4); bg(c,(0,0),s-S0); note(c,'Simulated worm, real speed. One note for each kind of cell',a); xn=700; pps=110; mini(c,s,300,470,a,trail=5)
        for k,(l,g,C,f) in enumerate(TR):
            y=540+k*62; c.drawLine(150,y,W-40,y,P((60,78,112),.6*a,2)); text(c,l,134,y+10,30,color=C,a=a,align='r',w='Bold')
            for o in ONS[k]:
                x=xn+(o-s)*pps
                if 150<x<=xn: u=(s-o); c.drawCircle(x,y,13+16*math.exp(-u*3),P(C,.35*a,blur=8)); c.drawCircle(x,y,11,P(C,a*(.45+.55*math.exp(-u*.6))))
            if l in('AVA','AVB'):
                for q in range(0,55): sq=s-q*.1; v=float(np.interp(sq,R.t,LV[k])); x=xn-q*.1*pps; v>.5 and x>150 and c.drawLine(x,y,x-11,y,P(C,.55*a,16))
        c.drawLine(xn,500,xn,1130,P(WHITE,.6*a,3)); cap(c,cp,a)
    def mk(cp,k): return lambda c,t,d:score(c,t,d,SC[0][1] if k else 0.,cp)       # scene two goes on from where scene one stopped
    SC=[(mk('What do nerve cells sound like?',0),6.,[(.2,'What do nerve cells sound like? We gave each kind of cell in this simulated worm its own note.')]),(mk('Listen for the low note. That is AVA.',1),14.,[(.3,'Listen for the low note. That is A V A, and it means backward.')]),(close('Every note is a cell switching on.','The notes are our choice. The timing is recorded.'),4.6,[(.2,'We picked the notes. The timing is the worm\u2019s own.')])]
if DAY==6:                               # 24 paths from one point
    z=np.load(r_+'bare_plate_crowd.npz'); M=z['all_mid']*float(z['all_mid_scale'])+float(z['all_mid_offset']); M=M-M[:1]; FAR=np.linalg.norm(M,axis=2).max(0); print('far',FAR.min(),FAR.max()); hue=np.random.default_rng(4).permutation(24); import colorsys
    COL=[tuple(int(255*v) for v in colorsys.hsv_to_rgb((.42+.62*h/24)%1,.62,1.)) for h in hue]; ii=int(FAR.argmax()); jj=int(FAR.argmin())
    def burst(c,t,d,u0,u1,cp,ring=False):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+2); u=u0+(u1-u0)*float(np.clip(t/(d-.6),0,1)); n=max(2,int(u*3600)); z_=10.6; cx,cy=CX,880
        for r in(10,20,30,40): c.drawCircle(cx,cy,r*z_,P(TEAL,.16*a,1.6)); text(c,f'{r} mm',cx+4,cy-r*z_-8,24,color=LT,a=.6*a,align='c',w='Medium')
        for w in range(24):
            q=np.stack([cx+M[:n:12,w,0]*z_,cy-M[:n:12,w,1]*z_],1); hi=1. if not ring or w in(ii,jj) else .22
            if len(q)>1: path(c,q,P(COL[w],.25*a*hi,9,blur=6)); path(c,q,P(COL[w],.9*a*hi,3.2))
            e=q[-1]; c.drawCircle(float(e[0]),float(e[1]),8,P(WHITE,a*hi))
        if ring:
            for w,l in((ii,f'{FAR[ii]:.0f} mm'),(jj,f'{FAR[jj]:.0f} mm')): k=int(np.linalg.norm(M[:,w],axis=1).argmax()); X,Y=cx+M[k,w,0]*z_,cy-M[k,w,1]*z_; c.drawCircle(float(X),float(Y),22,P(WHITE,a,3)); text(c,l,float(np.clip(X,130,W-130)),float(Y)-36,48,a=a*float(ease(t/.6)),align='c',w='Bold')
        s=u*360; text(c,f'{int(s)//60}:{int(s)%60:02d}',CX,1470,60,color=GOLD,a=a,align='c',w='Bold'); note(c,'24 simulated worms, every path drawn from one point',a); cap(c,cp,a)
    SC=[(lambda c,t,d:burst(c,t,d,0,.12,'24 worms. One starting point.'),4.5,[(.2,'Twenty-four simulated worms, each alone on its own empty plate.')]),(lambda c,t,d:burst(c,t,d,.12,1.,'Where do they go in 6 minutes?'),7.5,[(.2,'Here is where they go in six minutes.')]),(lambda c,t,d:burst(c,t,d,1.,1.,'44 mm away, or only 15.',True),6.,[(.2,'The farthest one got forty-four millimeters away. The one that stayed closest got fifteen.')]),(close('Same wiring, 24 different trips.','Their plates are 50 mm wide, and 16 of them reached the edge.'),5.5,[(.2,'They share one wiring map. Small differences and a little noise send each one its own way.')])]

def backs(R_,lo):
    b=np.convolve(R_.v,np.ones(20)/20,'same')<-.03; d=np.diff(np.r_[0,b.astype(int),0]); i=np.flatnonzero(d==1); j=np.flatnonzero(d==-1)-1; L=R_.t[j]-R_.t[i]; return [(float(R_.t[x]),float(l)) for x,l in zip(i,L) if l>lo]
def food2():                             # the plate of worm 2: its food as a picture, and the level of any map at the nose
    pm=np.load(r_+'food_worm2_plate.npz')['plate_start'].astype(float); LW=np.tanh(2*pm[5]); q=np.zeros((128,128,4),np.uint8); q[...,3]=(255*LW).T[::-1]; q[...,:3]=((150,190,120)*(q[...,3:]/255.)).astype(np.uint8); im=skia.Image.fromarray(np.ascontiguousarray(q),skia.kRGBA_8888_ColorType,skia.kPremul_AlphaType)
    def draw(c,cam,sc,ox,oy,a): x0,y0=ox-cam[0]*sc,oy-(50-cam[1])*sc; c.drawImageRect(im,skia.Rect(0,0,128,128),skia.Rect(x0,y0,x0+50*sc,y0+50*sc),skia.SamplingOptions(skia.CubicResampler.Mitchell()),skia.Paint(Alphaf=.5*a))
    def at(k,p): ij=np.clip(p/50*128,0,126.9); i=ij.astype(int); f=ij-i; S=pm[k]; return S[i[:,0],i[:,1]]*(1-f[:,0])*(1-f[:,1])+S[i[:,0]+1,i[:,1]]*f[:,0]*(1-f[:,1])+S[i[:,0],i[:,1]+1]*(1-f[:,0])*f[:,1]+S[i[:,0]+1,i[:,1]+1]*f[:,0]*f[:,1]
    return draw,at
if DAY==7:                               # two cells switched off
    N=Rec([r_+f'no_AVA_bare_part{k}of2.npz' for k in(1,2)]); PN=Plate(N,0,0,W,H); BF,BN=backs(R,2.),backs(N,2.); print('back-ups over 2 s',len(BF),len(BN))
    def two(c,t,d,s0,sp,cp,tape=False):
        s=s0+t*sp; a=fade(t,-1,d+9,.4); bg(c,(0,0),t+5); note(c,'Two simulated worms, '+('real speed' if sp==1 else f'{sp:.0f} times faster'),a)
        for k,(Q,p_,l,C,BB) in enumerate(((R,PL,'all 302 cells',TEAL,BF),(N,PN,'AVA switched off',ORANGE,BN))):
            y=760+k*440; c.save(); c.clipRect(skia.Rect(0,y-250,W,y+180)); p_.draw(c,s,300,off=(0,y-H/2-30),nv=NV,act=act_(Q,s),a=a,grid=False,scale_bar=False,mark=False,trail=6 if sp==1 else 3.5); c.restore(); text(c,l,60,y-190,40,color=C,a=a,w='Bold')
            if tape:
                x0,w=60,W-240; yy=y+150; c.drawLine(x0,yy,x0+w,yy,P((60,78,112),.9*a,6)); n=0
                for o,L in BB:
                    if o<s: n+=1; c.drawLine(x0+o/360*w,yy,x0+(o+L)/360*w,yy,P(ORANGE,a,30))
                text(c,str(n),W-60,yy+24,84,a=a,align='r',w='Bold')
        cap(c,cp,a)
    SC=[(lambda c,t,d:two(c,t,d,55.,1.,'One of these is missing 2 cells.'),6.5,[(.2,'These two simulated worms are the same, except that we switched off two nerve cells in one of them.')]),(lambda c,t,d:two(c,t,min(d,99),0.,360/max(1,d-.8),'Count the long back-ups.',True),11.,[(.2,'The missing pair is A V A, the back-up cells. Here are six minutes. Every orange mark is a back-up of more than two seconds.'),('+.5','Sixteen above. Three below.')]),(close('2 cells do most of its long back-ups.','One filmed run each. In 5 more test runs without AVA, back-ups dropped too.'),5.,[(.2,'Two cells out of three hundred and two, and it still crawls. It just rarely holds a back-up.')])]
if DAY==8:                               # one second for every nerve cell
    g8=np.random.default_rng(8); an=np.arange(302)*2.39996; rr=17*np.sqrt(np.arange(302)+.5)
    def worm_(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t); n=int(302*min(1,(t-.6)/(d-1.6))) if t>.6 else 0
        for k in range(302): x,y=CX+rr[k]*math.cos(an[k]+t*.1)*1.25,850+rr[k]*math.sin(an[k]+t*.1)*1.25; on=k<n; c.drawCircle(x,y,9,P(GOLD if on else (60,78,112),a)); on and k>n-6 and c.drawCircle(x,y,24,P(GOLD,.5*a,blur=10))
        cap(c,'Count one nerve cell a second.',a); text(c,f'{n//60}:{n%60:02d}',CX,1440,110,color=GOLD,a=a,align='c',w='Bold'); note(c,'This worm has 302',a)
    D8=np.zeros((1100,W,4),np.uint8); D8[g8.integers(0,1100,86000),g8.integers(0,W,86000)]=(150,190,235,220); I8=skia.Image.fromarray(D8,skia.kRGBA_8888_ColorType)
    def you(c,t,d):
        a=fade(t,0,d,.4); bg(c,(0,0),t); u=float(ease((t-.3)/(d*.62))); c.save(); c.clipRect(skia.Rect(0,520,W,520+840*u)); c.drawImage(I8,0,520,skia.SamplingOptions(),skia.Paint(Alphaf=.8*a)); c.restore(); cap(c,'Now count yours.',a); note(c,'You have about 86 billion',a); yrs=int(2725*u); text(c,f'{yrs:,} years',CX,1470,110,color=GOLD,a=a,align='c',w='Bold')
    SC=[(worm_,8.,[(.2,'Say you count nerve cells, one every second. For this whole worm, it takes five minutes.')]),(you,8.,[(.2,'Now count your own. You have about eighty-six billion. It would take you about two thousand seven hundred years.')]),(close('302 is enough to crawl, eat and escape.','Human count: about 86 billion (Azevedo and others, 2009).'),5.,[(.2,'And still, three hundred and two are enough to crawl, eat and escape.')])]
if DAY==9:                               # the salt elevator
    R=Rec(FOOD2); NV=Nerves(R.names); PL=Plate(R,0,0,W,H); G=R.group; dr,at_=food2(); SA=np.convolve(at_(4,R.body[:,0]),np.ones(41)/41,'same'); k21=np.ones(21)/21; LL,RR=np.convolve(R.cells[:,R.ix['ASEL']],k21,'same'),np.convolve(R.cells[:,R.ix['ASER']],k21,'same')
    def lift(c,t,d,s0,sp,cp,hi=None):
        s=s0+t*sp; a=fade(t,-1,d+9,.4); bg(c,(0,0),t+2); v=float(np.interp(s,R.t,SA)); lo_,hi_=4.,16.; y=1370-(v-lo_)/(hi_-lo_)*820; note(c,f'Simulated worm, {sp:.0f} times faster',a); c.drawRoundRect(skia.Rect(CX-120,500,CX+120,1420),26,26,P((14,28,54),.9*a)); c.drawRoundRect(skia.Rect(CX-120,500,CX+120,1420),26,26,P((90,120,160),.5*a,2.5))
        for k in range(1,9): c.drawLine(CX-120,500+k*102,CX-90,500+k*102,P(GRAY,.7*a,3)); c.drawLine(CX+90,500+k*102,CX+120,500+k*102,P(GRAY,.7*a,3))
        c.drawLine(CX,500,CX,y-85,P(GRAY,.8*a,4)); c.drawRoundRect(skia.Rect(CX-100,y-85,CX+100,y+85),18,18,P((235,240,250),.13*a)); c.drawRoundRect(skia.Rect(CX-100,y-85,CX+100,y+85),18,18,P(WHITE,.9*a,4)); c.save(); c.clipRect(skia.Rect(CX-98,y-83,CX+98,y+83)); PL.draw(c,s,120,off=(0,y-H/2),nv=NV,act=act_(R,s),a=a,grid=False,scale_bar=False,mark=False,trail=0); c.restore()
        for X,q,C,n,l,ar in((200,LL,GOLD,'ASEL','more salt',-1),(W-200,RR,(130,180,255),'ASER','less salt',1)):
            b=float(np.interp(s,R.t,q)); c.drawCircle(X,900,60+50*b,P(C,.5*b*a,blur=26)); c.drawCircle(X,900,66,P(C,(.18+.8*b)*a)); p=skia.Path(); p.moveTo(X-26,900-ar*14*-1); p.moveTo(X-28,900+(12 if ar<0 else -12)); p.lineTo(X,900+(-22 if ar<0 else 22)); p.lineTo(X+28,900+(12 if ar<0 else -12)); c.drawPath(p,P((10,18,36),a,9)); text(c,n,X,1040,46,color=C,a=a,align='c',w='Bold'); text(c,l,X,1084,32,color=LT,a=a,align='c',w='Medium')
        text(c,'salt at its nose',CX,1470,34,color=LT,a=a,align='c',w='Medium'); cap(c,cp,a)
    SC=[(lambda c,t,d:lift(c,t,d,232.,3.,'Less salt: ASER fires.'),6.5,[(.2,'This simulated worm is riding down, to where there is less salt. One cell notices, A S E R.')]),(lambda c,t,d:lift(c,t,d,297.,3.,'More salt: its twin takes over.'),7.,[(.2,'A minute later it is going up. That cell is quiet now, and its twin on the other side, A S E L, takes over.')]),(close('One cell for more, its twin for less.','Left and right cells can do opposite jobs.',300.),5.,[(.2,'They look like twins, one on the left and one on the right. They do opposite jobs.')])]
if DAY==10:                              # five and a half minutes in reverse
    R=Rec(FOOD2); NV=Nerves(R.names); PL=Plate(R,0,0,W,H); G=R.group; dr,at_=food2(); a0,a1=165.6,504.7
    def tapes(c,t,d,s0,s1,cp,big=False):
        s=s0+(s1-s0)*float(np.clip(t/(d-.4),0,1)); a=fade(t,-1,d+9,.4); bg(c,(0,0),t+4); z=72. if big else 300.; o=(R.c[(R.t>a0)&(R.t<a1)].min(0)+R.c[(R.t>a0)&(R.t<a1)].max(0))/2; cam=o if big else R.at(R.cam,s); cy=850 if big else 760; c.save(); c.clipRect(skia.Rect(0,500,W,1180 if big else 1120)); dr(c,cam,z,CX,cy,a)
        if big:
            i,j=R.t.searchsorted([a0,s]); q=R.c[i:max(i+2,j):6]; q=np.stack([CX+(q[:,0]-o[0])*z,cy-(q[:,1]-o[1])*z],1); path(c,q,P(ORANGE,.3*a,14,blur=8)); path(c,q,P(ORANGE,a,5)); c.drawCircle(*map(float,q[-1]),12,P(WHITE,a)); c.drawCircle(*map(float,q[0]),10,P(TEAL,a))
        else: PL.draw(c,s,z,off=(0,cy-H/2),nv=NV,act=act_(R,s),a=a,grid=False,scale_bar=False,mark=False,trail=6)
        c.restore(); u=max(0.,min(s,a1)-a0); sp=(s1-s0)/max(.1,d-.4); note(c,'Simulated worm, '+('real speed' if sp<1.2 else f'{sp:.0f} times faster'),a)
        for X,r in((300,70+50*(1-u/340)),(W-300,70+50*u/340)):
            c.drawCircle(X,1290,r,P((36,48,78),a)); c.drawCircle(X,1290,r,P(ORANGE,.8*a,4)); 
            for q in range(3): w=-t*(2 if sp<1.2 else 6)+q*2.094; c.drawLine(X,1290,X+math.cos(w)*r*.8,1290+math.sin(w)*r*.8,P(ORANGE,.8*a,6))
        c.drawLine(300,1420,W-300,1420,P(ORANGE,.8*a,4)); text(c,f'{int(u)//60}:{int(u)%60:02d}',CX,1312,64,color=GOLD,a=a,align='c',w='Bold'); text(c,'in reverse',CX,1470,34,color=LT,a=a,align='c',w='Medium'); cap(c,cp,a)
    SC=[(lambda c,t,d:tapes(c,t,d,172.,172.+d-.4,'It is on food, going backward.'),6.,[(.2,'This simulated worm found food. Then it started to back up, and it did not stop.')]),(lambda c,t,d:tapes(c,t,d,a0,a1,'5 and a half minutes of it.',True),8.5,[(.2,'It crept backward for five and a half minutes. That is its whole path.')]),(close('One small addition did this.','A side effect of our own addition. We left it in the video.',520.),7.,[(.2,'We gave it a one-minute memory of food, and on food that memory keeps pushing the back-up cells. We did not see it coming.')])]
if DAY==12:                              # guess what breaks
    QZ=[('AFD','AFD',['finding salt','finding the cool side','backing up'],1,'First, a pair called A F D.','It can not find the cool side any more.'),('ASE','ASEL,ASER',['finding salt','crawling fast','feeling a tap'],0,'Next, the pair called A S E.','No more climbing toward salt.'),('AVB','AVB',['eating','sensing CO2','crawling fast'],2,'And last, A V B.','It loses most of its speed.')]
    def quiz(k):
        n,g,op,ok,v1,v2=QZ[k]; GI=[i for x in g.split(',') for i in(G(x) or [R.ix[x]])]
        def f(c,t,d):
            a=fade(t,0,d,.35); bg(c,(0,0),t+k*5); ro=.4*math.sin(t*.7); fx=float(np.mean([NV.soma[i][0] for i in GI])); L=np.zeros(302); L[GI]=1.; NV.draw(c,L,ro,CX,760,3.6,a=a,focus=fx,dim=.14); S_=NV._paths(ro)[2]
            for i in GI: x,y=CX+(S_[i][0]-fx)*3.6,760+S_[i][1]*3.6; c.drawCircle(float(x),float(y),26,P(GOLD,.9*a,4))
            rv=REV[k]; u=float(ease((t-rv)/.3)); cap(c,f'Switch off {n}. What breaks?',a); note(c,f'Question {k+1} of 3',a)
            for q,l in enumerate(op):
                y=1080+q*120; good=q==ok; C=TEAL if good else (60,78,112); c.drawRoundRect(skia.Rect(130,y,W-130,y+96),24,24,P(C if u>0 and good else (24,38,68),a*(.9 if not(u>0 and not good) else .4))); text(c,l,CX,y+64,44,color=(8,18,34) if u>.5 and good else WHITE,a=a*(1. if good or u==0 else 1-.65*u),align='c',w='Bold',shadow=not(u>0 and good))
            if t<rv: q=max(0,min(1,(rv-t)/2.2)); c.drawArc(skia.Rect(CX-40,960,CX+40,1040),-90,360*q,False,P(GOLD,a,9)); text(c,str(max(1,math.ceil(q*3))),CX,1016,44,color=GOLD,a=a,align='c',w='Bold')
        return f
    REV=[4.6,4.9,4.4]
    SC=[(quiz(0),8.,[(.1,'Guess what breaks. '+QZ[0][4]),(REV[0],QZ[0][5])]),(quiz(1),7.6,[(.2,QZ[1][4]),(REV[1],QZ[1][5])]),(quiz(2),7.2,[(.2,QZ[2][4]),(REV[2],QZ[2][5])]),(close('Some cells have one clear job.','Each pair was switched off in 5 test runs of the simulated worm.'),4.6,[(.2,'How many did you get?')])]
if DAY==13:                              # it can feel oxygen
    R=Rec(FOOD2); NV=Nerves(R.names); PL=Plate(R,0,0,W,H); G=R.group; dr,at_=food2(); sm=np.ones(121)/121; O2=np.convolve(np.pad(21-8*np.clip(at_(5,R.body[:,0]),0,1.3),60,'edge'),sm,'valid'); LV=[np.convolve(np.pad(R.cells[:,G(n) if n!='URX' else G('URX')].mean(1),60,'edge'),sm,'valid') for n in('URX','AQR','PQR')]; print('O2',O2.min(),O2.max())
    def gauge(c,t,d,s0,s1,cp):
        s=s0+(s1-s0)*float(np.clip(t/d,0,1)); a=fade(t,-1,d+9,.4); bg(c,(0,0),t+4); cam=R.at(R.cam,s); c.save(); c.clipRect(skia.Rect(0,480,W,960)); dr(c,cam,260,CX,720,a); PL.draw(c,s,260,off=(0,720-H/2),nv=NV,act=act_(R,s),a=a,grid=False,scale_bar=False,mark=False,trail=30); c.restore(); o=float(np.interp(s,R.t,O2)); sp=(s1-s0)/d; note(c,f'Simulated worm, {sp:.0f} times faster',a); X,Y,r=300,1240,170
        c.drawArc(skia.Rect(X-r,Y-r,X+r,Y+r),150,240,False,P((60,78,112),a,26)); z=(o-10)/12; c.drawArc(skia.Rect(X-r,Y-r,X+r,Y+r),150,240*z,False,P((130,200,255),a,26)); text(c,f'{o:.0f}%',X,Y+24,80,a=a,align='c',w='Bold'); text(c,'oxygen',X,Y+72,34,color=LT,a=a,align='c',w='Medium')
        for k,(n,q) in enumerate(zip(('URX','AQR','PQR'),LV)): v=float(np.interp(s,R.t,q)); y=1130+k*110; c.drawRoundRect(skia.Rect(690,y-30,980,y+30),14,14,P((30,44,74),a)); c.drawRoundRect(skia.Rect(690,y-30,690+290*v,y+30),14,14,P(GOLD,.95*a)); text(c,n,672,y+15,40,color=GOLD,a=a,align='r',w='Bold')
        cap(c,cp,a)
    SC=[(lambda c,t,d:gauge(c,t,d,95.,190.,'It can feel oxygen.'),7.5,[(.2,'This simulated worm can feel oxygen. Its food is a patch of bacteria, and bacteria use oxygen up.')]),(lambda c,t,d:gauge(c,t,d,190.,470.,'Quieter on food, louder off it.'),8.,[(.2,'On the food, these cells quiet down. Once it has left, they are back at full strength.')]),(close('Less oxygen means food is here.','URX, AQR and PQR: four cells that follow the oxygen level.',480.),5.,[(.2,'So for this worm, less oxygen can mean that food is here.')])]

def firework(c,M,n,cx,cy,z,a,C,lw=3.):
    for w in range(M.shape[1]):
        q=np.stack([cx+M[:n:12,w,0]*z,cy-M[:n:12,w,1]*z],1)
        if len(q)>1: path(c,q,P(C,.22*a,lw*2.6,blur=5)); path(c,q,P(C,.85*a,lw))
        c.drawCircle(float(q[-1][0]),float(q[-1][1]),lw*1.7,P(WHITE,a))
def crowd(f): z=np.load(r_+f); M=z['all_mid']*float(z['all_mid_scale'])+float(z['all_mid_offset']); return M-M[:1]
if DAY in(14,19): M0=crowd('bare_plate_crowd.npz'); M1=crowd(('scrambled' if DAY==14 else 'wiring_alone')+'_bare_crowd.npz'); FA=[float(np.median(np.linalg.norm(m,axis=2).max(0))) for m in(M0,M1)]; print('middle worm, farthest mm',FA)
if DAY==14:                              # scrambled wiring
    g14=np.random.default_rng(14); an=np.arange(48)/48*2*math.pi; E0_=[(k,(k+int(g14.integers(2,9)))%48) for k in range(48) for _ in(0,1)]; pr=g14.permutation(48); E1_=[(a,int(pr[b])) for a,b in E0_]
    def ring(c,t,d):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+4); u=float(ease((t-1.8)/2.4)); X=lambda k,r=360:(CX+r*math.cos(an[k]+t*.05),900+r*math.sin(an[k]+t*.05))
        for (p,q),(p2,q2) in zip(E0_,E1_):
            x0,y0=X(p); xa,ya=X(q); xb,yb=X(q2); x1,y1=xa*(1-u)+xb*u,ya*(1-u)+yb*u; pa=skia.Path(); pa.moveTo(x0,y0); pa.quadTo(CX+(x0+x1-2*CX)*.22,900+(y0+y1-1800)*.22,x1,y1); C=tuple(i*(1-u)+j*u for i,j in zip(TEAL,ORANGE)); c.drawPath(pa,P(C,.5*a,2.4))
        for k in range(48): c.drawCircle(*X(k),13,P(WHITE,a)); 
        note(c,'An illustration. The real map has 302 cells',a); cap(c,'We shuffled its wiring.',a)
    def cmp(c,t,d):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+8); n=max(2,int(3600*min(1,t/(d*.62)))); note(c,'24 simulated worms each, six minutes from one point',a)
        for y,M,l,C in((740,M0,'real map',TEAL),(1240,M1,'scrambled',ORANGE)): c.save(); c.clipRect(skia.Rect(0,y-250,W,y+240)); firework(c,M,n,CX,y,5.4,a,C,2.4); c.restore(); text(c,l,60,y-190,44,color=C,a=a,w='Bold')
        cap(c,'Same worm, scrambled map.',a); u=float(ease((t-d*.62)/.5)); [text(c,f'{v:.1f} mm',W-60,y-190,44,a=a*u,align='r',w='Bold') for y,v in((740,FA[0]),(1240,FA[1]))]
    SC=[(ring,6.5,[(.2,'This simulated worm runs on a real wiring map. We shuffled it, so the same connections go to the wrong cells.')]),(cmp,8.5,[(.2,'With the real map, they go all over the place. With a scrambled one, they barely leave the start.')]),(close('Which cell talks to which matters.','One shuffle of the five we tried. Both have our 42 added connections, and settings tuned for the real map.'),7.,[(.2,'To be fair, our settings were tuned for the real map. Still, which cell talks to which clearly matters here.')])]
if DAY==15:                              # a thermometer made of two cells
    HU=[r_+f'food_hungry_part{k}of3.npz' for k in(1,2,3)]; R=Rec(HU); NV=Nerves(R.names); PL=Plate(R,0,0,W,H); G=R.group; dn=np.load(r_+'food_hungry_crowd.npz')['warm_direction'][0].astype(float); TT=20+(R.body[:,0]-25)@dn; TT=np.convolve(np.pad(TT,20,'edge'),np.ones(41)/41,'valid'); AF=np.convolve(R.cells[:,G('AFD')].mean(1),np.ones(9)/9,'same'); GI=G('AFD')
    def therm(c,t,d,s0,sp,cp):
        s=s0+t*sp; a=fade(t,-1,d+9,.4); bg(c,(0,0),t+4); v=float(np.interp(s,R.t,TT)); f=float(np.interp(s,R.t,AF)); note(c,f'Simulated worm, {sp:.0f} times faster',a); x=230; y0,y1=560,1330; c.drawRoundRect(skia.Rect(x-34,y0,x+34,y1+20),34,34,P((14,28,54),a)); lo,hi=18.55,19.05; z=(v-lo)/(hi-lo); C=ORANGE if f>.5 else (130,180,255); y=y1-(y1-y0-40)*z; c.drawRoundRect(skia.Rect(x-20,y,x+20,y1+10),20,20,P(C,.95*a)); c.drawCircle(x,y1+40,62,P(C,.95*a)); c.drawRoundRect(skia.Rect(x-34,y0,x+34,y1+20),34,34,P((150,170,200),.7*a,3))
        for q in range(6): yy=y1-(y1-y0-40)*q/5; c.drawLine(x+44,yy,x+70,yy,P(GRAY,.9*a,3)); text(c,f'{lo+(hi-lo)*q/5:.2f}°'[:-1]+'°',x+82,yy+9,26,color=LT,a=a,w='Medium')
        text(c,f'{v:.2f} °C',x,y1+165,52,color=C,a=a,align='c',w='Bold'); L=np.zeros(302); L[GI]=f; ro=.35*math.sin(t*.6); fx=float(np.mean([NV.soma[i][0] for i in GI])); c.save(); c.clipRect(skia.Rect(420,520,W,980)); NV.draw(c,L,ro,760,760,3.4,a=a,focus=fx,dim=.15); c.restore(); S_=NV._paths(ro)[2]
        for i in GI: X,Y=760+(S_[i][0]-fx)*3.4,760+S_[i][1]*3.4; c.drawCircle(float(X),float(Y),24,P(GOLD,.8*a,4)); f>.3 and c.drawCircle(float(X),float(Y),40,P(GOLD,.5*f*a,blur=18))
        text(c,'AFD',760,1010,48,color=GOLD,a=a,align='c',w='Bold'); text(c,'fires' if f>.5 else 'quiet',760,1056,36,color=LT,a=a,align='c',w='Medium'); PL.draw(c,s,300,off=(220,1260-H/2),nv=NV,act=act_(R,s),a=a,grid=False,scale_bar=False,mark=False,trail=6); cap(c,cp,a)
    SC=[(lambda c,t,d:therm(c,t,d,336.,8.,'Getting cooler: quiet.'),7.,[(.2,'These two nerve cells are a thermometer. While this simulated worm crawls to a cooler place, they stay quiet.')]),(lambda c,t,d:therm(c,t,d,488.,6.,'Getting warmer: they fire.'),7.5,[(.2,'Now it gets warmer, by a few hundredths of a degree. That is enough. They fire.')]),(close('They feel hundredths of a degree.','Each millimeter of this plate is only 0.05 °C warmer or cooler.'),5.,[(.2,'One millimeter of this plate changes the warmth by only a twentieth of a degree.')])]
if DAY==16:                              # nine taps
    Q=Rec(r_+'tap.npz'); NV=Nerves(Q.names); PL=Plate(Q,0,0,W,H); TP=[e[0] for e in Q.ev]; MM=[]
    for e in TP: i=int(np.searchsorted(Q.t,e)); w=np.convolve(Q.v,np.ones(20)/20,'same')[i:i+120]; MM.append(float(-w[w<0].sum()*.025))
    print('mm back',np.round(MM,2)); BT=1.05; GO=3.6
    def drum(c,t,d,run):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+2); k=-1 if not run else min(8,int(max(0,t-.2)/BT)); u=(t-.2)-k*BT if run else 0.; e=TP[max(k,0)]; s=e+u if run else e-4+t; note(c,'Simulated worm, real speed, one second of each answer' if run else 'Simulated worm, real speed',a)
        if run and 0<=u<1.4:
            for z in(0,.1,.2):
                if u>z: q=u-z; c.drawCircle(CX,760,40+q*760,P(WHITE,.6*a*max(0,1-q/.8),5))
        PL.draw(c,s,330,off=(0,760-H/2),nv=NV,act=act_(Q,s),a=a,grid=False,scale_bar=False,mark=False,trail=1.2)
        for j in range(9):
            x=132+j*102; on=run and j<=k; h=MM[j]/max(MM)*230*(float(ease(u/.5)) if j==k else 1.) if on else 0; c.drawRoundRect(skia.Rect(x-34,1390-h,x+34,1390),12,12,P(ORANGE,.9*a)) if h>2 else None; c.drawCircle(x,1424,14,P(WHITE if on else (60,78,112),a))
        text(c,'how far it backed up',CX,1485,32,color=LT,a=a,align='c',w='Medium'); cap(c,f'Tap {k+1} of 9' if run else 'We tapped it 9 times.',a)
    SC=[(lambda c,t,d:drum(c,t,d,False),4.,[(.2,'We tapped the plate of this simulated worm nine times.')]),(lambda c,t,d:drum(c,t,d,True),9*BT+.7,[(9*BT-2.3,'And it still answers the ninth one.')]),(close('It never gets used to it.','A real worm does. Ours can\u2019t learn yet.'),6.,[(.2,'A real worm would soon ignore the taps. Ours never does, because it can not learn yet.')])]
    HITS=[(1,.2+BT*k) for k in range(9)]
if DAY==17:                              # feel, decide, move
    CLS=dict(feel='ADE ADF ADL AFD ALM ALN AQR ASE ASG ASH ASI ASJ ASK AVM AWA AWB AWC BAG CEP FLP IL1 IL2 OLL OLQ PDE PHA PHB PHC PLM PLN PQR PVD PVM URA URB URX URY I5'.split(),move='VA VB VC VD DA DB DD AS RMD RME RMF RMH SMB SMD SIA SIB SAB HSN M1 M2 M3 M4 M5 MC NSM PDA PDB DVB AVL'.split())
    def cl(n):
        b=n
        for k,v in CLS.items():
            if any(n==x or (n.startswith(x) and (n[len(x):] in('L','R','D','V','DL','DR','VL','VR') or n[len(x):].isdigit())) for x in v): return k
        return 'decide'
    CC=np.array([cl(n) for n in R.names]); CN={k:int((CC==k).sum()) for k in('feel','decide','move')}; print(CN); CO=dict(feel=GOLD,decide=(190,150,255),move=TEAL)
    def jobs(c,t,d,k,cp,l):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+2); note(c,'All 302 nerve cells, by their main job',a); ro=t*.45+(['feel','decide','move','all'].index(k))*1.2
        L=np.where((CC==k)|(k=='all'),.85,0.); mk={i:CO[CC[i]] for i in range(302)}; u=float(ease(t/.7)); NV.draw(c,L*u,ro,CX,800,1.22,a=a,mark=mk,dim=.2)
        if k!='all': NV.draw(c,L*u,ro,CX+60,1200,2.6,a=a,mark=mk,dim=.2,focus=-215); text(c,l,CX,1450,44,color=CO[k],a=a,align='c',w='Bold')
        else: [text(c,q,CX+(j-1)*300,1100,46,color=CO[q],a=a,align='c',w='Bold') for j,q in enumerate(('feel','decide','move'))]
        cap(c,cp,a)
    SC=[(lambda c,t,d:jobs(c,t,d,'feel','These cells feel.','touch, smell, salt, warmth, light'),5.5,[(.2,'Some nerve cells feel. They pick up touch, smell, salt, warmth and light, and many of them end at the nose.')]),(lambda c,t,d:jobs(c,t,d,'decide','These sit in between.','they weigh it all up'),5.5,[(.2,'These sit in between. They take in what the others feel, and settle on forward or backward.')]),(lambda c,t,d:jobs(c,t,d,'move','These move the body.','they pull the muscles'),5.,[(.2,'And these pull on the muscles, all along the body.')]),(lambda c,t,d:jobs(c,t,d,'all','Feel. Decide. Move.',''),5.,[(.2,'Feel, decide, move. Many cells do more than one job, so this shows the main one.')])]
if DAY==18:                              # what a smell looks like
    R=Rec(FOOD2); NV=Nerves(R.names); pm=np.load(r_+'food_worm2_plate.npz')['plate_start'].astype(float); SM_=pm[1]; dr,at_=food2(); hd=R.body[:,0]; SH=at_(1,hd); OO=np.array([11.5,15.]); mx=SM_.max(); N_=128; h_=lambda p:np.clip((at_(1,np.clip(p,0,49.9))/mx-.25)/.75,0,None)
    def hills(c,t,d,s0,s1,cp,sp):
        s=s0+(s1-s0)*float(np.clip(t/(d-.4),0,1)); a=fade(t,-1,d+9,.4); bg(c,(0,0),t+2); note(c,f'Simulated worm, about {sp:.0f} times faster',a); w=.5+t*.05+s0*.002; cw,sw=math.cos(w),math.sin(w); g=np.linspace(-8,8,46)
        def pj(x,y,h): X=x*cw-y*sw; Y=x*sw+y*cw; return np.stack([CX+X*50,1190+Y*21-h*520],-1)
        for k in range(46):
            for q in(0,1):
                L=np.stack([np.full(46,g[k]),g],1) if q==0 else np.stack([g,np.full(46,g[k])],1); H_=h_(L+OO); z=pj(L[:,0],L[:,1],H_); m=float(H_.mean())
                for b in range(0,45,3): v=float(H_[b:b+4].mean()); path(c,z[b:b+4],P(tuple(i*(1-v)+j*v for i,j in zip((40,70,120),(170,255,140))),(.25+.6*v)*a,2.))
        i=max(2,int(np.searchsorted(R.t,s))); q=hd[:i:10]; zz=pj(q[:,0]-OO[0],q[:,1]-OO[1],h_(q)); path(c,zz,P(GOLD,.4*a,14,blur=7)); path(c,zz,P(GOLD,a,5)); c.drawCircle(*map(float,zz[-1]),30,P(GOLD,.6*a,blur=14)); c.drawCircle(*map(float,zz[-1]),12,P(WHITE,a)); cap(c,cp,a)
    SC=[(lambda c,t,d:hills(c,t,d,0.,34.,'What a smell looks like.',34/5.6),6.,[(.2,'If you could see a smell, it might look like this. High ground is where the food smells strongest.')]),(lambda c,t,d:hills(c,t,d,34.,150.,'The gold line is the worm.',116/7.6),8.,[(.2,'The gold line is a simulated worm. It has no eyes and no map. It only smells what is right at its nose.')]),(close('It climbs the smell, step by step.','We picked this worm because it finds food, as 29 of 48 did.'),5.,[(.2,'And that is enough to climb the hill, and find the food.')])]
if DAY==19:                              # our 42 connections out
    A19=json.load(open(HOME+'cell-shapes/added-connections.json')); ce=lambda w:[i for i,n in enumerate(R.names) if any(n==x or (n[:len(x)]==x and n[len(x):] in('L','R','V','D','DL','DR','VL','VR')) for x in w)]; CE_=[[np.mean([NV.soma[i] for i in ce(q)],axis=0) for q in x] for x in A19]; WA=Rec(r_+'wiring_alone_bare_part1of2.npz'); PW_=Plate(WA,0,0,W,H)
    def cut_(c,t,d):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+2); n=42-int(42*float(np.clip((t-2.2)/3.2,0,1))); z=1.25; NV.draw(c,act_(R,150+t)*.6,.2*math.sin(t*.4),CX,800,z,a=a); cr=math.cos(.2*math.sin(t*.4)); sr=math.sin(.2*math.sin(t*.4))
        for k,(p,q) in enumerate(CE_[:n]):
            P2=[(CX+float(v[0])*z,800-float(v[1]*cr-v[2]*sr)*z) for v in(p,q)]; own=abs(P2[0][0]-P2[1][0])<3; h=(60+20*(k%9))*(1 if k%2 else -1); pa=skia.Path(); pa.moveTo(*P2[0]); pa.cubicTo(P2[0][0]-(60 if own else 0),P2[0][1]-h,P2[1][0]+(60 if own else 0),P2[1][1]-h,*P2[1]); pt=P((225,236,255),.8*a,2.8); pt.setPathEffect(skia.DashPathEffect.Make([12,8],float(-t*14))); c.drawPath(pa,pt)
        text(c,str(n),CX,1260,150,color=GOLD,a=a,align='c',w='Bold'); text(c,'connections we added',CX,1320,38,color=LT,a=a,align='c',w='Medium'); note(c,'Cell shapes: OpenWorm. Layout for display',a); cap(c,'What if we take ours out?',a)
    def road(c,t,d):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+6); note(c,'The middle one of 24 simulated worms, 6 minutes',a); u=float(ease(t/(d*.6)))
        for y,Q,p_,l,C,v,s0 in((720,R,PL,'with them',TEAL,FA[0],128.),(1130,WA,PW_,'without them',ORANGE,FA[1],60.)):
            c.save(); c.clipRect(skia.Rect(0,y-150,W,y+130)); p_.draw(c,s0+t,250,off=(0,y-H/2),nv=NV,act=act_(Q,s0+t),a=a,grid=False,scale_bar=False,mark=False,trail=3); c.restore(); text(c,l,70,y-120,42,color=C,a=a,w='Bold'); yy=y+170; c.drawLine(70,yy,W-70,yy,P((60,78,112),a,10)); c.drawLine(70,yy,70+(W-140)*v/28*u,yy,P(C,a,16)); text(c,f'{v*u:.1f} mm away',W-70,y-120,44,a=a,align='r',w='Bold')
        cap(c,'Without them, it goes nowhere.',a)
    SC=[(cut_,7.,[(.2,'This simulated worm runs on a real wiring map, plus forty-two connections that we added by hand.'),('+.2','Let us take ours out.')]),(road,8.,[(.2,'With them, the middle worm gets twenty-six and a half millimeters away in six minutes. Without them, one point six.')]),(close('The map alone isn\u2019t enough yet.','That is why we say so in every description.'),6.,[(.2,'So a lot of what you see comes from what we added. We want to need fewer of them.')])]
if DAY==20:                              # which way will it go
    A=R.cells[:,G('AVA')].mean(1)>.5; dd_=np.diff(np.r_[0,A.astype(int),0]); BK=[]
    for i,j in zip(np.flatnonzero(dd_==1),np.flatnonzero(dd_==-1)-1):
        if R.t[j]-R.t[i]>=1 and i>=160 and j+240<len(R.t): u=R.c[i]-R.c[i-160]; w=R.c[j+240]-R.c[j+80]; BK.append((float(R.t[i]),float(R.t[j]),math.degrees(math.atan2(u[0]*w[1]-u[1]*w[0],float(u@w)))))
    print([(round(a,1),round(b-a,1),round(g)) for a,b,g in BK]); NB=len(BK)
    def dial(c,t,d,many,cp):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+2); X,Y,r=CX,900,350; c.drawCircle(X,Y,r,P((14,28,54),.8*a)); c.drawCircle(X,Y,r,P((110,140,185),.7*a,4)); 
        for q in range(36): w=q*math.pi/18; l=26 if q%9==0 else 12; c.drawLine(X+math.sin(w)*(r-l),Y-math.cos(w)*(r-l),X+math.sin(w)*r,Y-math.cos(w)*r,P(GRAY,.9*a,4 if q%9==0 else 2))
        text(c,'straight on',X,Y-r-20,32,color=LT,a=a,align='c',w='Medium'); text(c,'right back',X,Y+r+48,32,color=LT,a=a,align='c',w='Medium'); st=(d-1.)/NB if many else d; k=min(NB-1,int(t/st)) if many else 5
        for q in range(k if many else 0): w=math.radians(-BK[q][2]); c.drawLine(X,Y,X+math.sin(w)*(r-50),Y-math.cos(w)*(r-50),P(TEAL,.45*a,6))
        g=-BK[k][2]; z=float(ease((t-k*st)/(st*.75))) if many else float(ease((t-2.5)/1.6)); w=math.radians(g*z); c.drawLine(X,Y,X+math.sin(w)*(r-40),Y-math.cos(w)*(r-40),P(GOLD,a,12)); c.drawCircle(X,Y,20,P(GOLD,a))
        if not many: s=BK[k][0]-2+t*(BK[k][1]-BK[k][0]+7)/d; PL.draw(c,s,170,off=(0,Y-H/2),nv=NV,act=act_(R,s),a=a,grid=False,scale_bar=False,mark=False,trail=5)
        text(c,f'{abs(BK[k][2])*z:.0f}°',CX,1420,100,color=GOLD,a=a,align='c',w='Bold'); note(c,f'Back-up {k+1} of {NB}' if many else 'Simulated worm, one back-up',a); cap(c,cp,a)
    SC=[(lambda c,t,d:dial(c,t,d,False,'It backs up. Which way next?'),6.,[(.2,'Every time this simulated worm backs up, it can leave in a new direction. The needle shows how far it turned.')]),(lambda c,t,d:dial(c,t,d,True,'Twelve back-ups, 12 answers.'),9.,[(.2,'Here are twelve of them, from six minutes. Some are small, some send it right back where it came from.')]),(close('It wanders just as much without one.','Over many tests, it turns no more after a back-up than at any other time.'),5.,[(.2,'But here is the catch. Over many tests, it turns no more after a back-up than at any other time.')])]
if DAY==21:                              # can it trip over itself
    b=R.body; dm=np.linalg.norm(b[:,:6,None]-b[:,None,-8:],axis=3).min((1,2)); QT=93.6; TI=[]
    for i in np.argsort(dm):
        if all(abs(R.t[i]-x)>8 for x in TI): TI.append(float(R.t[i]))
        if len(TI)==4: break
    TI.sort(); print('coils',TI,[float(dm[int(x*40)]) for x in TI])
    def coil(c,t,d):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+2); s=QT-1.6+(t if t<1.2 else 1.2+(t-1.2)*.4/(2.4) if t<3.6 else 1.6+(t-3.6)); note(c,'Simulated worm, '+('real speed' if t<1.2 or t>=3.6 else '6 times slower'),a); PL.draw(c,s,760,off=(0,900-H/2),nv=NV,act=act_(R,s),a=a,grid=False,scale_bar=False,mark=False,trail=2); u=fade(t,3.,4.,.25); p=R.at(R.body,s); m=(p[0]+p[-3])/2; cm=R.at(R.cam,s); c.drawCircle(CX+float(m[0]-cm[0])*760,900-float(m[1]-cm[1])*760,90,P(GOLD,u*a,6)); cap(c,'Its head meets its tail.',a)
    def four(c,t,d):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+6); note(c,'Simulated worm, its 4 tightest curls in 6 minutes',a)
        for k,x in enumerate(TI): X,Y=CX+(-250 if k%2==0 else 250),700+(k//2)*440; u=float(ease((t-.35*k)/.4)); s=x+.5*math.sin(t*1.2+k); c.save(); c.clipRect(skia.Rect(X-240,Y-215,X+240,Y+215)); PL.draw(c,s,380,off=(X-W/2,Y-H/2),nv=NV,act=act_(R,s),a=a*u,grid=False,scale_bar=False,mark=False,trail=.6); c.restore(); text(c,f'{int(x)//60}:{int(x)%60:02d}',X,Y+205,34,color=LT,a=a*u,align='c',w='Medium')
        cap(c,'It bends almost double.',a)
    SC=[(coil,6.,[(.2,'Can a worm trip over itself? Watch this simulated one curl up, until its head meets its tail.')]),(four,7.,[(.2,'These are its four tightest curls in six minutes. Nobody drew these loops. They come out of its own bending.')] ),(close('Loops nobody drew.','Nothing in our model stops the body from crossing itself. In a real worm, it would touch.'),5.5,[(.2,'In our model, the body can cross itself. A real one would have to push past.')])]
if DAY==22:                              # why it never feels full
    R=Rec(FOOD2); NV=Nerves(R.names); PL=Plate(R,0,0,W,H); G=R.group; dr,at_=food2(); HG=np.concatenate([np.load(f)['film_hunger'] for f in FOOD2]).astype(float); print('hunger',HG.max(),HG.min())
    def tank(c,t,d,s0,s1,cp,line=False):
        s=s0+(s1-s0)*float(np.clip(t/(d-.3),0,1)); a=fade(t,-1,d+9,.4); bg(c,(0,0),t+2); cam=R.at(R.cam,s); c.save(); c.clipRect(skia.Rect(0,480,W,900)); dr(c,cam,240,CX,690,a); PL.draw(c,s,240,off=(0,690-H/2),nv=NV,act=act_(R,s),a=a,grid=False,scale_bar=False,mark=False,trail=20); c.restore(); v=float(np.interp(s,R.t,HG)); note(c,f'Simulated worm, {(s1-s0)/(d-.3):.0f} times faster',a); x0,x1,y=110,W-110,1160; X=lambda h:x0+(x1-x0)*h/.6; c.drawRoundRect(skia.Rect(x0,y-46,x1,y+46),30,30,P((30,44,74),a)); c.drawRoundRect(skia.Rect(x0,y-46,X(v),y+46),30,30,P(ORANGE,.95*a)); text(c,'hunger',x0,y-72,42,color=ORANGE,a=a,w='Bold'); text(c,f'{v:.2f}',x1,y-72,60,color=ORANGE,a=a,align='r',w='Bold'); u=1. if line else 0.
        if line: u=float(ease(t/.8)); c.drawLine(X(.3),y-90,X(.3),y+100,P(TEAL,u*a,8)); text(c,'full enough to rest: 0.30',X(.3),y+150,40,color=TEAL,a=u*a,align='c',w='Bold')
        cap(c,cp,a)
    SC=[(lambda c,t,d:tank(c,t,d,100.,300.,'It eats, and gets less hungry.'),7.,[(.2,'This simulated worm carries a hunger number. While it eats, the number goes down.')]),(lambda c,t,d:tank(c,t,d,300.,470.,'It stops just short of full.',True),8.,[(.2,'Below zero point three it would feel full and rest. It got to zero point three two, and then it left its food.')]),(close('Resting when full isn\u2019t on our list.','A real worm can eat its fill and rest. Ours doesn\u2019t do that reliably, so we don\u2019t claim it.',300.),6.,[(.2,'So it never rests. That is one ability we tested, and do not claim.')])]
if DAY==23:                              # the cells that never woke up
    MX=R.cells.max(0); QU=np.flatnonzero(MX<=.2); print('quiet',len(QU),[R.names[i] for i in QU]); QS=set(QU.tolist())
    def dark(c,t,d,k,cp):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+2); ro=t*.4+k; s=150+t; A=act_(R,s); note(c,'Simulated worm, real speed' if k==0 else 'Blue = never got past a fifth of full strength',a); L=A.copy() if k==0 else A*.18; mk={}; u=float(ease(t/1.))
        if k: L[QU]=.4*u; mk={i:(110,170,255) for i in QU}
        NV.draw(c,L,ro,CX,760,1.22,a=a,mark=mk,dim=.2); NV.draw(c,L,ro,CX+40,1130,2.9,a=a,mark=mk,dim=.2,focus=-225)
        if k: text(c,str(int(46*u)),CX,1420,130,color=(130,185,255),a=a,align='c',w='Bold'); text(c,'of 302',CX,1470,36,color=LT,a=a,align='c',w='Medium')
        cap(c,cp,a)
    SC=[(lambda c,t,d:dark(c,t,d,0,'These cells are busy.'),5.,[(.2,'This is every nerve cell of our simulated worm at work. But not all of them took part.')]),(lambda c,t,d:dark(c,t,d,1,'These never woke up.'),7.,[(.2,'In six minutes on an empty plate, forty-six cells stayed almost silent the whole time. Here they are, in blue.')]),(close('Quiet for a reason, or a mistake?','This plate had no food, no danger and no other worms.'),7.,[(.2,'Some may have had nothing to do on an empty plate. Others may be wrong in our model. We do not know yet which is which.')])]
if DAY==24:                              # this striped picture is a worm
    b=R.body; dv=np.diff(b,axis=1); th=np.unwrap(np.arctan2(dv[...,1],dv[...,0]),axis=1); KP=np.diff(th,axis=1); KP=np.clip(KP/np.percentile(abs(KP),97),-1,1); S24=118.; i0=int(S24*40); KNN=16*40; KK_=KP[i0:i0+KNN]; im=np.zeros((23,KNN,4),np.uint8); v=KK_.T[...,None]; im[...,:3]=np.where(v>0,np.array([255,170,80])*v+np.array([12,22,46])*(1-v),np.array([70,170,255])*-v+np.array([12,22,46])*(1+v)).astype(np.uint8); im[...,3]=255; KI=skia.Image.fromarray(np.ascontiguousarray(im),skia.kRGBA_8888_ColorType); AV=R.cells[:,G('AVA')].mean(1)
    def kymo(c,t,d,u0,u1,cp,mark=False):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+2); u=u0+(u1-u0)*float(np.clip(t/(d-.3),0,1)); s=S24+16*u; note(c,'Simulated worm. Its bends, head at the top',a); x0,x1,y0,y1=70,W-70,980,1400; x=x0+(x1-x0)*u; c.save(); c.clipRect(skia.Rect(x0,y0,x,y1)); c.drawImageRect(KI,skia.Rect(0,0,KNN,23),skia.Rect(x0,y0,x1,y1),skia.SamplingOptions(skia.CubicResampler.Mitchell()),skia.Paint(Alphaf=a)); c.restore(); c.drawRect(skia.Rect(x0,y0,x1,y1),P((110,140,185),.6*a,2)); c.drawLine(x,y0-14,x,y1+14,P(WHITE,a,4)); text(c,'head',x0,y0-20,30,color=LT,a=a,w='Medium'); text(c,'tail',x0,y1+44,30,color=LT,a=a,w='Medium'); text(c,'time',x1,y1+44,30,color=LT,a=a,align='r',w='Medium'); PL.draw(c,s,330,off=(0,720-H/2),nv=NV,act=act_(R,s),a=a,grid=False,scale_bar=False,mark=False,trail=4)
        if mark: w=(122.15-S24)/16,(130.15-S24)/16; z=float(ease(t/.6)); c.drawRect(skia.Rect(x0+(x1-x0)*w[0],y0-6,x0+(x1-x0)*w[1],y1+6),P(WHITE,z*a,6)); text(c,'backward',x0+(x1-x0)*sum(w)/2,y0-22,38,a=z*a,align='c',w='Bold')
        cap(c,cp,a)
    SC=[(lambda c,t,d:kymo(c,t,d,0.,.62,'This picture is a worm moving.'),8.,[(.2,'This striped picture is a simulated worm, crawling. Orange is a bend to one side. Blue is a bend to the other.'),('+.3','Stripes that lean one way mean forward.')]),(lambda c,t,d:kymo(c,t,d,.62,1.,'The stripes flip: it backs up.',True),7.,[(.2,'And here they lean the other way. That is the worm backing up.')]),(close('One look, and you can read its path.','Worm researchers use pictures like this one too.'),5.,[(.2,'Once you can read the stripes, you can see every move at a glance.')])]
if DAY==26:                              # how small is this worm
    IA=[R.ix['AVAL']]
    def zoom(c,t,d):
        a=fade(t,-1,d+9,.4); u=float(np.clip((t-.6)/(d-1.4),0,1)); lz=math.log(40000.)*(1-u)+math.log(17.5)*u; z=math.exp(lz); s=150.; bg(c,(0,0),t); note(c,'Simulated worm on its plate',a); cam=R.at(R.cam,s); hd_=R.at(R.body,s)[2]; w=float(ease((u-.35)/.35)); cm=hd_*(1-w)+cam*w; cy=880
        if z<30: q=z*25; c.drawRoundRect(skia.Rect(CX-q,cy-q,CX+q,cy+q),18,18,P((70,95,140),.5*a)); c.drawRoundRect(skia.Rect(CX-q,cy-q,CX+q,cy+q),18,18,P(TEAL,.8*a,4))
        if z<3000: PL.draw(c,s,z,off=(0,cy-H/2),nv=NV,act=act_(R,s),a=a*float(np.clip((3000-z)/1500,0,1)),grid=False,scale_bar=False,mark=False,trail=0,cam=cm)
        if z>1200: k=float(np.clip((z-1200)/1500,0,1)); zz=z/1000.; far=float(np.clip((z-4000)/8000,0,1)); L=act_(R,s)*(.8-.7*far)+.05; L[IA]=.9; fx=float(NV.soma[IA[0]][0]); sy=float(NV._paths(.2)[2][IA[0]][1]); NV.draw(c,L,.2,CX,cy-sy*zz*(1-w),zz,a=a*k,focus=fx,dim=.25-.15*far,mark={IA[0]:GOLD})
        L,l=(.01,'a hundredth of a millimeter') if z>14000 else (.1,'a tenth of a millimeter') if z>1500 else (1.,'1 millimeter') if z>90 else (10.,'1 centimeter'); c.drawLine(CX-L*z/2,1400,CX+L*z/2,1400,P(WHITE,a,6)); text(c,l,CX,1456,44,a=a,align='c',w='Bold'); cap(c,'One nerve cell.' if z>9000 else 'The head of the worm.' if z>1500 else 'The whole worm.' if z>90 else 'Its whole world.',a)
    SC=[(zoom,13.,[(.2,'This is a nerve cell in the head of our simulated worm. Let us zoom out.'),(5.6,'The whole worm is one millimeter long.'),(9.2,'And this plate, five centimeters wide, is its whole world.')]),(close('One millimeter of worm.','The plate it lives on is 50 millimeters wide.'),5.,[(.2,'Everything on this channel happens in an animal the size of a comma.')])]
if DAY==30:                              # inside one simulated nerve cell
    def bucket(c,t,d,mode,cp):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+2); note(c,'An illustration of how the model works',a); T_=2.4 if mode<2 else 2.4+.5*int(t/2.4); u=(t%2.4)/2.4; k=int(t/2.4); tired=min(.75,.25*k) if mode==1 else 0.; lv=min(1,u/.7)*(1-tired); tip=float(ease((u-.72)/.08))*float(ease((1.-u)/.12)) if lv>.9 else 0.; X,Y=CX,950; c.save(); c.rotate(-52*tip,X,Y+60); p=skia.Path(); p.moveTo(X-150,Y-160); p.lineTo(X+150,Y-160); p.lineTo(X+110,Y+160); p.lineTo(X-110,Y+160); p.close(); c.save(); c.clipPath(p,True); f=lv*(1-tip); c.drawRect(skia.Rect(X-160,Y+160-300*f,X+160,Y+160),P(GOLD,.9*a)); c.restore(); c.drawPath(p,P(WHITE,.9*a,7)); c.restore()
        g=np.random.default_rng(int(t*20)//3)
        for q in range(9):
            z=((t*1.3+q*.37)%1.); x=X-90+q*22; c.drawCircle(x+(q-4)*18*(1-z),560+z*230,9,P(TEAL if q%4 else ORANGE,a*(1-z*.3)*(1 if u<.7 else .2)))
        if tip>.2:
            for q in range(14): z=min(1,(tip-.2)*1.25); c.drawCircle(X-170-q*9*z-g.random()*30,Y+40+q*20*z,10,P(GOLD,a))
            text(c,'on!',X-330,Y-60,90,color=GOLD,a=a,align='c',w='Bold')
        text(c,'what other cells send',X,535,34,color=LT,a=a,align='c',w='Medium'); mode==1 and text(c,f'tired: {100*tired:.0f}%',X,1230,44,color=ORANGE,a=a*float(tired>0),align='c',w='Bold'); cap(c,cp,a)
    def many(c,t,d):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+2); s=150+t; lv=R.at(R.cells,s); note(c,'302 levels, recorded from the simulated worm, real speed',a)
        for k in range(302): x,y=112+(k%17)*53.5,530+(k//17)*50; v=float(lv[k]); c.drawRect(skia.Rect(x-17,y-17,x+17,y+17),P((90,120,165),.5*a,2)); c.drawRect(skia.Rect(x-17,y+17-34*v,x+17,y+17),P(GOLD if v>.5 else (120,140,175),.95*a))
        cap(c,'302 buckets, 40 times a second.',a)
    SC=[(lambda c,t,d:bucket(c,t,d,0,'A nerve cell is like a bucket.'),6.5,[(.2,'In our simulation, a nerve cell works a bit like a bucket. Other cells pour in. When it is full, it tips, and that means on.')]),(lambda c,t,d:bucket(c,t,d,1,'Used too much, it gets tired.'),7.2,[(.2,'If it tips again and again, it gets tired, and fills less each time.')]),(many,6.,[(.2,'Now do that three hundred and two times, forty times a second. That is the whole brain.')]),(close('Simple parts, and a real worm\u2019s wiring.','Plus 42 connections we added ourselves.'),5.,[(.2,'Simple parts, wired like a real worm, with a little help from us.')])]
if DAY==11:                              # 95 muscles as piano keys
    z=np.load(HOME+'recordings/muscle.npz'); bw=np.flatnonzero(z['dv']!=0); ro_,dv_=z['row'][bw],z['dv'][bw]; MU=np.concatenate([np.load(f)['film_muscles'] for f in BARE]).astype(float)/255; assert len(bw)==95
    KB=[np.stack([MU[:,(ro_==r)&(dv_==s)].mean(1) for r in range(24)],1) for s in(1,-1)]
    def keys(c,t,d,s0,sp,cp,mode):
        s=s0+t*sp; a=fade(t,-1,d+9,.4); bg(c,(0,0),s0); note(c,'Simulated worm, '+('real speed' if sp==1 else f'{1/sp:.0f} times slower')+'. One key: a left and a right muscle',a); PL.draw(c,s,420,off=(0,690-H/2),nv=NV,act=act_(R,s),a=a,grid=False,scale_bar=False,mark=False,trail=2); x0,kw=72,39.; T_,B_=930,1430; j=int(np.clip(round(s*40),0,len(MU)-1)); m=[k[j] for k in KB]; bal=m[0]-m[1]
        for q,(y,C,l) in enumerate(((T_,ORANGE,'back'),(B_,(120,175,255),'belly'))):
            for r in range(24):
                v=float(m[q][r]); h=40+130*v; Y=y if q==0 else y-h; c.drawRoundRect(skia.Rect(x0+r*kw+3,Y,x0+(r+1)*kw-3,Y+h),9,9,P(tuple(i*(1-v)+k*v for i,k in zip((38,54,92),C)),a))
            text(c,l,x0+4,y-16 if q==0 else y+42,32,color=C,a=a,w='Bold')
        text(c,'head',W-72,T_-16,28,color=GRAY,a=0,align='r'); y=(T_+B_)/2; pts=np.array([(x0+(r+.5)*kw,y-62*float(bal[r])) for r in range(24)]); g=np.linspace(0,23,120); f_=lambda k:np.interp(g,np.arange(24),np.convolve(np.pad(pts[:,k],1,'edge'),[.2,.6,.2],'valid')); path(c,np.stack([f_(0),f_(1)],1),P(TEAL,.35*a,16,blur=8)); path(c,np.stack([f_(0),f_(1)],1),P(TEAL,a,6)); text(c,'head',W-72,B_+42,28,color=GRAY,a=0,align='r')
        text(c,'to the tail',W-72,B_+42,32,color=LT,a=a,align='r',w='Medium'); text(c,'from the head',W-72,T_-16,32,color=LT,a=0,align='r'); cap(c,cp,a)
        if mode==1:
            r=15; u=float(ease(t/.5)); c.drawRoundRect(skia.Rect(x0+(r-1)*kw-4,T_-8,x0+(r+2)*kw+4,B_+8),14,14,P(WHITE,.9*u*a,4))
        if mode==2: X=x0+kw*24*((t*.5)%1.); c.drawLine(X,y,X+70,y,P(WHITE,0))
    SC=[(lambda c,t,d:keys(c,t,d,146.,1.,'95 muscles, played like keys.',0),7.,[(.2,'This simulated worm crawls with ninety-five muscles. Here they are like piano keys, its back on top and its belly below.')]),(lambda c,t,d:keys(c,t,d,155.,.2,'Back and belly take turns.',1),7.,[(.2,'Watch one spot. The back pulls, then the belly pulls, and then the back again.')]),(lambda c,t,d:keys(c,t,d,158.,.2,'And the turn runs to the tail.',2),7.,[(.2,'Each spot does it a moment after the one in front. So the pull runs down the body, and that is the wave.')]),(close('A crawl is muscles taking turns.','About 1.7 waves a second here. A real worm makes about one every 2 seconds.'),5.5,[(.2,'Ours makes that wave more than three times as fast as a real worm does.')])]
if DAY==25:                              # the wiring map draws itself
    z=np.load(HOME+'recordings/conn_full.npz'); assert [str(x) for x in z['names']]==R.names; od=np.argsort(np.argsort(NV.soma[:,0])); XX=60+od/301*(W-120); j_,i_=np.nonzero(z['chem']); k_=np.argsort(np.random.default_rng(25).random(len(i_))); CH=np.stack([XX[i_],XX[j_]],1)[k_]; i2,j2=np.nonzero(np.triu(z['gap'],1)); k2=np.argsort(np.random.default_rng(26).random(len(i2))); GP=np.stack([XX[i2],XX[j2]],1)[k2]; assert (len(CH),len(GP))==(3671,1093); YM=1010; NG=60
    def arcs(P0,up): 
        out=[]
        for q in np.array_split(P0,NG):
            p=skia.Path()
            for a,b in q: x0,x1=min(a,b),max(a,b); h=max(3.,(x1-x0)*.86); p.addArc(skia.Rect(x0,YM-h/2,x1,YM+h/2),180 if up else 0,180)
            out.append(p)
        return out
    YT=0; AC,AG=arcs(CH,True),arcs(GP,False)
    def amap(c,t,d,mode,cp):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+mode*7); u=float(np.clip((t-.2)/(d*.72),0,1)); nc=u if mode==0 else 1.; ng=0. if mode==0 else u if mode==1 else 1.; dm=1. if mode<2 else 1-.72*float(ease((t-.3)/1.2)); note(c,'Every dot is a nerve cell, from head to tail',a)
        for k in range(int(NG*nc)): c.drawPath(AC[k],P(tuple(i+(j-i)*k/NG for i,j in zip(TEAL,(120,235,190))),(.17 if mode else .2)*a*dm,1.5))
        for k in range(int(NG*ng)): c.drawPath(AG[k],P((190,150,255),.34*a*dm,1.6))
        for x in XX: c.drawCircle(float(x),YM,2.6,P(GOLD,a))
        if mode<2: v,l,C,Y=((int(3671*nc),'pairs linked by chemicals',TEAL,470) if mode==0 else (int(1093*ng),'pairs linked by electricity',(190,150,255),1420)); text(c,f'{v:,}',CX,Y+(48 if mode==0 else 0),110,color=C,a=a,align='c',w='Bold'); text(c,l,CX,Y+(112 if mode==0 else 64),38,color=LT,a=a,align='c',w='Medium')
        else:
            for q,(s_,at) in enumerate((('who talks to whom',.5),('how strong each link is',1.7),('what the worm does with it',2.9))): w=float(ease((t-at)/.5)); y=850+q*130; c.drawRoundRect(skia.Rect(150,y-62,W-150,y+38),24,24,P((12,24,48),.92*w*a)); text(c,s_,200,y+4,42,color=WHITE if q==0 else GRAY,a=w*a,w='Bold'); text(c,'yes' if q==0 else 'no',W-185,y+4,42,color=TEAL if q==0 else ORANGE,a=w*a,align='r',w='Bold')
        cap(c,cp,a)
    SC=[(lambda c,t,d:amap(c,t,d,0,'A worm\u2019s wiring map.'),7.5,[(.2,'This is the wiring map of a real kind of worm. It has three hundred and two nerve cells, and every arc joins two cells that talk.')]),(lambda c,t,d:amap(c,t,d,1,'Some links are electric.'),6.,[(.2,'Above, they talk with chemicals. Below, one thousand and ninety-three pairs talk with electricity.')]),(lambda c,t,d:amap(c,t,d,2,'What the map tells us.'),7.,[(.2,'It tells us who talks to whom. It does not say how strong each link is, or what the worm does with it.')]),(close('A map is not a worm yet.','Map: Cook and others, 2019, traced from microscope pictures of real worms.'),5.,[(.2,'So a map is not a worm yet. Filling in the rest is our work.')])]
if DAY==27:                              # the wiring map switched off
    N7=Rec([r_+f'no_connections_bare_part{k}of2.npz' for k in(1,2)]); PN7=Plate(N7,0,0,W,H); L7=['straight course','eating','search after food','harmful chemical','light','tap','defecation','salt','temperature','carbon dioxide']; X7=['slowing on food','nose touch']; D7=['speed','back-up','food by smell','scent of other worms']
    CR7=[]
    for f in('bare_plate_crowd.npz','no_connections_bare_crowd.npz'): z=np.load(r_+f); m=z['all_mid']*float(z['all_mid_scale']); CR7.append(float(np.median(np.linalg.norm(m[-1]-m[0],axis=1))))
    print('from the start after 6 min',CR7); OFF7=4.2
    def cut7(c,t,d):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+3); on=t<OFF7; Q,p_=(R,PL) if on else (N7,PN7); s=128.+t if on else 118.+(t-OFF7); fl=math.exp(-max(0,t-OFF7)*7) if not on else 0.; note(c,'Simulated worm, real speed',a); NV.draw(c,act_(Q,s),.3*math.sin(t*.5),CX,700,1.22,a=a); p_.draw(c,s,300,off=(0,1010-H/2),nv=NV,act=act_(Q,s),a=a,grid=False,scale_bar=False,mark=False,trail=3)
        x,y=CX,1290; C=TEAL if on else ORANGE; c.drawRoundRect(skia.Rect(x-90,y-46,x+90,y+46),46,46,P(C,.9*a)); c.drawCircle(x+(44 if on else -44),y,36,P(WHITE,a)); text(c,'wiring map '+('on' if on else 'off'),CX,y+105,44,color=C,a=a,align='c',w='Bold')
        if fl>.02: c.drawRect(skia.Rect(0,0,W,H),P(WHITE,.35*fl*a))
        cap(c,'What if we switch the map off?' if on else 'It hardly gets anywhere.',a)
        if not on: u=float(ease((t-OFF7-1.2)/.6)); text(c,f'{CR7[1]:.1f} mm in 6 minutes. With the map, {CR7[0]:.1f}',CX,480,38,color=LT,a=u*a,align='c',w='SemiBold')
    def lamps(c,t,d):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+9); note(c,'5 test runs with the wiring map off',a); al=[(n,0) for n in L7]+[(n,1) for n in X7]+[(n,2) for n in D7]
        for k,(n,st) in enumerate(al):
            y=500+k*56; on=[0,3.2,3.9][st]; u=float(ease((t-.2-k*.12)/.3)) if st==0 else float(ease((t-on-(k-10)*.1)/.3)); C=[TEAL,GOLD,(66,80,110)][st]; x=300; c.drawCircle(x,y,30,P(C,(.45 if st<2 else 0)*u*a,blur=12)); c.drawCircle(x,y,17,P(tuple(i*(1-u)+j*u for i,j in zip((40,56,92),C)),a)); text(c,n,x+58,y+13,38,color=WHITE if st==0 else GOLD if st==1 else GRAY,a=(.35+.65*u)*a,w='SemiBold')
        cap(c,'10 of 16 still pass.',a)
    SC=[(cut7,9.,[(.2,'What if we switch off the wiring map in this simulated worm? Every link that comes from the map.'),('+.15','It hardly gets anywhere.')]),(lamps,8.,[(.2,'But ten of its sixteen abilities still pass their tests. Two come and go, and four are gone.')]),(close('So those 10 don\u2019t come from the map.','They come from the parts we built around it. That is why we run this test.'),6.5,[(.2,'So those ten do not come from the map. They come from the parts that we built around it.')])]
if DAY==28:                              # without its dopamine cells
    F8=Rec(FOOD2); N8=Rec([r_+f'no_dopamine_food_worm2_part{k}of3.npz' for k in(1,2,3)]); dr,at_=food2(); FL=[at_(5,q.body[:,0])>.1 for q in(F8,N8)]; CU=[np.cumsum(f)/len(f) for f in FL]; print('share on food',[float(x[-1]) for x in CU],'speed on food',[float(np.abs(q.v[f]).mean()) for q,f in zip((F8,N8),FL)]); P8=Plate(F8,0,0,W,H); Q8=Plate(N8,0,0,W,H); AV=[]
    for f in('food_hungry_crowd.npz','no_dopamine_food_crowd.npz'): AV.append(float((np.load(r_+f)['nose_levels'].astype(float)[:,:,5]>.1).mean()))
    print('average of 48',AV); LB=(('all 302 cells',TEAL),('8 dopamine cells off',ORANGE))
    def plates(c,t,d):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+3); u=float(np.clip((t-.3)/(d-1.6),0,1)); s=u*F8.t[-1]; z=9.9; note(c,f'Two simulated worms, the same plate, {F8.t[-1]/(d-1.6):.0f} times faster',a)
        for k,(Q,(l,C)) in enumerate(zip((F8,N8),LB)):
            x=CX+(-258 if k==0 else 258); y=800; c.save(); c.clipRect(skia.Rect(x-247,y-247,x+247,y+247)); c.drawRect(skia.Rect(x-247,y-247,x+247,y+247),P((14,28,54),a)); dr(c,np.array([25.,25.]),z,x,y,a*1.4 if a<.7 else 1.); n=max(2,int(np.searchsorted(Q.t,s))); q=Q.c[:n:24]; e=np.stack([x+(q[:,0]-25)*z,y-(q[:,1]-25)*z],1); path(c,e,P(C,.35*a,8,blur=4)) if len(e)>1 else None; path(c,e,P(C,a,3.5)) if len(e)>1 else None; c.drawCircle(*map(float,e[-1]),9,P(WHITE,a)); c.restore(); c.drawRect(skia.Rect(x-247,y-247,x+247,y+247),P((110,140,185),.6*a,2)); text(c,l,x,y-272,36,color=C,a=a,align='c',w='Bold')
            v=float(CU[k][n-1]); text(c,f'{100*v:.0f}%',x,y+345,84,color=C,a=a,align='c',w='Bold'); text(c,'of the time on food',x,y+392,32,color=LT,a=a,align='c',w='Medium')
        text(c,f'{int(s)//60}:{int(s)%60:02d}',CX,1330,54,color=GOLD,a=a,align='c',w='Bold'); cap(c,'The green patch is food.',a)
    SP=[float(np.abs(q.v[f]).mean()) for q,f in zip((F8,N8),FL)]
    def speeds(c,t,d):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+12); note(c,'The same two worms, while they are on food. Real speed',a)
        for k,(Q,p_,(l,C),s0) in enumerate(zip((F8,N8),(P8,Q8),LB,(262.,208.))):
            y=680+k*440; s=s0+t; cm=Q.at(Q.cam,s); c.save(); c.clipRect(skia.Rect(0,y-170,W,y+150)); dr(c,cm,330,CX,y,a); p_.draw(c,s,330,off=(0,y-H/2),nv=NV,act=act_(Q,s),a=a,grid=False,scale_bar=False,mark=False,trail=3); c.restore(); text(c,l,70,y+205,38,color=C,a=a,w='Bold'); u=float(ease((t-.6)/1.)); text(c,f'{SP[k]:.2f} mm a second',W-70,y+205,38,a=a*u,align='r',w='Bold'); c.drawRoundRect(skia.Rect(70,y+224,W-70,y+238),7,7,P((30,44,74),a)); c.drawRoundRect(skia.Rect(70,y+224,70+(W-140)*SP[k]/.45*u,y+238),7,7,P(C,a))
        cap(c,'One slows down. One doesn\u2019t.',a)
    SC=[(plates,10.,[(.2,'The same simulated worm, on the same plate, twice. On the right, eight nerve cells are switched off, the ones that use dopamine.'),('+.3','The first one stays on its food for more than four minutes. The other crosses a patch and leaves.')]),(speeds,6.5,[(.2,'On food, these cells tell the worm to slow down. Without them, it does not.')]),(close('It can\u2019t feel its food.',f'This pair is a clear example. On average, time on food drops from {100*AV[0]:.0f}% to {100*AV[1]:.0f}%.'),6.,[(.2,'We picked a clear example. Over forty-eight worms, the drop is smaller, from twenty percent of the time to twelve.')])]
if DAY==29:                              # the ability that did not make it
    FR,TL=Rec(r_+'front.npz','front'),Rec(r_+'tail.npz','tail'); PF,PT=Plate(FR,0,0,W,H),Plate(TL,0,0,W,H)
    def bars(c,a,u,v0,v1,C,l0,l1,y=1200):
        for k,(v,l,K) in enumerate(((v0,l0,C),(v1,l1,(92,112,150)))): Y=y+k*110; w=W-400; c.drawRoundRect(skia.Rect(90,Y,90+w,Y+44),14,14,P((26,40,72),a)); c.drawRoundRect(skia.Rect(90,Y,90+max(20,w*v/100*u),Y+44),14,14,P(K,a)); text(c,l,90,Y-12,32,color=LT,a=a,w='Medium'); text(c,f'{v*u:.0f}%',W-90,Y+40,60,color=K if k==0 else LT,a=a,align='r',w='Bold')
    def tch(c,t,d,Q,p_,e,ib,C,cp,v0,v1,l0,TT):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+(0 if ib<9 else 8)); s=e-TT+t; note(c,'Simulated worm, real speed. Percent: 20 test runs',a); cy=780; p_.draw(c,s,480,off=(0,cy-H/2),nv=NV,act=act_(Q,s),a=a,grid=False,scale_bar=False,mark=False,trail=3); q=Q.at(Q.body,s)[ib]; cm=Q.at(Q.cam,s); X,Y=CX+float(q[0]-cm[0])*480,cy-float(q[1]-cm[1])*480; w=t-TT
        if -.9<w<0: c.drawCircle(X,Y,60*(1+-w*1.5),P(WHITE,.8*a*(1+w/.9),4))
        if 0<=w<1.1:
            for z_ in(0,.15,.3):
                if w>z_: c.drawCircle(X,Y,20+(w-z_)*260,P(WHITE,.8*a*max(0,1-(w-z_)/.8),5))
        u=float(ease((t-TT-1.2)/1.)); bars(c,a*float(ease((t-TT-.8)/.4)),u,v0,v1,C,l0,'with no touch at all'); cap(c,cp,a)
    def gap(c,t,d):
        a=fade(t,-1,d+9,.4); bg(c,(0,0),t+15); note(c,'The tail touch, averaged over 20 test runs',a); u=float(ease((t-.3)/1.)); x0,w=110,W-220; X=lambda v:x0+w*v/25; y=880; c.drawRoundRect(skia.Rect(x0,y-50,x0+w,y+50),22,22,P((26,40,72),a)); c.drawRoundRect(skia.Rect(x0,y-50,X(17*u),y+50),22,22,P(ORANGE,a)); text(c,f'{17*u:.0f} points',X(17*u)-24,y+18,50,color=(24,14,8),a=a*u,align='r',w='Bold',shadow=False); z_=float(ease((t-1.6)/.5)); c.drawLine(X(20),y-100,X(20),y+90,P(TEAL,z_*a,8)); text(c,'our mark: 20',X(20),y-122,44,color=TEAL,a=z_*a,align='c',w='Bold'); text(c,'how much more often it speeds up when touched',x0,y+110,36,color=LT,a=a,w='Medium')
        for k in range(20): m=k<7; h=float(ease((t-2.6-k*.06)/.25)); c.drawCircle(132+(k%10)*90.5,1140+(k//10)*92,28,P(TEAL if m else (52,66,100),h*a))
        text(c,'7 of 20 test runs passed',CX,1340,46,a=a*float(ease((t-3.8)/.4)),align='c',w='Bold'); cap(c,'Close, but not enough.',a)
    SC=[(lambda c,t,d:tch(c,t,d,FR,PF,FR.ev[8][0],5,TEAL,'A touch behind the head.',78,13,'it backs away',2.),7.,[(.2,'Touch this simulated worm behind its head, and it usually backs away. That part works.')]),(lambda c,t,d:tch(c,t,d,TL,PT,TL.ev[3][0],19,ORANGE,'A touch near the tail.',59,42,'it speeds up',2.),7.5,[(.2,'Touch it near the tail, and it should speed up. But it often does that with no touch at all.')]),(gap,7.,[(.2,'The gap is seventeen points. We asked for twenty. Counting both touches, only seven of twenty test runs passed.')]),(close('So we don\u2019t claim it.','Body touch is not one of our 16 abilities.'),5.,[(.2,'So body touch is not on our list. We show it anyway, because the misses count too.')])]
    HITS=[(0,2.),(1,2.)]
