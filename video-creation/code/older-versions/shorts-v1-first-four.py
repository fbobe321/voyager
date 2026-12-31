"""The four Shorts (1080x1920, 30 fps). usage: WV=1080x1920 python3 shorts.py tap|turn|food|cells OUT [stills 1,2,3]"""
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
PLATE=(0,430,W,640)
if KIND=='tap':
    R=Rec(r_+'tap.npz'); NV=Nerves(R.names); T_END=24.; E=[e[0] for e in R.ev]; E0=E[8]; G=R.group
    def dist(e): i=R.t.searchsorted(e); d=np.cumsum(R.v[i:i+160])*.025; return max(0,-d.min()),R.v[i-40:i].mean()
    D=[dist(e) for e in E]; PL=Plate(R,*PLATE); PL.b=(0,0,W,H); TOUCH=G('ALM')+[R.ix['AVM']]+G('PLM')+[R.ix['PVM']]; CMD=G('AVA,AVD,AVE')
    def s1(c,t):
        s=E0-1.6+t; A=act_(R,s); bg(c,R.at(R.cam,s),t); PL.draw(c,s,620,off=(0,-200),nv=NV,act=A,scale_bar=False,mark=False,trail=6)
        ripple(c,CX,H/2-200,s-E0); shade(c,1000,1120); cells_strip(c,A,t); top(c)
        cap(c,'We tapped its plate.',1-fade(t,3.0,99,.25)); cap(c,'It backed away.',fade(t,3.2,7.4,.25))
    def s2(c,t):
        s=E0-.05+t/40 if t<3.8 else E0+.045+(t-3.8)/3; A=act_(R,s); a=fade(t,0,9,.35); bg(c,R.at(R.cam,s),t+7); z=1.6; cy=1000
        c.save(); c.translate(CX-60,cy); c.rotate(90); S=NV.draw(c,A,.3*math.sin(t*.3),0,0,z,a=a,hi=set(TOUCH) if t<2.6 else set(TOUCH+CMD)); c.restore()
        Q=lambda n:(CX-60-float(S[R.ix[n]][1]),cy+float(S[R.ix[n]][0]))
        for n,l,dy,b in(('AVAL','AVA: back up',-26,fade(t,3.0,9,.25)),('AVDL','AVD: back up',52,fade(t,2.6,9,.25)),('ALML','ALM: touch',20,fade(t,1.2,9,.25))):
            p=Q(n); lx,ly=(770,p[1]+dy); c.drawLine(p[0],p[1],lx-14,ly-10,P(WHITE,.55*b*a,2)); text(c,l,lx,ly,34,a=b*a)
        top(c,a,'Simulated worm, 40 times slower' if t<3.8 else 'Simulated worm, 3 times slower')
        text(c,'All 302 nerve cells. Shapes: OpenWorm. The layout is for display.',CX,1680,25,color=(170,184,206),a=.9*a,align='c',w='Medium')
        cap(c,'A touch cell reacts first.',fade(t,.3,2.6,.2),y=300,size=62); cap(c,'The back-up cells follow in under a tenth of a second.',fade(t,2.7,8.,.2),y=290,size=58)
    def s3(c,t):
        a=fade(t,0,6.5,.4); bg(c,(0,0),t+15); u=-1+(t%5.6)
        for k,e in enumerate(E):
            x=36+(k%3)*340; y=470+(k//3)*340; panel(c,x,y,328,326,a); d,pre=D[k]; odd=pre<.05; s=e+u
            q=Plate(R,x+1,y+1,326,324); q.draw(c,s,205,nv=NV,act=act_(R,s),a=a*(.5 if odd else 1),trail=5,scale_bar=False,mark=False,cam=R.at(R.cam,e+1.2))
            if 0<=u<.8: c.save(); c.clipRect(skia.Rect(x,y,x+328,y+326)); [c.drawCircle(x+164,y+163,20+k2*260,P(WHITE,.6*a*max(0,1-k2/.8),3)) for k2 in(u,)]; c.restore()
            text(c,str(k+1),x+16,y+38,28,a=a); text(c,'was backing up' if odd else f'{d:.1f} mm back',x+312,y+308,27,color=(200,210,226) if odd else ORANGE,a=float(ease((u-1.4)/.6))*a if t<4.6 else a,align='r')
        top(c,a); n=sum(1 for d,p in D if p>=.05 and d>.1); cap(c,f'{len(E)} taps, {n} back-ups.',fade(t,.2,7,.25)); 
        text(c,'The first came while it was already backing up.',CX,1530,30,color=(200,210,226),a=a*fade(t,1.5,7,.4),align='c',w='Medium')
    def s4(c,t): end(c,t,4.4,R,E0+6+t,'It backs up after about 78% of taps.','That is over 20 test runs. About 40 connections were added by hand and do much of the work.')
    SC=[(0,7.2,s1),(7.2,14.4,s2),(14.4,19.8,s3),(19.8,24,s4)]
if KIND=='turn':
    R=Rec([r_+'bare_plate_part1of2.npz',r_+'bare_plate_part2of2.npz']); NV=Nerves(R.names); T_END=27.; G=R.group; S0=117.6; PL=Plate(R,0,0,W,H)
    ROWS=[('Forward cells',G('AVB')),('Back-up cells',G('AVA'))]
    def s1(c,t):
        s=S0+t; A=act_(R,s); bg(c,R.at(R.cam,s),t); PL.draw(c,s,430,off=(0,-250),nv=NV,act=A,scale_bar=False,trail=22); shade(c,960,1060); cells_strip(c,A,t,cy=1130); top(c)
        i=(R.t>=S0-.1)&(R.t<=s); x0,w=300,620
        for k,(l,cc) in enumerate(ROWS):
            b=1360+k*92+60; text(c,l,x0-22,b-14,31,a=.95,align='r'); c.drawLine(x0,b,x0+w,b,P(GRAY,.4,1)); v=np.convolve(np.pad(R.cells[i][:,cc].mean(1),6,'edge'),np.ones(13)/13,'valid'); X=x0+(R.t[i]-S0)/19*w
            if len(v)>2:
                p=skia.Path(); p.moveTo(x0,b); [p.lineTo(float(X[m]),float(b-v[m]*58)) for m in range(len(v))]; p.lineTo(float(X[-1]),b); p.close(); C=ORANGE if k else TEAL; c.drawPath(p,P(C,.55)); 
        cap(c,'Nothing touched it.',1-fade(t,2.8,99,.25)); cap(c,'It stops and backs up.',fade(t,5.0,9.6,.25)); cap(c,'Then it turns around.',fade(t,12.8,15.8,.25)); cap(c,'And heads back.',fade(t,16.1,19.4,.25))
    def s2(c,t):
        a=fade(t,0,9,.4); bg(c,(0,0),t+19); i,j=R.t.searchsorted(S0-1),R.t.searchsorted(S0+19); p=R.c[i:j:3]; sm=np.convolve(R.v,np.ones(20)/20,'same')[i:j:3]; o=(p.min(0)+p.max(0))/2; q=760/np.ptp(p,axis=0).max(); X=np.stack([CX+(p[:,0]-o[0])*q,900-(p[:,1]-o[1])*q],1); n=int(len(X)*float(ease(t/1.8)))
        for k in range(1,n): c.drawLine(*map(float,X[k-1]),*map(float,X[k]),P(ORANGE if sm[k]<-.02 else TEAL,a,7))
        c.drawCircle(*map(float,X[0]),13,P(WHITE,a)); text(c,'start',float(X[0][0])+30,float(X[0][1])+10,36,a=a)
        cap(c,'Its path from above.',a); text(c,'forward',CX-160,1420,38,color=TEAL,a=a,align='c',w='Bold'); text(c,'backward',CX+160,1420,38,color=ORANGE,a=a,align='c',w='Bold'); top(c,a,'Simulated worm, 20 seconds of crawling')
    def s3(c,t): end(c,t,4.4,R,146+t,'It backs up about 3 times a minute.','No food, no touch, just an empty plate. About 40 connections were added by hand and do much of the work.')
    SC=[(0,19.4,s1),(19.4,22.8,s2),(22.8,27,s3)]
if KIND=='cells':
    R=Rec([r_+'bare_plate_part1of2.npz',r_+'bare_plate_part2of2.npz']); NV=Nerves(R.names); T_END=24.; S0=116.; PL=Plate(R,0,0,W,H)
    def s1(c,t):
        s=S0+t; A=act_(R,s); bg(c,(t*2,0),t); z=1.55; cy=1035
        c.save(); c.translate(CX-60,cy); c.rotate(90); NV.draw(c,A,2*math.pi*t/T_END,0,0,z,dim=.2); c.restore()
        panel(c,700,1010,330,330,1.); q=Plate(R,701,1011,328,328); q.draw(c,s,215,nv=NV,act=A,trail=8,scale_bar=False); 
        text(c,'the worm, same moment',865,1376,25,color=(200,210,226),a=.95,align='c',w='Medium'); top(c,1.,'Simulated worm, real speed'); n=int((A>.35).sum())
        text(c,str(n),865,900,84,color=GOLD,align='c',w='Bold',disp=True); text(c,'cells active now',865,944,27,align='c',w='Medium')
        cap(c,'This is a whole nervous system.',1-fade(t,3.6,99,.25),y=285,size=58); cap(c,'All 302 nerve cells of one tiny worm.',fade(t,3.9,8.6,.25),y=285,size=58); cap(c,'Gold means active, straight from the simulation.',fade(t,8.9,13.9,.25),y=285,size=58); cap(c,'Head at the top, tail at the bottom.',fade(t,14.2,18.6,.25),y=285,size=58); cap(c,'github.com/fbobe321/voyager',fade(t,18.9,24.4,.25),y=320,size=54)
        text(c,'Cell shapes from a real worm atlas (OpenWorm). The 3D layout is for display.',CX,1700,24,color=(170,184,206),a=.9,align='c',w='Medium')
    SC=[(0,24,s1)]
if KIND=='food':
    d=[np.load(r_+f'food_hungry_{k}crowd.npz') for k in('','compare_')]; T_END=26.; TH=.22
    M=[x['all_mid']*float(x['all_mid_scale'])+float(x['all_mid_offset']) for x in d]; F=[x['nose_levels'].astype(float)[...,5]>TH for x in d]; tm=d[0]['nose_t']
    R=Rec([r_+f'food_hungry_part{k}of3.npz' for k in(1,2,3)]); NV=Nerves(R.names); PL=Plate(R,0,0,W,H)
    SH=[f[300:].mean() for f in F]; EV=[int(f.any(0).sum()) for f in F]
    def grid(c,g,s,x0,y0,cw,n,a,lw=2.2):
        i=max(1,int(s*10)); m=M[g][:i:20]; on=F[g]; k1=min(599,int(s))
        for w in range(48):
            x,y=x0+(w%n)*cw,y0+(w//n)*cw; c.drawRoundRect(skia.Rect(x+3,y+3,x+cw-3,y+cw-3),8,8,P((14,28,54),.8*a)); q=np.stack([x+3+np.clip(m[:,w,0]/50,0,1)*(cw-6),y+3+(1-np.clip(m[:,w,1]/50,0,1))*(cw-6)],1)
            p1,p2=skia.Path(),skia.Path(); 
            for k in range(1,len(q)):
                p=p2 if on[min(599,2*k),w] else p1; p.moveTo(*map(float,q[k-1])); p.lineTo(*map(float,q[k]))
            c.drawPath(p1,P(TEAL,.6*a,lw)); c.drawPath(p2,P(GOLD,a,lw*2.2)); h=bool(on[k1,w]); C=GOLD if h else WHITE
            c.drawCircle(*map(float,q[-1]),lw*(3.4 if h else 2.2),P(C,a)); 
            if h: c.drawCircle(*map(float,q[-1]),lw*7,P(GOLD,.45*a,blur=lw*3))
    def clock(c,s,a,y,x=CX): text(c,f'{int(s)//60}:{int(s)%60:02d} of 10:00',x,y,40,color=TEAL,a=a,align='c',w='Bold')
    def s1(c,t):
        bg(c,(0,0),t); s=min(600,max(1,(t-.6)*600/12.2)); a=1-fade(t,13.6,99,.4); grid(c,0,s,39,520,167,6,a); clock(c,s,a,475); top(c,a,'48 simulated worms, about 50 times faster')
        cap(c,'48 hungry worms. Each alone on its own plate.',1-fade(t,3.6,99,.25),y=290,size=58); cap(c,'They follow the smell of food. Gold = on food.',fade(t,3.9,9.4,.25),y=290,size=58); cap(c,f'{EV[0]} of 48 found some.',fade(t,9.7,13.9,.25),y=330,size=66)
    def s2(c,t):
        a=fade(t,0,8.8,.4); bg(c,(0,0),t+14); s=min(600,60+t*600/4.6); top(c,a,'Same worms, same plates, about 130 times faster'); cap(c,'Same worms, but all smells taken away.',a,y=290,size=58)
        for g,x in((0,30),(1,555)):
            grid(c,g,s,x,560,82,6,a,1.4); text(c,'with smell' if g==0 else 'no smells',x+246,530,40,a=a,align='c',w='Bold'); u=float(ease((t-4.4)/.8)); text(c,f'{100*SH[g]:.0f}%',x+246,1345,110,color=GOLD if g==0 else (200,210,226),a=a*u,align='c',w='Bold',disp=True)
        text(c,'of the last 5 minutes spent on food',CX,1410,38,a=a*fade(t,4.6,9,.4),align='c',w='Medium')
    def s3(c,t):
        a=fade(t,0,5,.45); bg(c,(t*1.2,0),t); s=100+t; PL.draw(c,s,430,off=(0,-40),nv=NV,act=act_(R,s),a=a*.95,grid=False,scale_bar=False,mark=False,trail=3)
        cap(c,'Smell doubled their time on food.',a,y=430,size=60); y=1180
        for l in bwrap('One run of 48 simulated worms. About 40 connections were added by hand and do much of the work.',38,900,'Medium'): text(c,l,CX,y,38,color=(200,210,226),a=a,align='c',w='Medium'); y+=50
        text(c,'github.com/fbobe321/voyager',CX,1370,50,color=TEAL,a=a,align='c',w='Bold')
    SC=[(0,13.9,s1),(13.9,21.8,s2),(21.8,26,s3)]
def frame(n):
    t=n/FPS; sf=skia.Surface(W,H); c=sf.getCanvas()
    for a,b,f in SC:
        if a<=t<b: f(c,t-a); break
    return sf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
def part(z):
    k,a,b=z; f=f'{OUT}.{k}.mp4'
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','medium','-crf','17','-pix_fmt','yuv420p','-threads','1',f],stdin=subprocess.PIPE)
    for n in range(a,b): p.stdin.write(frame(n).tobytes())
    p.stdin.close(); p.wait(); return f
if __name__=='__main__':
    if len(sys.argv)>3:
        for s in sys.argv[4].split(','): skia.Image.fromarray(frame(int(float(s)*FPS)),skia.kRGBA_8888_ColorType).save(f'{OUT}_{s}.png')
    else:
        n=int(T_END*FPS); K=12; e=np.linspace(0,n,K+1).astype(int)
        with Pool(4) as p: fs=p.map(part,[(k,e[k],e[k+1]) for k in range(K)],chunksize=1)
        open(OUT+'.txt','w').write(''.join(f"file '{os.path.abspath(f)}'\n" for f in fs)); subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',OUT+'.txt','-c','copy',OUT],check=True); [os.remove(f) for f in fs+[OUT+'.txt']]
