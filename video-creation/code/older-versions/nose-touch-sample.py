import sys,os,subprocess,numpy as np,skia,math
from multiprocessing import Pool
from wormviz import *
SRC=sys.argv[1]; OUT=sys.argv[2]; FPS=30; T_END=62.
R=Rec(SRC,'nose' ); NV=Nerves(R.names)
E0=R.ev[1][0]                       # touch 2: the first one that comes while the worm is crawling steadily forward; all nine are shown later
FULL=1.; act=lambda t:np.clip((R.at(R.cells,t)-.12)/.88,0,1)
G=lambda p:R.group(p)
ROWS=[('ASH',G('ASH')),('FLP',G('FLP')),('IL1',G('IL1')),('AVA',G('AVA')),('AVD',G('AVD')),('AVB',G('AVB'))]
def back(e):                        # farthest tail-first distance in the 4 s after a touch, along the body
    i=R.t.searchsorted(e); k=slice(i,i+160); d=np.cumsum(R.v[k])*.025; pre=R.v[i-40:i].mean(); return max(0,-d.min()),pre
B=[back(e[0]) for e in R.ev]
PL=Plate(R,0,0,W,H); BIG=Plate(R,0,90,1392,680)
def panel(c,x,y,w,h,a): c.drawRoundRect(skia.Rect(x,y,x+w,y+h),18,18,P((8,16,34),.72*a)); c.drawRoundRect(skia.Rect(x,y,x+w,y+h),18,18,P((90,120,160),.25*a,1.2))
def s_teaser(c,t):
    s=E0-1.6+t; cam=R.at(R.cam,s); bg(c,cam,t); PL.draw(c,s,900,off=(0,-20),cells=True,nv=NV,act=act(s)); 
    caption(c,'We touched its nose.',fade(t,1.7,4.9,.3),size=72,y=1000)
def s_intro(c,t):                   # drawn stand-in until the finished art is in the folder
    bg(c,(t*2.,0),t*3,1.); N=5; col5=[(63,208,201),(110,200,230),(255,190,70),(150,225,190),(240,244,250)]
    for k in range(N):              # one point of light for each of the five notes
        n0=.35+k*.62; u=ease((t-n0)/.5)
        if t<n0: continue
        x=W/2+(k-2)*235; y=430+70*math.sin(k*1.7+.6)
        if k and t>n0: 
            px=W/2+(k-3)*235; py=430+70*math.sin((k-1)*1.7+.6); c.drawLine(px,py,px+(x-px)*u,py+(y-py)*u,P((120,170,210),.7,3)); c.drawLine(px,py,px+(x-px)*u,py+(y-py)*u,P(TEAL,.35,9,blur=8))
    for k in range(N):
        n0=.35+k*.62; u=float(ease((t-n0)/.4))
        if t<n0: continue
        x=W/2+(k-2)*235; y=430+70*math.sin(k*1.7+.6); q=math.exp(-(t-n0)*1.6)
        c.drawCircle(x,y,20+46*q,P(col5[k],.45*u,blur=22)); c.drawCircle(x,y,9+8*q,P(col5[k],u))
    a=fade(t,2.4,6.6,.9); text(c,'VOYAGER NEUROSCIENCE',W/2,700,76,a=a,align='c',w='Medium',disp=True); text(c,'Nose touch',W/2,770,38,color=(170,190,214),a=a,align='c',w='Medium')
def s_real(c,t):                    # 11 to 23: real speed, plate above, all 302 cells below
    s=E0-4+t; cam=R.at(R.cam,s); a=fade(t,0,12,.5); A=act(s); bg(c,cam,t+11)
    PL.draw(c,s,640,off=(0,-190),nv=NV,act=A,a=a,scale_bar=False); c.drawLine(W-410,600,W-90,600,P(WHITE,.8*a,3)); text(c,'0.5 mm',W-250,586,22,a=.85*a,align='c',w='Medium')
    c.drawRect(skia.Rect(0,650,W,H),skia.Paint(Shader=skia.GradientShader.MakeLinear([(0,620),(0,720)],[col((5,9,20),0),col((5,9,20),.94*a)])))
    NV.draw(c,A,.25*math.sin((t+11)*.25),W/2,800,2.12,a=a,focus=0)
    text(c,'All 302 nerve cells',60,900,28,a=.9*a); text(c,'gold = active now',60,934,24,color=GOLD,a=.9*a,w='Medium')
    text(c,'Touch 2 of 9',48,62,28,a=.9*a); text(c,'head',60,742,22,color=(170,184,206),a=.8*a,w='Medium'); text(c,'tail',W-140,775,22,color=(170,184,206),a=.8*a,w='Medium')
    caption(c,'It crawls across its plate.',fade(t,.5,3.7,.3),y=1015,size=50)
    caption(c,'Something touches its nose.',fade(t,4.0,6.4,.3),y=1015,size=50); caption(c,'It backs away.',fade(t,6.6,9.9,.3),y=1015,size=50); caption(c,'Then it crawls on.',fade(t,10.1,11.8,.3),y=1015,size=50)
HEAD=G('ASH,FLP,IL1'); CMD=G('AVA,AVD,AVE')
def slowmap(t): return E0-1.4/12+t/12 if t<8 else E0-1.4/12+8/12+(t-8)/3
def s_slow(c,t):                    # 23 to 41: 12 times slower through the touch, then 3 times slower
    s=slowmap(t); A=act(s); a=fade(t,0,18,.5); cam=R.at(R.cam,s); bg(c,cam,t+23)
    z=float(ease(t/1.3)*(1-ease((t-8.2)/2.2))); sc=1.62+5.2*z; foc=-316*z; rot=.30*math.sin((t+23)*.2)
    hi=set(HEAD) if t<4.0 else set(CMD+HEAD) if t<8.6 else None
    z2=float(ease((t-9.2)/1.4))
    if z2>0: BIG.draw(c,s,720,off=(0,-20),nv=NV,act=A,a=a*z2,trail=6,scale_bar=False)
    c.save(); c.clipRect(skia.Rect(0,96,1392,930)); S=NV.draw(c,A,rot,700,470+345*z+325*z2,sc-.12*z2,a=a,focus=foc,hi=hi if z>.4 else None)
    one=t<4.05; lab=[('IL1L','IL1'),('ASHL','ASH'),('FLPL','FLP')] if one else [('AVAL','AVA'),('AVEL','AVE'),('AVDL','AVD')]
    la=fade(t,1.2,4.05,.25) if one else fade(t,4.1,8.4,.3)
    for k,(n,l) in enumerate(lab):
        p=S[R.ix[n]]; lx=[380,620,860][k]; c.drawLine(lx,212,float(p[0]),float(p[1]),P(WHITE,.6*la,1.8)); text(c,l,lx,196,36,a=la,align='c')
    c.restore()
    x0,y0=1410,120; panel(c,x0,y0,460,560,a); text(c,'Recorded activity',x0+24,y0+44,26,a=a)
    w=float(ease((t-8)/1.6)); lanes(c,R,ROWS,s,x0+110,y0+96,320,430,span=(.12+.38*w,.60+3.2*w),a=a,t0=E0)
    if z2<1: panel(c,1410,700,460,220,a*(1-z2)); q=Plate(R,1410,700,460,220); q.draw(c,s,300,nv=NV,act=A,a=a*(1-z2),trail=3,scale_bar=False)
    text(c,'Touch 2 of 9',48,62,28,a=.9*a); text(c,'12x slower' if t<8 else '3x slower',48,110,28,color=TEAL,a=a)
    caption(c,'Touch cells in the head react first.',fade(t,1.2,4.05,.25),y=1010,size=50); caption(c,'Then the cells that call for a back-up.',fade(t,4.15,8.5,.3),y=1010,size=50)
    caption(c,'The wave along its body turns around.',fade(t,9.0,17.7,.3),y=1010,size=50)
def s_nine(c,t):                    # 41 to 48.6: every touch, none left out
    a=fade(t,0,7.6,.5); bg(c,(0,0),t+41); u=-1+(t%5.2)
    for k,e in enumerate(R.ev):
        x=60+(k%3)*605; y=100+(k//3)*272; panel(c,x,y,590,258,a); s=e[0]+u; d,pre=B[k]; odd=pre<.05
        q=Plate(R,x+1,y+1,588,256); q.draw(c,s,218,nv=NV,act=act(s),a=a*(.45 if odd else 1),trail=4,scale_bar=False,cam=R.at(R.cam,e[0]+1.2))
        text(c,str(k+1),x+22,y+42,30,a=a); r=ease((u-1.2)/.6)*a if t<4 else a
        text(c,'already backing up' if odd else f'{d:.1f} mm back',x+568,y+236,24,color=(200,210,226) if odd else ORANGE,a=float(r),align='r')
    k0=sum(1 for d,p in B if p<-.02 or p<.05); k1=sum(1 for d,p in B if d>.05 and p>=.05)
    caption(c,f'{len(B)} touches. It backed away {k1} times. Once it was already backing up.' if k0==1 else f'{len(B)} touches, {k1} back-ups.',fade(t,.3,7.4,.3),y=1005,size=46)
def s_limits(c,t):                  # 48.6 to 55.4
    a=fade(t,0,9.,.5); bg(c,(0,0),t+48); 
    text(c,'How often it works',W/2,235,46,color=(170,190,214),a=a,align='c',w='Medium'); w=1200; x=(W-w)/2; y=330
    f=.548*float(ease((t-.4)/1.4)); c.drawRoundRect(skia.Rect(x,y,x+w,y+34),17,17,P(GRAY,.35*a)); c.drawRoundRect(skia.Rect(x,y,x+w*f,y+34),17,17,P(GOLD,.95*a))
    text(c,'55%',W/2,520,120,color=GOLD,a=a,align='c',w='Bold',disp=True); text(c,'of nose touches counted as a full back-up, over 20 test runs',W/2,590,38,a=a,align='c',w='Medium')
    b=fade(t,4.6,9.,.5); text(c,'About 40 connections were added by hand. They do much of the work.',W/2,740,38,color=(200,210,226),a=b,align='c',w='Medium'); text(c,'Adult wiring, learning off.',W/2,796,38,color=(200,210,226),a=b,align='c',w='Medium')
def s_end(c,t):                     # 55.4 to 60
    a=fade(t,0,4.4,.5); bg(c,(t*1.2,0),t+57); s=E0+8+t; PL.draw(c,s,430,off=(0,-215),nv=NV,act=act(s),a=a,grid=False,scale_bar=False,mark=False)
    text(c,'See the code',W/2,690,44,color=(170,190,214),a=a,align='c',w='Medium'); text(c,'github.com/fbobe321/voyager',W/2,765,62,a=a,align='c')
SC=[(0,5,s_teaser),(5,11,s_intro),(11,23,s_real),(23,41,s_slow),(41,48.6,s_nine),(48.6,57.6,s_limits),(57.6,62,s_end)]
def frame(n):
    t=n/FPS; sf=skia.Surface(W,H); c=sf.getCanvas()
    for a,b,f in SC:
        if a<=t<b: 
            f(c,t-a)
            if f is not s_intro: tag(c,1. if f is not s_end else fade(t-a,0,4.4,.5),R.test)
            if a==0: c.drawRect(skia.Rect(0,0,W,H),P(NAVY,float(1-ease(t/.25)+ease((t-4.7)/.3)),cap=False))
            break
    return sf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
def part(z):
    k,a,b=z; f=f'{OUT}.{k}.mp4'
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','medium','-crf','17','-pix_fmt','yuv420p','-threads','1',f],stdin=subprocess.PIPE)
    for n in range(a,b): p.stdin.write(frame(n).tobytes())
    p.stdin.close(); p.wait(); return f
if __name__=='__main__':
    if len(sys.argv)>3 and sys.argv[3]=='stills':
        for s in sys.argv[4].split(','): skia.Image.fromarray(frame(int(float(s)*FPS)),skia.kRGBA_8888_ColorType).save(f'{OUT}_{s}.png')
    else:
        n=int(T_END*FPS); K=12; e=np.linspace(0,n,K+1).astype(int)
        with Pool(4) as p: fs=p.map(part,[(k,e[k],e[k+1]) for k in range(K)],chunksize=1)
        open(OUT+'.txt','w').write(''.join(f"file '{os.path.abspath(f)}'\n" for f in fs)); subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',OUT+'.txt','-c','copy',OUT],check=True); [os.remove(f) for f in fs+[OUT+'.txt']]
