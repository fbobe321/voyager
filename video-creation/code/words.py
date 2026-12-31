"""Writes down every word of a video: the voice lines with their times, and each line on screen with the seconds it is visible.
usage: python3 words.py shorts.py KIND | long1.py PART | hologram.py"""
import sys,os,runpy,json
SC,ARG=sys.argv[1],sys.argv[2:]; os.environ['WV']='1080x1920' if 'shorts' in SC else '1920x1080'
import wormviz as V
LOG={}; NOW=[0.]; t0=V.text
def text(c,s,x,y,size,color=V.WHITE,a=1.,**k):
    if a>.35: L=LOG.setdefault(str(s),[NOW[0],NOW[0],0.,y,size]); L[1]=NOW[0]; L[2]=max(L[2],a)
    return t0(c,s,x,y,size,color=color,a=a,**k)
V.text=text; os.makedirs(V.HOME+'work',exist_ok=True); sys.argv=[SC]+(ARG or [])+[V.HOME+'work/words_out']
m=runpy.run_path(SC,run_name='words'); fps=m['FPS']; T=m['T_END']; step=.5; t=0.
while t<T-.02: NOW[0]=t; m['frame'](int(t*fps)); t+=step
import re
vo=m.get('VOICE') or [(o,l) for o,_,l in m['VO']]; f=lambda x:f'{int(x)//60}:{x%60:04.1f}'
num=lambda s:bool(re.fullmatch(r'[\d.,:%]+( mm)?( back)?|in [\d.]+ seconds.*|\d+:\d+ of 10:00',s))
print(f'Length {T:.1f} seconds.\n\nVoice\n'); [print(f'- {f(o)}  {l}') for o,l in vo]; print('\nOn screen\n')
out=[]
for s,L in sorted(LOG.items(),key=lambda v:(v[1][0],v[1][3])):
    if num(s): continue
    k=[o for o in out if o[1:3]==L[:2] and o[4]==L[4] and 0<L[3]-o[3]<L[4]*1.35]           # one sentence set on two lines
    if k: k[0][0]+=' '+s; k[0][3]=L[3]
    else: out.append([s,*L[:2],L[3],L[4]])
for s,a,b,_,_ in out: print(f'- {f(a)} to {f(min(T,b+step))}  {s}')
