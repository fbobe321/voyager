"""Puts the parts of a long video together: joins the pictures, then lays the voice, the music, the signature and the low hits under them.
usage: python3 assemble.py FOLDER_OF_PARTS OUT.mp4 [part names, in order]. Without names, the parts of long video 1."""
import sys,os,json,subprocess,numpy as np,soundfile as sf
D,OUT=sys.argv[1],sys.argv[2]; HOME=os.environ.get('WORM_VIDEOS',os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/'; SR=48000
ORDER='open title ch1 speed straight backup turn ch2 nose tap repel light ch3 food slow eat search poop ch4 salt warm co2 scent close outro'.split() if len(sys.argv)<4 else sys.argv[3:]
rd=lambda f:np.frombuffer(subprocess.run(['ffmpeg','-nostdin','-v','error','-i',f,'-f','f32le','-ac','2','-ar',str(SR),'-'],capture_output=True).stdout,'f4').reshape(-1,2).astype(float)
J=[json.load(open(f'{D}/{p}.mp4.json')) for p in ORDER]; ST=np.r_[0,np.cumsum([j['len'] for j in J])]; n=int(ST[-1]*SR); vo=np.zeros(n); bed=np.zeros((n,2)); t=np.arange(n)/SR
def put(x,a,at,g=1.): i=int(at*SR); m=min(len(a),n-i); x[i:i+m]+=a[:m]*g
for j,s in zip(J,ST):
    for o,f,_ in j['vo']: put(vo,rd(HOME+'work/voice/'+f)[:,0],s+o)
at=lambda p:ST[ORDER.index(p)]; M=HOME+'music/voyager-'
loop=rd(M+'background-loop-40s.flac')*10**(7.5/20); HT,HO='title' in ORDER,'outro' in ORDER; a0,a1=int(ST[ORDER.index('title')+1]*SR) if HT else 0,int(at('outro')*SR) if HO else n; k=np.arange(a1-a0); L=loop[k%len(loop)]; T=len(k)/SR; L=L*np.minimum(1,np.minimum(k/SR/3.,(T-k/SR)/3.))[:,None]; bed[a0:a1]+=L*.62
if HT and at('title')>0:
    th=rd(M+'theme-sample.mp3'); m=int((at('title')+.4)*SR); th=th[max(0,min(int(16*SR),len(th)-m)):]; m=min(m,len(th)); q=np.arange(m)/SR; bed[:m]+=th[:m]*(.7*np.minimum(1,np.minimum(q/.6,(m/SR-q)/.9)))[:,None]
put(bed,rd(M+'signature-5-notes.mp3'),at('title') if HT else 0.,.95 if HT else .6)
if HO: put(bed,rd(M+'outro-20s.mp3'),at('outro'),.95)
for c in ORDER:
    if c in('ch2','ch3','ch4','turn3','smell'): put(bed,rd(M+'signature-5-notes.mp3')[:int(3.6*SR)]*np.minimum(1,(3.6*SR-np.arange(int(3.6*SR)))/(1.5*SR))[:,None],at(c),.6)
env=np.convolve(np.abs(vo),np.ones(SR//5)/(SR//5),'same'); dk=np.clip(env/.03,0,1); c_=np.cumsum(np.r_[0,dk]); w=SR//2; dk=(c_[np.minimum(n,np.arange(n)+w//2)]-c_[np.maximum(0,np.arange(n)-w//2)])/w; x=bed*(1-.6*dk)[:,None]+vo[:,None]
q=np.arange(int(.9*SR))/SR; hit=np.sin(2*np.pi*(62*q+18*(1-np.exp(-q*18))/18))*np.exp(-q*6.5)+.18*np.sin(2*np.pi*466.16*q)*np.exp(-q*7)
for j,s in zip(J,ST):
    for o in j['hits']: put(x,np.stack([hit]*2,1),s+o,.35)
sf.write(OUT+'.wav',x/max(1,abs(x).max()/.89),SR); open(OUT+'.txt','w').write(''.join(f"file '{os.path.abspath(D)}/{p}.mp4'\n" for p in ORDER))
subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-f','concat','-safe','0','-i',OUT+'.txt','-i',OUT+'.wav','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-ar','48000','-af','loudnorm=I=-15:TP=-1.5:LRA=11','-movflags','+faststart',OUT],check=True); os.remove(OUT+'.txt'); os.remove(OUT+'.wav')
f=lambda s:f'{int(s)//60:02d}:{int(s)%60:02d}'; print('length',f(ST[-1])); [print(f(s),p) for p,s in zip(ORDER,ST)]
