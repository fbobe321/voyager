import os; HOME=os.environ.get('WORM_VIDEOS','../..')+'/'
import subprocess,numpy as np,soundfile as sf,sys
SR=48000; M=HOME+'music/'
def rd(f): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-f','f32le','-ac','2','-ar',str(SR),'-'],capture_output=True).stdout,'f4').reshape(-1,2).astype(float)
TH=rd(M+'voyager-theme-sample.mp3'); t=np.arange(int(.9*SR))/SR; hit=np.sin(2*np.pi*(62*t+18*(1-np.exp(-t*18))/18))*np.exp(-t*6.5)+.18*np.sin(2*np.pi*466.16*t)*np.exp(-t*7)
for k,T,H in(('tap',24.,(1.6,9.2,15.4)),('turn',27.,()),('food',26.,()),('cells',24.,())):
    n=int(T*SR); x=TH[:n].copy(); e=np.minimum(1,np.minimum(np.arange(n)/SR/.25,(n-np.arange(n))/SR/1.8)); x*=e[:,None]*.75
    for h in H: i=int(h*SR); m=min(len(hit),n-i); x[i:i+m]+=hit[:m,None]*.4
    x/=max(1,abs(x).max()/.89); sf.write(f'sh/{k}.wav',x,SR)
