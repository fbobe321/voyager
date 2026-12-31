import os; HOME=os.environ.get('WORM_VIDEOS','../..')+'/'
import json,sys,subprocess,numpy as np,soundfile as sf
SR=48000; T=62; M=HOME+'music/'; mix=np.zeros((T*SR,2)); vo=np.zeros(T*SR)
def rd(f): 
    r=subprocess.run(['ffmpeg','-v','error','-i',f,'-f','f32le','-ac','2','-ar',str(SR),'-'],capture_output=True).stdout; return np.frombuffer(r,'f4').reshape(-1,2).astype(float)
def put(a,t,g=1.):
    i=int(t*SR); n=min(len(a),len(mix)-i); mix[i:i+n]+=a[:n]*g
for i,(t,s) in enumerate(json.load(open('lines.json'))):
    a=rd(f'v_{i}.wav')[:,0]; k=int(t*SR); n=min(len(a),len(vo)-k); vo[k:k+n]+=a[:n]
put(rd(M+'voyager-signature-5-notes.mp3'),5.0,.9)
th=rd(M+'voyager-theme-sample.mp3'); n=len(th); e=np.minimum(1,np.minimum(np.arange(n)/SR/1.5,(n-np.arange(n))/SR/4))[:,None]
bed=np.zeros_like(mix); L=min(n,len(mix)-14*SR); bed[14*SR:14*SR+L]=(th*e)[:L]
env=np.convolve(np.abs(vo),np.ones(SR//5)/(SR//5),'same'); d=np.clip(env/.03,0,1); d=np.convolve(d,np.ones(SR//3)/(SR//3),'same'); mix+=bed*(.42*(1-.62*d))[:,None]
t=np.arange(int(.9*SR))/SR; th=np.sin(2*np.pi*(62*t+18*(1-np.exp(-t*18))/18))*np.exp(-t*6.5)+.18*np.sin(2*np.pi*466.16*t)*np.exp(-t*7)
for x,g in((1.6,.5),(15.0,.45),(24.4,.45)): put(np.stack([th]*2,1),x,g)
sw=np.sin(2*np.pi*np.cumsum(58.27+0*np.arange(int(2.4*SR)))/SR)*np.minimum(1,np.arange(int(2.4*SR))/SR/1.4)*np.minimum(1,(2.4-np.arange(int(2.4*SR))/SR)/.8); put(np.stack([sw]*2,1),.0,.10)
mix+=vo[:,None]*1.0; mix/=max(1,np.abs(mix).max()/.89); sf.write('mix.wav',mix,SR)
