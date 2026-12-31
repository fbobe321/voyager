import os; HOME=os.environ.get('WORM_VIDEOS','../..')+'/'
import json,sys,numpy as np,soundfile as sf
from kokoro_onnx import Kokoro
k=Kokoro(HOME+'voice-model/kokoro-v1.0.onnx',HOME+'voice-model/voices-v1.0.bin')
L=json.load(open(sys.argv[1])); V=sys.argv[2]; out=sys.argv[3]
for i,(t,s) in enumerate(L):
    a,sr=k.create(s,voice=V,speed=0.95,lang='en-us'); sf.write(f'{out}_{i}.wav',a,sr); print(i,t,round(len(a)/sr,2),round(t+len(a)/sr,2),s[:60])
