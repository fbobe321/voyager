"""Builds neurons3d.npz, the 302 cell shapes the videos draw, from OpenWorm's CElegansNeuroML files (one .nml file per cell).
usage: python3 cell_shapes.py FOLDER_OF_NML_FILES cells.txt neurons3d.npz   (cells.txt lists the 302 names in the order the recordings use)
In the result, p and q are the two ends of every straight piece (micrometers), idx says which cell a piece belongs to, and soma holds each cell body as x, y, z and diameter."""
import sys,numpy as np,xml.etree.ElementTree as ET
names=open(sys.argv[2]).read().split(); P,Q,I,S=[],[],[],[]
for k,n in enumerate(names):
    r=ET.parse(f'{sys.argv[1]}/{n}.nml').getroot(); ns=r.tag[:r.tag.index('}')+1]; pt=lambda e:[float(e.get(a)) for a in('x','y','z','diameter')]; seg={}
    for s in r.iter(ns+'segment'):
        d=pt(s.find(ns+'distal')); x=s.find(ns+'proximal'); par=s.find(ns+'parent'); a=pt(x) if x is not None else seg[par.get('segment')][1]; seg[s.get('id')]=(a,d,s.get('name'))
        if par is None: S.append(d)
        P.append(a[:3]); Q.append(d[:3]); I.append(k)
np.savez_compressed(sys.argv[3],names=np.array(names),idx=np.array(I,'i2'),p=np.array(P,'f4'),q=np.array(Q,'f4'),soma=np.array(S,'f4'))
