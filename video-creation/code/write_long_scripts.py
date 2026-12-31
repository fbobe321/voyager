"""Writes the words of a finished long video into the scripts folder, with the times, from the files its parts leave behind.
usage: python3 write_long_scripts.py FOLDER_OF_PARTS "TITLE" page-name.md "how it is made" part [part ...]"""
import json,sys,os
D,T,F,MK=sys.argv[1:5]; H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); s=0; o=[f'# {T}','',f'**Make it:** {MK}','','## Voice, with the time it starts','']
for p in sys.argv[5:]:
    j=json.load(open(f'{D}/{p}.mp4.json'))
    if j['vo']: o+=[f'**Part `{p}`**, from {int(s)//60}:{int(s)%60:02d}','']+[f'- {int(s+a)//60}:{int(s+a)%60:02d}  {l}' for a,_,l in j['vo']]+['']
    s+=j['len']
o.insert(4,f'Length {int(s)//60}:{int(s)%60:02d}.\n'); open(f'{H}/scripts/{F}','w').write('\n'.join(o))
