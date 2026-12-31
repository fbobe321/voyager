"""Writes one page of words for every finished Short into the scripts folder: title, description, voice lines and on-screen text, read from the program that draws it.
usage: python3 write_scripts.py            (titles and first lines come from scripts/shorts.json)"""
import json,os,subprocess,sys
D=os.path.dirname(os.path.abspath(__file__)); H=os.path.dirname(D)
REST='''This is a computer simulation with adult wiring and learning off. Some connections between its cells were added by hand.

Code: https://github.com/fbobe321/voyager
Cell shapes: Virtual Worm project, OpenWorm.

#celegans #neuroscience #simulation'''
J=json.load(open(H+'/scripts/shorts.json')); ONLY=os.environ.get('ONLY')       # ONLY=Day writes just the pages whose number starts with that
cache=sys.argv[1] if len(sys.argv)>1 else None
idx='# Titles and first lines of the Shorts\n\nThe rest of the description is the same for every Short:\n\n```\n'+REST+'\n```\n\n| Short | Title | First line of the description | Made |\n|---|---|---|---|\n'
for x in J:
    n=x['number']; lab=('Short '+n) if n.isdigit() else n; idx+=f"| {lab}. {x['name']} | {x['title']} | {x['first_line']} | {'yes' if x['kind'] else 'waits for a recording'} |\n"
    if not x['kind'] or (ONLY and not lab.startswith(ONLY)): continue
    w=open(f"{cache}/s_{x['kind']}.txt").read() if cache else subprocess.run([sys.executable,'words.py']+(['hologram.py'] if x['kind']=='holo' else ['shorts.py',x['kind']]),cwd=D,capture_output=True,text=True,check=True).stdout
    w=w[w.index('Length'):].replace('\nVoice\n','\n## Voice\n').replace('\nOn screen\n','\n## On screen\n')
    open(f"{H}/scripts/{lab.lower().replace(' ','-')}-{x['name'].lower().replace(',','').replace(' ','-')}.md",'w').write(f"# {lab}: {x['name']}\n\n**Title:** {x['title']}\n\n**Make it:** `{'HV=1080x1920 python3 hologram.py' if x['kind']=='holo' else 'python3 shorts.py '+x['kind']} \"{lab} {x['name']}.mp4\"`\n\n**Recording:** {x['recording']}\n\n{w}\nTimes are minutes and seconds. Text that changes with the numbers, like a running clock, is left out.\n\n## Description\n\n```\n{x['first_line']}\n\n{x['more']+chr(10)*2 if 'more' in x else ''}{REST}\n```\n")
open(H+'/scripts/titles-of-the-shorts.md','w').write(idx)
