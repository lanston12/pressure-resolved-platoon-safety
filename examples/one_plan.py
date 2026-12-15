"""Replay the first accepted plan and illustrate two distinct rejections."""
from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from core import certify,box
x=json.loads((ROOT/'results/frozen/one_plan.json').read_text())
j=x['j']
r=x['expiry']-x['origin']+.002
for mode in ['original','short_gap','late_brake']:
 a=np.array(x['commands'])
 if mode=='late_brake':a[-1,0]=r-.032
 ans=certify(box(j+1),box(j),np.array(x['xf']),np.array(x['xp']),a,r,5 if mode=='short_gap' else x['gap'],x['method'],prelude=x['prelude'])
 print(mode,ans['status'],ans['reason'],ans['margin'])
 if mode=='original':assert abs(ans['margin']-x['margin'])<1e-7
 else:assert ans['status']=='UNKNOWN'
