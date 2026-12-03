import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import re, numpy as np
t=[];dx=[];dy=[];pr=[]
for l in open(DATA+'/out/geom.txt'):
    m=re.search(r't +(\d+) s\): column shift ([-+.\d]+), row shift ([.\d]+) \(z scale predicts ([.\d]+)',l)
    if m: t.append(float(m[1])); dx.append(float(m[2])); dy.append(float(m[3])); pr.append(float(m[4]))
t=np.array(t);dx=np.array(dx);d=np.array(dy)-np.array(pr)
for lo,hi in [(0,650),(650,2000),(2000,4000),(4000,7000)]:
    m=(t>=lo)&(t<hi)
    if m.any(): print('t %4d-%4d s: column shift mean %+.3f sd %.3f; row shift - predicted mean %+.3f sd %.3f (n %d)'%(lo,hi,dx[m].mean(),dx[m].std(),d[m].mean(),d[m].std(),m.sum()))
