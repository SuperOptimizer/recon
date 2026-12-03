# depth profiles (mean over labelled samples) and V-vs-published correlation on the ink box
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, numpy as np
fs=sys.argv[1:]; sys.argv=['x']
exec(open(TOOLS+'/score.py').read().split("score('published'")[0])
P=published()
def prof(v): return np.array([v[(lab>0)&(dep==d)].mean() for d in range(-6,13)])
def z(p): return (p-p.min())/(p.max()-p.min())
print('d          ', ' '.join('%5d'%d for d in range(-6,13)))
print('published  ', ' '.join('%5.2f'%x for x in z(prof(P))))
m=P>0
for f in fs:
    v=np.fromfile(f,np.float32).reshape(n[0],n[1],n[2])[:,::-1,:]
    print('%-11s'%os.path.basename(f)[:-4], ' '.join('%5.2f'%x for x in z(prof(v))), ' corr with published %.4f'%np.corrcoef(v[m][::7],P[m][::7])[0,1])
