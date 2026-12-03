# ink CNR at depth +10 (and +9..+11 pooled) in four y-quarters of the box: how stable the differences between variants are
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, numpy as np
fs=sys.argv[1:]; sys.argv=['x']
_s=open(TOOLS+'/score.py').read(); exec(_s.split("score('published'")[0]); exec(_s[_s.index('def align'):])
P=published()
def cnr(v,q):
    sel=np.zeros(n,bool); sel[:,q*128:(q+1)*128,:]=True
    d=(dep>=9)&(dep<=11)&sel
    ik=v[(lab==2)&d]; pp=v[(lab==1)&d]
    return (ik.mean()-pp.mean())/pp.std()
rows=[('published',[cnr(P,q) for q in range(4)])]
for f in fs:
    v=np.fromfile(f,np.float32).reshape(n[0],n[1],n[2])[:,::-1,:]
    v,dz,c=align(v,P)
    rows.append((os.path.basename(f)[:-4],[cnr(v,q) for q in range(4)]))
base=dict(rows)['V1']
for nm,r in rows:
    print('%-10s quarters %s  mean %.3f | minus V1: %s'%(nm,' '.join('%+.3f'%x for x in r),np.mean(r),' '.join('%+.3f'%(a-b) for a,b in zip(r,base))))
