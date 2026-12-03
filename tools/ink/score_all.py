import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, numpy as np
sys_argv=sys.argv[1:]; sys.argv=['x']
exec(open(TOOLS+'/score.py').read())
P=published(); sharp('published',P)
for f in sys_argv:
    v=np.fromfile(f,np.float32).reshape(n[0],n[1],n[2])[:,::-1,:]
    nm=os.path.basename(f).replace('.f32','')
    v,dz,c=align(v,P)
    print('%-10s aligned: our slice = published slice + %.1f (correlation %.4f)'%(nm,dz,c))
    score(nm,v); sharp(nm,v)
