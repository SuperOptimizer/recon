# correlation of a 32-slice box result (slices 48..79 of the M1 box) with the published volume, against the CPU M1 result
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, sys
exec(open(TOOLS+'/cmp_load.py').read())
def corr(a,b):
    a=a-a.mean(); b=b-b.mean(); return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
q=np.fromfile(sys.argv[1],np.float32).reshape(32,512,512)[:,::-1,:]
print('published vs CPU M1 %.4f, vs %s %.4f'%(corr(A[48:80],r[48:80]),sys.argv[1],corr(A[48:80],q)))
