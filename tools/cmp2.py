import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, sys
a=np.fromfile(sys.argv[1],np.float32).reshape(-1,512,512)
b=np.fromfile(sys.argv[2],np.float32).reshape(-1,512,512)
o=int(sys.argv[3]); a=a[o:o+b.shape[0]]
d=np.abs(a-b); print('max %.3g mean %.3g signal rms %.3g rel rms %.3g'%(d.max(),d.mean(),a.std(),np.sqrt((d**2).mean())/a.std()))
