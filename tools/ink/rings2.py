# rings on a full near-axis box (1024^2 centred on the axis): mean over all angles in 1-px radius bins (slices averaged), its
# high-pass (minus a 9-px running mean) per radius band, against the noise floor of a ring average (voxel noise / sqrt(voxels in it))
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, numpy as np
n=(8,1024,1024)
iy,ix=np.mgrid[0:1024,0:1024]; r=np.hypot(ix-512.0,iy-512.0)   # x0 = y0 = -512: the axis (x = y = 0) is pixel 512
ri=r.astype(int); cnt=np.bincount(ri.ravel())
def prof(v):
    p=np.bincount(ri.ravel(),weights=v.mean(0).ravel())/np.maximum(cnt,1); return p
for f in sys.argv[1:]:
    v=np.fromfile(f,np.float32).reshape(n); p=prof(v); hp=p-np.convolve(p,np.ones(9)/9,'same')
    noise=0.00655/np.sqrt(np.maximum(cnt,1)*n[0])
    out=[]
    for lo,hi in ((3,30),(30,100),(100,300),(300,500)):
        s=slice(lo,hi); out.append('r %d-%d: %.4f (noise floor %.4f)'%(lo,hi,hp[s].std(),noise[s].mean()))
    print('%-6s ring amplitude (1/cm, sd of the high-passed ring mean): %s'%(os.path.basename(f)[:-4],'; '.join(out)))
