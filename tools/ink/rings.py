# ring check near the axis (inner box: axis at box column 584, row 311 in our y-up frame): mean over the box's voxels in 1-px radius
# bins, its high-pass (minus a 9-px running mean) sd = ring amplitude; published from its chunks for comparison
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, numpy as np
nz,ny,nx=128,512,512
def rings(v):   # v: (z, row, col) with row = y index in our y-up frame
    iy,ix=np.mgrid[0:ny,0:nx]; x=-584+ix; y=-311+iy; r=np.hypot(x,y).astype(int)
    prof=np.bincount(r.ravel(),weights=v.mean(0).ravel(),minlength=1000)/np.maximum(np.bincount(r.ravel(),minlength=1000),1)
    rr=np.arange(len(prof)); ok=(rr>=120)&(rr<=700)
    k=np.ones(9)/9; hp=prof-np.convolve(prof,k,'same')
    return hp[ok].std(), prof[ok].std()
for f in sys.argv[1:]:
    v=np.fromfile(f,np.float32).reshape(nz,ny,nx)
    a,b=rings(v); print('%-8s ring (high-pass radial profile) sd %.5f 1/cm, of profile sd %.5f'%(os.path.basename(f)[:-4],a,b))
