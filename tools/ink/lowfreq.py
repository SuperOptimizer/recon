# low-frequency uniformity: in the box's air (and papyrus) voxels, the sd of 16^3 block means (shading / bias that per-projection
# intensity errors leave), for each volume; plus the mean level of air and papyrus
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, numpy as np
nz,ny,nx=[int(t) for t in sys.argv[1].split(',')]
for f in sys.argv[2:]:
    v=np.fromfile(f,np.float32).reshape(nz,ny,nx)
    B=16; a=v[:nz//B*B,:ny//B*B,:nx//B*B].reshape(nz//B,B,ny//B,B,nx//B,B)
    m=a.mean((1,3,5)); s=a.std((1,3,5))
    air=s<np.percentile(s,20)              # the flattest blocks: air or homogeneous
    print('%-10s air-block level %.5f sd %.5f | all-block mean %.5f sd %.5f'%(os.path.basename(f)[:-4],m[air].mean(),m[air].std(),m.mean(),m.std()))
