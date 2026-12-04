# full slice (full8.f32 slice 4, Z -7000, V1 settings, 8847^2): (1) seams: the half-acquisition overlap edges map to radii
# |2106.5 - 4423.5| = 2317 and |2527.5 - 4423.5| = 1896; the angular-mean radial profile there vs its neighbourhood (high-pass);
# (2) beam hardening / cupping: the mean of papyrus voxels (above the material threshold) per radius band, and per path length
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np
n=8847
v=np.memmap(DATA+'/out/full8.f32',np.float32,mode='r',shape=(8,n,n))
s=np.array(v[3:6]).mean(0)
iy,ix=np.mgrid[0:n,0:n]; r=np.hypot(ix-(n-1)/2,iy-(n-1)/2); ri=r.astype(int)
cnt=np.bincount(ri.ravel()); prof=np.bincount(ri.ravel(),weights=s.ravel())/np.maximum(cnt,1)
hp=prof-np.convolve(prof,np.ones(21)/21,'same')
for R in (1896,2317):
    w=hp[R-30:R+31]; print('seam radius %d: high-passed profile there %+.5f, max |.| within +-3 px %.5f; sd over +-30 px %.5f (1/cm)'%(R,hp[R],np.abs(hp[R-3:R+4]).max(),w.std()))
air=np.percentile(s[s>0][::97],20)
mat=s>0.08
print('material voxels (> 0.08 1/cm): %.1f %%'%(100*mat.mean()))
for lo in range(0,3600,400):
    m=mat&(r>=lo)&(r<lo+400)
    if m.sum()>1000: print('  r %4d-%4d: mean papyrus %.4f 1/cm, median %.4f (n %d)'%(lo,lo+400,s[m].mean(),np.median(s[m]),m.sum()))
