# the canvas crop (r0,c0,h,w) whose mesh points lie inside a box (published voxels) with a margin for the depth range
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, numpy as np
from PIL import Image
D=DATA+'/ink/dl/mesh/'
X,Y,Z=(np.array(Image.open(D+c+'.tif'),dtype=np.float64) for c in 'xyz')
b=np.load(sys.argv[1]); b0=b[:3]; n=b[3:]; m=int(sys.argv[2]) if len(sys.argv)>2 else 14
ins=(X>0)&(Z>=b0[0]+m)&(Z<b0[0]+n[0]-m)&(Y>=b0[1]+m)&(Y<b0[1]+n[1]-m)&(X>=b0[2]+m)&(X<b0[2]+n[2]-m)
i,j=np.nonzero(ins)
# the largest rectangle of grid cells fully inside: shrink the bounding box until all nodes in it are inside
i0,i1,j0,j1=i.min(),i.max(),j.min(),j.max()
while not ins[i0:i1+1,j0:j1+1].all() and i1>i0 and j1>j0:
    sub=ins[i0:i1+1,j0:j1+1]; fr=[sub[0].mean(),sub[-1].mean(),sub[:,0].mean(),sub[:,-1].mean()]; k=int(np.argmin(fr))
    if k==0: i0+=1
    elif k==1: i1-=1
    elif k==2: j0+=1
    else: j1-=1
print('%d,%d,%d,%d'%(20*i0,20*j0,20*(i1-i0),20*(j1-j0)))
