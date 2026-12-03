# the box (published voxel frame) around line 1 near u = -4 mm: extent of the surface there, and the box that holds it
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np
from PIL import Image
D=DATA+'/ink/dl/'
def tif(p): return np.array(Image.open(p), dtype=np.float32)
X,Y,Z=(tif(D+'mesh/'+c+'.tif') for c in 'xyz')
I,J=np.mgrid[0:X.shape[0],0:X.shape[1]]
u=-36+0.1728*J; v=-21+0.1728*I
import sys
UC=float(sys.argv[1]); VC=float(sys.argv[2]); NM=sys.argv[3]
s=(np.abs(u-UC)<2.3)&(np.abs(v-VC)<1.15)&(X>0)
lo=np.array([Z[s].min(),Y[s].min(),X[s].min()]); hi=np.array([Z[s].max(),Y[s].max(),X[s].max()])
print('surface patch zyx min', np.round(lo), 'max', np.round(hi), 'span', np.round(hi-lo))
n=np.array([192,512,512]); c=(lo+hi)/2
b0=np.round(c-n/2).astype(int)
print('box zyx lo', b0, 'n', n, '-> recon: Z0 %d, x0 %d, y0 %d (nz %d, ny %d, nx %d)'%(b0[0]-14722, b0[2]-4424, 4424-(b0[1]+n[1]-1), n[0], n[1], n[2]))
print('published chunks z %d..%d y %d..%d x %d..%d'%(b0[0]//128,(b0[0]+n[0]-1)//128,b0[1]//128,(b0[1]+n[1]-1)//128,b0[2]//128,(b0[2]+n[2]-1)//128))
np.save(DATA+'/ink/box_'+NM+'.npy', np.concatenate([b0,n]))
