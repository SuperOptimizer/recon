# ink / papyrus labels on the box grid (published voxel frame), from the claim image mapped through the claim mesh.
# Per surface sample (1 voxel apart in u, v) and per depth d in -6..12 voxels along the normal: label 2 (ink, image ink > 0.5) or
# 1 (papyrus, ink < 0.15); depth kept per voxel. The dashed claim-box outline in the image is excluded.
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
D=DATA+'/ink/dl/'
def tif(p): return np.array(Image.open(p), dtype=np.float64)
X,Y,Z=(tif(D+'mesh/'+c+'.tif') for c in 'xyz')
import sys
NM=sys.argv[1]; UC=float(sys.argv[2])
b=np.load(DATA+'/ink/box_'+NM+'.npy'); b0=b[:3]; n=b[3:]
K=115.741
im=np.array(Image.open(D+'claim.png').convert('L')).astype(np.float32)
ink_img=1-im/255
# the dashed outline: rows / cols of the claim box edges, +-4 px
bx0,bx1,by0,by1=1956,6354,1616,2722
outline=np.zeros(im.shape,bool)
for r in (by0,by1): outline[r-4:r+5,bx0-4:bx1+5]=True
for c in (bx0,bx1): outline[by0-4:by1+5,c-4:c+5]=True
# fine samples in (u, v): 1/K mm apart over the patch near the box
uu=np.arange(UC-4.5,UC+4.5,1/K); vv=np.arange(-2.0,3.0,1/K)
U,V=np.meshgrid(uu,vv)
fj=(U+36)/0.1728; fi=(V+21)/0.1728
i0=np.floor(fi).astype(int); j0=np.floor(fj).astype(int); ti=fi-i0; tj=fj-j0
def interp(A): return (A[i0,j0]*(1-ti)*(1-tj)+A[i0+1,j0]*ti*(1-tj)+A[i0,j0+1]*(1-ti)*tj+A[i0+1,j0+1]*ti*tj)
valid=(X[i0,j0]>0)&(X[i0+1,j0]>0)&(X[i0,j0+1]>0)&(X[i0+1,j0+1]>0)
P=np.stack([interp(Z),interp(Y),interp(X)],-1)          # z, y, x
du=np.gradient(P,axis=1); dv=np.gradient(P,axis=0)
nrm=np.cross(du,dv); nrm/=np.linalg.norm(nrm,axis=-1,keepdims=True)+1e-12
px=np.round(220+(U+30)*K).astype(int); py=np.round(195+(15-V)*K).astype(int)
ink=ink_img[py,px]; bad=outline[py,px]
lab=np.zeros(n,np.int8); dep=np.full(n,-128,np.int8)
cnt={1:0,2:0}
for d in range(-6,13):
    Q=np.round(P+d*nrm).astype(int)-b0
    inb=valid&~bad&np.all((Q>=0)&(Q<n),-1)
    for L,sel in ((2,ink>0.5),(1,ink<0.15)):
        m=inb&sel
        q=Q[m]
        lab[q[:,0],q[:,1],q[:,2]]=L; dep[q[:,0],q[:,1],q[:,2]]=d
        cnt[L]+=m.sum()
print('labelled voxels: ink %d, papyrus %d (box %s at %s)'%((lab==2).sum(),(lab==1).sum(),n,b0))
np.save(DATA+'/ink/lab_'+NM+'.npy',lab); np.save(DATA+'/ink/dep_'+NM+'.npy',dep)
# a check image: labels at the box's middle x-slab projected
pr=np.zeros((n[0],n[1]),np.uint8); pr[(lab==1).any(2)]=128; pr[(lab==2).any(2)]=255
Image.fromarray(pr).save(DATA+'/ink/lab_proj_'+NM+'.png')
