# local sub-voxel shift field between ours and published: per 64x64 tile on several slices, least squares
# pub ~ a*ours + b + sx*d/dx + sy*d/dy + sz*d/dz (ours) ; shift in voxels of ours that best matches published
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, os, sys
exec(open('cmp_load.py').read())
gz,gy,gx=np.gradient(r)
T=64
rows=[]
for iz in [16,64,112]:
  for ty in range(0,ny,T):
    for tx in range(0,nx,T):
        sl=(iz,slice(ty,ty+T),slice(tx,tx+T))
        M=np.stack([r[sl].ravel(),np.ones(T*T),gx[sl].ravel(),gy[sl].ravel(),gz[sl].ravel()],1)
        c,*_=np.linalg.lstsq(M,A[sl].ravel(),rcond=None)
        a=c[0]; rows.append((iz,ty+T/2,tx+T/2,c[2]/a,c[3]/a,c[4]/a))
R=np.array(rows)
# shift (published = ours shifted by -s): fit sx,sy as affine in (x,y) of published coordinates relative to the axis
# box row j (after flip) -> published row 4424-(y0+ny-1)+j ; y_up = (y0+ny-1) - j ; x = x0 + i
yu=(y0+ny-1)-R[:,1]; xx=x0+R[:,2]
for name,col in [('sx',3),('sy',4),('sz',5)]:
    M=np.stack([np.ones(len(R)),xx,yu],1); c,*_=np.linalg.lstsq(M,R[:,col],rcond=None)
    print(name,'mean %.3f sd %.3f | affine: const %.3f, d/dx %.2e, d/dy %.2e'%(R[:,col].mean(),R[:,col].std(),*c))
print('rotation estimate (rad): sx~ -th*y_img, sy~ th*x : compare d sx/d row and d sy/d x')
