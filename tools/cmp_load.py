import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, os
nz,ny,nx,Z0,y0,x0=128,512,512,-7064,-311,-584
r=np.fromfile(DATA+'/out/m1_box.f32',np.float32).reshape(nz,ny,nx)[:,::-1,:].copy()
D=DATA+'/pub/l0'; zc=[59,60,61]; yc=list(range(32,38)); xc=list(range(29,35))
P=np.zeros((128*len(zc),128*len(yc),128*len(xc)),np.uint8)
for a,z in enumerate(zc):
    for b,y in enumerate(yc):
        for c,x in enumerate(xc):
            p=f'{D}/{z}.{y}.{x}'
            if os.path.exists(p): P[a*128:(a+1)*128,b*128:(b+1)*128,c*128:(c+1)*128]=np.fromfile(p,np.uint8).reshape(128,128,128)
pz,py,px=128*zc[0],128*yc[0],128*xc[0]
zoff=14722; ey=4424-(y0+ny-1)-py; ex=4424+x0-px
s0=Z0+zoff-pz
A=P[s0:s0+nz,ey:ey+ny,ex:ex+nx].astype(np.float32)
