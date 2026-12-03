# our chunk ids for the 1024^2 xy crops at published slices S..., appended to ourchunks.txt (unique)
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, json, numpy as np
from PIL import Image
D=DATA+'/ink/dl/mesh/'
X,Y,Z=(np.array(Image.open(D+c+'.tif'),dtype=np.float64) for c in 'xyz')
at=json.load(open(DATA+'/claim/claim.zarr/.zattrs'))['recon']; sh=json.load(open(DATA+'/claim/claim.zarr/.zarray'))['shape']
ch=set(tuple(map(int,l.split())) for l in open(DATA+'/claim/ourchunks.txt') if l.strip())
n0=len(ch)
for s in map(int,sys.argv[1:]):
    m=(X>0)&(np.abs(Z-s)<10); cy,cx=int(np.median(Y[m])),int(np.median(X[m])); r0,c0=cy-512,cx-512
    for Zf in (s-14717.6-at['Z0']-1, s-14717.6-at['Z0']+2):
        kz=int(Zf)//128
        for row in range(r0,r0+1024,64):
            for col in range(c0,c0+1024,64):
                iy=4424-row-at['y0']; ix=col-4424-at['x0']
                if 0<=iy<sh[1] and 0<=ix<sh[2]: ch.add((kz,int(iy)//128,int(ix)//128))
open(DATA+'/claim/ourchunks.txt','w').write('\n'.join('%d %d %d'%t for t in sorted(ch))+'\n'); print(n0,'->',len(ch))
