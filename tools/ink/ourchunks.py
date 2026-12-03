# our claim.zarr chunk ids that the along-mesh renders touch (mesh over u -16..24, v -8..4 mm, depth -14..+14), published -> ours with
# our Z = s - 14717.6 (the measured offset in this range), y = 4424 - row, x = col - 4424, minus the box origin
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import json, numpy as np
from PIL import Image
D=DATA+'/ink/dl/mesh/'
X,Y,Z=(np.array(Image.open(D+c+'.tif'),dtype=np.float64) for c in 'xyz')
I,J=np.mgrid[0:X.shape[0],0:X.shape[1]]; u=-36+0.1728*J; v=-21+0.1728*I
s=(u>-16)&(u<24)&(v>-8)&(v<4)&(X>0)
P=np.stack([Z[s],Y[s],X[s]],1)
at=json.load(open(DATA+'/claim/claim.zarr/.zattrs'))['recon']; sh=json.load(open(DATA+'/claim/claim.zarr/.zarray'))['shape']
ch=set()
for e in np.array(np.meshgrid([-14,0,14],[-14,0,14],[-14,0,14])).reshape(3,-1).T:
    q=P+e; o=np.stack([q[:,0]-14717.6-at['Z0'],4424-q[:,1]-at['y0'],q[:,2]-4424-at['x0']],1)
    k=(o//128).astype(int)
    for t in map(tuple,k):
        if all(0<=t[i]<(sh[i]+127)//128 for i in range(3)): ch.add(t)
open(DATA+'/claim/ourchunks.txt','w').write('\n'.join('%d %d %d'%t for t in sorted(ch))+'\n'); print(len(ch))
