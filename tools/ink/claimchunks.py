# the published level-0 chunks the First Letters mesh touches over the claim box (u -16..24, v -8..4 mm) within +-16 voxels of the surface
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np
from PIL import Image
D=DATA+'/ink/dl/mesh/'
X,Y,Z=(np.array(Image.open(D+c+'.tif'),dtype=np.float64) for c in 'xyz')
I,J=np.mgrid[0:X.shape[0],0:X.shape[1]]; u=-36+0.1728*J; v=-21+0.1728*I
s=(u>-16)&(u<24)&(v>-8)&(v<4)&(X>0)
P=np.stack([Z[s],Y[s],X[s]],1)
ch=set()
for d in np.arange(-24,25,8):
    for e in np.array(np.meshgrid([-1,0,1],[-1,0,1],[-1,0,1])).reshape(3,-1).T*np.array([16,16,16]):
        q=((P+e)//128).astype(int)
        for t in map(tuple,q): ch.add(t)
print(len(ch)); open(DATA+'/claim/pubchunks.txt','w').write('\n'.join('%d %d %d'%t for t in sorted(ch))+'\n')
print('z',min(t[0] for t in ch),max(t[0] for t in ch),'y',min(t[1] for t in ch),max(t[1] for t in ch),'x',min(t[2] for t in ch),max(t[2] for t in ch))
