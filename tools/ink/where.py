# 3-D extent of the strongest ink (line 1) on the claim surface
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
D=DATA+'/ink/dl/'
def tif(p): return np.array(Image.open(p), dtype=np.float32)
X,Y,Z=(tif(D+'mesh/'+c+'.tif') for c in 'xyz')
print('mesh grid', X.shape)
K=115.741
im=np.array(Image.open(D+'claim.png').convert('L')).astype(np.float32)
def ink_at(u,v):
    px=np.round(220+(u+30)*K).astype(int); py=np.round(195+(15-v)*K).astype(int)
    return 1-im[py,px]/255
I,J=np.mgrid[0:X.shape[0],0:X.shape[1]]
u=-36+0.1728*J; v=-21+0.1728*I
ok=(u>-30)&(u<30)&(v>-20)&(v<15)&(X>0)
ink=np.zeros(X.shape); ink[ok]=ink_at(u[ok],v[ok])
for name,sel in [('claim box',(u>-15)&(u<23)&(v>-6.84)&(v<2.72)),('line 1 letters',(u>-12)&(u<4)&(v>-1.5)&(v<2.0))]:
    s=sel&ok
    print(name,'nodes',s.sum(),'ink>0.5 frac %.3f'%(ink[s]>0.5).mean(),
      'x %.0f..%.0f y %.0f..%.0f z %.0f..%.0f'%(X[s].min(),X[s].max(),Y[s].min(),Y[s].max(),Z[s].min(),Z[s].max()))
# how u and v run in xyz near the line centre
i0=int(round((0.3+21)/0.1728)); j0=int(round((-4+36)/0.1728))
du=np.array([X[i0,j0+5]-X[i0,j0],Y[i0,j0+5]-Y[i0,j0],Z[i0,j0+5]-Z[i0,j0]])/(5*0.1728)
dv=np.array([X[i0+5,j0]-X[i0,j0],Y[i0+5,j0]-Y[i0,j0],Z[i0+5,j0]-Z[i0,j0]])/(5*0.1728)
print('at u -4, v 0.3: xyz %.0f %.0f %.0f; d/du (vx per mm) %s, d/dv %s'%(X[i0,j0],Y[i0,j0],Z[i0,j0],np.round(du,1),np.round(dv,1)))
