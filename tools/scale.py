# scale between published and ours: low-pass both (box 9^3 means), avoid clipped u8, least squares both ways
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np
exec(open(TOOLS+'/cmp_load.py').read())
pub=-0.03+A/255*0.175      # u8 window -> published f32
def lp(v,k=8):
    nz,ny,nx=(s//k for s in v.shape)
    return v[:nz*k,:ny*k,:nx*k].reshape(nz,k,ny,k,nx,k).mean((1,3,5))
for k in (1,4,8,16):
    P=lp(pub,k) if k>1 else pub; O=lp(r,k) if k>1 else r
    U=lp(A.astype(np.float32),k) if k>1 else A
    m=(U>8)&(U<247)
    p=P[m]; o=O[m]
    a=np.polyfit(o,p,1)[0]; b=1/np.polyfit(p,o,1)[0]
    print('block %2d: %d samples, corr %.4f, slope pub~ours %.4f, inverse fit %.4f, geometric mean %.4f'%(k,m.sum(),np.corrcoef(o,p)[0,1],a,b,np.sqrt(a*b)))
print('clipped fraction (u8 0 or 255 inside mask): %.4f'%(((A==255)|(A<=1)).mean()))
