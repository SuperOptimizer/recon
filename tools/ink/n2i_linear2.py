# Noise2Inverse noise measure and a linear baseline on the ink box.
# Noise: the two angular halves A, B (even / odd bins, each scaled to the full) differ by noise and by their missing-angle streaks;
# sd((A - B) / 2) is the noise of the full reconstruction (V3 + theta + norm) to the extent the halves' noise is independent.
# Linear N2I: a 5^3 filter h fitted by least squares so that h * A predicts B (and h * B predicts A); h applied to the full volume.
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, os
n=(256,512,256)
A=np.fromfile(DATA+'/ink/out/S0.f32',np.float32).reshape(n)
B=np.fromfile(DATA+'/ink/out/S1.f32',np.float32).reshape(n)
F=np.fromfile(DATA+'/ink/out/I3tn.f32',np.float32).reshape(n)
d=(A-B)/2; m=(A+B)/2
print('full vs mean of halves: rms diff / sd %.4f'%(np.sqrt(((F-m)**2).mean())/F.std()))
print('noise sd (A - B)/2: %.5f 1/cm; full-volume sd %.5f; noise / signal %.3f'%(d.std(),F.std(),d.std()/np.sqrt(max(F.var()-d.var(),1e-12))))
# least squares for h (5^3) from a subsample of voxels
R=2; offs=[(i,j,k) for i in range(-R,R+1) for j in range(-R,R+1) for k in range(-R,R+1)]
rng=np.random.default_rng(0)
idx=rng.integers([R,R,R],[n[0]-R,n[1]-R,n[2]-R],size=(300000,3))
def feats(V): return np.stack([V[idx[:,0]+a,idx[:,1]+b,idx[:,2]+c] for a,b,c in offs],1).astype(np.float64)
XA=feats(A); XB=feats(B); yA=A[idx[:,0],idx[:,1],idx[:,2]]; yB=B[idx[:,0],idx[:,1],idx[:,2]]
X=np.concatenate([XA,XB]); y=np.concatenate([yB,yA])
h,*_=np.linalg.lstsq(np.c_[X,np.ones(len(X))],y,rcond=None)
w=h[:-1].reshape(2*R+1,2*R+1,2*R+1); print('filter: centre %.3f, sum %.3f'%(w[R,R,R],w.sum()))
from numpy.fft import rfftn, irfftn
K=np.zeros(n,np.float32); 
for (a,b,c),v in zip(offs,h[:-1]): K[a%n[0],b%n[1],c%n[2]]=v
Fd=irfftn(rfftn(F)*np.conj(rfftn(K)),s=n).astype(np.float32)+np.float32(h[-1])
# self-consistency: the filter's prediction error on held-out pairs
print('prediction rms of B from h*A %.5f vs from A itself %.5f'%(np.sqrt(((irfftn(rfftn(A)*np.conj(rfftn(K)),s=n)+h[-1]-B)**2).mean()),np.sqrt(((A-B)**2).mean())))
np.save(DATA+'/ink/n2i_h.npy', w/w.sum()); Fd.tofile(DATA+'/ink/out/I3tnL.f32')
print('wrote I3tnL.f32 (linear N2I of V3 + theta + norm)')
