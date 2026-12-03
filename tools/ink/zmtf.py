# high-frequency power along z against along y and x (whole box): z blur (helix misregistration) lowers the z share
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, numpy as np
fs=sys.argv[1:]; sys.argv=['x']
exec(open(TOOLS+'/score.py').read().split("score('published'")[0])
def axpow(v,ax,lo,hi):
    w=v[32:224,64:448,32:224].astype(np.float64); w=w-w.mean(axis=ax,keepdims=True)
    F=np.abs(np.fft.rfft(w*np.hanning(w.shape[ax]).reshape([-1 if i==ax else 1 for i in range(3)]),axis=ax))**2
    f=np.fft.rfftfreq(w.shape[ax]); m=(f>=lo)&(f<hi)
    return F.take(np.where(m)[0],axis=ax).mean()
P=published()
for name,v in [('published',P)]+[(os.path.basename(f)[:-4],np.fromfile(f,np.float32).reshape(n[0],n[1],n[2])[:,::-1,:]) for f in fs]:
    out=[]
    for lo,hi in [(0.1,0.2),(0.2,0.3),(0.3,0.45)]:
        z=axpow(v,0,lo,hi); y=axpow(v,1,lo,hi); x=axpow(v,2,lo,hi)
        out.append('%.2f-%.2f: z/y %.3f z/x %.3f'%(lo,hi,z/y,z/x))
    print('%-10s'%name,' | '.join(out))
