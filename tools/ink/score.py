# ink visibility per volume on the ink box: per depth d along the surface normal, contrast-to-noise (ink mean - papyrus mean) /
# papyrus sd, and AUC (ink vs papyrus voxels); plus the published volume. Volumes: recon f32 boxes (our y flipped to published rows).
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, os, sys
_T=os.environ.get('INKBOX','')   # '' : the first box; 'b2': the second
_S=('_'+_T) if _T else ''
lab=np.load(DATA+'/ink/lab'+_S+'.npy'); dep=np.load(DATA+'/ink/dep'+_S+'.npy')
b=np.load(DATA+'/ink/box'+_S+'.npy'); b0=b[:3]; n=b[3:]
def published():
    D=DATA+'/pub/ink'; c0=b0//128; c1=(b0+n-1)//128
    P=np.zeros(tuple((c1-c0+1)*128),np.uint8)
    for z in range(c0[0],c1[0]+1):
        for y in range(c0[1],c1[1]+1):
            for x in range(c0[2],c1[2]+1):
                p=f'{D}/{z}.{y}.{x}'
                if os.path.exists(p): P[(z-c0[0])*128:(z-c0[0]+1)*128,(y-c0[1])*128:(y-c0[1]+1)*128,(x-c0[2])*128:(x-c0[2]+1)*128]=np.fromfile(p,np.uint8).reshape(128,128,128)
    o=b0-c0*128
    return P[o[0]:o[0]+n[0],o[1]:o[1]+n[1],o[2]:o[2]+n[2]].astype(np.float32)
def auc(a,c):
    x=np.concatenate([a,c]); r=np.empty(len(x)); r[np.argsort(x,kind='stable')]=np.arange(1,len(x)+1)
    return (r[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(c))
def score(name,v):
    out=[]
    for d in range(-6,13):
        ik=v[(lab==2)&(dep==d)]; pp=v[(lab==1)&(dep==d)]
        out.append((d,(ik.mean()-pp.mean())/pp.std(),auc(ik[::7],pp[::7])))
    best=max(out,key=lambda t:abs(t[1]))
    m=(lab>0)&(np.abs(dep)<=2); ik=v[m&(lab==2)]; pp=v[m&(lab==1)]
    print('%-10s CNR(|d|<=2) %+.3f AUC %.3f | best depth %+d: CNR %+.3f AUC %.3f | per depth CNR %s'%(name,(ik.mean()-pp.mean())/pp.std(),auc(ik[::5],pp[::5]),
          best[0],best[1],best[2],' '.join('%+.2f'%t[1] for t in out)))
score('published',published())
for f in sys.argv[1:]:
    v=np.fromfile(f,np.float32).reshape(n[0],n[1],n[2])[:,::-1,:]
    score(os.path.basename(f).replace('.f32',''),v)

def sharp(name,v):
    """the sheet's mean profile along the surface normal (all labelled samples): the 10-90 % rise width of its front face, in voxels,
    and the depth-profile contrast (peak - floor) / floor-region sd"""
    pr=np.array([v[(lab>0)&(dep==d)].mean() for d in range(-6,13)]); ds=np.arange(-6,13)
    i=int(np.argmax(pr)); j=int(np.argmin(pr[:i+1])); lo=pr[j]; hi=pr[i]
    def cross(f):   # first crossing after the floor's minimum
        t=lo+f*(hi-lo); k=j+np.where(pr[j:i+1]>=t)[0][0]
        return ds[k-1]+(t-pr[k-1])/(pr[k]-pr[k-1]) if k>0 else ds[0]
    w=cross(0.9)-cross(0.1)
    print('%-10s sheet front face 10-90 %% rise %.2f voxels (peak at d %+d)'%(name,w,ds[i]))

def align(v,P):
    """our box against the published one: the z shift (-30..30, refined to 0.1 slice by linear interpolation between slices) with the
    best correlation (the published z axis uses the nominal pixel size, so the offset drifts with Z); returns v resampled onto the
    published grid, the shift and the correlation"""
    def sh(dz):   # w[k] = v[k + dz], linear between slices, zeros outside
        k=np.arange(n[0])+dz; i0=np.floor(k).astype(int); f=(k-i0).astype(np.float32)
        ok=(i0>=0)&(i0+1<n[0]); w=np.zeros_like(v)
        w[ok]=v[i0[ok]]*(1-f[ok,None,None])+v[i0[ok]+1]*f[ok,None,None]
        return w
    def cc(dz):
        k0=96+int(np.floor(dz)); f=dz-np.floor(dz)
        b=v[k0:k0+64,32:480:2,32:224:2]*(1-f)+v[k0+1:k0+65,32:480:2,32:224:2]*f
        a=P[96:160,32:480:2,32:224:2]
        return np.corrcoef(a.ravel(),b.ravel())[0,1]
    best=max((cc(dz),dz) for dz in range(-30,31))
    fine=max((cc(best[1]+t),best[1]+t) for t in np.arange(-1,1.01,0.1))
    return sh(fine[1]),fine[1],fine[0]
