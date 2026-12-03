# z mapping between the published volume and the claim-region reconstruction: for published slices s, the fractional our-Z with the
# best correlation over a 256 x 256 patch that both hold (published chunks along the mesh); a line s = a + b Z fitted through them
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, json, numpy as np
OZ=DATA+'/claim/claim.zarr'; at=json.load(open(OZ+'/.zattrs'))['recon']; Z0,X0,Y0=at['Z0'],at['x0'],at['y0']
def ourslice(k, iy, ix):   # our slice k at rows iy, cols ix (both contiguous ascending or descending), from 128^3 chunks
    out=np.zeros((len(iy),len(ix)),np.float32)
    for cy in set(iy//128):
        for cx in set(ix//128):
            C=chunk('%s/%d/%d/%d'%(OZ,k//128,cy,cx))
            if C is None: return None
            my=iy//128==cy; mx=ix//128==cx
            out[np.ix_(my,mx)]=C[k%128][np.ix_(iy[my]%128,ix[mx]%128)]
    return out
def chunk(path):
    return np.fromfile(path,np.uint8).reshape(128,128,128).astype(np.float32) if os.path.exists(path) else None
pts=[]
for s in [int(t) for t in sys.argv[1:]]:
    # find a published (y, x) chunk pair at this z that exists, and is inside our box
    zc=s//128; best=None
    for f in sorted(os.listdir(DATA+'/pub/l0')):
        p=f.split('.')
        if len(p)!=3 or int(p[0])!=zc: continue
        yc,xc=int(p[1]),int(p[2]); A=chunk(DATA+'/pub/l0/'+f)[s-zc*128]
        if (A>0).mean()<0.99: continue
        # our voxels for rows yc*128.., cols xc*128..: iy = 4424 - row - Y0, ix = col - 4424 - X0
        rows=np.arange(yc*128,yc*128+128); cols=np.arange(xc*128,xc*128+128); iy=4424-rows-Y0; ix=cols-4424-X0
        if iy.min()<0 or ix.min()<0 or iy.max()>=2134 or ix.max()>=2702: continue
        cands=[]
        for Zf in np.arange(s-14725,s-14700,0.25):
            iz=Zf-Z0; i0=int(np.floor(iz)); fr=iz-i0
            sl=[ourslice(k,iy,ix) for k in (i0,i0+1)]
            if sl[0] is None or sl[1] is None: continue
            B=sl[0]*(1-fr)+sl[1]*fr
            cands.append((np.corrcoef(A.ravel(),B.ravel())[0,1],Zf))
        if cands: best=max(cands); break
    if best: pts.append((s,best[1],best[0])); print('published slice %d <-> our Z %.2f (s - Z %.2f), corr %.3f'%(s,best[1],s-best[1],best[0]),flush=True)
if len(pts)>=2:
    p=np.array(pts); b,a=np.polyfit(p[:,1],p[:,0],1); print('fit: s = %.3f + %.6f Z  -> claimrender ZOFF %.2f ZSCALE %.6f'%(a,b,a,b))
