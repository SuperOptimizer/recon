# Renders along the First Letters mesh over the claim box, published beside ours, same grey window (ours was written through the
# published-equivalent window -0.0625..0.302 1/cm = published -0.03..0.145): per text line the team's claim image, the max over the
# ink depth band (+8..+11 along N = du x dv) and depth +10, published and ours; reading orientation (the render flipped top to bottom).
# usage: claimrender.py OUTDIR [ZOFF ZSCALE]   our Z = (s - ZOFF) / ZSCALE for published slice s
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, json, numpy as np
from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS=None
out=sys.argv[1]; ZOFF=float(sys.argv[2]) if len(sys.argv)>2 else 14705.06; ZS=float(sys.argv[3]) if len(sys.argv)>3 else 0.99758
OZ=DATA+'/claim/claim.zarr'; at=json.load(open(OZ+'/.zattrs'))['recon']; sh=json.load(open(OZ+'/.zarray'))['shape']
Z0,X0,Y0=at['Z0'],at['x0'],at['y0']
class Chunks:
    def __init__(s,get): s.get=get; s.c={}
    def sample(s,q):   # trilinear at q (N, 3) in the volume's own voxel indices; 0 outside / missing
        q0=np.floor(q).astype(np.int64); f=(q-q0).astype(np.float32); out=np.zeros(len(q),np.float32)
        for dz in (0,1):
            for dy in (0,1):
                for dx in (0,1):
                    p=q0+np.array([dz,dy,dx]); w=(f[:,0] if dz else 1-f[:,0])*(f[:,1] if dy else 1-f[:,1])*(f[:,2] if dx else 1-f[:,2])
                    k=p//128; key=(k[:,0]*4096+k[:,1])*4096+k[:,2]; o=np.argsort(key,kind='stable'); ks=key[o]
                    cut=np.flatnonzero(np.diff(ks))+1; starts=np.r_[0,cut]; ends=np.r_[cut,len(ks)]
                    for a,b in zip(starts,ends):
                        idx=o[a:b]; kk=tuple(k[idx[0]]); C=s.c.get(kk)
                        if C is None: C=s.c[kk]=s.get(kk)
                        if C is None: continue
                        r=p[idx]-np.array(kk)*128
                        out[idx]+=w[idx]*C[r[:,0],r[:,1],r[:,2]]
        return out
def pubget(k):
    f=DATA+'/pub/l0/%d.%d.%d'%k
    return np.fromfile(f,np.uint8).reshape(128,128,128).astype(np.float32) if os.path.exists(f) else None
def getter(root):
    def g(k):
        if min(k)<0: return None
        f='%s/%d/%d/%d'%(root,*k)
        return np.fromfile(f,np.uint8).reshape(128,128,128).astype(np.float32) if os.path.exists(f) else None
    return g
PUB=Chunks(pubget); OUR=Chunks(getter(OZ))
DN=Chunks(getter(DATA+'/claim/claim_dn.zarr')); DV=Chunks(getter(DATA+'/claim/claim_dv2.zarr'))
def to_ours(q):   # published (s, row, col) -> ours (iz, iy, ix)
    Z=(q[:,0]-ZOFF)/ZS
    return np.stack([Z-Z0,(4424-q[:,1])-Y0,(q[:,2]-4424)-X0],1)
D=DATA+'/ink/dl/mesh/'
X,Y,Zm=(np.array(Image.open(D+c+'.tif'),dtype=np.float64) for c in 'xyz')
K=115.741; claim=Image.open(DATA+'/ink/dl/claim.png').convert('L')
def render(u0,u1,v0,v1,name):
    cs=np.arange(int((u0+36)*K),int((u1+36)*K)); rs=np.arange(int((v0+21)*K),int((v1+21)*K))
    cc,rr=np.meshgrid(cs,rs); gi=rr/20.0; gj=cc/20.0; i0=np.floor(gi).astype(int); j0=np.floor(gj).astype(int); ti=gi-i0; tj=gj-j0
    def it(A): return A[i0,j0]*(1-ti)*(1-tj)+A[i0+1,j0]*ti*(1-tj)+A[i0,j0+1]*(1-ti)*tj+A[i0+1,j0+1]*ti*tj
    ok=(X[i0,j0]>0)&(X[i0+1,j0]>0)&(X[i0,j0+1]>0)&(X[i0+1,j0+1]>0)
    P=np.stack([it(Zm),it(Y),it(X)],-1); du=np.gradient(P,axis=1); dv=np.gradient(P,axis=0); N=np.cross(du,dv); N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-12
    h,w=rr.shape; panels=[]
    for lab,V,conv in (('published',PUB,lambda q:q),('ours (V3 + theta + norm, measured z)',OUR,to_ours),('ours denoised (linear N2I + bilateral)',DN,to_ours),
                       ('ours denoised + void zeroed (material-first mask)',DV,to_ours)):
        stack=[]
        for d in (8,9,10,11):
            q=(P+d*N).reshape(-1,3); stack.append(V.sample(conv(q)).reshape(h,w))
        mx=np.max(stack,0); d10=stack[2]
        mx[~ok]=0; d10[~ok]=0
        panels.append((lab+': max over depth +8..+11',mx)); panels.append((lab+': depth +10',d10))
    # the team's claim image over the same (u, v): png px (220 + (u + 30) K, 195 + (15 - v) K)
    px0=int(220+(u0+30)*K); py0=int(195+(15-v1)*K)
    team=np.array(claim.crop((px0,py0,px0+w,py0+h))).astype(np.float32)
    rows=[('team claim image (their ink models; reading orientation)',team)]+[(l,a[::-1]) for l,a in panels]   # render -> reading orientation
    top=16; H=len(rows)*(h+top+4); img=Image.new('L',(w,H),0); dr=ImageDraw.Draw(img); y=0
    for l,a in rows:
        dr.text((4,y+2),l,fill=255); img.paste(Image.fromarray(np.clip(a,0,255).astype(np.uint8)),(0,y+top)); y+=h+top+4
    img.save(os.path.join(out,name)); print(os.path.join(out,name),img.size,flush=True)
os.makedirs(out,exist_ok=True)
render(-15,23,-3.25,2.72,'line1.png')
render(-15,23,-6.84,-3.25,'line2.png')
