# Ink-model score (evaluation only): the organisers' v8-in (HF YoussefMoNader/ink-8um-v8in @ d89166b4, model.safetensors sha256
# 3b94548d...) run on 24 layers rendered along the First Letters mesh from each volume, scored against the team's ink image.
# usage: inkscore.py BOX(ink|b2) NAME=FILE.f32 ...   (NAME=published uses the published chunks)
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, math, json, numpy as np, torch
sys.path.insert(0, WORK+'/eval/dl')
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
import importlib.util as _iu
_sp=_iu.spec_from_file_location('ink8um_modeling',WORK+'/eval/dl/ink8um/modeling.py'); _m=_iu.module_from_spec(_sp); _sp.loader.exec_module(_m)
InkDetector=_m.InkDetector   # the package's __init__ pulls in cv2 for file reading, which the desk lacks
from safetensors.torch import load_file
box=sys.argv[1]; items=[a.split('=',1) for a in sys.argv[2:]]
S='' if box=='ink' else '_b2'
b=np.load(DATA+'/ink/box'+S+'.npy'); b0=b[:3]; n=b[3:]
pd=DATA+'/pub/ink'
crop={'ink':(2420,3460,140,480),'b2':(2460,4240,120,360)}[box]
# --- the mesh points (canvas px = render px, 1 voxel) and normals over the crop
D=DATA+'/ink/dl/mesh/'
X,Y,Z=(np.array(Image.open(D+c+'.tif'),dtype=np.float64) for c in 'xyz')
r0,c0,h,w=crop
rr,cc=np.mgrid[r0:r0+h,c0:c0+w]; gi=rr/20.0; gj=cc/20.0
i0=np.floor(gi).astype(int); j0=np.floor(gj).astype(int); ti=gi-i0; tj=gj-j0
def interp(A): return A[i0,j0]*(1-ti)*(1-tj)+A[i0+1,j0]*ti*(1-tj)+A[i0,j0+1]*(1-ti)*tj+A[i0+1,j0+1]*ti*tj
P=np.stack([interp(Z),interp(Y),interp(X)],-1)
du=np.gradient(P,axis=1); dv=np.gradient(P,axis=0); N=np.cross(du,dv); N/=np.linalg.norm(N,axis=-1,keepdims=True)
# --- labels: the team's ink image at these canvas px
K=115.741; im=np.array(Image.open(DATA+'/ink/dl/claim.png').convert('L')).astype(np.float32)
u=-36+cc/K; v=-21+rr/K; px=np.round(220+(u+30)*K).astype(int); py=np.round(195+(15-v)*K).astype(int)
ink=1-im[py,px]/255
lab=np.where(ink>0.5,1,np.where(ink<0.15,0,-1))
# --- volumes on the published grid
_s=open(TOOLS+'/score.py').read()
os.environ['INKBOX']='' if box=='ink' else 'b2'
g={}; exec(_s.split("score('published'")[0], g); exec(_s[_s.index('def align'):], g)
Pv=g['published']()
lo,hi=-0.0625,0.302
def tri(V,q):   # trilinear, q (..., 3) box-local zyx
    q0=np.floor(q).astype(int); f=q-q0
    out=np.zeros(q.shape[:-1])
    for dz in (0,1):
        for dy in (0,1):
            for dx in (0,1):
                i=np.clip(q0[...,0]+dz,0,n[0]-1); j=np.clip(q0[...,1]+dy,0,n[1]-1); k=np.clip(q0[...,2]+dx,0,n[2]-1)
                wgt=(f[...,0] if dz else 1-f[...,0])*(f[...,1] if dy else 1-f[...,1])*(f[...,2] if dx else 1-f[...,2])
                out+=wgt*V[i,j,k]
    return out
def layers(Vu8, sign):
    st=np.stack([tri(Vu8,P-b0+sign*d*N[...]) for d in range(-12,12)],2)   # depth -12..+11 along +-N
    return np.clip(st,0,200).astype(np.uint8)
# --- the model
dev=os.environ.get('INK_DEV','cuda')   # INK_DEV=cpu: no GPU
cfg=json.load(open(WORK+'/eval/dl/config.json'))
model=InkDetector(**{k:cfg[k] for k in ('encoder_depth','in_depth','input_upsample_depth','input_upsample_hw','clip_max','tile_size','stride','reverse_layers') if k in cfg}) if False else None
try:
    model=InkDetector(**cfg)
except TypeError:
    model=InkDetector()
model.load_state_dict(load_file(WORK+'/eval/dl/model.safetensors'),strict=True); model=model.to(dev).eval()
def gk(L=64,ns=1.0):
    x=np.linspace(-ns,ns,L+1); cdf=0.5*(1+np.vectorize(math.erf)(x/math.sqrt(2))); k1=np.diff(cdf); k=np.outer(k1,k1); return (k/k.max()).astype(np.float32)
blend=gk()
@torch.inference_mode()
def predict(st):
    H,W,_=st.shape; num=np.zeros((H,W),np.float32); cnt=np.zeros((H,W),np.float32)
    pts=[(x,y) for y in list(range(0,H-63,21))+[H-64] for x in list(range(0,W-63,21))+[W-64]]
    for i in range(0,len(pts),16):
        bt=np.stack([st[y:y+64,x:x+64].transpose(2,0,1) for x,y in pts[i:i+16]]).astype(np.float32)/255
        with torch.autocast(device_type=dev.split(':')[0],enabled=dev!='cpu'):
            pr=torch.sigmoid(model(torch.from_numpy(bt).to(dev))).float()
        if pr.shape[-2:]!=(64,64): pr=torch.nn.functional.interpolate(pr,size=(64,64),mode='bilinear')
        pr=pr[:,0].cpu().numpy()
        for p,(x,y) in zip(pr,pts[i:i+16]): num[y:y+64,x:x+64]+=p*blend; cnt[y:y+64,x:x+64]+=1
    return num/np.maximum(cnt,1)
def auc_ap(p,l):
    p=p[l>=0]; l=l[l>=0]; o=np.argsort(-p,kind='stable'); l=l[o]
    tp=np.cumsum(l); fp=np.cumsum(1-l); npos=l.sum(); nneg=len(l)-npos
    auc=np.trapezoid(tp/npos,fp/nneg); ap=(tp/np.arange(1,len(l)+1))[l==1].mean()
    return auc,ap
rng=np.random.default_rng(0)
def boot(p,l,B=300,T=32):   # block bootstrap over 32 x 32 px blocks of the crop
    hb,wb=h//T,w//T; blocks=[(i,j) for i in range(hb) for j in range(wb)]; out=[]
    for _ in range(B):
        s=[blocks[k] for k in rng.integers(0,len(blocks),len(blocks))]
        pp=np.concatenate([p[i*T:(i+1)*T,j*T:(j+1)*T].ravel() for i,j in s]); ll=np.concatenate([l[i*T:(i+1)*T,j*T:(j+1)*T].ravel() for i,j in s])
        if (ll==1).any() and (ll==0).any(): out.append(auc_ap(pp,ll))
    return np.array(out).std(0)
res={}
for name,f in items:
    if name=='published': Vu8=Pv
    else:
        V=np.fromfile(f,np.float32).reshape(n[0],n[1],n[2])[:,::-1,:]; V,dz,c=g['align'](V,Pv)
        Vu8=np.clip((V-lo)/(hi-lo)*255,0,255)
    best=None
    for sign in (1,-1):
        pr=predict(layers(Vu8,sign)); a,ap=auc_ap(pr,lab)
        if best is None or a>best[0]: best=(a,ap,sign,pr)
    a,ap,sign,pr=best; sa,sap=boot(pr,lab)
    res[name]=(a,ap,sa,sap,sign)
    Image.fromarray((pr*255).astype(np.uint8)).save(f'{DATA}/render/v8in_{box}_{name}.png')
    print('%-8s %s: AUC %.3f +- %.3f, AP %.3f +- %.3f (normal sign %+d; ink px %d, papyrus px %d)'%(box,name,a,sa,ap,sap,sign,(lab==1).sum(),(lab==0).sum()),flush=True)
