# paired block bootstrap of AUC / AP differences between variants, from the saved v8-in probability maps (u8 PNG)
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
box=sys.argv[1]; names=sys.argv[2:]
crop={'ink':(2420,3460,140,480),'b2':(2460,4240,120,360)}[box]
r0,c0,h,w=crop; rr,cc=np.mgrid[r0:r0+h,c0:c0+w]
K=115.741; im=np.array(Image.open(DATA+'/ink/dl/claim.png').convert('L')).astype(np.float32)
u=-36+cc/K; v=-21+rr/K; ink=1-im[np.round(195+(15-v)*K).astype(int),np.round(220+(u+30)*K).astype(int)]/255
lab=np.where(ink>0.5,1,np.where(ink<0.15,0,-1))
P={n:np.array(Image.open(f'{DATA}/render/v8in_{box}_{n}.png')).astype(np.float32)/255 for n in names}
def auc_ap(p,l):
    p=p[l>=0]; l=l[l>=0]; o=np.argsort(-p,kind='stable'); l=l[o]; tp=np.cumsum(l); fp=np.cumsum(1-l)
    return np.trapezoid(tp/l.sum(),fp/(len(l)-l.sum())), (tp/np.arange(1,len(l)+1))[l==1].mean()
T=32; blocks=[(i,j) for i in range(h//T) for j in range(w//T)]; rng=np.random.default_rng(1)
ref=names[0]; est={n:auc_ap(P[n],lab) for n in names}; diffs={n:[] for n in names[1:]}
for _ in range(400):
    s=[blocks[k] for k in rng.integers(0,len(blocks),len(blocks))]
    l=np.concatenate([lab[i*T:(i+1)*T,j*T:(j+1)*T].ravel() for i,j in s])
    if not ((l==1).any() and (l==0).any()): continue
    a0=auc_ap(np.concatenate([P[ref][i*T:(i+1)*T,j*T:(j+1)*T].ravel() for i,j in s]),l)
    for n in names[1:]:
        a=auc_ap(np.concatenate([P[n][i*T:(i+1)*T,j*T:(j+1)*T].ravel() for i,j in s]),l); diffs[n].append((a[0]-a0[0],a[1]-a0[1]))
for n in names[1:]:
    d=np.array(diffs[n]); m=np.array(est[n])-np.array(est[ref])
    print('%s %-6s minus %s: AUC %+.4f (95%% %+.4f..%+.4f), AP %+.4f (95%% %+.4f..%+.4f)'%(box,n,ref,m[0],*np.percentile(d[:,0],[2.5,97.5]),m[1],*np.percentile(d[:,1],[2.5,97.5])))
