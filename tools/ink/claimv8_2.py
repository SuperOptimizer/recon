# v8-in ink predictions on the claim-line stacks (claimstacks.py), the released recipe: 64 px tiles at stride 21 inside the coverage
# mask, fp16 autocast, Gaussian-weighted mean; one PNG per line: team image | v8-in on published | ours | ours denoised | denoised + void
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import os, json, math, numpy as np, torch, importlib.util as iu
from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS=None
sp=iu.spec_from_file_location('m',WORK+'/eval/dl/ink8um/modeling.py'); m=iu.module_from_spec(sp); sp.loader.exec_module(m)
net=m.InkDetector(**json.load(open(WORK+'/eval/dl/config.json')))
from safetensors.torch import load_file
net.load_state_dict(load_file(WORK+'/eval/dl/model.safetensors'),strict=True); net=net.cuda().eval()
def gk(L=64,ns=1.0):
    x=np.linspace(-ns,ns,L+1); cdf=0.5*(1+np.vectorize(math.erf)(x/math.sqrt(2))); k1=np.diff(cdf); k=np.outer(k1,k1); return (k/k.max()).astype(np.float32)
blend=gk()
@torch.inference_mode()
def predict(st):
    H,W,_=st.shape; cov=st.max(2)>0
    I=np.pad(cov.astype(np.int64).cumsum(0).cumsum(1),((1,0),(1,0)))
    pts=[(x,y) for y in range(0,H-63,21) for x in range(0,W-63,21) if I[y+64,x+64]-I[y,x+64]-I[y+64,x]+I[y,x]==4096]
    num=np.zeros((H,W),np.float32); cnt=np.zeros((H,W),np.float32)
    for i in range(0,len(pts),8):
        bt=np.stack([st[y:y+64,x:x+64].transpose(2,0,1) for x,y in pts[i:i+8]]).astype(np.float32)/255
        with torch.autocast(device_type='cuda'):
            pr=torch.sigmoid(net(torch.from_numpy(bt).cuda())).float()
        if pr.shape[-2:]!=(64,64): pr=torch.nn.functional.interpolate(pr,size=(64,64),mode='bilinear')
        pr=pr[:,0].cpu().numpy()
        for p,(x,y) in zip(pr,pts[i:i+8]): num[y:y+64,x:x+64]+=p*blend; cnt[y:y+64,x:x+64]+=1
    return np.where(cnt>0,num/np.maximum(cnt,1),0)
K=115.741; claim=Image.open(DATA+'/ink/dl/claim.png').convert('L')
S=DATA+'/claim/stacks'
for line,(u0,v0,v1) in (('line1',(-15,-3.25,2.72)),('line2',(-15,-6.84,-3.25))):
    rows=[]
    for tag,lab in (('published','v8-in on published'),('ours','v8-in on ours (V3 + theta + norm)'),('dn','v8-in on ours denoised'),('dv2','v8-in on ours denoised + void zeroed (material-first mask)')):
        f='%s/%s_%s_v8in.npy'%(S,line,tag)
        if os.path.exists(f): pr=np.load(f)   # resumable: versions predicted in an earlier hold
        else:
            st=np.load('%s/%s_%s.npy'%(S,line,tag)); pr=predict(st); np.save(f,pr)
        rows.append((lab,(255*(1-pr))[::-1]))   # dark = ink, reading orientation
        print(line,tag,'tiles done, mean p %.3f'%pr.mean(),flush=True)
    h,w=rows[0][1].shape
    px0=int(220+(u0+30)*K); py0=int(195+(15-v1)*K)
    rows=[('team claim image',np.array(claim.crop((px0,py0,px0+w,py0+h))).astype(np.float32))]+rows
    top=16; img=Image.new('L',(w,len(rows)*(h+top+4)),0); d=ImageDraw.Draw(img); y=0
    for l,a in rows:
        d.text((4,y+2),l,fill=255); img.paste(Image.fromarray(np.clip(a,0,255).astype(np.uint8)),(0,y+top)); y+=h+top+4
    img.save(DATA+'/render/claim/v2/%s_v8in.png'%line); print(DATA+'/render/claim/v2/%s_v8in.png'%line,img.size,flush=True)
