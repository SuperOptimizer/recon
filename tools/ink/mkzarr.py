# u8 zarr v2 arrays (raw chunks) for ultra meshview: the claim-image ink canvas in the mesh's render frame, and our f32 boxes resampled
# onto the published grid through the published grey window.
#   mkzarr.py canvas OUT
#   mkzarr.py box F32 BOXNPY OUT LO HI      (LO, HI in 1/cm; the box's z shift onto published from the scorer's registration)
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, json, numpy as np
def write(out, a, chunk):
    os.makedirs(out, exist_ok=True)
    json.dump({"zarr_format":2,"shape":list(a.shape),"chunks":list(chunk),"dtype":"|u1","compressor":None,"fill_value":0,"order":"C",
               "filters":None,"dimension_separator":"."}, open(out+'/.zarray','w'))
    idx=[range((s+c-1)//c) for s,c in zip(a.shape,chunk)]
    import itertools
    for k in itertools.product(*idx):
        sl=tuple(slice(i*c,(i+1)*c) for i,c in zip(k,chunk))
        b=np.zeros(chunk,np.uint8); part=a[sl]; b[tuple(slice(0,s) for s in part.shape)]=part
        if b.any(): b.tofile(out+'/'+'.'.join(map(str,k)))
if sys.argv[1]=='canvas':
    from PIL import Image
    Image.MAX_IMAGE_PIXELS=None
    K=115.741
    im=np.array(Image.open(DATA+'/ink/dl/claim.png').convert('L')).astype(np.float32)
    H,W=245*20,389*20
    y,x=np.mgrid[0:H,0:W]
    u=-36+x/K; v=-21+y/K
    px=np.round(220+(u+30)*K).astype(int); py=np.round(195+(15-v)*K).astype(int)
    ok=(px>=0)&(px<im.shape[1])&(py>=0)&(py<im.shape[0])
    c=np.zeros((H,W),np.uint8); c[ok]=(255*(1-im[py[ok],px[ok]]/255)).astype(np.uint8)   # ink probability as grey
    write(sys.argv[2], c, (512,512))
else:
    f,bx,out,lo,hi=sys.argv[2],sys.argv[3],sys.argv[4],float(sys.argv[5]),float(sys.argv[6])
    b=np.load(bx); n=b[3:]
    sys.argv=['x']
    _s=open(TOOLS+'/score.py').read()
    pre=_s.split("lab=np.load")[0]; exec(pre)
    b0=b[:3]
    exec(_s[_s.index('def published'):_s.index('def auc')])
    exec(_s[_s.index('def align'):])
    P=published()
    v=np.fromfile(f,np.float32).reshape(n[0],n[1],n[2])[:,::-1,:]
    v,dz,cc=align(v,P)
    u8=np.clip((v-lo)/(hi-lo)*255+0.5,0,255).astype(np.uint8)
    write(out, u8, (64,64,64))
    print('%s: shift %.1f corr %.4f -> %s (offset %d,%d,%d)'%(f,dz,cc,out,*b0))
