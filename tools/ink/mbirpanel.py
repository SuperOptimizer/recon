# MBIR stage A crop (ink box, published slice of our Z -5357): published | FBP (same data as MBIR) | MBIR SIRT (CV-chosen, no TV) |
# MBIR + TV (1 sigma) | MBIR with the exposure blur model; full box xy (512 x 256), 2x zoom of the strongest-edge patch; same grey
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, os
from PIL import Image, ImageDraw
D=DATA+'/ink/out/'
def rd(f): return np.fromfile(D+f,np.float32).reshape(512,256)[::-1]
P=[('FBP (same data)',rd('mbirT_fbp.f32')),('MBIR SIRT, no TV (CV choice)',rd('mbirT_mbir.f32')),('MBIR SIRT + TV 1 sd',rd('mbirTV_mbir.f32')),('MBIR + exposure blur model',rd('mbirB_mbir.f32'))]
# published slice: our Z -5357 -> s = 14702.30 + 0.997238 Z  (claim-region fit), box rows 4424-(566+511).., cols 4424-1300..
s=int(round(14702.30+0.997238*(-5357))); r0=4424-(566+511); c0=4424-1300
pub=np.zeros((512,256),np.float32)
for yc in range(r0//128,(r0+511)//128+1):
    for xc in range(c0//128,(c0+255)//128+1):
        f=DATA+'/pub/ink/%d.%d.%d'%(s//128,yc,xc)
        if not os.path.exists(f): continue
        C=np.fromfile(f,np.uint8).reshape(128,128,128)[s%128]
        ya,xa=max(yc*128,r0),max(xc*128,c0); yb,xb=min(yc*128+128,r0+512),min(xc*128+128,c0+256)
        pub[ya-r0:yb-r0,xa-c0:xb-c0]=C[ya-yc*128:yb-yc*128,xa-xc*128:xb-xc*128]
lo,hi=-0.0625,0.302
rows=[('published (slice %d)'%s,pub)]+[(l,np.clip((a-lo)/(hi-lo)*255,0,255)) for l,a in P]
g=np.hypot(*np.gradient(pub)); best=max((g[r:r+128,c:c+128].mean(),r,c) for r in range(0,384,16) for c in range(0,128,16)); _,zr,zc=best
W=len(rows)*(256+6); img=Image.new('L',(W,18+512+6+18+256),0); d=ImageDraw.Draw(img)
for i,(l,a) in enumerate(rows):
    x=i*262; d.text((x+2,2),l[:40],fill=255); img.paste(Image.fromarray(a.astype(np.uint8)),(x,18)); d.rectangle([x+zc,18+zr,x+zc+127,18+zr+127],outline=255)
    img.paste(Image.fromarray(a[zr:zr+128,zc:zc+128].astype(np.uint8)).resize((256,256),Image.NEAREST),(x,18+512+6+18))
img.save(DATA+'/render/mbir_stageA.png'); print('ok', s)
