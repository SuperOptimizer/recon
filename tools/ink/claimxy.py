# xy crops through the claim region: published | ours | ours denoised | ours denoised + void zeroed | void mask, same grey window,
# 1024 x 1024 around where the First Letters mesh crosses published slice s.  usage: claimxy.py OUT.png S [ZOFF ZSCALE]
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, json, numpy as np
from PIL import Image, ImageDraw
out=sys.argv[1]; s=int(sys.argv[2]); ZOFF=float(sys.argv[3]) if len(sys.argv)>3 else 14717.6; ZS=float(sys.argv[4]) if len(sys.argv)>4 else 1.0
OZ=DATA+'/claim/claim.zarr'; at=json.load(open(OZ+'/.zattrs'))['recon']; sh=json.load(open(OZ+'/.zarray'))['shape']
D=DATA+'/ink/dl/mesh/'
X,Y,Z=(np.array(Image.open(D+c+'.tif'),dtype=np.float64) for c in 'xyz')
m=(X>0)&(np.abs(Z-s)<10); cy,cx=int(np.median(Y[m])),int(np.median(X[m]))
H=1024; r0,c0=cy-H//2,cx-H//2
def pub():
    o=np.zeros((H,H),np.float32)
    for yc in range(r0//128,(r0+H-1)//128+1):
        for xc in range(c0//128,(c0+H-1)//128+1):
            f=DATA+'/pub/l0/%d.%d.%d'%(s//128,yc,xc)
            if not os.path.exists(f): continue
            C=np.fromfile(f,np.uint8).reshape(128,128,128)[s%128]
            ya,xa=max(yc*128,r0),max(xc*128,c0); yb,xb=min(yc*128+128,r0+H),min(xc*128+128,c0+H)
            o[ya-r0:yb-r0,xa-c0:xb-c0]=C[ya-yc*128:yb-yc*128,xa-xc*128:xb-xc*128]
    return o
def ours(root):
    Zf=(s-ZOFF)/ZS-at['Z0']; i0=int(np.floor(Zf)); f=Zf-i0
    rows=np.arange(r0,r0+H); cols=np.arange(c0,c0+H); iy=(4424-rows-at['y0']).astype(int); ix=(cols-4424-at['x0']).astype(int)
    out=np.zeros((H,H),np.float32)
    for k,wk in ((i0,1-f),(i0+1,f)):
        sl=np.zeros((H,H),np.float32)
        for cy_ in set(iy[(iy>=0)&(iy<sh[1])]//128):
            for cx_ in set(ix[(ix>=0)&(ix<sh[2])]//128):
                p='%s/%d/%d/%d'%(root,k//128,cy_,cx_)
                if not os.path.exists(p): continue
                C=np.fromfile(p,np.uint8).reshape(128,128,128)[k%128]
                my=(iy//128==cy_)&(iy>=0); mx=(ix//128==cx_)&(ix>=0)
                sl[np.ix_(my,mx)]=C[np.ix_(iy[my]%128,ix[mx]%128)]
        out+=wk*sl
    return out
R=DATA+'/claim/'
P=[('published',pub()),('ours',ours(OZ)),('ours denoised',ours(R+'claim_dn.zarr')),('denoised + void zeroed (new mask)',ours(R+'claim_dv2.zarr')),
   ('void mask, new (white)',ours(R+'claim_void2.zarr'))]
old=ours(R+'claim_void.zarr'); oldv=ours(R+'claim_dv.zarr'); new=P[4][1]
# the 2x zoom: the 256^2 window where the new mask removes the most specks the old one kept (old not void, new void)
diff=(new>127)&(old<128); best=None
for y in range(0,H-256,32):
    for x in range(0,H-256,32):
        v=diff[y:y+256,x:x+256].sum()
        if best is None or v>best[0]: best=(v,y,x)
_,zy,zx=best
Z=[('old mask',old),('new mask',new),('denoised + void zeroed, old',oldv),('denoised + void zeroed, new',P[3][1])]
img=Image.new('L',(len(P)*(H+6),H+18+18+512),0); d=ImageDraw.Draw(img)
for i,(l,a) in enumerate(P):
    d.text((i*(H+6)+4,2),l,fill=255); img.paste(Image.fromarray(np.clip(a,0,255).astype(np.uint8)),(i*(H+6),18))
    d.rectangle([i*(H+6)+zx,18+zy,i*(H+6)+zx+255,18+zy+255],outline=128)
for i,(l,a) in enumerate(Z):
    x0=i*(512+6); d.text((x0+4,H+20),'2x: '+l,fill=255)
    img.paste(Image.fromarray(np.clip(a[zy:zy+256,zx:zx+256],0,255).astype(np.uint8)).resize((512,512),Image.NEAREST),(x0,H+36))
img.save(out); print(out,'slice',s,'rows',r0,'cols',c0,'zoom at',zy,zx,'specks removed there',best[0])
