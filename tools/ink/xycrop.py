# xy crop panels: published | ours..., same xy slice after z registration, same physical crop; ours mapped to the published grey scale
# through the measured factor (published f32 = 0.48 x ours in 1/cm; the published u8 window -0.03..0.145 is ours -0.0625..0.302).
# A second row: 2x zoom (nearest) of the 128 x 128 patch with the strongest sheet edges in the published panel.
# usage: xycrop.py OUT.png PUBDIR z0,y0,x0 nz,ny,nx ZSLICE LABEL=FILE.f32 ...
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, numpy as np
from PIL import Image, ImageDraw
out,pd=sys.argv[1],sys.argv[2]
b0=np.array([int(t) for t in sys.argv[3].split(',')]); n=np.array([int(t) for t in sys.argv[4].split(',')]); zs=int(sys.argv[5])
vs=[a.split('=',1) for a in sys.argv[6:]]
c0=b0//128; c1=(b0+n-1)//128
P=np.zeros(tuple((c1-c0+1)*128),np.uint8)
for z in range(c0[0],c1[0]+1):
    for y in range(c0[1],c1[1]+1):
        for x in range(c0[2],c1[2]+1):
            p=f'{pd}/{z}.{y}.{x}'
            if os.path.exists(p): P[(z-c0[0])*128:(z-c0[0]+1)*128,(y-c0[1])*128:(y-c0[1]+1)*128,(x-c0[2])*128:(x-c0[2]+1)*128]=np.fromfile(p,np.uint8).reshape(128,128,128)
o=b0-c0*128; P=P[o[0]:o[0]+n[0],o[1]:o[1]+n[1],o[2]:o[2]+n[2]].astype(np.float32)
lo,hi=-0.0625,0.302
def onslice(v):
    """the published slice zs in our box: best z shift (-30..30, then 0.1 steps), linear between slices"""
    a=P[zs]; m=a>0
    def at(dz):
        k=zs+dz; i=int(np.floor(k)); f=k-i
        if i<0 or i+1>=n[0]: return None
        return v[i]*(1-f)+v[i+1]*f
    def cc(dz):
        s=at(dz); return -1 if s is None else np.corrcoef(a[m],s[m])[0,1]
    b=max((cc(d),d) for d in range(-30,31)); f=max((cc(b[1]+t),b[1]+t) for t in np.arange(-1,1.01,0.1))
    return at(f[1]),f
panels=[('published',P[zs])]; info=[]
for lab,f in vs:
    v=np.fromfile(f,np.float32).reshape(n[0],n[1],n[2])[:,::-1,:]
    s,(c,dz)=onslice(v)
    panels.append((lab,np.clip((s-lo)/(hi-lo)*255,0,255))); info.append('%s: z %+.1f, corr %.4f'%(lab,dz,c))
# the zoom patch: strongest mean gradient in the published slice
g=np.hypot(*np.gradient(P[zs])); best=None
for r in range(0,n[1]-128,16):
    for c in range(0,n[2]-128,16):
        s=g[r:r+128,c:c+128].mean()
        if (P[zs][r:r+128,c:c+128]>0).mean()>0.99 and (best is None or s>best[0]): best=(s,r,c)
_,zr,zc=best
h,w=n[1],n[2]; Z=256; gap=6; top=18
W=len(panels)*(w+gap); H=top+h+gap+top+Z
img=Image.new('L',(W,H),0); d=ImageDraw.Draw(img)
for i,(lab,a) in enumerate(panels):
    x=i*(w+gap)
    d.text((x+2,2),lab,fill=255)
    img.paste(Image.fromarray(a.astype(np.uint8)),(x,top))
    d.rectangle([x+zc,top+zr,x+zc+127,top+zr+127],outline=255)
    z=a[zr:zr+128,zc:zc+128].astype(np.uint8)
    img.paste(Image.fromarray(z).resize((Z,Z),Image.NEAREST),(x,top+h+gap+top))
d.text((2,top+h+gap+2),'2x zoom of the boxed patch (strongest sheet edges in the published slice)',fill=255)
img.save(out); print(out,img.size,'; '.join(info))
