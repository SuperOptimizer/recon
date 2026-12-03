# published level-4 slice 482 (Z about -7000): 512-px (32 level-4 px) windows with r > 3000 px that are fully inside the mask
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, os
D=DATA+'/pub/l4'; V=np.zeros((554,554),np.uint8)
for y in range(5):
    for x in range(5):
        p=f'{D}/3.{y}.{x}'
        if os.path.exists(p):
            c=np.fromfile(p,np.uint8).reshape(128,128,128)[482-384]; ys,xs=min(128,554-128*y),min(128,554-128*x); V[128*y:128*y+ys,128*x:128*x+xs]=c[:ys,:xs]
best=[]
for r0 in range(0,554-32,4):
    for c0 in range(0,554-32,4):
        w=V[r0:r0+32,c0:c0+32]
        if (w>0).mean()<0.98: continue
        cy=(r0+16)*16; cx=(c0+16)*16; R=np.hypot(cx-4424,cy-4424)
        if R>3000: best.append((R,w.std(),r0*16,c0*16))
best.sort(); print(len(best)); print(best[-8:])
