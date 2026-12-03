# best integer shift (dz, dy, dx) of the published box against ours (V1), middle slices
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, numpy as np
sys.argv=['x']; exec(open(TOOLS+'/score.py').read().split("score('published'")[0])
D=DATA+'/pub/ink'
import os
c0=b0//128; c1=(b0+n-1)//128
P=np.zeros(tuple((c1-c0+1)*128),np.uint8)
for zz in range(c0[0],c1[0]+1):
    for yy in range(c0[1],c1[1]+1):
        for xx in range(c0[2],c1[2]+1):
            p=f'{D}/{zz}.{yy}.{xx}'
            if os.path.exists(p): P[(zz-c0[0])*128:(zz-c0[0]+1)*128,(yy-c0[1])*128:(yy-c0[1]+1)*128,(xx-c0[2])*128:(xx-c0[2]+1)*128]=np.fromfile(p,np.uint8).reshape(128,128,128)
o=b0-c0*128
v=np.fromfile(DATA+'/ink/out/V1.f32',np.float32).reshape(n[0],n[1],n[2])[:,::-1,:]
S=v[96:160,32:480,32:224]
best=[]
for dz in range(-12,13):
    for dy in range(-3,4):
        for dx in range(-3,4):
            A=P[o[0]+96+dz:o[0]+160+dz,o[1]+32+dy:o[1]+480+dy,o[2]+32+dx:o[2]+224+dx].astype(np.float32)
            best.append((np.corrcoef(A[::2,::2,::2].ravel(),S[::2,::2,::2].ravel())[0,1],dz,dy,dx))
best.sort(); print(best[-5:])
