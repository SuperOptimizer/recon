# register a dx=16 recon slice against the published level-4 slab: z index, dihedral orientation, xy shift
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, sys, os
D=DATA+'/pub/l4'; zc=[3,4]
V=np.zeros((128*len(zc),554,554),np.uint8)
for a,z in enumerate(zc):
    for y in range(5):
        for x in range(5):
            p=f'{D}/{z}.{y}.{x}'
            if not os.path.exists(p): continue
            c=np.fromfile(p,np.uint8).reshape(128,128,128)
            ys,xs=min(128,554-128*y),min(128,554-128*x)
            V[a*128:(a+1)*128,128*y:128*y+ys,128*x:128*x+xs]=c[:,:ys,:xs]
n=int(sys.argv[2]); r=np.fromfile(sys.argv[1],np.float32).reshape(n,n)
P=np.zeros((554,554),np.float32); P[:n,:n]=r
def dih(a,k): b=np.rot90(a,k%4); return b.T if k>=4 else b
best=[]
for k in range(8):
    Q=dih(P,k)
    for dy in range(-3,4):
        for dx in range(-3,4):
            q=np.roll(np.roll(Q,dy,0),dx,1)
            for s in range(0,V.shape[0],2):
                v=V[s].astype(np.float32); m=v>0
                if m.sum()<1000: continue
                c=np.corrcoef(v[m],q[m])[0,1]
                best.append((c,k,dy,dx,s))
best.sort(); print(best[-8:])
c,k,dy,dx,s=best[-1]
# refine z at full step around s
res=[]
Q=np.roll(np.roll(dih(P,k),dy,0),dx,1)
for s2 in range(max(0,s-4),min(V.shape[0],s+5)):
    v=V[s2].astype(np.float32); m=v>0
    res.append((np.corrcoef(v[m],Q[m])[0,1],s2, 128*zc[0]+s2, 16*(128*zc[0]+s2)))
print('z refine (corr, slab idx, level4 z, full-res z):',sorted(res)[-3:])
