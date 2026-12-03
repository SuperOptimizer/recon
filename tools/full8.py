# full slice (dx 1) against the published level-4 slab: downsample 16x, register as reg16 found (flip y), correlation; PNG preview
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, os, zlib, struct
n=8847
r=np.fromfile(DATA+'/out/full8.f32',np.float32).reshape(8,n,n)
s=r[4]   # Z = -7000
m=(n//16)*16
d=s[:m,:m].reshape(m//16,16,m//16,16).mean((1,3))[::-1,:]
D=DATA+'/pub/l4'
V=np.zeros((554,554),np.float32)
for y in range(5):
    for x in range(5):
        p=f'{D}/3.{y}.{x}'
        if not os.path.exists(p): continue
        c=np.fromfile(p,np.uint8).reshape(128,128,128)[482-384]
        ys,xs=min(128,554-128*y),min(128,554-128*x); V[128*y:128*y+ys,128*x:128*x+xs]=c[:ys,:xs]
best=None
for dy in range(-2,3):
    for dx in range(-2,3):
        P=np.zeros((554,554),np.float32); P[:d.shape[0],:d.shape[1]]=d
        q=np.roll(np.roll(P,dy,0),dx,1); mk=V>0
        c=np.corrcoef(V[mk],q[mk])[0,1]
        if best is None or c>best[0]: best=(c,dy,dx)
print('full slice Z -7000 at 1/16 vs published level 4 slice 482: corr %.4f (shift %d %d)'%best)
def png(path,a):
    raw=b''.join(b'\x00'+a[i].tobytes() for i in range(a.shape[0]))
    def ch(t,dd): return struct.pack('>I',len(dd))+t+dd+struct.pack('>I',zlib.crc32(t+dd)&0xffffffff)
    open(path,'wb').write(b'\x89PNG\r\n\x1a\n'+ch(b'IHDR',struct.pack('>IIBBBBB',a.shape[1],a.shape[0],8,0,0,0,0))+ch(b'IDAT',zlib.compress(raw,6))+ch(b'IEND',b''))
lo,hi=np.percentile(s[::8,::8],[1,99.5])
t=s[::-1,:][::4,::4]
png(DATA+'/out/full8_z7000_q4.png',np.clip((t-lo)/(hi-lo)*255,0,255).astype(np.uint8))
c=s[::-1,:][3900:4900,3300:4300]
png(DATA+'/out/full8_z7000_crop.png',np.clip((c-lo)/(hi-lo)*255,0,255).astype(np.uint8))
print('wrote previews')
