# M1 comparison: our 128x512x512 box (f32, 1/cm) against the published u8 volume (level 0 chunks), after registration
# usage: cmp.py VOL.f32 nz ny nx Z0 y0 x0 outprefix
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, os, sys
f,nz,ny,nx,Z0,y0,x0,outp=sys.argv[1],*map(int,sys.argv[2:8]),sys.argv[8]
r=np.fromfile(f,np.float32).reshape(nz,ny,nx)
r=r[:,::-1,:]          # our y axis points up: published rows run the other way (found at level 4)
D=DATA+'/pub/l0'; zc=[59,60,61]; yc=list(range(32,38)); xc=list(range(29,35))
P=np.zeros((128*len(zc),128*len(yc),128*len(xc)),np.uint8)
for a,z in enumerate(zc):
    for b,y in enumerate(yc):
        for c,x in enumerate(xc):
            p=f'{D}/{z}.{y}.{x}'
            if os.path.exists(p): P[a*128:(a+1)*128,b*128:(b+1)*128,c*128:(c+1)*128]=np.fromfile(p,np.uint8).reshape(128,128,128)
pz,py,px=128*zc[0],128*yc[0],128*xc[0]
# our voxel (iz, jy, ix) after the flip: Z = Z0+iz, y = y0 + (ny-1-jy), x = x0+ix; expected published index:
# s = Z + zoff, row = 4424 - y, col = 4424 + x (axis at the grid centre); search zoff, dy, dx
def corr(a,b):
    a=a-a.mean(); b=b-b.mean(); return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
# xy search on the middle slice with FFT cross-correlation over the margin
ey=4424-(y0+ny-1)-py; ex=4424+x0-px
mid=nz//2
best=None
for zoff in range(14700,14745):
    s=Z0+mid+zoff-pz
    if s<0 or s>=P.shape[0]: continue
    A=P[s].astype(np.float32); B=r[mid]
    for dy in range(-40,41,2):
        for dx in range(-40,41,2):
            yy,xx=ey+dy,ex+dx
            if yy<0 or xx<0 or yy+ny>A.shape[0] or xx+nx>A.shape[1]: continue
            c=corr(A[yy:yy+ny:4,xx:xx+nx:4],B[::4,::4])
            if best is None or c>best[0]: best=(c,zoff,dy,dx)
print('coarse',best)
c,zoff,dy,dx=best
for it in range(2):
  cand=[]
  for zo in range(zoff-3,zoff+4):
    s=Z0+mid+zo-pz
    for d1 in range(dy-2,dy+3):
        for d2 in range(dx-2,dx+3):
            A=P[s,ey+d1:ey+d1+ny,ex+d2:ex+d2+nx].astype(np.float32)
            cand.append((corr(A,r[mid]),zo,d1,d2))
  c,zoff,dy,dx=max(cand)
print('fine (corr, zoff, dy, dx):',(c,zoff,dy,dx))
s0=Z0+zoff-pz
A=P[s0:s0+nz,ey+dy:ey+dy+ny,ex+dx:ex+dx+nx].astype(np.float32)
m=A>0
print('published nonzero fraction',m.mean())
# linear map ours -> published u8 (least squares over the unmasked voxels)
a,b=np.polyfit(r[m],A[m],1)
fit=a*r+b
res=A-fit
print('volume corr %.4f  slice corr min/median/max %.4f %.4f %.4f'%(corr(A[m],r[m]),*np.percentile([corr(A[i][m[i]],r[i][m[i]]) for i in range(nz)],[0,50,100])))
print('fit u8 = %.2f * ours + %.2f  (window -0.03..0.145 per 255 would be slope %.1f)'%(a,b,255/0.175))
print('residual rms %.2f u8, published std %.2f'%(res[m].std(),A[m].std()))
# per-frequency agreement: radial spectral coherence on the middle slice
from numpy.fft import fft2
Fa=fft2(A[mid]-A[mid].mean()); Fb=fft2(fit[mid]-fit[mid].mean())
fy=np.fft.fftfreq(ny)[:,None]; fx=np.fft.fftfreq(nx)[None,:]; fr=np.sqrt(fy**2+fx**2)
for lo in [0,0.05,0.1,0.2,0.3,0.4]:
    k=(fr>=lo)&(fr<lo+0.05)
    coh=np.abs((Fa[k]*np.conj(Fb[k])).sum())/np.sqrt((np.abs(Fa[k])**2).sum()*(np.abs(Fb[k])**2).sum())
    pr=np.sqrt((np.abs(Fb[k])**2).sum()/(np.abs(Fa[k])**2).sum())
    print('  f %.2f-%.2f cyc/px: coherence %.3f, amplitude ratio ours/published %.3f'%(lo,lo+0.05,coh,pr))
def pgm(path,img,lo,hi):
    u=np.clip((img-lo)/(hi-lo)*255,0,255).astype(np.uint8)
    open(path,'wb').write(b'P5 %d %d 255\n'%(u.shape[1],u.shape[0])+u.tobytes())
pgm(outp+'_pub.pgm',A[mid],0,255); pgm(outp+'_ours.pgm',fit[mid],0,255); pgm(outp+'_diff.pgm',res[mid],-40,40)
side=np.concatenate([A[mid],fit[mid],res[mid]*255/80+128],1); pgm(outp+'_side.pgm',side,0,255)
print('wrote',outp+'_{pub,ours,diff,side}.pgm')
