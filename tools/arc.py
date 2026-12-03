# tangential vs radial high-frequency power by radius, full slice Z -7000 (full8.f32, slice 4): exposure-arc blur grows with radius
# as sinc(f L(r)), L = r * 0.0252 deg; papyrus and air patches separately
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np
n=8847
v=np.memmap(DATA+'/out/full8.f32',np.float32,mode='r',shape=(8,n,n))[4]
c=(n-1)/2; P=128
fy=np.fft.fftfreq(P)[:,None]; fx=np.fft.fftfreq(P)[None,:]; fr=np.hypot(fx,fy)
win=np.outer(np.hanning(P),np.hanning(P))
bands=[(0.08,0.16),(0.16,0.28),(0.28,0.45)]
rows=[]
rng=np.random.default_rng(1)
for r in range(500,4300,300):
    acc={}
    for th in np.linspace(0,2*np.pi,48,endpoint=False):
        cy=c+r*np.sin(th); cx=c+r*np.cos(th)
        y0=int(cy-P/2); x0=int(cx-P/2)
        if y0<0 or x0<0 or y0+P>n or x0+P>n: continue
        p=np.array(v[y0:y0+P,x0:x0+P],np.float64)
        kind='papyrus' if p.mean()>0.06 else 'air' if p.mean()<0.02 else None
        if kind is None: continue
        S=np.abs(np.fft.fft2((p-p.mean())*win))**2
        rhat=np.array([np.cos(th),np.sin(th)])     # (x, y) radial direction
        cosang=np.abs(fx*rhat[0]+fy*rhat[1])/np.maximum(fr,1e-9)
        for b,(lo,hi) in enumerate(bands):
            m=(fr>=lo)&(fr<hi)
            R=S[m&(cosang>0.92)].mean(); T=S[m&(cosang<0.39)].mean()
            acc.setdefault((kind,b),[]).append(T/R)
    for (kind,b),l in sorted(acc.items()):
        rows.append((kind,r,b,np.median(l),len(l)))
L=lambda r: np.deg2rad(0.0252)*r
for kind in ('papyrus','air'):
    print(kind)
    for r in sorted(set(t[1] for t in rows if t[0]==kind)):
        line=[t for t in rows if t[0]==kind and t[1]==r]
        exp=[np.sinc(np.mean(bands[b])*L(r))**2 for b in range(3)]
        print('  r %4d (arc %.2f px): T/R power %s   (pure arc blur would give %s) n=%d'%(r,L(r),' '.join('%.3f'%t[3] for t in sorted(line,key=lambda t:t[2])),' '.join('%.3f'%e for e in exp),line[0][4]))
