# outer-winding box (r 3150..3770 px): tangential vs radial high-frequency power per 64^2 patch, paired across variants (same structure,
# so a change in T/R between variants is the reconstruction's, not the papyrus'). Box: Z0 -7064, x0 -3600, y0 600, 512 x 512, dx 1.
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, numpy as np
fs=sys.argv[1:]
import os as _o
nz,ny,nx=128,512,512; x0,y0=[int(t) for t in _o.environ.get("BOXXY","-3600,600").split(",")]
P=64; fy=np.fft.fftfreq(P)[:,None]; fx=np.fft.fftfreq(P)[None,:]; fr=np.hypot(fx,fy); win=np.outer(np.hanning(P),np.hanning(P))
bands=[(0.1,0.2),(0.2,0.3),(0.3,0.45)]
res={}
for f in fs:
    v=np.fromfile(f,np.float32).reshape(nz,ny,nx)
    T=np.zeros(3); R=np.zeros(3); tot=0
    for iz in range(8,nz-8,8):
        for py in range(0,ny,P):
            for px in range(0,nx,P):
                p=v[iz,py:py+P,px:px+P].astype(np.float64)
                if p.mean()<0.03: continue            # air
                x=x0+px+P/2; y=y0+py+P/2; r=np.hypot(x,y); rh=np.array([x,y])/r
                S=np.abs(np.fft.fft2((p-p.mean())*win))**2
                ca=np.abs(fx*rh[0]+fy*rh[1])/np.maximum(fr,1e-9)
                for b,(lo,hi) in enumerate(bands):
                    m=(fr>=lo)&(fr<hi); T[b]+=S[m&(ca<0.39)].mean(); R[b]+=S[m&(ca>0.92)].mean()
                tot+=1
    res[os.path.basename(f)[:-4]]=(T,R,tot)
base=None
for k,(T,R,t) in res.items():
    if base is None: base=(T,R)
    print('%-5s patches %d | T/R %s | T vs first %s | R vs first %s'%(k,t,' '.join('%.3f'%x for x in T/R),' '.join('%.3f'%x for x in T/base[0]),' '.join('%.3f'%x for x in R/base[1])))
