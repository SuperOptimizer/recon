# signal-only tangential / radial power from split pairs: the cross-power Re(F_A conj F_B) of the two angular halves (independent
# noise) per 64^2 papyrus patch of the outer box, in bands, tangential (|cos| < 0.39 to the radius) and radial (> 0.92).
# usage: xpow.py LABEL A.f32 B.f32 [LABEL A B ...]   (BOXXY env: box x0,y0)
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, numpy as np
nz,ny,nx=128,512,512; x0,y0=[int(t) for t in os.environ.get("BOXXY","2808,-887").split(",")]
P=64; fy=np.fft.fftfreq(P)[:,None]; fx=np.fft.fftfreq(P)[None,:]; fr=np.hypot(fx,fy); win=np.outer(np.hanning(P),np.hanning(P))
bands=[(0.1,0.2),(0.2,0.3),(0.3,0.45)]
a=sys.argv[1:]; base=None
for i in range(0,len(a),3):
    lab=a[i]; A=np.fromfile(a[i+1],np.float32).reshape(nz,ny,nx); B=np.fromfile(a[i+2],np.float32).reshape(nz,ny,nx)
    T=np.zeros(3); R=np.zeros(3); TN=np.zeros(3); RN=np.zeros(3)
    for iz in range(8,nz-8,8):
        for py in range(0,ny,P):
            for px in range(0,nx,P):
                pa=A[iz,py:py+P,px:px+P].astype(np.float64); pb=B[iz,py:py+P,px:px+P].astype(np.float64)
                if (pa.mean()+pb.mean())/2<0.03: continue
                x=x0+px+P/2; y=y0+py+P/2; r=np.hypot(x,y); rh=np.array([x,y])/r
                FA=np.fft.fft2((pa-pa.mean())*win); FB=np.fft.fft2((pb-pb.mean())*win)
                X=np.real(FA*np.conj(FB)); Nn=np.abs(FA-FB)**2/4
                ca=np.abs(fx*rh[0]+fy*rh[1])/np.maximum(fr,1e-9)
                for b,(lo,hi) in enumerate(bands):
                    m=(fr>=lo)&(fr<hi); t=m&(ca<0.39); rr=m&(ca>0.92)
                    T[b]+=X[t].mean(); R[b]+=X[rr].mean(); TN[b]+=Nn[t].mean(); RN[b]+=Nn[rr].mean()
    if base is None: base=(T,R)
    print('%-6s signal T/R %s | signal T vs first %s, R vs first %s | noise/signal tangential %s'%(lab,' '.join('%.3f'%v for v in T/R),
          ' '.join('%.3f'%v for v in T/base[0]),' '.join('%.3f'%v for v in R/base[1]),' '.join('%.2f'%v for v in TN/np.maximum(T,1e-30))))
