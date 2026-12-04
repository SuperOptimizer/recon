# Self-supervised tangential sharpening (the "blurry direction" fix), outer box (r ~3130 px), with the radial direction as teacher.
# Model: the reconstruction is sharp radially and blurred tangentially (the rotation during each exposure, after the 3-tap theta
# filter). Learn h, a symmetric 1-D filter of 2J+1 taps applied along a direction u (as a 2-D frequency response
# H(k) = h0 + 2 sum_j h_j cos(2 pi j k.u)), such that h along the RADIAL direction undoes the measured tangential blur applied
# along the RADIAL direction: minimise || h_r * K_r * A - B ||^2 over the slices of the outer box, A and B the even / odd angular
# halves (independent noise: the fit is regularised by the data's own noise, Noise2Noise style). K is the residual blur model:
# a box of w = 0.909 angular bins at this radius, times the 3-tap theta gain, as a function of the tangential frequency.
# Then: sharpened = h applied along the TANGENTIAL direction. Checks: (1) h_t * A against B (the other half, never seen in this
# direction): high-frequency tangential cross-power (signal) and error; (2) the residual h_t * A - B against the noise.
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, os, sys
n=(128,512,512); x0,y0=2808,-887
D=DATA+'/ink/out/'
A=np.fromfile(D+'PS0t.f32',np.float32).reshape(n); B=np.fromfile(D+'PS1t.f32',np.float32).reshape(n); V=np.fromfile(D+'P3tn.f32',np.float32).reshape(n)
cx,cy=x0+255.5,y0+255.5; r=np.hypot(cx,cy); rh=np.array([cx,cy])/r; th=np.array([-rh[1],rh[0]])   # (x, y) unit vectors
fy=np.fft.fftfreq(n[1])[:,None]; fx=np.fft.fftfreq(n[2])[None,:]
kr=fx*rh[0]+fy*rh[1]; kt=fx*th[0]+fy*th[1]          # cycles per px along radial / tangential (y index runs with y here)
dth=2*np.pi/13000; w=0.909; a=w*w/24
def resid(k):   # residual tangential MTF at frequency k (cyc/px) at radius r: box of w bins times the 3-tap gain
    nu=k*r*dth; return np.sinc(w*nu)*(1+2*a*(1-np.cos(2*np.pi*nu)))
J=6
def basis(k): return np.stack([np.ones_like(k)]+[2*np.cos(2*np.pi*j*k) for j in range(1,J+1)],0)
Kr=resid(kr); Br=basis(kr)
# normal equations over slices: sum_k Re[(B_j K FA)^* FB] ...
M=np.zeros((J+1,J+1)); b=np.zeros(J+1)
for z in range(8,n[0]-8,4):
    FA=np.fft.fft2(A[z]-A[z].mean()); FB=np.fft.fft2(B[z]-B[z].mean())
    X=Br*(Kr*FA)[None]          # (J+1, ny, nx) complex
    M+=np.real(np.einsum('iyx,jyx->ij',X,np.conj(X))); b+=np.real(np.einsum('iyx,yx->i',X,np.conj(FB)))
h=np.linalg.solve(M,b)
print('radius %.0f px; taps h0..h%d: %s'%(r,J,' '.join('%+.4f'%v for v in h)))
def H(k): return np.tensordot(h,basis(k),1)
for f in (0.1,0.2,0.25,0.3,0.33,0.4):
    print('  gain at %.2f cyc/px: learned %.3f, 1 / residual blur %.3f'%(f,H(np.array(f)),1/resid(np.array(f))))
Ht=H(kt)
# checks on the split halves: band powers, tangential (|cos| to t < ...) via the direction of k
fr=np.hypot(fx,fy); cosr=np.abs(kr)/np.maximum(fr,1e-9)
bands=[(0.1,0.2),(0.2,0.3),(0.3,0.45)]
S=np.zeros((2,3)); NZ=np.zeros((2,3)); E=np.zeros((2,3))
for z in range(8,n[0]-8,4):
    FA=np.fft.fft2(A[z]-A[z].mean()); FB=np.fft.fft2(B[z]-B[z].mean())
    for i,G in enumerate((np.ones_like(Ht),Ht)):
        GA=G*FA
        for bi,(lo,hi) in enumerate(bands):
            m=(fr>=lo)&(fr<hi)&(cosr<0.39)      # tangential frequencies
            S[i,bi]+=np.real(GA[m]*np.conj(FB[m])).mean(); NZ[i,bi]+=(np.abs(GA[m])**2).mean(); E[i,bi]+=(np.abs(GA[m]-FB[m])**2).mean()
for bi,(lo,hi) in enumerate(bands):
    print('tangential %.2f-%.2f cyc/px: signal (cross-power with the other half) x%.3f, power x%.3f, error vs other half x%.3f'%(lo,hi,S[1,bi]/S[0,bi],NZ[1,bi]/NZ[0,bi],E[1,bi]/E[0,bi]))
# apply to the full volume along the tangential direction, save
out=np.empty_like(V)
for z in range(n[0]): out[z]=np.real(np.fft.ifft2(np.fft.fft2(V[z])*Ht)).astype(np.float32)
out.tofile(D+'P3tnS.f32'); np.save(DATA+'/ink/sharpen_h.npy',h); print('wrote P3tnS.f32')
