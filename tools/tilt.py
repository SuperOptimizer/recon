# rotation axis column per detector row band from the stitched 0 / 180 deg frames (S0, S1 from the predecessor's stitch.py):
# a slope = the axis tilted in the detector plane
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np
R=WORK+'/f32/'
S0=np.load(R+'S0.npy'); S1=np.load(R+'S1.npy')
H,Ws=S0.shape
def hp(a):
    k=np.ones(31)/31
    return a-np.apply_along_axis(lambda r: np.convolve(r,k,'same'),1,a)
A=hp(S0); B=hp(S1)
res=[]
for r0 in range(50,H-150,100):
    a=A[r0:r0+100]; b=B[r0:r0+100]
    best=[]
    for c2 in np.arange(2*4418,2*4430):
        x=np.arange(max(0,c2-Ws+1),min(Ws,c2+1)); x=x[(x>2300)]
        best.append((np.corrcoef(a[:,x].ravel(),b[:,c2-x].ravel())[0,1],c2/2))
    # parabola through the top and its neighbours on the 0.5-px grid (best is in c2 order)
    cs=np.array([t[1] for t in best]); vs=np.array([t[0] for t in best]); i=int(np.argmax(vs))
    ax=cs[i]
    if 0<i<len(vs)-1:
        d=0.5*(vs[i-1]-vs[i+1])/(vs[i-1]-2*vs[i]+vs[i+1]); ax=cs[i]+d*0.5
    res.append((r0+50,ax,vs.max()))
    print('rows %4d: axis %.3f (corr %.3f)'%(r0+50,ax,vs.max()))
r=np.array(res); p=np.polyfit(r[:,0],r[:,1],1)
print('axis = %.3f + %.2e x row: over 1200 rows %.3f px, tilt %.4f deg'%(p[1],p[0],p[0]*1200,np.degrees(np.arctan(p[0]))))
