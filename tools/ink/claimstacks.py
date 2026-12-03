# 24-layer stacks along the First Letters mesh for v8-in (depths -12..+11 along -N, the sign that scored best on both boxes), per text
# line and version (published, ours, ours denoised, denoised + void zeroed); u8 clipped to 200 as v8-in reads them. Saves .npy (H, W, 24).
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, numpy as np
sys.argv=[sys.argv[0],DATA+'/render/claim','14702.295','0.997238']
src=open(TOOLS+'/claimrender.py').read()
exec(src[:src.index('def render(')])
OUTD=DATA+'/claim/stacks'; os.makedirs(OUTD,exist_ok=True)
def stacks(u0,u1,v0,v1,name):
    cs=np.arange(int((u0+36)*K),int((u1+36)*K)); rs=np.arange(int((v0+21)*K),int((v1+21)*K))
    cc,rr=np.meshgrid(cs,rs); gi=rr/20.0; gj=cc/20.0; i0=np.floor(gi).astype(int); j0=np.floor(gj).astype(int); ti=gi-i0; tj=gj-j0
    def it(A): return A[i0,j0]*(1-ti)*(1-tj)+A[i0+1,j0]*ti*(1-tj)+A[i0,j0+1]*(1-ti)*tj+A[i0+1,j0+1]*ti*tj
    ok=(X[i0,j0]>0)&(X[i0+1,j0]>0)&(X[i0,j0+1]>0)&(X[i0+1,j0+1]>0)
    P=np.stack([it(Zm),it(Y),it(X)],-1); du=np.gradient(P,axis=1); dv=np.gradient(P,axis=0); N=np.cross(du,dv); N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-12
    h,w=rr.shape
    for tag,V,conv in (('published',PUB,lambda q:q),('ours',OUR,to_ours),('dn',DN,to_ours),('dv',DV,to_ours)):
        st=np.zeros((h,w,24),np.uint8)
        for i,d in enumerate(range(-12,12)):
            q=(P-d*N).reshape(-1,3); a=V.sample(conv(q)).reshape(h,w); a[~ok]=0
            st[:,:,i]=np.clip(a,0,200).astype(np.uint8)
        np.save('%s/%s_%s.npy'%(OUTD,name,tag),st); print(name,tag,st.shape,flush=True)
        V.c.clear()
stacks(-15,23,-3.25,2.72,'line1')
stacks(-15,23,-6.84,-3.25,'line2')
