# Denoised and void-zeroed versions of the claim-region chunks the renders and crops need (our frame, 128^3 u8 chunks):
#  denoised = linear Noise2Inverse filter (5^3, fitted on the ink box's even / odd angular halves, n2i_h.npy) followed by a 3^3 bilateral
#             filter whose range sigma is 2 x the noise sd left after the linear filter (split noise 0.00655 1/cm = 4.58 u8 x its noise
#             gain), nothing hand-set beyond the factor 2;
#  void     = denoised < air + 3 sd_air, air and sd_air from the denoised histogram's lowest peak (half-width below the mode),
#             opened (3^3), components < 27 voxels dropped, then kept out of a 2-voxel margin around material (> air + 4 sd);
#  zeroed   = denoised with void set to 0.
#  (the air peak's own spread is wider than the noise: Paganin halos; using it would cut papyrus, so the thresholds use the noise sd)
# Writes claim_dn.zarr, claim_dv.zarr (denoised + void zeroed), claim_void.zarr (255 = void) beside claim.zarr; prints the margin check.
# usage: denoise_void.py CHUNKLIST(z y x per line, our chunk ids) [workers]
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, json, numpy as np
from multiprocessing import Pool
from scipy import ndimage as nd
OZ=DATA+'/claim/claim.zarr'; sh=json.load(open(OZ+'/.zarray'))['shape']
OUT={k:DATA+'/claim/claim_%s.zarr'%k for k in ('dn','dv','void')}
h=np.load(DATA+'/ink/n2i_h.npy').astype(np.float32)
SN=4.58*float(np.sqrt((h**2).sum()))   # noise sd after the linear filter, u8
HALO=6
def chunk(z,y,x):
    f='%s/%d/%d/%d'%(OZ,z,y,x)
    return np.fromfile(f,np.uint8).reshape(128,128,128).astype(np.float32) if os.path.exists(f) else None
def block(k):
    B=np.zeros((128+2*HALO,)*3,np.float32); have=False
    for dz in (-1,0,1):
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                C=chunk(k[0]+dz,k[1]+dy,k[2]+dx)
                if C is None: continue
                if (dz,dy,dx)==(0,0,0): have=True
                sz=slice(0,HALO) if dz<0 else slice(HALO,HALO+128) if dz==0 else slice(HALO+128,None)
                sy=slice(0,HALO) if dy<0 else slice(HALO,HALO+128) if dy==0 else slice(HALO+128,None)
                sx=slice(0,HALO) if dx<0 else slice(HALO,HALO+128) if dx==0 else slice(HALO+128,None)
                cz=slice(128-HALO,128) if dz<0 else slice(0,128) if dz==0 else slice(0,HALO)
                cy=slice(128-HALO,128) if dy<0 else slice(0,128) if dy==0 else slice(0,HALO)
                cx=slice(128-HALO,128) if dx<0 else slice(0,128) if dx==0 else slice(0,HALO)
                B[sz,sy,sx]=C[cz,cy,cx]
    return B if have else None
def bilateral(V,sr):
    acc=np.zeros_like(V); wsum=np.zeros_like(V)
    for dz in (-1,0,1):
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                S=np.roll(V,(dz,dy,dx),(0,1,2)); ws=np.exp(-0.5*(dz*dz+dy*dy+dx*dx))
                w=ws*np.exp(-0.5*((S-V)/sr)**2); acc+=w*S; wsum+=w
    return acc/wsum
AIR=None
def work(k):
    B=block(k)
    if B is None: return None
    L=nd.correlate(B,h,mode='nearest')
    D=bilateral(L,2*SN)
    a0,sa=AIR
    void=D<a0+3*sa
    void=nd.binary_opening(void,structure=np.ones((3,3,3),bool))
    lab,nl=nd.label(void); sizes=nd.sum(void,lab,range(1,nl+1)); small=np.isin(lab,np.flatnonzero(sizes<27)+1); void&=~small
    pap=D>a0+4*sa   # protected material: anything above air + 4 noise sd (faint fibres, the ink-bearing face)
    margin=nd.binary_dilation(pap,structure=nd.generate_binary_structure(3,1),iterations=2)
    void&=~margin
    c=(slice(HALO,HALO+128),)*3
    near=margin[c]&~pap[c]          # within 2 voxels of a papyrus face, not papyrus itself
    face=nd.binary_dilation(D>a0+6*sa,structure=nd.generate_binary_structure(3,1),iterations=3)[c]   # papyrus proper (> air + 6 sd), 3 voxels
    Dc=np.clip(D[c]+0.5,0,255).astype(np.uint8); V=void[c]
    for key,arr in (('dn',Dc),('dv',np.where(V,0,Dc).astype(np.uint8)),('void',(V*255).astype(np.uint8))):
        d='%s/%d/%d'%(OUT[key],k[0],k[1]); os.makedirs(d,exist_ok=True); arr.tofile('%s/%d'%(d,k[2]))
    return (int(V.sum()),int(near.sum()),int((V&near).sum()),int(face.sum()),int((V&face).sum()),V.size)
def airpeak(ks):
    v=[]
    for k in ks[::max(1,len(ks)//40)]:
        B=block(k)
        if B is None: continue
        L=nd.correlate(B,h,mode='nearest'); D=bilateral(L,2*SN)[HALO:HALO+128,HALO:HALO+128,HALO:HALO+128]; R=B[HALO:HALO+128,HALO:HALO+128,HALO:HALO+128]
        v.append(D[::3,::3,::3][R[::3,::3,::3]>0].ravel())   # written voxels only (unwritten / outside the array read as 0)
    v=np.concatenate(v); hist,edges=np.histogram(v,bins=256,range=(0,256)); sm=np.convolve(hist,np.ones(7)/7,'same')
    # the air peak: the first local maximum of the smoothed histogram above the clipped bottom (values <= 8 are undershoot clipped
    # at 0 by the window) and below the median; its sd from the half below the peak (mirrored), the upper half being mixed with papyrus
    med=int(np.median(v)); pk=[i for i in range(9,med) if sm[i]>=sm[i-1] and sm[i]>=sm[i+1]]
    lo=pk[0] if pk else int(np.argmax(sm[9:med]))+9
    a0=lo+0.5; below=v[(v>8)&(v<a0)]; spread=np.sqrt(np.mean((below-a0)**2)) if len(below)>100 else float('nan')
    print('air peak spread (lower half, mirrored) %.2f u8: phase-retrieval halos, not noise; the thresholds use the measured noise sd'%spread)
    sa=SN   # "indistinguishable from air at the noise level": the split-measured noise, after the linear filter
    return a0,sa
if __name__=='__main__':
    ks=[tuple(map(int,l.split())) for l in open(sys.argv[1]) if l.strip()]
    for key in OUT:
        os.makedirs(OUT[key],exist_ok=True)
        json.dump({"zarr_format":2,"shape":sh,"chunks":[128,128,128],"dtype":"|u1","compressor":None,"fill_value":0,"order":"C","filters":None,
                   "dimension_separator":"/"},open(OUT[key]+'/.zarray','w'))
    if os.environ.get('AIR'): AIR=tuple(map(float,os.environ['AIR'].split(',')))   # reuse the levels of an earlier run (consistency)
    else: AIR=airpeak(ks)
    if os.environ.get('SKIPDONE'): ks=[k for k in ks if not os.path.exists('%s/%d/%d/%d'%(OUT['dv'],*k))]
    print('noise sd after the linear filter %.2f u8; air peak %.1f u8, air sd %.2f u8; void below %.1f, protected above %.1f'%(SN,AIR[0],AIR[1],AIR[0]+3*AIR[1],AIR[0]+4*AIR[1]),flush=True)
    with Pool(int(sys.argv[2]) if len(sys.argv)>2 else 8, initializer=lambda a: globals().__setitem__('AIR',a), initargs=(AIR,)) as p:
        r=[x for x in p.map(work,ks,chunksize=4) if x]
    t=np.array(r).sum(0)
    print('chunks %d: void %.1f %% of voxels; within 2 voxels of material (> air + 4 sd): %.4f %% zeroed; within 3 voxels of papyrus (> air + 6 sd): %.4f %% zeroed'%(len(r),100*t[0]/t[5],100*t[2]/max(t[1],1),100*t[4]/max(t[3],1)))
