# Void zeroing, material first (fixes noise specks the earlier mask kept): on the denoised volume (claim_dn.zarr),
#  material  = 26-connected components above air + 4 sd; a component is dropped as noise when it is no larger than the largest
#              cluster pure noise makes at that threshold AND its mean is below the papyrus level (air + 6 sd), so small bright real
#              fragments (inclusions) survive;
#  protected = kept material dilated by 2 voxels (6-connected steps);  void = everything else, set to 0.
# sd = 3.20 u8, measured: the ink box's split half-difference run through the same filters (noiseclusters.py); air = 50.5 u8 (the
# histogram's air peak); largest noise cluster at air + 4 sd: 37 voxels (288 clusters in 33.5 M noise voxels).
# Writes claim_dv2.zarr and claim_void2.zarr; prints the zeroed share and the face-margin checks.  usage: void2.py CHUNKLIST [workers]
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, os, json, numpy as np
from multiprocessing import Pool
from scipy import ndimage as nd
DN=DATA+'/claim/claim_dn.zarr'; sh=json.load(open(DN+'/.zarray'))['shape']
OUT={k:DATA+'/claim/claim_%s.zarr'%k for k in ('dv2','void2')}
A0,SD,NCMAX=50.5,3.20,37
TM,TP=A0+4*SD,A0+6*SD
HALO=16
def chunk(z,y,x):
    f='%s/%d/%d/%d'%(DN,z,y,x)
    return np.fromfile(f,np.uint8).reshape(128,128,128).astype(np.float32) if os.path.exists(f) else None
def block(k):
    B=np.zeros((128+2*HALO,)*3,np.float32); have=False
    for dz in (-1,0,1):
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                C=chunk(k[0]+dz,k[1]+dy,k[2]+dx)
                if C is None: continue
                if (dz,dy,dx)==(0,0,0): have=True
                def sl(d): return slice(0,HALO) if d<0 else slice(HALO,HALO+128) if d==0 else slice(HALO+128,None)
                def cs(d): return slice(128-HALO,128) if d<0 else slice(0,128) if d==0 else slice(0,HALO)
                B[sl(dz),sl(dy),sl(dx)]=C[cs(dz),cs(dy),cs(dx)]
    return B if have else None
def work(k):
    D=block(k)
    if D is None: return None
    above=D>TM
    lab,nl=nd.label(above,structure=np.ones((3,3,3),bool))
    if nl:
        size=np.bincount(lab.ravel(),minlength=nl+1); mean=np.bincount(lab.ravel(),weights=D.ravel(),minlength=nl+1)/np.maximum(size,1)
        drop=(size<=NCMAX)&(mean<TP); drop[0]=False
        kept=above&~drop[lab]
        ndrop=int(drop[1:].sum()); nbright_small=int(((size<=NCMAX)&(mean>=TP))[1:].sum())
    else:
        kept=above; ndrop=nbright_small=0
    prot=nd.binary_dilation(kept,structure=nd.generate_binary_structure(3,1),iterations=2)
    void=~prot
    c=(slice(HALO,HALO+128),)*3
    Dc=D[c]; V=void[c]&(Dc>0)   # unwritten / outside-array voxels stay as they are (0)
    near=prot[c]&~kept[c]
    pap=nd.binary_dilation(D>TP,structure=nd.generate_binary_structure(3,1),iterations=2)[c]
    out=np.clip(Dc+0.5,0,255).astype(np.uint8); out[V]=0
    for key,arr in (('dv2',out),('void2',(V*255).astype(np.uint8))):
        d='%s/%d/%d'%(OUT[key],k[0],k[1]); os.makedirs(d,exist_ok=True); arr.tofile('%s/%d'%(d,k[2]))
    return (int(V.sum()),int((Dc>0).sum()),int(near.sum()),int((V&near).sum()),int(pap.sum()),int((V&pap).sum()),ndrop,nbright_small)
if __name__=='__main__':
    ks=[tuple(map(int,l.split())) for l in open(sys.argv[1]) if l.strip()]
    for key in OUT:
        os.makedirs(OUT[key],exist_ok=True)
        json.dump({"zarr_format":2,"shape":sh,"chunks":[128,128,128],"dtype":"|u1","compressor":None,"fill_value":0,"order":"C","filters":None,
                   "dimension_separator":"/"},open(OUT[key]+'/.zarray','w'))
    print('air %.1f, noise sd %.2f u8; material above %.1f, papyrus level %.1f; noise components up to %d voxels dropped unless their mean is above papyrus'%(A0,SD,TM,TP,NCMAX),flush=True)
    with Pool(int(sys.argv[2]) if len(sys.argv)>2 else 6) as p:
        r=[x for x in p.map(work,ks,chunksize=4) if x]
    t=np.array(r).sum(0)
    print('chunks %d: void %.1f %% of written voxels; within 2 voxels of kept material: %.4f %% zeroed; within 2 voxels of papyrus (> %.1f): %.4f %% zeroed; '
          'components dropped as noise %d; small but bright components kept %d'%(len(r),100*t[0]/t[1],100*t[3]/max(t[2],1),TP,100*t[5]/max(t[4],1),t[6],t[7]))
