# The cluster sizes pure noise makes at the material threshold: the ink box's split half-difference (A - B) / 2 is noise only, with
# the full reconstruction's level and spatial correlation; in u8 units of the claim window, plus the air level, through the same
# linear N2I + bilateral filters, thresholded at air + 4 sd; 26-connected component sizes -> max and 99.9th percentile
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, sys
from scipy import ndimage as nd
sys.argv=[sys.argv[0]]
src=open(TOOLS+'/denoise_void.py').read()
g={'__name__':'x'}; exec(src[:src.index('def block(')],g); exec(src[src.index('def bilateral('):src.index('AIR=None')],g)
h,SN=g['h'],g['SN']
n=(256,512,256)
A=np.fromfile(DATA+'/ink/out/S0.f32',np.float32).reshape(n); B=np.fromfile(DATA+'/ink/out/S1.f32',np.float32).reshape(n)
a0=50.5
N=(A-B)/2*255/(0.302+0.0625)+a0
L=nd.correlate(N,h,mode='nearest'); D=g['bilateral'](L,2*SN)
print('noise field after the filters: sd %.2f u8 (SN %.2f)'%(D.std(),SN))
SD=D.std()
for k in (3,4,6):
    lab,nl=nd.label(D>a0+k*SD,structure=np.ones((3,3,3),bool))
    s=np.bincount(lab.ravel())[1:] if nl else np.array([0])
    print('threshold air + %d sd (%.1f): %d clusters, %.4f %% of voxels; size max %d, 99.9 pct %.0f, 99 pct %.0f, mean %.1f'%(k,a0+k*SD,nl,100*(D>a0+k*SD).mean(),s.max(),np.percentile(s,99.9),np.percentile(s,99),s.mean()))
