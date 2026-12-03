# region mesh extent and the claim image's ink map: where to put the box
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys, json
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
D=DATA+'/ink/dl/'
def tif(p): return np.array(Image.open(p), dtype=np.float32)
X,Y,Z=(tif(D+'region/'+c+'.tif') for c in 'xyz')
print('region grid', X.shape, 'valid', (X>0).mean())
v=X>0
print('x %.0f..%.0f y %.0f..%.0f z %.0f..%.0f'%(X[v].min(),X[v].max(),Y[v].min(),Y[v].max(),Z[v].min(),Z[v].max()))
im=np.array(Image.open(D+'claim.png').convert('L'))
print('claim png', im.shape, im.dtype, 'map region mean', im[195:195+4051,220:220+6945].mean())
# claim box in png px
K=115.741
def uv2png(u,v): return 220+(u+30)*K, 195+(15-v)*K
print('claim box png corners', uv2png(-15,2.72), uv2png(23,-6.84))
Image.fromarray(im[::8,::8]).save(DATA+'/ink/claim_small.png')
