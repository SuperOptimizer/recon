# near-axis crop (512^2 around the axis, middle slice): ours | ours destriped | difference x5 (ring pattern removed), same window
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np
from PIL import Image, ImageDraw
a=np.fromfile(DATA+'/ink/out/N0.f32',np.float32).reshape(8,1024,1024)[4,256:768,256:768][::-1]
b=np.fromfile(DATA+'/ink/out/N1.f32',np.float32).reshape(8,1024,1024)[4,256:768,256:768][::-1]
lo,hi=-0.0625,0.302
def g(x): return np.clip((x-lo)/(hi-lo)*255,0,255).astype(np.uint8)
d=np.clip(128+(a-b)*5/(hi-lo)*255,0,255).astype(np.uint8)
img=Image.new('L',(3*518,530),0); dr=ImageDraw.Draw(img)
for i,(l,x) in enumerate((('ours',g(a)),('ours destriped',g(b)),('difference x5 (the removed rings)',d))):
    dr.text((i*518+4,2),l,fill=255); img.paste(Image.fromarray(x),(i*518,18))
img.save(DATA+'/render/rings_axis.png'); print('ok')
