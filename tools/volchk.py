# the zarr's box (u8, 16 slices at Z -7016) against roi --bp 2 (f32, m2_hbp32 slices 0..15) through the recorded window
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np
u=np.fromfile(DATA+'/out/vol16_box.u8',np.uint8).reshape(16,512,512).astype(np.float32)
f=np.fromfile(DATA+'/out/m2_hbp32.f32',np.float32).reshape(32,512,512)[:16]
lo,hi=-0.041566,0.23765
e=np.clip((f-lo)/(hi-lo)*255+0.5,0,255).astype(np.uint8).astype(np.float32)
d=np.abs(u-e); print('u8 vs windowed roi: mean |diff| %.3f, max %.0f, corr %.5f'%(d.mean(),d.max(),np.corrcoef(u.ravel(),e.ravel())[0,1]))
