# mean published value by depth along the surface normal (is the sheet at d = 0?), over a wider depth range
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, sys
sys.argv=['x']; exec(open(TOOLS+'/score.py').read().split("score('published'")[0])
v=published()
print('labelled depth means (u8):', ' '.join('%d:%.1f'%(d,v[(lab>0)&(dep==d)].mean()) for d in range(-6,13)))
