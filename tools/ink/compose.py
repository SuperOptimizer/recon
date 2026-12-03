# one PNG: per source a row of (max over depths 8..11, depth 10), the team's ink image (canvas) on top; labels in a strip
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import sys
from PIL import Image, ImageDraw
tag=sys.argv[1]; srcs=sys.argv[2:]
O=DATA+'/render/'
def top(p): im=Image.open(p).convert('L'); w,h=im.size; return im.crop((0,0,w,(h-4)//2)), im.crop((0,(h-4)//2+4,w,h))
tiles=[]; lab=None
for s in srcs:
    a,lab=top(O+f'{tag}_{s}_max.png'); b,_=top(O+f'{tag}_{s}_d10.png'); tiles.append((s,a,b))
w,h=tiles[0][1].size; L=110
W=L+2*w+8; H=(len(tiles)+1)*(h+6)+20
img=Image.new('L',(W,H),0); d=ImageDraw.Draw(img)
d.text((L,2),'max over depth +8..+11',fill=255); d.text((L+w+8,2),'depth +10',fill=255)
y=20
d.text((4,y+h//2),'team ink',fill=255); img.paste(lab,(L,y)); img.paste(lab,(L+w+8,y)); y+=h+6
for s,a,b in tiles:
    d.text((4,y+h//2),s,fill=255); img.paste(a,(L,y)); img.paste(b,(L+w+8,y)); y+=h+6
img.save(O+f'{tag}_compare.png'); print(O+f'{tag}_compare.png', img.size)
