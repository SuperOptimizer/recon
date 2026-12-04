# HA beam recovery: HA's intensity relative to its flats = TA air level x (HA / TA overlap ratio). Fit a decay-and-refill model
# (a piecewise exponential decay, jumps where the series steps up) to the HA series and to the TA air series, and compare the
# overlap estimate's scatter against the model (residual sd) with the per-row profile left after scalar normalisation.
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import numpy as np, re, sys
rows=[l.split()[2:] for l in open(sys.argv[1]) if l.startswith('survey beam:') and re.match(r'survey beam: \d',l)]
a=np.array(rows,float); j,tL,tR,air,ratio,rsd,zing=a.T
ha=air*ratio
def fit(t,y,name):
    d=np.diff(y); jumps=np.flatnonzero(d>5*np.median(np.abs(d)))+1
    seg=np.split(np.arange(len(y)),jumps); res=[]; taus=[]
    for s in seg:
        if len(s)<4: continue
        p=np.polyfit(t[s],np.log(y[s]),1); res+=list(np.log(y[s])-np.polyval(p,t[s])); taus.append(-1/p[0])
    res=np.array(res)
    print('%s: %d refill jumps at t = %s s; decay time constants %s s; residual about the decay model sd %.2e (relative), max %.2e'%(name,len(jumps),
          ', '.join('%.0f'%t[i] for i in jumps),', '.join('%.0f'%x for x in taus),res.std(),np.abs(res).max()))
fit(tL,air,'TA air level (direct)')
fit(tR,ha,'HA via TA air x overlap ratio')
print('HA / TA overlap ratio: sd over the helix %.2e; per-row ratio sd after the scalar ratio (vertical profile left): median %.2e, max %.2e'%(ratio.std(),np.median(rsd),rsd.max()))
print('zingers (8 sd, TA, frames 1-6 of each sampled file): median %.1f per Mpx per frame, range %.1f-%.1f'%(np.median(zing),zing.min(),zing.max()))
