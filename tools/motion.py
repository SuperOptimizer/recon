# commanded (fscan schedule) vs measured (encoder) motion in the BLISS masters of PHerc0306B, in detector pixels
import os as _os
DATA=_os.environ.get("RECON_DATA","data"); WORK=_os.environ.get("RECON_WORK","work"); PROJ=_os.environ.get("PROJ_ROOT","proj")
TOOLS=_os.path.dirname(_os.path.abspath(__file__))
os=_os
import h5py, numpy as np
R=4423.5; RPM=116.07666
px=lambda deg: np.deg2rad(deg)*R
for part in ('HA','TA'):
    f=h5py.File(f'{WORK}/meta/0306B_{part}.h5','r')
    for s in ('4.1','5.1','6.1'):
        g=f[s+'/instrument']; p=g['fscan_parameters']
        n=int(p['npoints'][()]); i=np.arange(n)
        cmd=p['start_pos'][()]+(i+0.5)*p['step_size'][()]     # commanded mid-exposure angle
        trig=g['mrsrot_trig/data'][()]
        cen=None
        for k in ('mrsrot_center','mrsrot_cen360'):
            if k in g: cen=g[k+'/data'][()] if 'data' in g[k] else g[k][()]
        dl=g['mrsrot_delta/data'][()] if 'mrsrot_delta' in g and 'data' in g['mrsrot_delta'] else None
        print(f'{part} {s}: n {n}; center {None if cen is None else (cen.shape, cen[:2])}; delta {None if dl is None else (dl.mean(), dl.std())}')
        if dl is not None and len(dl)<n: dl=np.concatenate([dl,dl[-1:].repeat(n-len(dl))])
        mid=trig+(dl/2 if dl is not None else 0)
        if cen is not None and len(cen)==n and abs(np.median(cen-mid))<1: mid=cen
        e=mid-cmd; e-=np.round(e/360)*360
        L=np.polyfit(i,mid,1); res=mid-np.polyval(L,i)
        print(f'   measured - commanded: mean {px(e.mean()):+.2f} px, sd {px(e.std()):.3f} px, max {px(np.abs(e-e.mean()).max()):.3f} px (at r {R:.0f}); '
              f'measured rate {L[0]:.9f} vs commanded {p["step_size"][()]:.9f} deg/frame; off the best line rms {px(res.std()):.3f}, max {px(np.abs(res).max()):.3f} px; '
              f'trig -> mid {px((mid-trig).mean()):.2f} px')
        if dl is not None: print(f'   rotation during the exposure: {dl.mean():.5f} deg = {px(dl.mean()):.2f} px arc at r (sd {px(dl.std()):.3f})')
        if 'mrsz_trig' in g:
            zt=g['mrsz_trig/data'][()]
            zd=g["mrsz_delta/data"][()] if "mrsz_delta" in g and "data" in g["mrsz_delta"] else np.zeros(n)
            if len(zd)<n: zd=np.concatenate([zd,zd[-1:].repeat(n-len(zd))])
            zm=zt+np.asarray(zd)/2
            zc=p['slave_start_pos'][()]+(i+0.5)*p['slave_step_size'][()]
            ez=zm-zc; Lz=np.polyfit(i,zm,1); rz=zm-np.polyval(Lz,i)
            print(f'   z measured - commanded: mean {ez.mean()*RPM:+.3f} rows, sd {ez.std()*RPM:.3f}, max {np.abs(ez-ez.mean()).max()*RPM:.3f} rows; '
                  f'off the best line rms {rz.std()*RPM:.3f}, max {np.abs(rz).max()*RPM:.3f} rows; z during exposure {np.mean(np.abs(zd))*RPM:.3f} rows')
    f.close()
