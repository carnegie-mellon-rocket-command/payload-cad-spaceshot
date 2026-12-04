"""Run every case and save results to results.pkl / summary.json.
Usage: python run_all.py STRAIGHT.SLDASM CURVED_3.SLDASM CURVED-3D.SLDASM [outdir]
"""
import sys, os, json, pickle, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nimbus_model import *

paths = dict(zip(['STRAIGHT', 'CURVED_3', 'CURVED-3D'], sys.argv[1:4]))
out = sys.argv[4] if len(sys.argv) > 4 else '.'
os.makedirs(out, exist_ok=True)
cfg = CONFIG
H0 = [h * FT for h in cfg['h0_ft']]
WIND = cfg['wind_fts'] * FT
HEADINGS = {'downwind': 0, 'crosswind': 90, 'upwind': 180}

res = {}
for name, p in paths.items():
    asm = load_assembly(p); geo = build_geometry(asm); mp = mass_model(geo)
    D = dict(name=name, geo=geo, mp=mp, modes={})
    if name == 'STRAIGHT':
        modes = [('dive - CG as drawn', dict(trimmed=False), 'primary'),
                 ('glide - if trimmed (CG moved aft)', dict(trimmed=True), 'alternate')]
        for label, kw, role in modes:
            runs = {}
            for h0 in H0:
                r = simulate_glider(geo, mp, cfg, h0=h0, **kw)
                runs[round(h0 / FT)] = r
            D['modes'][label] = dict(kind='glider', role=role, runs=runs)
    else:
        if name == 'CURVED_3':
            modes = [('fast autorotation (as built)', dict(Om0=0.0), None),
                     ('no spin - flat fall', dict(Om0=0.0, lock_spin=True), 'alternate')]
        else:
            modes = [('slow stalled spin (as built)', dict(Om0=0.0), None),
                     ('fast autorotation - if spun up', dict(Om0=150.0), 'alternate')]
        for label, kw, role in modes:
            runs = {}
            for h0 in H0:
                runs[round(h0 / FT)] = simulate_rotor(geo, mp, cfg, h0=h0, **kw)
            D['modes'][label] = dict(kind='rotor', role=role or 'primary', runs=runs)
    res[name] = D
    print(name, 'done', {k: round(v['runs'][1400]['t'][-1], 1) for k, v in D['modes'].items()})

# ---- wind sweep post-processing ----
summary = {}
for name, D in res.items():
    S = summary[name] = dict(mass_g=D['mp']['m'] * 1e3, cg_mm=(D['mp']['cg'] * 1e3).tolist(),
                             I_kgm2=D['mp']['I'].tolist(), I_principal_kgm2=D['mp']['Ip'].tolist(), modes={})
    for label, M in D['modes'].items():
        E = S['modes'][label] = dict(role=M['role'], kind=M['kind'], alt={})
        for alt, r in M['runs'].items():
            t, h = r['t'], r['h']
            x_air = r['x'] if M['kind'] == 'glider' else np.zeros_like(t)
            A = E['alt'][alt] = dict(time_s=float(t[-1]))
            # steady values (middle 50 % of the descent)
            sel = (h < 0.75 * h[0]) & (h > 0.25 * h[0])
            if M['kind'] == 'glider':
                vx = float(np.mean(r['vx'][sel])); vz = float(-np.mean(r['vz'][sel]))
                A.update(air_horiz_mps=vx, descent_mps=vz, airspeed_mps=float(np.mean(r['V'][sel])),
                         glide_ratio=vx / vz, steady_rot_dps=float(np.degrees(np.mean(r['q'][sel]))),
                         peak_rot_dps=float(np.degrees(np.abs(r['q']).max())), alpha_deg=float(np.degrees(np.mean(r['alpha'][sel]))))
            else:
                A.update(air_horiz_mps=0.0, descent_mps=float(np.mean(r['w'][sel])),
                         steady_rot_rpm=float(np.mean(r['Om'][sel]) * 60 / (2 * math.pi)),
                         t_spinup_90_s=float(t[np.argmax(r['Om'] >= 0.9 * np.mean(r['Om'][sel]))]) if np.mean(r['Om'][sel]) > 1 else 0.0)
            for prof in ('uniform', 'powerlaw'):
                for hd, deg in HEADINGS.items():
                    if M['kind'] == 'rotor' and hd != 'downwind':
                        continue
                    dist = []; gsp = []
                    for W in WIND:
                        gx, gy = ground_track(t, x_air, h, W, deg, prof)
                        dist.append(float(math.hypot(gx[-1], gy[-1])))
                        # steady ground speed (horizontal) mid-descent
                        Wm = float(np.mean(wind_at(h[sel], W, prof)))
                        vg = math.hypot(A['air_horiz_mps'] * math.cos(math.radians(deg)) + Wm,
                                        A['air_horiz_mps'] * math.sin(math.radians(deg)))
                        gsp.append(vg)
                    A[f'dist_m_{prof}_{hd}'] = dist
                    A[f'ground_speed_mps_{prof}_{hd}'] = gsp
summary['_wind_fts'] = cfg['wind_fts'].tolist()
summary['_config'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cfg.items()}

with open(os.path.join(out, 'results.pkl'), 'wb') as f:
    pickle.dump(res, f)
with open(os.path.join(out, 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=1)
print('saved')
