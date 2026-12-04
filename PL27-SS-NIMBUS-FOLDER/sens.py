import sys, os, json, pickle, copy, math, numpy as np
sys.path.insert(0, '.')
import nimbus_model as nm
from nimbus_model import *
BASE = dict(nm.CONFIG)
res = pickle.load(open('out/results.pkl', 'rb'))
geos = {k: res[k]['geo'] for k in res}
cases = [('baseline', {}),
         ('payload 0 g', dict(payload_mass=0.0)), ('payload 20 g', dict(payload_mass=0.020)),
         ('enclosure printed solid (100 % infill)', dict(box_infill=1.0)),
         ('film billow -1 deg', dict(billow_pitch_deg=-1.0)), ('film billow -5 deg', dict(billow_pitch_deg=-5.0)),
         ('blade/film drag CD0 0.025', dict(cd0_section=0.025)), ('blade/film drag CD0 0.07', dict(cd0_section=0.07)),
         ('box drag coeff 0.8', dict(CD_box=0.8)),
         ('glider trim CL 0.35', dict(CL_trim=0.35))]
out = []
for lab, mod in cases:
    nm.CONFIG.clear(); nm.CONFIG.update(BASE); nm.CONFIG.update(mod); cfg = nm.CONFIG   # section_coeffs etc. read the module-level CONFIG default
    row = dict(case=lab)
    for name, g in geos.items():
        mp = mass_model(g, cfg)
        row[name + '_mass_g'] = mp['m'] * 1e3
        if name == 'STRAIGHT':
            for trimmed in (False, True):
                r = simulate_glider(g, mp, cfg, trimmed=trimmed, h0=1400 * FT)
                sel = (r['h'] < 0.75 * r['h'][0]) & (r['h'] > 0.25 * r['h'][0])
                k = 'trim' if trimmed else 'dive'
                row[f'S_{k}_t'] = r['t'][-1]; row[f'S_{k}_vd'] = -np.mean(r['vz'][sel]) / FT
                row[f'S_{k}_LD'] = np.mean(r['vx'][sel]) / -np.mean(r['vz'][sel])
        else:
            r = simulate_rotor(g, mp, cfg, h0=1400 * FT)
            sel = (r['h'] < 0.75 * r['h'][0]) & (r['h'] > 0.25 * r['h'][0])
            row[name + '_t'] = r['t'][-1]; row[name + '_vd'] = np.mean(r['w'][sel]) / FT
            row[name + '_rpm'] = np.mean(r['Om'][sel]) * 60 / (2 * math.pi)
    out.append(row); print(lab, {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
# restore
json.dump(out, open('out/sensitivity.json', 'w'), indent=1)
