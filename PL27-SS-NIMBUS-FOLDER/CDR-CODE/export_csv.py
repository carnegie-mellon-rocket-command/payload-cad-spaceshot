import json, csv, math, sys
FT = 0.3048
S = json.load(open(sys.argv[1] + '/summary.json'))
W = S['_wind_fts']
with open(sys.argv[1] + '/results_by_wind.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['design', 'outcome', 'role', 'ejection_alt_ft', 'wind_fts', 'time_aloft_s', 'descent_rate_fts',
                'steady_rotation', 'steady_rotation_units', 'dist_downwind_ft', 'dist_crosswind_ft', 'dist_upwind_ft',
                'dist_downwind_wind_gradient_ft', 'horiz_ground_speed_downwind_fts', 'touchdown_speed_downwind_fts', 'mass_g'])
    for name in ('STRAIGHT', 'CURVED_3', 'CURVED-3D'):
        for lab, E in S[name]['modes'].items():
            for alt, A in E['alt'].items():
                for i, ws in enumerate(W):
                    vd = A['descent_mps'] / FT
                    hg = A['ground_speed_mps_uniform_downwind'][i] / FT
                    rot, ru = (A['steady_rot_rpm'], 'rpm') if E['kind'] == 'rotor' else (A['steady_rot_dps'], 'deg/s pitch')
                    g = lambda k: (A[k][i] / FT) if k in A else (A['dist_m_uniform_downwind'][i] / FT)
                    w.writerow([name, lab, 'most likely' if E['role'] == 'primary' else 'alternate', alt, ws,
                                round(A['time_s'], 1), round(vd, 2), round(rot, 1), ru,
                                round(g('dist_m_uniform_downwind')), round(g('dist_m_uniform_crosswind')), round(g('dist_m_uniform_upwind')),
                                round(A['dist_m_powerlaw_downwind'][i] / FT), round(hg, 2), round(math.hypot(hg, vd), 2), round(S[name]['mass_g'], 2)])
print('ok')
