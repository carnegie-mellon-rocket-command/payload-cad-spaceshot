"""Make all report figures from results.pkl / summary.json.  python plots.py <outdir>"""
import sys, os, json, pickle, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Circle, Rectangle
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nimbus_model import FT, CONFIG, ground_track, wind_at, isa_rho, G

out = sys.argv[1] if len(sys.argv) > 1 else 'out'
res = pickle.load(open(os.path.join(out, 'results.pkl'), 'rb'))
S = json.load(open(os.path.join(out, 'summary.json')))
WIND = np.array(S['_wind_fts'])
FIG = os.path.join(out, 'figures'); os.makedirs(FIG, exist_ok=True)

# ---------------- style (validated categorical slots 1-3, light surface) ----------------
INK, INK2, GRID = '#191919', '#666666', '#e3e3e3'
COL = {'STRAIGHT': '#257de0', 'CURVED_3': '#f47230', 'CURVED-3D': '#00b894'}
NAME = {'STRAIGHT': 'Straight wing', 'CURVED_3': 'Curved wing (flat, _3)', 'CURVED-3D': 'Curved wing 3D'}
FILE = {'STRAIGHT': 'PL27-SS-NIMBUS-STRAIGHT-WING-ASSEM', 'CURVED_3': 'PL27-SS-NIMBUS-CURVED-WING-ASSEM_3',
        'CURVED-3D': 'PL27-SS-NIMBUS-CURVED-WING-ASSEM-3D'}
DESIGNS = ['STRAIGHT', 'CURVED_3', 'CURVED-3D']
plt.rcParams.update({
    'font.size': 10, 'axes.titlesize': 11.5, 'axes.titleweight': 'bold', 'axes.labelsize': 10,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.edgecolor': '#bdbdbd', 'axes.linewidth': 0.8, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.7, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.fontsize': 9, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    'lines.linewidth': 2.0, 'lines.solid_capstyle': 'round'})

FOOT = ('Model assumptions: ejection at rest relative to the air; uniform horizontal wind (same speed at all heights) unless noted; '
        'ISA sea-level atmosphere; PLA 1.24 g/cm³ (arms solid, box 1.2 mm shell + 20 % infill); 10 g sensor payload; '
        '2-mil Ziploc LDPE film taped along each arm and pulled taut tip-to-tip.')

def foot(fig, extra=''):
    fig.text(0.01, 0.005, FOOT + (' ' + extra if extra else ''), fontsize=6.9, color=INK2, ha='left', va='bottom', wrap=True)

def modes(name):
    return list(S[name]['modes'].items())

def prim(name):
    return [(l, E) for l, E in modes(name) if E['role'] == 'primary'][0]

def alt(name):
    return [(l, E) for l, E in modes(name) if E['role'] == 'alternate'][0]

def endlabel(ax, x, y, txt, color, dy=0, ha='left', fs=8.5):
    ax.annotate(txt, (x, y), xytext=(4, dy), textcoords='offset points', fontsize=fs, color=INK, va='center', ha=ha,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    ax.plot([x], [y], 'o', ms=4.5, color=color, mec='white', mew=1.2, zorder=5)

def lighten(hexc, f):
    c = np.array(matplotlib.colors.to_rgb(hexc)); return tuple(c + (1 - c) * f)

def darken(hexc, f):
    c = np.array(matplotlib.colors.to_rgb(hexc)); return tuple(c * (1 - f))

def save(fig, fn):
    p = os.path.join(FIG, fn); fig.savefig(p, dpi=170); plt.close(fig); print('wrote', p)

ALTS = ['1300', '1400', '1500']

# =====================================================================
# FIG 1  geometry & assumed sail
# =====================================================================
fig = plt.figure(figsize=(15, 10.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], hspace=0.42, wspace=0.28, left=0.05, right=0.98, top=0.86, bottom=0.08)
IN = 1 / 0.0254
for k, name in enumerate(DESIGNS):
    ax = fig.add_subplot(gs[0, k]); D = res[name]; g = D['geo']; mp = D['mp']
    film = g['lift']
    for poly in (film.geoms if film.geom_type == 'MultiPolygon' else [film]):
        xy = np.array(poly.exterior.coords) * IN
        ax.add_patch(MPoly(xy, closed=True, fc=lighten(COL[name], 0.72), ec=COL[name], lw=1.0, zorder=1))
    for T in g['arm_tris']:
        for t in T[:, :, [0, 2]] * IN:
            ax.add_patch(MPoly(t, closed=True, fc='#9a9a9a', ec='none', zorder=2))
    bx0, bx1, bz0, bz1 = np.array(g['box_xz']) * IN
    ax.add_patch(Rectangle((bx0, bz0), bx1 - bx0, bz1 - bz0, fc='#5c5c5c', ec='none', zorder=3))
    cg = mp['cg'] * IN
    ax.plot(cg[0], cg[2], marker='X', ms=11, color=INK, mec='white', mew=1.3, zorder=6)
    ax.annotate('CG', (cg[0], cg[2]), xytext=(8, -12), textcoords='offset points', fontsize=9, color=INK, zorder=7)
    ax.plot(0, 0, 'o', ms=4, color='white', zorder=6)
    info = [f"mass {mp['m']*1e3:.1f} g", f"sail + arm area {g['lift'].area*1e4:.0f} cm² ({g['lift'].area*IN**2:.1f} in²)"]
    if name == 'STRAIGHT':
        r = D['modes'][[l for l in D['modes'] if 'trimmed' in l][0]]['runs'][1400]; gg = r['gg']
        bis = gg['bis']
        for xx, lab, mk in [(gg['x_ac'], 'aerodynamic centre', 'D'), (r['x_cg'], 'CG needed (10 % margin)', 's')]:
            p = np.array([bis[0], bis[1]]) * xx * IN
            ax.plot(p[0], p[1], marker=mk, ms=7, color=COL[name], mec='white', mew=1.2, zorder=6)
            ax.annotate(lab, (p[0], p[1]), xytext=(9, 0), textcoords='offset points', fontsize=8.5, va='center', color=INK)
        ax.annotate('', xy=(0, -0.9), xytext=(0, 0.2), arrowprops=dict(arrowstyle='->', color=INK2, lw=1.2))
        ax.text(0.08, -0.85, 'flight direction\n(apex first)', fontsize=8, color=INK2, va='top')
        info += [f"V opening {gg['vee_deg']:.0f}°, span {gg['b']*IN:.2f} in, AR {gg['AR']:.1f}",
                 f"static margin as drawn {r['SM_asdrawn']*100:.0f} % (nose-heavy)"]
        ax.set_ylim(-1.6, 6.6); ax.set_xlim(-5.2, 5.2)
    else:
        rg = D['modes'][list(D['modes'])[0]]['runs'][1400]['rg']
        ax.add_patch(Circle((0, 0), rg['R'] * IN, fill=False, ls=(0, (4, 3)), ec=INK2, lw=1.0, zorder=0))
        ax.text(0, -rg['R'] * IN - 0.25, f"rotor disk Ø {2*rg['R']*IN:.1f} in", ha='center', va='top', fontsize=8.5, color=INK2)
        info += [f"blade solidity σ = {rg['sigma']:.2f}", f"arm arc radius {g['info']['radius']*IN:.2f} in, arc {g['info']['arc_deg']:.0f}°"]
        if name == 'CURVED-3D':
            rise = max(c[:, 1].max() - c[0, 1] for c in g['cls']) * IN
            info.append(f"each arm rises ≈{rise:.2f} in root→tip (coned)")
        ax.set_ylim(-6.2, 6.2); ax.set_xlim(-6.2, 6.2)
    ax.set_aspect('equal')
    ax.set_title(f"{NAME[name]}\n{FILE[name]}", fontsize=10.5)
    ax.set_xlabel('in'); ax.set_ylabel('in')
    ax.text(0.02, 0.98, '\n'.join(info), transform=ax.transAxes, va='top', fontsize=8.3, color=INK,
            bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#d0d0d0', alpha=0.92))
leg = [Line2D([], [], color='#9a9a9a', lw=6, label='3D-printed arm (from CAD)'),
       Line2D([], [], color='#5c5c5c', lw=6, label='sensor enclosure (from CAD)'),
       Line2D([], [], color='#bbbbbb', lw=6, alpha=0.6, label='assumed Ziploc film sail (tinted per design)'),
       Line2D([], [], marker='X', ls='', color=INK, ms=9, label='centre of gravity (incl. 10 g payload)'),
       Line2D([], [], ls=(0, (4, 3)), color=INK2, label='rotor disk (spin axis = pivot pin)')]
fig.legend(handles=leg, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 0.955), fontsize=8.8)
fig.suptitle('Figure 1 - Geometry read from the three SolidWorks assemblies (plan view, looking down) and the assumed film sail',
             fontsize=13, fontweight='bold', y=0.995)
# chord & pitch
axc = fig.add_subplot(gs[1, 0]); axp = fig.add_subplot(gs[1, 1]); axt = fig.add_subplot(gs[1, 2])
for name in ['CURVED_3', 'CURVED-3D']:
    r = res[name]['modes'][list(res[name]['modes'])[0]]['runs'][1400]; rg = r['rg']
    axc.plot(rg['r'] * IN, rg['chord'] * IN, color=COL[name], label=NAME[name])
    th_dir = np.degrees(r['theta']) * (1 if r['direction'].startswith('arm') else -1)   # always arm-leading frame
    ok = rg['chord'] > 0.0127
    axp.plot(rg['r'][ok] * IN, th_dir[ok], color=COL[name], label=NAME[name])
axc.legend(loc='lower center', fontsize=8.5); axp.legend(loc='lower right', fontsize=8.5)
axc.set_title('Rotor: total blade chord vs radius'); axc.set_xlabel('radius from spin axis (in)'); axc.set_ylabel('chord, both blades (in)')
axc.set_xlim(0.5, 5.5)
axp.axhline(0, color=INK2, lw=0.8)
axp.set_title('Rotor: effective blade pitch vs radius\n(arm-leading; incl. −3° film billow)'); axp.set_xlabel('radius from spin axis (in)')
axp.set_ylabel('pitch (deg, + = leading edge up)'); axp.set_xlim(0.5, 5.5)
axt.axis('off')
rows = []
for name in DESIGNS:
    mp = res[name]['mp']
    rows.append([{'STRAIGHT': 'Straight', 'CURVED_3': 'Curved _3', 'CURVED-3D': 'Curved 3D'}[name], f"{mp['m']*1e3:.1f}"] + [f"{it['m']*1e3:.1f}" for it in mp['items'][:2]] +
                [f"{mp['items'][2]['m']*1e3:.1f}", f"{mp['items'][4]['m']*1e3:.2f}"])
tb = axt.table(cellText=rows, colLabels=['design', 'total g', 'arm 1 g', 'arm 2 g', 'enclosure g', 'film g'],
               loc='center', cellLoc='center', colLoc='center')
tb.auto_set_font_size(False); tb.set_fontsize(8.6); tb.scale(1.0, 1.7)
for (i, j), c in tb.get_celld().items():
    c.set_edgecolor('#d9d9d9')
    if i == 0: c.set_text_props(fontweight='bold'); c.set_facecolor('#f4f4f4')
axt.set_title('Mass build-up (payload 10 g assumed in each)', pad=2)
foot(fig)
save(fig, 'Fig1_geometry_and_assumed_sails.png')

# =====================================================================
# FIG 2  horizontal distance vs wind
# =====================================================================
fig, axs = plt.subplots(1, 3, figsize=(16, 7.0), sharey=True)
fig.subplots_adjust(left=0.06, right=0.95, top=0.76, bottom=0.17, wspace=0.27)
for ax, name in zip(axs, DESIGNS):
    c = COL[name]
    (lp, Ep), (la, Ea) = prim(name), alt(name)
    lo = np.array(Ep['alt']['1300']['dist_m_uniform_downwind']) / FT
    hi = np.array(Ep['alt']['1500']['dist_m_uniform_downwind']) / FT
    mid = np.array(Ep['alt']['1400']['dist_m_uniform_downwind']) / FT
    ax.fill_between(WIND, lo, hi, color=lighten(c, 0.75), lw=0, label='1300-1500 ft ejection range')
    ax.plot(WIND, mid, color=c, label=f'{lp} - 1400 ft')
    endlabel(ax, WIND[-1], mid[-1], f'{mid[-1]:,.0f} ft', c)
    if name == 'STRAIGHT':
        for hd, ls in [('downwind', (0, (6, 3))), ('crosswind', (0, (6, 2, 1.5, 2))), ('upwind', (0, (1.5, 2)))]:
            y = np.array(Ea['alt']['1400'][f'dist_m_uniform_{hd}']) / FT
            lo_ = np.array(Ea['alt']['1300'][f'dist_m_uniform_{hd}']) / FT; hi_ = np.array(Ea['alt']['1500'][f'dist_m_uniform_{hd}']) / FT
            ax.fill_between(WIND, lo_, hi_, color=lighten(darken(c, 0.35), 0.85), lw=0, alpha=0.6)
            ax.plot(WIND, y, color=darken(c, 0.35), ls=ls, lw=1.8, label=f'{la}: gliding {hd}')
            endlabel(ax, WIND[-1], y[-1], f'{y[-1]:,.0f} ft', darken(c, 0.35))
    else:
        y = np.array(Ea['alt']['1400']['dist_m_uniform_downwind']) / FT
        ax.plot(WIND, y, color=darken(c, 0.3), ls=(0, (6, 3)), lw=1.8, label=f'alternate: {la} - 1400 ft')
        endlabel(ax, WIND[-1], y[-1], f'{y[-1]:,.0f} ft', darken(c, 0.3))
    ax.set_title(f'{NAME[name]}', color=INK, pad=34)
    ax.set_xlabel('wind speed (ft/s)')
    ax.set_xlim(0, 30); ax.set_ylim(0, None)
    ax.legend(loc='upper left', fontsize=8.0)
    ax.set_xticks(range(0, 31, 5)); ax.tick_params(axis='y', labelleft=True)
    sec = ax.secondary_xaxis('top', functions=(lambda x: x * 0.6818, lambda x: x / 0.6818))
    sec.set_xlabel('mph', color=INK2, fontsize=8.5); sec.tick_params(labelsize=8, colors=INK2)
axs[0].set_ylabel('horizontal distance from ejection point to landing (ft)')
for ax in axs:
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{v:,.0f}'))
fig.suptitle('Figure 2 - Horizontal distance travelled vs wind speed (0-30 ft/s, uniform wind)', fontsize=13, fontweight='bold', y=0.985)
fig.text(0.5, 0.925, 'Solid = most likely outcome for the design as modelled (1400 ft, band = 1300-1500 ft).  Dashed/dotted = alternate outcome.  '
         'Rotors and the diving straight wing simply drift with the wind; only a trimmed glider\'s heading matters.',
         ha='center', fontsize=9, color=INK2)
foot(fig)
save(fig, 'Fig2_horizontal_distance_vs_wind.png')

# =====================================================================
# FIG 3  time aloft vs wind
# =====================================================================
fig, ax = plt.subplots(figsize=(13.5, 7.4))
fig.subplots_adjust(left=0.07, right=0.66, top=0.83, bottom=0.25)
lab_y = []
for name in DESIGNS:
    c = COL[name]
    for role, (l, E) in [('p', prim(name)), ('a', alt(name))]:
        t = {a: E['alt'][a]['time_s'] for a in ALTS}
        if role == 'p':
            ax.fill_between(WIND, t['1300'], t['1500'], color=lighten(c, 0.75), lw=0)
            ax.plot(WIND, np.full_like(WIND, t['1400']), color=c, label=f'{NAME[name]}: {l}')
        else:
            ax.fill_between(WIND, t['1300'], t['1500'], color=lighten(darken(c, 0.3), 0.85), lw=0, alpha=0.7)
            ax.plot(WIND, np.full_like(WIND, t['1400']), color=darken(c, 0.3), ls=(0, (6, 3)), lw=1.8, label=f'{NAME[name]}: {l}')
        lab_y.append((t['1400'], f"{NAME[name]}, {l}: {t['1400']:.0f} s ({t['1300']:.0f}-{t['1500']:.0f})", c if role == 'p' else darken(c, 0.3)))
# direct labels to the right, de-collided
lab_y.sort(); ys = []
for y, txt, cc in lab_y:
    yy = y
    if ys and yy < ys[-1] + 6.0: yy = ys[-1] + 6.0
    ys.append(yy)
    ax.annotate(txt, xy=(30, y), xytext=(31.5, yy), textcoords='data', fontsize=8.6, va='center', color=INK,
                arrowprops=dict(arrowstyle='-', color=cc, lw=1.0), annotation_clip=False)
    ax.plot([30], [y], 'o', ms=4.5, color=cc, mec='white', mew=1.2, zorder=5, clip_on=False)
ax.set_xlim(0, 30); ax.set_ylim(0, 135); ax.set_xticks(range(0, 31, 5))
ax.set_xlabel('wind speed (ft/s)'); ax.set_ylabel('time in the air, ejection to landing (s)')
ax.legend(loc='upper center', bbox_to_anchor=(0.62, -0.1), ncol=2, fontsize=8.3)
fig.suptitle('Figure 3 - Time in the air vs wind speed', fontsize=13, fontweight='bold', y=0.975)
fig.text(0.5, 0.9, 'Lines = 1400 ft ejection; shaded bands = 1300-1500 ft.  In a steady, uniform wind the vehicle descends through the moving air mass,\n'
         'so wind changes WHERE it lands, not HOW LONG it takes. Gusts, thermals and down-drafts (not modelled) are what change time aloft.',
         ha='center', fontsize=8.8, color=INK2)
foot(fig)
save(fig, 'Fig3_time_in_air_vs_wind.png')

# =====================================================================
# FIG 4  translational velocity
# =====================================================================
fig = plt.figure(figsize=(16, 12.5))
gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.3, left=0.06, right=0.95, top=0.9, bottom=0.15)
for k, name in enumerate(DESIGNS):
    ax = fig.add_subplot(gs[0, k]); c = COL[name]
    for role, (l, E) in [('p', prim(name)), ('a', alt(name))]:
        r = res[name]['modes'][l]['runs'][1400]
        vd = (-r['vz'] if E['kind'] == 'glider' else r['w']) / FT
        cc = c if role == 'p' else darken(c, 0.3); ls = '-' if role == 'p' else (0, (6, 3))
        ax.plot(r['t'], vd, color=cc, ls=ls, label=f'descent rate - {l}')
        if E['kind'] == 'glider':
            ax.plot(r['t'], r['V'] / FT, color=cc, ls=(0, (1.5, 2)), lw=1.6, label=f'airspeed - {l}')
        endlabel(ax, r['t'][-1], vd[-1], f'{vd[-1]:.1f} ft/s', cc, dy=(8 if role == 'p' else -8))
    ax.set_title(f'{NAME[name]}: speed vs time (1400 ft, any wind)')
    ax.set_xlabel('time after ejection (s)'); ax.set_ylabel('speed relative to the air (ft/s)')
    ax.set_ylim(0, None); ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), fontsize=7.8)
    ax.set_xlim(0, max(res[name]['modes'][l]['runs'][1400]['t'][-1] for l in res[name]['modes']) * 1.12)
# bottom: horizontal ground speed vs wind, touchdown speed vs wind
ax1 = fig.add_subplot(gs[1, 0:2]); ax2 = fig.add_subplot(gs[1, 2])
ax1.plot(WIND, WIND, color=INK2, lw=1.6, ls=(0, (1, 1.5)), label='all non-gliding cases (dive, autorotation, flat fall) = wind speed')
endlabel(ax1, 30, 30, '30 ft/s', INK2)
Ea = alt('STRAIGHT')[1]
for hd, ls in [('downwind', '-'), ('crosswind', (0, (6, 2, 1.5, 2))), ('upwind', (0, (6, 3)))]:
    y = np.array(Ea['alt']['1400'][f'ground_speed_mps_uniform_{hd}']) / FT
    ax1.plot(WIND, y, color=COL['STRAIGHT'], ls=ls, label=f'straight wing, trimmed glide, gliding {hd}')
    endlabel(ax1, 30, y[-1], f'{y[-1]:.0f} ft/s', COL['STRAIGHT'])
ax1.set_xlim(0, 30); ax1.set_ylim(0, None); ax1.set_xticks(range(0, 31, 5))
ax1.set_xlabel('wind speed (ft/s)'); ax1.set_ylabel('steady horizontal ground speed (ft/s)')
ax1.set_title('Horizontal speed over the ground vs wind (steady descent)')
ax1.legend(loc='upper left', fontsize=8.2)
for name in DESIGNS:
    c = COL[name]
    for role, (l, E) in [('p', prim(name)), ('a', alt(name))]:
        A = E['alt']['1400']; vd = A['descent_mps'] / FT
        hor = np.array(A['ground_speed_mps_uniform_downwind']) / FT
        tot = np.hypot(hor, vd)
        cc = c if role == 'p' else darken(c, 0.3)
        ax2.plot(WIND, tot, color=cc, ls='-' if role == 'p' else (0, (6, 3)), lw=2 if role == 'p' else 1.7,
                 label=f'{NAME[name]} - {l}' + (' (downwind)' if E['kind'] == 'glider' else ''))
ax2.set_xlim(0, 30); ax2.set_ylim(0, None); ax2.set_xticks(range(0, 31, 5))
ax2.set_xlabel('wind speed (ft/s)'); ax2.set_ylabel('touchdown speed relative to ground (ft/s)')
ax2.set_title('Touchdown (impact) speed vs wind')
ax2.legend(loc='upper center', bbox_to_anchor=(0.3, -0.13), fontsize=7.6, ncol=2)
fig.suptitle('Figure 4 - Translational velocity', fontsize=13, fontweight='bold', y=0.985)
fig.text(0.5, 0.94, 'Top: descent rate (and airspeed for the glider) through the air from ejection to landing.  Bottom: what the ground sees - wind adds directly to horizontal speed.',
         ha='center', fontsize=9, color=INK2)
foot(fig)
save(fig, 'Fig4_translational_velocity.png')

# =====================================================================
# FIG 5  rotational velocity
# =====================================================================
fig = plt.figure(figsize=(15.5, 10.4))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.22, left=0.06, right=0.84, top=0.89, bottom=0.16)
ax = fig.add_subplot(gs[0, 0])
for name in ['CURVED_3', 'CURVED-3D']:
    c = COL[name]
    for role, (l, E) in [('p', prim(name)), ('a', alt(name))]:
        if 'flat fall' in l: continue
        r = res[name]['modes'][l]['runs'][1400]
        cc = c if role == 'p' else darken(c, 0.3)
        rpm = r['Om'] * 60 / (2 * math.pi)
        ax.plot(r['t'], rpm, color=cc, ls='-' if role == 'p' else (0, (6, 3)), label=f'{NAME[name]} - {l}')
        endlabel(ax, r['t'][-1], rpm[-1], f'{rpm[-1]:,.0f} rpm', cc)
ax.set_title('Rotors: spin rate vs time (1400 ft, any wind)'); ax.set_xlabel('time after ejection (s)'); ax.set_ylabel('spin rate (rpm)')
ax.set_ylim(0, None); ax.set_xlim(0, 135); ax.legend(loc='center right', fontsize=8)
ax = fig.add_subplot(gs[0, 1]); c = COL['STRAIGHT']
for role, (l, E) in [('p', prim('STRAIGHT')), ('a', alt('STRAIGHT'))]:
    r = res['STRAIGHT']['modes'][l]['runs'][1400]
    cc = c if role == 'p' else darken(c, 0.3)
    m = r['t'] <= 8
    ax.plot(r['t'][m], np.degrees(r['q'][m]), color=cc, ls='-' if role == 'p' else (0, (6, 3)), label=f'{l}')
    i = np.argmax(np.abs(r['q'])); endlabel(ax, r['t'][i], np.degrees(r['q'][i]), f'peak {abs(np.degrees(r["q"][i])):.0f} deg/s', cc)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_title('Straight wing: pitch rate vs time after release (1400 ft)'); ax.set_xlabel('time after ejection (s)')
ax.set_ylabel('pitch rate (deg/s, + = nose up)'); ax.legend(loc='lower right', fontsize=8.2); ax.set_xlim(0, 8)
ax = fig.add_subplot(gs[1, :])
for name in DESIGNS:
    c = COL[name]
    for role, (l, E) in [('p', prim(name)), ('a', alt(name))]:
        cc = c if role == 'p' else darken(c, 0.3); ls = '-' if role == 'p' else (0, (6, 3))
        if E['kind'] == 'glider':
            v = np.zeros_like(WIND)
        else:
            v = np.full_like(WIND, E['alt']['1400']['steady_rot_rpm'])
        ax.plot(WIND, v, color=cc, ls=ls, label=f'{NAME[name]} - {l}')
        if v[-1] > 100:
            ax.annotate(f"{v[-1]:,.0f} rpm", (30, v[-1]), xytext=(6, 0), textcoords='offset points', fontsize=8.6,
                        va='center', color=INK, annotation_clip=False)
        ax.plot([30], [v[-1]], 'o', ms=4.5, color=cc, mec='white', mew=1.2, clip_on=False, zorder=5)
ax.annotate('0-20 rpm:\n• curved 3D as built (17 rpm)\n• curved _3 if it fails to spin (0)\n• straight wing, both cases (0)', (30, 0), xytext=(6, 2), textcoords='offset points',
            fontsize=8.2, va='bottom', color=INK2, annotation_clip=False)
ax.set_xlim(0, 30); ax.set_ylim(-60, 1650); ax.set_xticks(range(0, 31, 5))
ax.set_xlabel('wind speed (ft/s)'); ax.set_ylabel('steady rotational velocity (rpm)')
ax.set_title('Steady rotational velocity vs wind speed (1400 ft; 1300-1500 ft differ by < 2 %)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8)
fig.subplots_adjust(right=0.85)
fig.suptitle('Figure 5 - Rotational velocity', fontsize=13, fontweight='bold', y=0.985)
fig.text(0.5, 0.925, 'Spin is set by the descent airflow through the blades, so a uniform wind does not change it. '
         'Curved-3D: its rising arms tilt the film nose-up by 0-5°, cancelling the film-billow twist,\nso it has almost no start-up torque and barely turns unless it is spun up at ejection.',
         ha='center', fontsize=9, color=INK2)
foot(fig, 'Rotor blades: thin-plate section data, Re ≈ 2e4-1e5, −3° effective pitch from film billow.')
save(fig, 'Fig5_rotational_velocity.png')

# =====================================================================
# FIG 6  inertia
# =====================================================================
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 6.3), gridspec_kw=dict(width_ratios=[1.35, 1]))
fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.2, wspace=0.25)
axes_lab = ['in-plane axis 1\n(roll for straight wing)', 'in-plane axis 2\n(pitch for straight wing)', 'vertical axis\n(yaw / spin)']
x = np.arange(3); wbar = 0.26
for k, name in enumerate(DESIGNS):
    mp = res[name]['mp']; I = mp['I']
    if name == 'STRAIGHT':
        gg = res[name]['modes'][alt(name)[0]]['runs'][1400]['gg']
        lon = np.array([gg['bis'][0], 0, gg['bis'][1]]); lat = np.array([gg['lat'][0], 0, gg['lat'][1]])
        vals = [lon @ I @ lon, lat @ I @ lat, I[1, 1]]
    else:
        sub = I[np.ix_([0, 2], [0, 2])]; ev = np.linalg.eigvalsh(sub)
        vals = [ev[0], ev[1], I[1, 1]]
    vals = np.array(vals) * 1e7   # g cm^2
    b = ax.bar(x + (k - 1) * wbar, vals, wbar - 0.02, color=COL[name], label=NAME[name])
    for xi, v in zip(x + (k - 1) * wbar, vals):
        ax.text(xi, v + 12, f'{v:,.0f}', ha='center', va='bottom', fontsize=8.4, color=INK)
ax.set_xticks(x); ax.set_xticklabels(axes_lab)
ax.set_ylabel('mass moment of inertia about CG (g·cm²)')
ax.set_title('Mass moments of inertia (about the centre of gravity)')
ax.legend(loc='upper left'); ax.set_ylim(0, 1100); ax.grid(axis='x', visible=False)
ax.text(0.99, 0.97, '1 g·cm² = 1×10⁻⁷ kg·m² = 3.42×10⁻⁴ lb·in²', transform=ax.transAxes, ha='right', va='top', fontsize=8, color=INK2)
# mass breakdown (gray steps + direct labels)
comp = ['arms (2) + tape', 'enclosure (PLA)', 'sensor payload', 'film']
shades = ['#8c8c8c', '#5c5c5c', '#b3b3b3', '#d6d6d6']
for k, name in enumerate(DESIGNS):
    its = res[name]['mp']['items']
    vals = [(its[0]['m'] + its[1]['m']) * 1e3, its[2]['m'] * 1e3, its[3]['m'] * 1e3, its[4]['m'] * 1e3]
    left = 0
    for j, v in enumerate(vals):
        ax2.barh(k, v, left=left, color=shades[j], height=0.55, edgecolor='white', linewidth=2)
        if v > 3:
            ax2.text(left + v / 2, k, f'{v:.1f}', ha='center', va='center', fontsize=8.5, color='white' if j in (0, 1) else INK)
        left += v
    ax2.text(left + 0.6, k, f'{left:.1f} g', va='center', fontsize=9, fontweight='bold', color=INK)
ax2.set_yticks(range(3)); ax2.set_yticklabels([NAME[n] for n in DESIGNS]); ax2.invert_yaxis()
ax2.set_xlim(0, 55); ax2.set_xlabel('mass (g)'); ax2.set_title('Mass build-up'); ax2.grid(axis='y', visible=False)
ax2.legend(handles=[Rectangle((0, 0), 1, 1, color=s) for s in shades], labels=comp, loc='upper center',
           bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=8.2)
fig.suptitle('Figure 6 - Object inertia and mass (computed from the CAD tessellation + material assumptions)', fontsize=13, fontweight='bold', y=0.975)
fig.text(0.5, 0.9, 'Rotors spin about the vertical axis, so that column sets how fast they spin up (Fig 5). '
         'The straight wing\'s pitch inertia sets how fast it pitches after release.', ha='center', fontsize=9, color=INK2)
foot(fig)
save(fig, 'Fig6_inertia_and_mass.png')

# =====================================================================
# FIG 7  trajectories
# =====================================================================
fig, axs = plt.subplots(1, 3, figsize=(15.5, 6.6), sharey=True)
fig.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.21, wspace=0.1)
WS = [0, 10, 20, 30]
for ax, name in zip(axs, DESIGNS):
    c = COL[name]
    for role, (l, E) in [('p', prim(name)), ('a', alt(name))]:
        r = res[name]['modes'][l]['runs'][1400]
        x_air = r['x'] if E['kind'] == 'glider' else np.zeros_like(r['t'])
        for i, W in enumerate(WS):
            gx, gy = ground_track(r['t'], x_air, r['h'], W * FT, 0)
            shade = darken(c, 0.45 * i / 3) if role == 'p' else lighten(darken(c, 0.45 * i / 3), 0.35)
            ax.plot(gx / FT, r['h'] / FT, color=shade, ls='-' if role == 'p' else (0, (6, 3)),
                    lw=2 if role == 'p' else 1.5)
            if role == 'p' or name != 'STRAIGHT':
                ax.annotate(f'{W}', (gx[-1] / FT, 0), xytext=(0, 6 if role == 'p' else 16), textcoords='offset points',
                            ha='center', fontsize=8, color=INK)
    ax.set_title(NAME[name]); ax.set_xlabel('downwind distance (ft)')
    ax.set_xlim(left=-150); ax.set_ylim(0, 1550)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{v:,.0f}'))
    ax.legend(handles=[Line2D([], [], color=c, label=prim(name)[0]),
                       Line2D([], [], color=c, ls=(0, (6, 3)), lw=1.5, label=alt(name)[0] + (' (gliding downwind)' if name == 'STRAIGHT' else ''))],
              loc='upper right', fontsize=8)
axs[0].set_ylabel('altitude above ground (ft)')
fig.suptitle('Figure 7 - Side-view trajectories from a 1400 ft ejection at 0, 10, 20 and 30 ft/s wind', fontsize=13, fontweight='bold', y=0.975)
fig.text(0.5, 0.905, 'Numbers at the ground = wind speed (ft/s); darker line = stronger wind.  Wind blows left → right.', ha='center', fontsize=9, color=INK2)
foot(fig)
save(fig, 'Fig7_trajectories.png')

# =====================================================================
# FIG 8  wind-gradient sensitivity
# =====================================================================
fig, ax = plt.subplots(figsize=(12.5, 7.0))
fig.subplots_adjust(left=0.08, right=0.8, top=0.84, bottom=0.27)
for name in DESIGNS:
    c = COL[name]; l, E = prim(name)
    u = np.array(E['alt']['1400']['dist_m_uniform_downwind']) / FT
    p = np.array(E['alt']['1400']['dist_m_powerlaw_downwind']) / FT
    ax.plot(WIND, u, color=c, label=f'{NAME[name]} - uniform wind')
    ax.plot(WIND, p, color=c, ls=(0, (1.5, 2)), label=f'{NAME[name]} - wind grows with height (1/7 power law)')
    endlabel(ax, 30, u[-1], f'{NAME[name]}: {u[-1]:,.0f} ft (uniform)', c)
    endlabel(ax, 30, p[-1], f'{p[-1]:,.0f} ft (gradient)', c)
ax.set_xlim(0, 30); ax.set_ylim(0, None); ax.set_xticks(range(0, 31, 5))
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{v:,.0f}'))
ax.set_xlabel('wind speed measured at ~33 ft (10 m) above ground (ft/s)'); ax.set_ylabel('horizontal distance to landing (ft)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8.2)
fig.suptitle('Figure 8 - Sensitivity: if the 0-30 ft/s is a ground reading, winds aloft are stronger', fontsize=13, fontweight='bold', y=0.975)
fig.text(0.44, 0.9, 'Most likely outcome per design, 1400 ft ejection. Power law W(h) = W₁₀·(h/10 m)^(1/7): about 1.7× the ground wind at 1400 ft,\n'
         'which raises drift by roughly 45-50 %. Time aloft and spin rate are unchanged.', ha='center', fontsize=8.8, color=INK2)
foot(fig)
save(fig, 'Fig8_wind_gradient_sensitivity.png')

# =====================================================================
# FIG 0  summary table
# =====================================================================
fig, ax = plt.subplots(figsize=(15.5, 5.0)); ax.axis('off')
hdr = ['design', 'outcome', 'role', 'mass\n(g)', 'descent rate\n(ft/s)', 'time aloft (s)\n1300 / 1400 / 1500 ft', 'steady rotation',
       'distance (ft), 1400 ft, downwind\nwind 0 / 10 / 20 / 30 ft/s', 'touchdown speed\nat 0 / 30 ft/s (ft/s)']
rows = []; rc = []
for name in DESIGNS:
    for l, E in modes(name):
        A = E['alt']['1400']; d = A['dist_m_uniform_downwind']
        rot = (f"{A['steady_rot_rpm']:,.0f} rpm" if E['kind'] == 'rotor' else 'none (peak pitch\n' + f"{A['peak_rot_dps']:.0f} deg/s at release)")
        vd = A['descent_mps'] / FT; hor = np.array(A['ground_speed_mps_uniform_downwind']) / FT
        rows.append([NAME[name], l, 'most likely' if E['role'] == 'primary' else 'alternate', f"{S[name]['mass_g']:.1f}",
                     f"{vd:.1f}", ' / '.join(f"{E['alt'][a]['time_s']:.0f}" for a in ALTS), rot,
                     ' / '.join(f"{d[i]/FT:,.0f}" for i in (0, 10, 20, 30)),
                     f"{math.hypot(hor[0], vd):.0f} / {math.hypot(hor[30], vd):.0f}"])
        rc.append(COL[name])
tb = ax.table(cellText=rows, colLabels=hdr, loc='center', cellLoc='center', colLoc='center',
              colWidths=[0.12, 0.17, 0.07, 0.05, 0.07, 0.11, 0.1, 0.17, 0.1])
tb.auto_set_font_size(False); tb.set_fontsize(8.6); tb.scale(1, 2.35)
for (i, j), cell in tb.get_celld().items():
    cell.set_edgecolor('#d9d9d9')
    if i == 0: cell.set_text_props(fontweight='bold'); cell.set_facecolor('#f4f4f4')
    elif j == 0: cell.set_facecolor(lighten(rc[i - 1], 0.8))
fig.suptitle('Summary - PL27-SS NIMBUS payload glider descent simulation (uniform wind)', fontsize=13, fontweight='bold', y=0.97)
foot(fig)
save(fig, 'Fig0_summary_table.png')
