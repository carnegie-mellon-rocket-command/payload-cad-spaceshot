"""
PL27-SS NIMBUS payload glider - geometry, mass properties and flight simulation
==============================================================================
Reads the three SolidWorks assemblies directly (cached face tessellation inside
the .SLDASM), builds mass/inertia models, and simulates the descent from the
ejection altitude for 0-30 ft/s wind.

  STRAIGHT   : two straight spars in a V + plastic sheet -> fixed-wing glider
               (longitudinal 3-DOF rigid-body simulation)
  CURVED_3   : two flat semicircular arms (S shape) + D-shaped sails -> autorotating rotor
  CURVED-3D  : same S shape, arms rise ~15 mm toward the tips (coned/helical) -> rotor
               (blade-element / momentum autorotation with spin-up dynamics)

All internal calculations are SI. Plots/reports convert to ft, ft/s, rpm.
Every tunable assumption lives in CONFIG below.
"""
import struct, zlib, os, json, math
import numpy as np
import xml.etree.ElementTree as ET
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import unary_union

FT = 0.3048
G = 9.80665

CONFIG = dict(
    # ---- materials / build ----
    rho_pla=1240.0,            # kg/m^3, PLA filament density
    arm_infill=1.0,            # arms are 1/16"-1/10" thick -> printed essentially solid
    box_shell_t=1.2e-3,        # m, wall/top/bottom shell thickness (3 perimeters x 0.4 mm)
    box_infill=0.20,           # 20 % infill inside the shell
    payload_mass=0.010,        # kg, sensor + battery inside the enclosure (ASSUMED)
    payload_dims=(0.038, 0.015, 0.038),  # m, payload modelled as a uniform block (x, y-up, z)
    film_t=50.8e-6,            # m, Ziploc freezer-bag LDPE ~2 mil
    rho_film=920.0,            # kg/m^3, LDPE
    tape_mass_per_arm=0.25e-3, # kg, tape used to attach film along each arm
    # ---- atmosphere ----
    site_elev_m=0.0,           # launch site elevation above sea level (ISA)
    # ---- section / wing aerodynamics (thin flat sheet, Re ~ 2e4-6e4) ----
    a2d=0.9 * 2 * math.pi,     # 2-D lift-curve slope of thin plate at low Re [1/rad]
    alpha_stall_deg=12.0,      # onset of separation
    stall_width_deg=2.5,       # smoothness of the attached->separated blend
    CN90_blade=1.30,           # normal-force coeff. of a low-AR plate at 90 deg (Hoerner)
    cd0_section=0.040,         # section profile drag incl. film flutter & spar edge
    # glider
    e_oswald=0.80,
    le_suction=0.5,            # fraction of leading-edge suction recovered (0=none, 1=full)
    cd0_wing_extra=0.020,      # film wrinkle/flutter penalty on the glider wing
    CD_box=1.05,               # drag coeff. of the 1.75x1.75x1.0 in block (Hoerner, blunt box)
    Cmq=-2.0,                  # glider pitch-damping derivative (per rad, q*cbar/2V)
    CL_trim=0.45,              # trimmed-case design lift coefficient (just below stall onset)
    SM_trim=0.10,              # trimmed-case static margin (fraction of MAC)
    # rotor
    billow_pitch_deg=-3.0,     # film free edge lifts ~2-3 mm under load -> effective pitch
    rotor_nr=60,               # radial stations
    box_CQ=0.5,                # torque coefficient of the spinning square box
    # ---- mission ----
    h0_ft=[1300.0, 1400.0, 1500.0],
    wind_fts=np.arange(0, 31, 1.0),
    v0_air=2.0,                # m/s initial air-relative speed after ejection (glider)
    powerlaw_exp=1/7, powerlaw_href=10.0,  # optional wind-gradient case (ref. height 10 m)
)


# =====================================================================
# 1. SolidWorks container reader
# =====================================================================
MARK = bytes([0x14, 0, 6, 0, 8, 0])

def _rot(b):
    return bytes(((x << 4) | (x >> 4)) & 0xFF for x in b)

def sw_streams(path):
    data = open(path, 'rb').read()
    idx = []; p = 0
    while True:
        i = data.find(MARK, p)
        if i < 0: break
        idx.append(i); p = i + 1
    out = {}
    for k, i in enumerate(idx):
        _, c, u, nlen = struct.unpack_from('<IIII', data, i + 10)
        if nlen > 2000: continue
        name = _rot(data[i + 26:i + 26 + nlen]).decode('latin-1', 'replace').replace('\x00', '')
        start = i + 26 + nlen; end = idx[k + 1] if k + 1 < len(idx) else len(data)
        try:
            dec = zlib.decompressobj(-15).decompress(data[start:end])
        except Exception:
            continue
        if dec and name not in out:
            out[name] = dec
    return out

def _arrays(b, lo, hi):
    pos = lo; arrs = []
    while pos + 16 <= hi:
        es, tc, fl, cnt = struct.unpack_from('<IIII', b, pos)
        if fl == 2 and es in (1, 2, 4, 8, 12, 16, 24, 36) and 0 < cnt < 10_000_000 and pos + 16 + es * cnt <= hi and tc < 4096:
            arrs.append((pos, es, tc, cnt, b[pos + 16:pos + 16 + es * cnt])); pos += 16 + es * cnt
        else:
            pos += 1
    return arrs

def _body_mesh(b, lo, hi):
    arrs = _arrays(b, lo, hi); tris = []
    for k in range(len(arrs) - 1):
        a, n = arrs[k], arrs[k + 1]
        if a[1] == 12 and n[1] == 12 and a[3] == n[3] and a[2] == 100 and n[2] == 100:
            if k > 0 and arrs[k - 1][1] == 12 and arrs[k - 1][3] == a[3]:
                continue
            V = np.frombuffer(a[4], '<f4').reshape(-1, 3).astype(float)
            N = np.frombuffer(n[4], '<f4').reshape(-1, 3).astype(float)
            strips = None
            for j in range(k - 1, max(-1, k - 4), -1):
                if arrs[j][1] == 4 and arrs[j][2] == 8:
                    s = np.frombuffer(arrs[j][4], '<i4')
                    if s.sum() == len(V) and (s >= 3).all():
                        strips = s; break
            if strips is None: continue
            off = 0
            for L in strips:
                for i in range(L - 2):
                    ii = [off + i, off + i + 1, off + i + 2]; p = V[ii]
                    nr = np.cross(p[1] - p[0], p[2] - p[0])
                    if np.linalg.norm(nr) < 1e-14: continue
                    if np.dot(nr, N[ii].sum(0)) < 0: p = p[[0, 2, 1]]
                    tris.append(p)
                off += L
    return np.array(tris)

def mesh_mass_props(T):
    """Volume, centroid, inertia tensor about centroid (unit density), surface area."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    d = np.einsum('ij,ij->i', a, np.cross(b, c))
    vol = d.sum() / 6.0
    cen = (d[:, None] * (a + b + c)).sum(0) / (24.0 * vol)
    C = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            C[i, j] = (d / 120.0 * (2 * (a[:, i] * a[:, j] + b[:, i] * b[:, j] + c[:, i] * c[:, j])
                       + a[:, i] * b[:, j] + a[:, j] * b[:, i] + a[:, i] * c[:, j] + a[:, j] * c[:, i]
                       + b[:, i] * c[:, j] + b[:, j] * c[:, i])).sum()
    C -= vol * np.outer(cen, cen)
    I = np.trace(C) * np.eye(3) - C
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    return vol, cen, I, area

def load_assembly(path):
    """Return dict with component meshes in assembly (world) coordinates. y = up (normal to wing plane)."""
    st = sw_streams(path)
    tess_name = [k for k in st if k.startswith('FaceTessellations/') and k != 'FaceTessellations/Directory'][0]
    tess = st[tess_name]; dirb = st['FaceTessellations/Directory']
    tree = ET.fromstring(st['swXmlContents/COMPINSTANCETREE'])
    ns = '{http://www.solidworks.com/sw2003/schema}'
    asm = [m for m in tree.iter(ns + 'swModel') if m.get('swBoundingBox')][0]
    comps = [(r.get('swComponentName'), np.array([float(x) for x in r.get('swTransform').split()]).reshape(4, 4))
             for r in asm.iter(ns + 'swReference')]
    # body IDs from directory: the 8 bytes preceding each 'ff fe ff 0b' (stream name) marker
    ids = []
    for m in [i for i in range(len(dirb) - 4) if dirb[i:i + 4] == bytes.fromhex('fffeff0b')]:
        ids.append(dirb[m - 8:m])
    p2 = tess.find(ids[1]) if len(ids) > 1 else -1  # 2nd distinct body (sensor enclosure) starts here
    if p2 <= 0:
        raise ValueError(f'{path}: could not find the enclosure mesh in the cached tessellation')
    wing_local = _body_mesh(tess, 0, p2)
    box_local = _body_mesh(tess, p2, len(tess))
    for nm_, T_ in (('arm', wing_local), ('enclosure', box_local)):
        if len(T_) < 12:
            raise ValueError(f'{path}: no usable {nm_} mesh found')
        v1 = mesh_mass_props(T_)[0]; v2 = mesh_mass_props(T_ + np.array([0.31, -0.27, 0.53]))[0]
        if v1 <= 0 or abs(v1 - v2) > 1e-6 * abs(v1) + 1e-12:
            raise ValueError(f'{path}: {nm_} mesh is not closed (volume {v1*1e6:.3f} vs {v2*1e6:.3f} cm3)')
    parts = []
    for name, M in comps:
        R = M[:3, :3]; t = M[3, :3]
        local = box_local if 'SENSOR' in name else wing_local
        parts.append(dict(name=name, kind='box' if 'SENSOR' in name else 'arm',
                          tris=local @ R + t, R=R, t=t))
    return dict(parts=parts, wing_local=wing_local, box_local=box_local,
                name=os.path.basename(path))


# =====================================================================
# 2. Geometry: pivot, arm centre-lines, lifting surface (film)
# =====================================================================
def _fit_circle(x, z):
    A = np.c_[2 * x, 2 * z, np.ones_like(x)]
    s = np.linalg.lstsq(A, x ** 2 + z ** 2, rcond=None)[0]
    return s[0], s[1], math.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)

def _pivot_hole_local(wing):
    """Locate the pivot hole (small cylinder) in arm-local coords by RANSAC on side faces."""
    n = np.cross(wing[:, 1] - wing[:, 0], wing[:, 2] - wing[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]
    P = wing.mean(1)[np.abs(n[:, 1]) < 0.2]
    rng = np.random.default_rng(0); best = None; bc = 0
    for _ in range(4000):
        i, j, k = rng.choice(len(P), 3, replace=False)
        A = np.array([[2 * P[q, 0], 2 * P[q, 2], 1] for q in (i, j, k)])
        try:
            s = np.linalg.solve(A, [P[q, 0] ** 2 + P[q, 2] ** 2 for q in (i, j, k)])
        except np.linalg.LinAlgError:
            continue
        cx, cz = s[0], s[1]; r = math.sqrt(max(s[2] + cx ** 2 + cz ** 2, 0))
        if not (0.0008 < r < 0.004): continue
        cnt = (np.abs(np.hypot(P[:, 0] - cx, P[:, 2] - cz) - r) < 1e-4).sum()
        if cnt > bc: bc = cnt; best = (cx, cz)
    return np.array(best)

def arm_centerline_local(wing, n=200):
    """Centre-line of the arm from pivot to tip in arm-local coords: array (n,3) x,y_mid,z."""
    P = np.unique(np.round(wing.reshape(-1, 3), 7), axis=0)
    hole = _pivot_hole_local(wing)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    # straight if the plan-view points are nearly collinear
    cov = np.cov(np.c_[x, z].T); ev = np.linalg.eigvalsh(cov)
    if ev[0] / ev[1] < 0.01:
        d = np.linalg.eigh(cov)[1][:, 1]
        s = (x - hole[0]) * d[0] + (z - hole[1]) * d[1]
        if s.max() < -s.min(): d = -d; s = -s
        L = s.max()
        ss = np.linspace(0, L, n)
        ymid = np.interp(ss, np.sort(s), (y.min() + y.max()) / 2 * np.ones_like(s))
        pts = np.c_[hole[0] + ss * d[0], ymid, hole[1] + ss * d[1]]
        width = np.ptp(-(x - hole[0]) * d[1] + (z - hole[1]) * d[0])
        return pts, dict(kind='straight', length=L, width=width, thick=np.ptp(y))
    cx, cz, Rc = _fit_circle(x, z)
    r = np.hypot(x - cx, z - cz)
    ph = np.unwrap(np.arctan2(z - cz, x - cx))
    ph0 = math.atan2(hole[1] - cz, hole[0] - cx)
    # tip = angular extreme farthest from the hole
    rel = (ph - ph0 + np.pi) % (2 * np.pi) - np.pi
    tip_rel = rel[np.argmax(np.abs(rel))]
    sgn = np.sign(tip_rel)
    # trim the square tip end: centre-line ends at the tip face (max |rel|)
    rr = np.linspace(0, tip_rel, n)
    ymid = []
    for q in rr:
        sel = np.abs(((rel - q + np.pi) % (2 * np.pi)) - np.pi) < np.radians(2.5)
        ymid.append((y[sel].min() + y[sel].max()) / 2 if sel.any() else np.nan)
    ymid = np.array(ymid); ymid = np.where(np.isnan(ymid), np.nanmean(ymid), ymid)
    # smooth the mid-surface height along the arc (removes tessellation sampling noise)
    if np.ptp(ymid) > 1e-3:
        u = rr / rr[-1]
        ymid = np.polyval(np.polyfit(u, ymid, 6), u)
    else:
        ymid = np.full_like(ymid, ymid.mean())
    rmid = 0.5 * (np.percentile(r, 1) + np.percentile(r, 99))
    ang = ph0 + rr
    pts = np.c_[cx + rmid * np.cos(ang), ymid, cz + rmid * np.sin(ang)]
    # first point = hole (pivot) lies on the arc
    return pts, dict(kind='arc', radius=rmid, arc_deg=abs(np.degrees(tip_rel)),
                     width=np.percentile(r, 99) - np.percentile(r, 1), thick=None)

def build_geometry(asm):
    """World-frame geometry in a frame centred on the pivot: X,Z plan, Y up."""
    arms = [p for p in asm['parts'] if p['kind'] == 'arm']
    box = [p for p in asm['parts'] if p['kind'] == 'box'][0]
    cl_local, info = arm_centerline_local(asm['wing_local'])
    cls = [cl_local @ a['R'] + a['t'] for a in arms]
    pivot = cls[0][0].copy()
    y_ref = box['tris'][:, :, 1].max()  # top of the box (excluding pins) is ~ film plane at root
    origin = np.array([pivot[0], 0.0, pivot[2]])
    cls = [c - origin for c in cls]
    # arm planform polygons (projected) for the lifting surface
    arm_polys = []
    for a in arms:
        P = (a['tris'] - origin)[:, :, [0, 2]]
        arm_polys.append(unary_union([Polygon(t) for t in P if Polygon(t).area > 1e-12]).buffer(0))
    tips = [c[-1] for c in cls]
    if info['kind'] == 'straight':
        tri = Polygon([(0, 0), (tips[0][0], tips[0][2]), (tips[1][0], tips[1][2])])
        film = tri
        lobes = [tri]
    else:
        lobes = []
        for c in cls:
            ring = [(p[0], p[2]) for p in c] + [(0.0, 0.0)]
            lobes.append(Polygon(ring).buffer(0))
        film = unary_union(lobes)
    lift = unary_union([film] + arm_polys).buffer(0)
    box_tris = box['tris'] - origin
    # body top = y-level of the largest upward-facing horizontal face (pins excluded)
    nrm = np.cross(box_tris[:, 1] - box_tris[:, 0], box_tris[:, 2] - box_tris[:, 0])
    ar = 0.5 * np.linalg.norm(nrm, axis=1); up = nrm[:, 1] / (2 * ar + 1e-18) > 0.99
    lv = np.round(box_tris[up][:, :, 1].mean(1), 5)
    levels = {v: ar[up][lv == v].sum() for v in np.unique(lv)}
    body_top = max(levels, key=levels.get)
    box_body_h = body_top - box_tris[:, :, 1].min()
    return dict(box_body_h=box_body_h, box_body_top=body_top,cls=cls, info=info, film=film, lobes=lobes, lift=lift, arm_polys=arm_polys,
                box_tris=box_tris, arm_tris=[a['tris'] - origin for a in arms], tips=tips,
                box_xz=(box_tris[:, :, 0].min(), box_tris[:, :, 0].max(), box_tris[:, :, 2].min(), box_tris[:, :, 2].max()),
                box_top=box_tris[:, :, 1].max())


# =====================================================================
# 3. Mass properties
# =====================================================================
def _poly_grid(poly, h=0.5e-3):
    minx, minz, maxx, maxz = poly.bounds
    xs = np.arange(minx + h / 2, maxx, h); zs = np.arange(minz + h / 2, maxz, h)
    X, Z = np.meshgrid(xs, zs)
    from shapely import contains_xy
    m = contains_xy(poly, X.ravel(), Z.ravel())
    return X.ravel()[m], Z.ravel()[m], h * h

def _point_inertia(m, r):
    r = np.asarray(r); return m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))

def mass_model(geo, cfg=CONFIG, cg_override=None):
    items = []
    rho = cfg['rho_pla']
    # arms
    for k, T in enumerate(geo['arm_tris']):
        v, c, Iu, A = mesh_mass_props(T)
        m = rho * cfg['arm_infill'] * v + cfg['tape_mass_per_arm']
        items.append(dict(name=f'arm {k+1} (PLA + tape)', m=m, c=c, I=Iu * (m / v), vol=v))
    # enclosure
    v, c, Iu, A = mesh_mass_props(geo['box_tris'])
    v_shell = min(A * cfg['box_shell_t'], v)
    m_box = rho * (v_shell + cfg['box_infill'] * (v - v_shell))
    items.append(dict(name='sensor enclosure (PLA, shell+infill)', m=m_box, c=c, I=Iu * (m_box / v), vol=v,
                      area=A, v_shell=v_shell))
    # payload block, centred in the enclosure footprint, resting on the floor
    bx0, bx1, bz0, bz1 = geo['box_xz']
    a, hgt, b = cfg['payload_dims']; mp = cfg['payload_mass']
    cp = np.array([(bx0 + bx1) / 2, cfg['box_shell_t'] + hgt / 2 + geo['box_tris'][:, :, 1].min(), (bz0 + bz1) / 2])
    Ip = mp / 12 * np.diag([hgt ** 2 + b ** 2, a ** 2 + b ** 2, a ** 2 + hgt ** 2])
    items.append(dict(name='sensor payload (assumed)', m=mp, c=cp, I=Ip))
    # film (lamina) on top of the arms
    X, Z, dA = _poly_grid(geo['film'])
    sig = cfg['film_t'] * cfg['rho_film']
    mf = sig * dA * len(X)
    yfilm = geo['box_top'] + 0.003
    P = np.c_[X, np.full_like(X, yfilm), Z]
    cf = P.mean(0); d = P - cf
    If = sig * dA * (np.sum(d ** 2) * np.eye(3) - d.T @ d)
    items.append(dict(name='Ziploc film sail', m=mf, c=cf, I=If, area=dA * len(X)))
    M = sum(i['m'] for i in items)
    cg = sum(i['m'] * i['c'] for i in items) / M
    I = np.zeros((3, 3))
    for i in items:
        I += i['I'] + _point_inertia(i['m'], i['c'] - cg)
    w, V = np.linalg.eigh(I)
    return dict(items=items, m=M, cg=cg, I=I, Ip=w, Iaxes=V)


# =====================================================================
# 4. Atmosphere, wind, section aerodynamics
# =====================================================================
def isa_rho(h_agl, cfg=CONFIG):
    z = h_agl + cfg['site_elev_m']
    T = 288.15 - 0.0065 * z
    return 1.225 * (T / 288.15) ** 4.2559

NU = 1.48e-5

def wind_at(h, W0, profile, cfg=CONFIG):
    if profile == 'uniform':
        return W0 * np.ones_like(np.asarray(h, float))
    hh = np.maximum(np.asarray(h, float), 0.5)
    return W0 * (hh / cfg['powerlaw_href']) ** cfg['powerlaw_exp']

def _stall_blend(alpha, cfg):
    a = np.abs(alpha)
    return 1.0 / (1.0 + np.exp((a - np.radians(cfg['alpha_stall_deg'])) / np.radians(cfg['stall_width_deg'])))

def section_coeffs(alpha, cfg=CONFIG):
    """Thin flat sheet, any angle of attack (-pi..pi). Returns CL, CD (2-D)."""
    alpha = (alpha + np.pi) % (2 * np.pi) - np.pi
    f = _stall_blend(alpha, cfg)
    s = np.sin(alpha)
    cn_att = cfg['a2d'] * s
    cn_sep = cfg['CN90_blade'] * s / (0.56 + 0.44 * np.abs(s))   # Lindenburg flat-plate fit
    cn = f * cn_att + (1 - f) * cn_sep
    ct_suction = cfg['le_suction'] * f * cn_att * np.tan(np.clip(alpha, -0.6, 0.6))  # LE suction (attached flow)
    CL = cn * np.cos(alpha) + ct_suction * np.sin(alpha)
    CD = cn * np.sin(alpha) - ct_suction * np.cos(alpha) + cfg['cd0_section']
    CD = np.maximum(CD, cfg['cd0_section'])
    return CL, CD


# =====================================================================
# 5. STRAIGHT design: fixed-wing glider (longitudinal 3-DOF)
# =====================================================================
def glider_geometry(geo):
    t1, t2 = geo['tips']
    bis = np.array([t1[0] + t2[0], t1[2] + t2[2]]); bis /= np.linalg.norm(bis)   # aft direction
    lat = np.array([-bis[1], bis[0]])
    poly = geo['lift']
    X, Z, dA = _poly_grid(poly, 0.4e-3)
    xl = X * bis[0] + Z * bis[1]          # aft of apex
    yl = X * lat[0] + Z * lat[1]          # spanwise
    S = dA * len(X)
    b = yl.max() - yl.min()
    # chord distribution c(y) and MAC
    ys = np.linspace(yl.min(), yl.max(), 201); cy = []; xle = []
    for k in range(200):
        sel = (yl >= ys[k]) & (yl < ys[k + 1])
        cy.append(np.ptp(xl[sel]) if sel.sum() > 2 else 0.0); xle.append(xl[sel].min() if sel.sum() > 2 else 0.0)
    cy = np.array(cy); xle = np.array(xle); dy = ys[1] - ys[0]
    mac = (cy ** 2).sum() * dy / S
    x_le_mac = (xle * cy).sum() / cy.sum()      # area-weighted MAC leading-edge station
    half = math.radians(0.5 * math.degrees(math.acos(np.dot(
        np.array([t1[0], t1[2]]) / np.hypot(t1[0], t1[2]), np.array([t2[0], t2[2]]) / np.hypot(t2[0], t2[2])))))
    lam_le = math.pi / 2 - half
    AR = b ** 2 / S
    tan_c2 = math.tan(lam_le) - 2.0 / AR
    kappa = CONFIG['a2d'] / (2 * math.pi)
    CLa = 2 * math.pi * AR / (2 + math.sqrt(AR ** 2 / kappa ** 2 * (1 + tan_c2 ** 2) + 4))  # Helmbold/DATCOM
    x_ac = x_le_mac + 0.25 * mac
    x_centroid = xl.mean()
    c_root = np.ptp(xl[np.abs(yl) < 1e-3]) if (np.abs(yl) < 1e-3).any() else cy.max()
    return dict(S=S, b=b, AR=AR, mac=mac, x_ac=x_ac, x_centroid=x_centroid, CLa=CLa, sweep_le=math.degrees(lam_le),
                vee_deg=math.degrees(2 * half), bis=bis, lat=lat, c_root=c_root, x_le_mac=x_le_mac)

def glider_coeffs(alpha, gg, cfg, box_area, S):
    """3-D wing + box. Returns CL, CD, CN, x_cp_fraction_shift (0 attached ... 1 separated)."""
    f = _stall_blend(alpha, cfg)
    s = np.sin(alpha); c = np.cos(alpha)
    cn_att = gg['CLa'] * s * c
    cn_sep = cfg['CN90_blade'] * s / (0.56 + 0.44 * abs(s))
    CN = f * cn_att + (1 - f) * cn_sep
    CL = CN * c
    CDi_nosuct = CN * s
    CDi_suct = CL ** 2 / (math.pi * cfg['e_oswald'] * gg['AR'])
    k = cfg['le_suction'] * f
    re_c = 8.0 * gg['mac'] / NU
    cd_f = 2 * 1.328 / math.sqrt(re_c)            # laminar skin friction, both sides
    CD0 = cd_f + cfg['cd0_wing_extra'] + cfg['CD_box'] * box_area / S
    CD = CD0 + (1 - k) * CDi_nosuct + k * CDi_suct
    CL = CL  # lift is normal-force based; suction only changes drag
    return CL, CD, CN, 1 - f, CD0

def simulate_glider(geo, mp, cfg=CONFIG, trimmed=True, h0=1400 * FT, t_end=900.0):
    gg = glider_geometry(geo)
    S = gg['S']; cbar = gg['mac']; m = mp['m']
    # CG along the aft (bisector) axis from the apex
    x_cg_asdrawn = mp['cg'][0] * gg['bis'][0] + mp['cg'][2] * gg['bis'][1]
    # pitch inertia about lateral axis
    lat3 = np.array([gg['lat'][0], 0, gg['lat'][1]])
    Iyy = float(lat3 @ mp['I'] @ lat3)
    bx0, bx1, bz0, bz1 = geo['box_xz']
    box_area = (bx1 - bx0) * geo['box_body_h'] + 2 * 0.00635 * (geo['box_top'] - geo['box_body_top'])  # front face + 2 pins
    if trimmed:
        x_cg = gg['x_ac'] - cfg['SM_trim'] * cbar
        # Cm0 (reflex) so that Cm=0 at CL_trim
        a_tr = brentq(lambda a: glider_coeffs(a, gg, cfg, box_area, S)[0] - cfg['CL_trim'], 0.0, math.radians(11))
        _, _, CN_tr, sep_tr, _ = glider_coeffs(a_tr, gg, cfg, box_area, S)
        x_cp_tr = gg['x_ac'] + sep_tr * (gg['x_centroid'] - gg['x_ac'])
        Cm0 = (x_cp_tr - x_cg) / cbar * CN_tr         # reflex needed so Cm = 0 at CL_trim
    else:
        x_cg = x_cg_asdrawn; Cm0 = 0.0; a_tr = None
    SM = (gg['x_ac'] - x_cg) / cbar

    def rhs(t, y):
        x, h, vx, vz, th, q = y                 # vx fwd, vz up (air-mass frame); th pitch (nose up +)
        rho = isa_rho(max(h, 0))
        V = math.hypot(vx, vz) + 1e-9
        gamma = math.atan2(vz, vx)
        alpha = (th - gamma + math.pi) % (2 * math.pi) - math.pi
        CL, CD, CN, sep, _ = glider_coeffs(alpha, gg, cfg, box_area, S)
        qd = 0.5 * rho * V * V
        L = qd * S * CL; D = qd * S * CD
        # forces in air-mass frame: drag opposite velocity, lift perpendicular (rotated +90deg)
        ux, uz = vx / V, vz / V
        Fx = -D * ux - L * uz
        Fz = -D * uz + L * ux - m * G
        # centre of pressure moves from AC to planform centroid as flow separates
        x_cp = gg['x_ac'] + sep * (gg['x_centroid'] - gg['x_ac'])
        Cm = Cm0 - (x_cp - x_cg) / cbar * CN + cfg['Cmq'] * q * cbar / (2 * max(V, 1.0))
        M = qd * S * cbar * Cm
        return [vx, vz, Fx / m, Fz / m, q, M / Iyy]

    def ground(t, y): return y[1]
    ground.terminal = True; ground.direction = -1
    y0 = [0.0, h0, cfg['v0_air'], 0.0, 0.0, 0.0]
    sol = solve_ivp(rhs, (0, t_end), y0, events=ground, max_step=0.05, rtol=1e-7, atol=1e-9, dense_output=False)
    t = sol.t; Y = sol.y
    V = np.hypot(Y[2], Y[3])
    gamma = np.arctan2(Y[3], Y[2]); alpha = Y[4] - gamma
    return dict(t=t, x=Y[0], h=Y[1], vx=Y[2], vz=Y[3], theta=Y[4], q=Y[5], V=V, alpha=alpha,
                gg=gg, x_cg=x_cg, x_cg_asdrawn=x_cg_asdrawn, SM=SM, SM_asdrawn=(gg['x_ac'] - x_cg_asdrawn) / cbar,
                Cm0=Cm0, alpha_trim=a_tr, Iyy=Iyy, box_area=box_area, trimmed=trimmed, mass=m)


# =====================================================================
# 6. CURVED designs: autorotating rotor (BEMT + empirical inflow)
# =====================================================================
def rotor_geometry(geo, cfg=CONFIG, hub_cut=None):
    poly = geo['lift']
    X, Z, dA = _poly_grid(poly, 0.4e-3)
    r = np.hypot(X, Z)
    R = r.max()
    bx0, bx1, bz0, bz1 = geo['box_xz']
    r_hub = hub_cut if hub_cut is not None else 0.5 * min(bx1 - bx0, bz1 - bz0)
    edges = np.linspace(r_hub, R, cfg['rotor_nr'] + 1)
    rc = 0.5 * (edges[1:] + edges[:-1]); dr = edges[1] - edges[0]
    area_r = np.histogram(r, bins=edges)[0] * dA
    chord = area_r / dr                              # total chord (all blades) at radius r
    # geometric pitch from 3-D arm height: spar point vs free-edge point at same radius
    theta_g = np.zeros_like(rc)
    for c in geo['cls']:
        rr = np.hypot(c[:, 0], c[:, 2]); hs = c[:, 1]
        tip = c[-1]; Rt = np.hypot(tip[0], tip[2])
        h_piv = c[0, 1]
        th_k = np.zeros_like(rc)
        order = np.argsort(rr)
        for i, R_ in enumerate(rc):
            if R_ > Rt: th_k[i] = th_k[i - 1] if i else 0; continue
            # spar crossing (first crossing going out along the arm)
            j = np.argmax(rr >= R_) if (rr >= R_).any() else len(rr) - 1
            h_s = hs[j]; ps = c[j, [0, 2]]
            h_e = h_piv + (tip[1] - h_piv) * R_ / Rt
            pe = np.array([tip[0], tip[2]]) * R_ / Rt
            ang = abs(math.atan2(ps[0] * pe[1] - ps[1] * pe[0], ps @ pe))
            cl = max(R_ * ang, 0.010)              # floor at 10 mm so the tip does not blow up
            th_k[i] = math.atan2(h_s - h_e, cl)     # + : spar (leading edge) higher than free edge
        theta_g += th_k / len(geo['cls'])
    sigma = (chord * dr).sum() / (math.pi * R ** 2)
    return dict(r=rc, dr=dr, chord=chord, theta_geom=theta_g, R=R, r_hub=r_hub, A=math.pi * R ** 2,
                sigma=sigma, S_blade=(chord * dr).sum())

def _vi_ratio(x):
    """Induced velocity / hover induced velocity vs climb ratio x = Vc/vh (descent negative). Leishman."""
    if x >= 0:
        return -x / 2 + math.sqrt(x * x / 4 + 1)
    poly = lambda x: 1.15 - 1.125 * x - 1.372 * x ** 2 - 1.718 * x ** 3 - 0.655 * x ** 4
    wbs = lambda x: -x / 2 - math.sqrt(max(x * x / 4 - 1, 0))
    if x > -2.0:
        return poly(x)
    if x > -2.5:
        return wbs(x) + (poly(-2.0) - wbs(-2.0)) * (x + 2.5) / 0.5
    return wbs(x)

class Rotor:
    def __init__(self, rg, theta, cfg=CONFIG):
        self.rg = rg; self.theta = theta; self.cfg = cfg

    def blade_loads(self, w, vi, Om, rho):
        rg = self.rg
        Up = w - vi                              # upward flow through disk (rotor frame)
        Ut = Om * rg['r']
        W2 = Up ** 2 + Ut ** 2
        phi = np.arctan2(Up, Ut)
        alpha = phi + self.theta
        CL, CD = section_coeffs(alpha, self.cfg)
        qd = 0.5 * rho * W2 * rg['chord'] * rg['dr']
        dT = qd * (CL * np.cos(phi) + CD * np.sin(phi))
        dQ = qd * (CL * np.sin(phi) - CD * np.cos(phi)) * rg['r']
        return dT.sum(), dQ.sum()

    def loads(self, w, Om, rho):
        """Solve uniform inflow consistent with thrust. w = descent speed (+down)."""
        A = self.rg['A']
        def g(T):
            vh = math.sqrt(max(T, 0) / (2 * rho * A))
            vi = 0.0 if vh < 1e-9 else vh * _vi_ratio(-w / vh)
            return self.blade_loads(w, vi, Om, rho)[0] - T
        T0, _ = self.blade_loads(w, 0.0, Om, rho)
        if T0 <= 0:
            return T0, self.blade_loads(w, 0.0, Om, rho)[1], 0.0
        T = brentq(g, 0.0, T0 * 1.0000001 + 1e-9, xtol=1e-10)
        vh = math.sqrt(T / (2 * rho * A)); vi = vh * _vi_ratio(-w / vh) if vh > 1e-9 else 0
        Tq = self.blade_loads(w, vi, Om, rho)
        return Tq[0], Tq[1], vi

def rotor_parasitic(Om, rho, geo, cfg=CONFIG):
    """Torque resisting rotation of the square box: Q = 1/2 rho (Om a)^2 * C_Q * (4 a h) * a,
    a = half side, h = box height (side-face area 4*(2a)*h/2 effective)."""
    bx0, bx1, bz0, bz1 = geo['box_xz']
    hb = geo['box_body_h']
    a = 0.5 * (bx1 - bx0)
    return 0.5 * rho * (Om * a) ** 2 * np.sign(Om) * cfg['box_CQ'] * (4 * a * hb) * a

def simulate_rotor(geo, mp, cfg=CONFIG, h0=1400 * FT, Om0=0.0, t_end=900.0, lock_spin=False):
    rg = rotor_geometry(geo, cfg)
    th = rg['theta_geom'] + math.radians(cfg['billow_pitch_deg'])
    # choose spin direction that self-starts: test torque at small spin in each sense
    m = mp['m']; Izz = mp['I'][1, 1]
    rho0 = isa_rho(h0)
    rot_a = Rotor(rg, th, cfg); rot_b = Rotor(rg, -th, cfg)
    w_test = 4.0
    Qa = rot_a.loads(w_test, 0.5, rho0)[1]; Qb = rot_b.loads(w_test, 0.5, rho0)[1]
    rot = rot_a if Qa >= Qb else rot_b
    direction = 'arm (spar) leading' if Qa >= Qb else 'film free-edge leading'
    bx0, bx1, bz0, bz1 = geo['box_xz']
    A_box_bottom = (bx1 - bx0) * (bz1 - bz0)

    def rhs(t, y):
        h, w, Om = y
        rho = isa_rho(max(h, 0))
        T, Q, vi = rot.loads(w, Om, rho)
        Dbox = 0.5 * rho * w * abs(w) * cfg['CD_box'] * A_box_bottom
        dw = G - (T + Dbox) / m
        dOm = 0.0 if lock_spin else (Q - rotor_parasitic(Om, rho, geo)) / Izz
        return [-w, dw, dOm]

    def ground(t, y): return y[0]
    ground.terminal = True; ground.direction = -1
    sol = solve_ivp(rhs, (0, t_end), [h0, 0.0, Om0], events=ground, max_step=0.05, rtol=1e-6, atol=1e-8)
    t = sol.t; h, w, Om = sol.y
    # steady equilibrium at mid-altitude
    rho_m = isa_rho(h0 / 2)
    def eqs(z):
        w_, Om_ = z
        T, Q, _ = rot.loads(w_, Om_, rho_m)
        Dbox = 0.5 * rho_m * w_ ** 2 * cfg['CD_box'] * A_box_bottom
        return [(T + Dbox) / (m * G) - 1, (Q - rotor_parasitic(Om_, rho_m, geo)) / (0.5 * rho_m * w_ ** 2 * rg['A'] * rg['R'])]
    if lock_spin:
        w_ss = brentq(lambda w_: (rot.loads(w_, Om0, rho_m)[0] + 0.5 * rho_m * w_ ** 2 * cfg['CD_box'] * A_box_bottom) / (m * G) - 1, 0.5, 40)
        Om_ss = Om0
    else:
        w_ss, Om_ss = fsolve(eqs, [w[-1], Om[-1]], xtol=1e-12)
    T_ss, Q_ss, vi_ss = rot.loads(w_ss, Om_ss, rho_m)
    CDdisk = m * G / (0.5 * rho_m * w_ss ** 2 * rg['A'])
    vh = math.sqrt(T_ss / (2 * rho_m * rg['A']))
    return dict(t=t, h=h, w=w, Om=Om, rg=rg, theta=rot.theta, direction=direction, Izz=Izz, mass=m,
                w_ss=w_ss, Om_ss=Om_ss, vi_ss=vi_ss, CD_disk=CDdisk, vh=vh, A_box_bottom=A_box_bottom,
                tsr=Om_ss * rg['R'] / w_ss)

def flat_fall_speed(geo, mp, cfg=CONFIG, rho=1.2):
    """Bound: rotor fails to spin and falls flat like a plate (sails + box)."""
    S = geo['lift'].area
    bx0, bx1, bz0, bz1 = geo['box_xz']
    CDA = cfg['CN90_blade'] * S + cfg['CD_box'] * (bx1 - bx0) * (bz1 - bz0)
    return math.sqrt(2 * mp['m'] * G / (rho * CDA))


# =====================================================================
# 7. Wind post-processing (exact for a uniform wind in the air-mass frame)
# =====================================================================
def drift(t, h, W0, profile):
    Wh = wind_at(h, W0, profile)
    return np.concatenate([[0], np.cumsum(0.5 * (Wh[1:] + Wh[:-1]) * np.diff(t))])

def ground_track(t, x_air, h, W0, heading_deg, profile='uniform'):
    """heading 0 = gliding downwind, 90 = crosswind, 180 = into wind."""
    dw = drift(t, h, W0, profile)
    ps = math.radians(heading_deg)
    gx = x_air * math.cos(ps) + dw
    gy = x_air * math.sin(ps)
    return gx, gy
