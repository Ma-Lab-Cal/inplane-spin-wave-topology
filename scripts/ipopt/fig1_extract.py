"""Data for the paper's Fig. 1 (2026-10-30): reads the raw FDFD guide scans of runs/paper/fig1/raw (fig1_guides.py,
fv_lead_scan.py; jobs fig1_a / fig1_b), the multi-mode film check runs/paper/fig1/pssw_check.json (pssw_twomode.py) and the
350 nm orientation scan, and writes runs/paper/fig1/fig1_data.json with everything the figure builder draws:
  film      analytic single-mode Kalinikos-Slavin curves (FV 200 mT; in-plane 150 mT along / across M), contours, regimes vs B
  guides    per width and geometry: the n = 1 guided branch f(k) (points + the band-edge / dip points), band edges
  angles    350 nm guide at bias angle psi (5 deg steps): every incident propagating centre-weighted wave (C3 contours)
  fieldmap  350 nm guide vs field: BV dip, BV k = 0 edge, DE band bottom (n = 1, bulk); FV 350 nm band bottom
Wave selection: incident (Im k <= +0.02/um, i.e. decaying along the energy flow +x), propagating (|Im k| < 0.25/um and
|Im k| < 0.3 |Re k|), launched share >= 0.02, n = 1 width mode = the transverse profile of the out-of-plane
component has its amplitude at the guide centre >= 0.4 of its maximum and no opposite-sign lobe stronger than 0.5 of the centre
value, except at the outer 10 % of the width (<= 0.7): the DE guides' n = 1 wave can have antiphase edges (-0.3 to -0.56), which a
plain node count would reject, whereas the n = 3 side lobes (BV-like, below n = 1 in DE guides) sit ~w/3 from the centre.
Band points: BV dip from a linear fit of (k_ex - |k_dip|)^2 vs f on the lowest 4 frequencies with both waves; k = 0 edges from
f = c0 + c1 |k| + c2 k^2 fitted on the 4 points with |k| < KEDGE nearest the edge (linear if fewer).
Usage: python fig1_extract.py   (CPU; paths fixed below)"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "runs/paper/fig1")
RAW = os.path.join(OUT, "raw")
sys.path.insert(0, HERE)
import pssw_twomode as PT  # noqa: E402  (KS single-mode closed form + constants)

MU0, GAMMA, MS, D, LAM, FM = PT.MU0, PT.GAMMA, PT.MS, PT.D, PT.LAM, PT.FM
KEDGE = 6.0


# ----------------------------------------------------------------------------------------------- analytic film
def ks(kx, ky, B):
    return PT.ks_single(np.asarray(kx, float), np.asarray(ky, float), B)


def fv_film(k, B):
    """forward-volume film (M || z), single-mode KS: f^2 = fe (fe + fM P), fe = fH - fM + fM l k^2  (GHz)"""
    k = np.asarray(k, float) + 1e-3
    fH = GAMMA * B / (2 * math.pi) / 1e9
    P = 1 - (1 - np.exp(-k * D)) / (k * D)
    fe = fH - FM + FM * LAM * k ** 2
    return np.sqrt(fe * (fe + FM * P))


def film_regimes(B):
    """(f_min, k_min /um, FMR, f_convex) of the in-plane film (as transition_report.film_regimes)"""
    k = np.linspace(1e3, 80e6, 40001)
    fb = ks(k, 0 * k, B)
    i = int(np.argmin(fb))
    fm = float(ks(0.0, 1e3, B))
    fc = PT.f_convex(lambda a, b, c: ks(a, b, c), B, fm + 1e-3, fm + 20)
    return float(fb[i]), k[i] / 1e6, fm, fc


def contours(fn, f, kmax=70.0, n=1001):
    import contourpy
    ks_ = np.linspace(-kmax, kmax, n) * 1e6
    KX, KY = np.meshgrid(ks_, ks_, indexing="ij")
    return [(p / 1e6).round(3).tolist() for p in contourpy.contour_generator(KX, KY, fn(KX, KY)).lines(f)]


def film_block():
    k = np.linspace(0, 50e6, 1001)
    out = {"k": (k / 1e6).round(4).tolist(),
           "fv200": fv_film(k, 0.2).round(5).tolist(),
           "ip150_par": ks(k, 0 * k, 0.15).round(5).tolist(),          # k || M (BV)
           "ip150_perp": ks(0 * k, k, 0.15).round(5).tolist()}         # k _|_ M (DE)
    fmin, kmin, fmr, fc = film_regimes(0.15)
    out["ip150"] = {"f_min": fmin, "k_min": kmin, "FMR": fmr, "f_convex": fc,
                    "phi_c_deg": math.degrees(math.atan(math.sqrt(0.15 / (MU0 * MS))))}
    out["fv200_bottom"] = float(fv_film(0.0, 0.2))
    # isofrequency contours
    out["C1"] = {f"{f:.2f}": float(np.interp(f, fv_film(k, 0.2), k / 1e6)) for f in (1.0, 1.5, 2.0, 2.6, 3.2)}
    out["C2"] = {f"{f:.3f}": contours(lambda a, b: ks(a, b, 0.15), f) for f in (5.9, 6.0, 6.1, fmr, 6.6, 6.8, 7.2, 8.6)}
    # regimes vs field (D2) and the FV band bottom (D1)
    Bs = np.linspace(0.002, 0.2, 100)
    R = np.array([film_regimes(b) for b in Bs])
    out["regimes"] = {"B_mT": (Bs * 1e3).round(3).tolist(), "f_min": R[:, 0].round(5).tolist(), "k_min": R[:, 1].round(4).tolist(),
                      "FMR": R[:, 2].round(5).tolist(), "f_convex": R[:, 3].round(5).tolist()}
    return out


# ----------------------------------------------------------------------------------------------- guide scans
def antinode_ratio(m):
    """most negative lobe of the transverse profile (out-of-plane component if stored) relative to the centre value, signed so
    that the centre is positive: ~0 for a clean n = 1 profile, about -0.3 for the DE guides' n = 1 wave whose edges oscillate in
    antiphase (low edge field, hybridisation with the edge mode), about -1 for n = 3 (side lobes as strong as the centre)"""
    p = np.asarray(m.get("prof2", m.get("prof1", [])), float)
    if p.size < 4:
        return None, None
    c = p[(p.size - 1) // 2: p.size // 2 + 1].mean()
    if c == 0:
        return -1.0, 0.5
    q = p * np.sign(c) / np.abs(p).max()
    j = int(np.argmin(q))
    return float(q[j] / max(q[(p.size - 1) // 2: p.size // 2 + 1].mean(), 1e-9)), min(j, p.size - 1 - j) / (p.size - 1)


def waves(rec_f, n1_only=True):
    """incident propagating waves of one frequency record -> list of (k_re /um, pw, nodes, centre)"""
    out = []
    for m in rec_f["modes"]:
        kr, ki = m["k_re"] / 1e6, m["k_im"] / 1e6
        if ki > 0.02 or abs(ki) > 0.25 or abs(ki) > 0.3 * abs(kr) or m["pw"] < 0.02:
            continue
        nodes = m.get("nodes2", m["nodes"])
        ar, um = antinode_ratio(m)
        # n = 1: no strong opposite lobe, or a moderate one only at the very edges (antiphase edges); n = 3 lobes sit at |u| ~ w/3
        n1 = (nodes == 0) if ar is None else (ar > -0.5 or (ar > -0.7 and um <= 0.1))
        if n1_only and (not n1 or m["centre"] < 0.4):
            continue
        out.append((kr, m["pw"], nodes, m["centre"]))
    return out


def lin_root(f, k):
    """f at k = 0 from f(k) = c0 + c1 k + c2 k^2 on the (up to 4) points nearest k = 0 (linear for 2-3 points): the guided
    band is even in k (quadratic at the edge) but follows the film's linear-in-|k| dipolar slope in wide guides"""
    deg = 2 if len(k) >= 4 else 1
    return float(np.polyval(np.polyfit(k, f, deg), 0.0))


def guide_branches(rec, kind):
    """kind 'bv': dipolar (backward, k<0) + exchange (forward) n = 1 waves; 'fw': one forward n = 1 branch (DE / FV).
    Returns dict with point lists and band points."""
    pts = {"dip": [], "ex": [], "fw": []}
    for r in rec["n1"]:
        f = r["f"] / 1e9
        if r.get("resid", 0) > 0.05:
            continue
        ws = waves(r)
        if kind == "bv":
            b = [w for w in ws if w[0] < 0]
            e = [w for w in ws if w[0] > 0]
            if b:
                pts["dip"].append((f, abs(max(b, key=lambda w: w[1])[0])))
            if e:
                # the exchange partner: the forward n = 1 wave of largest share
                pts["ex"].append((f, max(e, key=lambda w: w[1])[0]))
        else:
            e = [w for w in ws if w[0] > 0]
            if e:
                pts["fw"].append((f, min(e, key=lambda w: w[0])[0]))      # lowest-k forward n = 1 wave (the band)
    res = {k: sorted(v) for k, v in pts.items() if v}
    if kind == "bv" and "dip" in res and "ex" in res:
        D_ = dict(res["dip"]); E_ = dict(res["ex"])
        both = sorted(f for f in D_ if f in E_)
        # dip: (k_ex - k_dip)^2 linear in f on the lowest 4 frequencies with both waves (and the gap still closing)
        lo = both[:4]
        if len(lo) >= 3:
            g2 = [(E_[f] - D_[f]) ** 2 for f in lo]
            a, b = np.polyfit(g2, lo, 1)
            km = np.polyfit(lo, [(E_[f] + D_[f]) / 2 for f in lo], 1)
            res["f_dip"] = float(b)
            res["k_dip"] = float(np.polyval(km, b))
        # k = 0 edge of the dipolar branch
        near = [(f, k) for f, k in res["dip"] if k < KEDGE]
        near = sorted(near, key=lambda p: p[1])[:4]
        if len(near) >= 2:
            res["f_edge"] = lin_root([p[0] for p in near], [p[1] for p in near])
    if kind == "fw" and "fw" in res:
        near = [(f, k) for f, k in res["fw"] if k < KEDGE]
        near = sorted(near, key=lambda p: p[1])[:4]
        if len(near) >= 2:
            res["f_edge"] = lin_root([p[0] for p in near], [p[1] for p in near])
    for k in ("Hint_mT",):
        if k in rec:
            h = rec[k]
            res["Hint_edge_centre"] = [h[0], h[len(h) // 2]]
    for k in ("eq_res", "eig_top", "th_centre_deg", "th_edge_deg", "eq_from"):
        if k in rec:
            res[k] = rec[k]
    return res


def load(name):
    p = os.path.join(RAW, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def guides_block():
    g = {}
    for W in (100, 50, 35, 20):
        d = load(f"ipB_w{W}.json")
        if "bv_0.15" in d:
            g[f"bv_w{W}"] = guide_branches(d["bv_0.15"], "bv")
        if "de_0.15" in d:
            g[f"de_w{W}"] = guide_branches(d["de_0.15"], "fw")
        d = load(f"fv_w{W}.json")
        if "fv_0.2" in d:
            g[f"fv_w{W}"] = guide_branches(d["fv_0.2"], "fw")
    for key, v in g.items():
        print(f"  {key}: " + ", ".join(f"{k} {v[k]:.4f}" for k in ("f_dip", "k_dip", "f_edge") if k in v)
              + (f"  H_int edge/centre {v['Hint_edge_centre'][0]:.1f}/{v['Hint_edge_centre'][1]:.1f} mT" if "Hint_edge_centre" in v else ""))
    return g


def angles_block():
    d = load("ipC_w35.json")
    out = {}
    for key, rec in d.items():
        geom = key.split("_")[0]
        psi = 0.0 if geom == "bv" else 90.0 if geom == "de" else abs(float(geom[1:]))
        rows = []
        for r in rec["n1"]:
            if r.get("resid", 0) > 0.05:
                continue
            # oblique guides are asymmetric (tilted m), so node counts do not identify n = 1 there: keep every incident,
            # propagating, centre-weighted wave (edge modes excluded by centre >= 0.4), share >= 0.05, with its node count
            rows.append({"f": round(r["f"] / 1e9, 4), "w": [(round(w[0], 3), round(w[1], 3), w[2]) for w in waves(r, n1_only=False)
                                                           if w[3] >= 0.4 and w[1] >= 0.05]})
        out[f"{psi:g}"] = {"rows": rows, "th_centre_deg": rec.get("th_centre_deg"), "Hint_edge_centre":
                           [rec["Hint_mT"][0], rec["Hint_mT"][len(rec["Hint_mT"]) // 2]]}
    return out


def fieldmap_block():
    d = load("ipD_w35.json")
    out = {"bv": {}, "de": {}, "fv": {}}
    out["de_lowB"] = {}
    out["unconverged"] = {}
    for key, rec in d.items():
        geom, B = key.split("_")
        if rec.get("eq_res", 0.0) > 1e-6:
            # no equilibrium near the start state (cross-field guide at 40/50 mT): the across state is not a minimum, so the
            # scan is meaningless; keep only the diagnostics
            out["unconverged"][key] = {"eq_res": rec["eq_res"], "eig_top": rec.get("eig_top"), "tilt_window_deg": rec.get("tilt_window_deg")}
            continue
        if geom == "de" and abs(rec.get("th_centre_deg", 90.0)) < 45.0:
            # cross-field guide below its saturation field: m stays along the guide, the waves are BV-like (dip + k = 0 edge)
            out["de_lowB"][B] = guide_branches(rec, "bv")
            continue
        out[geom][B] = guide_branches(rec, "bv" if geom == "bv" else "fw")
    for W, name in ((35, "ipB_w35.json"),):                         # 150 mT from the row-B scan (untapered, saturated)
        dd = load(name)
        for geom in ("bv", "de"):
            if f"{geom}_0.15" in dd:
                out[geom]["0.15"] = guide_branches(dd[f"{geom}_0.15"], "bv" if geom == "bv" else "fw")
    dd = load("fv_w35_B.json")
    for key, rec in dd.items():
        out["fv"][key.split("_")[1]] = guide_branches(rec, "fw")
    dd = load("fv_w35.json")
    if "fv_0.2" in dd:
        out["fv"]["0.2"] = guide_branches(dd["fv_0.2"], "fw")
    # saturation field of the cross-field guide: zero of the top stiffness eigenvalue of the converged across states
    # (quadratic through the three lowest fields)
    sat = sorted((float(B) * 1e3, max(v["eig_top"])) for B, v in out["de"].items() if v.get("eig_top"))
    if len(sat) >= 3:
        p = np.polyfit([b for b, _ in sat[:3]], [e for _, e in sat[:3]], 2)
        r = [x.real for x in np.roots(p) if abs(x.imag) < 1e-9 and x.real < sat[0][0]]
        if r:
            out["de_Bsat_mT"] = float(max(r))
            print(f"  cross-field guide: across state stable above {out['de_Bsat_mT']:.1f} mT (stiffness zero); "
                  f"unconverged: {sorted(out['unconverged'])}")
    for geom in ("bv", "de", "de_lowB", "fv"):
        for B in sorted(out[geom], key=float):
            v = out[geom][B]
            print(f"  map {geom} {float(B)*1e3:.0f} mT: " + ", ".join(f"{k} {v[k]:.4f}" for k in ("f_dip", "k_dip", "f_edge") if k in v)
                  + (f" | eq res {v['eq_res']:.1e}" if "eq_res" in v else "") + (f" eig {v['eig_top']}" if v.get("eig_top") else "")
                  + (f" | m at centre {v['th_centre_deg']:.1f} deg" if "th_centre_deg" in v else ""))
    return out


def main():
    res = {"film": film_block()}
    print("film 150 mT:", res["film"]["ip150"])
    res["guides"] = guides_block()
    res["angles"] = angles_block()
    res["fieldmap"] = fieldmap_block()
    p = os.path.join(OUT, "pssw_check.json")
    if os.path.exists(p):
        q = json.load(open(p))
        res["pssw"] = {"fields": q["fields"], "lines": q["lines"],
                       "C2_8.60": {"N4_b1": q["contours_150mT"]["8.60"]["N4_b1"], "N4_b0": q["contours_150mT"]["8.60"]["N4_b0"]}}
    json.dump(res, open(os.path.join(OUT, "fig1_data.json"), "w"))
    print("wrote", os.path.join(OUT, "fig1_data.json"))


if __name__ == "__main__":
    main()
