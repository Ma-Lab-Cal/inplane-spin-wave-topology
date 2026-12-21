"""Low-field in-plane physics scan (2026-10-28, groundwork for the low-field 1:3 splitter): a straight 350 nm lead with the
bias along it ('par': backward-volume lead), across it ('perp': below its saturation field the lead holds m along itself
by shape and m only tilts toward the bias) or at an angle ('a45': the bias along the diagonal of an x / y lead layout, where
both lead orientations are mirror images and share one band), single-layer 100 nm YIG on the 10 nm grid, FDFD (nmag/freq_ip.py).

Per field: Newton equilibrium started from m along the lead (a lead across the bias also has the torque-free m || bias
state, unstable below saturation; Newton started along the bias converges to it), tilt of m at the lead centre, internal
field, stability = largest real eigenvalue of the stiffness d tau / d th (Arnoldi, scipy eigs; > 0 unstable, normalised by
|H_b|), then the guided waves vs frequency as lead_scan.py (line sources n = 1 / 2 driven along the local e1, shared-pole
matrix pencil over a window beyond the source).
Lead ends: an untapered lead running into the domain boundary carries end charges whose reverse field exceeds a few-mT bias
(end region unstable below ~15 mT along the lead; across the bias Newton stalls everywhere); the lead's magnetisation is
tapered to RMIN over the outer TAPER cells of each pad (sin^2 ramp; the low-field analogue of pointed lead ends), which removes
it. The taper must sit BEYOND the absorber (ABS-cell quartic ramp to alpha 0.5, then a plateau over the taper): lowering the
magnetisation lowers the local band, so a taper inside the absorber is a cut-off that reflects the BV wave (~40 % at 2.0 GHz,
10 mT) before it is damped; absorber 200 + taper 120 cells: |r_BV|^2 <= 1.6e-4 at 1.9-2.1 GHz, 250 + 150: <= 2e-5.
Usage: python lowfield_scan.py <out.json>   env FIELDS_MT (5,10,20) GEOMS (par,perp) FREQS (0.5:4.0:0.1) EQ_ONLY (0)
       ABS (200) TAPER (120) RMIN (0.02) WLEAD (35) MARGIN (25) MID (600) NEXP (4) MODES (1,2)"""
import json, math, os, sys, time
import numpy as np, torch
from scipy.sparse.linalg import LinearOperator, eigs
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipcore as C
from lead_scan import pencil, grid

log = C.log


def stiffness_top(S, rho, th, k=2):
    """largest-real-part eigenvalues of d tau / d th (nodal), normalised by |H_b|."""
    coef = S.F.coeffs(rho)
    p = S.eq.p_of(th, rho, coef)
    shp = th.shape
    hb = S.eq.hb_norm

    def mv(v):
        d = torch.tensor(np.real(v).reshape(shp), dtype=torch.float64, device=C.DEV)
        return (S.eq.K(d[None], th, rho, coef, p)[0] / hb).reshape(-1).cpu().numpy()
    n = th.numel()
    vals = eigs(LinearOperator((n, n), matvec=mv, dtype=np.float64), k=k, which="LR", tol=1e-5, maxiter=20000,
                ncv=64, return_eigenvectors=False)
    return sorted(float(v.real) for v in vals)[::-1]


def taper_profile(n, tap, rmin):
    """lead magnetisation density along the lead: 1 in the middle, sin^2 ramp to rmin over tap cells at both ends."""
    r = torch.ones(n, dtype=torch.float64, device=C.DEV)
    if tap > 0:
        u = (torch.arange(tap, dtype=torch.float64, device=C.DEV) + 0.5) / tap
        ramp = rmin + (1 - rmin) * torch.sin(0.5 * math.pi * u) ** 2
        r[:tap] = ramp; r[n - tap:] = ramp.flip(0)
    return r


def pad_alpha(n_nodes, absn, tap, amax=0.5):
    """nodal damping along the lead axis: quartic ramp to amax over absn cells, then amax over the outer tap cells (both ends)."""
    a = torch.full((n_nodes,), C.ALPHA, dtype=torch.float64, device=C.DEV)
    q = torch.linspace(0, 1, absn, dtype=torch.float64, device=C.DEV)
    a[tap:tap + absn] = torch.maximum(a[tap:tap + absn], amax * (1 - q) ** 4); a[:tap] = amax
    e = n_nodes - tap
    a[e - absn:e] = torch.maximum(a[e - absn:e], amax * q ** 4); a[e:] = amax
    return a


def main(out):
    W, MG, ABSN, TAP = C._i("WLEAD", 35), C._i("MARGIN", 25), C._i("ABS", 200), C._i("TAPER", 120)
    PAD = ABSN + TAP
    NX = 2 * PAD + C._i("MID", 600)
    NY = W + 2 * MG
    ylo, yhi = MG, MG + W
    rho = torch.full((NX, NY), C.EPS, dtype=torch.float64, device=C.DEV)
    rho[:, ylo:yhi] = taper_profile(NX, TAP, C._f("RMIN", 0.02))[:, None]
    alpha = torch.maximum(C.quartic_alpha(NX, NY, B=8, T=8), pad_alpha(NX + 1, ABSN, TAP)[:, None])
    s0 = PAD + 20
    xs = slice(s0 + 60, NX - PAD - 20)
    res = json.load(open(out)) if os.path.exists(out) else {}
    fs = [f * 1e9 for f in grid(os.environ.get("FREQS", "0.5:4.0:0.1"))]
    rn = C.node_rho(rho)
    mat = rn > 0.5
    mid = (ylo + yhi) // 2
    for geom in os.environ.get("GEOMS", "par,perp").split(","):
        deg = {"par": 0.0, "perp": 90.0}[geom] if geom in ("par", "perp") else float(geom[1:])     # a<deg>: bias at <deg> to the lead
        for Bm in [float(v) for v in os.environ.get("FIELDS_MT", "5,10,20").split(",")]:
            key = f"{geom}_{Bm:g}mT"
            if key in res and (C._i("EQ_ONLY", 0) or len(res[key].get("f", [])) == len(fs)):
                continue
            bias = C.bias_vec(Bm * 1e-3, deg)
            st = C.make_state(rho, bias)
            S = C.IPSolver(st, alpha, bias, fs[:1])
            t0 = time.time()
            th0 = torch.zeros((NX + 1, NY + 1), dtype=torch.float64, device=C.DEV)      # m along the lead (+x)
            th = S.eq.solve(rho, th0=th0)
            info = dict(S.eq.info)
            p = S.eq.p_of(th, rho)
            Hint = (p[NX // 2, ylo:yhi + 1].cpu().numpy() * C.MU0 * 1e3).tolist()
            tilt = float(th[NX // 2, mid]) * 180 / math.pi
            tilt_edge = float(th[NX // 2, ylo]) * 180 / math.pi
            try:
                lam = stiffness_top(S, rho, th)
            except Exception as e:                                                         # pragma: no cover
                lam = [float("nan")]; log(f"[{key}] eigs failed: {e!r}")
            log(f"[{key}] equilibrium {info['newton']} Newton it, res {info['res']:.1e} ({time.time()-t0:.1f}s): tilt of m from the "
                f"lead axis {tilt:.2f} deg at the centre / {tilt_edge:.2f} deg at the edge; mu0 H_int edge {Hint[0]:.1f} centre "
                f"{Hint[len(Hint)//2]:.1f} mT; stiffness top eigenvalues / |H_b| {lam}  ({'STABLE' if lam[0] < 0 else 'UNSTABLE'})")
            rec = {"B_mT": Bm, "deg": deg, "tilt_deg": tilt, "tilt_edge_deg": tilt_edge, "Hint_mT": Hint, "eig_top": lam,
                   "newton": info["newton"], "eq_res": info["res"], "f": [], "modes": {}, "iters": {}}
            if not C._i("EQ_ONLY", 0):
                th_src = float(th[s0, ylo:yhi + 1].mean())
                for f in fs:
                    S.release()
                    S = C.IPSolver(st, alpha, bias, [f])
                    S.setup(rho, th)
                    for nmode in [int(v) for v in os.environ.get("MODES", "1,2").split(",")]:
                        mc, ms = C.line_source(NX, NY, "x", s0, ylo, yhi, nmode, th_src)
                        st_ = {}
                        with torch.no_grad():
                            x = S.solve(rho, th, f, (mc, ms), key=f"n{nmode}", stats=st_)
                        Cm = torch.cat([x[0][xs, ylo:yhi + 1], x[1][xs, ylo:yhi + 1]], 1).cpu().numpy()
                        z, amps, rs, sv = pencil(Cm, C._i("NEXP", 4))
                        k = 1j * np.log(z) / C.DX[0]
                        pw = (np.abs(amps) ** 2).sum(1)
                        o = np.argsort(-pw)
                        nc = yhi - ylo + 1
                        modes = [{"k_re": float(k[j].real), "k_im": float(k[j].imag), "pw": float(pw[j] / pw.sum()),
                                  "lam_nm": float(2 * math.pi / abs(k[j].real) * 1e9) if abs(k[j].real) > 0 else None,
                                  "decay_um": float(1 / abs(k[j].imag) * 1e6) if abs(k[j].imag) > 0 else None,
                                  "prof": np.abs(amps[j, :nc]).round(6).tolist(),
                                  "sym": float(np.vdot(amps[j, :nc][::-1], amps[j, :nc]).real / max(np.vdot(amps[j, :nc], amps[j, :nc]).real, 1e-300))}
                                 for j in o]
                        rec["modes"].setdefault(f"n{nmode}", []).append({"f": f, "modes": modes, "resid": rs, "sv": sv.tolist()})
                        rec["iters"].setdefault(f"n{nmode}", []).append(st_.get("fwd_iters"))
                        log(f"  [{key}] {f/1e9:.2f} GHz n{nmode}: it {st_.get('fwd_iters')} | " + " | ".join(
                            f"k {m['k_re']/1e6:+.2f}{m['k_im']/1e6:+.3f}j ({m['pw']:.3f}, sym {m['sym']:+.2f})" for m in modes) + f" | fit {rs:.1e}")
                    rec["f"].append(f)
            res[key] = rec
            json.dump(res, open(out + ".tmp", "w"), indent=1)
            os.replace(out + ".tmp", out)
            S.release()
            del S, st


if __name__ == "__main__":
    main(sys.argv[1])
