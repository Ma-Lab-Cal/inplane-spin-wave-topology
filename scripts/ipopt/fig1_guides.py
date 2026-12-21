"""Guided waves of straight in-plane YIG guides for the paper's Fig. 1 (2026-10-30): f vs complex k of every wave a line
source launches into a straight guide (single-layer 100 nm YIG, 10 nm grid, FDFD nmag/freq_ip.py), for several widths,
guide-field angles and fields. Same instrument as lead_scan.py (line source + shared-pole matrix pencil over a window
beyond the source), with four additions:
  * signed transverse profiles per fitted wave (phase-aligned real part of the pencil amplitudes across the guide) and the
    number of interior sign changes, so the width-mode order n can be assigned (lead_scan stores |profile| only);
  * adaptive pencil order: number of Hankel singular values above SV_TOL (between NEXP_MIN and NEXP_MAX);
  * TAPER > 0: the low-field lead ends of lowfield_scan.py (sin^2 magnetisation taper beyond an ABS-cell absorber), and the
    Newton equilibrium started along the guide (EQ_FROM lead) or along the bias (bias) or 'auto' (lead below EQ_AUTO_T);
  * resume / extend: frequencies already present under a key are skipped, new ones are merged in (sorted).
Keys: <geom>_<B in T, %g>; geom bv (bias along the guide), de (bias across), a<deg> (bias at <deg> to the guide).
Usage: python fig1_guides.py <out.json>
  env WLEAD (35 cells) GEOMS (bv,de) FIELDS_T (0.15) FREQS (segments a:b:d or single values, comma separated, GHz)
      MARGIN (25) NX (1000) PAD (200) TAPER (0) ABS (200) RMIN (0.02) MID (600) MODES (1) SV_TOL (1e-3) NEXP_MIN (3)
      NEXP_MAX (8) EQ_FROM (auto) EQ_AUTO_T (0.06) EQ_MAXIT (200) STAB (0: skip the stiffness eigenvalue check)"""
import json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipcore as C
from lowfield_scan import taper_profile, pad_alpha, stiffness_top
from fig1_common import freqs_of, pencil, signed_profile

log = C.log


def main(out):
    W, MG = C._i("WLEAD", 35), C._i("MARGIN", 25)
    TAP = C._i("TAPER", 0)
    NY = W + 2 * MG
    ylo, yhi = MG, MG + W
    if TAP > 0:
        ABSN = C._i("ABS", 200)
        PAD = ABSN + TAP
        NX = 2 * PAD + C._i("MID", 600)
        rho = torch.full((NX, NY), C.EPS, dtype=torch.float64, device=C.DEV)
        rho[:, ylo:yhi] = taper_profile(NX, TAP, C._f("RMIN", 0.02))[:, None]
        alpha = torch.maximum(C.quartic_alpha(NX, NY, B=8, T=8), pad_alpha(NX + 1, ABSN, TAP)[:, None])
    else:
        NX, PAD = C._i("NX", 1000), C._i("PAD", 200)
        rho = torch.full((NX, NY), C.EPS, dtype=torch.float64, device=C.DEV)
        rho[:, ylo:yhi] = 1.0
        alpha = C.quartic_alpha(NX, NY, L=PAD, R=PAD, B=8, T=8)
    s0 = PAD + 20
    xs = slice(s0 + 60, NX - PAD - 20)
    nc = yhi - ylo + 1
    res = json.load(open(out)) if os.path.exists(out) else {}
    fs_all = [f * 1e9 for f in freqs_of(os.environ.get("FREQS", "6.1"))]
    sv_tol, nmin, nmax = C._f("SV_TOL", 1e-3), C._i("NEXP_MIN", 3), C._i("NEXP_MAX", 8)
    rn = C.node_rho(rho)
    mat = rn > 0.5
    win = torch.zeros_like(mat); win[xs] = True
    mid = (ylo + yhi) // 2

    def save():
        json.dump(res, open(out + ".tmp", "w"))
        os.replace(out + ".tmp", out)

    for geom in os.environ.get("GEOMS", "bv,de").split(","):
        deg = {"bv": 0.0, "de": 90.0}[geom] if geom in ("bv", "de") else float(geom[1:])
        for BT in [float(v) for v in os.environ.get("FIELDS_T", "0.15").split(",")]:
            key = f"{geom}_{BT:g}"
            rec = res.get(key)
            done = set() if rec is None else {round(f / 1e6) for f in rec["f"]}
            fs = [f for f in fs_all if round(f / 1e6) not in done]
            if not fs:
                log(f"[{key}] complete ({len(done)} f)")
                continue
            bias = C.bias_vec(BT, deg)
            st = C.make_state(rho, bias)
            S = C.IPSolver(st, alpha, bias, fs[:1])
            S.eq.maxit = C._i("EQ_MAXIT", 200)
            t0 = time.time()
            frm = os.environ.get("EQ_FROM", "auto")
            if frm == "auto":
                frm = "lead" if (BT < C._f("EQ_AUTO_T", 0.06) and deg != 0.0) else "bias"
            th0 = torch.zeros((NX + 1, NY + 1), dtype=torch.float64, device=C.DEV) if frm == "lead" else None
            th = S.eq.solve(rho, th0=th0)
            info = dict(S.eq.info)
            p = S.eq.p_of(th, rho)
            Hint = (p[NX // 2, ylo:yhi + 1].cpu().numpy() * C.MU0 * 1e3)
            tilt_c = float(th[NX // 2, mid]) * 180 / math.pi
            tilt_e = float(th[NX // 2, ylo]) * 180 / math.pi
            tilt_win = float((th - math.radians(deg))[mat & win].abs().max()) * 180 / math.pi
            lam = None
            if C._i("STAB", 0):
                try:
                    lam = stiffness_top(S, rho, th)
                except Exception as e:                                                       # pragma: no cover
                    log(f"[{key}] eigs failed: {e!r}")
            log(f"[{key}] W {W} cells, taper {TAP}: equilibrium from {frm}, {info['newton']} Newton it, res {info['res']:.1e} "
                f"({time.time()-t0:.1f}s); m angle to the guide at the centre {tilt_c:.2f} / edge {tilt_e:.2f} deg (bias {deg:g}); "
                f"max |th - bias| in the window {tilt_win:.2f} deg; mu0 H_int edge {Hint[0]:.1f} centre {Hint[len(Hint)//2]:.1f} mT; "
                f"stiffness top {lam}")
            if rec is None:
                rec = {"W": W, "deg": deg, "B_T": BT, "taper": TAP, "nx": NX, "ny": NY, "eq_from": frm,
                       "eq_newton": info["newton"], "eq_res": info["res"], "th_centre_deg": tilt_c, "th_edge_deg": tilt_e,
                       "tilt_window_deg": tilt_win, "Hint_mT": Hint.round(3).tolist(), "eig_top": lam, "f": [], "n1": []}
                res[key] = rec
            th_src = float(th[s0, ylo:yhi + 1].mean())
            for i, f in enumerate(fs):
                S.release()
                S = C.IPSolver(st, alpha, bias, [f])
                S.setup(rho, th)
                mc, ms = C.line_source(NX, NY, "x", s0, ylo, yhi, 1, th_src)
                st_ = {}
                t1 = time.time()
                with torch.no_grad():
                    x = S.solve(rho, th, f, (mc, ms), key="n1", stats=st_)
                Cm = torch.cat([x[0][xs, ylo:yhi + 1], x[1][xs, ylo:yhi + 1]], 1).cpu().numpy()
                z, amps, rs, sv = pencil(Cm, sv_tol, nmin, nmax)
                k = 1j * np.log(z) / C.DX[0]
                pw = (np.abs(amps) ** 2).sum(1)
                o = np.argsort(-pw)
                modes = []
                for j in o:
                    p1, n1 = signed_profile(amps[j, :nc])
                    p2, n2 = signed_profile(amps[j, nc:])
                    a1 = np.abs(amps[j, :nc])
                    modes.append({"k_re": float(k[j].real), "k_im": float(k[j].imag), "pw": float(pw[j] / pw.sum()),
                                  "nodes": n1, "nodes2": n2, "centre": float(a1[nc // 2] / max(a1.max(), 1e-300)),
                                  "x1x2": float(np.linalg.norm(amps[j, :nc]) / max(np.linalg.norm(amps[j, nc:]), 1e-300)),
                                  "prof1": p1.round(4).tolist(), "prof2": p2.round(4).tolist()})
                rec["f"].append(f)
                rec["n1"].append({"f": f, "modes": modes, "resid": rs, "sv": sv.tolist(), "iters": st_.get("fwd_iters"),
                                  "t_s": round(time.time() - t1, 2)})
                log(f"  [{key}] {f/1e9:.3f} GHz: it {st_.get('fwd_iters')} ({time.time()-t1:.1f}s) | " + " | ".join(
                    f"k {m['k_re']/1e6:+.2f}{m['k_im']/1e6:+.3f}j ({m['pw']:.3f}, n{m['nodes']}, c{m['centre']:.2f})"
                    for m in modes if m["pw"] > 0.01) + f" | fit {rs:.1e} ({len(modes)} exp)")
                if i % 10 == 9:
                    save()
            o = np.argsort(rec["f"])
            rec["f"] = [rec["f"][j] for j in o]
            rec["n1"] = [rec["n1"][j] for j in o]
            save()
            S.release()
            del S, st


if __name__ == "__main__":
    main(sys.argv[1])
