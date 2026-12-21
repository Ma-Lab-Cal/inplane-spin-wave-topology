"""Guided waves of a straight forward-volume YIG guide (m0 = +z, out-of-plane bias, default 200 mT) vs frequency, for the
paper's Fig. 1 (2026-10-30). Campaign operator (nmag/freq.py PlanarLLG via fdopt.Solver, 100 nm single layer, 10 nm grid),
a symmetric line source (sin pi u) across the guide, 2 um quartic pads at both ends, and the shared-pole matrix pencil of
scripts/ipopt/fig1_guides.py over a 5 um window beyond the source: complex k, launched-power share, signed transverse profile
and its number of sign changes for every fitted wave. Resume / extend as fig1_guides.py.
Keys: fv_<B in T, %g>.  Usage: python fv_lead_scan.py <out.json>
  env WLEAD (35 cells) FIELDS_T (0.2) FREQS (a:b:d segments, comma separated, GHz) MARGIN (20) NX (1000) PAD (200)
      SV_TOL (1e-3) NEXP_MIN (3) NEXP_MAX (8)"""
import json, math, os, sys, time
from types import SimpleNamespace
import numpy as np, torch
from scipy import constants
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ipopt"))
import fdopt as F
from fig1_common import freqs_of, pencil, signed_profile

log = F.log


def geometry(W, MG, NX, PAD):
    ny = W + 2 * MG
    lo, hi = MG, MG + W
    a = torch.full((NX + 1, ny + 1), F.ALPHA, dtype=torch.float64, device=F.DEV)
    r = torch.linspace(0, 1, PAD, dtype=torch.float64, device=F.DEV)
    a[:PAD] = torch.maximum(a[:PAD], (0.5 * (1 - r) ** 4)[:, None])
    a[-PAD:] = torch.maximum(a[-PAD:], (0.5 * r ** 4)[:, None])
    r = torch.linspace(0, 1, F.PAD_Y, dtype=torch.float64, device=F.DEV)          # thin y pads as fdopt.Geometry
    a[:, :F.PAD_Y] = torch.maximum(a[:, :F.PAD_Y], (0.5 * (1 - r) ** 2)[None, :])
    a[:, -F.PAD_Y:] = torch.maximum(a[:, -F.PAD_Y:], (0.5 * r ** 2)[None, :])
    rho = torch.full((NX, ny), F.EPS, dtype=torch.float64, device=F.DEV)
    rho[:, lo:hi] = 1.0
    return SimpleNamespace(nx=NX, ny=ny, s0=PAD + 20, in_y=(lo, hi), alpha=a, rho_ref=rho, c={"channels": []})


def main(out):
    W, MG, NX, PAD = F._i("WLEAD", 35), F._i("MARGIN", 20), F._i("NX", 1000), F._i("PAD", 200)
    G = geometry(W, MG, NX, PAD)
    lo, hi = G.in_y
    nc = hi - lo + 1
    xs = slice(G.s0 + 60, NX - PAD - 20)
    sv_tol, nmin, nmax = F._f("SV_TOL", 1e-3), F._i("NEXP_MIN", 3), F._i("NEXP_MAX", 8)
    fs_all = [f * 1e9 for f in freqs_of(os.environ.get("FREQS", "2.6"))]
    res = json.load(open(out)) if os.path.exists(out) else {}

    def save():
        json.dump(res, open(out + ".tmp", "w"))
        os.replace(out + ".tmp", out)

    for BT in [float(v) for v in os.environ.get("FIELDS_T", "0.2").split(",")]:
        key = f"fv_{BT:g}"
        F.BIAS = (0.0, 0.0, BT / constants.mu_0)          # module global read by fdopt.make_state and fdopt.Solver
        rec = res.get(key)
        done = set() if rec is None else {round(f / 1e6) for f in rec["f"]}
        fs = [f for f in fs_all if round(f / 1e6) not in done]
        if not fs:
            log(f"[{key}] complete ({len(done)} f)")
            continue
        t0 = time.time()
        st = F.make_state(G.rho_ref)
        m0 = st.m.tensor
        log(f"[{key}] W {W} cells: state relaxed ({time.time()-t0:.1f}s), max |m_xy| {float(m0[..., :2].abs().max()):.1e}")
        if rec is None:
            rec = {"W": W, "B_T": BT, "nx": NX, "ny": G.ny, "f": [], "n1": []}
            res[key] = rec
        for i, f in enumerate(fs):
            G.c["channels"] = [dict(name="f", f0=f, drive="even", targets={})]
            S = F.Solver(G, st)
            S.setup(G.rho_ref)
            if "Hint_mT" not in rec:
                p = S.ops[f].p
                rec["Hint_mT"] = (p[NX // 2, lo:hi + 1].cpu().numpy() * constants.mu_0 * 1e3).round(3).tolist()
                log(f"[{key}] mu0 H_int (p = h0.m0) edge {rec['Hint_mT'][0]:.1f} / centre {rec['Hint_mT'][nc // 2]:.1f} mT")
            st_ = {}
            t1 = time.time()
            with torch.no_grad():
                x = S.solve(G.rho_ref, f, *F.line_masks(G, 1), key="n1", tol=1e-10, stats=st_)
            Cm = torch.cat([x[0][xs, lo:hi + 1], x[1][xs, lo:hi + 1]], 1).cpu().numpy()
            z, amps, rs, sv = pencil(Cm, sv_tol, nmin, nmax)
            k = 1j * np.log(z) / F.DX[0]
            pw = (np.abs(amps) ** 2).sum(1)
            modes = []
            for j in np.argsort(-pw):
                p1, n1 = signed_profile(amps[j, :nc])
                a1 = np.abs(amps[j, :nc])
                modes.append({"k_re": float(k[j].real), "k_im": float(k[j].imag), "pw": float(pw[j] / pw.sum()), "nodes": n1,
                              "centre": float(a1[nc // 2] / max(a1.max(), 1e-300)), "prof1": p1.round(4).tolist()})
            rec["f"].append(f)
            rec["n1"].append({"f": f, "modes": modes, "resid": rs, "sv": sv.tolist(), "iters": st_.get("fwd_iters"),
                              "t_s": round(time.time() - t1, 2)})
            log(f"  [{key}] {f/1e9:.3f} GHz: it {st_.get('fwd_iters')} ({time.time()-t1:.1f}s) | " + " | ".join(
                f"k {m['k_re']/1e6:+.2f}{m['k_im']/1e6:+.3f}j ({m['pw']:.3f}, n{m['nodes']}, c{m['centre']:.2f})"
                for m in modes if m["pw"] > 0.01) + f" | fit {rs:.1e} ({len(modes)} exp)")
            S.release()
            del S
            if i % 10 == 9:
                save()
        o = np.argsort(rec["f"])
        rec["f"] = [rec["f"][j] for j in o]
        rec["n1"] = [rec["n1"][j] for j in o]
        save()
        del st
        torch.cuda.empty_cache() if F.DEV == "cuda" else None


if __name__ == "__main__":
    main(sys.argv[1])
