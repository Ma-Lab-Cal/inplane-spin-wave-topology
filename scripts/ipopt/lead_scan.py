"""Guided modes of a straight 350 nm lead in an in-plane bias: BV geometry (bias along the lead) and DE / MSSW geometry
(bias across the lead), single-layer 100 nm YIG on the 10 nm grid, FDFD (nmag/freq_ip.py).

The lead runs along x through a NX-cell domain with quartic 2 um pads at both ends; a line source (sin(n pi u), n = 1 even /
2 odd) launches waves; a shared-pole matrix-pencil fit of (x1, x2) over the lead cross-section on a window beyond the source
gives the complex k of every wave present (forward modes, pad reflections, evanescent near field).
A geometry "a<deg>" puts the bias at <deg> degrees to the lead: the straight-lead equivalent of a guide segment running at
that angle to the field (the segments of a 90-degree bend).
Usage: python lead_scan.py <out.json>   env: GEOMS (bv,de,a45,...) FIELDS_T (0.05,0.075,0.1,0.15) FREQS (a:b:d GHz) WLEAD (35)
       MARGIN (25) NX (1000) PAD (200) NEXP (3) GHOST_ALPHA (0.5) MODES (1,2)"""
import json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipcore as C

log = C.log


def pencil(Cm, n_exp):
    n = Cm.shape[0]
    Lp = n // 3
    H = np.stack([Cm[i:i + n - Lp] for i in range(Lp + 1)], 0).reshape(Lp + 1, -1)
    U, S, Vh = np.linalg.svd(H, full_matrices=False)
    Us = U[:, :n_exp]
    z = np.linalg.eigvals(np.linalg.pinv(Us[:-1]) @ Us[1:])
    V = np.stack([z[j] ** np.arange(n) for j in range(n_exp)], 1)
    amps = np.linalg.lstsq(V, Cm, rcond=None)[0]
    resid = float(np.linalg.norm(Cm - V @ amps) / np.linalg.norm(Cm))
    return z, amps, resid, S[:n_exp + 2] / S[0]


def grid(spec):
    a, b, d = (float(v) for v in spec.split(":"))
    return [round(a + i * d, 6) for i in range(int(round((b - a) / d)) + 1)]


def main(out):
    W, MG, NX, PAD = C._i("WLEAD", 35), C._i("MARGIN", 25), C._i("NX", 1000), C._i("PAD", 200)
    NY = W + 2 * MG
    ylo, yhi = MG, MG + W                       # lead cells [ylo, yhi); nodes [ylo, yhi]
    rho = torch.full((NX, NY), C.EPS, dtype=torch.float64, device=C.DEV)
    rho[:, ylo:yhi] = 1.0
    alpha = C.quartic_alpha(NX, NY, L=PAD, R=PAD, B=8, T=8)
    s0 = PAD + 20
    xs = slice(s0 + 60, NX - PAD - 20)
    res = json.load(open(out)) if os.path.exists(out) else {}
    fs = [f * 1e9 for f in grid(os.environ.get("FREQS", "2.0:7.0:0.1"))]
    for geom in os.environ.get("GEOMS", "bv,de").split(","):
        deg = {"bv": 0.0, "de": 90.0}.get(geom) if geom in ("bv", "de") else float(geom[1:])
        for BT in [float(v) for v in os.environ.get("FIELDS_T", "0.05,0.075,0.1,0.15").split(",")]:
            key = f"{geom}_{BT:g}"
            if key in res and len(res[key]["f"]) == len(fs):
                continue
            bias = C.bias_vec(BT, deg)
            st = C.make_state(rho, bias)
            S = C.IPSolver(st, alpha, bias, fs[:1])
            t0 = time.time()
            th = S.equilibrium(rho)
            rn = C.node_rho(rho)
            mat = rn > 0.5
            p = S.eq.p_of(th, rho)
            prof_p = p[NX // 2, ylo:yhi + 1].cpu().numpy() * C.MU0 * 1e3
            win = torch.zeros_like(mat); win[xs] = True
            log(f"[{key}] equilibrium: {S.eq.info['newton']} Newton it, res {S.eq.info['res']:.1e}, max tilt in the fit window "
                f"{float((th - math.radians(deg))[mat & win].abs().max())*180/math.pi:.2e} deg, anywhere "
                f"{float((th - math.radians(deg))[mat].abs().max())*180/math.pi:.1f} deg ({time.time()-t0:.1f}s); "
                f"mu0 H_int across the lead (mid): edge {prof_p[0]:.1f} / centre {prof_p[len(prof_p)//2]:.1f} mT")
            rec = {"f": [], "modes": {}, "Hint_mT": prof_p.tolist(), "iters": {}}
            for f in fs:
                S.release()
                S = C.IPSolver(st, alpha, bias, [f])
                S.setup(rho, th)
                for nmode in [int(v) for v in os.environ.get("MODES", "1,2").split(",")]:
                    mc, ms = C.line_source(NX, NY, "x", s0, ylo, yhi, nmode, math.radians(deg))
                    st_ = {}
                    with torch.no_grad():
                        x = S.solve(rho, th, f, (mc, ms), key=f"n{nmode}", stats=st_)
                    Cm = torch.cat([x[0][xs, ylo:yhi + 1], x[1][xs, ylo:yhi + 1]], 1).cpu().numpy()
                    z, amps, rs, sv = pencil(Cm, C._i("NEXP", 3))
                    near = torch.cat([x[0][s0 + 5:s0 + 25, ylo:yhi + 1], x[1][s0 + 5:s0 + 25, ylo:yhi + 1]], 1).cpu().numpy()
                    trans = float(np.sqrt((np.abs(Cm) ** 2).mean() / (np.abs(near) ** 2).mean()))   # window rms / near-source rms
                    k = 1j * np.log(z) / C.DX[0]
                    pw = (np.abs(amps) ** 2).sum(1) * np.abs(z) ** (2 * 0)   # amplitude^2 at the window start
                    o = np.argsort(-pw)
                    modes = [{"k_re": float(k[j].real), "k_im": float(k[j].imag), "pw": float(pw[j] / pw.sum()),
                              "lam_nm": float(2 * math.pi / abs(k[j].real) * 1e9) if abs(k[j].real) > 0 else None,
                              "decay_um": float(1 / abs(k[j].imag) * 1e6) if abs(k[j].imag) > 0 else None,
                              "x1x2_ratio": float(np.linalg.norm(amps[j, :yhi - ylo + 1]) / max(np.linalg.norm(amps[j, yhi - ylo + 1:]), 1e-300)),
                              "prof": np.abs(amps[j, :yhi - ylo + 1]).round(6).tolist()} for j in o]
                    rec["modes"].setdefault(f"n{nmode}", []).append({"f": f, "modes": modes, "resid": rs, "sv": sv.tolist(),
                                                                     "win_over_near": trans})
                    rec["iters"].setdefault(f"n{nmode}", []).append(st_.get("fwd_iters"))
                    m0 = modes[0]
                    log(f"  [{key}] {f/1e9:.2f} GHz n{nmode}: it {st_.get('fwd_iters')} | " + " | ".join(
                        f"k {m['k_re']/1e6:+.2f}{m['k_im']/1e6:+.3f}j /um ({m['pw']:.3f})" for m in modes) + f" | fit {rs:.1e} | win/near {trans:.2e}")
                rec["f"].append(f)
            res[key] = rec
            json.dump(res, open(out + ".tmp", "w"), indent=1)
            os.replace(out + ".tmp", out)
            S.release()
            del S, st


if __name__ == "__main__":
    main(sys.argv[1])
