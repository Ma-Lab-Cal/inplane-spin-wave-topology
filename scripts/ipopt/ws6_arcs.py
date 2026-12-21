"""Plain constant-width quarter arcs vs radius with the bend151 instrument (extends ipbend at runtime).

Device family "warc<R_nm>[c]": the bend151 instrument (150 mT along +x, 350 nm leads, pure-BV launch on the W lead, MSSW n=1
modal readout 1.0-2.4 um up the N lead, calorimetric T_N / R / loss) around a plain quarter circle of centre-line radius
R_nm and constant width 350 nm, tangent to both lead axes (= baseline_ip.py bendarc:<R>:350 with R the whole bend). The
design region is the arc's bounding box (input axis 20.5 cells above the region floor; output axis R to the right of the
W face), so the mesh grows as ~(440 + R) x (430 + R) cells instead of bend151's centred layout. R must be a half-integer
number of cells (R_nm = 255, 505, 755, ...) so both lead axes sit on cell boundaries (35-cell leads).
Pads: suffix "c" (compact, default for every R) = padL 150 / src_gap 100 / padR 150 / padT 150 (absorber_ip.py @ 6.1 GHz:
BV 150 cells |r|^2 1.6e-4, DE 150 cells 6.6e-8); suffix "f" = bend151's full pads (padL 250 / src_gap 150 / padR 250 /
padT 200). Modal window and out_len as bend151 (win_lo 100, win_hi 10, out_len 250). Mask: cells whose centre is within
175 nm of the centre line (35 cells across the leads), legalised with the campaign's 40 nm rule (LEGAL=1, default) as
bendbase; changed-cell count and DRC violations are recorded.

Usage: python ws6_arcs.py <out.json>   env RADII_NM (comma list, e.g. 255,505,755,1005,1505,2005,2505,3005), PADS (c|f),
       ARC_FREQS_GHZ (default 6.08,6.10,6.12), PREC_SHARE_REL (0.01; set ~0.035 for a 6.00-6.20 GHz channel set), LEGAL,
       KEEP_FIELDS (0/1: complex fields + theta + rho per radius), plus the bendbase env (DRC_R_NM, GC_R_NM, PREC_BUDGET_GB,
       RESTART, BIAS_T, GHOST_ALPHA, GHOST_P).
Results are appended per radius to <out.json> (resumable)."""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "fdopt"))
import ipcore as C  # noqa: E402
import ipbend as IB  # noqa: E402

log, _f, _i = C.log, C._f, C._i
DEV = C.DEV
W = 35
PADS = {"c": dict(padL=150, src_gap=100, padR=150, padT=150, out_len=250, win_lo=100),
        "f": dict(padL=250, src_gap=150, padR=250, padT=200, out_len=250, win_lo=100),
        # "t": local smoke test only (16 GB GPU): short pads and a shorter output lead / modal window (0.6-1.9 um)
        "t": dict(padL=100, src_gap=80, padR=100, padT=100, out_len=200, win_lo=60)}


def arc_channels():
    fs = [float(v) for v in os.environ.get("ARC_FREQS_GHZ", "6.08,6.10,6.12").split(",")]
    return [dict(name=f"{f:.3f}", f0=f * 1e9, targets={"MS": (1.0, 1.0 / len(fs))}) for f in fs]


def register(R_nm, pads="c"):
    Rc = R_nm / C.DXNM
    assert abs(Rc - math.floor(Rc) - 0.5) < 1e-9, f"R = {R_nm} nm is not a half-integer number of {C.DXNM:g} nm cells"
    name = f"warc{int(R_nm)}{pads}"
    p = PADS[pads]
    SX = int(Rc + 17.5 + 3)                         # W face -> output-lead E edge + 3 cells
    SY = int(20.5 + Rc)                             # region floor -> N face (= arc end); input axis 20.5 cells up
    IB.DEVICES[name] = dict(SX=SX, SY=SY, win=W, wout=W, corner=0, nrbf=max(8, min(27, SX // 6)), hole_n=3,
                            padL=p["padL"], padR=p["padR"], padT=p["padT"], src_gap=p["src_gap"], out_len=p["out_len"],
                            margin_S=10, east=10, outmon=100, win_lo=p["win_lo"], win_hi=10, bias_T=0.15, bias_deg=0.0, channels=arc_channels(),
                            R_cells=Rc)
    return name


class ArcGeometry(IB.Geometry):
    """IB.Geometry with the leads moved onto the arc's tangent axes (input axis 20.5 cells above the region floor, output
    axis R cells right of the W face); fixed solid / design mask / reference density rebuilt accordingly."""

    def __init__(self, name):
        super().__init__(name)
        c = self.c
        Rc = c["R_cells"]
        self.in_y = (self.dlo_y + 3, self.dlo_y + 3 + W)                    # axis dlo_y + 20.5
        xa = self.dlo_x + Rc                                                # output axis (half-integer node coordinate)
        self.out_x = {"N": (int(xa - 17.5), int(xa + 17.5))}
        self.cyc = self.dlo_y + 20
        self.cxc = int(xa - 0.5)
        nx, ny = self.nx, self.ny
        fs = torch.zeros((nx, ny), dtype=torch.float64, device=DEV)
        fs[0:self.dlo_x, self.in_y[0]:self.in_y[1]] = 1.0
        lo, hi = self.out_x["N"]
        fs[lo:hi, self.dhi_y:ny] = 1.0
        dm = torch.zeros_like(fs)
        dm[self.dlo_x:self.dhi_x, self.dlo_y:self.dhi_y] = 1.0
        self.fixed_solid = fs
        self.design_mask = dm * (1.0 - fs)
        rr = torch.full((nx, ny), C.EPS, dtype=torch.float64, device=DEV)
        rr[:, self.in_y[0]:self.in_y[1]] = 1.0
        self.rho_ref = rr

    def arc_mask(self):
        """bool (nx, ny): leads + quarter circle (centre (W face, input axis + R)), half-width 17.5 cells."""
        Rc = self.c["R_cells"]
        yc = self.in_y[0] + 17.5
        xa = self.dlo_x
        cx, cy = xa, yc + Rc
        xo = xa + Rc
        X, Y = np.meshgrid(np.arange(self.nx) + 0.5, np.arange(self.ny) + 0.5, indexing="ij")
        d = np.full(X.shape, np.inf)
        m_in = X <= xa
        d[m_in] = np.abs(Y[m_in] - yc)
        m_out = Y >= cy
        d[m_out] = np.minimum(d[m_out], np.abs(X[m_out] - xo))
        m_q = (X > xa) & (Y < cy)
        d[m_q] = np.minimum(d[m_q], np.abs(np.hypot(X[m_q] - cx, Y[m_q] - cy) - Rc))
        return (d <= 17.5) | (self.fixed_solid.cpu().numpy() > 0.5)


class ArcCampaign(IB.Campaign):
    def __init__(self, name, outdir):
        self.name, self.out = name, outdir
        os.makedirs(outdir, exist_ok=True)
        self.G = ArcGeometry(name)
        self.D = IB.BendDesign(self.G)
        G = self.G
        log(f"[ws6_arcs:{name}] mesh {G.nx}x{G.ny}, region x[{G.dlo_x},{G.dhi_x}) y[{G.dlo_y},{G.dhi_y}), in_y {G.in_y}, out_x "
            f"{G.out_x}, R {G.c['R_cells']*C.DXNM:.0f} nm, pads L/R/T {G.c['padL']}/{G.c['padR']}/{G.c['padT']}, src_gap "
            f"{G.c['src_gap']}, channels {[ch['name'] for ch in G.c['channels']]}")
        t0 = time.time()
        self.state = C.make_state(G.rho_ref, G.bias)
        self.S = C.IPSolver(self.state, G.alpha, G.bias, [ch["f0"] for ch in G.c["channels"]])
        self.calibrate()
        self.t_cal = time.time() - t0
        log(f"[ws6_arcs:{name}] calibration {self.t_cal:.0f}s")


def main(out):
    radii = [float(v) for v in os.environ.get("RADII_NM", "255,755").split(",")]
    pads = os.environ.get("PADS", "c")
    res = json.load(open(out)) if os.path.exists(out) else {}
    odir = os.path.dirname(os.path.abspath(out))
    for R_nm in radii:
        name = register(R_nm, pads)
        chans = [ch["name"] for ch in arc_channels()]
        if name in res and all(ch in res[name]["res"] for ch in chans):
            log(f"[ws6_arcs] {name}: done already, skipped")
            continue
        t0 = time.time()
        if DEV == "cuda":
            torch.cuda.reset_peak_memory_stats()
        Cp = ArcCampaign(name, os.path.join(odir, "_cal_" + name))
        G = Cp.G
        b = G.arc_mask()
        n_changed, viol = None, None
        if _i("LEGAL", 1):
            bl = Cp.D.legal_full(b)
            n_changed = int((bl != b).sum())
            b = bl
            viol = Cp.D.viol(b)
        rho = torch.tensor(np.where(b, 1.0, C.EPS), dtype=torch.float64, device=DEV)
        np.save(os.path.join(odir, f"mask_{name}.npy"), np.packbits(b))
        t1 = time.time()
        with torch.no_grad():
            J, r, st, fields = Cp.evaluate(rho, tol=1e-10, keep_fields=_i("KEEP_FIELDS", 0) > 0)
        if fields:
            np.savez_compressed(os.path.join(odir, f"fields_{name}.npz"), rho=rho.cpu().numpy().astype(np.float32), **fields)
        res[name] = {"R_nm": R_nm, "pads": pads, "mesh": [G.nx, G.ny], "res": r, "legal_changed_cells": n_changed, "viol": viol,
                     "eq": getattr(Cp, "eq_stats", None), "iters": {k: v.get("fwd_iters") for k, v in st.items()},
                     "resid": {k: v.get("fwd_resid") for k, v in st.items()},
                     "calib": {k: {kk: v[kk] for kk in ("P_inc", "P_back_over_P", "dsrc", "bv_k", "purity", "jMS")} for k, v in Cp.calib.items()},
                     "t_cal_s": Cp.t_cal, "t_eval_s": time.time() - t1, "t_total_s": time.time() - t0,
                     "peak_GB": torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else None,
                     "geom": {k: v for k, v in G.summary().items() if k != "c"}}
        json.dump(res, open(out + ".tmp", "w"), indent=1, default=float)
        os.replace(out + ".tmp", out)
        log(f"[ws6_arcs] {name}: " + " | ".join(f"{k}: T_MS {q['T']['MS']:.4f} T_N {q['T']['N']:.4f} R {q['R']:.4f} loss "
                                                 f"{q['loss']:.4f}" for k, q in r.items())
            + f" | legal changed {n_changed} viol {viol} | {time.time()-t0:.0f}s, peak {res[name]['peak_GB']} GB")
        Cp.S.release()
        del Cp
        if DEV == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1])
