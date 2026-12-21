"""Inverse design of 90-degree bends seeded by plain quarter arcs of radius R (Fig. 3 of the Letter, 2026-12-09).

Device "warc<R_nm>c": the ws6_arcs.py instrument (150 mT along +x, 350-nm leads, compact pads, the arc's bounding box as the
design region, MSSW-lead modal readout 1.0-2.4 um up the N lead) with the standard bend campaign (ipbend.Campaign.run:
Adam, phases from the env). Seed = the quarter arc in the cone basis (BendDesign.seed_arc; for this geometry its centre is
the W-face / input-axis + R corner, the same arc as ws6_arcs.arc_mask). Cone pitch is kept at bend151's 5.77 cells
(ARC_PITCH_CELLS) so the parameterization resolution does not change with R. The input wave is chosen by the env:
LAUNCH=fund with LAUNCH_WAVE=bv (dipolar backward-volume wave, k < 0) or fe (its forward-exchange partner of the same band
at the same frequency, k > 0; ipbend.launch_fund).

Before the run starts (fresh runs only) the seed's step-0 design (binary, legalised as P1_MODE=legal evaluates it) is
evaluated once with the fields kept: seed_fields.npz + seed_eval.json in the run directory (row 1 of the figure).

Used by scripts/ipopt/modal_ip.py::campaign for device names starting with "warc"; locally:
  python arc_opt.py warc1005c <outdir>
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "fdopt"))
import ipcore as C  # noqa: E402
import ipbend as IB  # noqa: E402
import ws6_arcs as WA  # noqa: E402

log, _f, _i = C.log, C._f, C._i
DEV = C.DEV
EPS = C.EPS


def register(name):
    m = re.fullmatch(r"warc(\d+)([cft]?)", name)
    assert m, f"device name {name!r} is not warc<R_nm>[c|f|t]"
    nm = WA.register(float(m.group(1)), m.group(2) or "c")
    assert nm == name, (nm, name)
    c = IB.DEVICES[name]
    pitch = _f("ARC_PITCH_CELLS", 150.0 / 26.0)                 # bend151: 27 cones over 151 cells
    c["nrbf"] = int(round((c["SX"] - 1) / pitch)) + 1
    c["nrbf_y"] = int(round((c["SY"] - 1) / pitch)) + 1
    return c


class Campaign(IB.Campaign):
    def __init__(self, name, outdir):
        c = register(name)
        self.name, self.out = name, outdir
        os.makedirs(outdir, exist_ok=True)
        self.G = WA.ArcGeometry(name)
        self.D = IB.BendDesign(self.G)
        G = self.G
        log(f"[arc_opt:{name}] mesh {G.nx}x{G.ny}, region {c['SX']}x{c['SY']} at x[{G.dlo_x},{G.dhi_x}) y[{G.dlo_y},{G.dhi_y}), "
            f"cones {c['nrbf']}x{c['nrbf_y']}, R {c['R_cells']*C.DXNM:.0f} nm, in_y {G.in_y}, out_x {G.out_x}, launch "
            f"{os.environ.get('LAUNCH', 'bv')}/{os.environ.get('LAUNCH_WAVE', 'bv')}, bias {G.c['bias_T']*1e3:.0f} mT, "
            f"channels {[ch['name'] for ch in G.c['channels']]}")
        t0 = time.time()
        self.state = C.make_state(G.rho_ref, G.bias)
        self.S = C.IPSolver(self.state, G.alpha, G.bias, [ch["f0"] for ch in G.c["channels"]])
        self.calibrate()
        log(f"[arc_opt:{name}] calibration {time.time()-t0:.0f}s")
        json.dump({**G.summary(), "calib": self.calib, "nrbf": c["nrbf"], "nrbf_y": c["nrbf_y"]},
                  open(os.path.join(outdir, "geom.json"), "w"), indent=1, default=str)

    def run(self):
        if not os.path.exists(os.path.join(self.out, "ckpt.pt")) and not os.path.exists(os.path.join(self.out, "seed_eval.json")):
            self.eval_seed()
        super().run()

    def eval_seed(self):
        """the seed as step 0 of P1_MODE=legal sees it (legalised binary of the cone-basis arc), fields kept"""
        D, G = self.D, self.G
        t0 = time.time()
        with torch.no_grad():
            s = D.seed()
            legal = os.environ.get("P1_MODE", "soft") == "legal"
            b = D.binary(s, legal=legal)
            v0 = D.viol(b)
            if v0 > 0:
                b = D.legal_full(b)
            rho = torch.tensor(np.where(b, 1.0, EPS), dtype=torch.float64, device=DEV)
            J, res, st, fields = self.evaluate(rho, tol=1e-10, keep_fields=True)
        np.savez_compressed(os.path.join(self.out, "seed_fields.npz"), rho=rho.cpu().numpy().astype(np.float32), **fields)
        arc = G.arc_mask()
        out = {"J": float(J), "res": res, "viol_before": int(v0), "viol": int(D.viol(b)), "legal_view": legal,
               "cells_vs_plain_arc": int((b != arc).sum()), "iters": {k: v.get("fwd_iters") for k, v in st.items()},
               "t_s": time.time() - t0}
        json.dump(out, open(os.path.join(self.out, "seed_eval.json"), "w"), indent=1, default=float)
        log(f"[arc_opt:{self.name}] seed (step-0 view): J {float(J):.4f} | " + " | ".join(
            f"{k}: T_MS {q['T']['MS']:.3f} T_N {q['T']['N']:.3f} R {q['R']:.3f}" for k, q in res.items())
            + f" | {out['cells_vs_plain_arc']} cells differ from the plain arc mask")
        if getattr(self, "commit_cb", None):
            self.commit_cb()


if __name__ == "__main__":
    Campaign(sys.argv[1], sys.argv[2]).run()
