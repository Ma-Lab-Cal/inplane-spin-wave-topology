"""In-plane 1:3 FAN-OUT (cross junction) at the bend's operating point (150 mT): FDFD topology optimisation
(nmag/freq_ip.py), fdopt phases / DRC.

Bias 150 mT in plane along +x, 6.08 / 6.10 / 6.12 GHz. Input: the W BV lead with the
pure-BV launch of ipbend. Outputs (350 nm leads):
  N  MSSW lead across the bias (as the bend): modal power in the bulk (n = 1) MSSW mode, basis of ipbend.calibrate_output;
  E  BV lead straight through: modal power in the launched BV wave (ipswitch.calibrate_E basis; a calorimetric E target lets
     the optimiser feed the forward exchange partner);
  S  MSSW lead, the mirror image of N.
Target: 1/3 of the incident BV power in each: J = (1/n_f) sum_f sum_{p in N,E,S} (T_p(f) - 1/3)^2.

Mirror symmetry (exact, checked numerically): with the bias along x and a single layer, the linearised in-plane
operator maps onto itself under y -> -y (x1, x2 unchanged at mirrored nodes, th -> -th). The device is built to mirror onto itself
about the input centreline (node j <-> ny - j) and the design is mirror-symmetric by parameterisation (fdopt mirror_y: RBF row
j tied to row nrbf-1-j, symmetric DRC projection), so T_S = T_N for every design; S is read with the N basis on the y-flipped
S window (exactly the N readout of the mirrored device) and kept in the objective as a check.

Mesh budget: the block-Thomas preconditioner peaks at ~30 n s^2 bytes (n = nx + 1, s = 2 (ny + 1); iptri MEMORY RULE), so with
leads on three faces the N/S leads are shorter than the bend's (150 vs 250 cells to the pad; MSSW pads 150 cells, |r|^2 6.6e-8
at 6.1 GHz, runs/ipopt/leads/absorber_6p1.json) and the modal windows start 0.6 um from the design region (bend: 1.0 um).
Usage: python ipfan.py <device> <outdir>    env as ipbend (N1..N4, LR*, DRC_R_NM, GC_R_NM, P1_MODE, BETA1, SEED_MODE ...)
"""
from __future__ import annotations

import json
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
import ipswitch as ISW  # noqa: E402

log, _f, _i = C.log, C._f, C._i
DEV = C.DEV

# fan151: the bend151 region (1.51 um, 27 x 27 RBF cones, 350 nm leads centred on the W / N / E / S faces), W and E BV pads
# 250 cells, N and S MSSW pads 150 cells, N / S leads 150 cells to the pad (calorimetric port from 50, modal window 60..140),
# E lead 200 cells (modal window 60..190). margin_S = padB + out_len puts the S lead below the region (ipbend layout).
# Mesh 961 x 751: n s^2 = 962 * 1504^2 = 2.18e9 -> preconditioner peak ~65 GiB (tri125 2.12e9 -> 63 GiB on an A100-80GB).
IB.DEVICES["fan151"] = dict(IB.DEVICES["bend151"], src_gap=100, east=200, padB=150, padT=150, out_len=150, outmon=50,
                            win_lo=60, win_hi=10, margin_S=300, mirror_y=True)
# local test mesh (code paths only; fits a 16 GB GPU): 150 mT as production
IB.DEVICES["fantest"] = dict(IB.DEVICES["bendtest"], padL=100, padR=100, padB=80, padT=80, src_gap=60, east=80, out_len=80,
                             outmon=25, win_lo=30, win_hi=8, margin_S=160, bias_T=0.15, mirror_y=True)
PORTS = ("N", "E", "S")


class FanGeometry(ISW.SwitchGeometry):
    """ipswitch's W / N / E geometry plus the S lead (mirror of N) and the S pad."""

    def __init__(self, name):
        super().__init__(name)
        c = self.c
        assert c["margin_S"] == c["padB"] + c["out_len"], "S lead + pad below the region"
        lo, hi = self.out_x["N"]
        self.fixed_solid[lo:hi, 0:self.dlo_y] = 1.0
        self.design_mask = self.design_mask * (1.0 - self.fixed_solid)
        self.alpha = C.quartic_alpha(self.nx, self.ny, L=c["padL"], R=c["padR"], B=c["padB"], T=c["padT"])
        self.y_outS = self.dlo_y - self.outmon
        self.port_reg["S"] = (slice(None), slice(0, self.y_outS + 1))
        self.win_yS = (self.ny - self.win_y[1] + 1, self.ny - self.win_y[0] + 1)     # node slice, ascending (mirror of win_y)
        # the whole device mirrors onto itself (node j <-> ny - j; cell j <-> ny - 1 - j)
        assert self.in_y[0] + self.in_y[1] == self.ny, (self.in_y, self.ny)
        assert self.y_outS == self.ny - self.y_outN, (self.y_outS, self.y_outN, self.ny)
        for nm_, t in (("fixed_solid", self.fixed_solid), ("design_mask", self.design_mask), ("rho_ref", self.rho_ref)):
            assert torch.equal(t, t.flip(1)), f"{nm_} not mirror symmetric"
        assert torch.allclose(self.alpha, self.alpha.flip(1), rtol=0, atol=1e-15), "alpha not mirror symmetric"

    def summary(self):
        d = super().summary()
        d.update(y_outS=self.y_outS, win_yS=self.win_yS, ports=PORTS)
        return d


class FanDesign(ISW.SwitchDesign):
    def _seed(self):
        if os.environ.get("SEED_MODE", "arcX") == "arcX":
            return self.seed_arcX()
        return super()._seed()

    def seed_arcX(self):
        """The bend's quarter-annulus W mouth -> N mouth, its mirror W mouth -> S mouth and the straight guide W mouth -> E mouth
        (all the lead width): every route open. RBF amplitudes from the signed distance to the outline, as seed_arc."""
        from scipy import ndimage
        G = self.G
        nx, ny, f = G.dhi_x - G.dlo_x, G.dhi_y - G.dlo_y, 4
        X, Y = np.meshgrid((np.arange(nx * f) + 0.5) / f, (np.arange(ny * f) + 0.5) / f, indexing="ij")
        yc = 0.5 * (G.in_y[0] + G.in_y[1]) - G.dlo_y
        xc = 0.5 * (G.out_x["N"][0] + G.out_x["N"][1]) - G.dlo_x
        assert abs(yc - ny / 2) < 1e-9, (yc, ny)
        R = 0.5 * ((ny - yc) + xc)
        w = G.c["win"]
        inside = ((np.abs(np.hypot(X, Y - ny) - R) <= w / 2) | (np.abs(np.hypot(X, Y) - R) <= w / 2)
                  | (np.abs(Y - yc) <= w / 2))
        sd = (ndimage.distance_transform_edt(inside) - ndimage.distance_transform_edt(~inside)) / f * C.DX[0]
        sd = sd - _f("VTAPER_INSET_NM", 8.0) * 1e-9
        ci = np.clip(((self.CX.cpu().numpy() / C.DX[0] - G.dlo_x) * f).astype(int), 0, nx * f - 1)
        cj = np.clip(((self.CY.cpu().numpy() / C.DX[1] - G.dlo_y) * f).astype(int), 0, ny * f - 1)
        s = np.clip((sd[ci, cj] + self.cone_c) / self.L, -2.0, 1.0)
        self.seed_info = {"mode": "arcX", "R_cells": R, "width": w, "inset_nm": _f("VTAPER_INSET_NM", 8.0),
                          "n_solid_rbf": int((s > 0).sum())}
        log(f"[ipfan:{G.name}] arcX seed (straight W->E + arcs W->N, W->S): arc radius {R*C.DXNM:.0f} nm, width {w*C.DXNM:.0f} nm, "
            f"{int((s > 0).sum())}/{s.size} RBFs positive")
        return torch.tensor(s, dtype=torch.float64, device=DEV)


class Campaign(ISW.Campaign):
    def __init__(self, name, outdir):
        self.name, self.out = name, outdir
        os.makedirs(outdir, exist_ok=True)
        G = self.G = FanGeometry(name)
        self.D = FanDesign(G)
        assert self.D.sym, "fan devices are mirror-symmetric by parameterisation (mirror_y)"
        fch = list(G.c["channels"])
        log(f"[ipfan:{name}] mesh {G.nx}x{G.ny} @ {C.DXNM:.0f} nm, design {G.c['SX']}x{G.c['SY']} at x[{G.dlo_x},{G.dhi_x}) "
            f"y[{G.dlo_y},{G.dhi_y}), input y{G.in_y}; N/S leads x{G.out_x['N']}, E lead y{G.in_y}; modal windows N y{G.win_y} "
            f"S y{G.win_yS} (flipped) E x{G.win_x}; bias {G.c['bias_T']*1e3:.0f} mT at {G.c['bias_deg']:g} deg; channels "
            f"{[ch['name'] for ch in fch]}")
        t0 = time.time()
        self.state = C.make_state(G.rho_ref, G.bias)
        self.S = C.IPSolver(self.state, G.alpha, G.bias, [ch["f0"] for ch in fch])
        self.calibrate()                       # ipbend: pure-BV launch, P_inc, N-lead (MSSW) modal basis
        self.calibrate_E(fch)                  # ipswitch: E-lead (BV) modal basis on the straight W->E reference
        log(f"[ipfan:{name}] calibration {time.time()-t0:.0f}s")
        n = len(fch)
        tgt = _f("FAN_TARGET", 1.0 / 3.0)
        for ch in fch:
            ch["targets"] = {p: (tgt, 1.0 / n) for p in PORTS}
        self.chans = fch
        json.dump({**G.summary(), "calib": {**self.calib, "E": self.calibE}}, open(os.path.join(outdir, "geom.json"), "w"),
                  indent=1, default=str)
        for lab, fill in (("all-solid", 1.0), ("all-void", 0.0)):
            b = ((G.fixed_solid + G.design_mask * fill) >= 0.5).cpu().numpy()
            bl = self.D.legal_full(b)
            log(f"[ipfan:{name}] fixed-geometry check ({lab} design): {self.D.viol(b)} DRC cells raw, {self.D.viol(bl)} after "
                f"legalisation ({int((bl != b).sum())} cells changed)")

    def readout(self, x, rho, ch, S=None):
        G = self.G
        al = self.S.ops[ch["f0"]].alpha
        WD = al * C.node_rho(rho) * (x[0].abs() ** 2 + x[1].abs() ** 2)
        P = self.P_inc[ch["name"]]
        D_in = WD[G.x_in:].sum()
        Tc = {p: WD[G.port_reg[p]].sum() / P for p in PORTS}
        lo, hi = G.out_x["N"]
        B = self.basis[ch["name"]]
        Ft = torch.tensor(B.F, dtype=torch.float64, device=x.device)
        TmN = Ft * B.amps(x[:, lo:hi + 1, G.win_y[0]:G.win_y[1]]).abs() ** 2 / P
        TmS = Ft * B.amps(x[:, lo:hi + 1, G.win_yS[0]:G.win_yS[1]].flip(2)).abs() ** 2 / P
        BE = self.basisE[ch["name"]]
        a, b = G.in_y
        TmE = torch.tensor(BE.F, dtype=torch.float64, device=x.device) * BE.amps(
            x[:, G.win_x[0]:G.win_x[1], a:b + 1].permute(0, 2, 1)).abs() ** 2 / P
        jMS, jBV = B.labels.index("MS"), BE.labels.index("BV")
        modes = {f"N_{B.labels[j]}": TmN[j] for j in range(len(B.labels)) if B.F[j] > 0}
        modes.update({f"S_{B.labels[j]}": TmS[j] for j in range(len(B.labels)) if B.F[j] > 0})
        modes.update({f"E_{BE.labels[j]}": TmE[j] for j in range(len(BE.labels)) if BE.F[j] > 0})
        return {"T": {"N": TmN[jMS], "E": TmE[jBV], "S": TmS[jMS], "Nc": Tc["N"], "Ec": Tc["E"], "Sc": Tc["S"]},
                "R": 1.0 - D_in / P, "loss": D_in / P - Tc["N"] - Tc["E"] - Tc["S"], "modes": modes}

    evaluate = IB.Campaign.evaluate            # one field state: ipbend's evaluate (equilibrium adjoint, FDFD, targets)


if __name__ == "__main__":
    name, outdir = sys.argv[1], sys.argv[2]
    Campaign(name, outdir).run()
