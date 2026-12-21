"""In-plane field-switched 1x2 magnon router, FDFD topology optimisation (nmag/freq_ip.py).

Bias 150 mT in plane along +x. Input: BV lead on the W face (as ipbend). Outputs: N (MSSW lead, perpendicular to the bias, as
the bend) and E (BV lead, straight through). Control: a thin current strip along y over the design region (ipcore.strip_field)
adds an in-plane Oersted field along x. Field off -> route W to N (fundamental MSSW mode); field on (SW_FIELD_MT under the
strip centre) -> route W to E. Each field state has its own equilibrium m0(rho) (Newton + equilibrium adjoint) and FDFD
operators; the objective sums both states, so one design serves both.

Instrument:
  * off state = ipbend's: pure-BV launch, P_inc, modal T_MS in the N lead (multimode). E output: calorimetric T_E and a
    modal split of the E lead into the BV wave and its forward exchange partner (basis and power per |amplitude|^2 from the
    straight-lead reference, calibrate_E).
  * on state: the strip's fringe field reaches the source (~2.5 % of SW_FIELD_MT at 1.5 um) and the launched power is
    sensitive to it (P_inc +2.6 % for +0.16 mT on the test mesh), so the launch (pure-BV combination, P_inc) is calibrated at
    the uniform bias + the fringe field at the source. The N lead runs under the strip, so its modal basis does not apply:
    on-state T_N is calorimetric (it is only the crosstalk). On-state target (SW_ON_TARGET): E = calorimetric T_E (all
    E-lead waves) or BV = modal T_BV, the launched BV wave only (a calorimetric target can be met through the forward
    exchange partner, k +26/um). The E window sees < 0.23 mT of fringe, so the field-free E basis holds in the on state
    (E - BV - EX < 0.5 % of P_inc).
Objective: J = mean over states and frequencies of (T_target - 1)^2 + SW_XW * T_cross^2  (off: target T_MS(N), cross T_E;
on: target T_E or T_BV, cross T_N). Phases, DRC and checkpoints are fdopt's (scripts/fdopt/fdopt.py, Campaign.run / finalize).

Usage: python ipswitch.py <device> <outdir>    env as ipbend + SW_FIELD_MT (5), SW_STRIP_X_NM 'a,b' (strip edges relative to
the design region's west edge, default the whole region), STRIP_H_NM (200), SW_XW (1.0), SW_ON_TARGET (E | BV),
SEED_MODE arcT (arc + straight).
"""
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

# E output lead: 2.5 um from the design region to the R pad (modal window 1.0-2.4 um, as the N lead)
IB.DEVICES["sw151"] = dict(IB.DEVICES["bend151"], east=250)
IB.DEVICES["swtest"] = dict(IB.DEVICES["bendtest"], east=200)


class SwitchGeometry(IB.Geometry):
    def __init__(self, name):
        super().__init__(name)
        c = self.c
        self.fixed_solid[self.dhi_x:self.nx, self.in_y[0]:self.in_y[1]] = 1.0
        self.design_mask = self.design_mask * (1.0 - self.fixed_solid)
        self.out_y = {"E": self.in_y}
        self.x_outE = self.dhi_x + self.outmon
        self.port_reg["E"] = (slice(self.x_outE, None), slice(None))
        self.win_x = (self.dhi_x + c["win_lo"], self.dhi_x + c["east"] - c["win_hi"])     # E modal window (nodes)

    def summary(self):
        d = super().summary()
        d.update(out_y=self.out_y, x_outE=self.x_outE, win_x=self.win_x)
        return d


class SwitchDesign(IB.BendDesign):
    def _seed(self):
        if os.environ.get("SEED_MODE", "arcT") == "arcT":
            return self.seed_arcT()
        if os.environ.get("SEED_MODE") == "arcTholes":
            return self.seed_arcTholes()
        return super()._seed()

    def seed_arcTholes(self):
        """arcT with holes inside the guides: 54-76% of |dJ/drho| lies inside the
        guides, where an arcT seed gives the legal-STE edge gradient no support; the holes put edges there from step 0.
        Discs of radius HOLE_RMIN_NM..HOLE_RMAX_NM (75..90; drawn holes below ~65 nm do not survive the 120 nm cone filter,
        GC_R_NM) centred on the two guide centrelines, aperiodic (centre spacing uniform in HOLE_SP_NM_MIN..MAX = 260..360 nm
        along each centreline, SEED_RNG), each with >= HOLE_WALL_NM (80) of
        material to the guide outline and to every other hole, and >= HOLE_MOUTH_NM (150) from the region faces (lead junctions
        untouched). RBF amplitudes from the signed distance to the holed outline, exactly as seed_arcT."""
        import random as _r
        from scipy import ndimage
        G = self.G
        nx, ny, f = G.dhi_x - G.dlo_x, G.dhi_y - G.dlo_y, 4
        X, Y = np.meshgrid((np.arange(nx * f) + 0.5) / f, (np.arange(ny * f) + 0.5) / f, indexing="ij")
        yc = 0.5 * (G.in_y[0] + G.in_y[1]) - G.dlo_y
        xc = 0.5 * (G.out_x["N"][0] + G.out_x["N"][1]) - G.dlo_x
        R = 0.5 * ((ny - yc) + xc)
        w = G.c["win"]
        guides = (np.abs(np.hypot(X, Y - ny) - R) <= w / 2) | (np.abs(Y - yc) <= w / 2)
        d_in = ndimage.distance_transform_edt(guides) / f                       # cells to the outline (inside the guides)
        nm = 1.0 / C.DXNM
        rmin, rmax = _f("HOLE_RMIN_NM", 75) * nm, _f("HOLE_RMAX_NM", 90) * nm
        wall, mouth = _f("HOLE_WALL_NM", 80) * nm, _f("HOLE_MOUTH_NM", 150) * nm
        spmin, spmax = _f("HOLE_SP_NM_MIN", 260) * nm, _f("HOLE_SP_NM_MAX", 360) * nm
        rng = _r.Random(_i("SEED_RNG", 1))
        paths = {"straight": [(x, yc) for x in np.arange(0.0, nx, 0.5)],
                 "arc": [(R * np.sin(t), ny - R * np.cos(t)) for t in np.linspace(0.0, np.pi / 2, int(np.pi * R))]}
        holes = []
        for pname, pts in paths.items():
            last, i = None, 0
            r, sp = rng.uniform(rmin, rmax), rng.uniform(spmin, spmax)
            while i < len(pts):
                px, py = pts[i]
                ok = (min(px, nx - px, py, ny - py) >= mouth + r
                      and d_in[min(int(px * f), nx * f - 1), min(int(py * f), ny * f - 1)] >= r + wall
                      and (last is None or np.hypot(px - last[0], py - last[1]) >= sp)
                      and all(np.hypot(px - h[0], py - h[1]) >= r + h[2] + wall for h in holes))
                if ok:
                    holes.append((px, py, r, pname))
                    last = (px, py)
                    r, sp = rng.uniform(rmin, rmax), rng.uniform(spmin, spmax)
                i += 1
        inside = guides.copy()
        for (hx, hy, hr, _) in holes:
            inside &= np.hypot(X - hx, Y - hy) > hr
        sd = (ndimage.distance_transform_edt(inside) - ndimage.distance_transform_edt(~inside)) / f * C.DX[0]
        sd = sd - _f("VTAPER_INSET_NM", 8.0) * 1e-9
        ci = np.clip(((self.CX.cpu().numpy() / C.DX[0] - G.dlo_x) * f).astype(int), 0, nx * f - 1)
        cj = np.clip(((self.CY.cpu().numpy() / C.DX[1] - G.dlo_y) * f).astype(int), 0, ny * f - 1)
        s = np.clip((sd[ci, cj] + self.cone_c) / self.L, -2.0, 1.0)
        self.seed_info = {"mode": "arcTholes", "R_cells": R, "width": w, "inset_nm": _f("VTAPER_INSET_NM", 8.0),
                          "rng": _i("SEED_RNG", 1), "n_solid_rbf": int((s > 0).sum()),
                          "holes_nm": [dict(path=p, cx=hx * C.DXNM, cy=hy * C.DXNM, r=hr * C.DXNM) for (hx, hy, hr, p) in holes]}
        log(f"[ipswitch:{G.name}] arc+straight seed with {len(holes)} holes (rng {_i('SEED_RNG', 1)}; "
            f"{sum(h[3] == 'straight' for h in holes)} straight, {sum(h[3] == 'arc' for h in holes)} arc; radius "
            f"{min(h[2] for h in holes) * C.DXNM:.0f}-{max(h[2] for h in holes) * C.DXNM:.0f} nm): arc radius {R*C.DXNM:.0f} nm, "
            f"width {w*C.DXNM:.0f} nm, {int((s > 0).sum())}/{s.size} RBFs positive")
        return torch.tensor(s, dtype=torch.float64, device=DEV)

    def seed_arcT(self):
        """The bend's quarter-annulus (W mouth -> N mouth) united with the straight guide W mouth -> E mouth: a T junction with
        both routes open. RBF amplitudes from the signed distance to the outline, as seed_arc."""
        from scipy import ndimage
        G = self.G
        nx, ny, f = G.dhi_x - G.dlo_x, G.dhi_y - G.dlo_y, 4
        X, Y = np.meshgrid((np.arange(nx * f) + 0.5) / f, (np.arange(ny * f) + 0.5) / f, indexing="ij")
        yc = 0.5 * (G.in_y[0] + G.in_y[1]) - G.dlo_y
        xc = 0.5 * (G.out_x["N"][0] + G.out_x["N"][1]) - G.dlo_x
        R = 0.5 * ((ny - yc) + xc)
        w = G.c["win"]
        inside = (np.abs(np.hypot(X, Y - ny) - R) <= w / 2) | (np.abs(Y - yc) <= w / 2)
        sd = (ndimage.distance_transform_edt(inside) - ndimage.distance_transform_edt(~inside)) / f * C.DX[0]
        sd = sd - _f("VTAPER_INSET_NM", 8.0) * 1e-9
        ci = np.clip(((self.CX.cpu().numpy() / C.DX[0] - G.dlo_x) * f).astype(int), 0, nx * f - 1)
        cj = np.clip(((self.CY.cpu().numpy() / C.DX[1] - G.dlo_y) * f).astype(int), 0, ny * f - 1)
        s = np.clip((sd[ci, cj] + self.cone_c) / self.L, -2.0, 1.0)
        self.seed_info = {"mode": "arcT", "R_cells": R, "width": w, "inset_nm": _f("VTAPER_INSET_NM", 8.0),
                          "n_solid_rbf": int((s > 0).sum())}
        log(f"[ipswitch:{G.name}] arc+straight seed: arc radius {R*C.DXNM:.0f} nm, width {w*C.DXNM:.0f} nm, "
            f"{int((s > 0).sum())}/{s.size} RBFs positive")
        return torch.tensor(s, dtype=torch.float64, device=DEV)


class Campaign(IB.Campaign):
    def __init__(self, name, outdir):
        self.name, self.out = name, outdir
        os.makedirs(outdir, exist_ok=True)
        G = self.G = SwitchGeometry(name)
        self.D = SwitchDesign(G)
        fch = list(G.c["channels"])                                  # frequency channels ('6.100', ...)
        freqs = [ch["f0"] for ch in fch]
        sx = os.environ.get("SW_STRIP_X_NM")
        xa, xb = ((G.dlo_x + float(v) / C.DXNM for v in sx.split(",")) if sx else (G.dlo_x, G.dhi_x))
        h = _f("STRIP_H_NM", 200.0) * 1e-9
        self.B_on = _f("SW_FIELD_MT", 5.0)
        H_on, I_on = C.strip_field(G.nx, G.ny, xa, xb, h, self.B_on * 1e-3)
        fr = lambda i: float(H_on[0, i, 0]) * C.MU0                  # strip field (T) at node column i
        self.fringe_src = fr(G.s0)
        self.strip = {"x_a": xa, "x_b": xb, "h_m": h, "w_m": (xb - xa) * C.DX[0], "B_on_mT": self.B_on, "I_on_mA": I_on * 1e3,
                      "fringe_mT": {"source": fr(G.s0) * 1e3, "x_in": fr(G.x_in) * 1e3, "E_window": [fr(G.win_x[0]) * 1e3, fr(G.win_x[1]) * 1e3],
                                    "N_lead": fr((G.out_x["N"][0] + G.out_x["N"][1]) // 2) * 1e3}}
        log(f"[ipswitch:{name}] mesh {G.nx}x{G.ny}, design x[{G.dlo_x},{G.dhi_x}) y[{G.dlo_y},{G.dhi_y}), E lead y{G.in_y} window x{G.win_x}; "
            f"strip x[{xa:.0f},{xb:.0f}] h {h*1e9:.0f} nm, on-state {self.B_on:g} mT under the centre ({I_on*1e3:.1f} mA), fringe "
            + ", ".join(f"{k} {v}" for k, v in self.strip["fringe_mT"].items()) + " mT")
        t0 = time.time()
        self.state = C.make_state(G.rho_ref, G.bias)
        bias0 = G.bias
        # on-state launch: the field-free instrument recalibrated at the bias + the strip's fringe field at the source
        G.bias = C.bias_vec(G.c["bias_T"] + self.fringe_src, G.c["bias_deg"])
        self.S = C.IPSolver(self.state, G.alpha, G.bias, freqs)
        self.calibrate()
        on = (self.masks, self.P_inc, self.calib)
        G.bias = bias0
        self.S = C.IPSolver(self.state, G.alpha, G.bias, freqs)
        self.calibrate()                                             # off-state launch + N-lead modal bases (self.basis)
        off = (self.masks, self.P_inc, self.calib)
        self.calibrate_E(fch)
        log(f"[ipswitch:{name}] calibration {time.time()-t0:.0f}s; P_inc on/off " +
            " ".join(f"{k} {on[1][k] / off[1][k]:.4f}" for k in off[1]))
        XW = _f("SW_XW", 1.0)
        n = 2 * len(fch)
        self.chans = []
        on_tgt = os.environ.get("SW_ON_TARGET", "E")
        assert on_tgt in ("E", "BV"), on_tgt
        for stn, tgt, cross in (("off", "MS", "E"), ("on", on_tgt, "N")):
            for ch in fch:
                self.chans.append(dict(name=f"{stn}_{ch['name']}", f0=ch["f0"], state=stn, fname=ch["name"],
                                       targets={tgt: (1.0, 1.0 / n), cross: (0.0, XW / n)}))
        self.masks = {f"{stn}_{k}": v for stn, inst in (("off", off), ("on", on)) for k, v in inst[0].items()}
        self.P_inc = {f"{stn}_{k}": v for stn, inst in (("off", off), ("on", on)) for k, v in inst[1].items()}
        keep = ("f0", "P_inc", "P_back_over_P", "dsrc", "launch_coef", "bv_k", "lead_waves", "purity")
        self.calib = {**{f"off_{k}": v for k, v in off[2].items()},
                      **{f"on_{k}": {kk: vv for kk, vv in v.items() if kk in keep} for k, v in on[2].items()},
                      "E": self.calibE, "strip": self.strip}
        G.c["channels"] = self.chans
        self.S_state = {"off": self.S, "on": C.IPSolver(self.state, G.alpha, G.bias, freqs, h_map=H_on)}
        json.dump({**G.summary(), "calib": self.calib}, open(os.path.join(outdir, "geom.json"), "w"), indent=1, default=str)
        for lab, fill in (("all-solid", 1.0), ("all-void", 0.0)):
            b = ((G.fixed_solid + G.design_mask * fill) >= 0.5).cpu().numpy()
            bl = self.D.legal_full(b)
            log(f"[ipswitch:{name}] fixed-geometry check ({lab} design): {self.D.viol(b)} DRC cells raw, {self.D.viol(bl)} after "
                f"legalisation ({int((bl != b).sum())} cells changed)")

    # ---------------------------------------------------------------------------------------- E-lead modal basis
    def calibrate_E(self, fch):
        """BV lead along +x: waves in the E window of the straight-lead reference (pure-BV launch) and of one line source
        (BV + forward exchange partner); one shared-pole matrix pencil gives k and profiles; the power per |amplitude|^2 of
        the BV wave from the pure launch (F_BV = flux through the window start / |a_BV|^2), of the exchange wave from the
        single source (its flux minus the BV part)."""
        G, S = self.G, self.S
        rho, th = G.rho_ref, self.th_ref
        S.setup(rho, th)
        lo, hi = G.in_y
        x0, x1 = G.win_x
        rn = C.node_rho(rho)
        self.basisE, self.calibE = {}, {}
        for ch in fch:
            f, name = ch["f0"], ch["name"]
            A = C.line_source(G.nx, G.ny, "x", G.s0, lo, hi, 1, G.th_bias)
            with torch.no_grad():
                xr = S.solve(rho, th, f, self.masks[name], key="refE", tol=1e-10)
                xa = S.solve(rho, th, f, A, key="calE", tol=1e-10)

            def snap(x):
                return torch.cat([x[0][x0:x1, lo:hi + 1], x[1][x0:x1, lo:hi + 1]], 1).cpu().numpy()
            Cm = np.concatenate([snap(xr), snap(xa)], 1)
            z, amps, res = IB.pencil(Cm, 4)
            k = 1j * np.log(z) / C.DX[0]
            keep = [j for j in range(len(k)) if abs(k[j].imag) < _f("CAL_KIM_MAX", 1.0e6)]
            ns = Cm.shape[1] // 2
            profs = []
            for j in keep:
                ar, aa = amps[j, :ns], amps[j, ns:]
                u = ar if np.linalg.norm(ar) >= np.linalg.norm(aa) else aa
                u = u / np.linalg.norm(u)
                profs.append(u * np.exp(-1j * np.angle(u[np.argmax(np.abs(u))])))
            kk = k[keep]
            pr = np.array([np.linalg.norm(amps[j, :ns]) for j in keep])
            pa = np.array([np.linalg.norm(amps[j, ns:]) for j in keep])
            iBV = int(np.argmax(pr))                                     # the pure launch carries the BV wave only
            oth = [i for i in range(len(keep)) if i != iBV and kk[i].real > 0 and abs(kk[i].imag) < 0.3e6]
            iEX = max(oth, key=lambda i: pa[i]) if oth else None
            labels = [("BV" if i == iBV else ("EX" if i == iEX else f"e{i}")) for i in range(len(keep))]
            B = IB.ModeBasis(kk, profs, np.zeros(len(keep)), labels, along="x")
            WDr = S.ops[f].alpha * rn * (xr[0].abs() ** 2 + xr[1].abs() ** 2)
            WDa = S.ops[f].alpha * rn * (xa[0].abs() ** 2 + xa[1].abs() ** 2)
            ar_ = B.amps(xr[:, x0:x1, lo:hi + 1].permute(0, 2, 1)).cpu().numpy()
            aa_ = B.amps(xa[:, x0:x1, lo:hi + 1].permute(0, 2, 1)).cpu().numpy()
            fr_, fa_ = float(WDr[x0:].sum()), float(WDa[x0:].sum())
            F = np.zeros(len(keep))
            F[iBV] = fr_ / abs(ar_[iBV]) ** 2
            if iEX is not None:
                F[iEX] = max(fa_ - F[iBV] * abs(aa_[iBV]) ** 2, 0.0) / abs(aa_[iEX]) ** 2
            B.F = F
            self.basisE[name] = B
            P = self.P_inc[name]
            self.calibE[name] = {"k": [[float(v.real), float(v.imag)] for v in kk], "labels": labels, "F": F.tolist(),
                                 "pencil_resid": res, "ref_T_BV": float(F[iBV] * abs(ar_[iBV]) ** 2 / P),
                                 "ref_T_E": float(WDr[G.port_reg["E"]].sum() / P),
                                 "ref_EX_share": float(F[iEX] * abs(ar_[iEX]) ** 2 / fr_) if iEX is not None else None,
                                 "basis": B.to_json()}
            log(f"[ipswitch:{self.name}] {name}: E-lead basis " + "; ".join(
                f"{labels[i]} k {kk[i].real/1e6:+.2f}{kk[i].imag/1e6:+.3f}j" for i in range(len(keep))) +
                f" (pencil resid {res:.1e}); straight reference: T_BV {self.calibE[name]['ref_T_BV']:.4f}, calorimetric T_E "
                f"{self.calibE[name]['ref_T_E']:.4f}, exchange share {self.calibE[name]['ref_EX_share']}")
        S.x0 = {}
        S.release()

    # ---------------------------------------------------------------------------------------- readout / evaluate
    def readout(self, x, rho, ch, S=None):
        G = self.G
        S = S or self.S_state[ch["state"]]
        al = S.ops[ch["f0"]].alpha
        WD = al * C.node_rho(rho) * (x[0].abs() ** 2 + x[1].abs() ** 2)
        P = self.P_inc[ch["name"]]
        D_in = WD[G.x_in:].sum()
        TN = WD[G.port_reg["N"]].sum() / P
        TE = WD[G.port_reg["E"]].sum() / P
        lo, hi = G.out_x["N"]
        B = self.basis[ch["fname"]]
        a = B.amps(x[:, lo:hi + 1, G.win_y[0]:G.win_y[1]])
        Tm = torch.tensor(B.F, dtype=torch.float64, device=x.device) * a.abs() ** 2 / P
        BE = self.basisE[ch["fname"]]
        lo2, hi2 = G.in_y
        aE = BE.amps(x[:, G.win_x[0]:G.win_x[1], lo2:hi2 + 1].permute(0, 2, 1))
        TmE = torch.tensor(BE.F, dtype=torch.float64, device=x.device) * aE.abs() ** 2 / P
        modes = {f"N_{B.labels[j]}": Tm[j] for j in range(len(B.labels)) if B.F[j] > 0}
        modes.update({f"E_{BE.labels[j]}": TmE[j] for j in range(len(BE.labels)) if BE.F[j] > 0})
        return {"T": {"MS": Tm[B.labels.index("MS")], "N": TN, "E": TE, "BV": TmE[BE.labels.index("BV")]},
                "R": 1.0 - D_in / P, "loss": D_in / P - TN - TE, "modes": modes}

    def evaluate(self, rho, want_grad=True, tol=None, keep_fields=False):
        """Both field states in turn. Two states' preconditioners do not fit on an 80 GB A100 together (sw151), so each
        state's objective is back-propagated to rho (equilibrium + FDFD adjoints) and its solver released before the next
        state is set up; the returned J is J_value + <rho, dJ/drho> - const, whose gradient through rho (-> s) is exact."""
        grad = rho.requires_grad and torch.is_grad_enabled()
        g_rho = torch.zeros_like(rho) if grad else None
        Jv = 0.0
        res, fields, stats, self.eq_stats = {}, {}, {}, {}
        t_setup = 0.0
        for stn, S in self.S_state.items():
            eqs = {}
            th = S.equilibrium(rho, stats=eqs)
            S.setup(rho.detach(), th.detach())
            t_setup += S.t_setup
            self.eq_stats[stn] = eqs
            Js = 0.0
            for ch in self.chans:
                if ch["state"] != stn:
                    continue
                st = {}
                x = S.solve(rho, th, ch["f0"], self.masks[ch["name"]], key=ch["name"], tol=tol, stats=st)
                r = self.readout(x, rho, ch, S)
                for p, (tgt, w) in ch["targets"].items():
                    Js = Js + w * (r["T"][p] - tgt) ** 2
                res[ch["name"]] = {"T": {p: float(v.detach()) for p, v in r["T"].items()}, "R": float(r["R"].detach()),
                                   "loss": float(r["loss"].detach()), "modes": {k: float(v.detach()) for k, v in r["modes"].items()}}
                stats[ch["name"]] = st
                if keep_fields:
                    fields[ch["name"]] = x.detach().cpu().numpy().astype(np.complex64)
            if keep_fields:
                fields[f"theta_{stn}"] = th.detach().cpu().numpy().astype(np.float32)
            if grad and torch.is_tensor(Js):
                (g,) = torch.autograd.grad(Js, rho)
                g_rho += g
            Jv += float(Js)
            del th, x
            S.release()                                   # one state's preconditioner on the GPU at a time
        self.S.t_setup = t_setup
        if grad:
            J = Jv + (rho * g_rho).sum() - float((rho.detach() * g_rho).sum())
        else:
            J = torch.tensor(Jv, dtype=torch.float64)
        return J, res, stats, fields


if __name__ == "__main__":
    name, outdir = sys.argv[1], sys.argv[2]
    Campaign(name, outdir).run()
