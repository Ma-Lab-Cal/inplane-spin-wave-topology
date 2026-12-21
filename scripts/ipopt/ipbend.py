"""In-plane 90-degree bend: BVMSW in -> MSSW out, FDFD topology optimisation (nmag/freq_ip.py).

Bias in plane along +x. Input lead (W face, along x, k || M): backward-volume waves; output lead (N face, along y, k _|_ M):
Damon-Eshbach / MSSW. Same film, grid, leads (350 nm), RBF level-set parameterisation, DRC protocol and phase schedule as the
FVMSW FDFD campaigns (scripts/fdopt/fdopt.py: Design, Campaign.run/finalize are reused unchanged).

Physics specific to in-plane leads (scripts/ipopt/lead_scan.py):
  * the BV lead carries, at the same frequency and transverse order, the backward-volume wave (dipolar branch, k < 0 in the
    e^{i(wt - kx)} convention for energy flowing +x) AND a forward exchange-branch wave (large k). The drive is a PURE BV
    launch: two line sources dsrc cells apart combined with the inverse of their launch matrix (shared-pole matrix pencil on
    the straight-lead reference), so P_inc is the BV power alone;
  * the MSSW lead carries the bulk DE mode plus edge modes (low internal field at the edges perpendicular to M) and possibly
    higher width modes. The objective is the power in the BULK DE mode, T_MS = F_MS |a_MS|^2 / P_inc, with a_MS the
    least-squares amplitude over a window of the output lead in the basis of all forward modes of a straight 350 nm MSSW
    lead (calibrated on an auxiliary straight lead: profiles, k, and the power per |amplitude|^2 F_j fitted from
    calorimetric pad dissipation of six launches, D = sum_j F_j |a_j|^2). The calorimetric total T_N is kept as a check.
Equilibrium: m0(rho) solved by Newton every step; the gradient includes the equilibrium adjoint (implicit function theorem).
Void "ghost" nodes are damped (GHOST_ALPHA, default 0.5): above f_H they would otherwise carry propagating exchange waves.

Usage: python ipbend.py <device> <outdir>     env as fdopt (N1 N2 N3 N4, LR*, GC_*, DRC_R_NM, ...)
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
import fdopt as FD  # noqa: E402
from nmag import minwidth as MW  # noqa: E402

log, _f, _i = C.log, C._f, C._i
DEV = C.DEV

DEVICES = {
    # bend125: 1.25 um square design region (odd size: the 35-cell leads are centred on it and the quarter-arc seed meets
    # both mouths exactly), leads 350 nm, port plane 1 um out, pads sized by scripts/ipopt/absorber scan.
    "bend125": dict(SX=125, SY=125, win=35, wout=35, corner=20, nrbf=22, hole_n=3, padL=250, padR=300, padT=300,
                    src_gap=150, out_len=150, margin_S=20, east=50, outmon=100, win_lo=40, win_hi=10,
                    bias_T=0.1, bias_deg=0.0, channels=None),
    # bend151 (2026-10-26): production device. 150 mT along +x, 6.08/6.10/6.12 GHz (scripts/ipopt/lead_scan.py: the 350 nm BV
    # lead carries only the even BV wave (k -7.4/um, lambda 850 nm) + its exchange partner (k +26.4/um) in 5.9-6.35 GHz; the
    # MSSW lead carries n=1 (k 19.1/um), n=2, n=3 and the edge pair, the next mode from ~6.25 GHz; an 80 nm bar across the
    # field keeps ~50 mT internal field). 1.51 um region (odd: leads centred, the arc seed meets both mouths). Pads
    # (absorber_ip.py @ 6.1 GHz): BV 250 cells |r|^2 1e-6, MSSW 200 cells 3e-8. Modal window 1.0-2.4 um up the output lead.
    "bend151": dict(SX=151, SY=151, win=35, wout=35, corner=20, nrbf=27, hole_n=3, padL=250, padR=250, padT=200,
                    src_gap=150, out_len=250, margin_S=20, east=50, outmon=100, win_lo=100, win_hi=10,
                    bias_T=0.15, bias_deg=0.0, channels=None),
    # small local test mesh (code paths only; pads too short for production accuracy)
    "bendtest": dict(SX=61, SY=61, win=35, wout=35, corner=10, nrbf=12, hole_n=2, padL=120, padR=120, padT=120,
                     src_gap=80, out_len=200, margin_S=15, east=20, outmon=100, win_lo=100, win_hi=8,
                     bias_T=0.1, bias_deg=0.0, channels=None),
}
SRC_OFF = 10
IN_GUARD = 20


def channels_for(c):
    if c.get("channels"):
        return c["channels"]
    f0 = _f("F0_GHZ", 6.1); df = _f("DF_MHZ", 20.0) * 1e-3
    fs = [f0 - df, f0, f0 + df] if _i("NCH", 3) == 3 else [f0]
    return [dict(name=f"{f:.3f}", f0=f * 1e9, targets={"MS": (1.0, 1.0 / len(fs))}) for f in fs]


class Geometry:
    def __init__(self, name):
        c = dict(DEVICES[name])
        c["bias_T"] = _f("BIAS_T", c["bias_T"])
        c["bias_deg"] = _f("BIAS_DEG", c["bias_deg"])       # 2026-10-29: bias-angle sweep (transition diagnostics); default unchanged
        c["channels"] = channels_for(c)
        self.name, self.c = name, c
        SX, SY, w, wo = c["SX"], c["SY"], c["win"], c["wout"]
        self.s0 = c["padL"] + SRC_OFF
        self.dlo_x = self.s0 + c["src_gap"]
        self.dhi_x = self.dlo_x + SX
        self.nx = self.dhi_x + c["east"] + c["padR"]
        self.dlo_y = c["margin_S"]
        self.dhi_y = self.dlo_y + SY
        self.ny = self.dhi_y + c["out_len"] + c["padT"]
        self.cyc = (self.dlo_y + self.dhi_y) // 2 + int(c.get("in_off", 0))   # in_off: input axis off the region centre (fyB, 2026-11-03)
        self.cxc = (self.dlo_x + self.dhi_x) // 2
        self.in_y = (self.cyc - w // 2, self.cyc - w // 2 + w)
        self.out_x = {"N": (self.cxc - wo // 2, self.cxc - wo // 2 + wo)}
        self.out_y = {}
        self.x_in = self.dlo_x - IN_GUARD
        self.outmon = c["outmon"]
        self.y_outN = self.dhi_y + self.outmon
        self.port_reg = {"N": (slice(None), slice(self.y_outN, None))}
        self.win_y = (self.dhi_y + c["win_lo"], self.dhi_y + c["out_len"] - c["win_hi"])      # modal window (nodes)
        nx, ny = self.nx, self.ny
        fs = torch.zeros((nx, ny), dtype=torch.float64, device=DEV)
        fs[0:self.dlo_x, self.in_y[0]:self.in_y[1]] = 1.0
        lo, hi = self.out_x["N"]
        fs[lo:hi, self.dhi_y:ny] = 1.0
        dm = torch.zeros_like(fs)
        Rc = c["corner"]
        xs = torch.arange(SX, dtype=torch.float64, device=DEV)[:, None]
        ys = torch.arange(SY, dtype=torch.float64, device=DEV)[None, :]
        dxc = torch.clamp(Rc - xs, min=0) + torch.clamp(xs - (SX - 1 - Rc), min=0)
        dyc = torch.clamp(Rc - ys, min=0) + torch.clamp(ys - (SY - 1 - Rc), min=0)
        dm[self.dlo_x:self.dhi_x, self.dlo_y:self.dhi_y] = ((dxc ** 2 + dyc ** 2) <= Rc ** 2).to(torch.float64)
        self.fixed_solid = fs
        self.design_mask = dm * (1.0 - fs)
        self.alpha = C.quartic_alpha(nx, ny, L=c["padL"], R=c["padR"], T=c["padT"])
        rr = torch.full((nx, ny), C.EPS, dtype=torch.float64, device=DEV)
        rr[:, self.in_y[0]:self.in_y[1]] = 1.0
        self.rho_ref = rr
        self.bias = C.bias_vec(c["bias_T"], c["bias_deg"])
        self.th_bias = math.radians(c["bias_deg"])

    def summary(self):
        return {"name": self.name, "nx": self.nx, "ny": self.ny, "dxnm": C.DXNM, "s0": self.s0, "dlo_x": self.dlo_x,
                "dhi_x": self.dhi_x, "dlo_y": self.dlo_y, "dhi_y": self.dhi_y, "in_y": self.in_y, "out_x": self.out_x,
                "x_in": self.x_in, "y_outN": self.y_outN, "win_y": self.win_y,
                "port_reg": {p: [[r[0].start, r[0].stop], [r[1].start, r[1].stop]] for p, r in self.port_reg.items()},
                "c": {k: v for k, v in self.c.items()}, "Ms": C.Ms, "A": C.A_EX, "alpha": C.ALPHA, "h0": C.H0,
                "bias_A_per_m": self.bias, "ghost_alpha": _f("GHOST_ALPHA", 0.5)}


# ============================================================================================ mode tools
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
    return z, amps, resid


def combine(pairs):
    mc = 0; ms = 0
    for c_, (a, b) in pairs:
        c_ = complex(c_)
        mc = mc + c_.real * a + c_.imag * b
        ms = ms + c_.real * b - c_.imag * a
    return mc, ms


class ModeBasis:
    """Least-squares modal amplitudes over a window of a lead: field x[:, i0:i1 (cross), j0:j1 (along)] (or transposed for
    leads along x) ~ sum_m a_m u_m(cross) z_m^(along index). Linear in x (differentiable)."""

    def __init__(self, ks, profs, F, labels, along="y", dx=C.DX[0]):
        self.k = np.asarray(ks); self.u = [np.asarray(p) for p in profs]; self.F = np.asarray(F); self.labels = list(labels)
        self.along, self.dx = along, dx
        self._Q = None

    def matrix(self, n_along, dev):
        cols = []
        z = np.exp(-1j * self.k * self.dx)
        for m in range(len(self.k)):
            cols.append(np.outer(z[m] ** np.arange(n_along), self.u[m]).reshape(-1))      # (along, cross*2) row-major
        V = np.stack(cols, 1)
        Q = np.linalg.pinv(V)
        return torch.tensor(Q, dtype=torch.complex128, device=dev), V

    def amps(self, xw):
        """xw: (2, n_cross, n_along) complex torch (component, cross, along) -> amplitudes (M,)"""
        n_along = xw.shape[2]
        if self._Q is None or self._Q[0] != n_along:
            Q, V = self.matrix(n_along, xw.device)
            self._Q = (n_along, Q, V)
        vec = xw.permute(2, 0, 1).reshape(-1)              # along-major, then (comp, cross) -> matches u = [x1 cross, x2 cross]
        return self._Q[1] @ vec

    def to_json(self):
        return {"k": [[float(v.real), float(v.imag)] for v in self.k], "F": self.F.tolist(), "labels": self.labels,
                "u": [[[float(v.real), float(v.imag)] for v in p] for p in self.u]}

    @staticmethod
    def from_json(d):
        return ModeBasis([complex(*v) for v in d["k"]], [np.array([complex(*v) for v in p]) for p in d["u"]], d["F"], d["labels"])


def classify(k, amps, kim_max=0.3e6, pw_min=1e-4, rule="phase+", top=None):
    """Propagating waves (|Im k| < kim_max, power fraction > pw_min) that carry energy away from the source (+ axis):
    rule 'phase+' : Re k > 0 (forward phase, e.g. every MSSW-lead mode);
    rule 'top'    : the `top` strongest propagating waves (BV lead: the backward BV wave, Re k < 0, and the forward exchange
                    wave, Re k > 0, are both outgoing; pad reflections are weak by construction)."""
    pw = (np.abs(amps) ** 2).sum(1)
    pw = pw / pw.sum()
    prop = [j for j in range(len(k)) if abs(k[j].imag) < kim_max and pw[j] > pw_min]
    if rule == "top":
        sel = sorted(sorted(prop, key=lambda j: -pw[j])[:top])
    else:
        sel = [j for j in prop if k[j].real > 0]
    return sel, pw


# ============================================================================================ output-lead calibration
def calibrate_output(G, f, bias, log_prefix=""):
    """Straight MSSW lead along +y (same width, bias, pads) on an auxiliary mesh. The lead is mirror symmetric across its
    width, so every mode has symmetric or antisymmetric transverse profiles (both tangent components alike); the edge-mode
    pair (one per edge) is degenerate and only separates by parity. Launches sin(n pi u), n = 1..4 (odd n: symmetric class,
    even n: antisymmetric), two positions each; per parity class a shared-pole matrix pencil over the window gives k and
    profiles of every wave present (forward, pad-reflected, slow evanescent), and the power per |amplitude|^2 F_j of the
    forward modes is fitted from the calorimetric pad dissipation, D = sum_j F_j |a_j|^2 (one parity per launch)."""
    c = G.c
    w = c["wout"]; mg = 25
    padB = c["padT"]; padT = c["padT"]
    Lw = G.win_y[1] - G.win_y[0]
    gap_src = _i("CAL_GAP", 150)
    nxa = w + 2 * mg
    ya_s = padB + 10
    ya1 = ya_s + gap_src + Lw                         # window [ya0, ya1) nodes
    ya0 = ya1 - Lw
    nya = ya1 + c["win_hi"] + padT
    y_port = nya - padT - (c["out_len"] - c["outmon"])
    rho = torch.full((nxa, nya), C.EPS, dtype=torch.float64, device=DEV)
    rho[mg:mg + w, :] = 1.0
    alpha = C.quartic_alpha(nxa, nya, B=padB, T=padT)
    st = C.make_state(rho, bias)
    S = C.IPSolver(st, alpha, bias, [f])
    th = S.equilibrium(rho)
    S.setup(rho, th)
    rn = C.node_rho(rho)
    lo, hi = mg, mg + w
    ncr = hi - lo + 1
    launches = []
    for n_mode in (1, 2, 3, 4):
        for dy in (0, 7):
            mc, ms = C.line_source(nxa, nya, "y", ya_s + dy, lo, hi, n_mode, G.th_bias)
            with torch.no_grad():
                x = S.solve(rho, th, f, (mc, ms), key="cal", tol=1e-10)
            snap = x[:, lo:hi + 1, ya0:ya1].detach().cpu().numpy()                    # (2, cross, along)
            wt = (S.ops[f].alpha * rn)[:, y_port:].sqrt()
            xp = (x[:, :, y_port:] * wt).reshape(-1)                                     # sqrt(alpha rho)-weighted port field
            launches.append({"n": n_mode, "par": "S" if n_mode % 2 else "A", "snap": snap, "xp": xp,
                             "D": float((xp.abs() ** 2).sum())})
    S.release()
    ks, profs, Fs, labels, info = [], [], [], [], {}
    for par in ("S", "A"):
        L = [l for l in launches if l["par"] == par]
        # exact parity projection (the source already has one parity; this removes round-off of the other class)
        sn = [0.5 * (l["snap"] + (l["snap"][:, ::-1] if par == "S" else -l["snap"][:, ::-1])) for l in L]
        Cm = np.concatenate([q.transpose(2, 0, 1).reshape(q.shape[2], -1) for q in sn], 1)
        # model order = number of Hankel singular values above CAL_SV_TOL (sharp gap: 3 symmetric / 2 antisymmetric forward
        # modes at 4.5 GHz, 100 mT; pad reflections ~1e-8, scripts/ipopt/diag_outcal.py)
        n_ = Cm.shape[0]; Lp = n_ // 3
        Hk = np.stack([Cm[i:i + n_ - Lp] for i in range(Lp + 1)], 0).reshape(Lp + 1, -1)
        svh = np.linalg.svd(Hk, compute_uv=False)
        ne = int(min(max(1, (svh / svh[0] > _f("CAL_SV_TOL", 1e-3)).sum()), 6))
        z, amps, res = pencil(Cm, ne)
        k = 1j * np.log(z) / C.DX[1]
        keep = [j for j in range(len(k)) if abs(k[j].imag) < _f("CAL_KIM_MAX", 1.0e6)]   # drop fast evanescent / spurious poles
        z, k, amps = z[keep], k[keep], amps[keep]
        nl = len(L)
        pr, sv2 = [], []
        for j in range(len(k)):
            a = amps[j].reshape(nl, 2 * ncr)
            U, Sg, Vh = np.linalg.svd(a, full_matrices=False)
            u = Vh[0]
            ph = np.angle(u[np.argmax(np.abs(u))])
            pr.append(u * np.exp(-1j * ph))
            sv2.append(float(Sg[1] / Sg[0]) if len(Sg) > 1 else 0.0)
        sel, pw = classify(k, amps, rule="phase+")
        basis = ModeBasis(k, pr, np.zeros(len(k)), [f"{par}{j}" for j in range(len(k))])
        # pure-mode source combinations (min-norm, from the launches' modal amplitudes) and their calorimetric power from the
        # Gram matrix of the launches' port fields: F_j = c_j^H W c_j / |a_j|^2 (exact for the linear problem, no extra solve)
        Am = np.array([basis.amps(torch.tensor(q.copy(), dtype=torch.complex128, device=DEV)).cpu().numpy()[sel] for q in sn])
        Xp = torch.stack([l["xp"] for l in L])
        W = (Xp.conj() @ Xp.T).cpu().numpy()                                             # (nl, nl) Hermitian
        Fj, pur, cs = [], [], []
        for i in range(len(sel)):
            e = np.zeros(len(sel)); e[i] = 1.0
            c_ = np.linalg.pinv(Am.T) @ e
            pur.append(float(np.linalg.norm(Am.T @ c_ - e)))
            Fj.append(float((c_.conj() @ W @ c_).real))
            cs.append(c_)
        csum = np.sum(cs, 0) if cs else None
        orth = float((csum.conj() @ W @ csum).real / sum(Fj) - 1) if cs else 0.0          # cross-power between forward modes
        Fj = np.array(Fj)
        # 2026-11-06: share of each forward mode in the power the first launch of the class carries (S class: sin(pi u) on
        # the lead axis), used by select_ms (LAUNCH=fund) to pick the fundamental at any field
        p1 = Fj * np.abs(Am[0]) ** 2 if len(sel) else np.zeros(0)
        share1 = p1 / p1.sum() if p1.sum() > 0 else p1
        fit_err = max(pur + [abs(orth)]) if pur else 0.0
        for j in range(len(k)):
            u2 = np.abs(pr[j][:ncr]) ** 2 + np.abs(pr[j][ncr:]) ** 2
            mid = ncr // 2
            lab = {"par": par, "k": [float(k[j].real), float(k[j].imag)], "lam_nm": 2 * math.pi / max(abs(k[j].real), 1.0) * 1e9,
                   "centre_frac": float(u2[mid - 1:mid + 2].mean() / u2.max()), "edge_frac": float((u2[:5].sum() + u2[-5:].sum()) / u2.sum()),
                   "forward": j in sel, "F": float(Fj[sel.index(j)]) if j in sel else 0.0, "sv2": sv2[j], "pw": float(pw[j]),
                   "share1": float(share1[sel.index(j)]) if (j in sel and par == "S") else 0.0}
            ks.append(k[j]); profs.append(pr[j]); Fs.append(lab["F"]); labels.append(lab)
        info[par] = {"n_poles": ne, "pencil_resid": res, "pure_launch_resid": pur, "cross_power": orth}
        log(f"{log_prefix}output lead @ {f/1e9:.4f} GHz, {'symmetric' if par == 'S' else 'antisymmetric'} class: {ne} poles "
            f"(resid {res:.1e}), pure-launch resid {max(pur) if pur else 0:.1e}, cross-power {orth:+.1e}: " + "; ".join(
                f"k {l['k'][0]/1e6:+.2f}{l['k'][1]/1e6:+.3f}j (lam {l['lam_nm']:.0f} nm, centre {l['centre_frac']:.2f}, edge "
                f"{l['edge_frac']:.2f}{', F %.3e' % l['F'] if l['forward'] else ''}, sv2 {l['sv2']:.1e})" for l in labels if l["par"] == par))
    return {"k": np.array(ks), "profs": profs, "F": np.array(Fs), "labels": labels, "info": info}


def select_ms(cal):
    """LAUNCH=fund: the output lead's fundamental = the symmetric forward mode carrying the largest share of the power of a
    sin(pi u) launch (150 mT: the bulk MSSW mode, share .97, same as the default centre-minus-edge rule; at low fields the
    third width order is also centre-peaked, which the default rule cannot tell apart)."""
    cand = [j for j, l in enumerate(cal["labels"]) if l["par"] == "S" and l["forward"]]
    j_sh = max(cand, key=lambda j: cal["labels"][j]["share1"])
    j_old = max(cand, key=lambda j: cal["labels"][j]["centre_frac"] - cal["labels"][j]["edge_frac"])
    if j_old != j_sh:
        log(f"[ipbend] select_ms: launch-share rule picks m{j_sh}, centre-minus-edge rule would pick m{j_old}")
    return j_sh


# ============================================================================================ campaign
class BendDesign(FD.Design):
    def _seed(self):
        if os.environ.get("SEED_MODE", "arc") == "arc":
            return self.seed_arc()
        return super()._seed()

    def seed_arc(self):
        """Quarter-annulus waveguide (the lead width) from the W input mouth to the N output mouth, centred on the NW corner of
        the design region; RBF amplitudes from the signed distance to its outline as seed_vtaper."""
        from scipy import ndimage
        G = self.G
        nx, ny, f = G.dhi_x - G.dlo_x, G.dhi_y - G.dlo_y, 4
        X, Y = np.meshgrid((np.arange(nx * f) + 0.5) / f, (np.arange(ny * f) + 0.5) / f, indexing="ij")   # region coords
        yc = 0.5 * (G.in_y[0] + G.in_y[1]) - G.dlo_y
        xc = 0.5 * (G.out_x["N"][0] + G.out_x["N"][1]) - G.dlo_x
        R1, R2 = ny - yc, xc
        R = 0.5 * (R1 + R2)
        w = G.c["win"]
        r = np.hypot(X, Y - ny)
        inside = np.abs(r - R) <= w / 2
        sd = (ndimage.distance_transform_edt(inside) - ndimage.distance_transform_edt(~inside)) / f * C.DX[0]
        sd = sd - _f("VTAPER_INSET_NM", 8.0) * 1e-9
        ci = np.clip(((self.CX.cpu().numpy() / C.DX[0] - G.dlo_x) * f).astype(int), 0, nx * f - 1)
        cj = np.clip(((self.CY.cpu().numpy() / C.DX[1] - G.dlo_y) * f).astype(int), 0, ny * f - 1)
        s = np.clip((sd[ci, cj] + self.cone_c) / self.L, -2.0, 1.0)
        self.seed_info = {"mode": "arc", "R_cells": R, "R1": R1, "R2": R2, "width": w, "inset_nm": _f("VTAPER_INSET_NM", 8.0),
                          "n_solid_rbf": int((s > 0).sum())}
        log(f"[ipbend:{G.name}] arc seed: centreline radius {R*C.DXNM:.0f} nm (mouth radii {R1:.1f}/{R2:.1f} cells), width "
            f"{w*C.DXNM:.0f} nm, {int((s > 0).sum())}/{s.size} RBFs positive")
        return torch.tensor(s, dtype=torch.float64, device=DEV)


class Campaign(FD.Campaign):
    def __init__(self, name, outdir):
        self.name, self.out = name, outdir
        os.makedirs(outdir, exist_ok=True)
        self.G = Geometry(name)
        self.D = BendDesign(self.G)
        G = self.G
        log(f"[ipbend:{name}] mesh {G.nx}x{G.ny} @ {C.DXNM:.0f} nm, design {G.c['SX']}x{G.c['SY']} at x[{G.dlo_x},{G.dhi_x}) "
            f"y[{G.dlo_y},{G.dhi_y}), in_y {G.in_y}, out_x {G.out_x}, x_in {G.x_in}, y_outN {G.y_outN}, modal window y{G.win_y}; "
            f"bias {G.c['bias_T']*1e3:.0f} mT at {G.c['bias_deg']:g} deg; channels {[ch['name'] for ch in G.c['channels']]}")
        t0 = time.time()
        self.state = C.make_state(G.rho_ref, G.bias)
        self.S = C.IPSolver(self.state, G.alpha, G.bias, [ch["f0"] for ch in G.c["channels"]])
        self.calibrate()
        log(f"[ipbend:{name}] calibration {time.time()-t0:.0f}s")
        json.dump({**G.summary(), "calib": self.calib}, open(os.path.join(outdir, "geom.json"), "w"), indent=1, default=str)
        for lab, fill in (("all-solid", 1.0), ("all-void", 0.0)):
            b = ((G.fixed_solid + G.design_mask * fill) >= 0.5).cpu().numpy()
            bl = self.D.legal_full(b)
            log(f"[ipbend:{name}] fixed-geometry check ({lab} design): {self.D.viol(b)} DRC cells raw, {self.D.viol(bl)} after "
                f"legalisation ({int((bl != b).sum())} cells changed)")

    # ---------------------------------------------------------------------------------------- drives / readout calibration
    def calibrate(self):
        G, S = self.G, self.S
        rho = G.rho_ref
        self.masks, self.P_inc, self.calib, self.basis = {}, {}, {}, {}
        th = S.equilibrium(rho)
        self.th_ref = th
        S.setup(rho, th)
        lo, hi = G.in_y
        dsrc = _i("DSRC", 0)
        for ch in G.c["channels"]:
            f, name = ch["f0"], ch["name"]
            if os.environ.get("LAUNCH", "bv") == "fund":       # 2026-11-06 regime study: any field (see launch_fund)
                coef, mc, ms, P, Pback, info = self.launch_fund(f, name, rho, th)
                d, kin = info["offsets"][1] if len(info["offsets"]) > 1 else 0, info["k_in"]
                self.masks[name] = (mc, ms)
                self.P_inc[name] = P
                base = {"f0": f, "P_inc": P, "P_back_over_P": Pback / P, "dsrc": d, "launch": info,
                        "launch_coef": [[c_.real, c_.imag] for c_ in coef], "bv_k": kin,
                        "lead_waves": info["lead_waves"], "purity": info["purity"]}
                if "N" not in G.out_x:
                    self.calib[name] = base
                    continue
                cal = calibrate_output(G, f, G.bias, log_prefix=f"[ipbend:{self.name}] {name}: ")
                jMS = select_ms(cal)
                labs = [f"{l['par']}{j}" for j, l in enumerate(cal["labels"])]
                labs[jMS] = "MS"
                self.basis[name] = ModeBasis(cal["k"], cal["profs"], cal["F"], labs)
                self.calib[name] = {**base, "out_modes": cal["labels"], "out_info": cal["info"],
                                    "basis": self.basis[name].to_json(), "jMS": jMS}
                log(f"[ipbend:{self.name}] channel {name}: output fundamental = m{jMS} (k {cal['k'][jMS].real/1e6:+.2f}/um, "
                    f"launch share {cal['labels'][jMS].get('share1', float('nan')):.3f})")
                continue
            # 1. waves launched by one line source: forward modes of the BV lead
            A = C.line_source(G.nx, G.ny, "x", G.s0, lo, hi, 1, G.th_bias)
            xs = slice(G.s0 + 60, G.nx - G.c["padR"] - 20)
            with torch.no_grad():
                xa = S.solve(rho, th, f, A, key="calA", tol=1e-10)
            Ca = torch.cat([xa[0][xs, lo:hi + 1], xa[1][xs, lo:hi + 1]], 1).cpu().numpy()
            z, amps, res = pencil(Ca, 4)
            k = 1j * np.log(z) / C.DX[0]
            sel, pw = classify(k, amps, rule="top", top=2)
            kf = k[sel]
            log(f"[ipbend:{self.name}] {name}: BV-lead waves from one line source: " + " | ".join(
                f"k {k[j].real/1e6:+.2f}{k[j].imag/1e6:+.3f}j /um ({pw[j]:.3f}{' fwd' if j in sel else ''})" for j in range(len(k))))
            assert len(sel) == 2 and (kf.real < 0).sum() == 1, f"expected one BV (k<0) + one exchange (k>0) forward wave, got {kf}"
            iBV = int(np.argmin(kf.real))
            d = dsrc or int(round(math.pi / abs(kf[0].real - kf[1].real) / C.DX[0]))
            B = C.line_source(G.nx, G.ny, "x", G.s0 + d, lo, hi, 1, G.th_bias)
            with torch.no_grad():
                xb = S.solve(rho, th, f, B, key="calB", tol=1e-10)
            xs2 = slice(G.s0 + d + 60, G.nx - G.c["padR"] - 20)

            def snap(x):
                return torch.cat([x[0][xs2, lo:hi + 1], x[1][xs2, lo:hi + 1]], 1).cpu().numpy()
            Cab = np.concatenate([snap(xa), snap(xb)], 1)
            z, amps, res = pencil(Cab, 4)
            k = 1j * np.log(z) / C.DX[0]
            sel, pw = classify(k, amps, rule="top", top=2)
            ns = Cab.shape[1] // 2
            aA, aB = amps[:, :ns], amps[:, ns:]
            u = {j: aA[j] / np.linalg.norm(aA[j]) for j in sel}
            Cm = np.array([[np.vdot(u[j], aA[j]), np.vdot(u[j], aB[j])] for j in sel])
            jBV = sel[int(np.argmin([k[j].real for j in sel]))]
            e = np.array([1.0 if j == jBV else 0.0 for j in sel])
            coef = np.linalg.solve(Cm, e)
            mc, ms = combine([(coef[0], A), (coef[1], B)])
            with torch.no_grad():
                x = S.solve(rho, th, f, (mc, ms), key="ref" + name, tol=1e-10)
            Cx = snap(x)
            V = np.stack([z[j] ** np.arange(Cx.shape[0]) for j in range(len(z))], 1)
            am = np.linalg.lstsq(V, Cx, rcond=None)[0]
            pwx = (np.abs(am) ** 2).sum(1)
            purity = {f"{k[j].real/1e6:+.2f}/um": float(pwx[j] / pwx[sel].sum()) for j in sel}
            WD = S.ops[f].alpha * C.node_rho(rho) * (x[0].abs() ** 2 + x[1].abs() ** 2)
            P = float(WD[G.x_in:].sum())
            Pback = float(WD[:G.s0].sum())
            self.masks[name] = (mc, ms)
            self.P_inc[name] = P
            # keep the launch fields (single sources A, B and the pure-BV reference) for devices with their own E-lead basis
            # (not used in this release); default off
            if getattr(self, "keep_launch", False):
                self.launch_fields = getattr(self, "launch_fields", {})
                self.launch_fields[name] = {"A": A, "B": B, "xa": xa, "xb": xb, "xr": x, "d": d}
            if "N" not in G.out_x:                     # devices without an N (MSSW) lead: launch only
                self.calib[name] = {"f0": f, "P_inc": P, "P_back_over_P": Pback / P, "dsrc": d,
                                    "launch_coef": [[c_.real, c_.imag] for c_ in coef], "bv_k": float(k[jBV].real),
                                    "lead_waves": {f"{k[j].real/1e6:+.2f}": float(pw[j]) for j in range(len(k))}, "purity": purity}
                log(f"[ipbend:{self.name}] channel {name}: pure-BV launch (sources {G.s0}, {G.s0 + d}; |c| {abs(coef[0]):.3f}/"
                    f"{abs(coef[1]):.3f}) purity {purity}; P_inc {P:.4e}")
                continue
            # 2. output-lead modes
            cal = calibrate_output(G, f, G.bias, log_prefix=f"[ipbend:{self.name}] {name}: ")
            labs = [f"{l['par']}{j}" for j, l in enumerate(cal["labels"])]
            # the bulk MSSW (fundamental) mode: symmetric class, forward, peaked on the lead axis with the least edge weight
            cand = [j for j, l in enumerate(cal["labels"]) if l["par"] == "S" and l["forward"]]
            jMS = max(cand, key=lambda j: cal["labels"][j]["centre_frac"] - cal["labels"][j]["edge_frac"])
            labs[jMS] = "MS"
            self.basis[name] = ModeBasis(cal["k"], cal["profs"], cal["F"], labs)
            self.calib[name] = {"f0": f, "P_inc": P, "P_back_over_P": Pback / P, "dsrc": d, "launch_coef": [[c_.real, c_.imag] for c_ in coef],
                                "bv_k": float(k[jBV].real), "lead_waves": {f"{k[j].real/1e6:+.2f}": float(pw[j]) for j in range(len(k))},
                                "purity": purity, "out_modes": cal["labels"], "out_info": cal["info"],
                                "basis": self.basis[name].to_json(), "jMS": jMS}
            kk = cal["k"]
            log(f"[ipbend:{self.name}] channel {name}: pure-BV launch (sources {G.s0}, {G.s0 + d}; |c| {abs(coef[0]):.3f}/{abs(coef[1]):.3f}) "
                f"purity {purity}; P_inc {P:.4e}; MSSW bulk mode = m{jMS} (k {kk[jMS].real/1e6:+.2f}/um)")
        S.x0 = {}
        S.release()

    # ---------------------------------------------------------------------------------------- regime-agnostic launch
    def launch_fund(self, f, name, rho, th):
        """LAUNCH=fund (2026-11-06, bias-field regime study): pure launch of ONE wave of the input lead at any field.
        The input wave is the dipolar BV wave (Re k < 0) when the lead carries one (two-pocket regime: the same wave as the
        default launch), otherwise the strongest wave of a single symmetric line source (the fundamental width order of the
        forward exchange branch above the lead's k = 0 band edge). Every other propagating wave that a symmetric source
        excites (exchange partner, third width order, ...) is cancelled: K = number of such waves, K line sources at offsets
        0, d, .., (K-1) d with d minimising the condition number of the K x K phase (Vandermonde) matrix; one shared-pole
        matrix pencil over all launches gives the launch matrix, solved for the pure input wave. P_inc = power into the
        lead beyond x_in (straight-lead reference)."""
        G, S = self.G, self.S
        lo, hi = G.in_y
        xend = G.nx - G.c["padR"] - 20
        npole = _i("LAUNCH_NPOLE", 6)
        pwmin = _f("LAUNCH_PWMIN", 3e-3)

        def snap(x, x0):
            return torch.cat([x[0][x0:xend, lo:hi + 1], x[1][x0:xend, lo:hi + 1]], 1).cpu().numpy()
        A = C.line_source(G.nx, G.ny, "x", G.s0, lo, hi, 1, G.th_bias)
        with torch.no_grad():
            xa = S.solve(rho, th, f, A, key="calA", tol=1e-10)
        z, amps, res1 = pencil(snap(xa, G.s0 + 60), npole)
        k = 1j * np.log(z) / C.DX[0]
        pw = (np.abs(amps) ** 2).sum(1)
        pw = pw / pw.sum()
        sel = [j for j in range(len(k)) if abs(k[j].imag) < 0.3e6 and pw[j] > pwmin]
        assert sel, f"no propagating wave in the input lead at {f/1e9:.4f} GHz: k {k}"
        if any(k[j].real < 0 for j in sel):
            # a dipolar BV wave exists: exactly the default rule (the two strongest waves, BV + exchange partner). Near the
            # lead's BV cutoff the pad reflects the slow BV wave above pwmin (vltest 143 mT: k +2.68 next to -2.68), which a
            # threshold rule would wrongly cancel as an outgoing wave.
            sel, _ = classify(k, amps, rule="top", top=2)
        ks = np.array([k[j].real for j in sel])
        K = len(sel)
        neg = [i for i in range(K) if ks[i] < 0]
        i_in = int(np.argmin(ks)) if neg else int(np.argmax([pw[j] for j in sel]))
        # LAUNCH_WAVE=fe (2026-12-09, Fig. 3 of the Letter): where the lead carries a BV wave, launch its forward-exchange partner
        # (the k > 0 root of the same band at the same frequency) instead, with the BV wave cancelled by the same K-source
        # launch. Default "bv" leaves every earlier run unchanged.
        wave = os.environ.get("LAUNCH_WAVE", "bv")
        if neg and wave == "fe":
            pos = [i for i in range(K) if ks[i] > 0]
            assert pos, f"LAUNCH_WAVE=fe: no k > 0 partner among {ks}"
            i_in = max(pos, key=lambda i: pw[sel[i]])
        log(f"[ipbend:{self.name}] {name}: input-lead waves from one line source: " + " | ".join(
            f"k {k[j].real/1e6:+.2f}{k[j].imag/1e6:+.3f}j /um ({pw[j]:.3f}{' sel' if j in sel else ''})" for j in range(len(k)))
            + f"; input wave k {ks[i_in]/1e6:+.2f}/um ({('BV' if ks[i_in] < 0 else 'forward-exchange partner') if neg else 'strongest forward'}), K = {K}")
        if K == 1:
            d, offs, cnd = 0, [0], 1.0
        else:
            dmax = min(_i("LAUNCH_DMAX", 60), (G.c["src_gap"] - IN_GUARD - 10) // (K - 1))
            conds = {}
            for d_ in range(3, dmax + 1):
                V = np.exp(-1j * np.outer(ks * d_ * C.DX[0], np.arange(K)))
                conds[d_] = float(np.linalg.cond(V))
            cmin = min(conds.values())
            d = min(d_ for d_, cn in conds.items() if cn <= 1.05 * cmin)      # smallest near-optimal spacing (150 mT: the
            cnd = conds[d]                                                      # default launch's d = pi / |k1 - k2|)
            offs = [j * d for j in range(K)]
        srcs = [A] + [C.line_source(G.nx, G.ny, "x", G.s0 + o, lo, hi, 1, G.th_bias) for o in offs[1:]]
        xs = [xa]
        for j, sr in enumerate(srcs[1:]):
            with torch.no_grad():
                xs.append(S.solve(rho, th, f, sr, key=f"cal{j + 1}", tol=1e-10))
        x0 = G.s0 + offs[-1] + 60
        Cab = np.concatenate([snap(x, x0) for x in xs], 1)
        z2, amps2, res = pencil(Cab, npole)
        k2 = 1j * np.log(z2) / C.DX[0]
        idx = [int(np.argmin(np.abs(k2 - k[j]))) for j in sel]               # the same waves in the joint pencil
        assert len(set(idx)) == K, f"wave identification failed: {k[sel]} vs {k2}"
        ns = Cab.shape[1] // K
        blk = lambda j, l: amps2[j, l * ns:(l + 1) * ns]
        u = {j: blk(j, 0) / np.linalg.norm(blk(j, 0)) for j in idx}
        Cm = np.array([[np.vdot(u[j], blk(j, l)) for l in range(K)] for j in idx])
        e = np.zeros(K)
        e[i_in] = 1.0
        coef = np.linalg.solve(Cm, e) if K > 1 else np.array([1.0 + 0j])
        mc, ms = combine([(coef[l], srcs[l]) for l in range(K)])
        with torch.no_grad():
            x = S.solve(rho, th, f, (mc, ms), key="ref" + name, tol=1e-10)
        Cx = snap(x, x0)
        Vz = np.stack([z2[j] ** np.arange(Cx.shape[0]) for j in range(len(z2))], 1)
        am = np.linalg.lstsq(Vz, Cx, rcond=None)[0]
        pwx = (np.abs(am) ** 2).sum(1)
        purity = {f"{k2[j].real/1e6:+.2f}/um": float(pwx[j] / pwx[idx].sum()) for j in idx}
        WD = S.ops[f].alpha * C.node_rho(rho) * (x[0].abs() ** 2 + x[1].abs() ** 2)
        P = float(WD[G.x_in:].sum())
        Pback = float(WD[:G.s0].sum())
        if getattr(self, "keep_launch", False):
            self.launch_fields = getattr(self, "launch_fields", {})
            self.launch_fields[name] = {"A": srcs[0], "B": srcs[1] if K > 1 else None, "xa": xs[0],
                                        "xb": xs[1] if K > 1 else None, "xr": x, "d": d, "srcs": srcs, "xs": xs}
        info = {"K": K, "offsets": offs, "cond": cnd, "k_in": float(ks[i_in]),
                "regime_input": ("BV" if ks[i_in] < 0 else "FE") if neg else "forward",
                "k_waves": [float(v) for v in ks], "pw_single": [float(pw[j]) for j in sel], "pencil_resid": [res1, res],
                "lead_waves": {f"{k[j].real/1e6:+.2f}": float(pw[j]) for j in range(len(k))}, "purity": purity}
        log(f"[ipbend:{self.name}] channel {name}: pure launch of k {ks[i_in]/1e6:+.2f}/um with {K} source(s) at offsets {offs} "
            f"(cond {cnd:.2f}; |c| " + "/".join(f"{abs(c_):.3f}" for c_ in coef) + f") purity {purity}; P_inc {P:.4e}, "
            f"P_back/P {Pback / P:.1e}")
        return coef, mc, ms, P, Pback, info

    # ---------------------------------------------------------------------------------------- readout
    def readout(self, x, rho, ch):
        G = self.G
        al = self.S.ops[ch["f0"]].alpha
        WD = al * C.node_rho(rho) * (x[0].abs() ** 2 + x[1].abs() ** 2)
        P = self.P_inc[ch["name"]]
        D_in = WD[G.x_in:].sum()
        TN = WD[G.port_reg["N"]].sum() / P
        lo, hi = G.out_x["N"]
        xw = x[:, lo:hi + 1, G.win_y[0]:G.win_y[1]]
        B = self.basis[ch["name"]]
        a = B.amps(xw)
        Ft = torch.tensor(B.F, dtype=torch.float64, device=x.device)
        Tm = Ft * a.abs() ** 2 / P
        jMS = B.labels.index("MS")
        return {"T": {"MS": Tm[jMS], "N": TN}, "R": 1.0 - D_in / P, "loss": D_in / P - TN,
                "modes": {B.labels[j]: Tm[j] for j in range(len(B.labels)) if B.F[j] > 0}}

    def evaluate(self, rho, want_grad=True, tol=None, keep_fields=False):
        G, S = self.G, self.S
        stats = {"eq": {}}
        th = S.equilibrium(rho, stats=stats["eq"])
        S.setup(rho.detach(), th.detach())
        J = 0.0
        res, fields = {}, {}
        for ch in G.c["channels"]:
            st = {}
            x = S.solve(rho, th, ch["f0"], self.masks[ch["name"]], key=ch["name"], tol=tol, stats=st)
            r = self.readout(x, rho, ch)
            for p, (tgt, w) in ch["targets"].items():
                J = J + w * (r["T"][p] - tgt) ** 2
            res[ch["name"]] = {"T": {p: float(v.detach()) for p, v in r["T"].items()}, "R": float(r["R"].detach()),
                               "loss": float(r["loss"].detach()), "modes": {k: float(v.detach()) for k, v in r["modes"].items()}}
            stats[ch["name"]] = st
            if keep_fields:
                fields[ch["name"]] = x.detach().cpu().numpy().astype(np.complex64)
        if keep_fields:
            fields["theta"] = th.detach().cpu().numpy().astype(np.float32)
        self.eq_stats = stats.pop("eq")
        return J, res, stats, fields


if __name__ == "__main__":
    name, outdir = sys.argv[1], sys.argv[2]
    Campaign(name, outdir).run()
