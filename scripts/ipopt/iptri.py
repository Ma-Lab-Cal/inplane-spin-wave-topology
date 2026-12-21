"""Low-field in-plane 1:3 splitter (2026-10-28): W input -> N / E / S outputs, 1/3 of the incident BV power in the fundamental
backward-volume wave of each, single-layer 100 nm YIG on the 10 nm grid, FDFD adjoint (nmag/freq_ip.py) with the fdopt RBF
level set, DRC protocol and phase schedule (scripts/fdopt/fdopt.py: Design, Campaign.run/finalize reused unchanged), as the
in-plane bend (ipbend.py).

Low field (scripts/ipopt/lowfield_scan.py, runs/ipopt/lowfield): a 350 nm x 100 nm lead saturates across itself only above
H_K ~ 38 mT, so at ~10 mT every lead holds m along itself by shape and all four leads are backward-volume guides, m tilted
toward the bias. With the bias along the diagonal (BIAS_DEG 45, default) the x and y leads are mirror images (sigma_d T) and
share one band, and every lead's polarity is fixed by the bias (no bistable lead). Built in:
  * lead ends: every lead is tapered (rho -> RMIN, sin^2) over the outer TAPER cells of its pad, BEYOND the ABS-cell absorber
    (alpha plateau over the taper). Untapered ends carry end charges whose reverse field destabilises the lead ends and stalls
    Newton; a taper inside the absorber is a band cut-off that reflects the BV wave. The taper is a physics-only multiplier
    applied in evaluate() and in the calibrations: the DRC / legaliser / seeds / final_rho.npy see binary leads;
  * equilibrium start: Newton from m along each lead (sign: positive projection on the bias; for a lead exactly across the bias
    POL picks +/-), m || bias being a torque-free UNSTABLE state of a lead across the bias below H_K. Later solves warm-start
    from the previous one (kept in the checkpoint); lead polarities, in-plane vortex cores (plaquette winding; the in-plane
    model cannot represent a core) and the Newton residual are checked at every evaluation. A cold start needs ~30 Newton
    steps on tri125 and stalls at |tau| ~ 20 |H_b| when cut off (a resume after a preemption that restarted cold
    at a 30-step cap warm-started every later step from the stalled state), so EQ_MAXIT is 200 and an
    unconverged solve (res > EQ_RES_MAX) is redone from m along the leads;
  * input: pure BV launch (two line sources combined so the exchange partner is cancelled) on the straight W->E reference,
    as ipbend; P_inc = BV power past the input plane;
  * outputs: modal BV power in each output lead from a straight-lead basis (BV wave + exchange partner + slow evanescent waves,
    shared-pole matrix pencil) calibrated on an auxiliary straight lead along +x with the bias and m rotated by the lead's
    angle (90-degree rotations are exact on the square grid and leave the tangent-basis components unchanged). Every routed
    target is modal (a calorimetric target lets the optimiser feed the exchange partner).
Objective: (1/n_f) sum_f sum_{p in N,E,S} (T_p,BV(f) - 1/3)^2.
Low-field 90-degree bend (2026-10-29, devices lfbend*: ports ("N",)): W input -> N output only, target T_N,BV = 1, same leads,
pads, taper, bias, operating point and instrument; no E / S output leads (void margins, no pad or taper on the S face; the
E pad is kept for the straight W->E reference lead of the input calibration); arc seed (ipbend.BendDesign).
Usage: python iptri.py <device> <outdir>   env as fdopt / ipbend (N1..N4, LR*, DRC_R_NM, GC_R_NM, P1_MODE, BETA1, SEED_MODE ...)
       + BIAS_MT BIAS_DEG POL F0_GHZ DF_MHZ NCH ABS TAPER RMIN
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
import fdopt as FD  # noqa: E402

log, _f, _i = C.log, C._f, C._i
DEV = C.DEV
EQ_RES_MAX = _f("EQ_RES_MAX", 1e-6)      # max |tau| / |H_b| of an accepted equilibrium

DEVICES = {
    # tri125 (2026-10-28): 1.25 um square design region (odd: the 35-cell leads are centred on all four faces, as the FV 1:3
    # triway3f350sym), 10 mT at 45 deg (all four leads share one band: BV 1.70-2.25 GHz, single-mode below the odd mode at
    # ~2.3 GHz; 1.85 GHz: k_BV -7.5/um, lambda 0.83 um, exchange partner +22.3/um, v_g ~0.3 km/s; lowfield_scan a45_10mT).
    # Pads: 190-cell quartic absorber + 50-cell taper (|r_BV|^2 <= 2.2e-5 at 1.83-1.87 GHz, all leads stable). Output leads
    # out_len cells to the pad, modal window win_lo .. out_len - win_hi cells from the design edge (only amplitudes are fitted
    # there: k and profiles come from the auxiliary-lead calibration). Mesh 815 x 805: the Thomas preconditioner holds
    # Sinv + G (complex64) + L (float32) = 20 n s^2 B next to the 12 n s^2 B probe (n = nx + 1, s = 2 (ny + 1)): peak ~63 GiB
    # (945 x 945 with 300-cell pads needed ~101 GiB and OOM'd an A100-80GB, run tri1 2026-10-28).
    "tri125": dict(SX=125, SY=125, win=35, corner=20, nrbf=22, hole_n=3, absn=190, tap=50, src_gap=100, out_len=100,
                   outmon=30, win_lo=35, win_hi=8, bias_mT=10.0, bias_deg=45.0),
    # small local test mesh (code paths only; pads and leads too short for production accuracy; fits a 16 GB GPU)
    "tritest": dict(SX=41, SY=41, win=35, corner=8, nrbf=10, hole_n=2, absn=80, tap=60, src_gap=60, out_len=80,
                    outmon=25, win_lo=25, win_hi=8, bias_mT=10.0, bias_deg=45.0),
    # lfbend151 (2026-10-29): the in-plane 90-degree bend (ipbend bend151: 1.51 um region, centred 350 nm leads, arc seed) at
    # the low-field operating point of tri125 (10 mT at 45 deg, both leads BV, one band). W -> N only; S margin margin_S
    # cells of void, east margin east cells before the E pad (reference lead). Mesh 791 x 511.
    "lfbend151": dict(SX=151, SY=151, win=35, corner=20, nrbf=27, hole_n=3, absn=190, tap=50, src_gap=100, out_len=100,
                      outmon=30, win_lo=35, win_hi=8, bias_mT=10.0, bias_deg=45.0, ports=("N",), margin_S=20, east=50),
    "lfbendtest": dict(SX=61, SY=61, win=35, corner=10, nrbf=12, hole_n=2, absn=80, tap=60, src_gap=60, out_len=80,
                       outmon=25, win_lo=25, win_hi=8, bias_mT=10.0, bias_deg=45.0, ports=("N",), margin_S=15, east=20),
}
SRC_OFF = 10
IN_GUARD = 20
PORTS = ("N", "E", "S")
UDIR = {"E": (1, 0), "N": (0, 1), "S": (0, -1)}          # outgoing direction of each output lead


def channels_for(c):
    f0 = _f("F0_GHZ", 1.85); df = _f("DF_MHZ", 20.0) * 1e-3
    fs = [f0 - df, f0, f0 + df] if _i("NCH", 3) == 3 else [f0]
    ports = c.get("ports", PORTS)
    return [dict(name=f"{f:.3f}", f0=f * 1e9, targets={p: (1.0 / len(ports), 1.0 / len(fs)) for p in ports}) for f in fs]


def sin2_ramp(n, rmin):
    u = (torch.arange(n, dtype=torch.float64, device=DEV) + 0.5) / n
    return rmin + (1 - rmin) * torch.sin(0.5 * math.pi * u) ** 2            # rmin at index 0 (domain face) -> 1


def pad_alpha(n_nodes, absn, tap, amax=0.5, lo=True, hi=True):
    """nodal damping along one axis: quartic ramp to amax over absn cells, then amax over the outer tap cells."""
    a = torch.full((n_nodes,), C.ALPHA, dtype=torch.float64, device=DEV)
    q = torch.linspace(0, 1, absn, dtype=torch.float64, device=DEV)
    if lo:
        a[tap:tap + absn] = torch.maximum(a[tap:tap + absn], amax * (1 - q) ** 4); a[:tap] = amax
    if hi:
        e = n_nodes - tap
        a[e - absn:e] = torch.maximum(a[e - absn:e], amax * q ** 4); a[e:] = amax
    return a


def lead_angles(c):
    """equilibrium-start angle of the x leads (W, E) and the y leads (N, S): along the lead, positive projection on the bias."""
    bd = math.radians(c["bias_deg"])
    sx = 1.0 if math.cos(bd) >= -1e-12 else -1.0
    sy = (1.0 if math.sin(bd) > 0 else -1.0) if abs(math.sin(bd)) > 1e-12 else float(_i("POL", 1))
    return (0.0 if sx > 0 else math.pi), (0.5 * math.pi * sy)


def winding_cores(th, rho):
    """number of material cells whose corner-node angles wind by +-2 pi (in-plane vortex / antivortex cores)."""
    wrap = lambda a: torch.remainder(a + math.pi, 2 * math.pi) - math.pi
    d = (wrap(th[1:, :-1] - th[:-1, :-1]) + wrap(th[1:, 1:] - th[1:, :-1]) + wrap(th[:-1, 1:] - th[1:, 1:])
         + wrap(th[:-1, :-1] - th[:-1, 1:])) / (2 * math.pi)
    return int(((d.abs() > 0.5) & (rho > 0.5)).sum())


class Geometry:
    def __init__(self, name):
        c = dict(DEVICES[name])
        c["bias_mT"] = _f("BIAS_MT", c["bias_mT"]); c["bias_deg"] = _f("BIAS_DEG", c["bias_deg"])
        c["bias_T"] = c["bias_mT"] * 1e-3
        c["absn"], c["tap"], c["rmin"] = _i("ABS", c["absn"]), _i("TAPER", c["tap"]), _f("RMIN", 0.02)
        c["channels"] = channels_for(c)
        self.name, self.c = name, c
        self.ports = ports = tuple(c.get("ports", PORTS))
        SX, SY, w = c["SX"], c["SY"], c["win"]
        P = c["absn"] + c["tap"]
        self.pad = P
        self.s0 = P + SRC_OFF
        self.dlo_x = self.s0 + c["src_gap"]
        self.dhi_x = self.dlo_x + SX
        self.nx = self.dhi_x + (c["out_len"] if "E" in ports else c["east"]) + P      # E pad always (reference lead)
        self.dlo_y = P + c["out_len"] if "S" in ports else c["margin_S"]
        self.dhi_y = self.dlo_y + SY
        self.ny = self.dhi_y + (c["out_len"] + P if "N" in ports else c["margin_N"])
        self.cyc = (self.dlo_y + self.dhi_y) // 2
        self.cxc = (self.dlo_x + self.dhi_x) // 2
        self.in_y = (self.cyc - w // 2, self.cyc - w // 2 + w)
        xo = (self.cxc - w // 2, self.cxc - w // 2 + w)
        self.out_y = {"E": self.in_y} if "E" in ports else {}             # E-face lead: y range (fdopt seed convention)
        self.out_x = {p: xo for p in ("N", "S") if p in ports}           # N / S-face leads: x range
        self.x_in = self.dlo_x - IN_GUARD
        om, a, b = c["outmon"], c["win_lo"], c["out_len"] - c["win_hi"]
        self.x_outE, self.y_outN, self.y_outS = self.dhi_x + om, self.dhi_y + om, self.dlo_y - om
        self.port_reg = {"N": (slice(None), slice(self.y_outN, None)), "S": (slice(None), slice(0, self.y_outS + 1)),
                         "E": (slice(self.x_outE, None), slice(None))}
        # modal windows (node ranges, ascending) and lead cross-sections (node ranges, inclusive)
        self.win = {"E": (self.dhi_x + a, self.dhi_x + b), "N": (self.dhi_y + a, self.dhi_y + b),
                    "S": (self.dlo_y - b + 1, self.dlo_y - a + 1)}
        self.cross = {"E": self.in_y, "N": xo, "S": xo}
        for d_ in (self.port_reg, self.win, self.cross):
            for p in [p for p in d_ if p not in ports]:
                del d_[p]
        nx, ny = self.nx, self.ny
        fs = torch.zeros((nx, ny), dtype=torch.float64, device=DEV)
        fs[0:self.dlo_x, self.in_y[0]:self.in_y[1]] = 1.0
        if "E" in ports:
            fs[self.dhi_x:nx, self.in_y[0]:self.in_y[1]] = 1.0
        if "N" in ports:
            fs[xo[0]:xo[1], self.dhi_y:ny] = 1.0
        if "S" in ports:
            fs[xo[0]:xo[1], 0:self.dlo_y] = 1.0
        dm = torch.zeros_like(fs)
        Rc = c["corner"]
        xs = torch.arange(SX, dtype=torch.float64, device=DEV)[:, None]
        ys = torch.arange(SY, dtype=torch.float64, device=DEV)[None, :]
        dxc = torch.clamp(Rc - xs, min=0) + torch.clamp(xs - (SX - 1 - Rc), min=0)
        dyc = torch.clamp(Rc - ys, min=0) + torch.clamp(ys - (SY - 1 - Rc), min=0)
        dm[self.dlo_x:self.dhi_x, self.dlo_y:self.dhi_y] = ((dxc ** 2 + dyc ** 2) <= Rc ** 2).to(torch.float64)
        self.fixed_solid = fs
        self.design_mask = dm * (1.0 - fs)
        # taper multiplier (cells): lead magnetisation ramps to rmin over the outer tap cells of each pad
        tm = torch.ones((nx, ny), dtype=torch.float64, device=DEV)
        T = c["tap"]
        if T > 0:
            r = sin2_ramp(T, c["rmin"])
            tm[:T, :] = r[:, None]; tm[nx - T:, :] = r.flip(0)[:, None]
            if "S" in ports:
                tm[:, :T] = torch.minimum(tm[:, :T], r[None, :])
            if "N" in ports:
                tm[:, ny - T:] = torch.minimum(tm[:, ny - T:], r.flip(0)[None, :])
        self.taper = tm
        self.alpha = torch.maximum(pad_alpha(nx + 1, c["absn"], T)[:, None],
                                   pad_alpha(ny + 1, c["absn"], T, lo="S" in ports, hi="N" in ports)[None, :])
        rr = torch.full((nx, ny), C.EPS, dtype=torch.float64, device=DEV)
        rr[:, self.in_y[0]:self.in_y[1]] = 1.0
        self.rho_ref = rr
        self.bias = C.bias_vec(c["bias_T"], c["bias_deg"])
        self.th_bias = math.radians(c["bias_deg"])
        self.th_x, self.th_y = lead_angles(c)
        g = torch.full((nx + 1, ny + 1), self.th_bias, dtype=torch.float64, device=DEV)      # void + design region: bias
        g[:self.dlo_x + 1, self.in_y[0]:self.in_y[1] + 1] = self.th_x
        if "E" in ports:
            g[self.dhi_x:, self.in_y[0]:self.in_y[1] + 1] = self.th_x
        if "N" in ports:
            g[xo[0]:xo[1] + 1, self.dhi_y:] = self.th_y
        if "S" in ports:
            g[xo[0]:xo[1] + 1, :self.dlo_y + 1] = self.th_y
        self.th_guess = g
        g0 = torch.full((nx + 1, ny + 1), self.th_bias, dtype=torch.float64, device=DEV)
        g0[:, self.in_y[0]:self.in_y[1] + 1] = self.th_x
        self.th_guess_ref = g0
        self.th_lead = {"E": self.th_x, "W": self.th_x, "N": self.th_y, "S": self.th_y}

    def phys(self, rho):
        """physics density: the binary-lead density times the lead-end taper (floor EPS)."""
        return (rho * self.taper).clamp(min=C.EPS)

    def window(self, x, p):
        """(2, cross, along) field in output lead p's modal window, oriented as the auxiliary +x lead (cross = aux y)."""
        lo, hi = self.cross[p]
        a, b = self.win[p]
        if p == "E":
            return x[:, a:b, lo:hi + 1].permute(0, 2, 1)
        xw = x[:, lo:hi + 1, a:b]
        return xw.flip(1) if p == "N" else xw.flip(2)

    def summary(self):
        return {"name": self.name, "nx": self.nx, "ny": self.ny, "dxnm": C.DXNM, "s0": self.s0, "dlo_x": self.dlo_x,
                "dhi_x": self.dhi_x, "dlo_y": self.dlo_y, "dhi_y": self.dhi_y, "in_y": self.in_y, "out_x": self.out_x,
                "out_y": self.out_y, "x_in": self.x_in, "x_outE": self.x_outE, "y_outN": self.y_outN, "y_outS": self.y_outS,
                "win": self.win, "cross": self.cross, "pad": self.pad, "ports": self.ports,
                "port_reg": {p: [[r[0].start, r[0].stop], [r[1].start, r[1].stop]] for p, r in self.port_reg.items()},
                "c": {k: v for k, v in self.c.items()}, "Ms": C.Ms, "A": C.A_EX, "alpha": C.ALPHA, "h0": C.H0,
                "bias_A_per_m": self.bias, "th_lead": self.th_lead, "ghost_alpha": _f("GHOST_ALPHA", 0.5)}


# ============================================================================================ lead calibration tools
def pure_bv(S, rho, th, f, nx, ny, s0, lo, hi, x_end, tag, log_prefix=""):
    """Pure-BV launch on a straight lead along +x (cells lo..hi-1, nodes lo..hi), sources at s0 and s0 + d (ipbend.calibrate):
    one source -> the two forward waves (BV k < 0, exchange partner k > 0) by matrix pencil; d = pi / |k_BV - k_EX|; both
    sources -> the 2x2 launch matrix; the combination that launches the BV wave alone. Returns masks, field, info."""
    ths = float(th[s0, lo:hi + 1].mean())
    A = C.line_source(nx, ny, "x", s0, lo, hi, 1, ths)
    xs = slice(s0 + 60, x_end)
    with torch.no_grad():
        xa = S.solve(rho, th, f, A, key=tag + "A", tol=1e-10)
    Ca = torch.cat([xa[0][xs, lo:hi + 1], xa[1][xs, lo:hi + 1]], 1).cpu().numpy()
    z, amps, res = IB.pencil(Ca, 4)
    k = 1j * np.log(z) / C.DX[0]
    sel, pw = IB.classify(k, amps, rule="top", top=2)
    kf = k[sel]
    log(f"{log_prefix}waves from one line source: " + " | ".join(
        f"k {k[j].real/1e6:+.2f}{k[j].imag/1e6:+.3f}j /um ({pw[j]:.3f}{' fwd' if j in sel else ''})" for j in range(len(k))))
    assert len(sel) == 2 and (kf.real < 0).sum() == 1, f"expected one BV (k<0) + one exchange (k>0) forward wave, got {kf}"
    d = _i("DSRC", 0) or int(round(math.pi / abs(kf[0].real - kf[1].real) / C.DX[0]))
    B = C.line_source(nx, ny, "x", s0 + d, lo, hi, 1, ths)
    with torch.no_grad():
        xb = S.solve(rho, th, f, B, key=tag + "B", tol=1e-10)
    xs2 = slice(s0 + d + 60, x_end)

    def snap(x):
        return torch.cat([x[0][xs2, lo:hi + 1], x[1][xs2, lo:hi + 1]], 1).cpu().numpy()
    Cab = np.concatenate([snap(xa), snap(xb)], 1)
    z, amps, res = IB.pencil(Cab, 4)
    k = 1j * np.log(z) / C.DX[0]
    sel, pw = IB.classify(k, amps, rule="top", top=2)
    ns = Cab.shape[1] // 2
    aA, aB = amps[:, :ns], amps[:, ns:]
    u = {j: aA[j] / np.linalg.norm(aA[j]) for j in sel}
    Cm = np.array([[np.vdot(u[j], aA[j]), np.vdot(u[j], aB[j])] for j in sel])
    jBV = sel[int(np.argmin([k[j].real for j in sel]))]
    e = np.array([1.0 if j == jBV else 0.0 for j in sel])
    coef = np.linalg.solve(Cm, e)
    mc, ms = IB.combine([(coef[0], A), (coef[1], B)])
    with torch.no_grad():
        xr = S.solve(rho, th, f, (mc, ms), key=tag + "R", tol=1e-10)
    Cx = snap(xr)
    V = np.stack([z[j] ** np.arange(Cx.shape[0]) for j in range(len(z))], 1)
    am = np.linalg.lstsq(V, Cx, rcond=None)[0]
    pwx = (np.abs(am) ** 2).sum(1)
    purity = {f"{k[j].real/1e6:+.2f}/um": float(pwx[j] / pwx[sel].sum()) for j in sel}
    info = {"dsrc": d, "launch_coef": [[c_.real, c_.imag] for c_ in coef], "bv_k": float(k[jBV].real),
            "lead_waves": {f"{k[j].real/1e6:+.2f}": float(pw[j]) for j in range(len(k))}, "purity": purity, "th_src": ths}
    return (mc, ms), xa, xb, xr, info


def aux_lead_basis(G, f, p, log_prefix=""):
    """Modal basis of output lead p: auxiliary straight lead along +x, bias and m rotated by -angle(u_p) (u_p the lead's
    outgoing direction), pure-BV launch + one line source; shared-pole pencil over a window of the device window's length;
    F_BV = flux past the window start / |a_BV|^2 (pure launch), F_EX from the single source; check: modal vs calorimetric
    flux of the second source alone."""
    c = G.c
    w, mg = c["win"], 25
    ang = math.degrees(math.atan2(UDIR[p][1], UDIR[p][0]))
    deg_aux = c["bias_deg"] - ang
    th_aux = G.th_lead[p] - math.radians(ang)
    absn, T = c["absn"], c["tap"]
    P = absn + T
    Lw = G.win[p][1] - G.win[p][0]
    s0 = P + SRC_OFF
    x0 = s0 + _i("CAL_GAP", 150)
    x1 = x0 + Lw
    nxa = x1 + 40 + P
    nya = w + 2 * mg
    lo, hi = mg, mg + w
    rho = torch.full((nxa, nya), C.EPS, dtype=torch.float64, device=DEV)
    rho[:, lo:hi] = 1.0
    if T > 0:
        r = sin2_ramp(T, c["rmin"])
        rho[:T, lo:hi] *= r[:, None]; rho[nxa - T:, lo:hi] *= r.flip(0)[:, None]
    alpha = torch.maximum(C.quartic_alpha(nxa, nya, B=8, T=8), pad_alpha(nxa + 1, absn, T)[:, None])
    bias = C.bias_vec(c["bias_T"], deg_aux)
    st = C.make_state(rho, bias)
    S = C.IPSolver(st, alpha, bias, [f])
    th = S.eq.solve(rho, th0=torch.full((nxa + 1, nya + 1), th_aux, dtype=torch.float64, device=DEV))
    eqi = dict(S.eq.info)
    S.setup(rho, th)
    masks, xa, xb, xr, info = pure_bv(S, rho, th, f, nxa, nya, s0, lo, hi, nxa - P - 20, "aux" + p, log_prefix)

    def snapw(x):
        return torch.cat([x[0][x0:x1, lo:hi + 1], x[1][x0:x1, lo:hi + 1]], 1).cpu().numpy()
    Cm = np.concatenate([snapw(xr), snapw(xa)], 1)
    z, amps, res = IB.pencil(Cm, _i("CAL_NEXP", 4))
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
    iBV = int(np.argmax(pr))
    oth = [i for i in range(len(keep)) if i != iBV and kk[i].real > 0 and abs(kk[i].imag) < 0.3e6]
    iEX = max(oth, key=lambda i: pa[i]) if oth else None
    labels = [("BV" if i == iBV else ("EX" if i == iEX else f"e{i}")) for i in range(len(keep))]
    Bs = IB.ModeBasis(kk, profs, np.zeros(len(keep)), labels, along="x")
    rn = C.node_rho(rho)
    flux = lambda x: float((S.ops[f].alpha * rn * (x[0].abs() ** 2 + x[1].abs() ** 2))[x0:].sum())
    am = lambda x: Bs.amps(x[:, x0:x1, lo:hi + 1].permute(0, 2, 1)).cpu().numpy()
    ar_, aa_, ab_ = am(xr), am(xa), am(xb)
    F = np.zeros(len(keep))
    F[iBV] = flux(xr) / abs(ar_[iBV]) ** 2
    if iEX is not None:
        F[iEX] = max(flux(xa) - F[iBV] * abs(aa_[iBV]) ** 2, 0.0) / abs(aa_[iEX]) ** 2
    Bs.F = F
    chk = float((F * np.abs(ab_) ** 2).sum() / flux(xb))
    S.release()
    out = {"port": p, "deg_aux": deg_aux, "th_aux": th_aux, "eq_newton": eqi["newton"], "eq_res": eqi["res"],
           "tilt_deg": float(th[nxa // 2, (lo + hi) // 2] - th_aux) * 180 / math.pi,
           "k": [[float(v.real), float(v.imag)] for v in kk], "labels": labels, "F": F.tolist(), "pencil_resid": res,
           "EX_share_pure": float(F[iEX] * abs(ar_[iEX]) ** 2 / flux(xr)) if iEX is not None else None,
           "check_srcB_modal_over_cal": chk, **{k_: v for k_, v in info.items() if k_ != "launch_coef"}, "basis": Bs.to_json()}
    log(f"{log_prefix}aux lead (bias {deg_aux:+.0f} deg, m {math.degrees(th_aux):+.0f} deg, tilt {out['tilt_deg']:+.1f} deg, Newton "
        f"{eqi['newton']} it res {eqi['res']:.0e}): " + "; ".join(f"{labels[i]} k {kk[i].real/1e6:+.2f}{kk[i].imag/1e6:+.3f}j"
                                                                    for i in range(len(keep)))
        + f" (pencil resid {res:.1e}); pure-launch EX share {out['EX_share_pure']}, source-B modal/calorimetric {chk:.4f}")
    del S, st
    return Bs, out


# ============================================================================================ campaign
class Campaign(FD.Campaign):
    def __init__(self, name, outdir):
        self.name, self.out = name, outdir
        os.makedirs(outdir, exist_ok=True)
        self.G = Geometry(name)
        G = self.G
        self.D = (IB.BendDesign if G.ports == ("N",) else FD.Design)(G)       # bend: arc seed (SEED_MODE arc)
        log(f"[iptri:{name}] mesh {G.nx}x{G.ny} @ {C.DXNM:.0f} nm, design {G.c['SX']}x{G.c['SY']} at x[{G.dlo_x},{G.dhi_x}) "
            f"y[{G.dlo_y},{G.dhi_y}), in_y {G.in_y}, output leads {G.ports}: N/S x{G.out_x}, E y{G.out_y}, windows {G.win}; pads "
            f"{G.c['absn']} absorber + {G.c['tap']} taper (rho -> {G.c['rmin']}); bias {G.c['bias_mT']:g} mT at "
            f"{G.c['bias_deg']:g} deg, lead start angles x {math.degrees(G.th_x):.0f} / y {math.degrees(G.th_y):.0f} deg; "
            f"channels {[ch['name'] for ch in G.c['channels']]}")
        t0 = time.time()
        self.state = C.make_state(G.phys(G.rho_ref), G.bias)
        self.S = C.IPSolver(self.state, G.alpha, G.bias, [ch["f0"] for ch in G.c["channels"]])
        self.S.eq.maxit = _i("EQ_MAXIT", 200)
        self.calibrate()
        log(f"[iptri:{name}] calibration {time.time()-t0:.0f}s")
        json.dump({**G.summary(), "calib": self.calib}, open(os.path.join(outdir, "geom.json"), "w"), indent=1, default=str)
        for lab, fill in (("all-solid", 1.0), ("all-void", 0.0)):
            b = ((G.fixed_solid + G.design_mask * fill) >= 0.5).cpu().numpy()
            bl = self.D.legal_full(b)
            log(f"[iptri:{name}] fixed-geometry check ({lab} design): {self.D.viol(b)} DRC cells raw, {self.D.viol(bl)} after "
                f"legalisation ({int((bl != b).sum())} cells changed)")

    def calibrate(self):
        G, S = self.G, self.S
        rho = G.phys(G.rho_ref)
        self.masks, self.P_inc, self.calib, self.basis = {}, {}, {}, {}
        th = S.eq.solve(rho, th0=G.th_guess_ref)
        self.th_ref = th
        log(f"[iptri:{self.name}] reference (straight W->E lead): Newton {S.eq.info['newton']} it, res {S.eq.info['res']:.1e}, "
            f"lead tilt {math.degrees(float(th[G.nx // 2, G.cyc]) - G.th_x):+.2f} deg")
        S.setup(rho, th)
        lo, hi = G.in_y
        for ch in G.c["channels"]:
            f, name = ch["f0"], ch["name"]
            masks, xa, xb, xr, info = pure_bv(S, rho, th, f, G.nx, G.ny, G.s0, lo, hi, G.nx - G.pad - 20, "cal",
                                              f"[iptri:{self.name}] {name} input: ")
            WD = S.ops[f].alpha * C.node_rho(rho) * (xr[0].abs() ** 2 + xr[1].abs() ** 2)
            Pn = float(WD[G.x_in:].sum())
            self.masks[name], self.P_inc[name] = masks, Pn
            self.basis[name], cal = {}, {}
            for p in G.ports:
                self.basis[name][p], cal[p] = aux_lead_basis(G, f, p, f"[iptri:{self.name}] {name} {p}: ")
            self.calib[name] = {"f0": f, "P_inc": Pn, "P_back_over_P": float(WD[:G.s0].sum()) / Pn, **info, "out": cal}
            log(f"[iptri:{self.name}] channel {name}: pure-BV launch (sources {G.s0}, {G.s0 + info['dsrc']}) purity "
                f"{info['purity']}; P_inc {Pn:.4e}")
        S.x0 = {}
        S.release()
        S.eq.last = G.th_guess.clone()             # the first design solve starts from m along every lead

    def readout(self, x, rho, ch):
        G = self.G
        name = ch["name"]
        al = self.S.ops[ch["f0"]].alpha
        WD = al * C.node_rho(rho) * (x[0].abs() ** 2 + x[1].abs() ** 2)
        P = self.P_inc[name]
        D_in = WD[G.x_in:].sum()
        T, modes, cal = {}, {}, 0.0
        for p in G.ports:
            B = self.basis[name][p]
            a = B.amps(G.window(x, p))
            Tm = torch.tensor(B.F, dtype=torch.float64, device=x.device) * a.abs() ** 2 / P
            T[p] = Tm[B.labels.index("BV")]
            Tc = WD[G.port_reg[p]].sum() / P
            T[p + "c"] = Tc
            cal = cal + Tc
            for j, lab in enumerate(B.labels):
                if B.F[j] > 0:
                    modes[f"{p}_{lab}"] = Tm[j]
        return {"T": T, "R": 1.0 - D_in / P, "loss": D_in / P - cal, "modes": modes}

    def eq_diag(self, th, rho):
        G = self.G
        pol = {}
        for p in ("W",) + G.ports:
            if p == "W":
                lo, hi = G.in_y; seg = th[G.s0 + 20:G.x_in, lo:hi + 1]
            elif p == "E":
                lo, hi = G.in_y; a, b = G.win["E"]; seg = th[a:b, lo:hi + 1]
            else:
                lo, hi = G.cross[p]; a, b = G.win[p]; seg = th[lo:hi + 1, a:b]
            pol[p] = float(torch.cos(seg - G.th_lead[p]).min())
        return {"pol_min_cos": pol, "cores": winding_cores(th, rho), "newton": self.S.eq.info.get("newton"),
                "res": self.S.eq.info.get("res")}

    def evaluate(self, rho, want_grad=True, tol=None, keep_fields=False):
        G, S = self.G, self.S
        rho = G.phys(rho)
        stats = {"eq": {}}
        th = S.equilibrium(rho, stats=stats["eq"])
        if S.eq.info["res"] > EQ_RES_MAX:      # stalled warm start: redo from m along every lead
            log(f"[iptri:{self.name}] Newton unconverged (res {S.eq.info['res']:.2e} after {S.eq.info['newton']} steps): "
                f"restart from m along the leads")
            S.eq.last = G.th_guess.clone()
            stats["eq"] = {}
            th = S.equilibrium(rho, stats=stats["eq"])
        dg = self.eq_diag(th.detach(), rho.detach())
        if dg["cores"] or min(dg["pol_min_cos"].values()) < 0.5 or dg["res"] > EQ_RES_MAX:
            log(f"[iptri:{self.name}] EQUILIBRIUM WARNING: {dg}")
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
        self.eq_stats = {**stats.pop("eq"), "diag": dg}
        return J, res, stats, fields


if __name__ == "__main__":
    name, outdir = sys.argv[1], sys.argv[2]
    Campaign(name, outdir).run()
