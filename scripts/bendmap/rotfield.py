"""Adiabatic-limit proxy of a constant-width bend: a STRAIGHT 350 nm guide along +x in a 150 mT in-plane
field whose direction rotates from +x (along the guide: backward-volume input) to -y (across the guide: surface-wave
output) over a ramp of length L. Every guide segment then sees the field at the local angle psi(x) = 90 deg * (x - x0)/L,
i.e. exactly the self-consistent straight-guide state of a bend segment at angle psi (lead_scan.py geometry a<psi>,
localmode.straight_state), at the angular rate 1/R_eq of a circular arc of radius R_eq = 2 L / pi, but without the
curvature. The rotation sense (field turning to -y while the guide keeps +x) is the bend's (field at -psi to the local
guide direction), so edge modes sit on the same side as in bend151. L -> infinity is the adiabatic limit on a thin mesh
(nx ~ 760 + L cells, ny 85): tens of um fit on the local 16 GB GPU.

Instrument = the bend151 instrument transplanted:
  * launch: the pure-BV launch of ipbend.Campaign.calibrate (two line sources, shared-pole pencil) on the reference guide
    (same mesh, uniform field along +x), P_inc = reference dissipation east of x_in;
  * output: the MSSW n=1 modal readout of ipbend.calibrate_output (straight lead along +y, bias +x, same pads / window)
    mapped onto the +x lead with the field along -y by the exact 90-degree rotation (x, y) -> (y, -x): tangent components
    (x1 along e1, x2 along z) are invariant, the cross-section order is reversed; T_N calorimetric in the port region,
    R = 1 - D_in / P_inc, loss = D_in / P_inc - T_N (as ipbend.Campaign.readout).
Usage (GPU): python scripts/bendmap/rotfield.py <out.json>
  env LRAMP_UM (comma list, um; 0 = abrupt 90-degree field step), FREQS_GHZ (6.08,6.10,6.12), BIAS_T 0.15, PREC_BUDGET_GB,
  plus REF_ONLY=1 (straight BV reference transmission only), PROFILE (linear | smooth: psi = 90 sin^2(pi u / 2)).
  LAUNCH=fund: pure launch of ONE input wave at any field with
  ipbend.Campaign.launch_fund (the BV wave when the lead has one, else the fundamental forward exchange wave, as the 110/65 mT
  bends rb110/rb65), and the output fundamental chosen by ipbend.select_ms (launch-share rule, needed at low field)."""
from __future__ import annotations

import json
import math
import os
import sys
import time
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "ipopt"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "fdopt"))
import ipcore as C  # noqa: E402
import ipbend as IB  # noqa: E402

log, _f, _i = C.log, C._f, C._i
DEV = C.DEV
W, MG = int(os.environ.get("ROT_W", "35")), 25   # lead width (cells; ROT_W, 2026-12-08 held-out width test) and void margins
PADL, SRC_OFF, GAP = 250, 10, 150       # as bend151 (padL, SRC_OFF, src_gap)
OUTMON, WIN_LO, WIN_HI, OUT_LEN = 100, 100, 10, 250   # as bend151 (outmon, win_lo, win_hi, out_len)
# Local scattering at the 150 mT turning point: PSI_END_DEG < 90 stops the ramp at that angle (same
# local rate 90 deg / L, ramp length L * PSI_END / 90) and the guide continues at PSI_END; the output is decomposed by a
# shared-pole pencil of the post-ramp field into waves k_j with power P_j = D_j / (1 - exp(-2 kappa_j dx)) (D_j: the wave's
# dissipation per column at the window start, kappa_j = |Im k_j|: a uniform lossy guide's dP/dx = -2 kappa P), referred to
# the ramp end. The 90-deg output basis is not used then.
PSI_END = float(os.environ.get("PSI_END_DEG", "90"))
if PSI_END < 90:
    OUT_LEN = 450
PADR = 200                              # MSSW-geometry absorber at the east end (bend151 padT)
IN_GUARD = 20
# Edge-barrier control: EDGE_ETA x the 90-deg demag dip of the 350-nm guide (strip solver,
# analysis/prl/notes/wide/data/edge_dip_w350.json, written by control.exact_dip_mT there) added to the bias magnitude across the guide, along the local bias direction,
# everywhere (input reference, ramp, output-lead calibration). 0 = off (default).
EDGE_ETA = float(os.environ.get("EDGE_ETA", "0"))
DIP_JSON = os.path.join(ROOT, "analysis", "prl", "notes", "wide", "data", "edge_dip_w350.json")


def edge_nodes_A_per_m(n_cells):
    """EDGE_ETA x dip at the n_cells + 1 nodes across a guide of n_cells (A/m); clamped at the edge nodes."""
    d = json.load(open(DIP_JSON))
    assert n_cells == len(d["dip_mT"]), "edge control tabulated for the 35-cell guide only"
    yc = np.asarray(d["y_nm"]); yn = np.arange(n_cells + 1) * 10.0
    return EDGE_ETA * np.interp(yn, yc, np.asarray(d["dip_mT"])) * 1e-3 / C.MU0
PENCIL_WIN = 400                        # launch-calibration pencil window (cells)


class Mesh:
    def __init__(self, L_cells):
        self.L = int(L_cells)
        self.s0 = PADL + SRC_OFF
        self.xr0 = self.s0 + GAP                         # ramp start (= bend151 design-region W face)
        self.xr1 = self.xr0 + self.L                     # ramp end (= N face)
        self.nx = self.xr1 + OUT_LEN + PADR
        self.ny = W + 2 * MG
        self.ylo, self.yhi = MG, MG + W
        self.x_in = self.xr0 - IN_GUARD
        self.x_port = self.xr1 + OUTMON
        self.win = (self.xr1 + WIN_LO, self.xr1 + OUT_LEN - WIN_HI)
        rho = torch.full((self.nx, self.ny), C.EPS, dtype=torch.float64, device=DEV)
        rho[:, self.ylo:self.yhi] = 1.0
        self.rho = rho
        self.alpha = C.quartic_alpha(self.nx, self.ny, L=PADL, R=PADR, B=8, T=8)

    def psi_nodes(self, profile="linear"):
        """field angle psi (rad, measured from +x toward -y) at the node columns."""
        x = torch.arange(self.nx + 1, dtype=torch.float64, device=DEV)
        if self.L == 0:
            u = (x >= self.xr0).to(torch.float64)
        else:
            u = torch.clamp((x - self.xr0) / self.L, 0.0, 1.0)
        if profile == "smooth":
            u = torch.sin(0.5 * math.pi * u) ** 2
        return math.radians(PSI_END) * u

    def h_map(self, B_T, profile="linear"):
        H = B_T / C.MU0
        ps = self.psi_nodes(profile)
        hm = torch.zeros((2, self.nx + 1, self.ny + 1), dtype=torch.float64, device=DEV)
        hm[0] = (H * (torch.cos(ps) - 1.0))[:, None]
        hm[1] = (-H * torch.sin(ps))[:, None]
        if EDGE_ETA > 0:
            g = torch.zeros(self.ny + 1, dtype=torch.float64, device=DEV)
            g[self.ylo:self.yhi + 1] = torch.tensor(edge_nodes_A_per_m(self.yhi - self.ylo), device=DEV)
            hm[0] += torch.cos(ps)[:, None] * g[None, :]
            hm[1] += -torch.sin(ps)[:, None] * g[None, :]
        return hm

    def h_ref(self):
        """edge control in the reference guide (uniform field along +x): extra field along +x across the guide."""
        hm = torch.zeros((2, self.nx + 1, self.ny + 1), dtype=torch.float64, device=DEV)
        hm[0, :, self.ylo:self.yhi + 1] = torch.tensor(edge_nodes_A_per_m(self.yhi - self.ylo), device=DEV)[None, :]
        return hm


def out_basis(f, B_T):
    """MSSW-lead modal basis (ipbend.calibrate_output on the bend151 output-lead geometry), mapped to the +x lead / -y field."""
    G = types.SimpleNamespace(c={"wout": W, "padT": PADR, "out_len": OUT_LEN, "outmon": OUTMON, "win_hi": WIN_HI},
                              win_y=(0, OUT_LEN - WIN_HI - WIN_LO), th_bias=0.0)
    # cache (the calibration is ~8 min on CPU and independent of L): runs/paper/bendmap/basis_<f>_<B>.pt
    tag = (f"_W{W}" if W != 35 else "") + (f"_a{C.ALPHA:g}" if C.ALPHA != 2e-4 else "") \
        + (f"_dip{EDGE_ETA:g}" if EDGE_ETA > 0 else "")                                    # 2026-12-08: keyed
    cp = os.path.join(ROOT, "runs", "paper", "bendmap", f"basis_{f/1e9:.3f}_{B_T*1e3:.0f}mT{tag}.pt")
    if os.path.exists(cp):
        cal = torch.load(cp, map_location=DEV, weights_only=False)
        log(f"[rotfield] {f/1e9:.3f} GHz output-lead basis from cache {cp}")
    else:
        if EDGE_ETA > 0:          # output lead (along +y, bias +x, cells x in [25, 25 + W)): extra field along +x
            ms0, ip0 = C.make_state, C.IPSolver

            def lead_map(rho):
                nxa, nya = rho.shape
                hm = torch.zeros((2, nxa + 1, nya + 1), dtype=torch.float64, device=DEV)
                hm[0, MG:MG + W + 1, :] = torch.tensor(edge_nodes_A_per_m(W), device=DEV)[:, None]
                return hm
            C.make_state = lambda rho, bias, m_init=None, h_map=None: ms0(rho, bias, m_init, h_map=lead_map(rho))

            class _IPS(ip0):
                def __init__(self, st, alpha, bias, freqs, **kw):
                    kw["h_map"] = lead_map(st.rho.tensor)
                    super().__init__(st, alpha, bias, freqs, **kw)
            C.IPSolver = _IPS
            try:
                cal = IB.calibrate_output(G, f, C.bias_vec(B_T, 0.0), log_prefix=f"[rotfield] {f/1e9:.3f} GHz output lead: ")
            finally:
                C.make_state, C.IPSolver = ms0, ip0
        else:
            cal = IB.calibrate_output(G, f, C.bias_vec(B_T, 0.0), log_prefix=f"[rotfield] {f/1e9:.3f} GHz output lead: ")
        torch.save(cal, cp)
    labs = [f"{l['par']}{j}" for j, l in enumerate(cal["labels"])]
    cand = [j for j, l in enumerate(cal["labels"]) if l["par"] == "S" and l["forward"]]
    jMS = max(cand, key=lambda j: cal["labels"][j]["centre_frac"] - cal["labels"][j]["edge_frac"])
    if os.environ.get("LAUNCH", "bv") == "fund" and all("share1" in cal["labels"][j] for j in cand):
        jMS = IB.select_ms(cal)                      # caches made before 2026-11-06 lack share1: centre-minus-edge rule
    labs[jMS] = "MS"
    return IB.ModeBasis(cal["k"], cal["profs"], cal["F"], labs), cal


def pure_bv_launch(M, S, th, f):
    """ipbend.Campaign.calibrate, launch part (reference: the same guide in the uniform +x field)."""
    lo, hi = M.ylo, M.yhi
    rho = M.rho
    A = C.line_source(M.nx, M.ny, "x", M.s0, lo, hi, 1, 0.0)
    # pencil window capped at 400 cells: the reference guide is uniform, and a window over the whole (long-L) guide makes
    # the pencil SVD the bottleneck (single-threaded minutes); launch purity is ~1e-10 either way
    xs = slice(M.s0 + 60, min(M.nx - PADR - 20, M.s0 + 60 + PENCIL_WIN))
    with torch.no_grad():
        xa = S.solve(rho, th, f, A, key="calA", tol=1e-10)
    Ca = torch.cat([xa[0][xs, lo:hi + 1], xa[1][xs, lo:hi + 1]], 1).cpu().numpy()
    z, amps, res = IB.pencil(Ca, 4)
    k = 1j * np.log(z) / C.DX[0]
    sel, pw = IB.classify(k, amps, rule="top", top=2)
    kf = k[sel]
    assert len(sel) == 2 and (kf.real < 0).sum() == 1, f"expected one BV + one exchange forward wave, got {kf}"
    d = int(round(math.pi / abs(kf[0].real - kf[1].real) / C.DX[0]))
    B = C.line_source(M.nx, M.ny, "x", M.s0 + d, lo, hi, 1, 0.0)
    with torch.no_grad():
        xb = S.solve(rho, th, f, B, key="calB", tol=1e-10)
    xs2 = slice(M.s0 + d + 60, min(M.nx - PADR - 20, M.s0 + d + 60 + PENCIL_WIN))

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
        x = S.solve(rho, th, f, (mc, ms), key="ref", tol=1e-10)
    Cx = snap(x)
    V = np.stack([z[j] ** np.arange(Cx.shape[0]) for j in range(len(z))], 1)
    am = np.linalg.lstsq(V, Cx, rcond=None)[0]
    pwx = (np.abs(am) ** 2).sum(1)
    purity = {f"{k[j].real/1e6:+.2f}/um": float(pwx[j] / pwx[sel].sum()) for j in sel}
    WD = S.ops[f].alpha * C.node_rho(rho) * (x[0].abs() ** 2 + x[1].abs() ** 2)
    P = float(WD[M.x_in:].sum())
    # reference straight-lead transmission over the same path (Gilbert loss only): port-region share of P
    Tref = float(WD[M.x_port:].sum()) / P
    return (mc, ms), P, {"bv_k": float(k[jBV].real), "dsrc": d, "purity": purity, "T_ref_port": Tref}


def fund_launch(M, S, th, f):
    """LAUNCH=fund: ipbend.Campaign.launch_fund on the reference guide (uniform +x field), with the pencil window capped
    like pure_bv_launch."""
    x0_max = M.s0 + 2 * 60 + 60 + PENCIL_WIN                          # src offsets <= ~2 d, then the 400-cell window
    G = types.SimpleNamespace(nx=M.nx, ny=M.ny, s0=M.s0, x_in=M.x_in, th_bias=0.0, in_y=(M.ylo, M.yhi),
                              c={"padR": max(PADR, M.nx - 20 - x0_max), "src_gap": GAP})
    fake = types.SimpleNamespace(G=G, S=S, name="rotfield", keep_launch=False)
    coef, mc, ms, P, Pback, info = IB.Campaign.launch_fund(fake, f, f"{f/1e9:.3f}", M.rho, th)
    WD = S.ops[f].alpha * C.node_rho(M.rho)
    with torch.no_grad():
        x = S.solve(M.rho, th, f, (mc, ms), key="ref" + f"{f/1e9:.3f}", tol=1e-10)
    WD = WD * (x[0].abs() ** 2 + x[1].abs() ** 2)
    Tref = float(WD[M.x_port:].sum()) / P
    return (mc, ms), P, {"bv_k": info["k_in"], "dsrc": info["offsets"], "purity": info["purity"], "T_ref_port": Tref,
                         "regime_input": info["regime_input"], "lead_waves": info["lead_waves"]}


def readout(M, S, x, f, P, basis):
    al = S.ops[f].alpha
    WD = al * C.node_rho(M.rho) * (x[0].abs() ** 2 + x[1].abs() ** 2)
    D_in = float(WD[M.x_in:].sum())
    TN = float(WD[M.x_port:].sum()) / P
    xw = x[:, M.win[0]:M.win[1], M.ylo:M.yhi + 1].permute(0, 2, 1).flip(1).contiguous()   # (2, cross reversed, along)
    a = basis.amps(xw)
    Tm = torch.tensor(basis.F, dtype=torch.float64, device=x.device) * a.abs() ** 2 / P
    jMS = basis.labels.index("MS")
    modes = {basis.labels[j]: float(Tm[j]) for j in range(len(basis.labels)) if basis.F[j] > 0}
    return {"T_MS": float(Tm[jMS]), "T_N": TN, "R": 1.0 - D_in / P, "loss": D_in / P - TN, "modes": modes,
            "sum_modal": float(sum(modes.values()))}


def readout_pencil(M, S, x, f, P, n_exp=8):
    al = S.ops[f].alpha
    WD = al * C.node_rho(M.rho) * (x[0].abs() ** 2 + x[1].abs() ** 2)
    D_in = float(WD[M.x_in:].sum())
    TN = float(WD[M.x_port:].sum()) / P
    x0, x1 = M.xr1 + WIN_LO, M.xr1 + OUT_LEN - WIN_HI
    lo, hi = M.ylo, M.yhi
    Cx = torch.cat([x[0][x0:x1, lo:hi + 1], x[1][x0:x1, lo:hi + 1]], 1).cpu().numpy()
    z, amps, resid = IB.pencil(Cx, n_exp)
    k = 1j * np.log(z) / C.DX[0]
    wy = (al * C.node_rho(M.rho))[x0, lo:hi + 1].cpu().numpy() if torch.is_tensor(al) else \
        float(al) * C.node_rho(M.rho)[x0, lo:hi + 1].cpu().numpy()
    waves = []
    n = hi - lo + 1
    for j in range(len(z)):
        a = amps[j]
        D = float((wy * (np.abs(a[:n]) ** 2 + np.abs(a[n:]) ** 2)).sum())     # the readout's dissipation weights
        kap = -k[j].imag
        prop = abs(k[j].imag) < 0.5e6
        Pw = D / (1.0 - math.exp(-2 * abs(kap) * C.DX[0])) if prop and abs(kap) > 0 else float("nan")
        prof = np.abs(a[:n]) ** 2 + np.abs(a[n:]) ** 2
        edge = float((prof[:6].sum() + prof[-6:].sum()) / prof.sum())
        waves.append({"k_re_um": float(k[j].real / 1e6), "k_im_um": float(k[j].imag / 1e6), "forward": bool(kap > 0),
                      "propagating": bool(prop), "T_at_window": Pw / P, "T_at_ramp_end": Pw / P * math.exp(2 * kap * (x0 - M.xr1) * C.DX[0])
                      if prop else float("nan"), "edge_frac": edge})
    waves.sort(key=lambda w_: -abs(w_["T_at_window"]) if w_["T_at_window"] == w_["T_at_window"] else 0)
    return {"T_N": TN, "R": 1.0 - D_in / P, "loss": D_in / P - TN, "T_MS": float("nan"), "waves": waves, "pencil_resid": resid,
            "sum_fw": float(sum(w_["T_at_ramp_end"] for w_ in waves if w_["forward"] and w_["propagating"])), "sum_modal": float("nan")}


def main(out):
    B_T = _f("BIAS_T", 0.15)
    freqs = [float(v) * 1e9 for v in os.environ.get("FREQS_GHZ", "6.08,6.10,6.12").split(",")]
    Ls = [float(v) for v in os.environ.get("LRAMP_UM", "0.5,1.19,2,4").split(",")]
    profile = os.environ.get("PROFILE", "linear")
    res = json.load(open(out)) if os.path.exists(out) else {}
    bases = {}
    for f in freqs:
        if PSI_END < 90:
            bases[f] = None
            continue
        key = f"basis_{f/1e9:.3f}"
        bases[f], cal = out_basis(f, B_T)
        res.setdefault("_calib", {})[f"{f/1e9:.3f}"] = {"labels": cal["labels"], "info": cal["info"]}
    for L_um in Ls:
        key = f"L{L_um:g}_{profile}"
        if key in res and all(f"{f/1e9:.3f}" in res[key]["res"] for f in freqs):
            continue
        t0 = time.time()
        M = Mesh(round(L_um * 1e-6 / C.DX[0] * PSI_END / 90.0))
        bias = C.bias_vec(B_T, 0.0)
        torch.cuda.reset_peak_memory_stats() if DEV == "cuda" else None
        # reference (uniform +x field): launch + P_inc
        href = M.h_ref() if EDGE_ETA > 0 else None
        st = C.make_state(M.rho, bias, h_map=href)
        Sr = C.IPSolver(st, M.alpha, bias, freqs, h_map=href)
        thr = Sr.equilibrium(M.rho)
        Sr.setup(M.rho, thr)
        launch = {}
        for f in freqs:
            launch[f] = fund_launch(M, Sr, thr, f) if os.environ.get("LAUNCH", "bv") == "fund" else pure_bv_launch(M, Sr, thr, f)
        Sr.release(); del Sr, st
        # device: rotated field
        hm = M.h_map(B_T, profile)
        st = C.make_state(M.rho, bias, h_map=hm)
        S = C.IPSolver(st, M.alpha, bias, freqs, h_map=hm)
        th = S.equilibrium(M.rho)
        eqi = dict(S.eq.info); eqi.pop("hist", None)
        S.setup(M.rho, th)
        rr = {}
        for f in freqs:
            masks, P, li = launch[f]
            stt = {}
            with torch.no_grad():
                x = S.solve(M.rho, th, f, masks, key="dev", tol=1e-10, stats=stt)
            r = readout(M, S, x, f, P, bases[f]) if PSI_END >= 90 else readout_pencil(M, S, x, f, P)
            r.update({"P_inc": P, **li, "iters": stt.get("fwd_iters"), "resid": stt.get("fwd_resid")})
            rr[f"{f/1e9:.3f}"] = r
            log(f"[rotfield] L {L_um:g} um ({profile}, R_eq {2*L_um/math.pi:.2f} um) {f/1e9:.3f} GHz: T_MS {r['T_MS']:.4f} T_N "
                f"{r['T_N']:.4f} R {r['R']:.4f} loss {r['loss']:.4f} | sum modal {r['sum_modal']:.4f} | straight-lead T_ref "
                f"{li['T_ref_port']:.4f} | it {stt.get('fwd_iters')}")
            if PSI_END < 90:
                log(f"[rotfield]    psi_end {PSI_END:g}: forward waves at the ramp end " + " | ".join(
                    f"k {w_['k_re_um']:+.2f}{w_['k_im_um']:+.3f}j T {w_['T_at_ramp_end']:.4f} edge {w_['edge_frac']:.2f}"
                    for w_ in r["waves"] if w_["forward"] and w_["propagating"]) + f" (sum {r['sum_fw']:.4f}, pencil resid {r['pencil_resid']:.1e})")
            if _i("KEEP_FIELDS", 0):
                np.savez_compressed(out.replace(".json", f"_{key}_{f/1e9:.3f}.npz"), x=x.cpu().numpy().astype(np.complex64),
                                    theta=th.cpu().numpy().astype(np.float32))
        S.release(); del S, st
        res[key] = {"L_um": L_um, "R_eq_um": 2 * L_um / math.pi, "profile": profile, "psi_end_deg": PSI_END, "mesh": [M.nx, M.ny], "eq": eqi,
                    "res": rr, "t_s": time.time() - t0,
                    "peak_GB": torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else None}
        json.dump(res, open(out + ".tmp", "w"), indent=1, default=float)
        os.replace(out + ".tmp", out)
        log(f"[rotfield] L {L_um:g} um done in {time.time()-t0:.0f}s, mesh {M.nx}x{M.ny}, peak "
            f"{res[key]['peak_GB']} GB")


if __name__ == "__main__":
    main(sys.argv[1])
