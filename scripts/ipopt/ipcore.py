"""Shared set-up for the in-plane FDFD work (nmag/freq_ip.py): material and grid of the FVMSW campaigns (YIG Ms 140 kA/m,
A 3.5 pJ/m, alpha 2e-4, 10 nm x 10 nm x 100 nm single layer), in-plane bias, absorbers, line sources, and a solver wrapper
(equilibrium + per-frequency operator + probed block-tridiagonal preconditioner + CUDA graphs)."""
from __future__ import annotations

import gc
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import neuralmag as nm  # noqa: E402
from scipy import constants  # noqa: E402

from nmag.freq import TridiagPreconditioner, graphed, default_restart  # noqa: E402
from nmag.freq_ip import InplaneField, Equilibrium, EqSolve, InplaneLLG, IPSolve  # noqa: E402

DEV = os.environ.get("FDOPT_DEV", "cuda")
Ms, A_EX = 140e3, 3.5e-12
ALPHA = float(os.environ.get("ALPHA_BULK", "2e-4"))           # reduced-damping controls; default 2e-4
DXNM = float(os.environ.get("DXNM", "10"))                       # in-plane cell (nm); 10 for every device, coarser only for films
DX = (DXNM * 1e-9, DXNM * 1e-9, 100e-9)
EPS = 1e-7
H0 = 0.01 * Ms
MU0 = constants.mu_0

_f = lambda n, d: float(os.environ.get(n, d))
_i = lambda n, d: int(os.environ.get(n, d))


def log(*a):
    print(*a, flush=True)


def bias_vec(B_T, deg):
    H = B_T / MU0
    a = math.radians(deg)
    return (H * math.cos(a), H * math.sin(a), 0.0)


def strip_field(nx, ny, x_a, x_b, h, B_c, dev=DEV):
    """In-plane Oersted field (A/m, nodal (2, nx+1, ny+1)) of a thin current strip along y over the film, edges at node
    coordinates x_a < x_b (cells), height h (m, strip mid-plane to film mid-plane), scaled so the field under the strip centre
    is B_c (T, along +x for B_c > 0):  H_x(x) = K/(2 pi) [atan((x - x_a)/h) - atan((x - x_b)/h)], K = I / w the sheet current.
    The out-of-plane component (peaks ~1.3 B_c at the strip edges for w/h ~ 7) tilts m0 by B_z / (B + mu0 Ms) < ~1 deg and is
    not modelled (the in-plane solver keeps m0 in plane). Returns (H map, current I in A)."""
    w = (x_b - x_a) * DX[0]
    x = torch.arange(nx + 1, dtype=torch.float64, device=dev) * DX[0]
    xa, xb = x_a * DX[0], x_b * DX[0]
    prof = torch.atan((x - xa) / h) - torch.atan((x - xb) / h)
    c = 2 * math.atan(w / (2 * h))                                 # prof at the strip centre
    H = torch.zeros((2, nx + 1, ny + 1), dtype=torch.float64, device=dev)
    H[0] = (B_c / MU0 * prof / c)[:, None]
    I = B_c / MU0 * 2 * math.pi * w / c                            # K/(2 pi) * c = B_c / mu0
    return H, I


def make_state(rho, bias, m_init=None, h_map=None):
    """NeuralMag state (exchange + demag + bias registered, m along the bias or m_init; NOT relaxed: the equilibrium is
    solved by nmag.freq_ip.Equilibrium). h_map: optional nodal in-plane field (2, nx+1, ny+1), A/m, added to the bias
    (strip_field; the time-domain counterpart of Equilibrium(h_map=))."""
    nx, ny = rho.shape
    st = nm.State(nm.Mesh([nx, ny], DX), device=rho.device.type)
    st.material.Ms = Ms; st.material.A = A_EX; st.material.alpha = ALPHA
    st.rho = nm.CellFunction(st, tensor=rho)
    b = np.asarray(bias, dtype=float)
    st.m = nm.VectorFunction(st).fill(tuple(b / np.linalg.norm(b)))
    if m_init is not None:
        st.m.tensor[:] = m_init
    nm.ExchangeField().register(st, "exchange"); nm.DemagField().register(st, "demag")
    hb = st.tensor(list(bias))
    if h_map is not None:
        hb = hb.expand(nx + 1, ny + 1, 3).clone()
        hb[..., :2] += h_map.permute(1, 2, 0).to(hb)
    nm.ExternalField(hb).register(st, "bias")
    nm.TotalField("exchange", "demag", "bias").register(st)
    return st


def node_rho(rho):
    rp = torch.nn.functional.pad(rho[None, None], (1, 1, 1, 1))[0, 0]
    return (rp[:-1, :-1] + rp[1:, :-1] + rp[:-1, 1:] + rp[1:, 1:]) / 4.0


def quartic_alpha(nx, ny, L=0, R=0, B=0, T=0, amax=0.5, dev=DEV):
    """nodal alpha (nx+1, ny+1): quartic ramps to amax over L/R/B/T cells at the four domain faces."""
    a = torch.full((nx + 1, ny + 1), ALPHA, dtype=torch.float64, device=dev)
    for n_, side in ((L, "L"), (R, "R"), (B, "B"), (T, "T")):
        if n_ <= 0:
            continue
        r = torch.linspace(0, 1, n_, dtype=torch.float64, device=dev)
        if side == "L":
            a[:n_] = torch.maximum(a[:n_], (amax * (1 - r) ** 4)[:, None])
        elif side == "R":
            a[-n_:] = torch.maximum(a[-n_:], (amax * r ** 4)[:, None])
        elif side == "B":
            a[:, :n_] = torch.maximum(a[:, :n_], (amax * (1 - r) ** 4)[None, :])
        else:
            a[:, -n_:] = torch.maximum(a[:, -n_:], (amax * r ** 4)[None, :])
    return a


def line_source(nx, ny, axis, pos, lo, hi, n_mode, th_src, dev=DEV, h0=H0):
    """Line source across a lead: axis 'x' = a line at x = pos spanning nodes y in [lo, hi] (a lead along x), axis 'y' = a
    line at y = pos spanning x in [lo, hi]. Transverse profile sin(n pi u). Rotating drive in the (e1, z) plane with
    e1 = (-sin th_src, cos th_src, 0): h(t) = h0 prof (e1 cos wt + z sin wt), i.e. phasor H = h0 prof (e1 - i z)."""
    j = torch.arange(lo, hi + 1, dtype=torch.float64, device=dev)
    u = (j - lo + 1) / (hi - lo + 2)
    prof = h0 * torch.sin(n_mode * math.pi * u)
    mc = torch.zeros((nx + 1, ny + 1, 3), dtype=torch.float64, device=dev); ms = torch.zeros_like(mc)
    e1 = (-math.sin(th_src), math.cos(th_src))
    if axis == "x":
        mc[pos, lo:hi + 1, 0] = e1[0] * prof; mc[pos, lo:hi + 1, 1] = e1[1] * prof
        ms[pos, lo:hi + 1, 2] = prof
    else:
        mc[lo:hi + 1, pos, 0] = e1[0] * prof; mc[lo:hi + 1, pos, 1] = e1[1] * prof
        ms[lo:hi + 1, pos, 2] = prof
    return mc, ms


class _Facade:
    pass


class IPSolver:
    """Equilibrium + FDFD operators for a set of frequencies on one mesh."""

    def __init__(self, state, alpha, bias, freqs, ghost_alpha=None, eq_tol=1e-10, h_map=None):
        self.state = state
        self.F = InplaneField(state)
        self.eq = Equilibrium(self.F, bias, DX, tol=eq_tol, h_map=h_map)
        self.freqs = sorted(freqs)
        ga = _f("GHOST_ALPHA", 0.5) if ghost_alpha is None else ghost_alpha
        self.ops = {f: InplaneLLG(self.F, self.eq, alpha, 2 * math.pi * f, ghost_alpha=ga, ghost_p=_f("GHOST_P", 8.0))
                    for f in self.freqs}
        self.budget = _f("PREC_BUDGET_GB", 6.0)
        self.tol = _f("TOL", 1e-8)
        self.use_graph = _i("USE_GRAPH", 1)
        self.x0 = {}
        self.facade = {}
        self.t_setup = 0.0

    def equilibrium(self, rho, stats=None):
        """th(rho), differentiable (implicit function theorem) when rho requires grad."""
        opts = {"stats": stats if stats is not None else {}}
        if rho.requires_grad:
            return EqSolve.apply(rho, self.eq, opts)
        th = self.eq.solve(rho)
        if stats is not None:
            stats.update(eq_newton=self.eq.info["newton"], eq_res=self.eq.info["res"], eq_lin=self.eq.info["lin_iters"])
        return th

    def setup(self, rho_d, th_d):
        self.release()
        t0 = time.time()
        for f in self.freqs:
            self.ops[f].set_state(rho_d, th_d)
        # PREC_FREF first (default) | mid: the frequency whose operator is probed (and, with PREC_SHARE_REL, whose factors
        # are shared); PREC_SHIFT: artificial preconditioner damping (nmag.freq.BlockThomasPrecond shift; 0 = exact band)
        f_ref = self.freqs[len(self.freqs) // 2] if os.environ.get("PREC_FREF", "first") == "mid" else self.freqs[0]
        blocks = self.ops[f_ref].probe_tridiag()
        share = _f("PREC_SHARE_REL", 0.0)
        shift = _f("PREC_SHIFT", 0.0)
        self.P = {}
        for f in [f_ref] + [g for g in self.freqs if g != f_ref]:
            near = [g for g in self.P if abs(f / g - 1.0) <= share]
            if near:
                self.P[f] = self.P[near[0]]
                continue
            sc = f_ref / f
            bl = blocks if sc == 1.0 else tuple(b * sc for b in blocks)
            self.P[f] = TridiagPreconditioner(self.ops[f], blocks=bl, adjoint=True, mem_budget_gb=self.budget, shift=shift)
            del bl
        del blocks
        for f in self.freqs:
            op, P = self.ops[f], self.P[f]
            o = _Facade()
            if self.use_graph and DEV == "cuda":
                Gr = graphed(op, P)
                o.matvec, o.rmatvec, Pf = Gr["matvec"], Gr["rmatvec"], Gr["P"]
            else:
                o.matvec, o.rmatvec, Pf = op.matvec, op.rmatvec, P
            self.facade[f] = (o, Pf)
        if DEV == "cuda":
            torch.cuda.synchronize()
        self.t_setup = time.time() - t0

    def release(self):
        self.facade = {}
        self.P = None
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    def solve(self, rho, th, f, masks, key, tol=None, stats=None):
        o, P = self.facade[f]
        op = self.ops[f]
        opts = {"tol": tol or self.tol, "stats": stats if stats is not None else {},
                "restart": _i("RESTART", 0) or default_restart(op.n, budget_gb=self.budget * 0.5),
                "maxiter": _i("MAXITER", 4000), "release": True}
        if os.environ.get("KRYLOV_Z64", "0") == "1":     # 2026-11-06: complex64 FGMRES Z basis (lossless, nmag.freq.gmres)
            opts["zdtype"] = torch.complex64
        if key in self.x0:
            opts["x0"] = self.x0[key]
        x = IPSolve.apply(rho, th, op, masks, o, P, opts)
        self.x0[key] = x.detach()
        return x
