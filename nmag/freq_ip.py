"""FDFD linearised LLG for IN-PLANE magnetised single-layer films (BVMSW / MSSW), with the equilibrium adjoint.

Extends nmag/freq.py from m0 = +-z to a relaxed, spatially varying in-plane equilibrium
m0 = (cos th, sin th, 0) (th per node). Single-layer meshes have N_xz = N_yz = 0 exactly, so the static state stays in
plane and the dynamics decouple into an in-plane block (exchange + N_xx/N_xy/N_yy demag acting on the in-plane transverse
component) and a z block (exchange + N_zz demag).

Tangent basis per node: e1 = (-sin th, cos th, 0) (in plane, perpendicular to m0), e2 = m0 x e1 = z. At equilibrium
(h0 = p m0, p = h0.m0) the tangent operator has the planar form of nmag.freq.PlanarLLG,
    E^T L E x = -g (J - a)(H_t x - p x),   H_t x = (e1 . H_ip(x1 e1), H_z(x2)),   J(a, b) = (-b, a),
with p now a per-node field. Dropping the residual perpendicular field h0_perp is exact on the equilibrium manifold, so
total derivatives along it (the only ones the optimiser takes) are exact.

Static equilibrium: torque tau(th) = e1 . h0(th) = 0 at every node (void "ghost" nodes included), solved by Newton,
K dth = -tau with K = d tau/d th = e1 . H_ip(e1 .) - p (= the in-plane block of H_t - p; -K is the energy Hessian).
Gradient: rho -> th(rho) (EqSolve, implicit function theorem: K^T mu = dJ/dth, dJ/drho -= mu^T d tau/d rho)
         -> x(rho, th) (IPSolve, FDFD adjoint: A^H lam = dJ/dx*, dJ/d(rho, th) = Re<lam, d(b - A x)>).
Conventions as nmag/freq.py: m(t) = m0 + Re[M e^{iwt}], M = x1 e1 + x2 z; drive phasor H = mask_cos - i mask_sin;
all operators scaled by 1/w.
"""
from __future__ import annotations

import math
import time
from typing import Optional

import torch

from nmag.freq import GAMMA_PRIME, PlanarField, gmres

_PADS = ([0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 1, 0])


class InplaneField:
    """Exchange + demag of single-layer nodal fields split into the in-plane block (PlanarField) and the z block.
    Real batched inputs: in-plane (B, 2, nx+1, ny+1), z (B, nx+1, ny+1). rho explicit (differentiable)."""

    def __init__(self, state, planar: Optional[PlanarField] = None):
        self.P = PlanarField(state) if planar is None else planar
        N = self.P.ff3.N
        assert float(N[0, 2].abs().max()) == 0.0 and float(N[1, 2].abs().max()) == 0.0, "needs a single-layer mesh"
        self.Nzz = self.P.Nzz
        self.nx, self.ny = self.P.nx, self.P.ny
        self._Nc = {}

    def coeffs(self, rho):
        return self.P.coeffs(rho)

    def _N(self, dtype):
        if dtype == self.Nzz.dtype:
            return self.Nzz
        if dtype not in self._Nc:
            self._Nc[dtype] = self.Nzz.to(dtype)
        return self._Nc[dtype]

    def _exch(self, X, wex, mex):
        f = (X[..., :-1, :-1], X[..., :-1, 1:], X[..., 1:, :-1], X[..., 1:, 1:])
        M0 = self.P.M0
        h = 0
        for a in range(4):
            Ca = M0[a, 0] * f[0] + M0[a, 1] * f[1] + M0[a, 2] * f[2] + M0[a, 3] * f[3]
            h = h + torch.nn.functional.pad(wex * Ca, _PADS[a])
        return h / mex

    def ip(self, X, rho, coef):
        return self.P(X, rho, coef)

    def ipT(self, Y, rho, coef):
        return self.P.T(Y, rho, coef)

    def zz(self, Z, coef):
        """exchange + N_zz demag of a z-component field Z (B, nx+1, ny+1)."""
        wex, mex, wd, md = coef[:4]
        nx, ny = self.nx, self.ny
        hex_ = self._exch(Z, wex, mex)
        Zc = 0.25 * (Z[..., :-1, :-1] + Z[..., :-1, 1:] + Z[..., 1:, :-1] + Z[..., 1:, 1:])
        F = torch.fft.rfftn(wd * Zc, s=(2 * nx, 2 * ny), dim=(-2, -1))
        Hc = torch.fft.irfftn(self._N(Z.dtype) * F, s=(2 * nx, 2 * ny), dim=(-2, -1))[..., :nx, :ny]
        return hex_ + self.P._c2n(wd * Hc) / md

    def zzT(self, Y, coef):
        """exact transpose of zz (cf. PlanarField.T)."""
        wex, mex, wd, md = coef[:4]
        nx, ny = self.nx, self.ny
        hex_ = 0
        Ye = Y / mex
        f = (Ye[..., :-1, :-1], Ye[..., :-1, 1:], Ye[..., 1:, :-1], Ye[..., 1:, 1:])
        M0 = self.P.M0
        for a in range(4):
            Ca = M0[a, 0] * f[0] + M0[a, 1] * f[1] + M0[a, 2] * f[2] + M0[a, 3] * f[3]
            hex_ = hex_ + torch.nn.functional.pad(wex * Ca, _PADS[a])
        Yd = Y / md
        Zc = wd * (Yd[..., :-1, :-1] + Yd[..., :-1, 1:] + Yd[..., 1:, :-1] + Yd[..., 1:, 1:])
        F = torch.fft.rfftn(Zc, s=(2 * nx, 2 * ny), dim=(-2, -1))
        Hc = torch.fft.irfftn(self._N(Y.dtype) * F, s=(2 * nx, 2 * ny), dim=(-2, -1))[..., :nx, :ny]
        return hex_ + 0.25 * self.P._c2n(wd * Hc)


# ============================================================================================ static equilibrium
class Equilibrium:
    """In-plane static equilibrium th(rho) of a single-layer film in an in-plane bias (A/m, (hx, hy[, 0])) plus an optional
    nodal in-plane field map h_map (2, nx+1, ny+1) A/m (e.g. the Oersted field of a current line; rho-independent, so the
    equilibrium adjoint is unchanged). Residuals and the Newton preconditioner stay normalised by the uniform bias."""

    def __init__(self, field: InplaneField, h_bias, dx, tol: float = 1e-9, maxit: int = 30, lin_tol: float = 1e-11,
                 verbose: bool = False, h_map: Optional[torch.Tensor] = None):
        self.F = field
        self._dx = (float(dx[0]), float(dx[1]))
        hb = torch.as_tensor(h_bias, dtype=torch.float64).reshape(-1)
        self.hb = (float(hb[0]), float(hb[1]))
        self.hb_norm = math.hypot(*self.hb)
        self.h_map = h_map
        self.tol, self.maxit, self.lin_tol, self.verbose = tol, maxit, lin_tol, verbose
        self.last = None              # warm start (th of the previous solve)
        self.info = {}
        self._pc = None

    # ---- static field, torque, stiffness
    def h0(self, th, rho, coef=None):
        """static field (2, nxn, nyn) = in-plane exchange + demag of m0(th) + bias."""
        coef = self.F.coeffs(rho) if coef is None else coef
        m = torch.stack((torch.cos(th), torch.sin(th)))[None]
        h = self.F.ip(m, rho, coef)[0]
        h = torch.stack((h[0] + self.hb[0], h[1] + self.hb[1]))
        return h if self.h_map is None else h + self.h_map

    def torque(self, th, rho, coef=None):
        h = self.h0(th, rho, coef)
        return -torch.sin(th) * h[0] + torch.cos(th) * h[1]

    def p_of(self, th, rho, coef=None):
        h = self.h0(th, rho, coef)
        return torch.cos(th) * h[0] + torch.sin(th) * h[1]

    def K(self, d, th, rho, coef, p):
        """d tau / d th applied to d (B, nxn, nyn):  e1 . H_ip(e1 d) - p d."""
        c, s = torch.cos(th), torch.sin(th)
        h = self.F.ip(torch.stack((-s * d, c * d), -3), rho, coef)
        return -s * h[:, 0] + c * h[:, 1] - p * d

    def KT(self, d, th, rho, coef, p):
        c, s = torch.cos(th), torch.sin(th)
        h = self.F.ipT(torch.stack((-s * d, c * d), -3), rho, coef)
        return -s * h[:, 0] + c * h[:, 1] - p * d

    def _precond(self, shape, dtype, device, pbar):
        """constant-coefficient FFT approximation  -(pbar + l_ex k^2)^-1  (Neumann-like via even extension)."""
        key = (shape, pbar)
        if self._pc is not None and self._pc[0] == key:
            return self._pc[1]
        nxn, nyn = shape
        P = self.F.P
        Ms = float(P.Ms.reshape(-1)[0]); A = float(P.A.reshape(-1)[0])
        lex = 2 * A / (P.mu0 * Ms)                     # exchange stiffness (A/m * m^2); 5-point symbol below
        kx = torch.fft.fftfreq(2 * nxn, device=device, dtype=torch.float64) * 2 * math.pi
        ky = torch.fft.fftfreq(2 * nyn, device=device, dtype=torch.float64) * 2 * math.pi
        KX, KY = torch.meshgrid(kx, ky, indexing="ij")
        h = self._dx
        sym = (4 / h[0] ** 2) * torch.sin(KX / 2) ** 2 + (4 / h[1] ** 2) * torch.sin(KY / 2) ** 2
        den = -(pbar + lex * sym)
        self._pc = (key, den)
        return den

    def apply_pc(self, r, den):
        """r (nxn, nyn) complex -> even-extended FFT solve."""
        nxn, nyn = r.shape
        e = torch.cat((r, r.flip(0)), 0)
        e = torch.cat((e, e.flip(1)), 1)
        y = torch.fft.ifft2(torch.fft.fft2(e) / den)
        return y[:nxn, :nyn]

    def _lin(self, op, rhs, th, rho, coef, p, tol):
        den = self._precond(tuple(rhs.shape), rhs.dtype, rhs.device, self.hb_norm)
        mv = lambda v: op(v.real[None].contiguous(), th, rho, coef, p)[0].to(v.dtype) + 1j * op(
            v.imag[None].contiguous(), th, rho, coef, p)[0]
        M = lambda v: self.apply_pc(v, den)
        x, info = gmres(mv, rhs.to(torch.complex128), M=M, tol=tol, restart=200, maxiter=2000)
        return x.real, info

    def solve(self, rho, th0=None):
        """Newton with backtracking on sum tau^2 (warm start: th0 or the previous solve); returns th (nxn, nyn) float64."""
        t0 = time.time()
        rho = rho.detach()
        coef = self.F.coeffs(rho)
        nxn, nyn = self.F.nx + 1, self.F.ny + 1
        if th0 is None:
            th0 = self.last if (self.last is not None and tuple(self.last.shape) == (nxn, nyn)) else None
        if th0 is not None:
            th = th0.detach().clone()
        elif self.h_map is None:
            th = torch.full((nxn, nyn), math.atan2(self.hb[1], self.hb[0]), dtype=rho.dtype, device=rho.device)
        else:                                                      # along the local applied field
            th = torch.atan2(self.hb[1] + self.h_map[1], self.hb[0] + self.h_map[0]).to(rho.dtype)
        hist, lin_its = [], 0
        tau = self.torque(th, rho, coef)
        res = float(tau.abs().max()) / self.hb_norm
        phi = float((tau ** 2).sum())                              # merit: ||tau||^2 (Newton is always a descent direction)
        hist.append(res)
        it = 0
        while res > self.tol and it < self.maxit:
            p = self.p_of(th, rho, coef)
            d, info = self._lin(self.K, -tau, th, rho, coef, p, min(1e-3, max(self.lin_tol, 0.1 * res)))
            lin_its += info.iters
            step = 1.0
            dmax = float(d.abs().max())
            if dmax > 0.5:                                         # cap the angular step (strongly non-linear start)
                step = 0.5 / dmax
            for _ in range(20):
                th_n = th + step * d
                tau_n = self.torque(th_n, rho, coef)
                phi_n = float((tau_n ** 2).sum())
                if phi_n < (1 - 1e-4 * step) * phi or step < 1e-4:
                    break
                step *= 0.5
            th, tau, phi = th_n, tau_n, phi_n
            res = float(tau.abs().max()) / self.hb_norm
            hist.append(res)
            it += 1
            if self.verbose:
                print(f"   [eq] newton {it}: max|tau|/|H_b| {res:.3e} (step {step:.3g}, lin it {info.iters})", flush=True)
        self.last = th.detach().clone()
        self.info = {"newton": it, "res": res, "hist": hist, "lin_iters": lin_its, "time_s": time.time() - t0}
        return th

    def solve_KT(self, g, th, rho, tol=1e-10):
        coef = self.F.coeffs(rho.detach())
        p = self.p_of(th, rho.detach(), coef)
        mu, info = self._lin(self.KT, g, th, rho.detach(), coef, p, tol)
        return mu, info


class EqSolve(torch.autograd.Function):
    """th = th(rho) (static equilibrium), differentiable by the implicit function theorem."""

    @staticmethod
    def forward(ctx, rho, eq: Equilibrium, opts):
        th = eq.solve(rho.detach())
        ctx.eq, ctx.opts = eq, opts
        ctx.save_for_backward(rho, th)
        st = opts.get("stats")
        if st is not None:
            st.update(eq_newton=eq.info["newton"], eq_res=eq.info["res"], eq_lin=eq.info["lin_iters"], eq_time=eq.info["time_s"])
        return th

    @staticmethod
    def backward(ctx, gth):
        rho, th = ctx.saved_tensors
        eq = ctx.eq
        t0 = time.time()
        mu, info = eq.solve_KT(gth.detach(), th, rho, tol=ctx.opts.get("eq_adj_tol", 1e-10))
        with torch.enable_grad():
            r_ = rho.detach().requires_grad_(True)
            tau = eq.torque(th.detach(), r_)
            (g,) = torch.autograd.grad((mu * tau).sum(), r_)
        st = ctx.opts.get("stats")
        if st is not None:
            st.update(eq_adj_iters=info.iters, eq_adj_resid=info.resid, eq_adj_time=time.time() - t0)
        return -g, None, None


# ============================================================================================ dynamic operator
class InplaneLLG:
    """Linearised LLG about an in-plane equilibrium th (nodal). Vectors (2, nxn, nyn) complex = (x1 along e1, x2 along z).
    Same interface as nmag.freq.PlanarLLG (matvec, rmatvec, drive_rhs, probe_tridiag, zeros, n)."""

    def __init__(self, field: InplaneField, eq: Equilibrium, alpha: torch.Tensor, omega: float, ghost_alpha: float = 0.0,
                 ghost_p: float = 8.0):
        """alpha: nodal Gilbert damping (pads included). ghost_alpha > 0 adds ghost_alpha * prod_cells (1 - rho)^ghost_p at every
        node (= ghost_alpha at nodes whose four cells are all void, 0 at any node touching full material, negligible above
        rho ~ 0.2 for p = 8, so soft-phase gray material is not made lossy): in-plane films are driven
        above f_H = gamma mu0 H_b, where the exchange-only ghost precession of void nodes PROPAGATES; damping it keeps the
        solve well conditioned and has O(rho_void) back-action on the material."""
        self.F, self.eq = field, eq
        self.shape = (field.nx + 1, field.ny + 1)
        self.alpha_base = alpha.to(torch.float64).reshape(self.shape)
        self.ghost_alpha = float(ghost_alpha)
        self.ghost_p = float(ghost_p)
        self.alpha = self.alpha_base
        self.g = GAMMA_PRIME / (1.0 + self.alpha ** 2)
        self.omega = float(omega)
        self.n = 2 * self.shape[0] * self.shape[1]
        self.device, self.rdtype, self.cdtype = self.alpha.device, torch.float64, torch.complex128
        self.n_matvec = self.n_rmatvec = 0

    def alpha_of(self, rho):
        if self.ghost_alpha == 0.0:
            return self.alpha_base
        q = torch.nn.functional.pad(((1.0 - rho) ** self.ghost_p)[None, None], (1, 1, 1, 1), value=1.0)[0, 0]
        return self.alpha_base + self.ghost_alpha * (q[:-1, :-1] * q[1:, :-1] * q[:-1, 1:] * q[1:, 1:])

    def set_state(self, rho, th):
        self.rho, self.th = rho.detach(), th.detach()
        self.coef = self.F.coeffs(self.rho)
        self.c, self.s = torch.cos(self.th), torch.sin(self.th)
        self.p = self.eq.p_of(self.th, self.rho, self.coef)
        self.alpha = self.alpha_of(self.rho)
        self.g = GAMMA_PRIME / (1.0 + self.alpha ** 2)

    # ---- tangent field operator (real batched (B, 2, nxn, nyn))
    def Ht(self, X, rho=None, coef=None, c=None, s=None):
        if rho is None:
            rho, coef, c, s = self.rho, self.coef, self.c, self.s
        x1, x2 = X[:, 0], X[:, 1]
        h = self.F.ip(torch.stack((-s * x1, c * x1), 1), rho, coef)
        return torch.stack((-s * h[:, 0] + c * h[:, 1], self.F.zz(x2, coef)), 1)

    def HtT(self, Z):
        c, s = self.c, self.s
        h = self.F.ipT(torch.stack((-s * Z[:, 0], c * Z[:, 0]), 1), self.rho, self.coef)
        return torch.stack((-s * h[:, 0] + c * h[:, 1], self.F.zzT(Z[:, 1], self.coef)), 1)

    def B_real(self, X, rho=None, coef=None, c=None, s=None, p=None, a=None):
        p = self.p if p is None else p
        a = self.alpha if a is None else a
        g = self.g if a is self.alpha else GAMMA_PRIME / (1.0 + a ** 2)
        q = self.Ht(X, rho, coef, c, s) - p * X
        Jq = torch.stack((-q[:, 1], q[:, 0]), 1)
        return -(g / self.omega) * (Jq - a * q)

    def BT_real(self, Y):
        w = (self.g / self.omega) * Y
        Jtw = torch.stack((w[:, 1], -w[:, 0]), 1)
        z = Jtw - self.alpha * w
        return -(self.HtT(z) - self.p * z)

    @staticmethod
    def _c2r(x):
        return torch.stack((x.real, x.imag))

    @staticmethod
    def _r2c(X):
        return torch.complex(X[0], X[1])

    def matvec(self, x):
        self.n_matvec += 1
        return 1j * x - self._r2c(self.B_real(self._c2r(x)))

    def rmatvec(self, y):
        self.n_rmatvec += 1
        return -1j * y - self._r2c(self.BT_real(self._c2r(y)))

    def drive_tangent(self, mask_cos, mask_sin, c=None, s=None):
        c = self.c if c is None else c
        s = self.s if s is None else s
        H = torch.complex(mask_cos.to(torch.float64), -mask_sin.to(torch.float64))      # (nxn, nyn, 3)
        return torch.stack((-s * H[..., 0] + c * H[..., 1], H[..., 2]), 0)

    def drive_rhs(self, mask_cos, mask_sin, c=None, s=None, a=None):
        """b_s = -(g/w)(J - a) Ht,  Ht = (H.e1, H.z)."""
        a = self.alpha if a is None else a
        g = self.g if a is self.alpha else GAMMA_PRIME / (1.0 + a ** 2)
        Ht = self.drive_tangent(mask_cos, mask_sin, c, s)
        JH = torch.stack((-Ht[1], Ht[0]), 0)
        return -(g / self.omega) * (JH - a * Ht)

    def residual(self, x, mask_cos, mask_sin, rho, th):
        """r = b(th) - A_s(rho, th) x with x frozen; differentiable in rho and th (static field recomputed)."""
        coef = self.F.coeffs(rho)
        c, s = torch.cos(th), torch.sin(th)
        p = self.eq.p_of(th, rho, coef)
        a = self.alpha_of(rho)
        BX = self._r2c(self.B_real(self._c2r(x.detach()), rho, coef, c, s, p, a))
        return self.drive_rhs(mask_cos, mask_sin, c, s, a) - (1j * x.detach() - BX)

    def zeros(self):
        return torch.zeros((2, *self.shape), dtype=self.cdtype, device=self.device)

    def full(self, x):
        """tangent solution -> Cartesian complex (nxn, nyn, 3) phasor."""
        return torch.stack((-self.s * x[0], self.c * x[0], x[1]), -1)

    def probe_tridiag(self, batch: int = 64, store_dtype=None, probe_dtype=torch.float32):
        """Block-tridiagonal-in-x probe of Bhat = E^T L E / w (period 3 in x, every (comp, y) column; far field folded
        into the band), as PlanarLLG.probe_tridiag. Returns real (Lb, Db, Ub), (nxn, s, s), s = 2 nyn."""
        nxn, nyn = self.shape
        s_ = 2 * nyn
        dev, dt = self.device, self.rdtype
        if store_dtype is None:
            store_dtype = dt if 3 * nxn * s_ * s_ * 8 < 3e9 else torch.float32
        Db = torch.zeros((nxn, s_, s_), dtype=store_dtype, device=dev)
        Lb = torch.zeros_like(Db); Ub = torch.zeros_like(Db)
        I = torch.arange(nxn, device=dev)
        pd = probe_dtype or dt
        coef = tuple(cc.to(pd) for cc in self.coef)
        rho_p, p_p, g_p, a_p = self.rho.to(pd), self.p.to(pd), self.g.to(pd), self.alpha.to(pd)
        c_p, s_p = self.c.to(pd), self.s.to(pd)

        def Bp(X):
            q = self.Ht(X, rho_p, coef, c_p, s_p) - p_p * X
            Jq = torch.stack((-q[:, 1], q[:, 0]), 1)
            return -(g_p / self.omega) * (Jq - a_p * q)
        for cx in range(3):
            src = cx + 3 * torch.round((I - cx).to(dt) / 3).long()
            ok = (src >= 0) & (src < nxn)
            d = I - src
            m0_ = ok & (d == 0); mL = ok & (d == 1); mU = ok & (d == -1)
            sel = (I % 3) == cx
            for c0 in range(0, s_, batch):
                cols = torch.arange(c0, min(c0 + batch, s_), device=dev)
                X = torch.zeros((cols.numel(), 2, nxn, nyn), dtype=pd, device=dev)
                X[torch.arange(cols.numel(), device=dev)[:, None], (cols // nyn)[:, None], I[sel][None, :],
                  (cols % nyn)[:, None]] = 1.0
                Y = Bp(X)
                yy = Y.permute(2, 1, 3, 0).reshape(nxn, s_, cols.numel()).to(store_dtype)
                Db[m0_, :, c0:c0 + cols.numel()] = yy[m0_]
                Lb[mL, :, c0:c0 + cols.numel()] = yy[mL]
                Ub[mU, :, c0:c0 + cols.numel()] = yy[mU]
                del X, Y, yy
        return Lb, Db, Ub


class IPSolve(torch.autograd.Function):
    """x = A_s(rho, th)^{-1} b(th), differentiable in rho and th (adjoint). op.set_state(rho, th) done beforehand;
    ``mv`` / ``P`` are the (possibly graph-captured) matvec/rmatvec and preconditioner of op."""

    @staticmethod
    def forward(ctx, rho, th, op: InplaneLLG, masks, mv, P, opts):
        tol = opts.get("tol", 1e-8); rs = opts["restart"]; mi = opts.get("maxiter", 5000)
        t0 = time.time()
        b = op.drive_rhs(*masks)
        x, info = gmres(mv.matvec, b, M=P, tol=tol, restart=rs, maxiter=mi, x0=opts.get("x0"), flexible=True,
                        zdtype=opts.get("zdtype"))
        st = opts.get("stats")
        if st is not None:
            st.update(fwd_iters=info.iters, fwd_resid=info.resid, fwd_time=time.time() - t0)
        ctx.op, ctx.masks, ctx.mv, ctx.P, ctx.opts = op, masks, mv, P, opts
        ctx.save_for_backward(rho, th, x)
        return x

    @staticmethod
    def backward(ctx, gx):
        rho, th, x = ctx.saved_tensors
        op, opts = ctx.op, ctx.opts
        tol = opts.get("adj_tol", opts.get("tol", 1e-8))
        t0 = time.time()
        lam, info = gmres(ctx.mv.rmatvec, gx.contiguous(), M=getattr(ctx.P, "H", None), tol=tol, restart=opts["restart"],
                          maxiter=opts.get("maxiter", 5000), flexible=True, zdtype=opts.get("zdtype"))
        t1 = time.time()
        with torch.enable_grad():
            r_ = rho.detach().requires_grad_(True)
            t_ = th.detach().requires_grad_(True)
            r = op.residual(x, *ctx.masks, r_, t_)
            sc = (lam.conj() * r).real.sum()
            g_r, g_t = torch.autograd.grad(sc, (r_, t_))
        st = opts.get("stats")
        if st is not None:
            st.update(adj_iters=info.iters, adj_resid=info.resid, adj_time=t1 - t0, vjp_time=time.time() - t1)
        if opts.get("release", False):
            ctx.op = ctx.P = ctx.mv = None
        return g_r, g_t, None, None, None, None, None
