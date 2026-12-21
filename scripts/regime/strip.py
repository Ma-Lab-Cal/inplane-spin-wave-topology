"""Mode solver: guided spin waves of an infinitely long, straight, in-plane magnetised strip (single layer,
magnetisation uniform through the thickness d = the model of the in-plane FDFD nmag/freq_ip.py and the Kalinikos-Slavin
lowest thickness mode), at any bias angle psi between the field and the strip axis.

Cross-section solver ("1D FD in y, Fourier in x"): m(x, y, t) = m(y) exp(i (kx x - w t)), the strip [0, w] in y is cut into
N cells of size dy, x is continuous. Ingredients:
  * demag: thickness-averaged thin-layer tensor in Fourier space, k = (kx, ky), P = 1 - (1 - exp(-k d)) / (k d):
        N_xx = P kx^2/k^2,  N_xy = P kx ky/k^2,  N_yy = P ky^2/k^2,  N_zz = 1 - P,  N_xz = N_yz = 0,
    cell-averaged in y (form factor dy sinc^2(ky dy/2)), sampled on a periodic box of M dy with the ky aliases summed
    explicitly (the large-k asymptote removed analytically) -> cell-cell kernels N_ab(kx; i - j);
  * exchange: 3-point Laplacian in y with free (Neumann) edges, -kx^2 along x;
  * static equilibrium m0 = (cos th(y), sin th(y), 0): Newton on the torque e1 . H_eff = 0 with the kx = 0 kernel
    (an infinite strip has no demag along its axis), stability = smallest eigenvalue of the energy Hessian;
  * linear dynamics in the tangent basis e1 = (-sin th, cos th, 0), e2 = z:  K x = w (i/g') J x, J = [[0,-1],[1,0]],
    K = diag(p) + E^T [a_ex (-L_y + kx^2) + Ms N(kx)] E,  p = m0 . H_eff,  a_ex = 2A/(mu0 Ms),  g' = gamma mu0;
    solved as the Hermitian-definite pencil eigh(iJ/g', K) -> 1/w;
  * Gilbert damping to first order: Gamma = alpha w <x|x> / <x|iJ|x> (= alpha w for circular precession);
  * group velocity by Hellmann-Feynman with a central-difference dK/dkx; launched power of a mode from a line source s:
    |x^H s|^2 / |x^H dK/dkx x| (residue of the driven problem; normalisation-free).
Units SI inside; helpers return GHz and rad/um.
"""
from __future__ import annotations

import _env  # noqa: F401  (must precede numpy)

import math
import os
from dataclasses import dataclass, field

os.environ.setdefault("OMP_NUM_THREADS", "1")       # small dense matrices: one thread is fastest (shared box)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import scipy.linalg as sla

MU0 = 4e-7 * math.pi
GP_FDFD = 221276.14725379366            # gamma' = gamma mu0 (m/(A s)) as nmag.freq.GAMMA_PRIME (g = 2.0023)


@dataclass(frozen=True)
class Material:
    name: str
    Ms: float          # A/m
    A: float           # J/m
    alpha: float
    gp: float = GP_FDFD  # gamma mu0, m/(A s)

    @property
    def fM(self):      # GHz
        return self.gp * self.Ms / (2 * math.pi) / 1e9

    @property
    def lex(self):     # exchange length sqrt(2A/(mu0 Ms^2)), m
        return math.sqrt(2 * self.A / (MU0 * self.Ms ** 2))

    def fH(self, B):   # GHz for a field B (T) = mu0 H
        return self.gp * (B / MU0) / (2 * math.pi) / 1e9


YIG = Material("YIG", 140e3, 3.5e-12, 2e-4)


# ------------------------------------------------------------------------------------------------ demag kernels
_KCACHE: dict = {}


_BASE: dict = {}


def _base(dy, M, nal):
    key = (float(dy), M, nal)
    if key not in _BASE:
        j = np.fft.fftfreq(M, d=dy) * 2 * np.pi                      # ky (rad/m), first zone
        n = np.arange(-nal, nal + 1)
        KY = j[:, None] + 2 * np.pi * n[None, :] / dy
        s2 = np.sinc(KY * dy / (2 * np.pi)) ** 2                     # sinc^2(ky dy / 2), sums to 1 over all aliases
        _BASE[key] = (KY, KY * KY, s2, 1.0 - s2.sum(1))
    return _BASE[key]


def kernel_rows(kx, d, dy, M=2048, nal=15):
    """cell-averaged kernel rows r_ab[m] (m = 0..M-1, offset i - j = m mod M) for ab = xx, xy, yy, zz (complex)."""
    key = (round(float(kx), 3), float(d), float(dy), M, nal)
    if key in _KCACHE:
        return _KCACHE[key]
    KY, KY2, s2, rest = _base(dy, M, nal)
    k2 = kx * kx + KY2
    k = np.sqrt(k2)
    kd = k * d
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(kd > 1e-6, 1.0 - (1.0 - np.exp(-kd)) / kd, kd / 2.0)
        Pk = np.where(k2 > 0, P / k2, 0.0)
    G = {}
    Ps2 = Pk * s2
    G["xx"] = kx * kx * Ps2.sum(1)
    G["xy"] = kx * (Ps2 * KY).sum(1)
    G["yy"] = 1.0 + ((Pk * KY2 - 1.0) * s2).sum(1)                  # = sum over all aliases (asymptote 1 exact)
    G["zz"] = ((1.0 - P) * s2).sum(1)
    rows = {a: np.fft.ifft(g) for a, g in G.items()}          # N[i, j] = row[(i - j) mod M]
    _KCACHE[key] = rows
    if len(_KCACHE) > 4000:
        _KCACHE.clear()
    return rows


def toeplitz(row, N):
    M = len(row)
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % M
    return row[idx]


# ------------------------------------------------------------------------------------------------ strip
@dataclass
class Strip:
    mat: Material
    w: float                     # width (m)
    d: float                     # thickness (m)
    B: float                     # applied field mu0 H (T)
    psi_deg: float = 0.0         # field angle to the strip axis (deg)
    dy: float = 10e-9
    M: int = 0                   # periodic box in cells (0: max(2048, 2^ceil(log2(32 N))))
    th0: str = "auto"            # equilibrium start: 'bias', 'axis' or 'auto' (both, keep the lower energy)
    x_disc: float = 0.0          # >0: use the discrete x-Laplacian of a grid dx = x_disc (FDFD mimic), 0: continuum
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.N = max(2, int(round(self.w / self.dy)))
        if not self.M:
            self.M = max(2048, 1 << int(math.ceil(math.log2(32 * self.N))))
        self.y = (np.arange(self.N) + 0.5) * self.dy
        self.Hb = self.B / MU0
        self.aex = 2 * self.mat.A / (MU0 * self.mat.Ms)
        N = self.N
        L = np.diag(-2.0 * np.ones(N)) + np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1)
        L[0, 0] = L[-1, -1] = -1.0
        self.Ly = L / self.dy ** 2
        r0 = kernel_rows(0.0, self.d, self.dy, self.M)
        self.N0yy = toeplitz(r0["yy"], N).real
        self.N0zz = toeplitz(r0["zz"], N).real
        self.equilibrium()

    # ---- statics
    def _H(self, th):
        c, s = np.cos(th), np.sin(th)
        a, Ms = self.aex, self.mat.Ms
        psi = math.radians(self.psi_deg)
        Hx = self.Hb * math.cos(psi) + a * (self.Ly @ c)
        Hy = self.Hb * math.sin(psi) + a * (self.Ly @ s) - Ms * (self.N0yy @ s)
        return Hx, Hy

    def energy(self, th):
        c, s = np.cos(th), np.sin(th)
        Hx, Hy = self._H(th)
        psi = math.radians(self.psi_deg)
        hbx, hby = self.Hb * math.cos(psi), self.Hb * math.sin(psi)
        # E / (mu0 Ms dy) = -sum(Hb.m) - 1/2 sum(m.(H - Hb))
        return float(-(hbx * c + hby * s).sum() - 0.5 * (c * (Hx - hbx) + s * (Hy - hby)).sum())

    def _newton(self, th):
        a, Ms = self.aex, self.mat.Ms
        for it in range(200):
            c, s = np.cos(th), np.sin(th)
            Hx, Hy = self._H(th)
            tau = -s * Hx + c * Hy
            p = c * Hx + s * Hy
            # J = d tau / d th = E1^T C E1 - diag(p), C = a Ly (x and y) - Ms N0yy (y)
            C11 = a * self.Ly
            Jm = (s[:, None] * s[None, :]) * C11 + (c[:, None] * c[None, :]) * (C11 - Ms * self.N0yy) - np.diag(p)
            res = float(np.abs(tau).max() / self.Hb) if self.Hb > 0 else float(np.abs(tau).max())
            if res < 1e-12:
                break
            dth = np.linalg.solve(Jm, -tau)
            step = 1.0
            mx = np.abs(dth).max()
            if mx > 0.3:
                step = 0.3 / mx
            th = th + step * dth
        hess_min = float(np.linalg.eigvalsh(-0.5 * (Jm + Jm.T)).min())
        return th, res, it, hess_min, p

    def equilibrium(self):
        psi = math.radians(self.psi_deg)
        starts = {"bias": np.full(self.N, psi), "axis": np.zeros(self.N) + 1e-3 * np.sign(psi + 1e-12)}
        cand = []
        for nm_, t0 in starts.items():
            if self.th0 != "auto" and nm_ != self.th0:
                continue
            th, res, it, hmin, p = self._newton(t0.copy())
            cand.append((self.energy(th), nm_, th, res, it, hmin, p))
        ok = [c for c in cand if c[3] < 1e-8 and c[5] > -1e-9 * self.Hb]
        best = min(ok if ok else cand, key=lambda c: c[0])
        E, nm_, th, res, it, hmin, p = best
        self.th, self.p = th, p
        self.info.update(eq_start=nm_, eq_res=res, eq_it=it, hess_min_over_Hb=hmin / max(self.Hb, 1.0), stable=hmin > -1e-9 * self.Hb,
                         n_candidates=len(cand))
        self.c, self.s = np.cos(th), np.sin(th)
        return th

    def Hint_mT(self):
        return self.p * MU0 * 1e3

    # ---- dynamics
    def K(self, kx):
        N, a, Ms = self.N, self.aex, self.mat.Ms
        r = kernel_rows(abs(kx), self.d, self.dy, self.M)
        sg = 1.0 if kx >= 0 else -1.0
        Nxx = toeplitz(r["xx"], N).real
        Nxy = sg * toeplitz(r["xy"], N)                           # odd in kx and in ky -> imaginary Hermitian
        Nyy = toeplitz(r["yy"], N).real
        Nzz = toeplitz(r["zz"], N).real
        kx2 = kx * kx if self.x_disc <= 0 else (2 / self.x_disc * math.sin(kx * self.x_disc / 2)) ** 2
        Lk = -self.Ly + kx2 * np.eye(N)
        c, s = self.c, self.s
        e1e1 = s[:, None] * s[None, :] + c[:, None] * c[None, :]                 # cos(th_i - th_j)
        Nip = (s[:, None] * s[None, :]) * Nxx - (s[:, None] * c[None, :]) * Nxy - (c[:, None] * s[None, :]) * Nxy \
            + (c[:, None] * c[None, :]) * Nyy
        Kuu = np.diag(self.p) + a * Lk * e1e1 + Ms * Nip
        Kvv = np.diag(self.p) + a * Lk + Ms * Nzz
        Z = np.zeros((N, N))
        return np.block([[Kuu, Z], [Z, Kvv]]).astype(complex)

    def Bmat(self):
        N = self.N
        I = np.eye(N)
        J = np.block([[np.zeros((N, N)), -I], [I, np.zeros((N, N))]])
        return 1j * J / self.mat.gp

    def modes(self, kx, nmodes=None, vectors=True):
        """positive-frequency modes at kx: f (GHz, ascending), x (2N, n) normalised x^H K x = 1."""
        Kk = self.K(kx)
        Bm = self.Bmat()
        mu, X = sla.eigh(Bm, Kk)                       # Bm x = mu K x, mu = 1/w
        pos = mu > 0
        w = 1.0 / mu[pos]
        X = X[:, pos]
        o = np.argsort(w)
        w, X = w[o], X[:, o]
        if nmodes:
            w, X = w[:nmodes], X[:, :nmodes]
        return w / (2 * math.pi) / 1e9, (X if vectors else None)

    def mode_props(self, kx, f, x, h=2e4):
        """group velocity (m/s), damping rate Gamma (1/s), launched power (sym. line source), centre weight, z-profile sign."""
        dK = (self.K(kx + h) - self.K(kx - h)) / (2 * h)
        Bm = self.Bmat()
        w = 2 * math.pi * f * 1e9
        N = self.N
        out = []
        u_src = np.sin(math.pi * (np.arange(N) + 0.5) / N)
        s_vec = np.concatenate([u_src, 1j * u_src])            # rotating drive e1 cos wt + z sin wt = Re[(e1 + i z) e^{-iwt}] (the FDFD line source)
        for j in range(x.shape[1]):
            v = x[:, j]
            num = np.real(np.vdot(v, dK @ v))
            den = np.real(np.vdot(v, Bm @ v))                  # = 1/w for x^H K x = 1
            vg = num / den
            act = np.real(np.vdot(v, (Bm * self.mat.gp) @ v))  # <x|iJ|x>
            Gam = self.mat.alpha * w[j] * np.real(np.vdot(v, v)) / act if np.ndim(w) else self.mat.alpha * w * np.real(np.vdot(v, v)) / act
            P = abs(np.vdot(v, s_vec)) ** 2 / max(abs(num), 1e-300)
            mz = v[N:]
            az = np.abs(mz)
            cw = float(az[N // 2] / max(az.max(), 1e-300)) if N % 2 else float(0.5 * (az[N // 2 - 1] + az[N // 2]) / max(az.max(), 1e-300))
            ph = mz * np.exp(-1j * np.angle(mz[np.argmax(az)]))
            re = np.real(ph)
            sym = float(np.real(np.vdot(mz, mz[::-1])) / max(np.real(np.vdot(mz, mz)), 1e-300))   # +1 even, -1 odd
            out.append(dict(vg=vg, Gamma=Gam, launch=P, centre=cw, sym=sym,
                            nodes=int(np.sum(np.abs(np.diff(np.sign(re[np.abs(re) > 0.05 * az.max()]))) > 0))))
        return out

    def bands(self, kxs, nmodes=6):
        F = np.full((len(kxs), nmodes), np.nan)
        for i, kx in enumerate(kxs):
            f, _ = self.modes(kx, nmodes, vectors=False)
            F[i, :len(f)] = f
        return F


def strip_props_at(S: Strip, kx, nmodes=6):
    f, X = S.modes(kx, nmodes)
    w = 2 * math.pi * f * 1e9
    props = []
    dK = (S.K(kx + 2e4) - S.K(kx - 2e4)) / 4e4
    Bm = S.Bmat()
    N = S.N
    u_src = np.sin(math.pi * (np.arange(N) + 0.5) / N)
    s_vec = np.concatenate([u_src, 1j * u_src])
    for j in range(len(f)):
        v = X[:, j]
        num = np.real(np.vdot(v, dK @ v))
        den = np.real(np.vdot(v, Bm @ v))
        act = den * S.mat.gp
        vg = num / den
        Gam = S.mat.alpha * w[j] * np.real(np.vdot(v, v)) / act
        mz = v[N:]
        az = np.abs(mz)
        cw = float(az[(N - 1) // 2: N // 2 + 1].mean() / max(az.max(), 1e-300))
        sym = float(np.real(np.vdot(mz[::-1], mz)) / max(np.real(np.vdot(mz, mz)), 1e-300))
        props.append(dict(f=float(f[j]), vg=float(vg), Gamma=float(Gam), launch=float(abs(np.vdot(v, s_vec)) ** 2 / max(abs(num), 1e-300)),
                          centre=cw, sym=sym))
    return props


if __name__ == "__main__":
    import time
    t0 = time.time()
    S = Strip(YIG, 350e-9, 100e-9, 0.15, 0.0, dy=10e-9)
    print("eq", S.info, "Hint centre/edge", S.Hint_mT()[S.N // 2], S.Hint_mT()[0], f"{time.time()-t0:.2f}s")
    kxs = np.linspace(0, 40e6, 81)
    F = S.bands(kxs, 3)
    i = int(np.argmin(F[:, 0]))
    print("n=1 band: f(0) %.4f GHz, min %.4f GHz at %.2f /um" % (F[0, 0], F[i, 0], kxs[i] / 1e6), f"{time.time()-t0:.2f}s")


# ------------------------------------------------------------------------------------------------ waves at a frequency
def band_scan(S: Strip, kmax=45e6, nk=181, nmodes=8):
    kx = np.linspace(0.0, kmax, nk)
    return kx, S.bands(kx, nmodes)


def waves_at(S: Strip, f, kx=None, F=None, nmodes=8, kmax=45e6, nk=181):
    """every propagating guided wave at frequency f (GHz): roots of the sorted bands f_n(kx) = f on kx >= 0, refined by
    bisection; per wave: k_signed (rad/um, sign such that energy flows to +x), band index, band minimum location k_m,
    side ('dip' = inside the band minimum, 'ex' = outside it, 'fw' = band rising from kx = 0), vg (m/s), Gamma (1/s),
    L_att (power 1/e length, um), launch (sym. line source power, arbitrary), centre weight, symmetry of |mz|."""
    from scipy.optimize import brentq
    if kx is None:
        kx, F = band_scan(S, kmax, nk, nmodes)
    out = []
    for n in range(F.shape[1]):
        fn = F[:, n]
        if np.all(np.isnan(fn)):
            continue
        im = int(np.nanargmin(fn))
        km = kx[im]
        g = fn - f
        idx = np.nonzero(np.sign(g[:-1]) * np.sign(g[1:]) < 0)[0]
        for i in idx:
            def h(k):
                return S.modes(k, n + 1, vectors=False)[0][n] - f
            try:
                kr = brentq(h, kx[i], kx[i + 1], xtol=1e2)
            except ValueError:
                continue
            fr, X = S.modes(kr, n + 1)
            pr = strip_props_at_vec(S, kr, fr[n], X[:, n])
            side = "fw" if im == 0 else ("dip" if kr < km else "ex")
            ks = kr if pr["vg"] > 0 else -kr
            out.append(dict(k=ks / 1e6, band=n, k_min_band=km / 1e6, side=side, **pr,
                            L_att_um=abs(pr["vg"]) / (2 * pr["Gamma"]) * 1e6))
    tot = sum(w["launch"] for w in out) or 1.0
    for w in out:
        w["share"] = w["launch"] / tot
    return out


def strip_props_at_vec(S: Strip, kx, f, v, h=2e4):
    N = S.N
    dK = (S.K(kx + h) - S.K(kx - h)) / (2 * h)
    Bm = S.Bmat()
    w = 2 * math.pi * f * 1e9
    num = np.real(np.vdot(v, dK @ v))
    den = np.real(np.vdot(v, Bm @ v))
    vg = num / den
    act = den * S.mat.gp
    Gam = S.mat.alpha * w * np.real(np.vdot(v, v)) / act
    u_src = np.sin(math.pi * (np.arange(N) + 0.5) / N)
    s_vec = np.concatenate([u_src, 1j * u_src])
    mz = v[N:]
    az = np.abs(mz)
    cw = float(az[(N - 1) // 2: N // 2 + 1].mean() / max(az.max(), 1e-300))
    sym = float(abs(np.vdot(np.abs(mz[::-1]), np.abs(mz))) / max(np.real(np.vdot(mz, mz)), 1e-300))
    ph = mz * np.exp(-1j * np.angle(mz[np.argmax(az)]))
    re = np.real(ph)
    big = np.abs(re) > 0.1 * az.max()
    nodes = int(np.sum(np.diff(np.sign(re[big])) != 0))
    return dict(f=float(f), vg=float(vg), Gamma=float(Gam), launch=float(abs(np.vdot(v, s_vec)) ** 2 / max(abs(num), 1e-300)),
                centre=cw, sym=sym, nodes=nodes, ellip=float(np.real(np.vdot(v, v)) / act))
