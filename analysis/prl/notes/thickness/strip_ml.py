"""Thickness-resolved cross-section solver (2026-12-06): the strip solver of scripts/regime/strip.py with the thickness d cut
into NL layers (y cells x z layers), for the thickness-resolved model check.

Same model as strip.py (Fourier in x, cell-averaged Fourier kernels in y, free-edge exchange), plus:
  * exchange along z between layers (3-point Laplacian, free = unpinned surfaces);
  * demag between layers l, m (thickness t = d/NL, centre distance D = |z_l - z_m| >= t), q = (kx, ky), q = |q|:
        F = 2 sinh^2(q t/2) exp(-q D) / (q t),
        N_ab = F q_a q_b / q^2 (a, b in x, y),  N_zz = -F,  N_az = N_za = i s F q_a / q,  s = sign(z_l - z_m);
    within a layer the thin-layer tensor of strip.kernel_rows with thickness t.
  * static state: in-plane angle th(y, z) from Newton on the in-plane torque, as strip.py. The static out-of-plane field
    of the edge charges (antisymmetric in z, largest at the corners) is NOT relaxed: the static magnetization is kept in
    plane, as in the one-layer model. The check therefore isolates the dynamic thickness modes.
NL = 1 reproduces strip.Strip to round-off (checked in __main__). For mode shares the |m_z|^2 is summed over the layers.
"""
import math, os, sys
import numpy as np
import scipy.linalg as sla
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "scripts", "regime")))
from strip import Strip, YIG, MU0, _base, kernel_rows, toeplitz  # noqa: E402


def mutual_rows(kx, t, D, dy, M, nal=15):
    KY, KY2, s2, _ = _base(dy, M, nal)
    q = np.sqrt(kx * kx + KY2)
    with np.errstate(divide="ignore", invalid="ignore"):
        qt = q * t
        F = np.where(qt > 1e-9, 2 * np.sinh(qt / 2) ** 2 * np.exp(-q * D) / np.where(qt > 1e-9, qt, 1.0), 0.0)
        Fq2 = np.where(q > 0, F / (q * q), 0.0)
        Fq = np.where(q > 0, F / q, 0.0)
    G = {"xx": kx * kx * (Fq2 * s2).sum(1), "xy": kx * (Fq2 * KY * s2).sum(1), "yy": (Fq2 * KY2 * s2).sum(1),
         "zz": -(F * s2).sum(1), "xz": 1j * kx * (Fq * s2).sum(1), "yz": 1j * (Fq * KY * s2).sum(1)}
    return {a: np.fft.ifft(g) for a, g in G.items()}


class StripML(Strip):
    def __init__(self, mat, w, d, B, psi_deg=0.0, dy=10e-9, NL=4):
        self.NL = NL
        super().__init__(mat, w, d, B, psi_deg, dy)

    # ------------------------------------------------------------------ geometry and kernels
    def __post_init__(self):
        self.Ny = max(2, int(round(self.w / self.dy)))
        self.t = self.d / self.NL
        self.N = self.Ny * self.NL
        if not self.M:
            self.M = max(2048, 1 << int(math.ceil(math.log2(32 * self.Ny))))
        self.Hb = self.B / MU0
        self.aex = 2 * self.mat.A / (MU0 * self.mat.Ms)
        Ny, NL = self.Ny, self.NL
        Ly = np.diag(-2.0 * np.ones(Ny)) + np.diag(np.ones(Ny - 1), 1) + np.diag(np.ones(Ny - 1), -1)
        Ly[0, 0] = Ly[-1, -1] = -1.0
        Lz = np.diag(-2.0 * np.ones(NL)) + np.diag(np.ones(NL - 1), 1) + np.diag(np.ones(NL - 1), -1)
        if NL > 1:
            Lz[0, 0] = Lz[-1, -1] = -1.0
        else:
            Lz[:] = 0.0
        self.Ly = np.kron(np.eye(NL), Ly / self.dy ** 2) + np.kron(Lz / self.t ** 2, np.eye(Ny))
        N0 = self.Nfull(0.0)
        self.N0yy = N0["yy"].real
        self.equilibrium()

    def Nfull(self, kx):
        """full (NL Ny) x (NL Ny) kernel blocks for signed kx: xx, xy, yy, zz, xz, yz (complex)."""
        Ny, NL, t = self.Ny, self.NL, self.t
        out = {a: np.zeros((NL * Ny, NL * Ny), complex) for a in ("xx", "xy", "yy", "zz", "xz", "yz")}
        r = kernel_rows(abs(kx), t, self.dy, self.M)
        sg = 1.0 if kx >= 0 else -1.0
        self_b = {"xx": toeplitz(r["xx"], Ny).real, "xy": sg * toeplitz(r["xy"], Ny), "yy": toeplitz(r["yy"], Ny).real,
                  "zz": toeplitz(r["zz"], Ny).real}
        mut = {}
        for dl in range(1, NL):
            rr = mutual_rows(kx, t, dl * t, self.dy, self.M)
            mut[dl] = {a: toeplitz(v, Ny) for a, v in rr.items()}
        for l in range(NL):
            for m in range(NL):
                sl = (slice(l * Ny, (l + 1) * Ny), slice(m * Ny, (m + 1) * Ny))
                if l == m:
                    for a, v in self_b.items():
                        out[a][sl] = v
                else:
                    s = 1.0 if l > m else -1.0           # layer index grows with z
                    b = mut[abs(l - m)]
                    for a in ("xx", "xy", "yy", "zz"):
                        out[a][sl] = b[a]
                    out["xz"][sl] = s * b["xz"]
                    out["yz"][sl] = s * b["yz"]
        return out

    # ------------------------------------------------------------------ statics (in-plane, per cell)
    def equilibrium(self):
        S1 = Strip(self.mat, self.w, self.d, self.B, self.psi_deg, self.dy)         # one-layer start
        th0 = np.tile(S1.th, self.NL)
        th, res, it, hmin, p = self._newton(th0)
        self.th, self.p = th, p
        self.info.update(eq_res=res, eq_it=it, stable=hmin > -1e-9 * self.Hb, hess_min_over_Hb=hmin / self.Hb)
        self.c, self.s = np.cos(th), np.sin(th)
        return th

    # ------------------------------------------------------------------ dynamics
    def K(self, kx):
        N, a, Ms = self.N, self.aex, self.mat.Ms
        Nf = self.Nfull(kx)
        Lk = -self.Ly + kx * kx * np.eye(N)
        c, s = self.c, self.s
        e1e1 = s[:, None] * s[None, :] + c[:, None] * c[None, :]
        Nxy, Nyx = Nf["xy"], Nf["xy"].conj().T
        Nip = (s[:, None] * s[None, :]) * Nf["xx"] - (s[:, None] * c[None, :]) * Nxy - (c[:, None] * s[None, :]) * Nyx \
            + (c[:, None] * c[None, :]) * Nf["yy"]
        Kuu = np.diag(self.p) + a * Lk * e1e1 + Ms * Nip
        Kvv = np.diag(self.p) + a * Lk + Ms * Nf["zz"]
        Kuv = Ms * (-s[:, None] * Nf["xz"] + c[:, None] * Nf["yz"])
        return np.block([[Kuu, Kuv], [Kuv.conj().T, Kvv]]).astype(complex)

    def mz_power(self, x):
        """|m_z|^2 per y cell summed over the layers, and the layer-resolved |m_z| (NL, Ny)."""
        mz = x[self.N:].reshape(self.NL, self.Ny)
        return (np.abs(mz) ** 2).sum(0), np.abs(mz)


def roots_at(S, f0, kmax=70e6, nk=141, nmodes=10):
    """all k >= 0 with f_n(k) = f0 (bisection), per band n: (k /um, n, x)."""
    ks = np.linspace(1e4, kmax, nk)
    F = np.array([S.modes(k, nmodes, vectors=False)[0] for k in ks])
    out = []
    for n in range(nmodes):
        g = F[:, n] - f0
        for i in np.nonzero(np.sign(g[:-1]) != np.sign(g[1:]))[0]:
            lo, hi = ks[i], ks[i + 1]
            glo = g[i]
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                gm = S.modes(mid, n + 1, vectors=False)[0][n] - f0
                if np.sign(gm) == np.sign(glo):
                    lo, glo = mid, gm
                else:
                    hi = mid
                if hi - lo < 1e3:
                    break
            k = 0.5 * (lo + hi)
            f, X = S.modes(k, n + 1)
            out.append((k / 1e6, n, X[:, n]))
    return out


if __name__ == "__main__":
    # NL = 1 must reproduce the one-layer strip
    for psi in (0.0, 45.0, 90.0):
        A = Strip(YIG, 350e-9, 100e-9, 0.11, psi, dy=10e-9)
        Bm = StripML(YIG, 350e-9, 100e-9, 0.11, psi, dy=10e-9, NL=1)
        fa = A.modes(20e6, 6, vectors=False)[0]
        fb = Bm.modes(20e6, 6, vectors=False)[0]
        print("NL=1 vs strip, psi", psi, "max |df| MHz", float(np.abs(fa - fb).max() * 1e3))
