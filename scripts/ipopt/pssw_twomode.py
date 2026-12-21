"""PSSW caveat check for the paper's Fig. 1 (2026-10-30): dipole-exchange spin waves of a 100 nm YIG film with the lowest
N thickness modes (unpinned surface spins) coupled by the full dipolar matrix, i.e. Kalinikos-Slavin without the diagonal
approximation. In-plane M along X, k = k (cos phi, sin phi):
    -i w mY_n = -w_n mZ_n + w_M hZ_n,    -i w mZ_n = w_n mY_n - w_M hY_n,    w_n = w_H + w_M l (k^2 + (n pi/d)^2)
    hY = sin(phi) (-P sin(phi) mY - i Q mZ),   hZ = -i Q sin(phi) mY + (P - 1) mZ
with P_nn' = <n|(k/2) e^{-k|z-z'|}|n'> (same parity only) and Q_nn' = <n|(k/2) sgn(z-z') e^{-k|z-z'|}|n'> (opposite parity
only; Q_01 is the 'off-diagonal F01' coupling of the uniform mode to the first PSSW). N = 1 is the single-mode KS formula used
everywhere else (film_dispersion.py, transition_plots.film_omega). Matrix elements: cell-exact kernel on NZ midpoints.
Forward volume (M along z): the dynamic m is in plane, so Q never enters (it would drive h_z along M) and P couples only
equal parities: n = 0 and n = 1 are exactly decoupled (z-mirror symmetry of a z-uniform structure), PSSW_1 has no effect.
Outputs (JSON): per field FMR, first PSSW at k = 0, f_convex (waist of the lowest branch turns convex) for N = 1, 2, 4, the
smallest gap between the two lowest branches, the lowest-branch shift at the 150 mT waist; the 150 mT contours of the two
lowest branches at a few frequencies (N = 1 and N = 4); FV / in-plane PSSW_1(B) lines for the regime maps.
Usage: python pssw_twomode.py <out.json>"""
import json, math, sys
import numpy as np

MU0 = 4e-7 * math.pi
GAMMA = 221276.14725379366 / MU0          # rad/(s T) (nmag.freq.GAMMA_PRIME / mu0), as film_dispersion.py
MS, A_EX, D = 140e3, 3.5e-12, 100e-9
LAM = 2 * A_EX / (MU0 * MS ** 2)
FM = GAMMA * MU0 * MS / (2 * math.pi) / 1e9          # GHz
NZ = 400


def thickness_modes(N):
    z = (np.arange(NZ) + 0.5) / NZ * D - D / 2
    ph = [np.full(NZ, 1 / math.sqrt(D))] + [math.sqrt(2 / D) * np.cos(n * math.pi * (z / D + 0.5)) for n in range(1, N)]
    return z, np.array(ph)


def PQ_table(N, ks):
    """P, Q (len(ks), N, N) on the cell-exact kernel"""
    z, ph = thickness_modes(N)
    dz = D / NZ
    s = np.abs(np.arange(NZ)[:, None] - np.arange(NZ)[None, :]) * dz
    sg = np.sign(np.arange(NZ)[:, None] - np.arange(NZ)[None, :])
    P = np.zeros((len(ks), N, N)); Q = np.zeros((len(ks), N, N))
    for i, k in enumerate(ks):
        x = k * dz / 2
        if x < 1e-9:
            continue
        sh = (math.sinh(x) / x) ** 2
        Kp = np.exp(-k * s) * sh
        np.fill_diagonal(Kp, 2 / (k * dz) - 2 * (1 - math.exp(-k * dz)) / (k * dz) ** 2)
        Kq = sg * np.exp(-k * s) * sh
        Kp *= (k / 2) * dz * dz; Kq *= (k / 2) * dz * dz
        P[i] = ph @ Kp @ ph.T
        Q[i] = ph @ Kq @ ph.T
    return P, Q


class Film:
    def __init__(self, N, kmax=200e6, nk=4001):
        self.N = N
        self.ks = np.linspace(0, kmax, nk)
        self.P, self.Q = PQ_table(N, self.ks)

    def omegas(self, k, phi, B):
        """all positive eigenfrequencies (GHz, ascending) for arrays k (1/m), phi (rad) of equal shape -> (..., N)"""
        k = np.asarray(k, float); phi = np.asarray(phi, float)
        sh = k.shape
        k = k.ravel(); phi = np.broadcast_to(phi, sh).ravel()
        N = self.N
        P = np.stack([np.stack([np.interp(k, self.ks, self.P[:, a, b]) for b in range(N)], -1) for a in range(N)], -2)
        Q = np.stack([np.stack([np.interp(k, self.ks, self.Q[:, a, b]) for b in range(N)], -1) for a in range(N)], -2)
        fH = GAMMA * B / (2 * math.pi) / 1e9
        wn = np.stack([fH + FM * LAM * (k ** 2 + (n * math.pi / D) ** 2) for n in range(N)], -1)       # GHz
        s = np.sin(phi)[:, None, None]
        I = np.eye(N)[None]
        M = np.zeros((len(k), 2 * N, 2 * N), complex)
        M[:, :N, :N] = -1j * FM * s * Q
        M[:, :N, N:] = -wn[:, :, None] * I + FM * (P - I)
        M[:, N:, :N] = wn[:, :, None] * I + FM * s ** 2 * P
        M[:, N:, N:] = 1j * FM * s * Q
        w = np.real(1j * np.linalg.eigvals(M))
        w = np.sort(w, -1)[:, N:]
        return w.reshape(*sh, N)

    def f0(self, kx, ky, B, branch=0):
        k = np.hypot(kx, ky)
        return self.omegas(np.maximum(k, 1e3), np.arctan2(np.abs(ky), np.abs(kx)), B)[..., branch]


def ks_single(kx, ky, B):
    """the single-mode KS formula (transition_plots.film_omega), GHz"""
    fH = GAMMA * B / (2 * math.pi) / 1e9
    k = np.hypot(kx, ky) + 1e-3
    c2 = kx ** 2 / k ** 2
    P = 1 - (1 - np.exp(-k * D)) / (k * D)
    w0 = fH + FM * LAM * k ** 2
    F = 1 - P * c2 + FM * P * (1 - P) * (1 - c2) / w0
    return np.sqrt(w0 * (w0 + FM * F))


def f_convex(fn, B, f_lo, f_hi):
    """lowest frequency above f_lo at which the contour of fn turns convex across M (second difference along k_x at the
    k_y-axis crossing > 0), by bisection (as transition_report.film_regimes)"""
    def convex(ft):
        lo, hi = 0.0, 300e6
        for _ in range(60):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if fn(np.array(0.0), np.array(m), B) < ft else (lo, m)
        ky, h = 0.5 * (lo + hi), 2e3
        return float(fn(np.array(h), np.array(ky), B) - 2 * fn(np.array(0.0), np.array(ky), B) + fn(np.array(-h), np.array(ky), B)) > 0
    lo, hi = f_lo, f_hi
    for _ in range(40):
        m = 0.5 * (lo + hi)
        lo, hi = (lo, m) if convex(m) else (m, hi)
    return 0.5 * (lo + hi)


def contours(fn, B, f, kmax=60.0, n=401):
    import contourpy
    ks = np.linspace(-kmax, kmax, n) * 1e6
    KX, KY = np.meshgrid(ks, ks, indexing="ij")
    Z = fn(KX, KY, B)
    return [(p / 1e6).round(3).tolist() for p in contourpy.contour_generator(KX, KY, Z).lines(f)]


def main(out):
    res = {"model": __doc__.split("\n")[0], "Ms": MS, "A": A_EX, "d": D, "NZ": NZ}
    # sanity: N = 1 reproduces the KS closed form
    F1, F2, F4 = Film(1), Film(2), Film(4)
    kk = np.linspace(1e5, 60e6, 50)
    err = max(float(np.abs(F1.f0(kk * np.cos(a), kk * np.sin(a), 0.15) - ks_single(kk * np.cos(a), kk * np.sin(a), 0.15)).max())
              for a in np.radians([0, 30, 60, 90]))
    res["check_N1_vs_closed_form_GHz"] = err
    res["P01_max"] = float(np.abs(F2.P[:, 0, 1]).max())
    res["Q01_at_10_20_50_per_um"] = [float(np.interp(k * 1e6, F2.ks, F2.Q[:, 0, 1])) for k in (10, 20, 50)]
    print(f"N=1 vs closed form: {err:.2e} GHz; max|P01| {res['P01_max']:.1e}; Q01(10,20,50/um) {res['Q01_at_10_20_50_per_um']}")
    rows = []
    for Bm in (10, 20, 40, 75, 110, 150, 200):
        B = Bm * 1e-3
        fH = GAMMA * B / (2 * math.pi) / 1e9
        fmr = math.sqrt(fH * (fH + FM))
        e1 = fH + FM * LAM * (math.pi / D) ** 2
        pssw = math.sqrt(e1 * (e1 + FM))
        fc = {N: f_convex(Fx.f0 if N > 1 else (lambda a, b, c: ks_single(a, b, c)), B, fmr + 1e-3, fmr + 20)
              for N, Fx in ((1, F1), (2, F2), (4, F4))}
        # smallest gap between the two lowest branches of the N = 4 model over k <= 80/um and all phi
        kg = np.linspace(0.05e6, 80e6, 400)
        best = (1e9, 0, 0)
        for a in np.radians(np.arange(0, 91, 5)):
            w = F4.omegas(kg, np.full_like(kg, a), B)
            g = w[:, 1] - w[:, 0]
            j = int(np.argmin(g))
            if g[j] < best[0]:
                best = (float(g[j]), float(kg[j] / 1e6), float(math.degrees(a)))
        # waist shift of the lowest branch at f_convex(N=1): k_y where N=1 gives that f, then N=4 frequency there
        fc1 = fc[1]
        lo, hi = 0.0, 300e6
        for _ in range(60):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if ks_single(0.0, m, B) < fc1 else (lo, m)
        kw = 0.5 * (lo + hi)
        shift = float(F4.f0(np.array(0.0), np.array(kw), B) - fc1)
        row = {"B_mT": Bm, "FMR": fmr, "PSSW1_k0": pssw, "f_convex_N1": fc[1], "f_convex_N2": fc[2], "f_convex_N4": fc[4],
               "waist_k_per_um": kw / 1e6, "waist_shift_N4_GHz": shift, "min_gap_GHz": best[0], "min_gap_at_k_per_um": best[1],
               "min_gap_at_phi_deg": best[2], "FV_PSSW1_k0": fH - FM + FM * LAM * (math.pi / D) ** 2 if B > MU0 * MS else None}
        rows.append(row)
        print(f"{Bm:4d} mT: FMR {fmr:.3f}  PSSW1 {pssw:.3f}  f_convex N1 {fc[1]:.3f} N2 {fc[2]:.3f} N4 {fc[4]:.3f}  "
              f"waist k {kw/1e6:.1f}/um shift {shift*1e3:+.1f} MHz  min gap {best[0]:.3f} GHz at k {best[1]:.1f}/um phi {best[2]:.0f}")
    res["fields"] = rows
    # continuous lines for the regime maps
    Bs = np.linspace(0.002, 0.40, 200)
    fH = GAMMA * Bs / (2 * math.pi) / 1e9
    e1 = fH + FM * LAM * (math.pi / D) ** 2
    res["lines"] = {"B_mT": (Bs * 1e3).round(3).tolist(), "IP_PSSW1_k0": np.sqrt(e1 * (e1 + FM)).round(5).tolist(),
                    "FV_PSSW1_k0": np.where(Bs > MU0 * MS, fH - FM + FM * LAM * (math.pi / D) ** 2, np.nan).round(5).tolist(),
                    "FV_band_bottom": np.where(Bs > MU0 * MS, fH - FM, np.nan).round(5).tolist()}
    # 150 mT contours of the two lowest branches (N = 4) and of the single-mode model
    cont = {}
    for f in (6.6, 7.2, 7.8, 8.2, 8.6, 9.0):
        cont[f"{f:.2f}"] = {"N1": contours(lambda a, b, c: ks_single(a, b, c), 0.15, f),
                            "N4_b0": contours(lambda a, b, c: F4.f0(a, b, c, 0), 0.15, f),
                            "N4_b1": contours(lambda a, b, c: F4.f0(a, b, c, 1), 0.15, f)}
    res["contours_150mT"] = cont
    # FV decoupling statement (numbers): with M along z only P enters and P01 = 0 by parity
    res["FV_note"] = "M || z: dynamic m in plane, Q drives h along M (no torque), P_01 = 0 by parity -> n=0 and n=1 decoupled exactly"
    json.dump(res, open(out, "w"))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
