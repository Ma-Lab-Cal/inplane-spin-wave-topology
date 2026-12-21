"""Coupled local-mode transport model of a slowly turning guide (2026-12-08).
Predicts the modal output of the rotating-field guide (the bias turns by
90 deg over a length L relative to a straight 350 x 100 nm^2 YIG guide) from straight-guide cross sections alone.

Model. The cross-section operator of scripts/regime/strip.py is Hermitian, K(k, psi) x = w B x with B = iJ/g'. At fixed
frequency w the guide carries a discrete set of propagating modes x_n(psi) with real k_n(psi). Two such modes are orthogonal
in the divided-difference metric D_mn = [K(k_m) - K(k_n)] / (k_m - k_n) (exact consequence of the Hermiticity of K), and
D_nn = dK/dk gives the axial power flux P_n = x_n^H dK/dk x_n (sign = sign of the group velocity). With flux-normalised
modes (P_n = 1 for every mode carrying energy towards +x) the field of a slowly turning guide is m(x) = sum_n a_n(x)
x_n(psi(x)), and to first order in the turning rate psi'(x)
    da/dx = [ i diag(k_n + i kappa_n) - psi'(x) A(psi) ] a,     A_mn = x_m^H D_mn d(x_n)/dpsi,
where kappa_n = Gamma_n / |v_g,n| is the Gilbert amplitude decay per length. By the Hermiticity of K,
    A_mn = - x_m^H [dK/dpsi (k_n) + (dk_n/dpsi) dK/dk (k_n)] x_n / (k_n - k_m)       (m != n),
so the coupling is the Hellmann-Feynman ratio of the field-induced change of the operator to the wavenumber separation.
Numerically A is applied as the exact overlap of consecutive cross sections, O_mn = x_m(psi+h)^H D_mn(psi+h) x_n(psi)
(= 1 - h A + O(h^2)), made unitary by polar decomposition (the forward-only model conserves power exactly; the defect
||O^H O - 1|| is recorded), and each psi step is integrated with expm(i K dx + log U). No parameter is fitted.

Limits (stated in the output): forward-going modes only (reflection is second order in psi' except at a turning point);
a mode that reaches a band extremum (v_g -> 0, a turning point) leaves the model and its power is recorded as "arrives at
a turning point"; modes that appear at an extremum start empty.

Usage:  OMP_NUM_THREADS=1 python cmt.py tabulate <B_T> <w_nm> [d_nm] [f_GHz] [alpha] [dpsi_deg]
        -> data/cmt_tab_<tag>.pkl  (mode data and step overlaps on the psi grid; ~5-15 min per field on one core)
        python cmt.py predict <tab.pkl> <L_um,...> [linear|smooth]   (fast; prints and returns modal fractions)"""
from __future__ import annotations

import math
import os
import pickle
import sys
import time

import numpy as np
import scipy.linalg as sla
from scipy.optimize import brentq, linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "scripts", "regime")))
from strip import Strip, Material, YIG  # noqa: E402

DY = 10e-9
XDISC = 10e-9            # FDFD x-Laplacian (strip.x_disc), so k matches the 10-nm FDFD mesh
HK = 2e4                 # dK/dk step (rad/m)
VMIN = 5.0               # m/s: modes slower than this are treated as at a turning point (not in the forward set)


def tag_of(B, w_nm, d_nm, f, alpha, extra=""):
    return f"B{B*1e3:g}_w{w_nm:g}_d{d_nm:g}_f{f:.3f}_a{alpha:g}{extra}"


def make_strip(B, w_nm, d_nm, psi, alpha, hfun=None):
    mat = Material("YIG", YIG.Ms, YIG.A, alpha)
    if hfun is None:
        return Strip(mat, w_nm * 1e-9, d_nm * 1e-9, B, float(psi), dy=DY, x_disc=XDISC)
    return hfun(mat, w_nm, d_nm, B, float(psi))


def dKdk(S, k):
    return (S.K(k + HK) - S.K(k - HK)) / (2 * HK)


def shares(S, x):
    N = S.N
    mz = x[N:]
    a2 = np.abs(mz) ** 2 + np.abs(x[:N]) ** 2
    sv = np.sin(np.pi * (np.arange(N) + 0.5) / N)
    m = max(1, int(round(0.15 * N)))
    s1 = float(np.abs(sv @ mz) ** 2 / (np.sum(np.abs(mz) ** 2) * (sv ** 2).sum()))
    edge = float((a2[:m].sum() + a2[-m:].sum()) / a2.sum())
    sym = float(np.real(np.vdot(mz[::-1], mz)) / max(np.real(np.vdot(mz, mz)), 1e-300))
    return s1, edge, sym


def forward_modes(S, f_GHz, kmax=75e6, nk=301, nb=10):
    """every propagating mode at f carrying energy towards +x: signed k (rad/m), flux-normalised vector, kappa, labels."""
    kx = np.linspace(0.0, kmax, nk)
    F = S.bands(kx, nb)
    w = 2 * math.pi * f_GHz * 1e9
    Bm = S.Bmat()
    out = []
    for n in range(nb):
        g = F[:, n] - f_GHz
        for i in np.nonzero(np.sign(g[:-1]) * np.sign(g[1:]) < 0)[0]:
            try:
                kr = brentq(lambda k: S.modes(k, n + 1, vectors=False)[0][n] - f_GHz, kx[i], kx[i + 1], xtol=1.0, rtol=1e-12)
            except ValueError:
                continue
            for sgn in (+1, -1):
                ks = sgn * kr
                fa, X = S.modes(ks, min(nb, n + 4))
                j = int(np.argmin(np.abs(fa - f_GHz)))
                if abs(fa[j] - f_GHz) > 1e-6:
                    continue
                x = X[:, j]
                P = float(np.real(np.vdot(x, dKdk(S, ks) @ x)))
                den = float(np.real(np.vdot(x, Bm @ x)))
                vg = P / den
                if vg <= 0:                     # keep the +x energy-flux member of the +-k pair
                    continue
                act = den * S.mat.gp
                Gam = S.mat.alpha * w * float(np.real(np.vdot(x, x))) / act
                s1, edge, sym = shares(S, x)
                out.append(dict(k=ks, band=n, vg=vg, Gamma=Gam, kappa=Gam / max(abs(vg), 1e-9), x=x / math.sqrt(P),
                                S1=s1, edge=edge, sym=sym, side=("bv" if ks < 0 else "fw")))
                break
    out = [m for m in out if m["vg"] > VMIN]
    out.sort(key=lambda m: m["k"])
    # 2026-12-08: an exactly degenerate pair (the decoupled edge pair of wide guides) is returned by the two band roots,
    # each picking the eigenvalue closest to f in its own decomposition, so both can carry the SAME vector. Detect it
    # (near-equal k, flux overlap > 0.5) and take both vectors from one decomposition at the mean k, flux-orthonormalized.
    for a, b in zip(out[:-1], out[1:]):
        if abs(a["k"] - b["k"]) > 5e4 or np.sign(a["k"]) != np.sign(b["k"]):
            continue
        km = 0.5 * (a["k"] + b["k"])
        D = dKdk(S, km)
        if abs(np.vdot(a["x"], D @ b["x"])) < 0.5:
            continue
        fa, X = S.modes(km, min(nb, max(a["band"], b["band"]) + 4))
        jj = np.argsort(np.abs(fa - f_GHz))[:2]
        if np.abs(fa[jj] - f_GHz).max() > 1e-4:
            continue
        vs = []
        for j in jj:
            x = X[:, j].copy()
            for v in vs:
                x = x - np.vdot(v, D @ x) * v
            P = float(np.real(np.vdot(x, D @ x)))
            if P <= 0:
                break
            vs.append(x / math.sqrt(P))
        if len(vs) == 2:
            for m, v in zip((a, b), vs):
                m["x"] = v
                m["S1"], m["edge"], m["sym"] = shares(S, v)
                m["degenerate_fix"] = True
    return out


def Dmat(S, k1, k2):
    if abs(k1 - k2) < 1e3:
        return dKdk(S, 0.5 * (k1 + k2))
    return (S.K(k1) - S.K(k2)) / (k1 - k2)


def tabulate(B, w_nm, d_nm=100.0, f=6.10, alpha=2e-4, dpsi=0.1, hfun=None, extra="", psi_max=90.0):
    psis = np.round(np.arange(0.0, psi_max + 1e-9, dpsi), 6)
    steps, prev, prevS = [], None, None
    t0 = time.time()
    for i, p in enumerate(psis):
        S = make_strip(B, w_nm, d_nm, p, alpha, hfun)
        if not S.info["stable"]:
            raise RuntimeError(f"unstable equilibrium at psi {p}")
        ms = forward_modes(S, f)
        rec = dict(psi=float(p), k=np.array([m["k"] for m in ms]), kappa=np.array([m["kappa"] for m in ms]),
                   vg=np.array([m["vg"] for m in ms]), band=[m["band"] for m in ms], S1=[m["S1"] for m in ms],
                   edge=[m["edge"] for m in ms], sym=[m["sym"] for m in ms])
        if prev is not None:
            # tracking: |flux overlap| with dK/dk at the new psi, Hungarian assignment
            n_new, n_old = len(ms), len(prev)
            Ov = np.zeros((n_new, n_old), complex)
            for a, m in enumerate(ms):
                for b, o in enumerate(prev):
                    Ov[a, b] = np.vdot(m["x"], Dmat(S, m["k"], o["k"]) @ o["x"])
            r, c = linear_sum_assignment(-np.abs(Ov))
            match = {int(cc): int(rr) for rr, cc in zip(r, c) if abs(Ov[rr, cc]) > 0.3}
            # exact overlap with D at the continuation's new k
            O = np.zeros((n_new, n_old), complex)
            for b, o in enumerate(prev):
                kb = ms[match[b]]["k"] if b in match else o["k"]
                for a, m in enumerate(ms):
                    O[a, b] = np.vdot(m["x"], Dmat(S, m["k"], kb) @ o["x"])
            rec["O"], rec["match"] = O, match
        steps.append(rec)
        prev, prevS = ms, S
        if i % 50 == 0:
            print(f"[cmt] B {B*1e3:g} mT w {w_nm:g} psi {p:6.2f}: {len(ms)} modes k/um "
                  + " ".join(f"{m['k']/1e6:+.2f}(b{m['band']},S1 {m['S1']:.2f},e {m['edge']:.2f})" for m in ms)
                  + f"  {time.time()-t0:.0f}s", flush=True)
    meta = dict(B=B, w_nm=w_nm, d_nm=d_nm, f=f, alpha=alpha, dpsi=dpsi, xdisc=XDISC, vmin=VMIN, extra=extra)
    return dict(meta=meta, steps=steps)


def polar(O):
    U, s, Vh = np.linalg.svd(O, full_matrices=False)
    return U @ Vh, s


def x_of_psi(psi_deg, L, profile):
    u = np.clip(psi_deg / 90.0, 0, 1)
    if profile == "linear":
        return L * u
    return L * (2 / math.pi) * np.arcsin(np.sqrt(u))          # psi = 90 sin^2(pi u / 2)


def propagate(tab, L_um, profile="linear", a0=None, input_rule="fund", damping=True, x_pre_um=0.0, x_post_um=0.0,
              kappa_scale=1.0, start_psi=0.0, xfun=None):
    """integrate the coupled-mode equations through the ramp; returns per-output-mode power fractions (of the input power at
    the ramp entrance minus x_pre), turning-point losses, and the power-conservation defect.
    xfun (2026-12-08, lag diagnostic): optional callable psi_deg -> position (m) replacing x_of_psi(psi, L, profile), e.g. the
    position where the FDFD static magnetization reaches the local equilibrium angle of psi."""
    st = [r for r in tab["steps"] if r["psi"] >= start_psi - 1e-9]      # start_psi > 0: launch at that angle (150 mT:
    L = L_um * 1e-6                                                     # the exchange-side wave just past the turning point)
    s0 = st[0]
    n0 = len(s0["k"])
    if a0 is None:
        if input_rule == "fund":
            j = int(np.argmax(s0["S1"]))
        elif input_rule == "bv":
            j = int(np.argmin(s0["k"]))
        elif input_rule == "band0fw":
            j = int(np.argmax(s0["k"] * (np.array(s0["band"]) == 0)))
        else:
            j = int(input_rule)
        a = np.zeros(n0, complex); a[j] = 1.0
    else:
        a = np.asarray(a0, complex)
    kap0 = kappa_scale * s0["kappa"] if damping else 0 * s0["kappa"]
    a = a * np.exp(-kap0 * x_pre_um * 1e-6)
    lost_tp, defect = 0.0, 0.0
    for i in range(1, len(st)):
        prv, cur = st[i - 1], st[i]
        if xfun is None:
            dx = x_of_psi(cur["psi"], L, profile) - x_of_psi(prv["psi"], L, profile)
        else:
            dx = float(xfun(cur["psi"]) - xfun(prv["psi"]))
        O = cur["O"]
        match = cur["match"]
        n_new, n_old = O.shape
        # vanishing modes (no continuation): their power arrives at a turning point
        gone = [b for b in range(n_old) if b not in match]
        lost_tp += float(sum(abs(a[b]) ** 2 for b in gone))
        keep_old = [b for b in range(n_old) if b in match]
        rows = [match[b] for b in keep_old]
        newborn = [r for r in range(n_new) if r not in rows]
        Osq = O[np.ix_(rows, keep_old)]
        U, s = polar(Osq)
        defect = max(defect, float(np.abs(s - 1).max()) if len(s) else 0.0)
        kk = 0.5 * (prv["k"][keep_old] + cur["k"][rows])
        kp = kappa_scale * 0.5 * (prv["kappa"][keep_old] + cur["kappa"][rows]) if damping else np.zeros(len(rows))
        if dx > 0:
            G = sla.logm(U) if len(rows) else U
            M = np.diag(1j * kk - kp) * dx + G
            anew = sla.expm(M) @ a[keep_old]
        else:                                    # abrupt step (L = 0): sudden projection
            anew = U @ a[keep_old]
        a = np.zeros(n_new, complex)
        a[rows] = anew
        for r in newborn:
            a[r] = 0.0
    kapN = kappa_scale * st[-1]["kappa"] if damping else 0 * st[-1]["kappa"]
    a = a * np.exp(-kapN * x_post_um * 1e-6)
    sN = st[-1]
    P = np.abs(a) ** 2
    res = dict(L_um=L_um, profile=profile, P=P.tolist(), k=(sN["k"] / 1e6).tolist(), S1=list(sN["S1"]),
               edge=list(sN["edge"]), sym=list(sN["sym"]), band=list(sN["band"]), lost_turning_point=lost_tp,
               polar_defect=defect)
    ip = [j for j in range(len(P)) if sN["edge"][j] > 0.5]
    jf = int(np.argmax([sN["S1"][j] if sN["edge"][j] <= 0.5 else -1 for j in range(len(P))]))
    res.update(T_total=float(P.sum()), T_edge=float(P[ip].sum()), T_fund=float(P[jf]), j_fund=jf, j_edge=ip,
               edge_share=float(P[ip].sum() / max(P.sum(), 1e-300)))
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tabulate":
        B = float(sys.argv[2]); w_nm = float(sys.argv[3])
        d_nm = float(sys.argv[4]) if len(sys.argv) > 4 else 100.0
        f = float(sys.argv[5]) if len(sys.argv) > 5 else 6.10
        alpha = float(sys.argv[6]) if len(sys.argv) > 6 else 2e-4
        dpsi = float(sys.argv[7]) if len(sys.argv) > 7 else 0.1
        eta = float(os.environ.get("EDGE_ETA", "0"))          # >0: edge-barrier control (control.StripDip)
        hf, extra = None, ""
        if eta > 0:
            import control
            hf, extra = control.hfun_dip(eta), f"_dip{eta:g}"
        tab = tabulate(B, w_nm, d_nm, f, alpha, dpsi, hfun=hf, extra=extra)
        fn = os.path.join(HERE, "data", f"cmt_tab_{tag_of(B, w_nm, d_nm, f, alpha, extra)}_dp{dpsi:g}.pkl")
        pickle.dump(tab, open(fn, "wb"))
        print("wrote", fn)
    elif cmd == "predict":
        tab = pickle.load(open(sys.argv[2], "rb"))
        prof = sys.argv[4] if len(sys.argv) > 4 else "linear"
        for L in [float(v) for v in sys.argv[3].split(",")]:
            r = propagate(tab, L, prof)
            print(f"L {L:5.2f} {prof}: T {r['T_total']:.4f} fund {r['T_fund']:.4g} edge {r['T_edge']:.4f} "
                  f"(share {r['edge_share']:.4f}) turning-point {r['lost_turning_point']:.4f} defect {r['polar_defect']:.1e}")
