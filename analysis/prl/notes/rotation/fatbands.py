"""Guided bands of a straight 350 x 100-nm2 YIG guide at angle psi to a 150-mT field (Fig. 2 of the Letter): frequency
against k for the six lowest bands at psi = 0, psi_t, 60 and 90 deg, width-order overlaps S_n and edge fraction of every
mode, the guided waves at 6.10 GHz with their |m|(y) profiles, and the static state (angle, internal field B_int)
across the guide. The computation of the Fig. 2 builder, unchanged.
Writes data/fatbands2_150mT.json (about 2 min on 4 CPU threads).
Usage: OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= python fatbands.py"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OLD = os.path.join(HERE, "data", "fatbands_150mT.json")      # optional: psi_t of an earlier run; bisection otherwise
CACHE = os.path.join(HERE, "data", "fatbands2_150mT.json")
F0, B_T, W_NM, D_NM, NB, NSIN = 6.10, 0.150, 350, 100, 6, 6
KGRID = np.round(np.arange(0.0, 45.001, 0.25), 3)                  # um^-1


def char(N, X, j):
    """width-order overlaps S_n (n = 1..NSIN) and edge fraction of mode j (columns of X: [m_perp; m_z])"""
    mz = X[N:, j]
    a2 = np.abs(mz) ** 2
    y = (np.arange(N) + 0.5) / N
    Sn = []
    for n in range(1, NSIN + 1):
        sv = np.sin(n * np.pi * y)
        Sn.append(float(np.abs(sv @ mz) ** 2 / (a2.sum() * (sv ** 2).sum())))
    m = max(1, int(round(0.15 * N)))
    return Sn, float((a2[:m].sum() + a2[-m:].sum()) / a2.sum())


def compute():
    sys.path.insert(0, os.path.join(REPO, "scripts", "regime"))
    from strip import Strip, YIG, waves_at
    psi_t = json.load(open(OLD))["psi_t"] if os.path.exists(OLD) else None
    if psi_t is None:
        def edge0(p):
            return float(Strip(YIG, W_NM * 1e-9, D_NM * 1e-9, B_T, float(p), dy=10e-9).modes(0.0, 1)[0][0])
        lo, hi = 25.0, 45.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if edge0(mid) > F0 else (lo, mid)
        psi_t = 0.5 * (lo + hi)
    out = {"B_T": B_T, "w_nm": W_NM, "f0": F0, "psi_t": psi_t, "k": KGRID.tolist(), "panels": {}}
    for p in (0.0, round(psi_t, 2), 60.0, 90.0):
        S = Strip(YIG, W_NM * 1e-9, D_NM * 1e-9, B_T, float(p), dy=10e-9)
        assert S.info["stable"], p
        N = S.N
        F, E, SN = [], [], []
        for k in KGRID:
            f, X = S.modes(k * 1e6, NB)
            F.append(f.tolist())
            ch = [char(N, X, j) for j in range(NB)]
            SN.append([c[0] for c in ch]); E.append([c[1] for c in ch])
        ws = []
        for w in waves_at(S, F0, nmodes=8, kmax=KGRID[-1] * 1e6, nk=len(KGRID)):
            kk = abs(float(w["k"]))
            f, X = S.modes(kk * 1e6, w["band"] + 1)
            j = w["band"]
            sn, ed = char(N, X, j)
            am = np.sqrt(np.abs(X[:N, j]) ** 2 + np.abs(X[N:, j]) ** 2)
            fp = S.modes((kk + 0.05) * 1e6, j + 1, vectors=False)[0][j]
            fm = S.modes(max(kk - 0.05, 0.0) * 1e6, j + 1, vectors=False)[0][j]
            ws.append({"k": kk, "band": int(j), "slope": float(fp - fm), "Sn": sn, "edge": ed,
                       "absm": (am / am.max()).tolist()})
        out["panels"][f"{p:g}"] = {"psi": p, "f": F, "edge": E, "Sn": SN, "waves": ws, "theta_deg": np.degrees(S.th).tolist(),
                                   "eq": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in S.info.items()}}
        print(f"psi {p:.2f}: k=0", np.round(F[0], 3), "| waves:", [(w['band'], round(w['k'], 2), round(w['edge'], 2),
              int(np.argmax(w['Sn'])) + 1, '+' if w['slope'] > 0 else '-') for w in ws], flush=True)
    json.dump(out, open(CACHE, "w"))
    return out


def add_bint(d):
    """internal field B_int(y) (mT) of each panel's strip equilibrium, added to the cache once."""
    if all("Bint_mT" in p for p in d["panels"].values()):
        return d
    sys.path.insert(0, os.path.join(REPO, "scripts", "regime"))
    from strip import Strip, YIG, MU0
    for p in d["panels"].values():
        S = Strip(YIG, W_NM * 1e-9, D_NM * 1e-9, B_T, float(p["psi"]), dy=10e-9)
        assert np.allclose(np.degrees(S.th), p["theta_deg"], atol=1e-6), p["psi"]
        p["Bint_mT"] = (np.asarray(S.p) * MU0 * 1e3).tolist()
    json.dump(d, open(CACHE, "w"))
    return d


if __name__ == "__main__":
    add_bint(compute())
