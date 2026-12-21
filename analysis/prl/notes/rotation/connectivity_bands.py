"""Bands of the 350 x 100 nm^2 YIG guide against the bias angle psi (strip solver, Newton equilibrium per psi) for
Sec. S2 of the Supplemental Material (2026-12-04; k = 0.5/um since 2026-12-05).

Why k = 0.5/um and not k = 0: at k = 0 exactly, the product of the two antiunitary operations (M_z T, which maps k -> -k, and
C2z T, which keeps k) is the inversion, a unitary symmetry of the cross section, so bands of opposite inversion parity may
cross at k = 0 (they do, near 50 deg at 150 mT). For k != 0 only C2z T keeps k and bands avoid each other. The band
frequencies at 0.5/um differ from the k = 0 edges by less than the printed 'max_shift_MHz'.

Writes data/connectivity_bands.json: per field F (bands at k = 0.5/um), F0 (k = 0), S1, edge share, the turning point of the
lowest band (k = 0 edge = 6.10 GHz), and at 150 mT the width profiles |m_z(y)| of the lowest band at 0/30/45/60/90 deg and
of the cross-field fundamental at 90 deg (normalized to their maxima).

Usage: OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= python connectivity_bands.py"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "scripts", "regime")))
from strip import Strip, YIG  # noqa: E402
F0, NM, K = 6.10, 8, 0.5e6
PSI = np.round(np.arange(0.0, 90.001, 0.5), 2)
PROF = (0.0, 30.0, 45.0, 60.0, 90.0)
out = {"f0": F0, "w_nm": 350, "d_nm": 100, "k_um": K / 1e6, "psi": PSI.tolist(), "fields": {}}


def shares(S, X):
    N = S.N; mz = X[N:, :]; a2 = np.abs(mz) ** 2
    sv = np.sin(np.pi * (np.arange(N) + 0.5) / N)
    m = max(1, int(round(0.15 * N)))
    return np.abs(sv @ mz) ** 2 / (a2.sum(0) * (sv ** 2).sum()), (a2[:m].sum(0) + a2[-m:].sum(0)) / a2.sum(0), np.abs(mz)


for B in (0.150, 0.110, 0.065):
    F, Fz, S1, ED, prof = [], [], [], [], {}
    for p in PSI:
        S = Strip(YIG, 350e-9, 100e-9, B, float(p), dy=10e-9)
        assert S.info["stable"]
        f, X = S.modes(K, NM)
        fz, _ = S.modes(0.0, NM)
        s1, ed, amz = shares(S, X)
        F.append(f); Fz.append(fz); S1.append(s1); ED.append(ed)
        if B == 0.150 and float(p) in PROF:
            q = {"band0": (amz[:, 0] / amz[:, 0].max()).round(4).tolist(), "S1_0": float(s1[0]), "edge_0": float(ed[0])}
            if float(p) == 90.0:
                j = int(np.argmax(s1))
                q.update({"fund": (amz[:, j] / amz[:, j].max()).round(4).tolist(), "fund_band": j, "S1_fund": float(s1[j])})
            prof[f"{p:g}"] = q
    F, Fz, S1, ED = map(np.array, (F, Fz, S1, ED))
    g = Fz[:, 0] - F0
    i = np.nonzero(np.sign(g[:-1]) != np.sign(g[1:]))[0]
    turn = [float(PSI[j] + (PSI[j + 1] - PSI[j]) * g[j] / (g[j] - g[j + 1])) for j in i]
    gap = np.diff(F, axis=1)[:, 0]
    rec = {"F": np.round(F, 5).tolist(), "F_k0": np.round(Fz, 5).tolist(), "S1": np.round(S1, 4).tolist(),
           "edge": np.round(ED, 4).tolist(), "turn_band0_deg": turn, "fund90_band": int(np.argmax(S1[-1])),
           "band0_edge90": float(ED[-1, 0]), "band0_S1_0": float(S1[0, 0]),
           "min_gap01_MHz": float(gap[1:-1].min() * 1e3), "psi_min_gap01": float(PSI[1:-1][np.argmin(gap[1:-1])]),
           "max_shift_MHz": float(np.abs(F[:, :4] - Fz[:, :4]).max() * 1e3)}
    if prof:
        N = len(prof["0"]["band0"])
        rec["profiles"] = {"y_nm": ((np.arange(N) + 0.5) * 10.0 - 175.0).tolist(), "psi": prof}
    out["fields"][f"{B:.3f}"] = rec
    print(B, "turning point", np.round(turn, 2), "| 90-deg fundamental = band", rec["fund90_band"], "| band 0 at 90: edge",
          round(rec["band0_edge90"], 2), "| min gap 0-1 %.1f MHz at %.1f deg" % (rec["min_gap01_MHz"], rec["psi_min_gap01"]),
          "| max |f(0.5) - f(0)| of 4 lowest %.1f MHz" % rec["max_shift_MHz"])
json.dump(out, open(os.path.join(HERE, "data", "connectivity_bands.json"), "w"))
