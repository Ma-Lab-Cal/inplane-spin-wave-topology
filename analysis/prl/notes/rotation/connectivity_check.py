"""Band connectivity of a rotating guide (2026-12-04).
The bias is at psi to the guide axis (strip solver, Newton equilibrium per psi), frequency order at fixed k = 0.5/um.
Between 0 and 90 deg the guide has no unitary symmetry that keeps k (C2 about the guide axis holds only at 0 deg, the mirror
across the axis only at 90 deg), so bands do not cross and frequency order is kept: band j at 0+ becomes band j at 90-.
For each (w, B): band index j0 of the along-M fundamental (max single-antinode share S1) at 0.5 deg, the character of band
j0 at 89.5 deg (S1, edge share = |m_z|^2 in the outer 2 x 15 % of the width), the index of the cross-M fundamental, and the
smallest gap between band j0 and a neighbour over psi.

Usage: OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= python connectivity_check.py data/connectivity.json  (~1 min)"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "scripts", "regime")))
from strip import Strip, YIG
K, NM = 0.5e6, 14
PSI = np.arange(0.5, 90.0, 1.0)
out = []
for w_nm in (200, 350, 500, 1000, 2000):
    for B in (0.150, 0.110, 0.065):
        t0 = time.time()
        F, S1, EDGE, ok = [], [], [], True
        for p in PSI:
            S = Strip(YIG, w_nm * 1e-9, 100e-9, B, float(p), dy=10e-9)
            ok &= bool(S.info["stable"])
            f, X = S.modes(K, NM)
            N = S.N; mz = X[N:, :]; a2 = np.abs(mz) ** 2
            sv = np.sin(np.pi * (np.arange(N) + 0.5) / N)
            S1.append(np.abs(sv @ mz) ** 2 / (a2.sum(0) * (sv ** 2).sum()))
            m = max(1, int(round(0.15 * N)))
            EDGE.append((a2[:m].sum(0) + a2[-m:].sum(0)) / a2.sum(0))
            F.append(f)
        F, S1, EDGE = map(np.array, (F, S1, EDGE))
        j0, j90 = int(np.argmax(S1[0])), int(np.argmax(S1[-1]))
        gaps = []
        for i in range(len(PSI)):
            g = [abs(F[i, j0] - F[i, j0 + d]) for d in (-1, 1) if 0 <= j0 + d < NM]
            gaps.append(min(g))
        r = dict(w=w_nm, B=B, stable=ok, j0=j0, S1_0=round(float(S1[0, j0]), 3), j90=j90, S1_90=round(float(S1[-1, j90]), 3),
                 band_j0_at_90=dict(f=round(float(F[-1, j0]), 3), S1=round(float(S1[-1, j0]), 3), edge=round(float(EDGE[-1, j0]), 3)),
                 fund90_f=round(float(F[-1, j90]), 3), min_gap_GHz=round(float(min(gaps)), 4), psi_min_gap=float(PSI[int(np.argmin(gaps))]),
                 t=round(time.time() - t0, 1))
        print(r, flush=True); out.append(r)
json.dump(out, open(sys.argv[1], "w"), indent=1)
