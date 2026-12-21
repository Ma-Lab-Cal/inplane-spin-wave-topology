"""Thickness-resolved check of the band order of the 350 x 100 nm^2 YIG guide (2026-12-06).

(1) Film-limit validation of strip_ml: a 4-um-wide strip, field across its axis (MSSW direction), 110 mT. The frequency
    shift of its most center-weighted mode at kx = 20/um from NL = 1 to NL = 4 is compared with the film shift from N = 1
    to N = 4 thickness modes (scripts/regime/film_multi.py) at the same kx and ky = pi/w. Also f(+k) = f(-k).
(2) 350-nm guide along (psi = 0) and across (psi = 90 deg) the field at 150/110/65 mT, NL = 1, 4 and 8: every wave at
    6.10 GHz (band index, k, single-antinode share S1, edge share). The claims tested: along M the lowest band at 6.10 GHz
    is the nodeless (fundamental) mode; across M the two lowest are the edge pair and the fundamental lies higher.
Writes data/guide_check.json. Usage (repository root): CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python <file>"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from strip_ml import StripML, roots_at, YIG  # noqa: E402
from film_multi import FilmMulti  # noqa: E402  (scripts/regime is on the path via strip_ml)

out = {"validation": {}, "guide": {}}


def shares(S, x):
    pw, amz = S.mz_power(x)
    mzavg = x[S.N:].reshape(S.NL, S.Ny).sum(0)              # thickness-averaged m_z (the one-layer variable)
    Ny = S.Ny
    sv = np.sin(np.pi * (np.arange(Ny) + 0.5) / Ny)
    s1 = float(np.abs(sv @ mzavg) ** 2 / ((np.abs(mzavg) ** 2).sum() * (sv ** 2).sum()))
    m = max(1, int(round(0.15 * Ny)))
    ed = float((pw[:m].sum() + pw[-m:].sum()) / pw.sum())
    return s1, ed


# ------------------------------------------------------------------ (1) film limit
W, B = 4e-6, 0.110
kx = 20e6
fm = {N: FilmMulti(YIG, 100e-9, N, kmax=60e6, nk=1201) for N in (1, 4)}
ky = math.pi / W
q, phi = math.hypot(kx, ky), math.atan2(kx, ky)          # angle to M (M along y in the strip frame at psi = 90)
ff = {N: float(fm[N].omegas(np.array([q]), phi, B)[0, 0]) for N in (1, 4)}
fs = {}
for NL in (1, 4):
    S = StripML(YIG, W, 100e-9, B, 90.0, dy=20e-9, NL=NL)
    f, X = S.modes(kx, 40)
    s1 = [shares(S, X[:, j])[0] for j in range(X.shape[1])]
    j = int(np.argmax(s1))
    fm_, _ = S.modes(-kx, 40, vectors=False)
    fs[NL] = (float(f[j]), float(s1[j]), float(np.abs(f - fm_).max() * 1e3))
out["validation"] = {"film_f_N1": ff[1], "film_f_N4": ff[4], "film_shift_MHz": (ff[4] - ff[1]) * 1e3,
                     "strip_f_NL1": fs[1][0], "strip_f_NL4": fs[4][0], "strip_shift_MHz": (fs[4][0] - fs[1][0]) * 1e3,
                     "strip_S1": [fs[1][1], fs[4][1]], "reciprocity_MHz": [fs[1][2], fs[4][2]]}
print("validation", json.dumps(out["validation"]), flush=True)

# ------------------------------------------------------------------ (2) 350-nm guide at the operating frequency
for B in (0.150, 0.110, 0.065):
    for psi in (0.0, 90.0):
        rec = {}
        for NL in (1, 4, 8):
            S = StripML(YIG, 350e-9, 100e-9, B, psi, dy=10e-9, NL=NL)
            ws = []
            for k, n, x in roots_at(S, 6.10, kmax=70e6, nk=141, nmodes=10):
                s1, ed = shares(S, x)
                ws.append(dict(k=round(k, 3), band=n, S1=round(s1, 3), edge=round(ed, 3)))
            rec[f"NL{NL}"] = ws
            print(B, psi, NL, [(w["band"], w["k"], w["S1"], w["edge"]) for w in ws], flush=True)
        out["guide"][f"{B:.3f}/{psi:g}"] = rec
json.dump(out, open(os.path.join(HERE, "data", "guide_check.json"), "w"), indent=1)
