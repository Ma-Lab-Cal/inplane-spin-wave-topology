"""Fixed-frequency branch tracking of a turning 350 x 100 nm^2 YIG guide (strip solver, Newton equilibrium per psi),
2026-12-06. Table S1 of the Supplemental Material follows the bands at fixed k = 0.5/um, whereas a wave in a slowly
turning guide keeps its frequency (Fig. S1). This script
follows every guided wave at the operating frequency 6.10 GHz from psi = 0 (guide along the field) to 90 deg.

Per psi and field: all roots k of f_n(k) = 6.10 GHz on k >= 0 (band index n in frequency order at that k, side 'dip' =
backward branch inside the band minimum, 'ex' = outside it, 'fw' = band rising from k = 0), with the single-antinode share
S1, the edge share (outer 15% of the width on each side), and |m_z(y)| of the lowest band on its forward branch at
PROF angles. A wave that keeps its band index from 0 to 90 deg is the adiabatic continuation of the input.

Writes data/branch_tracking.json. Usage (from analysis/prl/notes/rotation):
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= python branch_tracking.py"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "scripts", "regime")))
from strip import Strip, YIG, waves_at  # noqa: E402

F0, NM = 6.10, 8
PSI = np.round(np.arange(0.0, 90.001, 1.0), 2)
PROF = (0.0, 30.0, 45.0, 60.0, 90.0)
KMAX, NK = 70e6, 281


def shares(S, mz):
    N = S.N
    a2 = np.abs(mz) ** 2
    sv = np.sin(np.pi * (np.arange(N) + 0.5) / N)
    m = max(1, int(round(0.15 * N)))
    return float(np.abs(sv @ mz) ** 2 / (a2.sum() * (sv ** 2).sum())), float((a2[:m].sum() + a2[-m:].sum()) / a2.sum())


out = {"f0": F0, "w_nm": 350, "d_nm": 100, "psi": PSI.tolist(), "fields": {}}
for B in (0.150, 0.110, 0.065):
    rows, prof = [], {}
    for p in PSI:
        S = Strip(YIG, 350e-9, 100e-9, B, float(p), dy=10e-9)
        assert S.info["stable"], (B, p)
        ws = waves_at(S, F0, nmodes=NM, kmax=KMAX, nk=NK)
        rec = []
        for w in ws:
            k = abs(w["k"]) * 1e6
            f, X = S.modes(k, w["band"] + 1)
            mz = X[S.N:, w["band"]]
            s1, ed = shares(S, mz)
            rec.append(dict(k=round(w["k"], 4), band=int(w["band"]), side=w["side"], S1=round(s1, 4), edge=round(ed, 4),
                            vg=round(float(w["vg"]), 2)))
            if float(p) in PROF and w["band"] == 0 and w["side"] != "dip":
                prof[f"{p:g}"] = {"k": round(abs(w["k"]), 3), "band0": (np.abs(mz) / np.abs(mz).max()).round(4).tolist(),
                                  "S1": s1, "edge": ed}
        if float(p) == 90.0:                       # the cross-field fundamental at the operating frequency
            j = max(range(len(rec)), key=lambda i: rec[i]["S1"])
            w = rec[j]
            f, X = S.modes(abs(w["k"]) * 1e6, w["band"] + 1)
            mz = X[S.N:, w["band"]]
            prof["fund90"] = {"k": abs(w["k"]), "band": w["band"], "S1": w["S1"],
                              "profile": (np.abs(mz) / np.abs(mz).max()).round(4).tolist()}
        rows.append(rec)
        print(B, p, [(r["band"], r["side"], r["k"], r["S1"], r["edge"]) for r in rec], flush=True)
    # summary: forward branch of band 0, its k at 0 and 90 deg, and its k distance to the nearest other wave
    k0 = [next((abs(r["k"]) for r in rec if r["band"] == 0 and r["side"] != "dip"), np.nan) for rec in rows]
    dk = []
    for rec in rows:
        a = [abs(r["k"]) for r in rec if r["band"] == 0 and r["side"] != "dip"]
        o = [abs(r["k"]) for r in rec if not (r["band"] == 0 and r["side"] != "dip")]
        dk.append(min(abs(a[0] - x) for x in o) if a and o else np.nan)
    back = [next((abs(r["k"]) for r in rec if r["band"] == 0 and r["side"] == "dip"), np.nan) for rec in rows]
    lastb = max([float(PSI[i]) for i, b in enumerate(back) if np.isfinite(b)], default=None)
    N = S.N
    out["fields"][f"{B:.3f}"] = {
        "waves": rows, "band0_fwd_k": k0, "band0_dk_nearest": dk, "band0_back_k": back, "band0_back_last_psi": lastb,
        "profiles": {"y_nm": ((np.arange(N) + 0.5) * 10.0 - 175.0).tolist(), **prof}}
    d = np.array(dk, float)
    print(B, "band-0 forward k %.2f -> %.2f /um; backward branch ends after %s deg; nearest-wave dk min %.3f (psi<=85: %.2f)"
          % (k0[0], k0[-1], lastb, np.nanmin(d), np.nanmin(d[PSI <= 85])), "| fund at 90: band", prof["fund90"]["band"],
          "k %.2f S1 %.2f" % (prof["fund90"]["k"], prof["fund90"]["S1"]), flush=True)
json.dump(out, open(os.path.join(HERE, "data", "branch_tracking.json"), "w"))
