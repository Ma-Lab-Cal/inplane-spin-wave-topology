"""Thickness-mode check of the one-layer model at the Letter's operating points (2026-12-06). Film of 100-nm YIG, lowest branch, wavenumber at 6.10 GHz along (phi = 0) and
across (phi = 90 deg) M, with N = 1 (the one-layer model of the strip solver and the FDFD) and N = 4 coupled unpinned
thickness modes (scripts/regime/film_multi.py). Writes data/film_operating.json.
Usage (from the repository root): CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python <this file>"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "scripts", "regime")))
from strip import YIG  # noqa: E402
from film_multi import FilmMulti  # noqa: E402

F0 = 6.10
films = {N: FilmMulti(YIG, 100e-9, N, kmax=120e6, nk=2401) for N in (1, 4)}
ks = np.linspace(5e4, 110e6, 22001)
out = {}
for B in (0.150, 0.110, 0.065):
    rec = {}
    for name, phi in (("along", 0.0), ("across", np.pi / 2)):
        r = {}
        for N, fm in films.items():
            w = fm.omegas(ks, phi, B)[:, 0]
            g = w - F0
            i = np.nonzero(np.sign(g[:-1]) != np.sign(g[1:]))[0]
            roots = [float(ks[j] - g[j] * (ks[j + 1] - ks[j]) / (g[j + 1] - g[j])) / 1e6 for j in i]
            r[f"N{N}"] = [round(x, 3) for x in roots]
        r["rel_change_pct"] = [round(100 * (b / a - 1), 2) for a, b in zip(r["N1"], r["N4"])] \
            if len(r["N1"]) == len(r["N4"]) else None
        rec[name] = r
    out[f"{B:.3f}"] = rec
    print(B, json.dumps(rec))
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "data", "film_operating.json"), "w"), indent=1)
