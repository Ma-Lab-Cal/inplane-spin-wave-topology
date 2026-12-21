"""Frequency axis of the validity map (2026-12-08): the same tracking as validity_map.py for the 350 x 100
nm guide at 65/110/150 mT over the operating frequency (backward inputs at fractions 0.2-0.8 of the band-0 window
[f_min, f_c]; forward inputs at f_c + 0.05..1.0 GHz), plus the wide-guide limit (2000 x 100 nm, forward input at f_c + 0.3
GHz, 150 mT) and the 6.10-GHz operating point at each field.
Usage: OMP_NUM_THREADS=1 python validity_freq.py [nproc]  -> data/validity_freq.json"""
import json, os, sys, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmt  # noqa: E402
import validity_map as V  # noqa: E402


def job(a):
    w, d, B, mode, x = a
    t0 = time.time()
    S = cmt.make_strip(B, w, d, 0.0, 2e-4)
    fc, fmin, kmin = V.band0_extremes(S)
    if mode == "bv":
        f = round(fmin + x * (fc - fmin), 4)
    elif mode == "fw":
        f = round(fc + x, 4)
    else:
        f = x
    rule = "bv" if f < fc else "fw"
    r = V.track(w, d, B, f, rule)
    r.update(f_c=fc, f_min=fmin, k_min=kmin / 1e6, mode=mode, x=x, t_s=round(time.time() - t0, 1))
    print(w, d, B, mode, x, f, r["cls"], r.get("psi_end"), round(r.get("edge_end", -1), 2), flush=True)
    return r


if __name__ == "__main__":
    npr = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    cases = [(350, 100, B, "bv", x) for B in V.BS for x in (0.2, 0.4, 0.8)]
    cases += [(350, 100, B, "fw", x) for B in V.BS for x in (0.05, 0.15, 0.6, 1.0)]
    cases += [(350, 100, B, "abs", 6.1) for B in V.BS]
    cases += [(2000, 100, 0.150, "fw", 0.3), (2000, 100, 0.110, "fw", 0.3)]
    with Pool(npr) as pool:
        res = pool.map(job, cases[::-1], chunksize=1)
    json.dump(res, open(os.path.join(HERE, "data", "validity_freq.json"), "w"), indent=1, default=float)
