"""Where the band-order argument holds and where it fails (2026-12-08). Strip solver (scripts/regime/strip.py,
single layer, Newton equilibrium per angle) over width w, thickness d, field B and two operating frequencies per (w, d, B):
  f_bv = f_min + 0.6 (f_c - f_min)   on the backward branch of band 0 at psi = 0 (f_c = band-0 frequency at k = 0, the
                                     backward-wave cutoff; f_min = band-0 minimum), and
  f_fw = f_c + 0.3 GHz               above the cutoff, where band 0 carries only the forward exchange wave.
For each case the input is the band-0 wave with the largest single-antinode share S1 at psi = 0 (the backward wave at f_bv,
the forward wave at f_fw), followed at fixed frequency in 0.5-deg steps by overlap tracking in the flux metric
(cmt.forward_modes, Hungarian assignment; a wave that reaches a band extremum leaves the forward set = turning point).
Recorded: equilibrium stability and saturation at every angle (max |theta - psi| across the guide), the angle where the input
wave terminates (turning point), the character of the tracked wave at 90 deg (edge fraction, S1), the frequency-ordered band
0 at 90 deg at the endpoint k, and the 90-deg fundamental (largest S1).
Classes: 'edge' (tracked wave ends with edge fraction > 0.5), 'fundamental' (ends in the 90-deg mode of largest S1, edge
fraction < 0.5), 'other', 'turning point' (terminates before 90 deg), 'unstable'.
Usage: OMP_NUM_THREADS=1 python validity_map.py [nproc]  -> data/validity_map.json"""
import json, math, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmt  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

WS = (200, 350, 500, 1000)
DS = (20, 50, 100, 200)
BS = (0.065, 0.110, 0.150)
DPSI = float(os.environ.get('VM_DPSI', '0.5'))
VG_TP = 60.0                                   # m/s
DK_PAIR = float(os.environ.get('VM_DKPAIR', '0.05e6'))   # 1/m
DK_CONT, DK_SEP = 0.5e6, 2.0e6                 # 1/m: pair k-continuity fallback (per step) and required gap to other modes


def band0_extremes(S, kmax=60e6, nk=241):
    kx = np.linspace(0, kmax, nk)
    F = S.bands(kx, 1)[:, 0]
    return float(F[0]), float(F.min()), float(kx[int(np.argmin(F))])


def track(w, d, B, f, rule):
    rec = dict(w=w, d=d, B=B, f=f, rule=rule)
    psis = np.arange(0, 90 + 1e-9, DPSI)
    prev, cur_i, tilt, stable, pair = None, None, 0.0, True, None
    for p in psis:
        S = cmt.make_strip(B, w, d, float(p), 2e-4)
        stable &= bool(S.info["stable"])
        tilt = max(tilt, float(np.degrees(np.abs(S.th - math.radians(p))).max()))
        ms = cmt.forward_modes(S, f, kmax=90e6, nk=361, nb=12)
        if prev is None:
            cand = [j for j, m in enumerate(ms) if m["band"] == 0 and ((m["k"] < 0) if rule == "bv" else (m["k"] > 0))]
            if not cand:
                rec.update(cls="no input", stable=stable)
                return rec
            cur_i = max(cand, key=lambda j: ms[j]["S1"])
            rec.update(k_in=ms[cur_i]["k"] / 1e6, S1_in=ms[cur_i]["S1"])
        else:
            Ov = np.array([[abs(np.vdot(m["x"], cmt.Dmat(S, m["k"], o["k"]) @ o["x"])) for o in prev] for m in ms]) if ms else np.zeros((0, len(prev)))
            if Ov.size == 0:
                rec.update(cls="turning point", psi_end=float(p)); break
            r, c = linear_sum_assignment(-Ov)
            mt = {int(cc): int(rr) for rr, cc in zip(r, c) if Ov[rr, cc] > 0.3}
            # 2026-12-08 subspace tracking: once the wave is in a near-degenerate pair (|dk| < DK_PAIR; the edge pair of wide
            # guides is exactly degenerate, and single-vector overlaps are then arbitrary), follow the two-dimensional
            # subspace: the two new modes with the largest summed squared overlap with the pair
            if pair is None:
                part = [j for j in range(len(prev)) if j != cur_i and abs(prev[j]["k"] - prev[cur_i]["k"]) < DK_PAIR
                        and prev[j]["edge"] > 0.5 and prev[cur_i]["edge"] > 0.5]
                if part:
                    pair = [cur_i, part[0]]
                    rec.setdefault("pair_from_psi", float(p))
            if pair is not None:
                sw = (Ov[:, pair] ** 2).sum(1)
                top = [int(j) for j in np.argsort(-sw)[:2]]
                if sw[top[0]] < 0.3 or len(top) < 2:
                    # 2026-12-08 (2): the exactly degenerate edge pair of wide guides can come back from the (non-Hermitian,
                    # alpha > 0) eigensolver as one direction twice, so its overlaps with the previous pair fail although the
                    # pair continues smoothly. Fall back to k-continuity where it is unambiguous: exactly two
                    # edge-localized modes within DK_CONT of the previous pair wavenumber, every other mode beyond DK_SEP.
                    kp = float(np.mean([prev[j]["k"] for j in pair]))
                    near = [j for j, q in enumerate(ms) if abs(q["k"] - kp) < DK_CONT]
                    if (len(near) == 2 and all(ms[j]["edge"] > 0.5 for j in near)
                            and all(abs(q["k"] - kp) > DK_SEP for j, q in enumerate(ms) if j not in near)):
                        rec["kcont_steps"] = rec.get("kcont_steps", 0) + 1
                        rec.setdefault("kcont_from_psi", float(p))
                        pair, cur_i, prev = near, near[0], ms
                        continue
                    rec.update(cls="tracking lost", psi_end=float(p), subspace=True)
                    break
                rec["pair_weight_min"] = min(rec.get("pair_weight_min", 2.0), float(sw[top].sum()))
                pair = top
                cur_i = top[0]
                prev = ms
                continue
            if cur_i not in mt:
                # 2026-12-08: a turning point only if the wave was slowing down (|v_g| < VG_TP at the last angle);
                # otherwise the overlap tracking lost it among near-degenerate modes (identification limit)
                vlast = abs(prev[cur_i]["vg"])
                best = float(Ov[:, cur_i].max()) if Ov.size else 0.0
                bnd = prev[cur_i]["band"]
                vanished = sum(q["band"] == bnd for q in ms) < sum(q["band"] == bnd for q in prev)   # a root of its band left
                rec.update(cls="turning point" if (vanished or vlast < VG_TP) else "tracking lost", psi_end=float(p),
                           vg_last=vlast, best_overlap=best, band_root_vanished=bool(vanished))
                break
            cur_i = mt[cur_i]
        prev = ms
    rec.update(stable=stable, max_tilt_deg=tilt)
    if "cls" in rec:
        return rec
    m = prev[cur_i]
    if pair is not None:                               # report the subspace: mean edge fraction, max S1 of the pair
        m = dict(m)
        m["edge"] = float(np.mean([prev[j]["edge"] for j in pair]))
        m["S1"] = float(max(prev[j]["S1"] for j in pair))
        rec["pair_end_k"] = [prev[j]["k"] / 1e6 for j in pair]
    jf = int(np.argmax([q["S1"] for q in prev]))
    b0 = [q for q in prev if q["band"] == 0]
    rec.update(k_end=m["k"] / 1e6, band_end=m["band"], S1_end=m["S1"], edge_end=m["edge"], fund90_band=prev[jf]["band"],
               fund90_S1=prev[jf]["S1"], fund90_k=prev[jf]["k"] / 1e6, band0_90_edge=(b0[0]["edge"] if b0 else None),
               n_modes_90=len(prev))
    if not stable:
        rec["cls"] = "unstable"
    elif m["edge"] > 0.5:
        rec["cls"] = "edge"
    elif cur_i == jf:
        rec["cls"] = "fundamental"
    else:
        rec["cls"] = "other"
    return rec


def job(args):
    w, d, B = args
    t0 = time.time()
    S = cmt.make_strip(B, w, d, 0.0, 2e-4)
    fc, fmin, kmin = band0_extremes(S)
    out = []
    rules = os.environ.get("VM_RULES", "bv,fw").split(",")
    if fc - fmin > 0.02 and "bv" in rules:
        out.append(track(w, d, B, round(fmin + 0.6 * (fc - fmin), 4), "bv"))
    if "fw" in rules:
        out.append(track(w, d, B, round(fc + 0.3, 4), "fw"))
    for r in out:
        r.update(f_c=fc, f_min=fmin, k_min=kmin / 1e6, t_s=round(time.time() - t0, 1))
    print(w, d, B, [(r["rule"], r["f"], r["cls"], r.get("psi_end"), round(r.get("edge_end", -1), 2)) for r in out], flush=True)
    return out


if __name__ == "__main__":
    npr = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    ws = [int(v) for v in os.environ["VM_WS"].split(",")] if "VM_WS" in os.environ else WS
    cases = [(w, d, B) for w in ws for d in DS for B in BS]
    with Pool(npr) as pool:
        res = pool.map(job, cases, chunksize=1)
    flat = [r for rr in res for r in rr]
    json.dump(flat, open(os.path.join(HERE, "data", os.environ.get("VM_OUT", "validity_map.json")), "w"), indent=1, default=float)
