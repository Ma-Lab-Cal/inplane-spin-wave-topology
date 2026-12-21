"""1:3 fan-out baselines (2026-11-03, before the run's pre-declaration): on the calibrated fan instrument (ipfan.py) evaluate,
at all channels,
  bend    the delivered in-plane bend ipr8 (runs/ipopt/ipr8/bend151/final_rho.npy: its 151 x 151 region + DRC band) on this mesh
          with the W and N leads only (no E / S lead): T_N must reproduce ipr8's T_MS (.856/.884/.872) -> instrument check
          (shorter N lead, 150-cell pads, modal window 0.6-1.4 um instead of 1.0-2.4 um);
  bendS   the exact mirror image of `bend` (S lead only): T_S(bendS) must equal T_N(bend) to solver tolerance -> S readout;
  bendF   ipr8's region with all three fan leads attached (E and S end at the region faces as stubs);
  seed    the arcX seed (legal, as the run sees it at step 0);
  straight the W -> E guide alone (E ceiling over this region length);
Writes <out>.json and <out>.npz (masks, |m|^2 maps of the centre channel).
Usage: python fan_baseline.py <device> <out> [ipr8 final_rho.npy]   campaign env."""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fdopt"))
import ipcore as C  # noqa: E402
import ipfan as M  # noqa: E402

IPR8 = dict(dlo_x=410, dlo_y=20, SX=151, SY=151)          # runs/ipopt/ipr8/bend151/geom.json
BAND = 12                                                 # cells of ipr8's mask kept around its region (DRC band, < margin_S 20)


def main(dev, out, bend_path=None):
    Cp = M.Campaign(dev, os.path.join(os.path.dirname(os.path.abspath(out)), "_fanbase"))
    D, G = Cp.D, Cp.G
    beta = C._f("BETA1", 32.0)
    tol = C._f("BASE_TOL", 1e-10)
    res = json.load(open(out + ".json")) if os.path.exists(out + ".json") else {}
    res["calib"] = {k: {kk: v[kk] for kk in ("P_inc", "bv_k") if kk in v} for k, v in Cp.calib.items()}
    res["calibE"] = {k: {kk: v[kk] for kk in ("ref_T_BV", "ref_T_E", "ref_EX_share")} for k, v in Cp.calibE.items()}

    def save():
        json.dump(res, open(out + ".json.tmp", "w"), indent=1, default=float)
        os.replace(out + ".json.tmp", out + ".json")

    nx, ny = G.nx, G.ny
    lo, hi = G.out_x["N"]
    a, b = G.in_y
    rho = {}
    with torch.no_grad():
        rho["seed"] = D.density(D.seed(), "legal", beta).detach().clone()
        st = torch.zeros((nx, ny), dtype=torch.float64, device=C.DEV)
        st[:, a:b] = 1.0
        rho["straight"] = st
        if bend_path and os.path.exists(bend_path) and G.c["SX"] == IPR8["SX"]:
            r8 = np.load(bend_path)
            blk = r8[IPR8["dlo_x"] - BAND:IPR8["dlo_x"] + IPR8["SX"] + BAND, IPR8["dlo_y"] - BAND:IPR8["dlo_y"] + IPR8["SY"] + BAND]
            bend = torch.zeros((nx, ny), dtype=torch.float64, device=C.DEV)
            bend[:G.dlo_x, a:b] = 1.0                      # W lead
            bend[lo:hi, G.dhi_y:] = 1.0                    # N lead
            bend[G.dlo_x - BAND:G.dhi_x + BAND, G.dlo_y - BAND:G.dhi_y + BAND] = torch.tensor((blk >= 0.5).astype(np.float64), device=C.DEV)
            rho["bend"] = bend
            rho["bendS"] = bend.flip(1).clone()
            rho["bendF"] = torch.maximum(bend, G.fixed_solid)
            res["bend_source"] = {"path": bend_path, "band": BAND, "ipr8_region": IPR8,
                                  "region_cells_solid": int((blk[BAND:-BAND, BAND:-BAND] >= 0.5).sum())}
    for k in ("straight", "bend", "bendS", "bendF"):     # hand-built masks: void at the EPS floor, as every design density
        if k in rho:
            rho[k] = rho[k].clamp(min=C.EPS)
    bm = {k: (v >= 0.5).cpu().numpy() for k, v in rho.items()}
    res["viol"] = {k: int(D.viol(v)) for k, v in bm.items()}
    res["mirror_asym_cells"] = {k: int((v != v[:, ::-1]).sum()) for k, v in bm.items()}
    C.log(f"[fanbase] masks: viol {res['viol']}, mirror-asymmetric cells {res['mirror_asym_cells']}")
    maps = {}
    f0 = f"{C._f('F0_GHZ', 6.1):.3f}"
    for k in ("bend", "bendS", "seed", "straight", "bendF"):
        if k not in rho or k in res.get("evals", {}):
            continue
        t0 = time.time()
        with torch.no_grad():
            J, r, st_, fields = Cp.evaluate(rho[k], want_grad=False, tol=tol, keep_fields=True)
        res.setdefault("evals", {})[k] = {"J": float(J), "res": r, "eq": {kk: vv for kk, vv in Cp.eq_stats.items() if np.isscalar(vv)},
                                          "gmres_its": {ch: s_.get("fwd_iters") for ch, s_ in st_.items()},
                                          "t_s": round(time.time() - t0, 1)}
        if f0 in fields:
            maps[f"{k}_{f0}"] = (np.abs(fields[f0]) ** 2).sum(0).astype(np.float32)
        line = " | ".join(f"{ch}: N {q['T']['N']:.3f} ({q['T']['Nc']:.3f}) E {q['T']['E']:.3f} ({q['T']['Ec']:.3f}) S {q['T']['S']:.3f} "
                          f"({q['T']['Sc']:.3f}) R {q['R']:.3f} loss {q['loss']:.3f}" for ch, q in r.items())
        C.log(f"[fanbase] {k}: J {float(J):.4f} ({res['evals'][k]['t_s']:.0f}s) {line}   [modal (calorimetric)]")
        save()
    ev = res["evals"]
    if "bend" in ev and "bendS" in ev:
        d = {ch: {"TN(bend)-TS(bendS)": ev["bend"]["res"][ch]["T"]["N"] - ev["bendS"]["res"][ch]["T"]["S"],
                  "TS(bend)-TN(bendS)": ev["bend"]["res"][ch]["T"]["S"] - ev["bendS"]["res"][ch]["T"]["N"],
                  "TNc(bend)-TSc(bendS)": ev["bend"]["res"][ch]["T"]["Nc"] - ev["bendS"]["res"][ch]["T"]["Sc"],
                  "R(bend)-R(bendS)": ev["bend"]["res"][ch]["R"] - ev["bendS"]["res"][ch]["R"]} for ch in ev["bend"]["res"]}
        res["mirror_check"] = d
        res["max_mirror_error"] = max(abs(v) for q in d.values() for v in q.values())
        C.log(f"[fanbase] mirror check (bend vs bendS): max |difference| {res['max_mirror_error']:.2e}")
    if "seed" in ev:
        res["seed_NS_diff"] = max(abs(q["T"]["N"] - q["T"]["S"]) for q in ev["seed"]["res"].values())
        C.log(f"[fanbase] symmetric seed: max |T_N - T_S| {res['seed_NS_diff']:.2e}")
    save()
    np.savez_compressed(out + ".npz", **{f"mask_{k}": v.astype(np.uint8) for k, v in bm.items()}, **maps)
    C.log("[fanbase] done")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
