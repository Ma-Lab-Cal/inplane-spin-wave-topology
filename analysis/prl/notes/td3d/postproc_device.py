"""Summarize the thickness-resolved time-domain check of the 150-mT bend (runs/ipopt/ipr8; td3d.py outputs in
runs/paper/td3d/bend150/) -> data/device_checks.json (Supplemental Material Sec. S5).

Edge pair = output-lead modes with edge_frac > 0.5 of the bend151 calibration: S0 + A4 at 150 mT
(runs/paper/bendmap/basis_6.100_150mT.pt).
Thickness-resolved time domain (td3d.py, NZ = 10, abrupt switch-on, 200 cycles): as in the 2D validations (td_ip.py), the
device is normalized by the 3D reference guide over the same cycle window, T_N = <D_N,dev>/<D_in,ref>, R = 1 - <D_in,dev>/<D_in,ref>,
for the last 20 and last 100 cycles (10-cycle blocks); the modal split (last 20 cycles, 2D output basis on the
thickness-averaged field) gives T_fund = T_N(last 20) x MS share of the modal power.
Usage: python3 postproc_device.py"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
MOD = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "runs", "paper", "td3d"))
EDGE = {150: ("S0", "A4")}
CHS = ("6.080", "6.100", "6.120")


def J(*p):
    f = os.path.join(MOD, *p)
    return json.load(open(f)) if os.path.exists(f) else None


def ro(r, B):
    """readout dict of one channel -> compact numbers"""
    m = r.get("modes", {})
    e = sum(v for k, v in m.items() if k in EDGE[B])
    return dict(T_fund=r["T"]["MS"], T_edge=e, T_N=r["T"]["N"], R=r["R"], other=max(r["T"]["N"] - r["T"]["MS"] - e, 0.0))


def td_eval(ref, r, B):
    """one time-domain device item normalized by its reference item (same mesh, same NZ)"""
    if not (ref and ref.get("done") and r and r.get("done")):
        return None
    rh = {h["cycles"]: h["D_in"] for h in ref["hist"]}
    dh = {h["cycles"]: h for h in r["hist"]}
    cyc = sorted(c for c in dh if c in rh)
    win = {}
    for w in (20, 100):
        cs = [c for c in cyc if c > cyc[-1] - w]
        Pin = sum(rh[c] for c in cs) / len(cs)
        win[f"last{w}"] = dict(T_N=sum(dh[c]["D_N"] for c in cs) / len(cs) / Pin, R=1 - sum(dh[c]["D_in"] for c in cs) / len(cs) / Pin)
    pm = r["dev"]["modal_power"]
    tot = sum(pm.values())
    sh_f = pm.get("MS", 0) / tot
    sh_e = sum(v for k, v in pm.items() if k in EDGE[B]) / tot
    # bounds on channel powers: the 2D output modes capture only part of the output in 3D; lower bound = the channel's
    # modal power, upper bound = T_N minus every other captured channel (last 20 cycles, same-mesh reference power)
    RF2 = r.get("refine", 1) ** 2
    cs20 = [c for c in cyc if c > cyc[-1] - 20]
    P20 = sum(rh[c] for c in cs20) / len(cs20) / RF2
    e_ = sum(v for k, v in pm.items() if k in EDGE[B])
    bounds = dict(fund=[pm.get("MS", 0) / P20, win["last20"]["T_N"] - (tot - pm.get("MS", 0)) / P20],
                  edge=[e_ / P20, win["last20"]["T_N"] - (tot - e_) / P20])
    # settling at the 200-cycle end: relative change of the device's D_in and D_N between the block ending 50 cycles
    # before the end and the last block (reference-lead noise excluded by using the device sums only)
    c0 = min(cyc, key=lambda c: abs(c - (cyc[-1] - 50)))
    drift50 = {q: dh[cyc[-1]][q] / dh[c0][q] - 1 for q in ("D_in", "D_N") if dh[c0][q] > 0}
    fd = ro(r["fdfd_2d"], B) if r.get("fdfd_2d") and "T" in r["fdfd_2d"] else r.get("fdfd_2d")
    prof = r["dev"].get("out_thickness_profile", [])
    return dict(fdfd_2d=fd, td3d=dict(T_fund=win["last20"]["T_N"] * sh_f, T_edge=win["last20"]["T_N"] * sh_e, **win),
                modal_share=dict(fund=sh_f, edge=sh_e), bounds=bounds, drift50=drift50, capture=tot * r.get("refine", 1) ** 2 / r["dev"]["D_N"] if r["dev"]["D_N"] else None,   # fine-node sums carry RF^2 more nodes
                thickness_profile_minmax=[min(prof), max(prof)] if len(prof) > 1 else None,
                relax={k: v for k, v in r["relax"].items() if k != "hist"}, cycles=r["cycles"], NZ=r.get("NZ"), refine=r.get("refine", 1),
                ref_D_in_over_P2d=sum(rh[c] for c in sorted(rh)[-2:]) / 2 / ref["P_inc_2d"])


def td3d(B):
    ref = J(f"bend{B}", f"td3d_REF{B}.json")
    if not (ref and ref.get("done")):
        return None
    out = {}
    for lab in ("opt",):
        r = J(f"bend{B}", f"td3d_{lab}{B}.json")
        e = td_eval(ref, r, B)
        if e:
            out[lab] = e
    out["_ref"] = dict(P_inc_2d=ref["P_inc_2d"], lead_waves=ref["ref"]["lead_waves"], relax={k: v for k, v in ref["relax"].items() if k != "hist"})
    return out


if __name__ == "__main__":
    res = {}
    res["td3d150"] = td3d(150)
    json.dump(res, open(os.path.join(HERE, "data", "device_checks.json"), "w"), indent=1, default=float)
    for k, v in res.items():
        print(k, "missing" if v is None else "ok")
