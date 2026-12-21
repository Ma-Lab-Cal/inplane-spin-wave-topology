"""Summary of the time-domain validation of the six Fig. 3 bends (runs/paper/fig3m/td/<wave>_<R>/td_*.json, td_arc.py).
Frequency domain = the mask re-evaluated by td_ip.main (tol 1e-10); time domain = lock-in phasor averaged over the last 20
cycles (and the last 100), powers normalised by the frequency-domain incident power (ro_fdP, as the earlier validations) and by
the time-domain reference lead (ro_tdP). Edge pair / other split by the output-mode labels of the campaign (edge_frac > 0.5).
Writes summary.json and prints a table.  Run: python3 runs/paper/fig3m/td/summarize.py"""
import glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__))


def split(modes, labels):
    e = f = o = 0.0
    for lab, v in modes.items():
        if lab == "MS":
            f += v
        elif labels[int(lab[1:])]["edge_frac"] > 0.5:
            e += v
        else:
            o += v
    return dict(T_fund=f, T_edge=e, other=o)


def row(ro, labels):
    return {**split(ro["modes"], labels), "R": ro["R"], "T_N": ro["T"]["N"]}


out = {}
for w in ("bv", "fe"):
    for R in (1005, 2005, 3005):
        d = os.path.join(HERE, f"{w}_{R}")
        js = glob.glob(os.path.join(d, "td_*.json"))
        if not js:
            continue
        t = json.load(open(js[0]))
        labels = json.load(open(os.path.join(d, "geom.json")))["calib"]["6.100"]["out_modes"]
        run = json.load(open(os.path.join(HERE, "..", f"f3m{w}", f"warc{R}c", "final.json")))["res"]["6.100"]
        h = t["hist"]
        s = {"cycles": t["cycles"], "ref_cycles": t["ref_cycles"], "wall_dev_s": t["wall_dev_s"], "mesh": [t["nx"], t["ny"]],
             "fd_run": row(run, labels), "fd": row(t["fdfd"]["res"], labels),
             "P_ref_td_over_fd": t["td_ref"]["P_inc"] / t["fdfd"]["P_inc"], "ref_rel_fd_last": t["td_ref"]["hist"][-1]["rel_fd"],
             "td": {k: {"L2": v["rel_fd"], "ratio": v["ratio"], "fdP": row(v["ro_fdP"], labels),
                        "tdP": row(v["ro_tdP"], labels) if v["ro_tdP"] else None} for k, v in t["windows"].items()},
             "hist": [{"cycles": r["cycles"], "L2": r["rel_fd"], "change": r["rel_prev"], **row(r["ro_fdP"], labels)} for r in h]}
        out[f"{w}_{R}"] = s
json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
f3 = lambda x: f"{x:7.4f}"
print("device    | FD: T_fund  edge   other   R     | TD last20 (FD-normalised): T_fund edge other R | L2 last20 | last100 T_fund R L2 | "
      "block change | P_ref TD/FD")
for k, s in out.items():
    a, b, c = s["fd"], s["td"]["last20"]["fdP"], s["td"].get("last100", {}).get("fdP")
    print(f"{k:9s} | {f3(a['T_fund'])}{f3(a['T_edge'])}{f3(a['other'])}{f3(a['R'])} | {f3(b['T_fund'])}{f3(b['T_edge'])}{f3(b['other'])}"
          f"{f3(b['R'])} | {s['td']['last20']['L2']:.4f} | " + (f"{f3(c['T_fund'])}{f3(c['R'])} {s['td']['last100']['L2']:.4f}" if c else "-")
          + f" | {s['hist'][-1]['change']:.2e} | {s['P_ref_td_over_fd']:.5f}")
    print("            T_fund by 100 cycles: " + " ".join(f"{r['cycles']}:{r['T_fund']:.4f}" for r in s["hist"] if r["cycles"] % 100 == 0)
          + "   L2: " + " ".join(f"{r['L2']:.3f}" for r in s["hist"] if r["cycles"] % 100 == 0))
