"""FDFD spectral response of an in-plane bend design, of the 1:3 cross junction (device fan*, scripts/ipopt/ipfan.py), of the
valve (device vl*, scripts/ipopt/ipvalve.py: both field states per frequency), or of the low-field 1:3 splitter
(device tri*, scripts/ipopt/iptri.py: modal T_BV and calorimetric T of N / E / S). At every frequency the instrument is rebuilt exactly as in the optimiser (scripts/ipopt/ipbend.py): pure-BV launch calibrated on the
straight-lead reference at that frequency, P_inc from it, MSSW-lead modal basis from the auxiliary straight lead; then the
design is solved and read out: T_MS (fundamental MSSW mode), all modal T, calorimetric T_N, R, loss. Points where the BV lead
is not two-wave (outside its band) are recorded as invalid. Resume-safe (JSON after every frequency).
Usage: python spectrum_ip.py <device> <final_rho.npy> <out.json>   env FREQS ('a:b:d+...' GHz), SHARD (i/n), campaign env."""
import json, os, sys, time, traceback
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipcore as C
import ipbend as IB
import iptri as IT


def grid(spec):
    out = []
    for part in spec.split("+"):
        if ":" in part:
            a, b, d = (float(v) for v in part.split(":"))
            out += [round(a + i * d, 6) for i in range(int(round((b - a) / d)) + 1)]
        else:
            out.append(float(part))
    return sorted(set(out))


def main(dev, rho_path, out):
    res = json.load(open(out)) if os.path.exists(out) else {}
    fs = grid(os.environ.get("FREQS", "5.90:6.34:0.02"))
    i, n = (int(v) for v in os.environ.get("SHARD", "0/1").split("/"))
    fs = fs[i::n]
    rho = None
    if dev.startswith("fan"):                         # 1:3 cross junction (scripts/ipopt/ipfan.py), one state
        import ipfan as mod
    else:
        mod = IT if dev.startswith(("tri", "lfb")) else IB
    multi = dev.startswith("vl")                      # two field states per frequency
    for f in fs:
        key = f"{f:.4f}"
        if key in res:
            continue
        t0 = time.time()
        os.environ["F0_GHZ"] = f"{f}"; os.environ["NCH"] = "1"
        try:
            Cp = mod.Campaign(dev, os.path.join(os.path.dirname(os.path.abspath(out)), "_spec"))
            if rho is None:
                rho = torch.tensor(np.load(rho_path), dtype=torch.float64, device=C.DEV)
                rho = torch.where(rho >= 0.5, torch.ones_like(rho), torch.full_like(rho, C.EPS))
            with torch.no_grad():
                _, r, st, _ = Cp.evaluate(rho, tol=1e-10)
            keep = ("P_inc", "bv_k", "purity", "out_modes", "out_info", "dsrc")
            if multi:                                 # one record per field state
                rec = {"f_GHz": f, "valid": True, "eq": Cp.eq_stats, "calib_E": Cp.calib.get("E"),
                       **{ch.split("_")[0]: {**r[ch], "iters": st[ch].get("fwd_iters"),
                                             "calib": {k: v for k, v in Cp.calib[ch].items() if k in keep}} for ch in r}}
            else:
                ch = list(r)[0]
                rec = {"f_GHz": f, **r[ch], "iters": st[ch].get("fwd_iters"), "eq": Cp.eq_stats, "valid": True,
                       "calib": {k: v for k, v in Cp.calib[ch].items() if k in keep}}
            del Cp
        except AssertionError as e:                   # outside the two-wave BV band
            rec = {"f_GHz": f, "valid": False, "why": str(e)}
        except Exception:
            rec = {"f_GHz": f, "valid": False, "why": traceback.format_exc()[-800:]}
        rec["t_s"] = round(time.time() - t0, 1)
        res[key] = rec
        json.dump(res, open(out + ".tmp", "w"), indent=1, default=float)
        os.replace(out + ".tmp", out)
        def line(q):
            return (" ".join(f"T_{k} {v:.4f}" for k, v in q["T"].items()) + f" R {q['R']:.4f} loss {q['loss']:.4f} "
                    f"modes {{{', '.join(f'{k}: {v:.3f}' for k, v in q['modes'].items())}}}")
        msg = (f"invalid ({rec['why'][:120]})" if not rec["valid"] else
               " || ".join(f"{s_}: {line(rec[s_])}" for s_ in rec if isinstance(rec[s_], dict) and "T" in rec[s_]) if multi else line(rec))
        C.log(f"[spec-ip] {key} GHz: {msg} | {rec['t_s']} s")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(*sys.argv[1:4])
