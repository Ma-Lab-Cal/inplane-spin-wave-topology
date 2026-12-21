"""Seed-arc radius sweep for the Supplemental Material of Fig. 3 of the Letter (2026-12-09).

For each radius in RADII_NM: arc_opt.Campaign("warc<R>c") and its eval_seed() only, i.e. exactly the step-0 design of the
fig3m inverse-design runs (the quarter arc in the cone basis, binary, legalised as P1_MODE=legal evaluates it), with the
same instrument and launch (LAUNCH=fund, LAUNCH_WAVE=bv|fe from the env). No optimisation. So the Supplemental Material sweep, the first row
of Fig. 3 and the starting point of its second row are one construction.

Pseudo-device for scripts/ipopt/modal_ip.py::campaign: "aseed<bv|fe>" -> out = /vol/ipopt/<tag>/aseed<..>/
  <out>/warc<R>c/{geom.json, seed_eval.json, seed_fields.npz}, <out>/sweep.json (per radius: seed_eval + calibration).
Resumable (radii already in sweep.json are skipped). Locally: python arc_seed_sweep.py aseedbv <outdir>
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "fdopt"))
import ipcore as C  # noqa: E402
import arc_opt as AO  # noqa: E402

log = C.log


class Campaign:
    def __init__(self, name, outdir):
        assert name in ("aseedbv", "aseedfe"), name
        wave = name[len("aseed"):]
        assert os.environ.get("LAUNCH_WAVE", "bv") == wave, f"device {name} but LAUNCH_WAVE={os.environ.get('LAUNCH_WAVE')}"
        assert os.environ.get("LAUNCH") == "fund", "the sweep must use the fig3m launch (LAUNCH=fund)"
        self.name, self.out = name, outdir
        os.makedirs(outdir, exist_ok=True)
        self.commit_cb = None

    def run(self):
        radii = [int(v) for v in os.environ["RADII_NM"].split(",")]
        sp = os.path.join(self.out, "sweep.json")
        res = json.load(open(sp)) if os.path.exists(sp) else {}
        for R in radii:
            dev = f"warc{R}c"
            if dev in res:
                log(f"[arc_seed_sweep] {dev}: done already")
                continue
            t0 = time.time()
            if C.DEV == "cuda":
                torch.cuda.reset_peak_memory_stats()
            d = os.path.join(self.out, dev)
            cp = AO.Campaign(dev, d)
            cp.eval_seed()
            se = json.load(open(os.path.join(d, "seed_eval.json")))
            res[dev] = {"R_nm": R, "launch_wave": os.environ.get("LAUNCH_WAVE"), "mesh": [cp.G.nx, cp.G.ny], **se,
                        "calib": {k: {kk: v.get(kk) for kk in ("P_inc", "P_back_over_P", "dsrc", "bv_k", "purity", "jMS")}
                                  for k, v in cp.calib.items()},
                        "t_total_s": time.time() - t0,
                        "peak_GB": torch.cuda.max_memory_allocated() / 1e9 if C.DEV == "cuda" else None}
            json.dump(res, open(sp + ".tmp", "w"), indent=1, default=float)
            os.replace(sp + ".tmp", sp)
            log(f"[arc_seed_sweep] {dev} {os.environ.get('LAUNCH_WAVE')}: " + " | ".join(
                f"{k}: T_MS {q['T']['MS']:.3f} T_N {q['T']['N']:.3f} R {q['R']:.3f}" for k, q in se["res"].items())
                + f" | {time.time() - t0:.0f}s peak {res[dev]['peak_GB']} GB")
            cp.S.release()
            del cp
            if C.DEV == "cuda":
                torch.cuda.empty_cache()
            if self.commit_cb:
                self.commit_cb()


if __name__ == "__main__":
    Campaign(sys.argv[1], sys.argv[2]).run()
