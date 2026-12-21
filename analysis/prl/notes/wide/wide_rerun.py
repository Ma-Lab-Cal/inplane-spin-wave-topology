"""Wide-guide forward cases rerun with the pair k-continuity fallback of validity_map.track (2026-12-08; 'tracking lost'
in the 1000/2000-nm guides was a degenerate-eigenvector artefact): 1000 nm x
d = 20/50/100/200 nm x 65/110/150 mT and 2000 x 100 nm at 110/150 mT, forward input at f_c + 0.3 GHz; plus the three
350 x 100 nm cases as a regression check. 0.25-deg steps. -> data/validity_wide2.json
With the degenerate-pair treatment of cmt.forward_modes (both pair vectors from one decomposition).
Usage: VM_DPSI=0.25 OMP_NUM_THREADS=1 python3 wide_rerun.py [nproc]"""
import json, os, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validity_freq as VF  # noqa: E402

if __name__ == "__main__":
    npr = int(sys.argv[1]) if len(sys.argv) > 1 else 17
    cases = [(2000, 100, 0.150, "fw", 0.3), (2000, 100, 0.110, "fw", 0.3)]
    cases += [(1000, d, B, "fw", 0.3) for d in (100, 200, 50, 20) for B in (0.150, 0.110, 0.065)]
    cases += [(350, 100, B, "fw", 0.3) for B in (0.150, 0.110, 0.065)]
    with Pool(npr) as pool:
        res = pool.map(VF.job, cases, chunksize=1)
    json.dump(res, open(os.path.join(HERE, "data", "validity_wide2.json"), "w"), indent=1, default=float)
    print("done", flush=True)
