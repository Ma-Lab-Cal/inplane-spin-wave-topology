"""Time-domain (NeuralMag nonlinear LLG) validation of the arc-seeded bends of Fig. 3 of the Letter (devices warc<R_nm>c, runs/paper/fig3m).

td_ip.py unchanged, with the campaign of scripts/ipopt/arc_opt.py in place of ipbend.Campaign: the same instrument as the
optimisation run (mesh, material, pad and ghost damping, two-source pure launch selected by LAUNCH=fund / LAUNCH_WAVE=bv|fe,
output-lead mode basis, readout regions). td_ip.main then evaluates the mask in the frequency domain (tol 1e-10), starts the
nonlinear LLG from the frequency-domain equilibrium with the drive ramped on, and compares 10-cycle lock-in phasors with the
frequency-domain field. The json it writes carries the modal transmissions of every output mode; the edge pair / fundamental
/ other split of Fig. 3 follows from the output-mode labels of the campaign's geom.json (runs/paper/fig3m/td/summarize.py).

Usage: python td_arc.py warc<R>c <channel> <final_rho.npy> <outdir>     env as td_ip.py + the campaign env of the run
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "fdopt"))
import arc_opt  # noqa: E402
import td_ip  # noqa: E402


class _Arc:                     # td_ip.main only uses IB.Campaign
    Campaign = arc_opt.Campaign


td_ip.IB = _Arc

if __name__ == "__main__":
    td_ip.main()
