"""Time-domain (NeuralMag nonlinear LLG) validation of a 150 mT 1:3 fan-out design (scripts/ipopt/ipfan.py), same instrument as
td_ip.py / td_tri.py: identical mesh, material, absorbers (ghost damping included), design and drive masks; the run starts from
the FDFD static equilibrium with the drive switched on at t = 0 (optional raised-cosine ramp); 10-cycle lock-in blocks give the
phasor in the tangent basis, compared with the FDFD solution. Readouts: the optimiser's own (ipfan.Campaign.readout: modal T of
N / E / S, calorimetric T, R), normalised by the FDFD P_inc (FD-P) and by the TD straight-lead reference's (TD-P).
Usage: python td_fan.py <device> <channel, e.g. 6.100> <final_rho.npy> <outdir>   env as td_ip.py (CYCLES 200, REF_CYCLES 200,
       TOL, H0S, RAMP_CYC, BLOCK, SPC, TD_WINS, REF_WIN) + the campaign env (BIAS_T, F0_GHZ, NCH, ...)."""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipcore as C
import ipfan as M
import td_ip as TD
from td_switch import tang, m0_of, rel, cplx_ratio

_f, _i, log = C._f, C._i, C.log
PORTS = M.PORTS


def main(argv=None):
    dev, fch, rho_path, out = (argv or sys.argv[1:])[:4]
    os.makedirs(out, exist_ok=True)
    CYC, RCYC, TOL, H0S = _i("CYCLES", 200), _i("REF_CYCLES", 200), _f("TOL", 1e-7), _f("H0S", 1.0)
    BLK, SPC, CKE = _i("BLOCK", 10), _i("SPC", 8), _i("CKPT", 10)
    tag = f"{dev}_{fch}_h{H0S:g}_tol{TOL:g}"
    Cp = M.Campaign(dev, os.path.join(out, "_fdfd"))
    G, S = Cp.G, Cp.S
    chd = [c for c in G.c["channels"] if c["name"] == fch][0]
    f0 = chd["f0"]
    mc, ms = Cp.masks[fch]
    rho = torch.tensor(np.load(rho_path), dtype=torch.float64, device=C.DEV)
    rho = torch.where(rho >= 0.5, torch.ones_like(rho), torch.full_like(rho, C.EPS))
    with torch.no_grad():
        _, res_fd, st_fd, fields = Cp.evaluate(rho, tol=1e-10, keep_fields=True)
    x_fd = torch.tensor(fields[fch], dtype=torch.complex128, device=C.DEV)
    th = S.eq.solve(rho, th0=torch.tensor(fields["theta"], dtype=torch.float64, device=C.DEV))   # float64 precision
    op = S.ops[f0]
    rr = G.rho_ref
    al, al_ref = op.alpha_of(rho), op.alpha_of(rr)
    th_ref = S.eq.solve(rr, th0=Cp.th_ref)
    S.setup(rr, th_ref)
    with torch.no_grad():
        xr_fd = S.solve(rr, th_ref, f0, (mc, ms), key="tdref", tol=1e-10)
    S.release()
    torch.cuda.empty_cache()
    op.alpha = al          # 2026-11-04 fix: the reference setup left op.alpha = alpha_of(rho_ref) (ghost damping 0.5 over the device's
                           # arms and output leads), which Cp.readout uses for R / calorimetric T (modal T were unaffected)
    P_fd = Cp.P_inc[fch]
    rn, rn_ref = C.node_rho(rho), C.node_rho(rr)
    mat, mat_ref = rn >= 0.5, rn_ref >= 0.5
    log(f"[{tag}] FDFD: {res_fd[fch]}  (P_inc {P_fd:.5e}; it {st_fd[fch].get('fwd_iters')}; equilibrium {Cp.eq_stats})")

    def readout(x, P=None):
        r = Cp.readout(x, rho, chd)
        s = 1.0 if P is None else P_fd / P
        return {"T": {k: float(v) * s for k, v in r["T"].items()}, "R": 1.0 - (1.0 - float(r["R"])) * s,
                "loss": float(r["loss"]) * s, "modes": {k: float(v) * s for k, v in r["modes"].items()}}

    def short(r):
        return " ".join(f"T_{k} {r['T'][k]:.4f}" for k in PORTS) + f" R {r['R']:.4f}"

    P_td, ref_hist = None, []
    if RCYC > 0:
        def on_ref(kb, P, state):
            x = tang(P, th_ref) / H0S
            st_ = state or {"buf": [], "hist": []}
            WD = al_ref * rn_ref * (x[0].abs() ** 2 + x[1].abs() ** 2)
            st_["hist"].append({"cycles": (kb + 1) * BLK, "P_inc": float(WD[G.x_in:].sum()), "rel_fd": rel(x, xr_fd, mat_ref)})
            st_["buf"] = (st_["buf"] + [x.to(torch.complex64).cpu()])[-20:]
            return st_
        R = TD.TDRun("ref_" + tag, rr, al_ref[..., None], m0_of(th_ref), G.bias, mc * H0S, ms * H0S, f0, out, TOL, BLK, SPC)
        log(f"[{tag}] reference: NeuralMag torque of the FDFD equilibrium max|m x h|/|H_b| {TD.torque_report(R.st, G.bias):.2e}")
        sref = R.run(RCYC, on_ref, CKE)
        ref_hist = sref["hist"]
        xr_td = torch.stack(sref["buf"][-(_i("REF_WIN", 20) // BLK):]).mean(0).to(C.DEV).to(torch.complex128)
        P_td = float((al_ref * rn_ref * (xr_td[0].abs() ** 2 + xr_td[1].abs() ** 2))[G.x_in:].sum())
        log(f"[{tag}] TD reference: P_inc {P_td:.5e} (FDFD {P_fd:.5e}, ratio {P_td/P_fd:.5f}); field rel L2 vs FDFD {rel(xr_td, xr_fd, mat_ref):.2e}")
        del R
        torch.cuda.empty_cache()

    def on_dev(kb, P, state):
        x = tang(P, th) / H0S
        st_ = state or {"buf": [], "hist": []}
        prev = st_["buf"][-1].to(C.DEV).to(torch.complex128) if st_["buf"] else None
        rec = {"cycles": (kb + 1) * BLK, "rel_fd": rel(x, x_fd, mat), "rel_prev": rel(x, prev, mat) if prev is not None else None,
               "ro_fdP": readout(x)}
        if P_td:
            rec["ro_tdP"] = readout(x, P_td)
        st_["hist"].append(rec)
        st_["buf"] = (st_["buf"] + [x.to(torch.complex64).cpu()])[-30:]
        if kb % 5 == 4:
            log(f"   [{tag}] {rec['cycles']:5d} cyc: rel L2 vs FDFD {rec['rel_fd']:.3e}  block change {rec['rel_prev'] or 0:.2e}  "
                + short(rec["ro_fdP"]))
        return st_

    t0 = time.time()
    Dr = TD.TDRun("dev_" + tag, rho, al[..., None], m0_of(th), G.bias, mc * H0S, ms * H0S, f0, out, TOL, BLK, SPC)
    log(f"[{tag}] device: NeuralMag torque of the FDFD equilibrium max|m x h|/|H_b| {TD.torque_report(Dr.st, G.bias):.2e}")
    sdev = Dr.run(CYC, on_dev, CKE)
    wall = time.time() - t0
    buf = [b.to(C.DEV).to(torch.complex128) for b in sdev["buf"]]
    win = {}
    for lab, nb in ((f"last{w}", int(w) // BLK) for w in os.environ.get("TD_WINS", "20,100").split(",")):
        if len(buf) >= nb:
            xw = torch.stack(buf[-nb:]).mean(0)
            win[lab] = {"rel_fd": rel(xw, x_fd, mat), "ratio": cplx_ratio(xw, x_fd, mat), "ro_fdP": readout(xw),
                        "ro_tdP": readout(xw, P_td) if P_td else None}
    np.save(os.path.join(out, f"x_td_last20_{tag}.npy"), torch.stack(buf[-2:]).mean(0).cpu().numpy().astype(np.complex64))
    np.save(os.path.join(out, f"x_fd_{tag}.npy"), x_fd.cpu().numpy().astype(np.complex64))
    np.save(os.path.join(out, f"theta_{tag}.npy"), th.cpu().numpy().astype(np.float32))
    resj = {"tag": tag, "device": dev, "channel": fch, "f0": f0, "cycles": CYC, "ref_cycles": RCYC, "tol": TOL, "h0_scale": H0S,
            "nx": G.nx, "ny": G.ny, "wall_dev_s": wall, "fdfd": {"res": res_fd[fch], "P_inc": P_fd},
            "td_ref": {"P_inc": P_td, "hist": ref_hist}, "hist": sdev["hist"], "windows": win}
    json.dump(resj, open(os.path.join(out, f"td_{tag}.json"), "w"), indent=1, default=float)
    log(f"[{tag}] DONE: FDFD {res_fd[fch]}")
    for k, v in win.items():
        log(f"   window {k}: rel L2 {v['rel_fd']:.3e} ratio {v['ratio']}  TD-P {short(v['ro_tdP']) if v['ro_tdP'] else None}  "
            f"FD-P {short(v['ro_fdP'])}")


if __name__ == "__main__":
    main()
