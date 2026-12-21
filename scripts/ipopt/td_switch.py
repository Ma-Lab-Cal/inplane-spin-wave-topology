"""Time-domain (NeuralMag nonlinear LLG) check of a field-switched design (scripts/ipopt/ipswitch.py) in one field
state; td_fan.py imports its helpers. Same instrument as td_ip.py (the bend's): identical mesh, material, absorbers (ghost damping included), design and
drive masks; the run starts from the FDFD static equilibrium of that state with the drive switched on at t = 0 (optional
raised-cosine ramp); 10-cycle lock-in blocks give the phasor in the tangent basis, compared with the FDFD solution.
On state: the strip's Oersted field (the optimiser's h_map, ipcore.strip_field) is a static spatial ExternalField added to
the bias, and the straight-lead reference runs at the uniform bias + the strip's fringe at the source, as the optimiser's
on-state launch calibration. Readouts: the optimiser's own (ipswitch.Campaign.readout: modal T_MS in N, calorimetric T_N and
T_E, modal T_BV / T_EX in E, R), normalised by the FDFD P_inc (FD-P) and by the TD reference's (TD-P).
Usage: python td_switch.py <device> <off|on> <channel, e.g. 6.100> <final_rho.npy> <outdir>   env as td_ip.py (CYCLES 200,
       REF_CYCLES 200, TOL, H0S, RAMP_CYC, BLOCK, SPC, TD_WINS, REF_WIN) + the campaign env (SW_FIELD_MT, SW_ON_TARGET, ...)."""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipcore as C
import ipswitch as SW
import td_ip as TD

_f, _i, log = C._f, C._i, C.log


def tang(P, t):
    c, s = torch.cos(t), torch.sin(t)
    return torch.stack((-s * P[..., 0] + c * P[..., 1], P[..., 2]))


def m0_of(t):
    return torch.stack((torch.cos(t), torch.sin(t), torch.zeros_like(t)), -1)


def rel(a, b, m):
    d = (a - b)[:, m]; r = b[:, m]
    return float(d.abs().pow(2).sum().sqrt() / r.abs().pow(2).sum().sqrt())


def cplx_ratio(a, b, m):
    aa, bb = a[:, m], b[:, m]
    c = (bb.conj() * aa).sum() / (bb.abs() ** 2).sum()
    return [float(c.abs()), float(torch.angle(c))]


def main(argv=None):
    dev, stn, fch, rho_path, out = (argv or sys.argv[1:])[:5]
    assert stn in ("off", "on"), stn
    os.makedirs(out, exist_ok=True)
    CYC, RCYC, TOL, H0S = _i("CYCLES", 200), _i("REF_CYCLES", 200), _f("TOL", 1e-7), _f("H0S", 1.0)
    BLK, SPC, CKE = _i("BLOCK", 10), _i("SPC", 8), _i("CKPT", 10)
    tag = f"{dev}_{stn}_{fch}_h{H0S:g}_tol{TOL:g}"
    os.environ["NCH"] = os.environ.get("NCH", "3")
    Cp = SW.Campaign(dev, os.path.join(out, "_fdfd"))
    G = Cp.G
    name = f"{stn}_{fch}"
    chd = [c for c in Cp.chans if c["name"] == name][0]
    f0 = chd["f0"]
    mc, ms = Cp.masks[name]
    S = Cp.S_state[stn]
    hmap = S.eq.h_map
    rho = torch.tensor(np.load(rho_path), dtype=torch.float64, device=C.DEV)
    rho = torch.where(rho >= 0.5, torch.ones_like(rho), torch.full_like(rho, C.EPS))
    with torch.no_grad():
        _, res_fd, st_fd, fields = Cp.evaluate(rho, tol=1e-10, keep_fields=True)
    x_fd = torch.tensor(fields[name], dtype=torch.complex128, device=C.DEV)
    th = torch.tensor(fields[f"theta_{stn}"], dtype=torch.float64, device=C.DEV)
    th = S.eq.solve(rho, th0=th)                                   # back to float64 precision
    op = S.ops[f0]
    al, al_ref = op.alpha_of(rho), op.alpha_of(G.rho_ref)
    # straight-lead reference at the field of this state's launch calibration (on: uniform bias + fringe at the source)
    bias_ref = G.bias if stn == "off" else C.bias_vec(G.c["bias_T"] + Cp.fringe_src, G.c["bias_deg"])
    Sr = C.IPSolver(Cp.state, G.alpha, bias_ref, [f0])
    th_ref = Sr.eq.solve(G.rho_ref, th0=Cp.th_ref)
    Sr.setup(G.rho_ref, th_ref)
    with torch.no_grad():
        xr_fd = Sr.solve(G.rho_ref, th_ref, f0, (mc, ms), key="tdref", tol=1e-10)
    Sr.release(); del Sr
    torch.cuda.empty_cache()
    P_fd = Cp.P_inc[name]
    rn, rn_ref = C.node_rho(rho), C.node_rho(G.rho_ref)
    mat, mat_ref = rn >= 0.5, rn_ref >= 0.5
    P_chk = float((al_ref * rn_ref * (xr_fd[0].abs() ** 2 + xr_fd[1].abs() ** 2))[G.x_in:].sum())
    log(f"[{tag}] FDFD: {res_fd[name]}  (P_inc {P_fd:.5e}, reference re-solve {P_chk:.5e}; it {st_fd[name].get('fwd_iters')}; "
        f"strip {Cp.B_on if stn == 'on' else 0:g} mT)")

    def readout(x, P=None):
        r = Cp.readout(x, rho, chd, S)
        s = 1.0 if P is None else P_fd / P
        return {"T": {k: float(v) * s for k, v in r["T"].items()}, "R": 1.0 - (1.0 - float(r["R"])) * s,
                "loss": float(r["loss"]) * s, "modes": {k: float(v) * s for k, v in r["modes"].items()}}

    def short(r):
        return " ".join(f"T_{k} {v:.4f}" for k, v in r["T"].items()) + f" R {r['R']:.4f}"

    # ---- reference
    P_td, ref_hist = None, []
    if RCYC > 0:
        def on_ref(kb, P, state):
            x = tang(P, th_ref) / H0S
            st_ = state or {"buf": [], "hist": []}
            WD = al_ref * rn_ref * (x[0].abs() ** 2 + x[1].abs() ** 2)
            st_["hist"].append({"cycles": (kb + 1) * BLK, "P_inc": float(WD[G.x_in:].sum()), "rel_fd": rel(x, xr_fd, mat_ref)})
            st_["buf"] = (st_["buf"] + [x.to(torch.complex64).cpu()])[-20:]
            return st_
        R = TD.TDRun("ref_" + tag, G.rho_ref, al_ref[..., None], m0_of(th_ref), bias_ref, mc * H0S, ms * H0S, f0, out, TOL, BLK, SPC)
        log(f"[{tag}] reference: NeuralMag torque of the FDFD equilibrium max|m x h|/|H_b| {TD.torque_report(R.st, bias_ref):.2e}")
        sref = R.run(RCYC, on_ref, CKE)
        ref_hist = sref["hist"]
        xr_td = torch.stack(sref["buf"][-(_i("REF_WIN", 20) // BLK):]).mean(0).to(C.DEV).to(torch.complex128)
        P_td = float((al_ref * rn_ref * (xr_td[0].abs() ** 2 + xr_td[1].abs() ** 2))[G.x_in:].sum())
        log(f"[{tag}] TD reference: P_inc {P_td:.5e} (FDFD {P_fd:.5e}, ratio {P_td/P_fd:.5f}); field rel L2 vs FDFD {rel(xr_td, xr_fd, mat_ref):.2e}")
        del R
        torch.cuda.empty_cache()

    # ---- device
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
    D = TD.TDRun("dev_" + tag, rho, al[..., None], m0_of(th), G.bias, mc * H0S, ms * H0S, f0, out, TOL, BLK, SPC,
                 h_map=hmap if stn == "on" else None)
    log(f"[{tag}] device: NeuralMag torque of the FDFD equilibrium max|m x h|/|H_b| {TD.torque_report(D.st, G.bias):.2e}")
    sdev = D.run(CYC, on_dev, CKE)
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
    resj = {"tag": tag, "device": dev, "state": stn, "channel": name, "f0": f0, "strip": Cp.strip, "cycles": CYC, "ref_cycles": RCYC,
            "tol": TOL, "h0_scale": H0S, "nx": G.nx, "ny": G.ny, "wall_dev_s": wall, "fdfd": {"res": res_fd[name], "P_inc": P_fd},
            "td_ref": {"P_inc": P_td, "hist": ref_hist}, "hist": sdev["hist"], "windows": win}
    json.dump(resj, open(os.path.join(out, f"td_{tag}.json"), "w"), indent=1, default=float)
    log(f"[{tag}] DONE: FDFD {res_fd[name]}")
    for k, v in win.items():
        log(f"   window {k}: rel L2 {v['rel_fd']:.3e} ratio {v['ratio']}  TD-P {short(v['ro_tdP']) if v['ro_tdP'] else None}  "
            f"FD-P {short(v['ro_fdP'])}")


if __name__ == "__main__":
    main()
