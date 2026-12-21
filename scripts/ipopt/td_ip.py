"""Time-domain (NeuralMag nonlinear LLG) validation of in-plane FDFD designs (scripts/ipopt/ipbend.py), same instrument as
scripts/fdopt/td_validate.py: identical mesh, material, absorbers (ghost damping included), design and drive masks; the run
starts from the FDFD static equilibrium m0(th) (its torque in NeuralMag's own field is reported) with the drive switched on
at t = 0; 10-cycle lock-in blocks (8 samples per period) give the e^{+iwt} Cartesian phasor, projected on the tangent basis
(x1 = e1 . M, x2 = M_z) and compared with the FDFD solution. Readouts: calorimetric T_N, R and the modal T_MS (same basis).
Usage: python td_ip.py <device> <channel> <final_rho.npy> <outdir>   env CYCLES (200) REF_CYCLES (200) TOL (1e-7) H0S (1)
       RAMP_CYC (0: abrupt switch-on; >0 raised-cosine ramp over that many cycles)
       BLOCK (10) SPC (8) TD_WINS ("20,100") REF_WIN (20) + the campaign env (BIAS_T, F0_GHZ, NCH, ...)"""
import json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipcore as C
import ipbend as IB
import neuralmag as nm

_f, _i, log = C._f, C._i, C.log
COMMIT = None


class TDRun:
    def __init__(self, name, rho, alpha, m0, bias, mc, ms, f0, outdir, tol, block, spc, h_map=None):
        self.name, self.f0, self.w = name, f0, 2 * math.pi * f0
        st = C.make_state(rho, bias, m_init=m0, h_map=h_map)
        st.material.alpha = nm.Function(st, shape=(1,), tensor=alpha)
        w = self.w
        Tr = _f("RAMP_CYC", 0.0) / f0                   # optional raised-cosine switch-on (0 = abrupt, as td_validate)
        if Tr > 0:
            env = lambda t: torch.where(t < Tr, 0.5 * (1 - torch.cos(math.pi * torch.clamp(t, max=Tr) / Tr)), torch.ones_like(t))
            nm.ExternalField(lambda t: env(t) * (mc * torch.cos(w * t) + ms * torch.sin(w * t))).register(st, "drive")
        else:
            nm.ExternalField(lambda t: mc * torch.cos(w * t) + ms * torch.sin(w * t)).register(st, "drive")
        nm.TotalField("exchange", "demag", "bias", "drive").register(st)
        self.st = st
        self.llg = nm.LLGSolver(st, rtol=tol, atol=tol)
        self.block, self.spc = block, spc
        self.ck = os.path.join(outdir, f"td_ckpt_{name}.pt")

    def run(self, cycles, on_block, ckpt_every=10):
        st, T0 = self.st, 1.0 / self.f0
        nblk = int(round(cycles / self.block)); n = self.block * self.spc
        kb0, state = 0, None
        if os.path.exists(self.ck):
            c = torch.load(self.ck, map_location=C.DEV, weights_only=False)
            st.m.tensor[:] = c["m"]; kb0 = c["kb"]; state = c["state"]
            log(f"[td:{self.name}] resume at block {kb0}")
        t0 = time.time()
        for kb in range(kb0, nblk):
            j = torch.arange(n + 1, dtype=torch.float64, device=C.DEV)
            times = (kb * self.block + j / self.spc) * T0
            with torch.no_grad():
                tr = self.llg.solve(times)
            st.m.tensor[:] = tr[-1]
            seg = tr[:n].to(torch.complex128)
            e = torch.exp(-1j * self.w * times[:n])
            P = (2.0 / n) * (seg * e[:, None, None, None]).sum(0)          # (nx+1, ny+1, 3) Cartesian phasor
            del tr, seg
            state = on_block(kb, P, state)
            if (kb + 1) % ckpt_every == 0 or kb == nblk - 1:
                torch.save({"m": st.m.tensor.detach().clone(), "kb": kb + 1, "state": state}, self.ck + ".tmp")
                os.replace(self.ck + ".tmp", self.ck)
                if COMMIT is not None:
                    COMMIT()
                el = time.time() - t0
                log(f"[td:{self.name}] {(kb+1)*self.block}/{cycles} cycles, {el:.0f} s ({el/max(1,(kb+1-kb0)*self.block):.2f} s/cycle)")
        return state


def main(argv=None):
    dev, ch, rho_path, out = (argv or sys.argv[1:])[:4]
    os.makedirs(out, exist_ok=True)
    CYC, RCYC, TOL, H0S = _i("CYCLES", 200), _i("REF_CYCLES", 200), _f("TOL", 1e-7), _f("H0S", 1.0)
    BLK, SPC, CKE = _i("BLOCK", 10), _i("SPC", 8), _i("CKPT", 10)
    tag = f"{dev}_{ch}_h{H0S:g}_tol{TOL:g}"
    os.environ["NCH"] = os.environ.get("NCH", "3")
    Cp = IB.Campaign(dev, os.path.join(out, "_fdfd"))
    G = Cp.G
    chd = [c for c in G.c["channels"] if c["name"] == ch][0]
    f0 = chd["f0"]
    mc, ms = Cp.masks[ch]
    rho = torch.tensor(np.load(rho_path), dtype=torch.float64, device=C.DEV)
    rho = torch.where(rho >= 0.5, torch.ones_like(rho), torch.full_like(rho, C.EPS))
    with torch.no_grad():
        _, res_fd, st_fd, fields = Cp.evaluate(rho, tol=1e-10, keep_fields=True)
    x_fd = torch.tensor(fields[ch], dtype=torch.complex128, device=C.DEV)
    th = torch.tensor(fields["theta"], dtype=torch.float64, device=C.DEV)
    th = Cp.S.eq.solve(rho, th0=th)                                # back to float64 precision
    op = Cp.S.ops[f0]
    al = op.alpha_of(rho)
    al_ref = op.alpha_of(G.rho_ref)
    # reference straight lead in FDFD (for the field comparison) and its equilibrium
    th_ref = Cp.S.eq.solve(G.rho_ref, th0=Cp.th_ref)
    Cp.S.setup(G.rho_ref, th_ref)
    with torch.no_grad():
        xr_fd = Cp.S.solve(G.rho_ref, th_ref, f0, (mc, ms), key="tdref", tol=1e-10)
    P_fd = Cp.P_inc[ch]
    Cp.S.release()
    torch.cuda.empty_cache()
    rn = C.node_rho(rho); rn_ref = C.node_rho(G.rho_ref)
    mat = rn >= 0.5; mat_ref = rn_ref >= 0.5
    log(f"[{tag}] FDFD: {res_fd[ch]}  (P_inc {P_fd:.5e}, it {st_fd[ch].get('fwd_iters')})")

    def tang(P, t):
        c, s = torch.cos(t), torch.sin(t)
        return torch.stack((-s * P[..., 0] + c * P[..., 1], P[..., 2]))

    def m0_of(t):
        return torch.stack((torch.cos(t), torch.sin(t), torch.zeros_like(t)), -1)

    def readout(x, P, rn_, al_):
        WD = al_ * rn_ * (x[0].abs() ** 2 + x[1].abs() ** 2)
        D_in = float(WD[G.x_in:].sum())
        TN = float(WD[G.port_reg["N"]].sum()) / P
        lo, hi = G.out_x["N"]
        B = Cp.basis[ch]
        a = B.amps(x[:, lo:hi + 1, G.win_y[0]:G.win_y[1]]).cpu().numpy()
        Tm = {B.labels[j]: float(B.F[j] * abs(a[j]) ** 2 / P) for j in range(len(B.labels)) if B.F[j] > 0}
        return {"T": {"MS": Tm["MS"], "N": TN}, "R": 1 - D_in / P, "loss": D_in / P - TN, "modes": Tm}

    def rel(a, b, m):
        d = (a - b)[:, m]; r = b[:, m]
        return float(d.abs().pow(2).sum().sqrt() / r.abs().pow(2).sum().sqrt())

    def cplx_ratio(a, b, m):
        aa, bb = a[:, m], b[:, m]
        c = (bb.conj() * aa).sum() / (bb.abs() ** 2).sum()
        return [float(c.abs()), float(torch.angle(c))]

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
        R = TDRun("ref_" + tag, G.rho_ref, al_ref[..., None], m0_of(th_ref), G.bias, mc * H0S, ms * H0S, f0, out, TOL, BLK, SPC)
        tq = torque_report(R.st, G.bias)
        log(f"[{tag}] reference: NeuralMag torque of the FDFD equilibrium max|m x h|/|H_b| {tq:.2e}")
        sref = R.run(RCYC, on_ref, CKE)
        ref_hist = sref["hist"]
        xr_td = torch.stack(sref["buf"][-(_i("REF_WIN", 20) // BLK):]).mean(0).to(C.DEV).to(torch.complex128)
        WD = al_ref * rn_ref * (xr_td[0].abs() ** 2 + xr_td[1].abs() ** 2)
        P_td = float(WD[G.x_in:].sum())
        log(f"[{tag}] TD reference: P_inc {P_td:.5e} (FDFD {P_fd:.5e}, ratio {P_td/P_fd:.5f}); field rel L2 vs FDFD {rel(xr_td, xr_fd, mat_ref):.2e}")
        del R
        torch.cuda.empty_cache()

    # ---- device
    def on_dev(kb, P, state):
        x = tang(P, th) / H0S
        st_ = state or {"buf": [], "hist": []}
        prev = st_["buf"][-1].to(C.DEV).to(torch.complex128) if st_["buf"] else None
        rec = {"cycles": (kb + 1) * BLK, "rel_fd": rel(x, x_fd, mat), "rel_prev": rel(x, prev, mat) if prev is not None else None,
               "ro_fdP": readout(x, P_fd, rn, al)}
        if P_td:
            rec["ro_tdP"] = readout(x, P_td, rn, al)
        st_["hist"].append(rec)
        st_["buf"] = (st_["buf"] + [x.to(torch.complex64).cpu()])[-30:]
        if kb % 5 == 4:
            r = rec["ro_fdP"]
            log(f"   [{tag}] {rec['cycles']:5d} cyc: rel L2 vs FDFD {rec['rel_fd']:.3e}  block change {rec['rel_prev'] or 0:.2e}  "
                f"T_MS {r['T']['MS']:.4f} T_N {r['T']['N']:.4f} R {r['R']:.4f}")
        return st_

    t0 = time.time()
    D = TDRun("dev_" + tag, rho, al[..., None], m0_of(th), G.bias, mc * H0S, ms * H0S, f0, out, TOL, BLK, SPC)
    tq = torque_report(D.st, G.bias)
    log(f"[{tag}] device: NeuralMag torque of the FDFD equilibrium max|m x h|/|H_b| {tq:.2e}")
    sdev = D.run(CYC, on_dev, CKE)
    wall = time.time() - t0
    buf = [b.to(C.DEV).to(torch.complex128) for b in sdev["buf"]]
    win = {}
    for lab, nb in ((f"last{w}", int(w) // BLK) for w in os.environ.get("TD_WINS", "20,100").split(",")):
        if len(buf) >= nb:
            xw = torch.stack(buf[-nb:]).mean(0)
            win[lab] = {"rel_fd": rel(xw, x_fd, mat), "ratio": cplx_ratio(xw, x_fd, mat), "ro_fdP": readout(xw, P_fd, rn, al),
                        "ro_tdP": readout(xw, P_td, rn, al) if P_td else None}
    np.save(os.path.join(out, f"x_td_last20_{tag}.npy"), torch.stack(buf[-2:]).mean(0).cpu().numpy().astype(np.complex64))
    np.save(os.path.join(out, f"x_fd_{tag}.npy"), x_fd.cpu().numpy().astype(np.complex64))
    np.save(os.path.join(out, f"theta_{tag}.npy"), th.cpu().numpy().astype(np.float32))
    resj = {"tag": tag, "device": dev, "channel": ch, "f0": f0, "cycles": CYC, "ref_cycles": RCYC, "tol": TOL, "h0_scale": H0S,
            "nx": G.nx, "ny": G.ny, "wall_dev_s": wall, "fdfd": {"res": res_fd[ch], "P_inc": P_fd},
            "td_ref": {"P_inc": P_td, "hist": ref_hist}, "hist": sdev["hist"], "windows": win}
    json.dump(resj, open(os.path.join(out, f"td_{tag}.json"), "w"), indent=1, default=float)
    if COMMIT is not None:
        COMMIT()
    log(f"[{tag}] DONE: FDFD {res_fd[ch]}")
    for k, v in win.items():
        log(f"   window {k}: rel L2 {v['rel_fd']:.3e} ratio {v['ratio']}  TD-P {v['ro_tdP']}  FD-P {v['ro_fdP']}")


def torque_report(st, bias):
    """max |m x h_eff| / |H_b| of the initial state with the drive off (t = 0 drive is mask_cos: evaluate exchange+demag+bias)."""
    try:
        m = st.m.tensor
        h = st.h_exchange.tensor + st.h_demag.tensor + st.h_bias.tensor
        rn = C.node_rho(st.rho.tensor)
        t = torch.linalg.cross(m, h)[rn >= 0.5].norm(dim=-1)
        return float(t.max()) / float(torch.tensor(bias).norm())
    except Exception as e:      # pragma: no cover
        log(f"   torque report failed: {e!r}")
        return float("nan")


if __name__ == "__main__":
    main()
