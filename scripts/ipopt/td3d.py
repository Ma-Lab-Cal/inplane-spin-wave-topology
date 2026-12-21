"""Thickness-resolved (3D) time-domain check of in-plane bend designs (2026-12-08).

Same instrument as scripts/ipopt/td_ip.py (mesh in plane, material, ghost/pad damping, drive masks, output basis, readout
regions; env as the campaign that produced the mask), but the 100 nm film is resolved by NZ cells (default 10: dz = 10 nm,
below the 17 nm exchange length) and the static state is a fully relaxed 3D equilibrium: the 2D Newton equilibrium
(uniform start) extruded through the thickness, then damping-only LLG (alpha = 1, drive off) until max |m x h| / |H_b| on
material nodes < RELAX_TOL (default 1e-5) or RELAX_NS (default 20 ns). The drive is the 2D launch (masks) uniform through
the thickness; the phasor is projected on the local 3D tangent basis e1 = z x m0 / |z x m0|, e2 = m0 x e1.
Readouts per item: dissipation sums (thickness-mean, trapezoid weights) in the input region (x >= x_in) and in the N port
region, the modal amplitudes of the thickness-averaged field in the 2D output basis (window as the FDFD readout), the
thickness profile of the dissipation in the output window, and the 2D FDFD readout of the same mask for comparison.
Item REF = the straight reference lead with the same launch: P_inc(3D) and the launch purity (shared-pole pencil of the
thickness-averaged lead field, as the 2D calibration). Normalisation by the 3D P_inc is done in post-processing (the REF
item of the same bias), so device items can run in separate containers.
Usage: python td3d.py <device> <channel> <label>=<mask.npy | REF> ...     (cwd = output dir)
       env NZ (10) CYCLES (200) TOL (1e-7) H0S (0.01, drive scale as the 2D TD validations) RELAX_TOL (1e-5) RELAX_NS (20) BLOCK (10) SPC (8) + the campaign env
       REFINE (1): in-plane refinement factor of the time-domain mesh (2026-12-08 mesh check; the 5-nm frequency-domain
       preconditioner does not fit an 80-GB GPU). The campaign (calibration, drive, output basis, FDFD readout) stays on the
       campaign mesh; masks are split into REFINE x REFINE cells (same staircase contour), nodal fields (static start, pad
       damping, drive) are bilinearly interpolated, the ghost damping is recomputed on the fine cells, the static state is
       relaxed on the fine mesh, dissipation sums use the fine nodes of the same regions, and the modal readout projects the
       fine phasor sampled at the campaign nodes. Normalize by the REF item at the same REFINE."""
import json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipcore as C  # noqa: E402
import ipbend as IB  # noqa: E402
import neuralmag as nm  # noqa: E402

_f, _i, log = C._f, C._i, C.log
NZ = _i("NZ", 10)
D_FILM = C.DX[2]
WZ = torch.ones(NZ + 1, dtype=torch.float64)
WZ[0] = WZ[-1] = 0.5
WZ = (WZ / NZ).to(C.DEV)                                  # trapezoid thickness-mean weights over the NZ+1 node planes


def ext(a, nzn=NZ + 1):
    """2D nodal (nx+1, ny+1, ...) -> 3D nodal (nx+1, ny+1, nzn, ...)."""
    return a.unsqueeze(2).expand(a.shape[0], a.shape[1], nzn, *a.shape[2:]).clone()


class State3D:
    def __init__(self, rho2, alpha2, th2, bias, dx=None):
        nx, ny = rho2.shape
        self.nx, self.ny = nx, ny
        dx = dx or (C.DX[0], C.DX[1])
        st = nm.State(nm.Mesh([nx, ny, NZ], (dx[0], dx[1], D_FILM / NZ)), device=rho2.device.type)
        st.material.Ms = C.Ms
        st.material.A = C.A_EX
        st.material.alpha = 1.0
        st.rho = nm.CellFunction(st, tensor=rho2[..., None].expand(nx, ny, NZ).clone())
        m0 = torch.stack((torch.cos(th2), torch.sin(th2), torch.zeros_like(th2)), -1)
        st.m = nm.VectorFunction(st)
        st.m.tensor[:] = ext(m0)
        nm.ExchangeField().register(st, "exchange")
        nm.DemagField().register(st, "demag")
        nm.ExternalField(st.tensor(list(bias))).register(st, "bias")
        nm.TotalField("exchange", "demag", "bias").register(st)
        self.st, self.bias = st, bias
        self.Hb = float(torch.tensor(bias).norm())
        self.mat = ext(C.node_rho(rho2) >= 0.5)
        self.alpha3 = ext(alpha2)[..., None]

    def torque(self):
        st = self.st
        h = st.h_exchange.tensor + st.h_demag.tensor + st.h_bias.tensor
        t = torch.linalg.cross(st.m.tensor, h).norm(dim=-1)
        return float(t[self.mat].max()) / self.Hb

    def relax(self, tol, t_max_ns, chunk_ns=0.1):
        st = self.st
        llg = nm.LLGSolver(st, rtol=1e-6, atol=1e-6)
        t, tq = 0.0, self.torque()
        hist = [(0.0, tq)]
        log(f"[td3d] relax start: max|m x h|/|H_b| {tq:.2e}")
        while tq > tol and t < t_max_ns * 1e-9:
            times = torch.tensor([t, t + chunk_ns * 1e-9], dtype=torch.float64, device=C.DEV)
            with torch.no_grad():
                tr = llg.solve(times)
            st.m.tensor[:] = tr[-1]
            del tr
            t += chunk_ns * 1e-9
            tq = self.torque()
            hist.append((t * 1e9, tq))
            if len(hist) % 10 == 0:
                log(f"[td3d] relax {t*1e9:.1f} ns: max|m x h|/|H_b| {tq:.2e}")
        del llg
        mz = st.m.tensor[..., 2][self.mat]
        log(f"[td3d] relax done at {t*1e9:.1f} ns: torque {tq:.2e}, max |m_z| {float(mz.abs().max()):.3e}")
        return {"t_ns": t * 1e9, "torque": tq, "converged": bool(tq <= tol), "max_abs_mz": float(mz.abs().max()), "hist": hist[::5]}

    def drive(self, mc2, ms2, f0, tol, h0s):
        st, w = self.st, 2 * math.pi * f0
        mc, ms = ext(mc2) * h0s, ext(ms2) * h0s
        st.material.alpha = nm.Function(st, shape=(1,), tensor=self.alpha3)
        nm.ExternalField(lambda t: mc * torch.cos(w * t) + ms * torch.sin(w * t)).register(st, "drive")
        nm.TotalField("exchange", "demag", "bias", "drive").register(st)
        self.llg = nm.LLGSolver(st, rtol=tol, atol=tol)
        m0 = st.m.tensor.detach().clone()
        e1 = torch.linalg.cross(torch.zeros_like(m0).index_fill_(-1, torch.tensor([2], device=m0.device), 1.0), m0)
        e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        self.e1, self.e2, self.m0 = e1, torch.linalg.cross(m0, e1), m0


def _up_nodes(a, r):
    """nodal (nx+1, ny+1[, c]) -> (r nx+1, r ny+1[, c]) bilinear (campaign nodes kept exactly)."""
    x = a if a.dim() == 3 else a[..., None]
    x = x.permute(2, 0, 1)[None]
    y = torch.nn.functional.interpolate(x, size=(r * (a.shape[0] - 1) + 1, r * (a.shape[1] - 1) + 1), mode="bilinear",
                                        align_corners=True)[0].permute(1, 2, 0)
    return y if a.dim() == 3 else y[..., 0]


def _fine_slice(sl, r):
    return slice(None if sl.start is None else r * sl.start, None if sl.stop is None else r * sl.stop)


def run_item(Cp, ch, label, src, out, CYC, TOL, BLK, SPC):
    G = Cp.G
    chd = [c for c in G.c["channels"] if c["name"] == ch][0]
    f0 = chd["f0"]
    mc, ms = Cp.masks[ch]
    jf = os.path.join(out, f"td3d_{label}.json")
    if os.path.exists(jf) and json.load(open(jf)).get("done"):
        log(f"[td3d] {label} done already")
        return
    if src == "REF":
        rho = G.rho_ref
        th = Cp.S.eq.solve(rho, th0=Cp.th_ref)
        fd = None
    else:
        b = np.load(src)
        b = (b >= 0.5) if b.dtype.kind == "f" else b.astype(bool)
        rho = torch.where(torch.tensor(b, device=C.DEV), 1.0, C.EPS).to(torch.float64)
        th = Cp.S.eq.solve(rho, torch.zeros((G.nx + 1, G.ny + 1), dtype=torch.float64, device=C.DEV))
        Cp.S.eq.last = th.clone()
        Cp.S.x0 = {}
        with torch.no_grad():
            _, res_fd, _, _ = Cp.evaluate(rho, want_grad=False, tol=1e-10)
        fd = res_fd[ch]
        log(f"[td3d] {label}: 2D FDFD {fd}")
    al = Cp.S.ops[f0].alpha_of(rho)
    RF = _i("REFINE", 1)
    reg_in, reg_N = slice(G.x_in, None), G.port_reg["N"]
    if RF > 1:
        op = Cp.S.ops[f0]
        rho = rho.repeat_interleave(RF, 0).repeat_interleave(RF, 1)
        al = _up_nodes(op.alpha_base.expand(G.nx + 1, G.ny + 1).to(torch.float64), RF)
        if op.ghost_alpha:
            q = torch.nn.functional.pad(((1.0 - rho) ** op.ghost_p)[None, None], (1, 1, 1, 1), value=1.0)[0, 0]
            al = al + op.ghost_alpha * (q[:-1, :-1] * q[1:, :-1] * q[:-1, 1:] * q[1:, 1:])
        th = torch.atan2(_up_nodes(torch.sin(th), RF), _up_nodes(torch.cos(th), RF))
        mc, ms = _up_nodes(mc.to(torch.float64), RF).to(mc.dtype), _up_nodes(ms.to(torch.float64), RF).to(ms.dtype)
        reg_in, reg_N = _fine_slice(reg_in, RF), tuple(_fine_slice(sl, RF) for sl in reg_N)
        log(f"[td3d] {label}: refined x{RF} -> {tuple(rho.shape)} cells")
    rn = C.node_rho(rho)
    Cp.S.release()                                               # free the 2D FDFD preconditioner before the 3D state
    S3 = State3D(rho, al, th, G.bias, dx=(C.DX[0] / RF, C.DX[1] / RF))
    ck = os.path.join(out, f"td3d_ckpt_{label}.pt")
    if os.path.exists(ck):
        c = torch.load(ck, map_location=C.DEV, weights_only=False)
        relax = c["relax"]
        S3.st.m.tensor[:] = c["m0"]
        log(f"[td3d] {label}: relaxed state from checkpoint")
    else:
        t0 = time.time()
        relax = S3.relax(_f("RELAX_TOL", 1e-5), _f("RELAX_NS", 20.0))
        relax["wall_s"] = time.time() - t0
        torch.save({"m0": S3.st.m.tensor.detach().clone(), "relax": relax, "kb": 0, "acc": None}, ck)
    m0_saved = S3.st.m.tensor.detach().clone()
    H0S = _f("H0S", 0.01)
    S3.drive(mc, ms, f0, TOL, H0S)
    st, w, T0 = S3.st, 2 * math.pi * f0, 1.0 / f0
    nblk = int(round(CYC / BLK)); n = BLK * SPC
    c = torch.load(ck, map_location=C.DEV, weights_only=False)
    kb0, hist, buf = c["kb"], c.get("hist", []), c.get("buf", [])
    if kb0 > 0:
        st.m.tensor[:] = c["m"]
        log(f"[td3d] {label}: resume at block {kb0}")
    lo, hi = G.out_x["N"]
    B = Cp.basis[ch]
    t0 = time.time()

    def reduce(P):
        x1 = (S3.e1 * P).sum(-1)
        x2 = (S3.e2 * P).sum(-1)
        WD3 = S3.alpha3[..., 0] * ext(rn) * (x1.abs() ** 2 + x2.abs() ** 2)              # (nx+1, ny+1, nz+1)
        WD = (WD3 * WZ).sum(-1)
        xa = torch.stack(((x1 * WZ).sum(-1), (x2 * WZ).sum(-1)))                         # thickness-averaged (2, nx+1, ny+1)
        return WD, WD3, xa[:, ::RF, ::RF].contiguous()                                    # campaign nodes for the readout

    for kb in range(kb0, nblk):
        P = torch.zeros(tuple(st.m.tensor.shape), dtype=torch.complex128, device=C.DEV)
        for cy in range(BLK):                                    # one cycle per solve: SPC+1 snapshots in memory
            j = torch.arange(SPC + 1, dtype=torch.float64, device=C.DEV)
            times = (kb * BLK + cy + j / SPC) * T0
            with torch.no_grad():
                tr = S3.llg.solve(times)
            st.m.tensor[:] = tr[-1]
            for i in range(SPC):
                P += tr[i].to(torch.complex128) * complex(np.exp(-1j * w * float(times[i])))
            del tr
        P *= 2.0 / n / H0S                                       # linear-response phasor (drive scale H0S)
        WD, WD3, xa = reduce(P)
        rec = {"cycles": (kb + 1) * BLK, "D_in": float(WD[reg_in].sum()), "D_N": float(WD[reg_N].sum())}
        if buf:
            prev = buf[-1].to(C.DEV)
            rec["block_change"] = float((xa - prev).abs().pow(2).sum().sqrt() / prev.abs().pow(2).sum().sqrt())
        hist.append(rec)
        buf = (buf + [xa.to(torch.complex64).cpu()])[-10:]
        if kb % 5 == 4:
            el = time.time() - t0
            log(f"[td3d] {label} {rec['cycles']} cyc ({el/max(1,kb+1-kb0)/BLK:.1f} s/cycle): D_in {rec['D_in']:.4e} D_N {rec['D_N']:.4e} "
                f"block change {rec.get('block_change', 0):.2e}")
        if (kb + 1) % 5 == 0 or kb == nblk - 1:
            torch.save({"m0": m0_saved, "relax": relax, "kb": kb + 1, "m": st.m.tensor.detach().clone(), "hist": hist, "buf": buf,
                        "P_last": P.to(torch.complex64).cpu()}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    c = torch.load(ck, map_location=C.DEV, weights_only=False)
    P = c["P_last"].to(C.DEV).to(torch.complex128)
    WD, WD3, xa = reduce(P)
    xw = torch.stack([b_.to(C.DEV).to(torch.complex128) for b_ in buf[-2:]]).mean(0)     # last 20 cycles, thickness-averaged
    res = {"label": label, "src": src, "device": G.name if hasattr(G, "name") else None, "channel": ch, "f0": f0, "NZ": NZ,
           "dz_nm": D_FILM / NZ * 1e9, "cycles": CYC, "tol": TOL, "h0s": H0S, "relax": relax, "fdfd_2d": fd,
           "P_inc_2d": Cp.P_inc[ch], "hist": hist, "wall_s": time.time() - t0, "refine": RF}
    if src == "REF":
        lo_y, hi_y = G.in_y
        dsrc = int(Cp.calib[ch].get("dsrc", 0) or 0)
        xs = slice(G.s0 + dsrc + 60, G.nx - G.c["padR"] - 20)
        Cx = torch.cat([xw[0][xs, lo_y:hi_y + 1], xw[1][xs, lo_y:hi_y + 1]], 1).cpu().numpy()
        z, amps, resid = IB.pencil(Cx, 4)
        k = 1j * np.log(z) / C.DX[0]
        pw = (np.abs(amps) ** 2).sum(1)
        res["ref"] = {"D_in": float(WD[reg_in].sum()), "D_back": float(WD[:RF * G.s0].sum()),
                      "lead_waves": {f"{k[j].real/1e6:+.2f}{k[j].imag/1e6:+.3f}j": float(pw[j] / pw.sum()) for j in range(len(k))},
                      "pencil_resid": resid, "bv_k_2d": Cp.calib[ch].get("bv_k")}
        log(f"[td3d] REF: D_in {res['ref']['D_in']:.5e} (2D P_inc {Cp.P_inc[ch]:.5e}); lead waves {res['ref']['lead_waves']}")
    else:
        a = B.amps(xw[:, lo:hi + 1, G.win_y[0]:G.win_y[1]]).cpu().numpy()
        pm = {B.labels[j]: float(B.F[j] * abs(a[j]) ** 2) for j in range(len(B.labels)) if B.F[j] > 0}
        mid = (G.win_y[0] + G.win_y[1]) // 2
        prof = WD3[RF * lo:RF * hi + 1, RF * (mid - 10):RF * (mid + 10)].sum((0, 1))
        res["dev"] = {"D_in": float(WD[reg_in].sum()), "D_N": float(WD[reg_N].sum()), "modal_power": pm,
                      "out_thickness_profile": (prof / prof.mean()).cpu().tolist()}
        log(f"[td3d] {label}: D_in {res['dev']['D_in']:.5e} D_N {res['dev']['D_N']:.5e} (/P_inc_2d: T_N {res['dev']['D_N']/Cp.P_inc[ch]:.4f} "
            f"R {1-res['dev']['D_in']/Cp.P_inc[ch]:.4f}); modal {pm}")
    np.save(os.path.join(out, f"td3d_xavg_{label}.npy"), xw.cpu().numpy().astype(np.complex64))
    np.save(os.path.join(out, f"td3d_m0_{label}.npy"), m0_saved.cpu().numpy().astype(np.float32))
    res["done"] = True
    json.dump(res, open(jf, "w"), indent=1, default=float)


def main():
    dev, ch = sys.argv[1], sys.argv[2]
    items = [a.split("=", 1) for a in sys.argv[3:]]
    out = os.getcwd()
    Cp = IB.Campaign(dev, os.path.join(out, "_fdfd"))
    Cp.G.name = dev
    for label, src in items:
        run_item(Cp, ch, label, src, out, _i("CYCLES", 200), _f("TOL", 1e-7), _i("BLOCK", 10), _i("SPC", 8))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
