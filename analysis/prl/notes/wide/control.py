"""Edge-well control (2026-12-08): an extra static field along the local bias, localised at the
guide edges, Delta B(y) = eta * B_e * [exp(-s1/lam) + exp(-s2/lam) - 2 exp(-w/(2 lam))] (s1, s2 = distances from the two
edges, nm), with B_e = 62 mT and lam = 42 nm fitted to the demagnetizing dip of the 350 x 100 nm^2 guide magnetized across
(the internal field falls from 79.5 mT at the centre to 24.7 mT in the edge cell at 110 mT; the dip is field independent).
eta = 1 approximately flattens the internal field across the guide at 90 deg, removing the edge wells; eta = 0 is the
plain guide. The field is applied in both models: strip.Strip (StripCtl here) and the rotating-field FDFD
(scripts/bendmap/rotfield.py, env EDGE_ETA / EDGE_BE_MT / EDGE_LAM_NM)."""
import math
import numpy as np
from strip import Strip

BE_MT, LAM_NM = 62.0, 42.0


def profile_nm(y_nm, w_nm, eta=1.0, be_mt=BE_MT, lam_nm=LAM_NM):
    """Delta B (T) at positions y_nm in [0, w_nm] across the guide."""
    s1 = np.clip(y_nm, 0, None); s2 = np.clip(w_nm - y_nm, 0, None)
    g = np.exp(-s1 / lam_nm) + np.exp(-s2 / lam_nm) - 2 * math.exp(-w_nm / (2 * lam_nm))
    return eta * be_mt * 1e-3 * g


class StripCtl(Strip):
    """Strip with the extra edge field along the bias direction (cell centres)."""
    def __init__(self, *a, eta=1.0, be_mt=BE_MT, lam_nm=LAM_NM, **kw):
        self._ctl = (eta, be_mt, lam_nm)
        super().__init__(*a, **kw)

    def _gb(self):
        if not hasattr(self, "_gbv"):
            eta, be, lam = self._ctl
            y_nm = (np.arange(self.N) + 0.5) * self.dy * 1e9
            self._gbv = profile_nm(y_nm, self.N * self.dy * 1e9, eta, be, lam) / (4e-7 * math.pi)     # A/m
        return self._gbv

    def _H(self, th):
        c, s = np.cos(th), np.sin(th)
        a, Ms = self.aex, self.mat.Ms
        psi = math.radians(self.psi_deg)
        hb = self.Hb + self._gb()
        Hx = hb * math.cos(psi) + a * (self.Ly @ c)
        Hy = hb * math.sin(psi) + a * (self.Ly @ s) - Ms * (self.N0yy @ s)
        return Hx, Hy

    def energy(self, th):
        c, s = np.cos(th), np.sin(th)
        Hx, Hy = self._H(th)
        psi = math.radians(self.psi_deg)
        hb = self.Hb + self._gb()
        hbx, hby = hb * math.cos(psi), hb * math.sin(psi)
        return float(-(hbx * c + hby * s).sum() - 0.5 * (c * (Hx - hbx) + s * (Hy - hby)).sum())


def hfun_factory(eta=1.0, be_mt=BE_MT, lam_nm=LAM_NM, xdisc=10e-9, dy=10e-9):
    def hfun(mat, w_nm, d_nm, B, psi):
        return StripCtl(mat, w_nm * 1e-9, d_nm * 1e-9, B, psi, dy=dy, x_disc=xdisc, eta=eta, be_mt=be_mt, lam_nm=lam_nm)
    return hfun


# ---------------------------------------------------------------------------------------------- exact-dip control (used)
# 2026-12-08 finding: flattening the internal field (eta = 1 of the analytic profile, or the exact dip below) does NOT remove
# the edge pair at 90 deg (edge fraction 0.82 with a flat 79.5 mT field at 110 mT), so the edge modes are not only trapped
# by the static field well. The control used in the rotating-field runs is an edge BARRIER: eta x the exact 90-deg dip, eta = 2,
# for which the lowest 90-deg band is the fundamental (S1 0.92, edge 0.00).
import json as _json
import os as _os
DIP_FILE = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data", "edge_dip_w350.json")


def exact_dip_mT(w_nm=350, B=0.11):
    """field-independent demag dip of the guide magnetized across: H_int(centre) - H_int(y) at 90 deg (cell centres, mT)."""
    if w_nm == 350 and _os.path.exists(DIP_FILE):
        return np.array(_json.load(open(DIP_FILE))["dip_mT"])
    from strip import YIG
    S = Strip(YIG, w_nm * 1e-9, 100e-9, B, 90.0, dy=10e-9)
    h = S.Hint_mT()
    dip = h[S.N // 2] - h
    if w_nm == 350:
        _json.dump({"w_nm": 350, "B_T": B, "y_nm": ((np.arange(S.N) + 0.5) * 10).tolist(), "dip_mT": dip.tolist(),
                    "note": "H_int(centre) - H_int(y) of the 350 x 100 nm^2 YIG guide at 90 deg (strip solver)"},
                   open(DIP_FILE, "w"), indent=1)
    return dip


class StripDip(Strip):
    """Strip with eta x the exact 90-deg dip added along the bias at every angle."""
    def __init__(self, *a, eta=2.0, **kw):
        self._eta = eta
        super().__init__(*a, **kw)

    def _gb(self):
        if not hasattr(self, "_gbv"):
            self._gbv = self._eta * exact_dip_mT(round(self.N * self.dy * 1e9)) * 1e-3 / (4e-7 * math.pi)
        return self._gbv

    _H = StripCtl._H
    energy = StripCtl.energy


def hfun_dip(eta=2.0, xdisc=10e-9, dy=10e-9):
    def hfun(mat, w_nm, d_nm, B, psi):
        return StripDip(mat, w_nm * 1e-9, d_nm * 1e-9, B, psi, dy=dy, x_disc=xdisc, eta=eta)
    return hfun


def node_profile_T(n_cells, eta=2.0, dy_nm=10.0):
    """eta x dip interpolated to the n_cells + 1 FDFD nodes across the guide (T); clamped at the edge nodes."""
    dip = exact_dip_mT(round(n_cells * dy_nm))
    yc = (np.arange(n_cells) + 0.5) * dy_nm
    yn = np.arange(n_cells + 1) * dy_nm
    return eta * np.interp(yn, yc, dip) * 1e-3
