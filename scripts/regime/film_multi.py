"""Validity check of the one-mode (uniform-through-thickness) model: dipole-exchange spin waves of an in-plane film with
the lowest N unpinned thickness modes coupled by the full dipolar matrix (Kalinikos-Slavin without the diagonal
approximation), parameterised by material and thickness. Same equations as scripts/ipopt/pssw_twomode.py (which is fixed to
100 nm YIG); N = 1 reproduces the closed-form lowest-mode formula used by the strip solver's film limit.
For the regime maps: BV-direction (k || M) band minimum (f_min, k_min) of the lowest branch for N = 1 and N = 4, and the
first PSSW at k = 0, so that the maps can flag where the one-cell-thickness model is no longer quantitative.
"""
from __future__ import annotations

import _env  # noqa: F401

import math

import numpy as np

NZ = 200


class FilmMulti:
    def __init__(self, mat, d, N, kmax=400e6, nk=2001):
        self.mat, self.d, self.N = mat, d, N
        self.ks = np.linspace(0, kmax, nk)
        z = (np.arange(NZ) + 0.5) / NZ * d - d / 2
        ph = [np.full(NZ, 1 / math.sqrt(d))] + [math.sqrt(2 / d) * np.cos(n * math.pi * (z / d + 0.5)) for n in range(1, N)]
        ph = np.array(ph)
        dz = d / NZ
        s = np.abs(np.arange(NZ)[:, None] - np.arange(NZ)[None, :]) * dz
        sg = np.sign(np.arange(NZ)[:, None] - np.arange(NZ)[None, :])
        P = np.zeros((nk, N, N)); Q = np.zeros((nk, N, N))
        for i, k in enumerate(self.ks):
            x = k * dz / 2
            if x < 1e-9:
                continue
            sh = (math.sinh(x) / x) ** 2
            Kp = np.exp(-k * s) * sh
            np.fill_diagonal(Kp, 2 / (k * dz) - 2 * (1 - math.exp(-k * dz)) / (k * dz) ** 2)
            Kq = sg * np.exp(-k * s) * sh
            Kp *= (k / 2) * dz * dz; Kq *= (k / 2) * dz * dz
            P[i] = ph @ Kp @ ph.T
            Q[i] = ph @ Kq @ ph.T
        self.P, self.Q = P, Q

    def omegas(self, k, phi, B):
        """positive eigenfrequencies (GHz, ascending) for 1D arrays k (1/m), phi (rad)."""
        k = np.atleast_1d(np.asarray(k, float)); phi = np.broadcast_to(np.asarray(phi, float), k.shape)
        N, mat = self.N, self.mat
        P = np.stack([np.stack([np.interp(k, self.ks, self.P[:, a, b]) for b in range(N)], -1) for a in range(N)], -2)
        Q = np.stack([np.stack([np.interp(k, self.ks, self.Q[:, a, b]) for b in range(N)], -1) for a in range(N)], -2)
        fH, FM, LAM, D = mat.fH(B), mat.fM, mat.lex ** 2, self.d
        wn = np.stack([fH + FM * LAM * (k ** 2 + (n * math.pi / D) ** 2) for n in range(N)], -1)
        s = np.sin(phi)[:, None, None]
        I = np.eye(N)[None]
        M = np.zeros((len(k), 2 * N, 2 * N), complex)
        M[:, :N, :N] = -1j * FM * s * Q
        M[:, :N, N:] = -wn[:, :, None] * I + FM * (P - I)
        M[:, N:, :N] = wn[:, :, None] * I + FM * s ** 2 * P
        M[:, N:, N:] = 1j * FM * s * Q
        w = np.real(1j * np.linalg.eigvals(M))
        return np.sort(w, -1)[:, N:]


def bv_dip(film: FilmMulti, B, kmax=None):
    """lowest-branch band minimum along M: (f_min GHz, k_min rad/um), and the k = 0 frequencies of the branches."""
    ks = np.linspace(2e4, kmax or film.ks[-1] * 0.98, 4000)
    w = film.omegas(ks, 0.0, B)[:, 0]
    i = int(np.argmin(w))
    lo, hi = ks[max(i - 2, 0)], ks[min(i + 2, len(ks) - 1)]
    kk = np.linspace(lo, hi, 400)
    ww = film.omegas(kk, 0.0, B)[:, 0]
    j = int(np.argmin(ww))
    return float(ww[j]), float(kk[j] / 1e6)


def pssw1(mat, d, B):
    fH, FM = mat.fH(B), mat.fM
    e1 = fH + FM * mat.lex ** 2 * (math.pi / d) ** 2
    return math.sqrt(e1 * (e1 + FM))
