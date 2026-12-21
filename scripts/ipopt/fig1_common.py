"""numpy-only helpers shared by the Fig. 1 guide scanners (scripts/ipopt/fig1_guides.py, scripts/fdopt/fv_lead_scan.py)."""
import numpy as np


def freqs_of(spec):
    """'a:b:d,c,...' (GHz) -> sorted list of GHz values"""
    out = []
    for seg in spec.split(","):
        seg = seg.strip()
        if not seg:
            continue
        if ":" in seg:
            a, b, d = (float(v) for v in seg.split(":"))
            out += [round(a + i * d, 6) for i in range(int(round((b - a) / d)) + 1)]
        else:
            out.append(round(float(seg), 6))
    return sorted(set(out))


def pencil(Cm, sv_tol, nmin, nmax):
    """shared-pole matrix pencil (as scripts/ipopt/lead_scan.py) with the order set by the Hankel singular values above
    sv_tol (clipped to [nmin, nmax]). Cm: (n_x, n_snap) complex."""
    n = Cm.shape[0]
    Lp = n // 3
    H = np.stack([Cm[i:i + n - Lp] for i in range(Lp + 1)], 0).reshape(Lp + 1, -1)
    U, S, Vh = np.linalg.svd(H, full_matrices=False)
    n_exp = int(np.clip((S / S[0] > sv_tol).sum(), nmin, nmax))
    Us = U[:, :n_exp]
    z = np.linalg.eigvals(np.linalg.pinv(Us[:-1]) @ Us[1:])
    V = np.stack([z[j] ** np.arange(n) for j in range(n_exp)], 1)
    amps = np.linalg.lstsq(V, Cm, rcond=None)[0]
    resid = float(np.linalg.norm(Cm - V @ amps) / np.linalg.norm(Cm))
    return z, amps, resid, S[:nmax + 2] / S[0]


def signed_profile(a):
    """phase-aligned real profile (normalised to max |.| = 1) and its number of interior sign changes (|value| > 0.15)."""
    j = int(np.argmax(np.abs(a)))
    r = np.real(a * np.exp(-1j * np.angle(a[j])))
    r = r / max(np.abs(r).max(), 1e-300)
    s = np.sign(r[np.abs(r) > 0.15])
    return r, int((s[1:] != s[:-1]).sum())
