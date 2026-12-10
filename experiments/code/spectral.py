"""Rotation-invariant azimuthal-spectral representation of a storm-centred IR image.

Each image is resampled on rings around the storm centre (radii 1, 3, ..., 61 px, about 8-480 km; 64 azimuths) and
described ring by ring by quantities that do not change when the image is rotated about the centre:
  * azimuthal Fourier amplitudes |c_k| for wavenumbers k = 0..6 (k = 0 is the ring mean),
  * ring order statistics (min, p10, p50, p90, max) and standard deviation,
  * for k = 1..3, the phase of c_k at this ring relative to the next ring outward (cos, sin), which encodes
    spiral pitch and vortex tilt; a rotation shifts both phases by the same amount, so the difference is invariant.
The result is a (19 channels x 31 rings) array per image.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

import common as C

RADII = np.arange(1, 62, 2, dtype=np.float32)
N_AZ = 64
K_AMP, K_PHASE = 7, (1, 2, 3)
TB_MID = 240.0
CHANNELS = ([f"amp{k}" for k in range(K_AMP)] + ["min", "p10", "p50", "p90", "max", "std"]
            + [f"{f}{k}" for k in K_PHASE for f in ("cosdphi", "sindphi")])


def fill(x):
    """NaN -> crop median (or 240 K)."""
    x = x.astype(np.float32)
    med = np.nanmedian(x.reshape(len(x), -1), axis=1)
    med = np.where(np.isfinite(med), med, TB_MID)
    return np.where(np.isfinite(x), x, med[:, None, None])


def polar_grid(centre, size=128, dev="cpu"):
    th = torch.arange(N_AZ, dtype=torch.float32) * (2 * np.pi / N_AZ)
    r = torch.from_numpy(RADII)
    col = centre + r[:, None] * torch.cos(th)[None, :]
    row = centre + r[:, None] * torch.sin(th)[None, :]
    g = torch.stack([2 * col / (size - 1) - 1, 2 * row / (size - 1) - 1], -1)
    return g[None].to(dev)


def features(X, centre, dev, batch=1024):
    """(N,128,128) Tb -> (N, 19, 31) float32."""
    grid = polar_grid(centre, X.shape[-1], dev)
    out = np.empty((len(X), len(CHANNELS), len(RADII)), np.float32)
    for a in range(0, len(X), batch):
        xb = torch.from_numpy(fill(X[a:a + batch])).to(dev)[:, None]
        ring = F.grid_sample(xb, grid.expand(len(xb), -1, -1, -1), mode="bilinear", align_corners=True)[:, 0]
        ring = ring.cpu().double()
        c = torch.fft.rfft(ring, dim=-1) / N_AZ
        amp = c[..., :K_AMP].abs()
        amp[..., 1:] *= 2
        q = torch.quantile(ring, torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], dtype=ring.dtype), dim=-1).permute(1, 2, 0)
        sd = ring.std(-1, keepdim=True)
        ph = []
        for k in K_PHASE:
            z = c[..., k] * torch.conj(torch.roll(c[..., k], -1, dims=1))
            z[:, -1] = 0
            u = z / z.abs().clamp(min=1e-9)
            ph += [u.real, u.imag]
        f = torch.cat([amp, q, sd, torch.stack(ph, -1)], -1)
        out[a:a + batch] = f.permute(0, 2, 1).float().numpy()
    return out


def flat(F3):
    return F3.reshape(len(F3), -1)


def flat_names():
    return [f"{c}@r{int(r)}" for c in CHANNELS for r in RADII]


def build(archive, years, tag, allow=()):
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    X, rows = (C.load_hursat if archive == "hursat" else C.load_abi)(years, allow_protected=allow)
    Fz = features(X, C.CENTRE[archive], dev)
    keys = np.array([f"{r['sid']}|{r['time']}|{r['sat']}" for r in rows])
    C.FEAT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.FEAT / f"spec_{tag}.npz", F=Fz, keys=keys)
    print(tag, Fz.shape, "finite share", float(np.isfinite(Fz).mean()))


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "dev":
        build("hursat", C.DEV_YEARS, "hursat_dev")
    elif which == "abi-tune":
        build("abi", C.ABI_TUNE, "abi_tune")
    else:
        raise SystemExit("protected sets are featurised only by freeze_and_test.py")
