"""Input preparation, rotation augmentation and the networks."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

TB_LO, TB_HI, TB_MID, TB_SCALE = 170.0, 310.0, 240.0, 40.0
DISK_R = 62.0


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def prep(xb, centre):
    """(B,128,128) float16 numpy Tb -> (B,2,128,128) tensor: scaled Tb (NaN -> crop median) and validity, both zero
    outside the disk of radius DISK_R around the storm centre, so that rotations about the centre are exact."""
    x = torch.from_numpy(xb.astype(np.float32))
    valid = torch.isfinite(x)
    med = torch.nanmedian(torch.where(valid, x, torch.nan).reshape(len(x), -1), 1).values
    med = torch.where(torch.isfinite(med), med, torch.full_like(med, TB_MID))
    x = torch.where(valid, x, med[:, None, None])
    x = (x.clamp(TB_LO, TB_HI) - TB_MID) / TB_SCALE
    n = x.shape[-1]
    yy, xx = torch.meshgrid(torch.arange(n, dtype=torch.float32), torch.arange(n, dtype=torch.float32), indexing="ij")
    disk = ((yy - centre) ** 2 + (xx - centre) ** 2) <= DISK_R ** 2
    return torch.stack([x * disk, valid.float() * disk], 1)


def rotate(x, angle, centre):
    """Rotate (B,C,H,W) about the storm centre by angle (B,) radians."""
    n = x.shape[-1]
    c = 2 * centre / (n - 1) - 1
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.zeros(len(x), 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = cos, -sin, sin, cos
    theta[:, 0, 2] = c - cos * c + sin * c
    theta[:, 1, 2] = c - sin * c - cos * c
    grid = F.affine_grid(theta, x.shape, align_corners=True)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


class CNN(nn.Module):
    def __init__(self, in_ch=2):
        super().__init__()
        m = torchvision.models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        m.fc = nn.Identity()
        self.body = m
        self.head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        e = self.body(x)
        return self.head(e).squeeze(1) * 50.0 + 60.0, e


@torch.no_grad()
def predict_tta(model, X, centre, dev, n_rot=8, batch=512):
    model.eval()
    out, emb = np.empty(len(X), np.float32), np.empty((len(X), 512), np.float32)
    for a in range(0, len(X), batch):
        xb = prep(X[a:a + batch], centre).to(dev)
        ps, es = [], []
        for k in range(n_rot):
            ang = torch.full((len(xb),), 2 * math.pi * k / n_rot, device=dev)
            p, e = model(rotate(xb, ang, centre) if k else xb)
            ps.append(p)
            es.append(e)
        out[a:a + batch] = torch.stack(ps).mean(0).cpu().numpy()
        emb[a:a + batch] = torch.stack(es).mean(0).cpu().numpy()
    return out, emb
