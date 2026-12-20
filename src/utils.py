"""Shared helpers: chaos game on P^2 / P^1 with homogeneous coordinates, disk-model plotting."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 13,
        "axes.titlesize": 14,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)
# colourblind-safe (Okabe-Ito)
C = dict(
    blue="#0072B2",
    orange="#E69F00",
    green="#009E73",
    red="#D55E00",
    purple="#CC79A7",
    sky="#56B4E9",
    yellow="#F0E442",
    black="#000000",
)


def chaos_game(mats, n_chains=3000, n_steps=60, keep_last=20, seed=0, probs=None):
    """Run many parallel chains x -> L_m x (homogeneous coordinates, renormalised each step).
    Returns array (n_chains*keep_last, dim) of unit vectors (up to sign)."""
    rng = np.random.default_rng(seed)
    d = mats[0].shape[0]
    X = rng.normal(size=(n_chains, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    M = np.array(mats)
    out = []
    for s in range(n_steps):
        idx = rng.choice(len(mats), size=n_chains, p=probs)
        X = np.einsum("nij,nj->ni", M[idx], X)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        if s >= n_steps - keep_last:
            out.append(X.copy())
    return np.concatenate(out)


def to_disk(P):
    """Disk model of P^2: representative on the upper hemisphere (z>=0), orthogonal projection to (x,y)."""
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    P = P * np.where(P[:, 2:3] < 0, -1, 1)
    return P[:, 0], P[:, 1]


def disk_axes(ax, title=None):
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), color="k", lw=1.2)
    ax.set_xlim(-1.03, 1.03)
    ax.set_ylim(-1.03, 1.03)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title)


def density_disk(ax, P, res=500, cmap="magma", gamma=0.5, vmax_q=99.7):
    x, y = to_disk(P)
    H, _, _ = np.histogram2d(x, y, bins=res, range=[[-1, 1], [-1, 1]])
    H = H.T
    v = np.percentile(H[H > 0], vmax_q) if (H > 0).any() else 1
    img = np.clip(H / v, 0, 1) ** gamma
    ax.imshow(
        img, origin="lower", extent=[-1, 1, -1, 1], cmap=cmap, interpolation="nearest"
    )
    return img


def line_density(normals, res=500, n_pts=400, rng=None):
    """Accumulate the points of the lines {q: q.p=0} (p in `normals`) in the disk model."""
    H = np.zeros((res, res))
    th = np.linspace(0, np.pi, n_pts)
    for p in normals:
        p = p / np.linalg.norm(p)
        a = np.cross(p, [1.0, 0.3, 0.7])
        a /= np.linalg.norm(a)
        b = np.cross(p, a)
        Q = np.outer(np.cos(th), a) + np.outer(np.sin(th), b)
        x, y = to_disk(Q)
        ix = np.clip(((x + 1) / 2 * res).astype(int), 0, res - 1)
        iy = np.clip(((y + 1) / 2 * res).astype(int), 0, res - 1)
        np.add.at(H, (iy, ix), 1)
    return H
