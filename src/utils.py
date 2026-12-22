"""Shared helpers: chaos game on P^2 / P^1 with homogeneous coordinates, disk-model plotting."""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike, NDArray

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
C = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
}


def output_path(filename: str) -> Path:
    """Return an output path, creating the configured figures directory."""
    configured = os.environ.get("PROJECTIVE_IFS_OUTPUT_DIR")
    directory = (
        Path(configured) if configured else Path(__file__).parent.parent / "figures"
    )
    directory.mkdir(parents=True, exist_ok=True)
    return directory / filename


def save_figure(fig: Figure, filename: str) -> None:
    """Save a Matplotlib figure in the configured figures directory."""
    fig.savefig(output_path(filename))


def chaos_game(
    mats: Sequence[NDArray[np.float64]] | NDArray[np.float64],
    n_chains: int = 3000,
    n_steps: int = 60,
    keep_last: int = 20,
    seed: int = 0,
    probs: Sequence[float] | None = None,
) -> NDArray[np.float64]:
    """Run many parallel chains x -> L_m x (homogeneous coordinates, renormalised each step).
    Returns array (n_chains*keep_last, dim) of unit vectors (up to sign).

    Args:
        mats: Sequence of projective matrices (or a single array of shape (n_maps,
            dim, dim)).
        n_chains: Number of parallel chains to run.
        n_steps: Number of steps to run each chain.
        keep_last: Number of last steps to keep for each chain.
        seed: Random seed for reproducibility.
        probs: Optional probabilities for choosing each map. If None, uniform probabilities are used.

    Returns:
        Array of shape (n_chains*keep_last, dim) containing the last `keep_last` points of each chain, renormalised to unit length.

    """
    rng = np.random.default_rng(seed)
    d = mats[0].shape[0]
    X: NDArray[np.float64] = rng.normal(size=(n_chains, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    M: NDArray[np.float64] = np.array(mats)
    out: list[NDArray[np.float64]] = []
    for s in range(n_steps):
        idx = rng.choice(len(mats), size=n_chains, p=probs)
        X = np.einsum("nij,nj->ni", M[idx], X)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        if s >= n_steps - keep_last:
            out.append(X.copy())
    return np.concatenate(out)


def to_disk(P: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Disk model of P^2: representative on the upper hemisphere (z>=0), orthogonal projection to (x,y)."""
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    P = P * np.where(P[:, 2:3] < 0, -1, 1)
    return P[:, 0], P[:, 1]


def disk_axes(ax: Axes, title: str | None = None) -> None:
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), color="k", lw=1.2)
    ax.set_xlim(-1.03, 1.03)
    ax.set_ylim(-1.03, 1.03)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title)


def density_disk(
    ax: Axes,
    P: NDArray[np.float64],
    res: int = 500,
    cmap: str = "magma",
    gamma: float = 0.5,
    vmax_q: float = 99.7,
) -> NDArray[np.float64]:
    x, y = to_disk(P)
    H, _, _ = np.histogram2d(x, y, bins=res, range=[[-1, 1], [-1, 1]])
    H = H.T
    v = np.percentile(H[H > 0], vmax_q) if (H > 0).any() else 1
    img = np.clip(H / v, 0, 1) ** gamma
    ax.imshow(
        img,
        origin="lower",
        extent=(-1.0, 1.0, -1.0, 1.0),
        cmap=cmap,
        interpolation="nearest",
    )
    return img


def line_density(
    normals: Sequence[ArrayLike] | NDArray[np.float64],
    res: int = 500,
    n_pts: int = 400,
    rng: Any | None = None,
) -> NDArray[np.float64]:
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
