"""Fig. 5: Hilbert metric on a convex body K (unit disk). Balls of equal Hilbert radius shrink towards the boundary:
distance to the boundary is infinite. A projective map preserving K is an isometry of d_K."""

import numpy as np
from matplotlib import pyplot as plt

from utils import C, disk_axes, save_figure


def hilbert(x, y):
    # d_K(x,y)=log R(a,b,x,y) for the unit disk; x,y arrays (...,2)
    d = y - x

    def tparam(sign):
        A = (d**2).sum(-1)
        B = 2 * (x * d).sum(-1)
        Cc = (x**2).sum(-1) - 1
        disc = np.sqrt(np.maximum(B**2 - 4 * A * Cc, 0))
        return (-B + sign * disc) / (2 * A)

    tb = tparam(+1)
    ta = tparam(-1)  # a=x+ta d, b=x+tb d ; x at t=0, y at t=1
    # |ay|/|ax| * |bx|/|by| with parameters
    return np.log(((1 - ta) / (0 - ta)) * ((tb - 0) / (tb - 1)))



def create_figure() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.3))
    g = np.linspace(-1, 1, 700)
    X, Y = np.meshgrid(g, g)
    P = np.stack([X, Y], -1)
    inside = (X**2 + Y**2) < 0.9995
    ax = axs[0]

    disk_axes(ax, "Hilbert balls of radius 0.5, 1, 1.5, 2 (disk $K$)")

    for c, col in [
        ((0, 0), C["blue"]),
        ((0.55, 0.1), C["red"]),
        ((-0.35, -0.6), C["green"]),
    ]:
        x0 = np.array(c)[None, None, :] * np.ones_like(P)
        with np.errstate(all="ignore"):
            D = np.where(inside, hilbert(x0, P), np.nan)
        D = np.nan_to_num(D, nan=99)
        ax.contour(X, Y, D, levels=[0.5, 1, 1.5, 2], colors=col, linewidths=1.3)
        ax.plot(*c, "o", color=col)

    ax = axs[1]
    disk_axes(
        ax,
        "$f(K)\\subset \\mathrm{int}(K)$ for projective $f$:\nimages $f^k(K)$, $k=0,\\dots,4$",
    )
    Lf = np.array([[0.55, 0.0, 0.25], [0, 0.45, 0], [0.30, 0.0, 1.0]])
    th = np.linspace(0, 2 * np.pi, 500)
    circ = np.c_[np.cos(th), np.sin(th), np.ones_like(th)]

    cols = plt.cm.cividis(np.linspace(0, 0.9, 5))
    M = np.eye(3)

    for k in range(5):
        Q = circ @ M.T
        Q = Q[:, :2] / Q[:, 2:3]
        ax.fill(Q[:, 0], Q[:, 1], color=cols[k], alpha=0.35, lw=0)
        ax.plot(Q[:, 0], Q[:, 1], color=cols[k], lw=1.4)
        M = Lf @ M

    ax.text(
        0,
        -1.12,
        "each $f^k(K)$ is an ellipse inside the previous one: by the\nstandard Hilbert-metric argument $f$ contracts $d_K$ (paper Sect. 8-9)",
        ha="center",
        va="top",
        fontsize=11,
    )
    save_figure(fig, "fig5_hilbert.png")
