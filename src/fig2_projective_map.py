"""Fig. 2: what a projective map does. (a) points of P^2 as lines through 0 in R^3, chart = plane z=1.
(b) grid in the chart and its image under a projective map (lines stay lines, parallels meet, a line goes to infinity)."""

import numpy as np
from matplotlib import pyplot as plt

from utils import C, save_figure

L: np.ndarray = np.array(
    [[1.0, 0, 0], [0, 1.0, 0], [0.6, 0.3, 1.0]]
)  # (x,y,1)->(x,y,0.6x+0.3y+1)


def create_figure() -> None:
    fig = plt.figure(figsize=(14, 4.6))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    xx, yy = np.meshgrid(np.linspace(-1.5, 1.5, 2), np.linspace(-1.5, 1.5, 2))
    ax.plot_surface(xx, yy, np.ones_like(xx), alpha=0.25, color=C["sky"])

    for p in [(-1, -0.5), (0.4, 0.9), (1.1, -0.8)]:
        v = np.array([p[0], p[1], 1.0])
        s = np.linspace(-1.6, 1.6, 2)
        ax.plot(s * v[0], s * v[1], s * v[2], color=C["orange"], lw=2)
        ax.scatter(*v, color=C["red"], s=35)

    ax.plot([-1.5, 1.5], [0, 0], [0, 0], "k", lw=0.6)
    ax.set_title("point of $\\mathbb{P}^2$ = line through 0;\nchart = plane $z=1$")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.zaxis.set_ticks([])
    ax.view_init(18, -60)

    # grid
    def img(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply the projective map and return affine-chart coordinates and depths.

        Args:
            P: Array with shape ``(n, 2)`` containing points in the source chart.

        Returns:
            A pair ``(Q, w)`` where ``Q`` contains the mapped affine coordinates
            and ``w`` contains the corresponding homogeneous third coordinates.
        """
        Q = (L @ np.c_[P, np.ones(len(P))].T).T
        with np.errstate(all="ignore"):
            return Q[:, :2] / Q[:, 2:3], Q[:, 2]

    ax = fig.add_subplot(1, 3, 2)
    t = np.linspace(-3, 3, 600)
    for c in np.linspace(-3, 3, 25):
        for P in (np.c_[t, np.full_like(t, c)], np.c_[np.full_like(t, c), t]):
            w = 0.6 * P[:, 0] + 0.3 * P[:, 1] + 1
            for sgn, col in ((1, C["blue"]), (-1, C["red"])):
                R = np.where((np.sign(w) == sgn)[:, None], P, np.nan)
                ax.plot(R[:, 0], R[:, 1], color=col, lw=0.8)

    xs = np.linspace(-3.2, 3.2, 10)
    ax.plot(
        xs,
        -(0.6 * xs + 1) / 0.3,
        color="k",
        ls="--",
        lw=2,
        label="line sent to infinity",
    )
    ax.set_xlim(-3.1, 3.1)
    ax.set_ylim(-3.1, 3.1)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("source grid (chart $z=1$)")
    ax = fig.add_subplot(1, 3, 3)

    for c in np.linspace(-3, 3, 25):
        for P in (np.c_[t, np.full_like(t, c)], np.c_[np.full_like(t, c), t]):
            Q, w = img(P)
            Q = np.where((np.abs(w) > 0.05)[:, None], Q, np.nan)
            # break line at the pole (sign change of w)
            for sgn, col in ((1, C["blue"]), (-1, C["red"])):
                R = np.where((np.sign(w) == sgn)[:, None], Q, np.nan)
                ax.plot(R[:, 0], R[:, 1], color=col, lw=1)

    ax.set_xlim(-8, 8)
    ax.set_ylim(-8, 8)
    ax.set_aspect("equal")
    ax.set_title(
        "image: lines stay lines, parallels meet;\nred part: the side that was crossed by the\nline sent to infinity"
    )
    save_figure(fig, "fig2_projective_map.png")
