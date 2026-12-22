"""Fig. 6: the index (paper Prop. 12, Fig. 3 for P^1). P^1 is a circle. Attractor = clusters near x_m=(m,1);
repeller = points near (m-1/2,1). index = number of components of P^1 \\ R that meet the attractor."""

import numpy as np
from matplotlib import pyplot as plt
from numpy.typing import NDArray

from utils import C, chaos_game, save_figure


def Lm(m: int, lam: float) -> NDArray[np.float64]:
    """Construct the projective matrix for map index ``m``.

    Args:
        m: Map index.
        lam: Scaling parameter.

    Returns:
        The two-dimensional homogeneous matrix for the map.
    """
    return np.array(
        [
            [2 * m * lam - 2 * m + 1, 2 * m * (m - 0.5) - m * lam * (2 * m - 1)],
            [2 * lam - 2, 2 * m - lam * (2 * m - 1)],
        ],
        float,
    )


def circ(P: NDArray[np.float64], c: float = 2.0, w: float = 0.9) -> NDArray[np.float64]:
    """Map projective points to display angles on the circle.

    Args:
        P: Array of homogeneous points with shape ``(n, 2)``.
        c: Projective chart recentering parameter.
        w: Angular scaling parameter.

    Returns:
        Display angles corresponding to the input points.
    """
    # point (a,b) of P^1 -> angle on circle; x=a/b is re-centred by a projective map (display only)
    x = P[:, 0] / np.where(np.abs(P[:, 1]) < 1e-300, 1e-300, P[:, 1])
    return 2 * np.arctan2(x - c, w)


def create_figure() -> None:
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.8))
    lam = 10

    for ax, Mn in zip(axs, (2, 3, 4)):
        mats = [Lm(m, lam) for m in range(1, Mn + 1)]
        A = chaos_game(mats, n_chains=2000, n_steps=80, keep_last=5, seed=1)
        R = chaos_game(
            [np.linalg.inv(M) for M in mats],
            n_chains=2000,
            n_steps=80,
            keep_last=5,
            seed=2,
        )

        c0 = (Mn + 1) / 2
        ta = circ(A, c0)
        tr = circ(R, c0)

        ax.plot(
            np.cos(np.linspace(0, 2 * np.pi, 400)),
            np.sin(np.linspace(0, 2 * np.pi, 400)),
            color="#bbbbbb",
            lw=6,
            zorder=0,
        )
        ax.plot(
            1.0 * np.cos(tr),
            1.0 * np.sin(tr),
            ".",
            ms=14,
            color=C["red"],
            alpha=0.5,
            label="repeller $R$",
        )
        ax.plot(
            1.0 * np.cos(ta),
            1.0 * np.sin(ta),
            ".",
            ms=7,
            color=C["blue"],
            label="attractor $A$",
        )

        # count components of circle \\ R touched by A
        ang = np.sort(np.unique(np.round(np.mod(tr, 2 * np.pi), 3)))
        clusters = np.split(ang, np.where(np.diff(ang) > 0.05)[0] + 1)
        cuts = np.array([c.mean() for c in clusters])
        cuts = np.sort(cuts)
        labels = (
            np.searchsorted(cuts, np.mod(ta, 2 * np.pi)) % len(cuts)
            if len(cuts) > 0
            else 0
        )
        idx = len(np.unique(labels))

        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_title(f"$M={Mn}$ maps, $\\lambda=10$:  index $={idx}$")

        if Mn == 2:
            ax.legend(loc="center", frameon=False, fontsize=10)
    fig.suptitle(
        "Index on the projective line (a circle): how many pieces of $\\mathbb{P}^1\\setminus R$ does $A$ occupy?",
        y=1.0,
    )
    save_figure(fig, "fig6_index.png")
