"""Fig. 1: Euclidean (affine) IFS baseline. (a) Hutchinson operator on a set: Sierpinski triangle, k=0..4.
(b) chaos game for Barnsley's fern. Both are contractive on all of R^2."""

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from utils import C, save_figure

V: np.ndarray = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])


def maps() -> list[Callable[[np.ndarray], np.ndarray]]:
    """Create the three affine maps used to construct the Sierpinski triangle."""

    def make_map(v: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        """Create an affine map for a fixed Sierpinski vertex."""

        def affine(P: np.ndarray) -> np.ndarray:
            """Apply the affine map to a set of points or triangle vertices."""
            return 0.5 * P + 0.5 * v

        return affine

    return [make_map(v) for v in V]


def tri_iter(k: int) -> list[np.ndarray]:
    """Apply the Sierpinski Hutchinson operator ``k`` times to the initial triangle.

    Args:
        k: Number of Hutchinson-operator iterations.

    Returns:
        Triangle vertex arrays from the final iteration.
    """
    tris = [V.copy()]
    for _ in range(k):
        tris = [0.5 * T + 0.5 * v for T in tris for v in V]
    return tris


def create_figure() -> None:
    fig = plt.figure(figsize=(14, 3.4))
    for k in range(5):
        ax = fig.add_subplot(1, 6, k + 1)
        for T in tri_iter(k):
            ax.add_patch(Polygon(T, closed=True, fc=C["blue"], ec="none"))
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 0.9)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"$\\mathcal{{F}}^{{{k}}}(B)$")
    # fern by chaos game
    fern = [
        (np.array([[0, 0], [0, 0.16]]), np.zeros(2), 0.01),
        (np.array([[0.85, 0.04], [-0.04, 0.85]]), np.array([0, 1.6]), 0.85),
        (np.array([[0.2, -0.26], [0.23, 0.22]]), np.array([0, 1.6]), 0.07),
        (np.array([[-0.15, 0.28], [0.26, 0.24]]), np.array([0, 0.44]), 0.07),
    ]
    rng = np.random.default_rng(0)
    x = np.zeros(2)
    pts = []
    for i in range(120000):
        j = rng.choice(4, p=[f[2] for f in fern])
        x = fern[j][0] @ x + fern[j][1]
        if i > 20:
            pts.append(x.copy())
    pts = np.array(pts)
    ax = fig.add_subplot(1, 6, 6)
    ax.plot(pts[:, 0], pts[:, 1], ",", color=C["green"])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("chaos game")
    fig.suptitle(
        "Euclidean IFS: contractions on $\\mathbb{R}^2$; the attractor emerges from any starting set",
        y=1.05,
    )
    save_figure(fig, "fig1_affine_baseline.png")
