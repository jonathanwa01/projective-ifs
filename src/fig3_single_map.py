"""Fig. 3 (Example 1): a single projective map has an attractor iff L has a dominant real eigenvalue.
Attractor = the dominant eigenvector (a point), hyperplane repeller = span of the other eigenvectors (a line in P^2)."""

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from utils import C, disk_axes, save_figure, to_disk

# Constants
S: NDArray[np.float64] = np.array([[1, 0.6, -0.3], [0.2, 1, 0.5], [0.1, -0.4, 1.0]])
D: NDArray[np.float64] = np.diag([3.0, 1.4, 1.0])

L: NDArray[np.float64] = S @ D @ np.linalg.inv(S)
w: NDArray[np.complex128]
V: NDArray[np.complex128]
w, V = np.linalg.eig(L)
i: int = int(np.argmax(w.real))
att: NDArray[np.float64] = V[:, i].real

rep_normal = np.linalg.inv(S)[0]  # first row of S^-1 annihilates the other eigenvectors
rng = np.random.default_rng(2)
X0: NDArray[np.float64] = rng.normal(size=(40, 3))
X0 /= np.linalg.norm(X0, axis=1, keepdims=True)


def projective_step(
    points: NDArray[np.float64], map_matrix: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Apply a projective map and normalize the resulting homogeneous vectors.

    Args:
        points: Point vectors with shape ``(n, 3)``.
        map_matrix: Matrix representing the projective map.

    Returns:
        Normalized image vectors with shape ``(n, 3)``.
    """
    images = np.einsum("ij,nj->ni", map_matrix, points)
    return images / np.linalg.norm(images, axis=1, keepdims=True)


def repeller_curve(
    normal: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Construct a representative curve for the projective repeller line.

    Args:
        normal: Normal vector of the repeller plane.

    Returns:
        Three-dimensional coordinates of the representative curve.
    """
    angles = np.linspace(0, np.pi, 400)
    a = np.cross(normal, [1, 0.3, 0.7])
    a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    return np.outer(np.cos(angles), a) + np.outer(np.sin(angles), b)


def create_figure() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, title in zip(
        axs,
        (
            "orbits of 40 random points under $f$",
            "same map, affine chart $z=1$: the picture is not Euclidean-contractive",
        ),
    ):
        ax = axs[0]
        disk_axes(ax, "disk model of $\\mathbb{P}^2$: orbits of 40 points under $f$")
        # repeller line
        Q = repeller_curve(rep_normal)
        x, y = to_disk(Q)
        o = np.argsort(np.arctan2(y, x))

        ax.plot(x, y, ".", ms=1.5, color=C["red"], label="hyperplane repeller (a line)")
        X = X0.copy()
        for k in range(14):
            Y = projective_step(X, L)

            for u, v in zip(X, Y):
                # draw short segment along the shorter arc
                if u @ v < 0:
                    v = -v
                s = np.linspace(0, 1, 8)[:, None]
                seg = (1 - s) * u + s * v
                xx, yy = to_disk(seg)
                if np.hypot(xx[0] - xx[-1], yy[0] - yy[-1]) < 0.6:
                    ax.plot(xx, yy, color=C["blue"], lw=0.8, alpha=0.7)
            X = Y
        ax.scatter(
            *to_disk(att[None]),
            s=140,
            marker=".",
            color=C["orange"],
            zorder=5,
            edgecolor="k",
            label="attractor (dominant eigenvector)",
        )
        ax.legend(
            loc="lower center", fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.14)
        )
        ax = axs[1]
        ax.axis("off")
        ax.text(
            0, 0.9, "$L_f = S\\,\\mathrm{diag}(3,\\,1.4,\\,1)\\,S^{-1}$", fontsize=15
        )
        ax.text(0, 0.7, "eigenvalues: 3 > 1.4 > 1", fontsize=14)
        ax.text(
            0,
            0.5,
            "dominant eigenvalue $\\Rightarrow$ attractor = point\n(Example 1, Theorem 1)",
            fontsize=14,
        )
        ax.text(
            0,
            0.28,
            "repeller = line spanned by the other\neigenvectors; every point off it flows\nto the attractor",
            fontsize=14,
        )
        ax.text(
            0,
            0.05,
            "Euclidean contrast: a single affine map\nneeds all eigenvalues $|\\lambda|<1$.",
            fontsize=14,
            color=C["blue"],
        )
    save_figure(fig, "fig3_single_map.png")
