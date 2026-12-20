"""Fig. 4: attractor and hyperplane repeller of projective IFS on P^2 (cf. paper Fig. 1).
Repeller = union of lines whose normals form the attractor of the adjoint IFS F^t (transposed matrices), Theorem 3."""

from collections.abc import Sequence

import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import maximum_filter

from utils import C, chaos_game, disk_axes, line_density, save_figure, to_disk


def conj(
    g: NDArray[np.float64], mats: list[NDArray[np.float64]]
) -> list[NDArray[np.float64]]:
    """Conjugate projective matrices by an invertible matrix.

    Args:
        g: Conjugating matrix.
        mats: Matrices to conjugate.

    Returns:
        Matrices ``g @ M @ g^-1`` for each input matrix.
    """
    gi = np.linalg.inv(g)
    return [g @ M @ gi for M in mats]


# affine Sierpinski in homogeneous coords (x,y,1)
Vt: list[tuple[float, float]] = [
    (0, 0),
    (1, 0),
    (0.5, np.sqrt(3) / 2),
]
aff: list[NDArray[np.float64]] = [
    np.array([[0.5, 0, 0.5 * v[0]], [0, 0.5, 0.5 * v[1]], [0, 0, 1.0]])
    for v in Vt
]

# put chart centre at the middle of the triangle, then a perspective map g
center: NDArray[np.float64] = np.array(
    [[1, 0, -0.5], [0, 1, -0.29], [0, 0, 1.0]]
)
aff = [center @ M @ np.linalg.inv(center) for M in aff]
g: NDArray[np.float64] = np.array([[1.0, 0.1, 0], [0, 1.0, 0], [0.9, 0.5, 1.0]])


# a genuinely projective (non-affine-conjugate) system: three maps with different repelling lines
def proj_map(
    p: NDArray[np.float64],
    lam: Sequence[float],
    S_rest: Sequence[ArrayLike],
) -> NDArray[np.float64]:
    """Construct a projective map with prescribed eigenvectors and eigenvalues.

    Args:
        p: First eigenvector.
        lam: Eigenvalues for the eigenvector basis.
        S_rest: Remaining eigenvectors.

    Returns:
        The corresponding projective matrix.
    """
    S = np.column_stack([p, S_rest[0], S_rest[1]])
    return S @ np.diag(lam) @ np.linalg.inv(S)


P1: NDArray[np.float64] = np.array([-0.6, -0.3, 1.0])
P2: NDArray[np.float64] = np.array([0.6, -0.3, 1.0])
P3: NDArray[np.float64] = np.array([0, 0.65, 1.0])

gen: list[NDArray[np.float64]] = [
    proj_map(P1, [1, 0.6, 0.5], [P2 - P1 + [0, 0, 0.3], [0, 1, 0.5]]),
    proj_map(P2, [1, 0.6, 0.5], [P3 - P2, [1, 0, -0.4]]),
    proj_map(P3, [1, 0.65, 0.5], [P1 - P3, [1, 0.2, 0.3]]),
]


def panel(
    ax: Axes,
    mats: list[NDArray[np.float64]],
    title: str,
    seed: int = 0,
) -> None:
    """Draw an attractor and adjoint-system repeller density in one panel.

    Args:
        ax: Matplotlib axes on which to draw the panel.
        mats: Projective matrices for the system.
        title: Panel title.
        seed: Random seed used for both chaos-game computations.
    """
    A = chaos_game(mats, n_chains=3000, n_steps=60, keep_last=25, seed=seed)
    At = chaos_game(
        [M.T for M in mats], n_chains=1500, n_steps=60, keep_last=1, seed=seed + 1
    )
    Hl = line_density(At[::1], res=520, n_pts=500)

    Hl = maximum_filter(Hl, size=3)
    img = np.log1p(Hl)
    img /= img.max()
    ax.imshow(
        img,
        origin="lower",
        extent=(-1.0, 1.0, -1.0, 1.0),
        cmap=matplotlib.colors.LinearSegmentedColormap.from_list( # type: ignore
            "wo", ["white", C["orange"], C["red"]]
        ),
        vmin=0,
        vmax=1.1,
        interpolation="nearest",
    )
    x, y = to_disk(A)
    ax.plot(x, y, ",", color=C["blue"], alpha=0.6)
    xa, ya = to_disk(At)
    disk_axes(ax, title)


if __name__ == "__main__":
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.3))
    panel(axs[0], aff, "(a) affine Sierpinski IFS")
    panel(axs[1], conj(g, aff), "(b) same IFS through a projective map $g$")
    panel(axs[2], gen, "(c) genuinely projective IFS")
    save_figure(fig, "fig4_attractor_repeller.png")
