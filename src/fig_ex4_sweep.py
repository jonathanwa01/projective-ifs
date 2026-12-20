"""Paper Example 4: continuous one-parameter family of projective IFS whose attractor disappears.
The plane y=0 is invariant (second row (0,1,0)), the y-direction is contracted, so the dynamics
of interest takes place on the projective line {y=0} ~ P^1 with the 2x2 matrices below."""

import numpy as np
from matplotlib import pyplot as plt

from utils import C, chaos_game, save_figure


def restricted(t):
    f1 = np.array(
        [[198 * t + 199, -198 * t**2 - 297 * t - 99], [198, -198 * t - 98]], float
    )
    f2 = np.array([[397, -594], [198, -296]], float)
    f3 = np.array([[595, -1485], [198, -494]], float)
    return [f1, f2, f3]


def full(t):
    f1 = np.array(
        [
            [198 * t + 199, 198 * t + 198, -198 * t**2 - 297 * t - 99],
            [0, 1, 0],
            [198, 198, -198 * t - 98],
        ],
        float,
    )
    f2 = np.array([[397, 396, -594], [0, 1, 0], [198, 198, -296]], float)
    f3 = np.array([[595, 594, -1485], [0, 1, 0], [198, 198, -494]], float)
    return [f1, f2, f3]


def angle(P):  # point of P^1 -> angle in [0,pi)
    return np.mod(np.arctan2(P[:, 1], P[:, 0]), np.pi)


if __name__ == "__main__":
    ts = np.linspace(0, 2, 401)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    spread = []
    for t in ts:
        P = chaos_game(restricted(t), n_chains=400, n_steps=150, keep_last=6, seed=3)
        a = angle(P)
        ax.plot(
            np.full_like(a, t),
            a / np.pi,
            ",",
            color=C["blue"],
            alpha=0.5,
            rasterized=True,
        )
        spread.append(np.std(np.cos(2 * a)))
    ax.set_xlabel("parameter t")
    ax.set_ylabel("position on $\\mathbb{P}^1$ (angle / $\\pi$)")
    ax.set_title(
        "Example 4: chaos-game points of $\\mathcal{F}(t)$ on the invariant projective line"
    )
    for t in (0, 1, 2):
        ax.axvline(t, color=C["green"], ls=":", lw=1)
    for t in (0.5, 1.5):
        ax.axvline(t, color=C["red"], ls="--", lw=1)
    save_figure(fig, "ex4_sweep.png")
    print(np.round(spread[::25], 3))
