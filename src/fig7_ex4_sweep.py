"""Fig. 7 + animation: paper Example 4. Limit set of the chaos game for F(t) on the invariant projective line.
NOTE: numerical evidence only. The paper proves (Example 4) that F(0.5), F(1.5) have no attractor."""

import io

import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

from fig_ex4_sweep import restricted
from utils import C, chaos_game, output_path, save_figure


def pos(P: np.ndarray) -> np.ndarray:
    """Convert projective points to positions on a projective-line angle.

    Args:
        P: Array of homogeneous projective points with shape ``(n, 2)``.

    Returns:
        Angles in ``[0, pi)`` corresponding to the input points.
    """
    # x = a/b = tan(phi); phi in (-pi/2,pi/2]
    return np.mod(np.arctan2(P[:, 0], P[:, 1]), np.pi)


def create_figure() -> None:
    ts = np.linspace(0, 2, 601)
    occ = []
    lo = []
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    for t in ts:
        P = chaos_game(restricted(t), n_chains=1500, n_steps=300, keep_last=3, seed=3)
        p = pos(P)
        ax1.plot(
            np.full_like(p, t),
            p / np.pi,
            ",",
            color=C["blue"],
            alpha=0.4,
            rasterized=True,
        )
        h, _ = np.histogram(p, bins=2000, range=(0, np.pi))
        occ.append((h > 0).sum())

    ax1.set_ylabel("position on $\\mathbb{P}^1$\n(angle of $(x,z)$ / $\\pi$)")
    ax1.set_title("Example 4: limit set of $\\mathcal{F}(t)$ as the parameter varies")
    ax2.semilogy(ts, occ, color=C["black"])
    ax2.set_ylabel("occupied bins\n(of 2000)")
    ax2.set_xlabel("parameter $t$")

    ticks = [0, 0.5, 1, 1.5, 2]
    for ax in (ax1, ax2):
        ax.set_xticks(ticks)
        for t in (0, 1, 2):
            ax.axvline(t, color=C["green"], ls=":", lw=1.2)
        for t in (0.5, 1.5):
            ax.axvline(t, color=C["red"], ls=":", lw=1.2)

    ax2.text(
        0.02,
        0.9,
        "green: attractor exists; red: no attractor",
        transform=ax2.transAxes,
        va="top",
        fontsize=10,
    )
    save_figure(fig, "fig7_ex4_sweep.png")
    np.save("/tmp/occ.npy", np.array(occ))
    # animation
    frames = []
    for t in np.linspace(0, 2, 81):
        P = chaos_game(restricted(t), n_chains=1500, n_steps=300, keep_last=3, seed=3)
        ph = 2 * pos(P)
        f, ax = plt.subplots(figsize=(4.4, 4.6))
        th = np.linspace(0, 2 * np.pi, 300)
        ax.plot(np.cos(th), np.sin(th), color="#bbbbbb", lw=5, zorder=0)
        ax.plot(np.cos(ph), np.sin(ph), ".", ms=5, color=C["blue"])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.15, 1.15)
        ax.set_title(f"$t={t:.2f}$")
        b = io.BytesIO()
        f.savefig(b, format="png", dpi=70)
        plt.close(f)
        b.seek(0)
        frames.append(Image.open(b).convert("P"))

    frames[0].save(
        output_path("ex4_sweep.gif"),
        save_all=True,
        append_images=frames[1:] + frames[-2:0:-1],
        duration=90,
        loop=0,
    )
