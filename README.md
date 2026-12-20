# Projective IFS Visualizations

This repository contains the Python code used to create visualizations for a talk
about **real projective iterated function systems** (projective IFSs). It uses
Matplotlib to turn examples and constructions from the accompanying text/paper
into figures for explaining projective maps, attractors and repellers, Hilbert
geometry, and index-related phenomena.

The figures include both introductory material (Euclidean IFSs and projective
coordinates) and examples specific to real projective dynamics. The generated
images are intended as talk or report illustrations, not as numerical proofs.

## Figures

Running the main script generates these outputs:

| Output | Purpose |
| --- | --- |
| `fig1_affine_baseline.png` | Euclidean affine IFS baseline: Hutchinson-operator iterations for the Sierpinski triangle and a Barnsley-fern chaos game. |
| `fig2_projective_map.png` | A projective map in \(\mathbb P^2\): homogeneous points, the affine chart, lines, and an image grid showing parallels meeting. |
| `fig3_single_map.png` | Example 1: a single projective map, its dominant eigenvector attractor, and hyperplane repeller when a dominant real eigenvalue exists. |
| `fig4_attractor_repeller.png` | Attractor and hyperplane repeller for a projective IFS; the repeller is related to the attractor of the adjoint/transposed IFS. |
| `fig5_hilbert.png` | Hilbert metric balls in the unit disk and boundary behavior; illustration of projective maps that preserve a convex body. |
| `fig6_index.png` | \(\mathbb P^1\) index example: attractor clusters, repeller points, and components meeting the attractor. |
| `ex4_sweep.png` | Parameter sweep for the paper's Example 4. |
| `fig7_ex4_sweep.png` | Example 4 limit-set visualization for the invariant projective-line dynamics. |
| `ex4_sweep.gif` | Animated limit-set sweep for Example 4. |

The scripts for these figures are in `src/`; `src/main.py` coordinates all figure
generation.

## Requirements

- Python 3.13 or newer
- [uv](https://docs.astral.sh/uv/) (recommended)

The project dependencies are Matplotlib, NumPy, SciPy, and Pillow. NumPy and
SciPy are used directly or transitively through the numerical and plotting code.

## Setup and run

Install uv:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

From the repository root:

```bash
uv sync
uv run python src/main.py
```

By default, figures are written to `figures/`. Choose another destination with:

```bash
uv run python src/main.py --output-dir path/to/output
```

Relative output paths are resolved from the current working directory.

## Repository layout

- `src/main.py` - command-line entry point and figure-generation coordinator.
- `src/fig*.py` - individual figure and animation code.
- `src/utils.py` - output handling, plotting configuration, and shared
  projective-space/chaos-game helpers.
- `pyproject.toml` - Python and dependency configuration.
- `uv.lock` - reproducible dependency lock file.

## Notes for presenting the material

- A projective point is represented by homogeneous coordinates; the affine chart
  is only one way to display that point.
- Projective maps need not preserve affine parallelism or finiteness: lines stay
  lines, but parallel lines can meet and points may leave or cross the selected
  chart.
- The chaos-game figures use random sampling and a fixed seed in many scripts;
  rerunning should therefore be reproducible, subject to the same environment
  and dependency versions.
- The parameter-sweep and limit-set plots are visual/numerical evidence. Where
  the source discussion proves a statement, this code is not itself a proof.

## License

See [LICENSE](LICENSE).
