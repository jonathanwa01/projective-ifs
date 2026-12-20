"""Run all figure-generating scripts and collect their outputs."""

import argparse
import os
from pathlib import Path

from fig1_affine_baseline import create_figure as create_fig1
from fig2_projective_map import create_figure as create_fig2
from fig3_single_map import create_figure as create_fig3
from fig4_attractor_repeller import create_figure as create_fig4
from fig5_hilbert import create_figure as create_fig5
from fig6_index import create_figure as create_fig6
from fig7_ex4_sweep import create_figure as create_fig7
from fig_ex4_sweep import create_figure as create_ex4_sweep


FIGURE_CREATORS = (
    create_fig1,
    create_fig2,
    create_fig3,
    create_fig4,
    create_fig5,
    create_fig6,
    create_ex4_sweep,
    create_fig7,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate all project figures.")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "figures",
        help="Directory for generated figures (default: ../figures)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser()
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    os.environ["PROJECTIVE_IFS_OUTPUT_DIR"] = str(output_dir)
    for create_figure in FIGURE_CREATORS:
        create_figure()

    print(f"Figures written to {output_dir}")


if __name__ == "__main__":
    main()
