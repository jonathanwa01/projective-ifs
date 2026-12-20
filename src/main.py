"""Run all figure-generating scripts and collect their outputs."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

FIGURE_SCRIPTS = (
    "fig1_affine_baseline.py",
    "fig2_projective_map.py",
    "fig3_single_map.py",
    "fig4_attractor_repeller.py",
    "fig5_hilbert.py",
    "fig6_index.py",
    "fig_ex4_sweep.py",
    "fig7_ex4_sweep.py",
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

    script_dir = Path(__file__).resolve().parent
    environment = os.environ.copy()
    environment["PROJECTIVE_IFS_OUTPUT_DIR"] = str(output_dir)

    for script_name in FIGURE_SCRIPTS:
        subprocess.run(
            [sys.executable, str(script_dir / script_name)],
            cwd=script_dir,
            env=environment,
            check=True,
        )

    print(f"Figures written to {output_dir}")


if __name__ == "__main__":
    main()
