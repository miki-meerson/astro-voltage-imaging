"""The motion regression of an experiment (the motion_regression step; see utils/motion_regression.py).

    python -m tools.motion_regression --source-dir <experiment folder> --output <motion regression run folder>

It fits every pixel of the astro movie: run it as a Slurm job (cluster-code/run_motion_regression.sh), not from a PC.
"""
from __future__ import annotations

import argparse

from utils.motion_regression import motion_regression_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    print(f"Done. Summary saved to {motion_regression_run(args.source_dir, args.output, log=lambda m: print(m, flush=True))}", flush=True)


if __name__ == "__main__":
    main()
