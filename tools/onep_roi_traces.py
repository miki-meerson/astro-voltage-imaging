"""The traces of the ROIs of a 1P experiment in its whole corrected movie (the 1P ROI traces step; see utils/onep_roi_traces.py).

    python -m tools.onep_roi_traces --source-dir <experiment folder> --roi-run <ROI run folder> --output <run folder>

It reads the whole corrected movie: run it as a Slurm job (cluster-code/run_onep_roi_traces.sh), not from a PC.
"""
from __future__ import annotations

import argparse

from utils.onep_roi_traces import run_onep_roi_traces


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--roi-run", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    path = run_onep_roi_traces(args.source_dir, args.roi_run, args.output, log=lambda m: print(m, flush=True))
    print(f"Done. Traces saved to {path}", flush=True)


if __name__ == "__main__":
    main()
