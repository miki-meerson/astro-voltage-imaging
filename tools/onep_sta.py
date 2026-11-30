"""Stim-triggered average of a 1P experiment with and without the background regressed out (the 1P STA step; see utils/onep_sta.py).

    python -m tools.onep_sta --source-dir <experiment folder> --output <run folder> [--pre-seconds S] [--bin-ms MS] [--smooth-px PX] [--background-percent P] [--detrend-order N] [--end-seconds S|auto]

It reads the whole corrected movie several times: run it as a Slurm job (cluster-code/run_onep_sta.sh), not from a PC.
"""
from __future__ import annotations

import argparse

from utils.onep_sta import DEFAULTS, run_onep_sta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--pre-seconds", type=float, default=DEFAULTS["pre_seconds"])
    ap.add_argument("--bin-ms", type=float, default=DEFAULTS["bin_ms"])
    ap.add_argument("--smooth-px", type=float, default=DEFAULTS["smooth_px"])
    ap.add_argument("--background-percent", type=float, default=DEFAULTS["background_percent"])
    ap.add_argument("--detrend-order", type=float, default=DEFAULTS["detrend_order"])  # a float: the app passes its settings as numbers
    ap.add_argument("--end-seconds", type=lambda text: None if text == "auto" else float(text), default=DEFAULTS["end_seconds"], help="where a window ends, seconds from the stim start (auto: where the next window starts)")
    args = ap.parse_args()
    summary = run_onep_sta(args.source_dir, args.output, args.pre_seconds, args.bin_ms, args.smooth_px, args.background_percent, int(args.detrend_order), args.end_seconds, log=lambda m: print(m, flush=True))
    print(f"Done. Summary saved to {summary}", flush=True)


if __name__ == "__main__":
    main()
