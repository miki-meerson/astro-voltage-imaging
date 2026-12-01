"""The motion comparison step: which clusters of each motion-controlled hypothesis stay with the motion regressed out (utils/motion_comparison.py). It only reads the saved cluster summaries of
the newest completed STA run of each hypothesis and of its twin, which the app gives as the `pairs` parameter ({hypothesis: {"original": run folder, "twin": run folder}}), so it runs here, not on the cluster."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils import globals_utils as g
from utils.motion_comparison import motion_comparison_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--params-json", default="{}")
    args = ap.parse_args()
    pairs = json.loads(args.params_json or "{}").get(g.MOTION_PAIRS_PARAM) or {}
    missing = sorted(f"{hypothesis} ({kind})" for hypothesis, runs in pairs.items() for kind, folder in runs.items() if not folder or not Path(folder).exists())
    if missing or not pairs:
        raise FileNotFoundError("The motion comparison needs a completed STA run and a completed motion-regressed STA run of every motion-controlled hypothesis; missing: "
                                + (", ".join(missing) or "no hypothesis has the motion control") + ". Run those steps first.")
    motion_comparison_run({hypothesis: (Path(runs["original"]), Path(runs["twin"])) for hypothesis, runs in pairs.items()}, args.output)


if __name__ == "__main__":
    main()
