"""Score benchmark predictions with TrackEval's MOT17 preprocessing."""

import argparse
import json
import shutil
from pathlib import Path

import trackeval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    sequences = {
        p.name: None
        for p in args.predictions.iterdir()
        if p.is_dir() and (p / "tracks.txt").exists()
    }
    root = args.predictions / "evaluation"
    for name in sequences:
        target = root / "trackers" / "run" / "data"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.predictions / name / "tracks.txt", target / f"{name}.txt")
    dataset = trackeval.datasets.MotChallenge2DBox(
        dict(
            GT_FOLDER=str(args.data_root),
            TRACKERS_FOLDER=str(root / "trackers"),
            SKIP_SPLIT_FOL=True,
            SEQ_INFO=sequences,
            TRACKERS_TO_EVAL=["run"],
            DO_PREPROC=True,
            PRINT_CONFIG=False,
        )
    )
    evaluator = trackeval.Evaluator(dict(PRINT_CONFIG=False, USE_PARALLEL=False, PLOT_CURVES=False))
    results, messages = evaluator.evaluate(
        [dataset],
        [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()],
    )
    (root / "status.json").write_text(json.dumps(messages, indent=2))
    if any(status != "Success" for group in messages.values() for status in group.values()):
        raise RuntimeError(messages)


if __name__ == "__main__":
    main()
