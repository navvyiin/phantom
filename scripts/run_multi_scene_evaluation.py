"""Run reproducible evaluation over multiple independent scenes."""
from __future__ import annotations

import argparse
from pathlib import Path

from phantom.detection.multi_scene_evaluation import run_multi_scene_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate PHANTOM predictions across independent scenes."
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to the multi-scene evaluation JSON manifest.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory in which evaluation reports will be written.",
    )
    args = parser.parse_args()

    summary = run_multi_scene_evaluation(
        Path(args.manifest),
        Path(args.output_dir),
    )

    print(
        "Summary:",
        Path(args.output_dir).resolve() / "multi_scene_summary.json",
    )
    print("Independent scene count:", summary["n_scenes"])

    for threshold, metrics in summary["metrics_by_iou_threshold"].items():
        print(f"IoU={threshold}")
        for name, result in metrics.items():
            print(
                f"  {name}: mean={result['mean']}, "
                f"CI=({result['lower']}, {result['upper']}), "
                f"n_scenes={result['n_scenes']}, "
                f"status={result['interval_status']}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
