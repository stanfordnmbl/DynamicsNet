"""
Create a copy/pasteable CSV activity summary table from per-activity result files.

Also prints total time from all_activities_yaw_root.txt, assuming samples are frames at 100 Hz
(e.g., output_data_format="last_frame").

Each activity label includes percent of total time/sample size in parentheses.

Expected input directory structure:
    all_activities_yaw_root.txt
    walking_yaw_root.txt
    standing_yaw_root.txt
    running_yaw_root.txt
    jump_yaw_root.txt
    squat_yaw_root.txt
    lunge_yaw_root.txt
    stairs_yaw_root.txt
    other_yaw_root.txt
"""

import argparse
import os
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from results.helpers import *


OUTPUT_FILENAME = "activity_results_table.csv"

ACTIVITY_FILES = [
    ("Walking", "walking_yaw_root.txt"),
    ("Stand / Balance", "standing_yaw_root.txt"),
    ("Running", "running_yaw_root.txt"),
    ("Jump", "jump_yaw_root.txt"),
    ("Squat / Sit-to-Stand", "squat_yaw_root.txt"),
    ("Lunge", "lunge_yaw_root.txt"),
    ("Stairs", "stairs_yaw_root.txt"),
    ("Other", "other_yaw_root.txt"),
    ("Overall", "all_activities_yaw_root.txt"),
]


def parse_sample_size(txt_path: str) -> int:
    """
    Parse either:
      Sample size: 123
    or:
      Total sample size: 123
    from a results .txt file.
    """
    with open(txt_path, "r") as f:
        text = f.read()

    match = re.search(r"(?:Total\s+)?Sample size:\s*(\d+)", text, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"Could not find sample size in: {txt_path}")

    return int(match.group(1))


def format_time_from_samples(num_samples: int, sampling_rate_hz: float = 100.0) -> str:
    """
    Convert sample count to HH:MM:SS format.
    Assumes one sample = one evaluated frame.
    """
    total_seconds = num_samples / sampling_rate_hz

    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = total_seconds % 60

    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{seconds:05.2f}"
    return f"{minutes:d}:{seconds:05.2f}"


def add_activity_percent_to_labels(
    activity_files,
    results_dir: str,
    total_sample_size: int,
    skip_missing: bool = False,
):
    """
    Return a modified ACTIVITY_FILES list where each activity label includes
    its percent of total sample size/time.

    Example:
      Walking -> Walking (32.1%)
    """
    updated_items = []

    for label, filename in activity_files:
        if label == "Overall":
            updated_items.append((label, filename))
            continue

        txt_path = os.path.join(results_dir, filename)

        if not os.path.exists(txt_path):
            if skip_missing:
                updated_items.append((label, filename))
                continue
            raise FileNotFoundError(f"Missing results file: {txt_path}")

        activity_sample_size = parse_sample_size(txt_path)
        percent_total = 100.0 * activity_sample_size / total_sample_size

        updated_items.append((f"{label} ({percent_total:.1f}%)", filename))

    return updated_items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        required=True,
        help="Directory containing per-activity result txt files.",
    )
    parser.add_argument(
        "--metric",
        choices=["MAE", "RMSE"],
        default="MAE",
        help="Metric block to parse from each results txt file.",
    )
    parser.add_argument(
        "--outpath",
        default=None,
        help="Optional output directory where the CSV file will be saved.",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip missing activity txt files instead of raising an error.",
    )
    parser.add_argument(
        "--print-markdown",
        action="store_true",
        help="Also print a markdown table preview.",
    )
    parser.add_argument(
        "--sampling-rate-hz",
        type=float,
        default=100.0,
        help="Sampling rate used to convert sample size to time.",
    )

    args = parser.parse_args()

    all_activities_path = os.path.join(args.results_dir, "all_activities_yaw_root.txt")
    total_sample_size = parse_sample_size(all_activities_path)
    total_time = format_time_from_samples(total_sample_size, args.sampling_rate_hz)

    print(f"\nTotal sample size: {total_sample_size}")
    print(f"Total time at {args.sampling_rate_hz:g} Hz: {total_time}\n")

    activity_files_with_percents = add_activity_percent_to_labels(
        activity_files=ACTIVITY_FILES,
        results_dir=args.results_dir,
        total_sample_size=total_sample_size,
        skip_missing=args.skip_missing,
    )

    rows = build_results_table(
        items=activity_files_with_percents,
        row_label="Activity",
        get_txt_path=lambda filename: os.path.join(args.results_dir, filename),
        metric=args.metric,
        skip_missing=args.skip_missing,
        include_overall_ci=True,  # Only Overall receives 95% CI text
    )

    print_copy_paste_csv(rows, row_label="Activity")

    if args.print_markdown:
        print_markdown_table(rows, row_label="Activity")

    if args.outpath is not None:
        saved_path = write_results_table_csv(
            rows=rows,
            outdir=args.outpath,
            row_label="Activity",
            filename=OUTPUT_FILENAME,
        )
        print(f"\nSaved CSV to: {saved_path}")


if __name__ == "__main__":
    main()
