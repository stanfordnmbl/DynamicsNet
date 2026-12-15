import argparse
import os
import re
from pathlib import Path

import pandas as pd


TIMING_FIELDS = {
    "Motion trial duration:": ("motion_duration_s", float),
    "DynamicsNet inference time:": ("inference_time_s", float),
    "Real-time factor:": ("reported_realtime_factor", lambda x: float(x.rstrip("x"))),
    "Number of inference windows:": ("num_inference_windows", int),
    "Model sampling rate:": ("model_sampling_rate_hz", float),
}

ACTIVITIES = (
    "DJ",
    "DJAsym",
    "squats",
    "squatsAsym",
    "STS",
    "STSweakLegs",
    "walking",
    "walkingTS",
)

REPETITIONS_PER_TRIAL = {
    "squats": 5,
    "squatsAsym": 5,
}

SUMMARY_GROUPS = {
    "subject_summary.csv": ["subject"],
    "activity_summary.csv": ["activity"],
    "subject_activity_summary.csv": ["subject", "activity"],
}


def parse_timing_file(path: Path, subject: str, activity: str, trial: str) -> dict:
    values = {}

    for line in path.read_text().splitlines():
        for prefix, (key, converter) in TIMING_FIELDS.items():
            if line.startswith(prefix):
                values[key] = converter(line.split(":", 1)[1].strip().split()[0])
                break

    for required_key in ("motion_duration_s", "inference_time_s"):
        if required_key not in values:
            raise ValueError(f"Missing {required_key} in {path}")

    num_repetitions = REPETITIONS_PER_TRIAL.get(activity, 1)

    values.update(
        subject=subject,
        activity=activity,
        trial=trial,
        num_repetitions=num_repetitions,
        timing_file=str(path),
    )
    values["realtime_factor"] = values["motion_duration_s"] / values["inference_time_s"]
    values["motion_duration_per_repetition_s"] = values["motion_duration_s"] / num_repetitions
    values["inference_time_per_repetition_s"] = values["inference_time_s"] / num_repetitions

    return values


def summarize(data: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    summary = (
        data.groupby(group_columns, dropna=False)
        .agg(
            num_trials=("trial", "size"),
            num_repetitions=("num_repetitions", "sum"),
            total_motion_duration_s=("motion_duration_s", "sum"),
            total_inference_time_s=("inference_time_s", "sum"),
            mean_motion_duration_per_repetition_s=("motion_duration_per_repetition_s", "mean"),
            std_motion_duration_per_repetition_s=("motion_duration_per_repetition_s", lambda x: x.std(ddof=0)),
            mean_inference_time_per_repetition_s=("inference_time_per_repetition_s", "mean"),
            std_inference_time_per_repetition_s=("inference_time_per_repetition_s", lambda x: x.std(ddof=0)),
        )
        .reset_index()
    )

    summary["overall_realtime_factor"] = (
        summary["total_motion_duration_s"] / summary["total_inference_time_s"]
    )

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Summarize eval_osim DynamicsNet inference timing files."
    )
    parser.add_argument(
        "--basedir",
        required=True,
        help="Directory containing opencap_subject*/osim/<input-type>/...",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=[str(i) for i in range(2, 12)],
        help="OpenCap subject numbers to include.",
    )
    parser.add_argument(
        "--input-type",
        default="two-video",
        choices=["mocap", "two-video"],
    )
    parser.add_argument(
        "--activities",
        nargs="+",
        choices=ACTIVITIES,
        default=list(ACTIVITIES),
        help="Activity types to include.",
    )
    parser.add_argument(
        "--outdir",
        default=None,
        help="Output directory. Defaults to <basedir>/inference_timing_summary.",
    )
    args = parser.parse_args()

    basedir = Path(args.basedir)
    rows = []

    for subject_number in args.subjects:
        subject = f"opencap_subject{subject_number}"
        input_dir = basedir / subject / "osim" / args.input_type

        if not input_dir.is_dir():
            continue

        trial_directories = [
            name
            for name in os.listdir(input_dir)
            if (input_dir / name).is_dir()
        ]

        for activity in args.activities:
            matching_trials = sorted(
                (
                    trial
                    for trial in trial_directories
                    if re.fullmatch(fr"{re.escape(activity)}\d+", trial)
                ),
                key=lambda trial: int(re.search(r"\d+$", trial).group()),
            )

            for trial in matching_trials:
                timing_path = input_dir / trial / f"{trial}_inference_timing.txt"

                if not timing_path.is_file():
                    continue

                rows.append(
                    parse_timing_file(
                        timing_path,
                        subject=subject,
                        activity=activity,
                        trial=trial,
                    )
                )

    if not rows:
        raise FileNotFoundError("No matching inference timing files were found.")

    data = pd.DataFrame(rows).sort_values(["subject", "activity", "trial"])
    data["timing_file"] = data["timing_file"].map(lambda path: Path(path).relative_to(basedir).as_posix())

    outdir = Path(args.outdir) if args.outdir else basedir / "inference_timing_summary"
    outdir.mkdir(parents=True, exist_ok=True)

    data.to_csv(outdir / "trial_timings.csv", index=False)

    summaries = {
        filename: summarize(data, group_columns)
        for filename, group_columns in SUMMARY_GROUPS.items()
    }
    for filename, summary in summaries.items():
        summary.to_csv(outdir / filename, index=False)

    total_motion_duration = data["motion_duration_s"].sum()
    total_inference_time = data["inference_time_s"].sum()
    total_repetitions = data["num_repetitions"].sum()

    mean_motion_per_rep = data["motion_duration_per_repetition_s"].mean()
    std_motion_per_rep = data["motion_duration_per_repetition_s"].std(ddof=0)
    mean_inference_per_rep = data["inference_time_per_repetition_s"].mean()
    std_inference_per_rep = data["inference_time_per_repetition_s"].std(ddof=0)

    overall_summary = (
        f"Selected subjects: {', '.join(args.subjects)}\n"
        f"Selected activities: {', '.join(args.activities)}\n"
        f"Input type: {args.input_type}\n"
        f"Number of trials: {len(data)}\n"
        f"Number of movement repetitions: {total_repetitions}\n"
        f"Total motion duration: {total_motion_duration:.3f} s\n"
        f"Total DynamicsNet inference time: {total_inference_time:.6f} s\n"
        f"Overall real-time factor: {total_motion_duration / total_inference_time:.3f}x\n"
        f"Motion duration per repetition: {mean_motion_per_rep:.3f} ± {std_motion_per_rep:.3f} s\n"
        f"Inference time per repetition: {mean_inference_per_rep:.6f} ± {std_inference_per_rep:.6f} s\n"
    )
    (outdir / "overall_summary.txt").write_text(overall_summary)

    print("\n=== OVERALL ===")
    print(overall_summary.strip())

    for title, filename in [
        ("BY SUBJECT", "subject_summary.csv"),
        ("BY ACTIVITY", "activity_summary.csv"),
        ("BY SUBJECT x ACTIVITY", "subject_activity_summary.csv"),
    ]:
        print(f"\n=== {title} ===")
        print(summaries[filename].to_string(index=False))

    print(f"\nSaved summaries to: {outdir}")


if __name__ == "__main__":
    main()
