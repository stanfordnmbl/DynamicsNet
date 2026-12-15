# Calc stats used to train, dev, and test final DynamicsNet model:
# - for each activity, no. subjs, no. trials, time, and % of split; based on regular data and actual used AddBiomechanics Dataset windowed data
# NOTE: assumes output_data_format = 'last_frame' and stride = 1
# NOTE: one subj can have trials across multiple activities, but a trial segment can only have one activity label
# NOTE: counting trial segments as separate trials, since there can be more than one activity type per trial. Calling all separate segments as "trials" in this script
from pathlib import Path
from collections import defaultdict
import h5py
import argparse
import csv
import numpy as np
import nimblephysics as nimble
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),'..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..')))

from misc_utils.helpers import extract_data_files, load_class_dict
from data.AddBiomechanicsDataset import AddBiomechanicsDataset


sampling_rate = 100  # in Hz
splits = ["train", "dev", "test"]
coarse_activities = ["walking", "standing", "running", "jump", "squat", "lunge", "stairs", "sit-to-stand", "other"]
dataset_window_method_choices = ["exclude_first_two_last", "exclude_first_last", "exclude_last", "exclude_none"]


def apply_dataset_window_method(include_frames, dataset_window_method):
    if dataset_window_method == "exclude_first_two_last":
        include_frames[:1] = False
        include_frames[-2:] = False
    elif dataset_window_method == "exclude_first_last":
        include_frames[:1] = False
        include_frames[-1:] = False
    elif dataset_window_method == "exclude_last":
        include_frames[-1:] = False
    elif dataset_window_method == "exclude_none":
        pass


def calculate_demographics(subject_paths):
    bio_sex_stats = {"male": 0, "female": 0, "unknown": 0}
    mass_height_stats = {"mass": [], "height": []}

    for subject_path in subject_paths:
        subj = nimble.biomechanics.SubjectOnDisk(str(Path(subject_path).with_suffix(".b3d")))
        bio_sex = subj.getBiologicalSex().strip().lower()
        bio_sex_stats[bio_sex] += 1
        mass_height_stats["mass"].append(subj.getMassKg())
        mass_height_stats["height"].append(subj.getHeightM())

    return bio_sex_stats, mass_height_stats


def initialize_activity_stats():
    return {
        activity: {
            "subj_ids": set(),
            "num_trials": 0,
            "time": 0,
            "trial_lengths": [],
            "input_time": 0,
            "input_frame_lengths": [],
        }
        for activity in coarse_activities
    }


def print_per_activity_stats(
    activity_stats,
    total_num_trials,
    total_time,
    trial_length_label,
    time_percentage_label,
    sample_count_label=None,
    total_input_time=None):

    for activity, stats in activity_stats.items():
        print(f"For {activity}:")
        print(f"\tnum subjs: {len(stats['subj_ids'])}")
        print(f"\tnum trials: {stats['num_trials']}")

        if sample_count_label is not None:
            print(f"\t{sample_count_label}: {sum(stats['trial_lengths'])}")

        print(f"\ttime (min): {stats['time']}")
        print(f"\t% of split (by num trials): {(stats['num_trials'] / total_num_trials) * 100 if total_num_trials > 0 else 0}")
        print(f"\t{time_percentage_label}: {(stats['time'] / total_time) * 100 if total_time > 0 else 0}")

        if stats["trial_lengths"]:
            print(
                f"\t{trial_length_label}: "
                f"min = {min(stats['trial_lengths'])} "
                f"max = {max(stats['trial_lengths'])} "
                f"mean = {np.mean(stats['trial_lengths'])}")

        if total_input_time is not None:
            print(f"\tnum unique kinematic input frames: {sum(stats['input_frame_lengths'])}")
            print(f"\tunique kinematic input time (min): {stats['input_time']}")
            print(
                f"\t% of split (by unique kinematic input time): "
                f"{(stats['input_time'] / total_input_time) * 100 if total_input_time > 0 else 0}")

            if stats["input_frame_lengths"]:
                print(
                    f"\tunique kinematic input frames per trial: "
                    f"min = {min(stats['input_frame_lengths'])} "
                    f"max = {max(stats['input_frame_lengths'])} "
                    f"mean = {np.mean(stats['input_frame_lengths'])}")


def fmt_time(x: float) -> str:
    if abs(x) < 1e-12:
        return "0"
    return f"{x:.2f}" if x < 0.1 else f"{x:.1f}"


def fmt_pct(x: float) -> str:
    return "0" if abs(x) < 1e-12 else f"{x:.1f}"


def make_csv_rows(stats_by_split, totals_by_split, data_type, percent_basis):
    if data_type == "standard":
        count_label = "no. trials"
        time_label = "time (min)"
    else:
        count_label = "no. trials"
        time_label = "time (min)"

    rows = [
        [""] + sum(([split, "", ""] for split in splits), []),
        ["Activity"] + [count_label, time_label, "% of set"] * len(splits),
    ]

    for activity in coarse_activities:
        row = [activity]

        for split in splits:
            stats = stats_by_split[split][activity]
            count = stats["num_trials"]
            time = stats["time"] if data_type == "standard" else stats["input_time"]

            if percent_basis == "count":
                total_count = totals_by_split[split]["count"]
                pct = (count / total_count) * 100 if total_count > 0 else 0
            else:
                total_time = totals_by_split[split]["time"]
                pct = (time / total_time) * 100 if total_time > 0 else 0

            row += [str(count), fmt_time(time), fmt_pct(pct)]

        rows.append(row)

    total_row = ["total"]
    for split in splits:
        totals = totals_by_split[split]
        total_row += [str(totals["count"]), fmt_time(totals["time"]), "100"]

    rows.append(total_row)
    return rows


def write_csv_table(rows, outpath, data_type):
    os.makedirs(outpath, exist_ok=True)
    csv_outpath = os.path.join(
        outpath,
        f"dataset_split_stats_{data_type}.csv",
    )

    with open(csv_outpath, "w", newline="") as f:
        csv.writer(f).writerows(rows)

    print(f"\nWrote: {csv_outpath}\n")
    print("Copy/pasteable CSV:\n")
    for row in rows:
        print(",".join(row))


def fmt_mean_std(values, decimals=1):
    if len(values) == 0:
        return ""
    return f"{np.mean(values):.{decimals}f} ({np.std(values):.{decimals}f})"


def fmt_count_pct(count, total):
    pct = (count / total) * 100 if total > 0 else 0
    return f"{count} ({pct:.1f}%)"


def make_demographics_csv_rows(demographics_by_split):
    rows = [["Demographic"] + splits]

    rows.append([
        "No. subjects",
        *[str(sum(demographics_by_split[split]["bio_sex"].values())) for split in splits]
    ])

    for sex in ["male", "female", "unknown"]:
        row = [sex.capitalize()]
        for split in splits:
            bio_sex_stats = demographics_by_split[split]["bio_sex"]
            total = sum(bio_sex_stats.values())
            row.append(fmt_count_pct(bio_sex_stats.get(sex, 0), total))
        rows.append(row)

    rows.append([
        "Mass (kg), mean (SD)",
        *[fmt_mean_std(demographics_by_split[split]["mass_height"]["mass"], decimals=1)
          for split in splits]
    ])
    rows.append([
        "Height (m), mean (SD)",
        *[fmt_mean_std(demographics_by_split[split]["mass_height"]["height"], decimals=2)
          for split in splits]
    ])

    return rows


def write_demographics_csv_table(rows, outpath, data_type):
    os.makedirs(outpath, exist_ok=True)
    csv_outpath = os.path.join(
        outpath,
        f"dataset_split_demographics_{data_type}.csv",
    )

    with open(csv_outpath, "w", newline="") as f:
        csv.writer(f).writerows(rows)

    print(f"\nWrote: {csv_outpath}\n")
    print("Copy/pasteable demographics CSV:\n")
    for row in rows:
        print(",".join(row))


def calculate_dataset_window_stats(
    splitpath,
    dataset_window_method,
    window_size,
    window_last_frame):
    """
    Calculate stats from the actual windows retained by AddBiomechanicsDataset.

    Because output_data_format is last_frame and stride is 1, each valid window
    corresponds to one usable prediction/target frame. Therefore, prediction
    time is num_valid_windows / sampling_rate.

    Kinematic input-frame time is calculated from the union of frames covered
    by valid input windows within each trial. Overlapping stride-1 windows
    therefore count a given trial frame only once.
    """
    dataset = AddBiomechanicsDataset(
        data_path=splitpath,
        feats_data_path=splitpath,
        window_size=window_size,
        geometry_folder="",
        stride=1,
        output_data_format="last_frame",
        ref_frame="root",
        dataset_window_method=dataset_window_method,
        window_last_frame=window_last_frame,
        inputs_keys=[],
        outputs_keys=[])

    activity_stats = initialize_activity_stats()

    # Count valid prediction windows and the union of their kinematic input
    # frames separately for each unique trial segment.
    windows_per_trial = defaultdict(int)
    input_frame_masks = {}
    trial_metadata = {}

    # Recover original activity labels (for squat, sit-to-stand)
    class_dicts = {path: load_class_dict(Path(path).with_suffix(".npy")) for path in dataset.subject_paths}

    for window in dataset.windows:
        subject_index, trial_name, trial_length, window_start, activity_type, _, _ = window
        subject_path = dataset.subject_paths[subject_index]

        subj_id = str(Path(subject_path).stem).split("_split")[0]
        trial_id = (subject_path, trial_name)

        activity_type_coarse = activity_type.split("_")[0]
        if activity_type_coarse == "squat":  # recover original, since AddB dataset combines sit-to-stand into squat
            activity_type_coarse = class_dicts[subject_path][trial_name].split("_")[0]
        if "bad" in activity_type_coarse:
            raise ValueError(f"'bad' trial label persisting for {trial_name} ({subject_path})")
        if activity_type_coarse not in coarse_activities:
            activity_type_coarse = "other"

        windows_per_trial[trial_id] += 1

        if trial_id not in input_frame_masks:
            input_frame_masks[trial_id] = np.zeros(trial_length, dtype=bool)
        input_frame_masks[trial_id][window_start:window_start + window_size] = True  # valid kinematic input window

        trial_metadata[trial_id] = (subj_id, activity_type_coarse)

    total_num_trials = 0
    total_num_windows = 0
    total_time = 0
    total_num_unique_input_frames = 0
    total_input_time = 0

    for trial_id, num_windows in windows_per_trial.items():
        subj_id, activity_type_coarse = trial_metadata[trial_id]

        trial_time = num_windows / (sampling_rate * 60)
        num_unique_input_frames = int(np.sum(input_frame_masks[trial_id]))
        trial_input_time = num_unique_input_frames / (sampling_rate * 60)

        activity_stats[activity_type_coarse]["subj_ids"].add(subj_id)
        activity_stats[activity_type_coarse]["num_trials"] += 1
        activity_stats[activity_type_coarse]["time"] += trial_time
        activity_stats[activity_type_coarse]["trial_lengths"].append(num_windows)
        activity_stats[activity_type_coarse]["input_time"] += trial_input_time
        activity_stats[activity_type_coarse]["input_frame_lengths"].append(num_unique_input_frames)

        total_num_trials += 1
        total_num_windows += num_windows
        total_time += trial_time  # just for 'last_frame' output frames
        total_num_unique_input_frames += num_unique_input_frames
        total_input_time += trial_input_time  # includes full kinematic input window

    all_unique_subjs = set()
    for stats in activity_stats.values():
        all_unique_subjs.update(stats["subj_ids"])
    total_num_unique_subjs = len(all_unique_subjs)

    # Get demo stats
    included_subject_paths = {Path(path).stem.split("_split")[0]: path
        for path in dataset.subject_paths
        if Path(path).stem.split("_split")[0] in all_unique_subjs}

    window_bio_sex_stats, window_mass_height_stats = calculate_demographics(included_subject_paths.values())
    assert len(included_subject_paths) == total_num_unique_subjs

    all_dataset_subjs = {Path(path).stem.split("_split")[0] for path in dataset.subject_paths}
    print("SUBJS WITH NO VALID WINDOWS:", sorted(all_dataset_subjs - all_unique_subjs))

    assert sum(stats["num_trials"] for stats in activity_stats.values()) == total_num_trials
    assert np.isclose(sum(stats["time"] for stats in activity_stats.values()), total_time)
    assert np.isclose(sum(stats["input_time"] for stats in activity_stats.values()), total_input_time)
    assert sum(len(stats["trial_lengths"]) for stats in activity_stats.values()) == total_num_trials
    assert sum(len(stats["input_frame_lengths"]) for stats in activity_stats.values()) == total_num_trials
    assert sum(sum(stats["trial_lengths"]) for stats in activity_stats.values()) == total_num_windows
    assert sum(sum(stats["input_frame_lengths"]) for stats in activity_stats.values()) == total_num_unique_input_frames
    assert total_num_windows == len(dataset.windows)

    return (activity_stats,
            total_num_unique_subjs,
            total_num_trials,
            total_num_windows,
            total_time,
            total_num_unique_input_frames,
            total_input_time,
            window_bio_sex_stats,
            window_mass_height_stats)


parser = argparse.ArgumentParser(description="Calc dataset split stats")
parser.add_argument("--datadir", type=str, help="Root dir of all data files to split")
parser.add_argument("--exclude-missing-grf", action="store_true", help="Whether to exclude frames marked with missing GRF or not.")

parser.add_argument('--train-dataset-window-method', type=str, default='exclude_first_two_last', choices=dataset_window_method_choices)
parser.add_argument('--dev-dataset-window-method', type=str, default='exclude_first_two_last', choices=dataset_window_method_choices)
parser.add_argument('--test-dataset-window-method', type=str, default='exclude_first_last', choices=dataset_window_method_choices)

parser.add_argument("--window-size", type=int, default=50, help="Window size used by AddBiomechanicsDataset.")
parser.add_argument("--window-last-frame", action="store_true", help="Only require the final target frame, rather than the full input window, to have valid GRF.")

parser.add_argument("--csv-data", choices=["standard", "window"], default="standard", help="Use non-window trial/frame statistics or actual valid dataset-window statistics in the CSV table.")
parser.add_argument("--percent-basis", choices=["time", "count"], default="time", help="Use time or trial count for the CSV '%% of set' column.")
parser.add_argument("--outpath", type=str, default=".", help="Directory in which to write the CSV table.")

args = parser.parse_args()
datadir = args.datadir
exclude_missing_grf = args.exclude_missing_grf
dataset_window_methods = {
    "train": args.train_dataset_window_method,
    "dev": args.dev_dataset_window_method,
    "test": args.test_dataset_window_method}

# Retain both versions so the requested one can be written after all splits
# have been processed.
csv_stats = {"standard": {}, "window": {}}
csv_totals = {"standard": {}, "window": {}}
csv_demographics = {"standard": {}, "window": {}}

for split in splits:
    splitpath = os.path.join(datadir, split)
    dataset_window_method = dataset_window_methods[split]

    # For each coarse activity label, store no. subjs, no. trials, and total time (in min)
    activity_stats = initialize_activity_stats()
    all_unique_subjs = set()
    total_num_trials = 0
    total_time = 0

    # Iterate through .h5 files
    h5paths = [path for path in extract_data_files(splitpath, "h5") if "carter2023" not in path.lower()]
    subject_paths = {Path(path).stem.split("_split")[0]: path for path in h5paths}  # unique subjs
    bio_sex_stats, mass_height_stats = calculate_demographics(subject_paths.values())

    for h5path in h5paths:

        # Load act class file
        class_dict = load_class_dict(Path(h5path).with_suffix(".npy"))

        # Get unique subj id, so don't double-count subj split files:
        subj_id = str(Path(h5path).stem).split("_split")[0]
        all_unique_subjs.add(subj_id)

        with h5py.File(h5path, "r") as f:
            trial_names = list(f.keys())

            for trial_name in trial_names:
                # Get activity info
                activity_type_coarse = class_dict[trial_name].split("_")[0]
                if "bad" in activity_type_coarse:
                    raise ValueError(f"'bad' trial label persisting for {trial_name} ({h5path})")
                if activity_type_coarse not in coarse_activities:
                    activity_type_coarse = "other"  # for 'transition', etc.

                # Get trial length and exclude non-used frames
                trial_length = f[trial_name]["pos"].shape[0]
                include_frames = np.ones(trial_length, dtype=bool)
                apply_dataset_window_method(include_frames, dataset_window_method)
                if exclude_missing_grf:
                    missing_grf = f[trial_name]["missing_grf"][:].astype(bool)
                    include_frames &= ~missing_grf
                trial_length = np.sum(include_frames)

                # Add to activity stats
                activity_stats[activity_type_coarse]["subj_ids"].add(subj_id)
                activity_stats[activity_type_coarse]["num_trials"] += 1
                activity_stats[activity_type_coarse]["time"] += (trial_length) / (sampling_rate*60)  # convert to minutes
                activity_stats[activity_type_coarse]["trial_lengths"].append(trial_length)

                # Add to whole-dataset aggregators too
                total_num_trials += 1
                total_time += (trial_length) / (sampling_rate*60)

    # Checks
    total_num_unique_subjs = len(subject_paths)
    assert all_unique_subjs == set(subject_paths.keys())
    assert sum(bio_sex_stats.values()) == total_num_unique_subjs
    assert len(mass_height_stats["mass"]) == len(mass_height_stats["height"]) == total_num_unique_subjs
    assert sum(stats["num_trials"] for stats in activity_stats.values()) == total_num_trials
    assert np.isclose(sum(stats["time"] for stats in activity_stats.values()), total_time)
    assert sum(len(stats["trial_lengths"]) for stats in activity_stats.values()) == total_num_trials

    # Read out stats!
    print(f"*** FOR SPLIT {split} ***")
    print(f"TOTAL NUM SUBJS: {total_num_unique_subjs}")
    print(f"TOTAL NUM TRIALS: {total_num_trials}")
    print(f"TOTAL DATA TIME (min): {total_time}")
    print(f"")
    print(f"Demographics:")
    print(f"\tBiological sex breakdown: {bio_sex_stats}")
    print(f"\tAverage mass (std): {np.mean(mass_height_stats['mass'])} ({np.std(mass_height_stats['mass'])})")
    print(f"\tAverage height (std): {np.mean(mass_height_stats['height'])} ({np.std(mass_height_stats['height'])})")
    print(f"")

    print(f"PER ACTIVITY STATS:\n")
    print_per_activity_stats(
        activity_stats=activity_stats,
        total_num_trials=total_num_trials,
        total_time=total_time,
        trial_length_label="trial length stats (num frames)",
        time_percentage_label="% of split (by num time)",
    )

    csv_stats["standard"][split] = activity_stats
    csv_totals["standard"][split] = {"count": total_num_trials, "time": total_time}
    csv_demographics["standard"][split] = {
        "bio_sex": bio_sex_stats,
        "mass_height": mass_height_stats,
    }

    # # # Calculate the same type of stats from the actual valid dataset windows # # # 
    (window_activity_stats,
        window_total_num_unique_subjs,
        window_total_num_trials,
        total_num_windows,
        window_total_time,
        total_num_unique_input_frames,
        total_input_time,
        window_bio_sex_stats,
        window_mass_height_stats
    ) = calculate_dataset_window_stats(
        splitpath=splitpath,
        dataset_window_method=dataset_window_method,
        window_size=args.window_size,
        window_last_frame=args.window_last_frame)

    print(f"\n*** ACTUAL DATASET WINDOWS FOR SPLIT {split} ***")
    print(f"TOTAL NUM SUBJS REPRESENTED: {window_total_num_unique_subjs}")
    print(f"TOTAL NUM TRIALS REPRESENTED: {window_total_num_trials}")
    print(f"TOTAL VALID WINDOWS: {total_num_windows}")
    print(f"TOTAL VALID PREDICTION TIME (min): {window_total_time}")
    print(f"TOTAL UNIQUE KINEMATIC INPUT FRAMES: {total_num_unique_input_frames}")
    print(f"TOTAL UNIQUE KINEMATIC INPUT TIME (min): {total_input_time}")

    print("\nDEMOGRAPHICS OF SUBJECTS WITH VALID WINDOWS:")
    print(f"\tBiological sex breakdown: {window_bio_sex_stats}")
    print(f"\tAverage mass (std): "
        f"{np.mean(window_mass_height_stats['mass'])} "
        f"({np.std(window_mass_height_stats['mass'])})")
    print(f"\tAverage height (std): "
        f"{np.mean(window_mass_height_stats['height'])} "
        f"({np.std(window_mass_height_stats['height'])})")
    print("")

    print(f"PER ACTIVITY WINDOW STATS:\n")
    print_per_activity_stats(
        activity_stats=window_activity_stats,
        total_num_trials=window_total_num_trials,
        total_time=window_total_time,
        trial_length_label="valid windows per trial",
        time_percentage_label="% of split (by num windows)",
        sample_count_label="num valid windows",
        total_input_time=total_input_time,
    )

    csv_stats["window"][split] = window_activity_stats
    csv_totals["window"][split] = {"count": window_total_num_trials, "time": total_input_time}
    csv_demographics["window"][split] = {
        "bio_sex": window_bio_sex_stats,
        "mass_height": window_mass_height_stats,
    }


rows = make_csv_rows(
    stats_by_split=csv_stats[args.csv_data],
    totals_by_split=csv_totals[args.csv_data],
    data_type=args.csv_data,
    percent_basis=args.percent_basis)

write_csv_table(
    rows=rows,
    outpath=args.outpath,
    data_type=args.csv_data,)

demographics_rows = make_demographics_csv_rows(
    demographics_by_split=csv_demographics[args.csv_data])

write_demographics_csv_table(
    rows=demographics_rows,
    outpath=args.outpath,
    data_type=args.csv_data)
