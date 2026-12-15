"""
Plot performance of different metrics for:
1. Main model (where all activities are in distribution)
2. Leave-one-activity-out CV models

Each CV model contributes only the activity that was held out.

Expected file structure:
results_data/addb/
  dynamicsnet_main/test/
    jump_yaw_root.txt
    running_yaw_root.txt
    ...
  heldout_jump/test/
    jump_yaw_root.txt
  heldout_running/test/
    running_yaw_root.txt
  ...
"""

import argparse
import os
from typing import Dict
import matplotlib.pyplot as plt
import numpy as np
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from results.helpers import *


ACTIVITIES = ["standing", "running", "jump", "lunge", "squat", "stairs"]

plt.rcParams.update({'font.size': 24})
plt.rcParams["hatch.linewidth"] = 7.0


def collect_activity_errors(
    results_dir: str,
    main_wandb_id: str,
    cv_wandb_ids: Dict[str, str],
    cv_wandb_ids_no_phys: Dict[str, str],
    metric: str,
    quantity: str,
    summary_key: str,
    output_units: str):
    rows = []

    # Map summary_key input to actual text keys
    summary_key_actual = RESULTS_SUMMARY_KEY_MAP[summary_key]

    for activity in ACTIVITIES:
        main_path = os.path.join(results_dir, main_wandb_id, "test", f"{activity}_yaw_root.txt")
        cv_path = os.path.join(results_dir, cv_wandb_ids[activity], "test", f"{activity}_yaw_root.txt")
        if cv_wandb_ids_no_phys is not None:
            cv_no_phys_path = os.path.join(results_dir, cv_wandb_ids_no_phys[activity], "test", f"{activity}_yaw_root.txt")

        rows.append(
            {
                "activity": activity,
                "main": parse_error_value(main_path, metric=metric, quantity=quantity, summary_key=summary_key_actual, output_units=output_units),
                "cv": parse_error_value(cv_path, metric=metric, quantity=quantity, summary_key=summary_key_actual, output_units=output_units),
                "cv_no_phys": parse_error_value(cv_no_phys_path, metric=metric, quantity=quantity, summary_key=summary_key_actual, output_units=output_units) if cv_wandb_ids_no_phys is not None else None,
                "main_path": main_path,
                "cv_path": cv_path,
            }
        )

    return rows


def plot_errors(rows, out_fullpath: str, ylim: float = None, remove_x_ticks: bool = False):
    activities = [row["activity"] for row in rows]
    main_errors = np.array([row["main"] for row in rows])
    cv_errors = np.array([row["cv"] for row in rows])
    if rows[0]["cv_no_phys"] is not None: cv_no_phys_errors = np.array([row["cv_no_phys"] for row in rows])

    x = np.arange(len(activities))
    width = 0.25

    plt.figure(figsize=(10, 5))
    plt.bar(x - width, main_errors, width, label="Main model", color="#B23537", edgecolor="black")
    plt.bar(x, cv_errors, width, label="Held-out activity CV", color="#CA767A", edgecolor="black")
    if rows[0]["cv_no_phys"] is not None: plt.bar(x + width, cv_no_phys_errors, width, label="Held-out activity CV no phys feats", color="#E7C1C2", edgecolor="black")

    if remove_x_ticks:
        plt.xticks(x)
        plt.tick_params(axis="x", labelbottom=False)
    else:
        plt.xticks(x, activities, rotation=30, ha="right")
    if ylim is not None: plt.ylim(top=ylim)
    plt.tight_layout()
    plt.savefig(out_fullpath, dpi=300)
    plt.close()

    print(f"\nSaved plot to: {out_fullpath}")


def save_summary_csv(rows, output_path):
    has_no_phys = rows[0]["cv_no_phys"] is not None

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        
        if has_no_phys:
            headings = ["activity",
                "main",
                "held_out_cv",
                "cv_no_phys",
                "held_out_cv - main",
                "cv_no_phys - held_out_cv",
                "cv_no_phys - main"]
        else:
            headings = ["activity",
                "main",
                "held_out_cv",
                "held_out_cv - main",]
        writer.writerow(headings)
        
        for r in rows:
            if has_no_phys:
                main, cv, no_phys = r["main"], r["cv"], r["cv_no_phys"]
                writer.writerow([
                    r["activity"],
                    round(main, 2),
                    round(cv, 2),
                    round(no_phys, 2),
                    round(cv - main, 2),
                    round(no_phys - cv, 2),
                    round(no_phys - main, 2)])
            else:
                main, cv = r["main"], r["cv"]
                writer.writerow([
                    r["activity"],
                    round(main, 2),
                    round(cv, 2),
                    round(cv - main, 2)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, help="Base directory containing one folder per model ID.")
    parser.add_argument("--outpath", type=str, required=True, help="Where to save results figure to")

    parser.add_argument("--main-wandb-id", required=True, help="Directory name for the main model trained with all activities in distribution.")
    parser.add_argument("--cv-wandb-ids", nargs="+", required=True, help=("Leave-one-activity-out model IDs. Format: jump=id lunge=id running=id squat=id stairs=id standing=id"))
    parser.add_argument("--cv-wandb-ids-no-phys", nargs="+", default=None, help=("Leave-one-activity-out model IDs, without physics feats. Format: jump=id lunge=id running=id squat=id stairs=id standing=id"))
    
    parser.add_argument("--quantity", choices=["groundContactForce", "groundContactCenterOfPressureInBodyFrame"], default="groundContactForce")
    parser.add_argument("--summary-key", choices=["coord0", "coord1", "coord2", "avg_mag", "avg_l2"], default="coord1")
    parser.add_argument("--metric", choices=["MAE", "RMSE"], default="MAE")
    parser.add_argument("--units", choices=["BW", "percentBW", "cm", "percentPeakGRF"], default="BW")
    parser.add_argument("--ylim", type=float, default=None, help="Max ylim of output bar chart")
    parser.add_argument("--remove-x-ticks", action="store_true")

    args = parser.parse_args()
    cv_wandb_ids = parse_key_value_args(args.cv_wandb_ids)
    cv_wandb_ids_no_phys = parse_key_value_args(args.cv_wandb_ids_no_phys) if args.cv_wandb_ids_no_phys is not None else None

    os.makedirs(args.outpath, exist_ok=True)

    # Check for missing input args and other checks
    if args.units == "percentPeakGRF": assert args.quantity == "groundContactForce"
    missing = set(ACTIVITIES) - set(cv_wandb_ids)
    extra = set(cv_wandb_ids) - set(ACTIVITIES)
    if missing:
        raise ValueError(f"Missing CV model IDs for: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unexpected CV activity names: {sorted(extra)}")
    if cv_wandb_ids_no_phys is not None:
        missing = set(ACTIVITIES) - set(cv_wandb_ids_no_phys)
        extra = set(cv_wandb_ids_no_phys) - set(ACTIVITIES)
        if missing:
            raise ValueError(f"Missing no-phys CV model IDs for: {sorted(missing)}")
        if extra:
            raise ValueError(f"Unexpected no-phys CV activity names: {sorted(extra)}")

    rows = collect_activity_errors(
        results_dir=args.results_dir,
        main_wandb_id=args.main_wandb_id,
        cv_wandb_ids=cv_wandb_ids,
        cv_wandb_ids_no_phys=cv_wandb_ids_no_phys,
        metric=args.metric,
        quantity=args.quantity,
        summary_key=args.summary_key,
        output_units=args.units,
    )

    save_summary_csv(rows, os.path.join(args.outpath, f"cv_bar_{args.quantity}_{args.summary_key}_{args.units}_{args.metric}.csv"))
    out_fullpath = os.path.join(args.outpath, f"cv_bar_{args.quantity}_{args.summary_key}_{args.units}_{args.metric}.png")
    plot_errors(rows, out_fullpath=out_fullpath, ylim=args.ylim, remove_x_ticks=args.remove_x_ticks)


if __name__ == "__main__":
    main()
