import os
import numpy as np
import matplotlib.pyplot as plt
import sys
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from results.helpers import *

plt.rcParams.update({'font.size': 21})

parser = argparse.ArgumentParser(description="Make Grand Challenge peak correlations")
parser.add_argument("--basedir", type=str, required=True, help="Dataset-specific results directory.")
parser.add_argument("--peaks-dir", type=str, default=None, help="Directory containing input peak NPY files; defaults to intermediates/ under --basedir.")
parser.add_argument("--outdir", type=str, default=None, help="Output directory; defaults to outputs/ under --basedir.")
parser.add_argument("--model-wandb-id", type=str, required=True, help="Model directory name.")

parser.add_argument("--analysis-type", choices=["diff", "base"], help="base = actual peaks, including ngait; diff = gait mod diff from ngait")
parser.add_argument("--peak-num", choices=["1", "2"])
parser.add_argument("--output-type", choices=["grf", "kam"])
parser.add_argument("--outputs-ref-frame", choices=["world", "root"], default="world")


# # # SETTINGS # # #
args = parser.parse_args()
analysis_type = args.analysis_type
peak_num = args.peak_num
basedir = args.basedir
model_wandb_id = args.model_wandb_id
output_type = args.output_type
outputs_ref_frame = args.outputs_ref_frame

peaks_dir = args.peaks_dir or os.path.join(basedir, "intermediates", model_wandb_id)
outdir = args.outdir or os.path.join(basedir, "outputs", model_wandb_id)
os.makedirs(outdir, exist_ok=True)


plt.figure(figsize=(6, 6))
true_arr, pred_arr = [], []

# For plotting one square per shared gait type, pooled across subjects/trials.
for subj, subj_info in GC_SUBJ_INFO_LOOKUP.items():
    if subj == "Fregly2012_3GC": marker = "o"
    elif subj ==  "Fregly2012_4GC": marker = "^"
    elif subj ==  "Fregly2012_6GC": marker = "D"

    foot = subj_info["side"]

    activities = subj_info["gait_mods"].copy()
    if analysis_type == "base":
        activities.insert(0, subj_info["natural"])

    # calc average true peak for this subject's natural gait
    if analysis_type == "diff":
        peaks_dict_ngait = np.load(os.path.join(peaks_dir,
                f"{subj}_{subj_info['natural']}_aggregate_{output_type}_{foot}_{outputs_ref_frame}_peaks.npy"),
            allow_pickle=True).item()

        ngait_avg_pk_true = np.mean([
            peaks_dict_ngait[subj][f"peak{peak_num}"][trial_name]["Mocap/Force Plates"]
            for trial_name in peaks_dict_ngait[subj][f"peak{peak_num}"].keys()
            if "Mocap/Force Plates" in peaks_dict_ngait[subj][f"peak{peak_num}"][trial_name]
        ])
        ngait_avg_pk_pred = np.mean([
            peaks_dict_ngait[subj][f"peak{peak_num}"][trial_name]["DynamicsNet"]
            for trial_name in peaks_dict_ngait[subj][f"peak{peak_num}"].keys()
            if "DynamicsNet" in peaks_dict_ngait[subj][f"peak{peak_num}"][trial_name]
        ])

        print(f"{subj} average ngait true peak: {ngait_avg_pk_true}")
        print(f"{subj} average ngait pred peak: {ngait_avg_pk_pred}")

    for activity in activities:
        shared_gait_type = get_shared_gait_type(activity)
        color = gc_colors[f"{shared_gait_type}_mid"]

        peaks_dict_path = os.path.join(peaks_dir, f"{subj}_{activity}_aggregate_{output_type}_{foot}_{outputs_ref_frame}_peaks.npy")
        peaks_dict = np.load(peaks_dict_path, allow_pickle=True).item()

        for trial_name, data in peaks_dict[subj][f"peak{peak_num}"].items():
            if "Mocap/Force Plates" not in data or "DynamicsNet" not in data:
                print(f"*** SKIPPING {subj} {trial_name} due to missing mocap/fp or DynamicsNet entry")
                continue

            if analysis_type == "base":
                true, pred = data["Mocap/Force Plates"], data["DynamicsNet"]
            elif analysis_type == "diff":
                true = data["Mocap/Force Plates"] - ngait_avg_pk_true
                pred = data["DynamicsNet"] - ngait_avg_pk_pred

            plt.scatter(true, pred, c=color, s=95, marker=marker)

            true_arr.append(true)
            pred_arr.append(pred)

ax = plt.gca()
make_corr_plot(np.asarray(true_arr, dtype=float), np.asarray(pred_arr, dtype=float), ax,
    os.path.join(outdir, f"all_subjects_peak{peak_num}_{analysis_type}_{output_type}_{outputs_ref_frame}_corr_plot.png"))
