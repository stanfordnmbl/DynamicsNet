# Generate results figure demonstrating DynamicsNet performance on detecting postural sway in clinical population from Santos2017 dataset
# https://peerj.com/articles/3626
import os
import matplotlib.pyplot as plt
import pandas as pd
import argparse
import numpy as np
import sys
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.ticker import MultipleLocator

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from results.helpers import *

# hard-coded limits for cop net grid plots
AGGREGATE_XLIM = [-4, 3.5]
AGGREGATE_YLIM = [18.25, 26.5]

plt.rcParams.update({"font.size": 20})


def get_copnet_xz(data):
    r_grf_y = data["grf_y_right (BW)"].to_numpy()
    l_grf_y = data["grf_y_left (BW)"].to_numpy()
    total_grf_y = r_grf_y + l_grf_y
    copnet_x = (data["cop_x_right (cm)"].to_numpy() * r_grf_y + data["cop_x_left (cm)"].to_numpy() * l_grf_y) / total_grf_y
    copnet_z = (data["cop_z_right (cm)"].to_numpy() * r_grf_y + data["cop_z_left (cm)"].to_numpy() * l_grf_y) / total_grf_y
    return np.column_stack([copnet_x, copnet_z])


def plot_copnet_xz_trajectories(ax, seg_true_list, seg_pred_list, plot_settings, alpha=1.0):
    ax.grid(True)

    # Total number of drawable line pieces across the trial.
    total_lines = sum(max(len(seg) - 1, 0) for seg in seg_true_list)
    denominator = max(total_lines - 1, 1)

    for label, segments in [("true", seg_true_list), ("pred", seg_pred_list)]:
        # Fade from light to dark based on % time of trial
        base_color = np.array(to_rgb(plot_settings[label]["color"]))
        start_color = 0.75 * np.ones(3) + 0.25 * base_color
        line_offset = 0

        for segment_index, data in enumerate(segments):
            # Swap columns so x-axis = CoPnet Z and y-axis = CoPnet X.
            points = get_copnet_xz(data)[:, [1, 0]]

            if len(points) < 2:
                continue

            lines = np.stack([points[:-1], points[1:]], axis=1)

            # Continuous trial-wide time, without connecting segments.
            time = (line_offset + np.arange(len(lines))) / denominator

            # Blend from white at trial start to base color at trial end.
            colors = ((1 - time[:, None]) * start_color + time[:, None] * base_color)
            ax.add_collection(LineCollection(lines, colors=colors, alpha=alpha, label=label if segment_index == 0 else None))
            line_offset += len(lines)

    ax.autoscale_view()


def plot_copnet_ellipse(ax, ellipse_true, ellipse_pred, center_true, center_pred, area_true, area_pred, plot_settings, ellipse_line_settings, outputs_ref_frame, fill_ellipse = False, plot_centroid = False, outdir = None):
    if fill_ellipse:
        ax.fill(ellipse_true[1], ellipse_true[0], color=plot_settings["true"]["color"], alpha=0.25, label=f"True ellipse ({area_true:.2f} cm²)")
        ax.fill(ellipse_pred[1], ellipse_pred[0], color=plot_settings["pred"]["color"], alpha=0.25, label=f"Pred ellipse ({area_pred:.2f} cm²)")
    # Plot ellipses
    ax.plot(ellipse_true[1], ellipse_true[0], color=plot_settings["true"]["color"], linewidth=3.0, linestyle=ellipse_line_settings[trial_ix], label=f"True ellipse ({area_true:.2f} cm²)")
    ax.plot(ellipse_pred[1], ellipse_pred[0], color=plot_settings["pred"]["color"], linewidth=3.0, linestyle=ellipse_line_settings[trial_ix], label=f"Pred ellipse ({area_pred:.2f} cm²)")
    if plot_centroid:
        ax.scatter(center_true[1], center_true[0], color=plot_settings["true"]["color"], s=30, alpha=0.75)
        ax.scatter(center_pred[1], center_pred[0], color=plot_settings["pred"]["color"], s=30, alpha=0.75)
    if outputs_ref_frame == "world":
        ax.set_xlim(AGGREGATE_XLIM)  # hard-coded based on observed individual subject graphs from before
        ax.set_ylim(AGGREGATE_YLIM)
    ax.figure.tight_layout()
    if outdir is not None: ax.figure.savefig(outdir, dpi=300)


parser = argparse.ArgumentParser(description="Generate Santos2017 results figure for publication")
parser.add_argument("--model-wandb-id", type=str, required=True, help="wandb ID or model folder name.")
parser.add_argument("--basedir", type=str, required=True, help="Santos2017 results data directory containing predictions/.")
parser.add_argument("--reference-dir", type=str, required=True, help="Santos2017 evaluation data directory containing subject folders.")
parser.add_argument("--outdir", type=str, default=None, help="Output directory. Defaults to <basedir>/outputs/<model-wandb-id>.")
parser.add_argument("--subj-id", type=str, default=None, help="Subject ID (i.e., Santos2017_subject##) to evaluate. If None (default), will evaluate all subjects in test set data dir.")
parser.add_argument("--trial-type-id", type=str, help="Name of trial to evaluate. If the name includes 'segment', will evaluate that single (AddBiomechanics) trial. " \
                                                                    "Otherwise, will evaluate all trial names containing given substring (usually identifying closed vs. open eyes trials and surface type like 'CR', etc.).")
parser.add_argument("--outputs-ref-frame", choices=['root', 'world'], default='world', help='Which ref frame the model results are in.')

args = parser.parse_args()
model_wandb_id = args.model_wandb_id
basedir = args.basedir
subj_id = args.subj_id
trial_type_id = args.trial_type_id
outputs_ref_frame = args.outputs_ref_frame

pred_dir = os.path.join(basedir, "predictions", model_wandb_id)
reference_dir = args.reference_dir
outdir = args.outdir or os.path.join(basedir, "outputs", model_wandb_id)
os.makedirs(outdir, exist_ok=True)
data_file_ending = f"_{outputs_ref_frame}"

plot_settings = {"true": {"color": "gray", "linestyle": '--'},
                    "pred": {"color": "#B23537", "linestyle": '-'}}
ellipse_line_settings = ["--", ":", "-"]  # from trials 1 to 3

if subj_id is None:
    subj_ids = [f for f in os.listdir(reference_dir) if not f.startswith(".") and os.path.isdir(os.path.join(reference_dir, f))]
else:  # run given subject only
    subj_ids = [subj_id]
print(f"Processing subjects {subj_ids=}")

# Store copnet area/vel stats across subjects
copnet_area_vel_stats = {subj_id: {} for subj_id in subj_ids}
# Calc errors over all subjects and trials
all_abs_errors = {"area": [], "vel": []}

for subj_id in subj_ids:
    fs = 100  # hard-coded from AddB dataset
    if "segment" in trial_type_id:
        trial_bases = [trial_type_id]
    else:
        mot_filenames = [f for f in os.listdir(os.path.join(reference_dir, subj_id)) if f.endswith('.mot')]
        subj_id_num = int(subj_id.split("subject")[1])
        trial_subj_id = f"{subj_id_num + 1:02d}"       
        trial_names = sorted({f.removesuffix('_ik.mot').removesuffix('_grf.mot') for f in mot_filenames if f.startswith(f"PDS{trial_subj_id}{trial_type_id}")})
        trial_bases = sorted({t.split("_segment_")[0] for t in trial_names})
    print(f"Processing trials for {subj_id}: {trial_bases=}")

    # Data storage over trials
    grf_y_dict = {side: {measure_type: [] for measure_type in ["true", "pred"]} for side in ["left", "right"]}
    # Calculate COPNET metric from Santos et al., 2017
    copnet_x_dict = {label: [] for label in ["true", "pred"]}
    copnet_z_dict = {label: [] for label in ["true", "pred"]}
    copnet_areas_dict = {label: [] for label in ["true", "pred"]}
    copnet_vels_dict = {label: [] for label in ["true", "pred"]}

    # For aggregate ellipses plot with all trials for current participant
    fig_all_trials, ax_all_trials = plt.subplots(figsize=(4, 6))
    #ax_all_trials.grid(True)

    
    for trial_ix, trial_name in enumerate(trial_bases):
        
        # Load data and calculate CoPnet velocity within each segment
        trial_vels = {measure_type: [] for measure_type in ["true", "pred"]}
        segment_durations = []

        if "segment" in trial_type_id:
            # Load force plate data
            true_data = pd.read_csv(os.path.join(pred_dir, subj_id, f"{trial_name}_true{data_file_ending}.csv"))
            true_data = true_data.iloc[1:-1]  # remove first and last frame due to GRF = 0 AddB issue
            # Load predictions
            pred_data = pd.read_csv(os.path.join(pred_dir, subj_id, f"{trial_name}_pred{data_file_ending}.csv"))
            pred_data = pred_data.iloc[1:-1]
            assert true_data.shape == pred_data.shape
            seg_true_list, seg_pred_list = [true_data], [pred_data]
            for measure_type, data in zip(["true", "pred"], [true_data, pred_data]):
                trial_vels[measure_type].append(calc_copnet_vel(get_copnet_xz(data), fs))
            segment_durations.append(len(true_data) / fs)

        else:  # iterate through all segments for a given trial
            seg_true_list, seg_pred_list = [], []
            for seg_idx in range(3):
                seg_name = f"{trial_name}_segment_{seg_idx}"
                seg_true_path = os.path.join(pred_dir, subj_id, f"{seg_name}_true{data_file_ending}.csv")
                seg_pred_path = os.path.join(pred_dir, subj_id, f"{seg_name}_pred{data_file_ending}.csv")
                if os.path.exists(seg_true_path) and os.path.exists(seg_pred_path):
                    seg_true = pd.read_csv(seg_true_path).iloc[1:-1]
                    seg_pred = pd.read_csv(seg_pred_path).iloc[1:-1]
                    assert seg_true.shape == seg_pred.shape
                    for measure_type, data in zip(["true", "pred"], [seg_true, seg_pred]):
                        trial_vels[measure_type].append(calc_copnet_vel(get_copnet_xz(data), fs))
                    segment_durations.append(len(seg_true) / fs)
                    seg_true_list.append(seg_true)
                    seg_pred_list.append(seg_pred)
            if not seg_true_list:
                print(f"No segments found for {trial_name}")
                continue
            true_data = pd.concat(seg_true_list, ignore_index=True)
            pred_data = pd.concat(seg_pred_list, ignore_index=True)
            assert true_data.shape == pred_data.shape

        # Store one duration-weighted mean velocity per trial
        for measure_type in ["true", "pred"]:
            copnet_vels_dict[measure_type].append(np.average(trial_vels[measure_type], weights=segment_durations))
            
        # Calculate metrics:
        copnet_x, copnet_z = {}, {}
        for measure_type, data in zip(["true", "pred"], [true_data, pred_data]):
            
            # GRF data storage across trials
            for side in ["right", "left"]:
                grf_y_dict[side][measure_type].append(data[f"grf_y_{side} (BW)"].to_numpy())
            
            # Calculate copnet and store
            copnet_xz = get_copnet_xz(data)
            copnet_x[measure_type] = copnet_xz[:, 0]
            copnet_z[measure_type] = copnet_xz[:, 1]
            copnet_x_dict[measure_type].append(copnet_x[measure_type])
            copnet_z_dict[measure_type].append(copnet_z[measure_type])
            
        # Make CoP area / hyperellipsoid analysis and plots from concatenated trial segments (adapting from Santos et al., 2017):
        copnet_xz_true = np.column_stack([copnet_x["true"], copnet_z["true"]])
        copnet_xz_pred = np.column_stack([copnet_x["pred"], copnet_z["pred"]])
        area_true, axes_true, angles_true, center_true, R_true = hyperellipsoid(copnet_xz_true, show=False)
        area_pred, axes_pred, angles_pred, center_pred, R_pred = hyperellipsoid(copnet_xz_pred, show=False)
        # Store pooled area; one duration-weighted velocity was stored for this trial
        copnet_areas_dict["true"].append(area_true)
        copnet_areas_dict["pred"].append(area_pred)
        # Generate ellipse outlines
        theta = np.linspace(0, 2*np.pi, 200)
        ellipse_true = (R_true @ np.array([axes_true[0]*np.cos(theta), axes_true[1]*np.sin(theta)])) + center_true[:, None]
        ellipse_pred = (R_pred @ np.array([axes_pred[0]*np.cos(theta), axes_pred[1]*np.sin(theta)])) + center_pred[:, None]
        
        # Plot COPNET x-z trajectories, without connecting separate segments, for current trial
        fig_trial, ax_trial = plt.subplots(figsize=(3, 6))
        plot_copnet_xz_trajectories(ax_trial, seg_true_list, seg_pred_list, plot_settings)
        plot_copnet_ellipse(ax_trial, ellipse_true, ellipse_pred, center_true, center_pred, area_true, area_pred, plot_settings, ellipse_line_settings, outputs_ref_frame,
        outdir = os.path.join(outdir, f"{subj_id}_{trial_name}_copnet_map_ellipse_{outputs_ref_frame}.png"))

        # Add to plot for ellipses over all trials
        plot_copnet_ellipse(ax_all_trials, ellipse_true, ellipse_pred, center_true, center_pred, area_true, area_pred, plot_settings, ellipse_line_settings, outputs_ref_frame)

        # make cop x-z maps, without connecting separate segments
        for side in ["right", "left"]:
            plt.figure(figsize=(3,6))
            for seg_true, seg_pred in zip(seg_true_list, seg_pred_list):
                plt.plot(seg_true[f"cop_z_{side} (cm)"].to_numpy(), seg_true[f"cop_x_{side} (cm)"].to_numpy(), color=plot_settings["true"]["color"], alpha=0.75, label="true")
                plt.plot(seg_pred[f"cop_z_{side} (cm)"].to_numpy(), seg_pred[f"cop_x_{side} (cm)"].to_numpy(), color=plot_settings["pred"]["color"], alpha=0.75, label="pred")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, f"{subj_id}_{trial_name}_cop_map_{side.lower()}_{outputs_ref_frame}.png"), dpi=300)

        # Plot CoP net trajectories, without connecting separate segments
        plt.figure(figsize=(3,6))
        plot_copnet_xz_trajectories(plt.gca(), seg_true_list, seg_pred_list, plot_settings)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"{subj_id}_{trial_name}_copnet_map_{outputs_ref_frame}.png"), dpi=300)

        print(f"Finished processing {trial_name}, {trial_ix} of {len(trial_bases)}")

    # Save all trials ellipses plot
    all_trials_outdir = os.path.join(outdir, f"{subj_id}_all_trials_copnet_map_ellipse_{outputs_ref_frame}.png")
    ax_all_trials.set_xlabel("med-lat netCOP (cm)")
    ax_all_trials.set_ylabel("ant-post netCOP (cm)")
    fig_all_trials.tight_layout()
    fig_all_trials.savefig(all_trials_outdir, dpi=300)
    plt.close(fig_all_trials)

    # Make simple GRF plots:
    for side in ["right", "left"]:
        plt.figure(figsize=(3,3))
        for measure_type in ["true", "pred"]:
            stacked_data = np.vstack(grf_y_dict[side][measure_type])  # average over all trials for given trial condition
            mean = np.mean(stacked_data, axis=0)
            std = np.std(stacked_data, axis=0)
            time = np.arange(stacked_data.shape[-1]) / fs
            plt.plot(time, mean, color=plot_settings[measure_type]["color"], linestyle=plot_settings[measure_type]["linestyle"])
            plt.fill_between(time, mean - std, mean + std, alpha = 0.2, color = plot_settings[measure_type]["color"])
        plt.ylim((0.37, 0.66))
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"{subj_id}_{trial_type_id}_vertgrf_{side.lower()}_aggregate_{outputs_ref_frame}.png"), dpi=300)

    # Calc means and stds
    for measure_type in ["true", "pred"]:
        area_mean, area_std = np.mean(copnet_areas_dict[measure_type]), np.std(copnet_areas_dict[measure_type])
        vel_mean, vel_std = np.mean(copnet_vels_dict[measure_type]), np.std(copnet_vels_dict[measure_type])
        print(f"area {measure_type}: mean = {area_mean}, std = {area_std}")
        print(f"vel {measure_type}: mean = {vel_mean}, std = {vel_std}")
        copnet_area_vel_stats[subj_id][f"area_{measure_type}"] = {"mean": area_mean, "std": area_std}
        copnet_area_vel_stats[subj_id][f"vel_{measure_type}"]  = {"mean": vel_mean, "std": vel_std}
    
    # Calc errors per subject (and aggregate over all subjects and trials)
    for metric, metric_dict in [("area", copnet_areas_dict), ("vel", copnet_vels_dict)]:
        abs_errors = np.abs(np.array(metric_dict["true"]) - np.array(metric_dict["pred"]))
        all_abs_errors[metric].extend(abs_errors.tolist())
        mae = np.mean(abs_errors)
        print(f"For participant {subj_id}: {metric} MAE: {mae} {'cm^2' if metric == 'area' else 'cm/s'}")

# Calc errors over all subjects and trials
for metric in ["area", "vel"]:
    print(f"Overall: {metric} MAE: {np.mean(all_abs_errors[metric])} {'cm^2' if metric == 'area' else 'cm/s'}")

# Make bar charts
sorted_stats = sorted(
    copnet_area_vel_stats.items(),
    key=lambda kv: kv[1]["area_true"]["mean"]
)
subjects = ["S" + str(int(s.split("subject")[1])+1) for s, _ in sorted_stats]
x = np.arange(len(subjects))
width = 0.35
stats_log = open(os.path.join(outdir, "stats_log.txt"), "w")

for metric in ["area", "vel"]:
    true_mean = [v[f"{metric}_true"]["mean"] for _, v in sorted_stats]
    pred_mean = [v[f"{metric}_pred"]["mean"] for _, v in sorted_stats]
    true_std  = [v[f"{metric}_true"]["std"] for _, v in sorted_stats]
    pred_std  = [v[f"{metric}_pred"]["std"] for _, v in sorted_stats]

    plt.figure(figsize=(4.5, 6))
    plt.bar(x - width/2, true_mean, yerr=true_std, width=width,
            color=np.clip(np.array(to_rgb("gray")) * 1.2, 0, 1), alpha=1, capsize=4, label="True")
    plt.bar(x + width/2, pred_mean, yerr=pred_std, width=width,
            color=plot_settings["pred"]["color"], alpha=1, capsize=4, label="Pred")
    plt.xticks(x, subjects, rotation=45, ha="right")
    plt.ylabel(r"average netCoP area (cm$^2$)" if metric == "area" else "average netCoP velocity (cm/s)")
    #plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"copnet_{metric}_{trial_type_id}_bars_{outputs_ref_frame}.png"), dpi=300)

    write_to_log(stats_log, f"{metric=}\n")
    write_to_log(stats_log, f"\t{true_mean=}\n")
    write_to_log(stats_log, f"\t{true_std=}\n")
    write_to_log(stats_log, f"\t{pred_mean=}\n")
    write_to_log(stats_log, f"\t{pred_std=}\n")
    write_to_log(stats_log, f"\tdiff between means: {abs(np.array(true_mean)-np.array(pred_mean))}\n")
