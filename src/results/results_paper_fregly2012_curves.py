# Evaluate DynamicsNet on Grand Challenge datasets.
import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, Any
import argparse
import csv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.helpers import *
from results.helpers import *
from data.AddBiomechanicsDataset import get_stance_ixs_gait

# # # PLOT SETTINGS # # #
fontsize = 28
# # # # # # # #

# # # ARGS # # #
parser = argparse.ArgumentParser(description="Generate Fregly2012 results figure for publication")
parser.add_argument("--model-wandb-id", type=str, required=True, help="Model directory name.")
parser.add_argument("--output-type", type=str, default="grf", choices=["grf", "cop", "kam"], help="What output to plot")
parser.add_argument("--ylim", type=float, default=None, nargs=2, help="Upper and lower value limits for y-axis for output plot")
parser.add_argument("--y-bin-size", type=float, default=None, help="Bin size for y axis for output plots.")
parser.add_argument("--add-legend", action="store_true", help="Whether to include a legend in the output plot or not.")
parser.add_argument("--basedir", type=str, required=True, help="Dataset-specific results directory.")
parser.add_argument("--reference-dir", type=str, default=None, help="Directory containing Fregly2012 subject folders with IK and OSIM files. Required for KAM analysis.")
parser.add_argument("--outdir", type=str, default=None, help="Output directory; defaults to outputs/ under --basedir.")
parser.add_argument("--intermediates-dir", type=str, default=None, help="Directory for intermediate peak and curve files; defaults to intermediates/ under --basedir.")
parser.add_argument("--outputs-ref-frame", choices=['root', 'world'], default='world', help='Which ref frame the model results are in.')

args = parser.parse_args()
model_wandb_id = args.model_wandb_id
output_type = args.output_type
ylim = args.ylim
y_bin_size = args.y_bin_size
add_legend = args.add_legend
basedir = args.basedir
reference_dir = args.reference_dir
if output_type == "kam" and reference_dir is None:
    parser.error("--reference-dir is required for KAM analysis.")
outputs_ref_frame = args.outputs_ref_frame
# # # # # # # #

# # # HELPERS AND INFO # # #
subject_demo_info = {"Fregly2012_3GC": {"mass": 78.4, "height": 1.67},
                     "Fregly2012_4GC": {"mass": 66.7, "height": 1.68},
                     "Fregly2012_6GC": {"mass": 70.0, "height": 1.72}}

subj_info_map = {"3GC": {"activities": ["bouncy", "crouch_og", "medialthrust", "mtpgait", "ngait_og", "smooth_og", "trunksway"],
                         "foot": "left"},
                "4GC": {"activities": ["bouncy", "medthrust", "mildcrouch", "mtpgait", "ngait_og"],
                        "foot": "right"},
                "6GC": {"activities": ["bouncy", "crouch_og", "mtpgait", "ngait_og", "smooth"],
                        "foot": "right"}}

num_decimals = 2 if output_type == "kam" else 1 

def get_fregly_kam_paths(*, reference_dir: str, subj: str, trial_name: str) -> tuple[str, str]:
    base_datapath = os.path.join(reference_dir, subj)
    ik_datapath = os.path.join(base_datapath, f"{trial_name}_ik.mot")
    osim_model_path = os.path.join(base_datapath, f"{subj}.osim")
    return ik_datapath, osim_model_path

def make_fregly_data_keys(foot: str) -> Dict[str, Dict[str, Any]]:
    return {
        "Mocap/Force Plates": {
            "time": "time (sec)",
            "grf_keys": [
                f"grf_x_{foot} (BW)",
                f"grf_y_{foot} (BW)",
                f"grf_z_{foot} (BW)",
            ],
            "cop_keys": [
                f"cop_x_{foot} (cm)",
                f"cop_y_{foot} (cm)",
                f"cop_z_{foot} (cm)",
            ],
        },
        "DynamicsNet": {
            "time": "time (sec)",
            "grf_keys": [
                f"grf_x_{foot} (BW)",
                f"grf_y_{foot} (BW)",
                f"grf_z_{foot} (BW)",
            ],
            "cop_keys": [
                f"cop_x_{foot} (cm)",
                f"cop_y_{foot} (cm)",
                f"cop_z_{foot} (cm)",
            ],
        },
    }
# # # # # # # # # # # # # #

# # # MORE SETUP # # #
pred_dir = os.path.join(basedir, "predictions", model_wandb_id)
outdir = args.outdir or os.path.join(basedir, "outputs", model_wandb_id)
os.makedirs(outdir, exist_ok=True)
intermediates_dir = args.intermediates_dir or os.path.join(
    basedir, "intermediates", model_wandb_id)
os.makedirs(intermediates_dir, exist_ok=True)

ylabel = get_output_ylabel(output_type)
unit = get_results_unit(output_type, percent_bw_for_grf=True)
data_ids = ["Mocap/Force Plates", "DynamicsNet"]

# Init data storage
subj_ids = subj_info_map.keys()
shared_gait_data: Dict[str, Dict[str, list]] = {}
# Keep 3D GRF/CoP curves only for stance-phase ROI L2 error calculation.
shared_gait_vector_data = {} if output_type in ["grf", "cop"] else None

# Loop over subjects:
for subj_id in subj_ids:
    subj = f"Fregly2012_{subj_id}"
    subj_mass = subject_demo_info[subj]["mass"]
    subj_height = subject_demo_info[subj]["height"]

    foot = subj_info_map[subj_id]["foot"]
    activities = subj_info_map[subj_id]["activities"]
    csv_path = os.path.join(outdir, f"{subj}_errors_table_{output_type}_{foot}_{outputs_ref_frame}.csv")
    err_table_rows = []

    data_keys: Dict[str, Dict[str, Any]] = {"Mocap/Force Plates": {"time": "time (sec)", "grf_keys": [f"grf_x_{foot} (BW)", f"grf_y_{foot} (BW)", f"grf_z_{foot} (BW)"], "cop_keys": [f"cop_x_{foot} (cm)", f"cop_y_{foot} (cm)", f"cop_z_{foot} (cm)"]},
                                        "DynamicsNet": {"time": "time (sec)", "grf_keys": [f"grf_x_{foot} (BW)", f"grf_y_{foot} (BW)", f"grf_z_{foot} (BW)"], "cop_keys": [f"cop_x_{foot} (cm)", f"cop_y_{foot} (cm)", f"cop_z_{foot} (cm)"]}}
    
    for activity in activities:

        trial_names = [d.split("_pred")[0] for d in os.listdir(os.path.join(pred_dir, subj))
                        if d.endswith(f"pred_{outputs_ref_frame}.csv") and activity in d]

        # Store stance phase data.
        # Each detected stance gets its own key, e.g. "trial_stance1", "trial_stance2".
        stance_data_dict = {}
        # Vector curves are used only for ROI L2 error; scalar magnitude curves
        # remain unchanged for plotting and peak-error calculations.
        stance_vector_data_dict = {} if output_type in ["grf", "cop"] else None
        peaks_dict = {subj: {"peak1": {}, "peak2": {}}}
                    
        print(f"Processing {subj}, {trial_names=}")
        for trial_name in trial_names:
            print(f"Processing trial {trial_name}...")
            # Load true/pred data
            true_data = pd.read_csv(os.path.join(pred_dir, subj, f"{trial_name}_true_{outputs_ref_frame}.csv"))
            pred_data = pd.read_csv(os.path.join(pred_dir, subj, f"{trial_name}_pred_{outputs_ref_frame}.csv"))

            # Get stance phase timing based on force plate data
            grf_y_true = true_data[data_keys["Mocap/Force Plates"]["grf_keys"][1]].to_numpy()
            
            # # # ROI SEGMENTATION OPTIONS # # #
            # OPTION 1:
            # Select stance phase with longest contact time per trial (easiest way to filter out partial stance phases across different gait modifications)
            no_contact_mask = grf_y_true <= 0.001  # in BW
            if all(no_contact_mask):
                print(f"Skipping {trial_name} because no valid force to compare to...")
                continue
            stance_select = "first" if trial_name == "jw_mildcrouch4_segment_0" else "longest"  # manual edit for this trial because second stance phase has force cut off
            start_stance_ix, end_stance_ix = get_stance_ixs(no_contact_mask, select=stance_select)
            stance_ixs = [(start_stance_ix, end_stance_ix)]

            # OPTION 2:
            # Using stance segmentation from AddB
            # contact_arr = (grf_y_true > 0.001).astype(int)  # threshold in BW
            # if not np.any(contact_arr):
            #     print(f"Skipping {trial_name} because no valid force to compare to...")
            #     continue
            # stance_ixs = get_stance_ixs_gait(contact_arr, window_size=1, sampling_rate=100, expected_stance_time=0.7, stance_time_buffer=0.2, tail_off_buffer=0.05)
            # if len(stance_ixs) == 0:
            #     print(f"Skipping {trial_name} because no valid gait stance phase was detected...")
            #     continue

            print(f"Detected {len(stance_ixs)} stance phase(s) for {trial_name}")
            for stance_num, (start_stance_ix, end_stance_ix) in enumerate(stance_ixs):
                stance_key = f"{trial_name}_stance{stance_num + 1}"

                start_stance_time = true_data[data_keys["Mocap/Force Plates"]["time"]].iloc[start_stance_ix]
                end_stance_time = true_data[data_keys["Mocap/Force Plates"]["time"]].iloc[end_stance_ix]
                print(f"Processing {stance_key} ({start_stance_time} s to {end_stance_time} s)...")

                stance_data_dict[stance_key] = {"Mocap/Force Plates": None, "DynamicsNet": None}
                if stance_vector_data_dict is not None:
                    stance_vector_data_dict[stance_key] = {"Mocap/Force Plates": None, "DynamicsNet": None}
                peaks_dict[subj]["peak1"][stance_key] = {}
                peaks_dict[subj]["peak2"][stance_key] = {}

                # Access target output data and aggregate
                datas = [true_data, pred_data]
                for i, df in enumerate(datas):
                    data_id = data_ids[i]

                    if output_type == "kam":
                        ik_datapath, osim_model_path = get_fregly_kam_paths(reference_dir=reference_dir, subj=subj, trial_name=trial_name)
                    else:
                        ik_datapath = None
                        osim_model_path = None

                    stance_curve_data = get_stance_output_curve(
                        output_type=output_type,
                        df=df,
                        data_keys=data_keys,
                        data_id=data_id,
                        start_stance_time=start_stance_time,
                        end_stance_time=end_stance_time,
                        subj=subj,
                        trial_name=trial_name,
                        subj_mass=subj_mass,
                        subj_height=subj_height,
                        foot=foot,
                        outputs_ref_frame=outputs_ref_frame,
                        ik_datapath=ik_datapath,
                        osim_model_path=osim_model_path,
                        raw_data_ids=[],
                        return_vector=(stance_vector_data_dict is not None),
                    )

                    if stance_curve_data is None:
                        continue

                    if stance_vector_data_dict is not None:
                        stance_vector_data_dict[stance_key][data_id] = stance_curve_data
                        stance_data_mag = stance_curve_to_scalar_curve(stance_curve_data, output_type, foot)
                    else:
                        stance_data_mag = stance_curve_data

                    stance_data_dict[stance_key][data_id] = stance_data_mag

                    mid = int(0.5 * len(stance_data_mag))
                    peaks_dict[subj]["peak1"][stance_key][data_id] = get_point_metric(output_type, "peak", pd.Series(stance_data_mag[:mid]))[0]
                    peaks_dict[subj]["peak2"][stance_key][data_id] = get_point_metric(output_type, "peak", pd.Series(stance_data_mag[mid:]))[0]

        valid_stance_phases = [stance_key for stance_key in stance_data_dict.keys()
            if stance_data_dict[stance_key]["Mocap/Force Plates"] is not None
            and stance_data_dict[stance_key]["DynamicsNet"] is not None]

        if len(valid_stance_phases) == 0:
            print(f"Skipping {subj}, {activity}: no valid stance phases.")
            continue

        # Aggregate trials for shared gait types.
        shared_gait_type = get_shared_gait_type(activity)
        shared_gait_data.setdefault(shared_gait_type, {data_id: [] for data_id in data_ids})
        if shared_gait_vector_data is not None:
            shared_gait_vector_data.setdefault(shared_gait_type, {data_id: [] for data_id in data_ids})

        for stance_phase in valid_stance_phases:
            for data_id in data_ids:
                shared_gait_data[shared_gait_type][data_id].append(stance_data_dict[stance_phase][data_id])
                if shared_gait_vector_data is not None:
                    shared_gait_vector_data[shared_gait_type][data_id].append(stance_vector_data_dict[stance_phase][data_id])

        # Make individual stance phase plots.
        for i, data_id in enumerate(data_ids):
            data_id_alias = "true" if data_id == "Mocap/Force Plates" else "pred"

            plot_individual_curves(
                curves=stance_data_dict,
                stance_keys=valid_stance_phases,
                data_id=data_id,
                color="gray" if data_id == "Mocap/Force Plates" else gc_colors[shared_gait_type],
                ylabel=ylabel,
                outpath=os.path.join(
                    outdir,
                    f"{subj}_{activity}_ind_{output_type}_{foot}_{outputs_ref_frame}_{data_id_alias}.png"),
                ylim=ylim,
                fontsize=fontsize,
            )

        # Make aggregate plot.
        curves_by_method = {data_id: [
                stance_data_dict[stance_phase][data_id]
                for stance_phase in valid_stance_phases]
                for data_id in data_ids}

        plot_aggregate_curves(
            curves_by_method=curves_by_method,
            data_ids=data_ids,
            colors=["gray", gc_colors[shared_gait_type]],
            ylabel=ylabel,
            outpath=os.path.join(
                outdir,
                f"{subj}_{activity}_aggregate_{output_type}_{foot}_{outputs_ref_frame}.png",
            ),
            add_legend=add_legend,
            ylim=ylim,
            y_bin_size=y_bin_size,
            fontsize=fontsize)

        peaks_dict_outpath = os.path.join(intermediates_dir, f"{subj}_{activity}_aggregate_{output_type}_{foot}_{outputs_ref_frame}_peaks.npy")
        np.save(peaks_dict_outpath, peaks_dict)

        # Calculate errors.
        true_curves = np.vstack([
            stance_data_dict[stance_phase]["Mocap/Force Plates"]
            for stance_phase in valid_stance_phases
        ])
        pred_curves = np.vstack([
            stance_data_dict[stance_phase]["DynamicsNet"]
            for stance_phase in valid_stance_phases
        ])

        true_vector_curves = pred_vector_curves = None
        if stance_vector_data_dict is not None:
            true_vector_curves = np.stack([
                stance_vector_data_dict[stance_phase]["Mocap/Force Plates"]
                for stance_phase in valid_stance_phases], axis=0)
            pred_vector_curves = np.stack([
                stance_vector_data_dict[stance_phase]["DynamicsNet"]
                for stance_phase in valid_stance_phases], axis=0)

        errs = calc_pairwise_curve_errors(
            true_curves=true_curves,
            pred_curves=pred_curves,
            output_type=output_type,
            split_peaks=True,
            true_vector_curves=true_vector_curves,
            pred_vector_curves=pred_vector_curves,
        )

        err_log_path = os.path.join(
            outdir,
            f"{subj}_{activity}_aggregate_{output_type}_{foot}_{outputs_ref_frame}_errors.txt",
        )

        with open(err_log_path, "w") as err_log:
            write_to_log(err_log, f"roi MAE: {np.round(errs['roi_mean'], num_decimals)} {unit}\n")
            write_to_log(err_log, f"roi MAE std: {np.round(errs['roi_std'], num_decimals)} {unit}\n")
            write_to_log(err_log, f"sample size: {len(valid_stance_phases)} stance phases\n")
            write_to_log(
                err_log,
                f"sample size (trials): {len({stance_key.rsplit('_stance', 1)[0] for stance_key in valid_stance_phases})} unique trials\n",
            )
            write_to_log(err_log, "\n")

            write_to_log(err_log, f"peak1 MAE: {np.round(errs['peak1_mean'], num_decimals)} {unit}\n")
            write_to_log(err_log, f"peak1 MAE std: {np.round(errs['peak1_std'], num_decimals)} {unit}\n")
            write_to_log(err_log, f"sample size: {len(valid_stance_phases)} stance phases\n")
            write_to_log(
                err_log,
                f"sample size (trials): {len({stance_key.rsplit('_stance', 1)[0] for stance_key in valid_stance_phases})} unique trials\n",
            )
            write_to_log(err_log, "\n")

            write_to_log(err_log, f"peak2 MAE: {np.round(errs['peak2_mean'], num_decimals)} {unit}\n")
            write_to_log(err_log, f"peak2 MAE std: {np.round(errs['peak2_std'], num_decimals)} {unit}\n")
            write_to_log(err_log, f"sample size: {len(valid_stance_phases)} stance phases\n")
            write_to_log(
                err_log,
                f"sample size (trials): {len({stance_key.rsplit('_stance', 1)[0] for stance_key in valid_stance_phases})} unique trials\n",
            )
            write_to_log(err_log, "\n")

        err_table_rows.append([
            activity,
            len(valid_stance_phases),
            f"{errs['peak1_mean']:.{num_decimals}f} ({errs['peak1_std']:.{num_decimals}f})",
            f"{errs['peak2_mean']:.{num_decimals}f} ({errs['peak2_std']:.{num_decimals}f})",
            f"{errs['roi_mean']:.{num_decimals}f} ({errs['roi_std']:.{num_decimals}f})"
        ])

    # Output subject-level error table.
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "gait type",
            "no. stance phases",
            f"Peak 1 MAE (std) ({unit})",
            f"Peak 2 MAE (std) ({unit})",
            f"ROI MAE (std) ({unit})"
        ])
        writer.writerows(err_table_rows)

    print(f"Saved CSV table: {csv_path}")


# # # MAKE AGGREGATE PLOTS OVER SHARED ACTIVITY TYPES # # #
shared_err_table_rows = []

for shared_gait_type, gait_data in shared_gait_data.items():
    if any(len(gait_data[data_id]) == 0 for data_id in data_ids):
        print(f"Skipping shared plot for {shared_gait_type}: missing data.")
        continue

    true_curves = np.vstack(gait_data["Mocap/Force Plates"])
    pred_curves = np.vstack(gait_data["DynamicsNet"])

    true_vector_curves = pred_vector_curves = None
    if shared_gait_vector_data is not None:
        true_vector_curves = np.stack(shared_gait_vector_data[shared_gait_type]["Mocap/Force Plates"], axis=0)
        pred_vector_curves = np.stack(shared_gait_vector_data[shared_gait_type]["DynamicsNet"], axis=0)

    errs = calc_pairwise_curve_errors(
        true_curves=true_curves,
        pred_curves=pred_curves,
        output_type=output_type,
        split_peaks=True,
        true_vector_curves=true_vector_curves,
        pred_vector_curves=pred_vector_curves,
    )

    shared_err_table_rows.append([
        shared_gait_type,
        true_curves.shape[0],
        f"{errs['peak1_mean']:.{num_decimals}f} ({errs['peak1_std']:.{num_decimals}f})",
        f"{errs['peak2_mean']:.{num_decimals}f} ({errs['peak2_std']:.{num_decimals}f})",
        f"{errs['roi_mean']:.{num_decimals}f} ({errs['roi_std']:.{num_decimals}f})"
    ])

    for data_id in data_ids:
        print(f"Sample size for {shared_gait_type}, {data_id}: {len(gait_data[data_id])}")

    plot_aggregate_curves(
        curves_by_method=gait_data,
        data_ids=data_ids,
        colors=["gray", gc_colors[shared_gait_type]],
        ylabel=ylabel,
        outpath=os.path.join(
            outdir,
            f"all_subjects_{shared_gait_type}_aggregate_{output_type}_{outputs_ref_frame}.png",
        ),
        add_legend=add_legend,
        ylim=ylim,
        y_bin_size=y_bin_size,
        fontsize=fontsize,
    )
# Overall error across all shared gait trials.
true_curves = np.vstack([
    curve
    for gait_data in shared_gait_data.values()
    for curve in gait_data["Mocap/Force Plates"]
])
pred_curves = np.vstack([
    curve
    for gait_data in shared_gait_data.values()
    for curve in gait_data["DynamicsNet"]
])

true_vector_curves = pred_vector_curves = None
if shared_gait_vector_data is not None:
    true_vector_curves = np.stack([
        curve
        for gait_data in shared_gait_vector_data.values()
        for curve in gait_data["Mocap/Force Plates"]], axis=0)
    pred_vector_curves = np.stack([
        curve
        for gait_data in shared_gait_vector_data.values()
        for curve in gait_data["DynamicsNet"]], axis=0)

errs = calc_pairwise_curve_errors(
    true_curves=true_curves,
    pred_curves=pred_curves,
    output_type=output_type,
    split_peaks=True,
    true_vector_curves=true_vector_curves,
    pred_vector_curves=pred_vector_curves,
)
shared_gait_order = [
    "ngait",
    "bouncy",
    "crouch",
    "mtpgait",
    "medialthrust",
    "smooth",
    "trunksway"]
order_map = {gait_type: i for i, gait_type in enumerate(shared_gait_order)}

shared_err_table_rows.sort(key=lambda row: order_map.get(row[0].lower(), len(order_map)))

shared_err_table_rows.append([
    "Overall",
    true_curves.shape[0],
    f"{errs['peak1_mean']:.{num_decimals}f} ({errs['peak1_std']:.{num_decimals}f})",
    f"{errs['peak2_mean']:.{num_decimals}f} ({errs['peak2_std']:.{num_decimals}f})",
    f"{errs['roi_mean']:.{num_decimals}f} ({errs['roi_std']:.{num_decimals}f})"
])

# Write out shared gait error table.
shared_csv_path = os.path.join(
    outdir,
    f"all_subjects_shared_gait_errors_table_{output_type}_{outputs_ref_frame}.csv",
)

with open(shared_csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "shared gait type",
        "no. stance phases",
        f"Peak 1 MAE (std) ({unit})",
        f"Peak 2 MAE (std) ({unit})",
        f"ROI MAE (std) ({unit})"
    ])
    writer.writerows(shared_err_table_rows)

print(f"Saved shared gait error table: {shared_csv_path}")
