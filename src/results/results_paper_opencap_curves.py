# Generate OpenCap validation dataset performance for DynamicsNet paper
# Comparing GRF, KAM, CoP, ID joint torques for stance phases:
# 1) force plates (with mocap kinematics)
# 2) DynamicsNet (with video kinematics)
# 3) OpenCap dynamic simulation (with video kinematics)

import os
import sys
import re
import argparse
from typing import List, Dict, Any, Optional
from numpy import ndarray
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.helpers import *
from results.helpers import *
from data.OpenSimDataset import read_storage_file

# # # HELPERS # # #

def is_id_output(output_type: str) -> bool:
    return output_type.startswith("id_")


def load_storage_indexed(path: str) -> pd.DataFrame:
    return read_storage_df(path, index_time=True)


def get_opencap_data_paths(
    *,
    basedir: str,
    processing_type: str,
    reg_subj_id: str,
    trial_name: str,
    data_id: str,
    input_type: str
) -> tuple[str, str]:
    """
    Dataset-specific path logic for KAM calculation.
    """
    use_mocap = (data_id == "Mocap/Force Plates" or (data_id == "DynamicsNet" and input_type == "mocap"))

    if use_mocap:
        if processing_type == "osim":
            base_datapath = os.path.join(
                basedir,
                "reference_data",
                "LabValidation_withVideos",
                reg_subj_id,
                "OpenSimData",
                "Mocap",
            )
        else:
            raise ValueError(f"Unsupported processing_type: {processing_type}")

    else:
        if processing_type == "osim":
            base_datapath = os.path.join(
                basedir,
                "reference_data",
                "LabValidation_withVideos",
                reg_subj_id,
                "OpenSimData",
                "Video",
                "HRNet",
                "2-cameras",
            )
        else:
            raise ValueError(f"Unsupported processing_type: {processing_type}")

    if processing_type == "osim":
        ik_datapath = os.path.join(base_datapath, "IK", f"{trial_name}.mot")
        osim_model_path = os.path.join(
            base_datapath,
            "Model",
            "LaiArnoldModified2017_poly_withArms_weldHand_scaled.osim",
        )
    else:
        raise ValueError(f"Unsupported processing type {processing_type}")

    return ik_datapath, osim_model_path


def load_method_data(
    *,
    basedir: str,
    model_wandb_id: str,
    subj: str,
    reg_subj_id: str,
    processing_type: str,
    input_type: str,
    trial_name: str,
    trial_id: str,
    output_type: str,
    outputs_ref_frame: str,
) -> Optional[Dict[str, Any]]:
    pred_base = get_opencap_dn_pred_base(
        basedir=basedir,
        model_wandb_id=model_wandb_id,
        subj=subj,
        processing_type=processing_type,
        input_type=input_type,
        trial_name=trial_name,
    )

    is_squat = "squat" in trial_name.lower()

    if is_id_output(output_type):
        id_paths = get_opencap_id_paths(
            basedir=basedir,
            model_wandb_id=model_wandb_id,
            subj=subj,
            reg_subj_id=reg_subj_id,
            processing_type=processing_type,
            input_type=input_type,
            trial_name=trial_name,
            trial_id=trial_id,
        )

        if is_squat:
            sim_paths = get_squat_sim_rep_paths(
                basedir,
                reg_subj_id,
                trial_name,
                filename="kinetics.mot",
            )
            if not sim_paths:
                return None

            sim_datas = [
                load_filtered_opencap_storage(path, trial_name)
                for path in sim_paths
            ]
            return {
                "Mocap/Force Plates": load_storage_indexed(id_paths["Mocap/Force Plates"]),
                "OpenCap": [df.set_index("time") for df in sim_datas],
                "DynamicsNet": load_storage_indexed(id_paths["DynamicsNet"]),
                "_roi_source": sim_datas,
            }

        out = {
            data_id: load_storage_indexed(path)
            for data_id, path in id_paths.items()
        }
        opencap_sim = load_filtered_opencap_storage(
            id_paths["OpenCap"],
            trial_name,
        )
        out["OpenCap"] = opencap_sim.set_index("time")
        out["_roi_source"] = opencap_sim
        return out

    pred_data = pd.read_csv(os.path.join(pred_base, f"{trial_name}_pred_{outputs_ref_frame}.csv"))

    if is_squat:
        sim_paths = get_squat_sim_rep_paths(
            basedir,
            reg_subj_id,
            trial_name,
            filename="forces_resultant.mot",
        )
        if not sim_paths:
            return None

        sim_datas = [
            load_filtered_opencap_storage(path, trial_name)
            for path in sim_paths
        ]
        return {
            "Mocap/Force Plates": None,
            "OpenCap": sim_datas,
            "DynamicsNet": pred_data,
            "_roi_source": sim_datas,
        }

    simu_data = load_filtered_opencap_storage(
        os.path.join(
            basedir,
            "reference_data", "sim_grf_aggregated", reg_subj_id, "HRNet",
            "2-cameras", trial_id, "forces_resultant.mot",
        ),
        trial_name,
    )

    return {
        "Mocap/Force Plates": None,
        "OpenCap": simu_data,
        "DynamicsNet": pred_data,
        "_roi_source": simu_data,
    }


def get_curve_for_method(
    *,
    data_id: str,
    method_data: Dict[str, Any],
    true_data: pd.DataFrame,
    output_type: str,
    roi_idx: int,
    start_time: float,
    end_time: float,
    subj: str,
    trial_name: str,
    subj_mass: float,
    subj_height: float,
    foot: str,
    outputs_ref_frame: str,
    data_keys: Dict[str, Dict[str, Any]],
    basedir: str,
    processing_type: str,
    reg_subj_id: str,
    return_vector: bool = False,
    input_type: str
):
    if is_id_output(output_type):
        df = method_data[data_id]
        if isinstance(df, list):
            df = df[roi_idx]

        if data_id == "Mocap/Force Plates":
            sim_df = method_data["OpenCap"]
            if isinstance(sim_df, list):
                sim_df = sim_df[roi_idx]
            df = resample_opencap_reference_to_sim(df, sim_df)

        return get_opencap_id_curve(
            df=df,
            dof=output_type.removeprefix("id_"),
            start_time=start_time,
            end_time=end_time,
            subj_mass=subj_mass,
            subj_height=subj_height)

    if data_id == "Mocap/Force Plates":
        sim_df = method_data["OpenCap"]
        if isinstance(sim_df, list):
            sim_df = sim_df[roi_idx]
        df = resample_opencap_reference_to_sim(true_data, sim_df)
    else:
        df = method_data[data_id]
        if isinstance(df, list):
            df = df[roi_idx]

    if output_type == "kam":
        assert foot == "left"
        assert outputs_ref_frame == "world"

        ik_datapath, osim_model_path = get_opencap_data_paths(
            basedir=basedir,
            processing_type=processing_type,
            reg_subj_id=reg_subj_id,
            trial_name=trial_name,
            data_id=data_id,
            input_type=input_type
        )
    else:
        ik_datapath = None
        osim_model_path = None

    return get_stance_output_curve(
        output_type=output_type,
        df=df,
        data_keys=data_keys,
        data_id=data_id,
        start_stance_time=start_time,
        end_stance_time=end_time,
        subj=subj,
        trial_name=trial_name,
        subj_mass=subj_mass,
        subj_height=subj_height,
        foot=foot,
        outputs_ref_frame=outputs_ref_frame,
        ik_datapath=ik_datapath,
        osim_model_path=osim_model_path,
        raw_data_ids=["Mocap/Force Plates", "OpenCap"],
        return_vector=return_vector,
    )


def save_peak(
    peaks_dict: Dict[str, Dict[str, Dict[str, float]]],
    subj: str,
    data_id: str,
    trial_name: str,
    roi_idx: int,
    curve: np.ndarray,
    peak_type: str,
    activity: str,
    output_type: str,
):
    if peak_type == "early":
        peak_curve = curve[: int(0.5 * len(curve))]
    elif peak_type == "late":
        peak_curve = curve[int(0.5 * len(curve)) :]
    elif peak_type == "overall":
        peak_curve = curve
    else:
        raise ValueError(f"Unsupported peak_type: {peak_type}")

    peak = get_point_metric(output_type, "peak", pd.Series(peak_curve))[0]

    rep_key = f"{trial_name}_rep{roi_idx + 1}" if "squat" in activity.lower() else trial_name

    peaks_dict.setdefault(subj, {})
    peaks_dict[subj].setdefault(data_id, {})
    peaks_dict[subj][data_id][rep_key] = peak


def parse_args():
    parser = argparse.ArgumentParser(description="Generate OpenCap results figure for publication")
    parser.add_argument("--model-wandb-id", type=str, required=True, help="Model directory name.")
    parser.add_argument("--model-sampling-rate", type=int, default=100)
    parser.add_argument("--processing-type", type=str, choices=["osim"], default="osim")
    parser.add_argument("--input-type", choices=["two-video", "mocap"], default="two-video")

    parser.add_argument("--save-peaks-dict", action="store_true")
    parser.add_argument("--ylim", type=float, default=None, nargs=2, help="Order: top, bottom")
    parser.add_argument("--add-legend", action="store_true")
    parser.add_argument("--font-size", type=int, default=16)
    parser.add_argument("--basedir", type=str, required=True)
    parser.add_argument("--outdir", type=str, default=None, help="Output directory; defaults to outputs/ under --basedir.")
    parser.add_argument("--intermediates-dir", type=str, default=None, help="Directory for intermediate peak and curve files; defaults to intermediates/ under --basedir.")
    
    parser.add_argument("--activity", type=str)
    parser.add_argument("--output-type", type=str, default="grf")
    parser.add_argument("--foot", type=str, choices=["right", "left"], default="left")
    parser.add_argument("--outputs-ref-frame", choices=["root", "world"], default="world")
    parser.add_argument("--peak-type", choices=["early", "late", "overall"], default="early")

    return parser.parse_args()


# # # MAIN # # #

args = parse_args()

model_wandb_id = args.model_wandb_id
model_sampling_rate = args.model_sampling_rate
processing_type = args.processing_type
input_type = args.input_type

save_peaks_dict = args.save_peaks_dict
ylim = args.ylim
fontsize = args.font_size
add_legend = args.add_legend
basedir = args.basedir

activity = args.activity
output_type = args.output_type
foot = args.foot
outputs_ref_frame = args.outputs_ref_frame
peak_type = args.peak_type

assert model_sampling_rate == 100

colors = ["gray", "#0072B2", "#B23537"]


data_keys: Dict[str, Dict[str, Any]] = {
    "Mocap/Force Plates": {
        "time": "time",
        "grf_keys": [
            f"{foot[0].upper()}_ground_force_vx",
            f"{foot[0].upper()}_ground_force_vy",
            f"{foot[0].upper()}_ground_force_vz",
        ],
        "cop_keys": [
            f"{foot[0].upper()}_ground_force_px",
            f"{foot[0].upper()}_ground_force_py",
            f"{foot[0].upper()}_ground_force_pz",
        ],
    },
    "OpenCap": {
        "time": "time",
        "grf_keys": [
            f"ground_force_{foot[0]}_vx",
            f"ground_force_{foot[0]}_vy",
            f"ground_force_{foot[0]}_vz",
        ],
        "cop_keys": [
            f"ground_force_{foot[0]}_px",
            f"ground_force_{foot[0]}_py",
            f"ground_force_{foot[0]}_pz",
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

outdir = args.outdir or os.path.join(basedir, "outputs", model_wandb_id, input_type)
os.makedirs(outdir, exist_ok=True)
intermediates_dir = args.intermediates_dir or os.path.join(
    basedir, "intermediates", model_wandb_id, input_type)

ylabel = get_output_ylabel(output_type)
data_ids = list(data_keys.keys())

stance_data_dict: Dict[str, List[ndarray]] = {
    "Mocap/Force Plates": [],
    "OpenCap": [],
    "DynamicsNet": [],
}

# Keep vector GRF/CoP curves only for ROI L2 error calculation.
stance_vector_data_dict = ({data_id: [] for data_id in data_ids}
                           if output_type in ["grf", "cop"] else None)

if save_peaks_dict:
    peaks_dict: Dict[str, Dict[str, Dict[str, float]]] = {}

curves_dict = {}
vector_curves_dict = {}

pred_root = get_opencap_pred_root(basedir, model_wandb_id)
subjs = [
    d for d in os.listdir(pred_root)
    if d.startswith("opencap") and not d.startswith(".")
]

for subj in subjs:
    reg_subj_id = subj.split("_", 1)[1]
    subj_mass = OPENCAP_SUBJECT_DEMO_INFO[subj]["mass"]
    subj_height = OPENCAP_SUBJECT_DEMO_INFO[subj]["height"]

    trial_dir = os.path.join(pred_root, subj, processing_type, input_type)

    trial_names = [
        d for d in os.listdir(trial_dir)
        if re.search(rf"{activity}[1-9]", d)
    ]
    if reg_subj_id in OPENCAP_SKIP_TRIALS:
        trials_to_skip = [trial_name for trial_name in OPENCAP_SKIP_TRIALS[reg_subj_id] if activity in trial_name]
        trial_names = [trial_name for trial_name in trial_names if trial_name not in trials_to_skip]
        print(f'Processing {subj}, {trial_names=} {f"Skipped {trials_to_skip}" if len(trials_to_skip) > 0 else ""}')
    else:
        print(f"Processing {subj}, {trial_names=}")

    for trial_name in trial_names:
        if processing_type == "osim":
            trial_id = trial_name
        else:
            raise ValueError(f"Unsupported processing_type: {processing_type}")

        true_data_raw, _ = load_and_resample_opencap_force_data(
            basedir=basedir,
            reg_subj_id=reg_subj_id,
            trial_id=trial_id,
            target_fs=model_sampling_rate)

        method_data = load_method_data(basedir=basedir,
                                        model_wandb_id=model_wandb_id,
                                        subj=subj,
                                        reg_subj_id=reg_subj_id,
                                        processing_type=processing_type,
                                        input_type=input_type,
                                        trial_name=trial_name,
                                        trial_id=trial_id,
                                        output_type=output_type,
                                        outputs_ref_frame=outputs_ref_frame)

        if method_data is None:
            print(f"Skipping {subj} {trial_name}: missing method data.")
            continue

        roi_times = get_opencap_roi_times(activity, true_data_raw, method_data.get("_roi_source"))

        for roi_idx, (start_time, end_time) in enumerate(roi_times):
            roi_curves = {}

            roi_vector_curves = {} if stance_vector_data_dict is not None else None

            for data_id in data_ids:
                curve_data = get_curve_for_method(
                    data_id=data_id,
                    method_data=method_data,
                    true_data=true_data_raw,
                    output_type=output_type,
                    roi_idx=roi_idx,
                    start_time=start_time,
                    end_time=end_time,
                    subj=subj,
                    trial_name=trial_name,
                    subj_mass=subj_mass,
                    subj_height=subj_height,
                    foot=foot,
                    outputs_ref_frame=outputs_ref_frame,
                    data_keys=data_keys,
                    basedir=basedir,
                    processing_type=processing_type,
                    reg_subj_id=reg_subj_id,
                    return_vector=(stance_vector_data_dict is not None),
                    input_type=input_type)

                if curve_data is None:
                    print(f"Skipping {subj} {trial_name} ROI {roi_idx + 1}: missing curve for {data_id}.")
                    roi_curves = None
                    break

                if stance_vector_data_dict is not None:
                    roi_vector_curves[data_id] = curve_data
                    curve = stance_curve_to_scalar_curve(curve_data, output_type, foot)
                else:
                    curve = curve_data

                roi_curves[data_id] = curve

            if roi_curves is None:
                continue
            
            rep_key = f"{trial_name}_rep{roi_idx + 1}" if "squat" in activity.lower() else trial_name
            for data_id, curve in roi_curves.items():
                stance_data_dict[data_id].append(curve)
                if stance_vector_data_dict is not None:
                    stance_vector_data_dict[data_id].append(roi_vector_curves[data_id])
                curves_dict.setdefault(subj, {}).setdefault(data_id, {})[rep_key] = curve
                if stance_vector_data_dict is not None:
                    vector_curves_dict.setdefault(subj, {}).setdefault(data_id, {})[rep_key] = roi_vector_curves[data_id]

                if save_peaks_dict:
                    save_peak(
                        peaks_dict=peaks_dict,
                        subj=subj,
                        data_id=data_id,
                        trial_name=trial_name,
                        roi_idx=roi_idx,
                        curve=curve,
                        peak_type=peak_type,
                        activity=activity,
                        output_type=output_type)

plot_aggregate_curves(
    curves_by_method=stance_data_dict,
    data_ids=data_ids,
    colors=colors,
    ylabel=None,
    outpath=os.path.join(outdir, f"opencap_{activity}_{processing_type}_aggregate_{output_type}_{foot}_{outputs_ref_frame}.png"),
    add_legend=add_legend,
    ylim=ylim,
    fontsize=fontsize,
    figsize=(4,3),
    no_labels=True
)

for data_id, color in zip(data_ids, colors):
    safe_data_id = data_id.lower().replace("/", "_").replace(" ", "_")

    plot_individual_curves_from_list(
        curves_by_method=stance_data_dict,
        data_id=data_id,
        color=color,
        ylabel=ylabel,
        outpath=os.path.join(
            outdir,
            f"opencap_{activity}_{processing_type}_individual_{output_type}_{foot}_{safe_data_id}_{outputs_ref_frame}.png",
        ),
        ylim=ylim,
        fontsize=fontsize)

if save_peaks_dict:
    os.makedirs(intermediates_dir, exist_ok=True)
    np.save(os.path.join(intermediates_dir, f"opencap_{activity}_{processing_type}_aggregate_{output_type}_{foot}_peaks_{peak_type}_{outputs_ref_frame}.npy"), peaks_dict)
    np.save(os.path.join(intermediates_dir, f"opencap_{activity}_{processing_type}_aggregate_{output_type}_{foot}_curves_{outputs_ref_frame}.npy"), curves_dict)
    if stance_vector_data_dict is not None:
        np.save(os.path.join(intermediates_dir, f"opencap_{activity}_{processing_type}_aggregate_{output_type}_{foot}_vector_curves_{outputs_ref_frame}.npy"), vector_curves_dict)

errors_table = calc_multi_method_errors_table(
    stance_data_dict=stance_data_dict,
    output_type=output_type,
    true_id="Mocap/Force Plates",
    pred_ids=["OpenCap", "DynamicsNet"],
    stance_vector_data_dict=stance_vector_data_dict,
    peak_type=peak_type)

errors_csv_df = format_curve_errors_for_csv(errors_table)
print(errors_csv_df)

errors_csv_df.to_csv(
    os.path.join(outdir, f"opencap_{activity}_{processing_type}_aggregate_"
        f"{output_type}_{foot}_{outputs_ref_frame}_peak_{peak_type}_errors.csv"), index=False)
