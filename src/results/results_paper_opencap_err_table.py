# Replicate OpenCap paper-style kinetic errors for natural and modified conditions:
# 1) OpenCap dynamic simulation using OpenCap video kinematics
# 2) DynamicsNet using OpenCap video kinematics
# 3) DynamicsNet using OpenCap validation mocap kinematics
#
# All methods are evaluated against the same laboratory reference:
# force plates for GRFs and Mocap + force-plate inverse dynamics for joint moments.
#
# Aggregation follows the OpenCap reproduction workflow:
# trial/ROI waveform MAE -> average trials within subject -> average subjects.
# For GRFs, left/right errors are then averaged within each direction.
# Parenthetical percentages are MAE / range(reference waveform) * 100.
# ROI boundaries are mapped to nearest samples and curves are interpolated to
# 101 points using their actual time vectors, as in OpenCap computeScalars.py.
#
# Adapts from the scripts in https://github.com/opencap-org/opencap-core/tree/main/ReproducePaperResults

import argparse
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.helpers import *
from results.helpers import *


METHODS = [
    "OpenCap simulation",
    "DynamicsNet (video IK)",
    "DynamicsNet (mocap IK)",
]

DN_INPUT_TYPES = {
    "DynamicsNet (video IK)": "two-video",
    "DynamicsNet (mocap IK)": "mocap",
}

OPENCAP_ERROR_ACTIVITIES = [
    "DJ", "DJAsym",
    "walking", "walkingTS",
    "squats", "squatsAsym",
    #"STS", "STSweakLegs",
]

ACTIVITY_DISPLAY = {
    "walking": "Walking",
    "walkingTS": "Walking trunk sway",
    "squats": "Squat",
    "squatsAsym": "Asymmetric squat",
    "STS": "Sit-to-stand",
    "STSweakLegs": "Sit-to-stand weak legs",
    "DJ": "Drop jump",
    "DJAsym": "Asymmetric drop jump",
}

# OpenCap Table 1 definitions.
TABLE1_GRF_AXES = {
    "vertical": "y",
    "anterior-posterior": "x",
    "medio-lateral": "z",
}

TABLE1_MOMENT_DOFS = [
    "hip_flexion_r", "hip_adduction_r", "hip_rotation_r",
    "hip_flexion_l", "hip_adduction_l", "hip_rotation_l",
    "knee_angle_r", "knee_angle_l",
    "ankle_angle_r", "ankle_angle_l",
    "subtalar_angle_r", "subtalar_angle_l",
    "lumbar_extension", "lumbar_bending", "lumbar_rotation",
]

GRF_DIRECTIONS = list(TABLE1_GRF_AXES.keys())


# # # DATA LOADING / CURVE EXTRACTION # # #

def load_opencap_sim_data(
    *,
    basedir: str,
    reg_subj_id: str,
    trial_name: str,
    trial_id: str,
    quantity: str,
) -> Optional[Any]:
    """Load OpenCap simulation GRF or joint-moment data; squats return one DataFrame per rep."""
    if quantity not in ["grf", "moments"]:
        raise ValueError(f"Unsupported quantity: {quantity}")

    filename = "forces_resultant.mot" if quantity == "grf" else "kinetics.mot"

    if "squat" in trial_name.lower():
        paths = get_squat_sim_rep_paths(
            basedir=basedir,
            reg_subj_id=reg_subj_id,
            trial_name=trial_name,
            filename=filename,
        )
        return [
            load_filtered_opencap_storage(path, trial_name)
            for path in paths
        ] if paths else None

    if quantity == "grf":
        path = os.path.join(
            basedir,
            "reference_data",
            "sim_grf_aggregated",
            reg_subj_id,
            "HRNet",
            "2-cameras",
            trial_id,
            filename,
        )
    else:
        path = os.path.join(
            basedir,
            "reference_data",
            "LabValidation_withVideos",
            reg_subj_id,
            "OpenSimData",
            "Video",
            "HRNet",
            "2-cameras",
            "Dynamics",
            trial_id,
            filename,
        )

    return (
        load_filtered_opencap_storage(path, trial_name)
        if os.path.isfile(path)
        else None
    )


def load_dn_grf(
    *,
    basedir: str,
    model_wandb_id: str,
    subj: str,
    processing_type: str,
    input_type: str,
    trial_name: str,
    outputs_ref_frame: str,
) -> Optional[pd.DataFrame]:
    pred_base = get_opencap_dn_pred_base(
        basedir=basedir,
        model_wandb_id=model_wandb_id,
        subj=subj,
        processing_type=processing_type,
        input_type=input_type,
        trial_name=trial_name,
    )
    path = os.path.join(pred_base, f"{trial_name}_pred_{outputs_ref_frame}.csv")
    return pd.read_csv(path) if os.path.isfile(path) else None



def calc_trial_error(
    reference_curve: np.ndarray,
    predicted_curve: np.ndarray,
) -> Tuple[float, float]:
    """OpenCap-style waveform MAE and MAE as a percentage of reference range."""
    if reference_curve.shape != predicted_curve.shape:
        raise ValueError(
            f"Curve shape mismatch: reference={reference_curve.shape}, prediction={predicted_curve.shape}"
        )

    mae = float(np.mean(np.abs(reference_curve - predicted_curve)))
    signal_range = float(np.ptp(reference_curve))
    mape_range = np.nan if np.isclose(signal_range, 0) else float(mae / signal_range * 100.0)
    return mae, mape_range


def make_error_row(
    *,
    subj: str,
    activity: str,
    trial_name: str,
    rep: int,
    quantity: str,
    signal: str,
    method: str,
    mae: float,
    mape_range: float,
    units: str,
    direction: Optional[str] = None,
    side: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "subject": subj,
        "activity": activity,
        "trial": trial_name,
        "rep": rep,
        "quantity": quantity,
        "signal": signal,
        "direction": direction,
        "side": side,
        "method": method,
        "mae": mae,
        "mape_range": mape_range,
        "units": units,
    }


# # # PER-TRIAL ERRORS # # #

def process_grf_trial(
    *,
    basedir: str,
    model_wandb_id: str,
    subj: str,
    reg_subj_id: str,
    processing_type: str,
    trial_name: str,
    trial_id: str,
    activity: str,
    outputs_ref_frame: str,
    model_sampling_rate: int,
    subj_mass: float,
) -> List[Dict[str, Any]]:
    true_force_raw, _ = load_and_resample_opencap_force_data(
        basedir=basedir,
        reg_subj_id=reg_subj_id,
        trial_id=trial_id,
        target_fs=model_sampling_rate,
    )

    opencap_sim = load_opencap_sim_data(
        basedir=basedir,
        reg_subj_id=reg_subj_id,
        trial_name=trial_name,
        trial_id=trial_id,
        quantity="grf",
    )
    if opencap_sim is None:
        return []

    dn_data = {
        method: load_dn_grf(
            basedir=basedir,
            model_wandb_id=model_wandb_id,
            subj=subj,
            processing_type=processing_type,
            input_type=input_type,
            trial_name=trial_name,
            outputs_ref_frame=outputs_ref_frame,
        )
        for method, input_type in DN_INPUT_TYPES.items()
    }
    if any(df is None for df in dn_data.values()):
        return []

    roi_times = get_opencap_roi_times(activity, true_force_raw, opencap_sim)
    ref_scale = 100.0 / (subj_mass * 9.81)  # N -> %BW

    rows = []
    for roi_idx, (start_time, end_time) in enumerate(roi_times):
        sim_df = opencap_sim[roi_idx] if isinstance(opencap_sim, list) else opencap_sim
        true_force = resample_opencap_reference_to_sim(true_force_raw, sim_df)
        rep = roi_idx + 1
        roi_rows = []

        for side in ["left", "right"]:
            side_short = side[0]

            for direction, axis in TABLE1_GRF_AXES.items():
                ref_curve = extract_opencap_roi_curve(
                    df=true_force,
                    value_col=f"{side_short.upper()}_ground_force_v{axis}",
                    start_time=start_time,
                    end_time=end_time,
                    time_col="time",
                    scale=ref_scale,
                )
                sim_curve = extract_opencap_roi_curve(
                    df=sim_df,
                    value_col=f"ground_force_{side_short}_v{axis}",
                    start_time=start_time,
                    end_time=end_time,
                    time_col="time",
                    scale=ref_scale,
                )

                pred_curves = {
                    "OpenCap simulation": sim_curve,
                    **{
                        method: extract_opencap_roi_curve(
                            df=dn_data[method],
                            value_col=f"grf_{axis}_{side} (BW)",
                            start_time=start_time,
                            end_time=end_time,
                            time_col="time (sec)",
                            scale=100.0,  # BW -> %BW
                        )
                        for method in DN_INPUT_TYPES
                    },
                }

                # Preserve matched cases across all three methods.
                if ref_curve is None or any(curve is None for curve in pred_curves.values()):
                    print(
                        f"Skipping GRF ROI {subj} {trial_name} rep {rep}: "
                        f"missing {side} {direction} curve for at least one method."
                    )
                    return []

                for method, pred_curve in pred_curves.items():
                    mae, mape_range = calc_trial_error(ref_curve, pred_curve)
                    roi_rows.append(make_error_row(
                        subj=subj,
                        activity=activity,
                        trial_name=trial_name,
                        rep=rep,
                        quantity="grf",
                        signal=f"{direction}_{side}",
                        direction=direction,
                        side=side,
                        method=method,
                        mae=mae,
                        mape_range=mape_range,
                        units="%BW",
                    ))

        rows.extend(roi_rows)

    return rows


def process_moment_trial(
    *,
    basedir: str,
    model_wandb_id: str,
    subj: str,
    reg_subj_id: str,
    processing_type: str,
    trial_name: str,
    trial_id: str,
    activity: str,
    model_sampling_rate: int,
    subj_mass: float,
    subj_height: float,
) -> List[Dict[str, Any]]:
    true_force_raw, _ = load_and_resample_opencap_force_data(
        basedir=basedir,
        reg_subj_id=reg_subj_id,
        trial_id=trial_id,
        target_fs=model_sampling_rate,
    )

    # The reference and OpenCap simulation path are independent of the DN input type.
    video_paths = get_opencap_id_paths(
        basedir=basedir,
        model_wandb_id=model_wandb_id,
        subj=subj,
        reg_subj_id=reg_subj_id,
        processing_type=processing_type,
        input_type="two-video",
        trial_name=trial_name,
        trial_id=trial_id,
    )
    mocap_paths = get_opencap_id_paths(
        basedir=basedir,
        model_wandb_id=model_wandb_id,
        subj=subj,
        reg_subj_id=reg_subj_id,
        processing_type=processing_type,
        input_type="mocap",
        trial_name=trial_name,
        trial_id=trial_id,
    )

    required_paths = {
        "Mocap/Force Plates": video_paths["Mocap/Force Plates"],
        "DynamicsNet (video IK)": video_paths["DynamicsNet"],
        "DynamicsNet (mocap IK)": mocap_paths["DynamicsNet"],
    }
    missing_paths = {
        name: path for name, path in required_paths.items()
        if not os.path.isfile(path)
    }
    if missing_paths:
        print(f"Missing matched ID data for {subj} {trial_name}:")
        for name, path in missing_paths.items():
            print(f"  {name}: {path}")
        return []

    reference = read_storage_df(video_paths["Mocap/Force Plates"])
    dn_data = {
        "DynamicsNet (video IK)": read_storage_df(video_paths["DynamicsNet"]),
        "DynamicsNet (mocap IK)": read_storage_df(mocap_paths["DynamicsNet"]),
    }

    opencap_sim = load_opencap_sim_data(
        basedir=basedir,
        reg_subj_id=reg_subj_id,
        trial_name=trial_name,
        trial_id=trial_id,
        quantity="moments",
    )
    if opencap_sim is None:
        return []

    roi_times = get_opencap_roi_times(activity, true_force_raw, opencap_sim)

    rows = []
    for roi_idx, (start_time, end_time) in enumerate(roi_times):
        sim_df = opencap_sim[roi_idx] if isinstance(opencap_sim, list) else opencap_sim
        reference_resampled = resample_opencap_reference_to_sim(reference, sim_df)
        rep = roi_idx + 1
        roi_rows = []

        for dof in TABLE1_MOMENT_DOFS:
            try:
                ref_curve = get_opencap_id_curve(
                    reference_resampled, dof, start_time, end_time, subj_mass, subj_height
                )
                pred_curves = {
                    "OpenCap simulation": get_opencap_id_curve(
                        sim_df, dof, start_time, end_time, subj_mass, subj_height
                    ),
                    **{
                        method: get_opencap_id_curve(
                            df, dof, start_time, end_time, subj_mass, subj_height
                        )
                        for method, df in dn_data.items()
                    },
                }
            except KeyError as exc:
                print(f"Skipping moment ROI {subj} {trial_name} rep {rep}: {exc}")
                return []

            if ref_curve is None or any(curve is None for curve in pred_curves.values()):
                print(
                    f"Skipping moment ROI {subj} {trial_name} rep {rep}: "
                    f"missing {dof} curve for at least one method."
                )
                return []

            for method, pred_curve in pred_curves.items():
                mae, mape_range = calc_trial_error(ref_curve, pred_curve)
                roi_rows.append(make_error_row(
                    subj=subj,
                    activity=activity,
                    trial_name=trial_name,
                    rep=rep,
                    quantity="joint_moment",
                    signal=dof,
                    method=method,
                    mae=mae,
                    mape_range=mape_range,
                    units="%BW*ht",
                ))

        rows.extend(roi_rows)

    return rows


# # # OPENCAP ERROR AGGREGATION # # #

def average_trials_within_subject(trial_errors: pd.DataFrame) -> pd.DataFrame:
    """OpenCap computeScalars step: average per-trial/ROI errors within each participant."""
    group_cols = [
        "subject", "activity", "quantity", "signal", "direction", "side", "method", "units"
    ]
    return (
        trial_errors
        .groupby(group_cols, dropna=False, as_index=False)
        .agg(
            mae=("mae", "mean"),
            mape_range=("mape_range", "mean"),
            num_trial_rois=("trial", "size"),
        )
    )


def average_subjects(subject_errors: pd.DataFrame) -> pd.DataFrame:
    """OpenCap makePaperPlots step: average participant-level errors across participants."""
    group_cols = [
        "activity", "quantity", "signal", "direction", "side", "method", "units"
    ]
    return (
        subject_errors
        .groupby(group_cols, dropna=False, as_index=False)
        .agg(
            mae=("mae", "mean"),
            mape_range=("mape_range", "mean"),
            num_subjects=("subject", "nunique"),
        )
    )


def make_grf_summary(signal_errors: pd.DataFrame) -> pd.DataFrame:
    """Average left/right GRF errors after trial and participant averaging, as OpenCap does."""
    grf = signal_errors.loc[signal_errors["quantity"] == "grf"]
    if grf.empty:
        return pd.DataFrame()

    return (
        grf
        .groupby(["activity", "direction", "method", "units"], as_index=False)
        .agg(
            mae=("mae", "mean"),
            mape_range=("mape_range", "mean"),
            num_subjects_min=("num_subjects", "min"),
            num_subjects_max=("num_subjects", "max"),
        )
    )


def make_moment_summary(signal_errors: pd.DataFrame) -> pd.DataFrame:
    """
    Table 1 joint-moment summary.

    Mean MAE:
        Mean across all 15 individual DOFs.

    Min/max range:
        First average homologous left/right DOF errors, while keeping
        lumbar DOFs individual, then take min/max across those 9 values.
        This matches the OpenCap reproduction code's limb averaging.
    """
    moments = signal_errors.loc[signal_errors["quantity"] == "joint_moment"]

    if moments.empty:
        return pd.DataFrame()

    bilateral_dofs = [
        "hip_flexion",
        "hip_adduction",
        "hip_rotation",
        "knee_angle",
        "ankle_angle",
        "subtalar_angle"]

    lumbar_dofs = [
        "lumbar_extension",
        "lumbar_bending",
        "lumbar_rotation"]

    rows = []

    for (activity, method, units), group in moments.groupby(
        ["activity", "method", "units"],
        sort=False):

        # Mean remains over all 15 individual DOFs.
        mean_mae = group["mae"].mean()

        # For the reported min/max range, average homologous L/R DOFs first.
        range_maes = []

        for dof in bilateral_dofs:
            vals = group.loc[
                group["signal"].isin([f"{dof}_r", f"{dof}_l"]),
                "mae",
            ].to_numpy()

            if len(vals) != 2:
                raise ValueError(
                    f"Expected both left and right {dof} for "
                    f"{activity}, {method}; found {len(vals)}."
                )

            range_maes.append(float(np.mean(vals)))

        # Lumbar DOFs are not bilateral.
        for dof in lumbar_dofs:
            vals = group.loc[group["signal"] == dof, "mae"].to_numpy()

            if len(vals) != 1:
                raise ValueError(
                    f"Expected one {dof} value for "
                    f"{activity}, {method}; found {len(vals)}."
                )

            range_maes.append(float(vals[0]))

        rows.append({
            "activity": activity,
            "method": method,
            "units": units,

            # 15-DOF mean:
            "mae": mean_mae,

            # Range across 6 L/R-averaged + 3 lumbar = 9 values:
            "mae_min": np.min(range_maes),
            "mae_max": np.max(range_maes),

            # Keep your current Table-1 percentage calculation unchanged.
            "mape_range": group["mape_range"].mean(),

            # Still report 15 underlying DOFs.
            "num_dofs": group["signal"].nunique(),

            "num_subjects_min": group["num_subjects"].min(),
            "num_subjects_max": group["num_subjects"].max(),
        })

    return pd.DataFrame(rows)


def add_mean_activity_rows(
    grf_summary: pd.DataFrame,
    moment_summary: pd.DataFrame,
    activities: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Add mean rows across all activities included in the analysis/table.

    A mean is only reported when every requested activity is present for
    that method/metric.
    """
    required_activities = set(activities)

    if not grf_summary.empty:
        mean_rows = []

        for (direction, method, units), group in grf_summary.groupby(
            ["direction", "method", "units"], sort=False
        ):
            included = group.loc[group["activity"].isin(activities)]

            if set(included["activity"]) != required_activities:
                continue

            mean_rows.append({
                "activity": "Mean",
                "direction": direction,
                "method": method,
                "units": units,
                "mae": included["mae"].mean(),
                "mape_range": included["mape_range"].mean(),
                "num_subjects_min": included["num_subjects_min"].min(),
                "num_subjects_max": included["num_subjects_max"].max(),
            })

        if mean_rows:
            grf_summary = pd.concat(
                [grf_summary, pd.DataFrame(mean_rows)[grf_summary.columns]],
                ignore_index=True,
            )

    if not moment_summary.empty:
        mean_rows = []

        for (method, units), group in moment_summary.groupby(
            ["method", "units"], sort=False
        ):
            included = group.loc[group["activity"].isin(activities)]

            if set(included["activity"]) != required_activities:
                continue

            mean_rows.append({
                "activity": "Mean",
                "method": method,
                "units": units,
                "mae": included["mae"].mean(),
                "mae_min": np.nan,
                "mae_max": np.nan,
                "mape_range": included["mape_range"].mean(),
                "num_dofs": included["num_dofs"].min(),
                "num_subjects_min": included["num_subjects_min"].min(),
                "num_subjects_max": included["num_subjects_max"].max(),
            })

        if mean_rows:
            moment_summary = pd.concat(
                [moment_summary, pd.DataFrame(mean_rows)[moment_summary.columns]],
                ignore_index=True,
            )

    return grf_summary, moment_summary


# # # OUTPUT TABLES # # #

def format_grf_value(row: pd.Series) -> str:
    return f"{row['mae']:.1f} ({row['mape_range']:.1f}%)"


def format_moment_value(row: pd.Series) -> str:
    if row["activity"] == "Mean":
        return f"{row['mae']:.2f} ({row['mape_range']:.0f}%)"
    return (
        f"{row['mae']:.2f} "
        f"({row['mae_min']:.2f}-{row['mae_max']:.2f}, {row['mape_range']:.0f}%)"
    )


def make_table1_style_wide(
    grf_summary: pd.DataFrame,
    moment_summary: pd.DataFrame,
    activities: List[str],
) -> pd.DataFrame:
    metric_names = {
        "vertical": "Vertical GRF [%BW]",
        "anterior-posterior": "Anterior-posterior GRF [%BW]",
        "medio-lateral": "Medio-lateral GRF [%BW]",
    }
    rows = []

    for activity in activities + ["Mean"]:
        display_activity = ACTIVITY_DISPLAY.get(activity, activity)

        for direction in GRF_DIRECTIONS:
            if grf_summary.empty:
                break
            row = {"activity": display_activity, "metric": metric_names[direction]}
            for method in METHODS:
                match = grf_summary.loc[
                    (grf_summary["activity"] == activity)
                    & (grf_summary["direction"] == direction)
                    & (grf_summary["method"] == method)
                ]
                row[method] = "" if match.empty else format_grf_value(match.iloc[0])
            rows.append(row)

        if not moment_summary.empty:
            row = {"activity": display_activity, "metric": "Joint moments [%BW*ht]"}
            for method in METHODS:
                match = moment_summary.loc[
                    (moment_summary["activity"] == activity)
                    & (moment_summary["method"] == method)
                ]
                row[method] = "" if match.empty else format_moment_value(match.iloc[0])
            rows.append(row)

    return pd.DataFrame(rows)


def make_numeric_table(
    grf_summary: pd.DataFrame,
    moment_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for _, r in grf_summary.iterrows():
        rows.append({
            "activity": r["activity"],
            "metric": r["direction"],
            "quantity": "grf",
            "method": r["method"],
            "mae": r["mae"],
            "mae_min": np.nan,
            "mae_max": np.nan,
            "mape_range": r["mape_range"],
            "units": r["units"],
            "num_subjects_min": r["num_subjects_min"],
            "num_subjects_max": r["num_subjects_max"],
        })

    for _, r in moment_summary.iterrows():
        rows.append({
            "activity": r["activity"],
            "metric": "all_15_dofs",
            "quantity": "joint_moment",
            "method": r["method"],
            "mae": r["mae"],
            "mae_min": r["mae_min"],
            "mae_max": r["mae_max"],
            "mape_range": r["mape_range"],
            "units": r["units"],
            "num_subjects_min": r["num_subjects_min"],
            "num_subjects_max": r["num_subjects_max"],
        })

    return pd.DataFrame(rows)


def save_outputs(
    *,
    outdir: str,
    trial_errors: pd.DataFrame,
    subject_errors: pd.DataFrame,
    signal_errors: pd.DataFrame,
    grf_summary: pd.DataFrame,
    moment_summary: pd.DataFrame,
    table1_style: pd.DataFrame,
) -> None:
    outputs = {
        "opencap_table1_trial_errors.csv": trial_errors,
        "opencap_table1_subject_errors.csv": subject_errors,
        "opencap_table1_signal_errors.csv": signal_errors,
        "opencap_table1_grf_summary.csv": grf_summary,
        "opencap_table1_moment_summary.csv": moment_summary,
        "opencap_table1_numeric.csv": make_numeric_table(grf_summary, moment_summary),
        "opencap_table1_style_errors.csv": table1_style,
    }

    for filename, df in outputs.items():
        df.to_csv(os.path.join(outdir, filename), index=False)


# # # MAIN # # #

def parse_args():
    parser = argparse.ArgumentParser(
        description="Replicate OpenCap paper-style GRF and joint-moment errors for three methods."
    )
    parser.add_argument("--model-wandb-id", type=str, required=True, help="Model directory name.")
    parser.add_argument("--model-sampling-rate", type=int, default=100)
    parser.add_argument("--processing-type", choices=["osim"], default="osim")
    parser.add_argument(
        "--activities",
        nargs="+",
        choices=OPENCAP_ERROR_ACTIVITIES,
        default=OPENCAP_ERROR_ACTIVITIES,
    )
    parser.add_argument(
        "--quantities",
        nargs="+",
        choices=["grf", "moments"],
        default=["grf", "moments"],
    )
    parser.add_argument(
        "--outputs-ref-frame",
        choices=["world", "root"],
        default="world",
        help="Use world to reproduce OpenCap Table 1 directional GRF errors.",
    )
    parser.add_argument(
        "--basedir",
        type=str,
        required=True,
        help="Dataset-specific OpenCap results directory.",
    )
    parser.add_argument("--outdir", type=str, default=None)
    return parser.parse_args()


def get_trial_names(video_trial_dir: str, activity: str, reg_subj_id: str) -> List[str]:
    trial_names = sorted(
        [
            d for d in os.listdir(video_trial_dir)
            if os.path.isdir(os.path.join(video_trial_dir, d))
            and re.search(rf"^{re.escape(activity)}[1-9]", d)
        ],
        key=natural_sort_key,
    )

    return [
        trial_name for trial_name in trial_names
        if trial_name not in OPENCAP_SKIP_TRIALS.get(reg_subj_id, set())
    ]


def main():
    args = parse_args()

    if args.model_sampling_rate != 100:
        raise ValueError("This OpenCap validation workflow currently expects 100-Hz evaluation data.")
    if "grf" in args.quantities and args.outputs_ref_frame != "world":
        print(
            "WARNING: OpenCap Table 1 directional GRFs are laboratory/world-frame quantities; "
            "root-frame DynamicsNet GRFs will not reproduce those rows."
        )

    outdir = args.outdir or os.path.join(
        args.basedir,
        "outputs",
        args.model_wandb_id,
        "table1_errors",
    )
    os.makedirs(outdir, exist_ok=True)

    pred_root = get_opencap_pred_root(args.basedir, args.model_wandb_id)
    subjs = sorted(
        [d for d in os.listdir(pred_root) if d.startswith("opencap") and not d.startswith(".")],
        key=natural_sort_key,
    )

    all_rows = []

    for subj in subjs:
        if subj not in OPENCAP_SUBJECT_DEMO_INFO:
            print(f"Skipping {subj}: missing OpenCap validation mass/height metadata.")
            continue

        reg_subj_id = subj.split("_", 1)[1]
        subj_mass = OPENCAP_SUBJECT_DEMO_INFO[subj]["mass"]
        subj_height = OPENCAP_SUBJECT_DEMO_INFO[subj]["height"]
        video_trial_dir = os.path.join(pred_root, subj, args.processing_type, "two-video")

        if not os.path.isdir(video_trial_dir):
            print(f"Skipping {subj}: missing {video_trial_dir}")
            continue

        for activity in args.activities:
            trial_names = get_trial_names(video_trial_dir, activity, reg_subj_id)
            print(f"Processing {subj}, {activity}: {trial_names}")

            for trial_name in trial_names:
                # OpenCap validation data in this workflow use the original trial name as trial_id.
                trial_id = trial_name

                if "grf" in args.quantities:
                    try:
                        rows = process_grf_trial(
                            basedir=args.basedir,
                            model_wandb_id=args.model_wandb_id,
                            subj=subj,
                            reg_subj_id=reg_subj_id,
                            processing_type=args.processing_type,
                            trial_name=trial_name,
                            trial_id=trial_id,
                            activity=activity,
                            outputs_ref_frame=args.outputs_ref_frame,
                            model_sampling_rate=args.model_sampling_rate,
                            subj_mass=subj_mass,
                        )
                        if not rows:
                            print(f"Skipping GRF {subj} {trial_name}: missing required matched data.")
                        all_rows.extend(rows)
                    except Exception as exc:
                        print(f"Skipping GRF {subj} {trial_name}: {exc}")

                if "moments" in args.quantities:
                    try:
                        rows = process_moment_trial(
                            basedir=args.basedir,
                            model_wandb_id=args.model_wandb_id,
                            subj=subj,
                            reg_subj_id=reg_subj_id,
                            processing_type=args.processing_type,
                            trial_name=trial_name,
                            trial_id=trial_id,
                            activity=activity,
                            model_sampling_rate=args.model_sampling_rate,
                            subj_mass=subj_mass,
                            subj_height=subj_height,
                        )
                        if not rows:
                            print(f"Skipping moments {subj} {trial_name}: missing required matched data.")
                        all_rows.extend(rows)
                    except Exception as exc:
                        print(f"Skipping moments {subj} {trial_name}: {exc}")

    trial_errors = pd.DataFrame(all_rows)
    if trial_errors.empty:
        raise RuntimeError("No valid OpenCap Table 1 error rows were generated.")

    subject_errors = average_trials_within_subject(trial_errors)
    signal_errors = average_subjects(subject_errors)
    grf_summary = make_grf_summary(signal_errors)
    moment_summary = make_moment_summary(signal_errors)
    grf_summary, moment_summary = add_mean_activity_rows(grf_summary, moment_summary, activities=args.activities)

    table1_style = make_table1_style_wide(
        grf_summary=grf_summary,
        moment_summary=moment_summary,
        activities=args.activities,
    )

    save_outputs(
        outdir=outdir,
        trial_errors=trial_errors,
        subject_errors=subject_errors,
        signal_errors=signal_errors,
        grf_summary=grf_summary,
        moment_summary=moment_summary,
        table1_style=table1_style,
    )

    print("\nOpenCap-style errors:\n")
    print(table1_style.to_string(index=False))
    print(f"\nSaved outputs to: {outdir}")


if __name__ == "__main__":
    main()
    