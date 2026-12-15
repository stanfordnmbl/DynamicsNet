import argparse
import torch
from torch.utils.data import DataLoader
from typing import Dict, List, Any
import os
from collections import defaultdict
import h5py
import numpy as np
from numpy import ndarray
from pathlib import Path
from time import perf_counter

from cli.abstract_command import AbstractCommand
from data.AddBiomechanicsDataset import AddBiomechanicsDataset, OutputDataKeys
from loss.BaseLossEvaluator import BaseLossEvaluator
from data.helpers import invert_transforms_batch, transform_points_batch


# # # HELPER FUNCTIONS # # #
def calc_err_3d(data1: ndarray, data2: ndarray, err_type: str):
    if data2 is None:
        assert data1.ndim == 3
        diff = data1
    else:
        assert data1.ndim == data2.ndim == 3
        diff = data1 - data2

    if err_type == "MAE":
        return np.nanmean(np.abs(diff), axis=(0, 1))
    elif err_type == "RMSE":
        return np.sqrt(np.nanmean(diff ** 2, axis=(0, 1)))
    else:
        raise ValueError(f"Invalid error type: {err_type}")
    

def calc_err_sd_3d(data1: ndarray, data2: ndarray, err_type: str):
    """SD across samples of their per-window MAE or RMSE."""
    diff = data1 if data2 is None else data1 - data2
    errors = np.abs(diff) if err_type == "MAE" else diff ** 2
    counts = np.sum(np.isfinite(errors), axis=1)
    per_window = np.divide(np.nansum(errors, axis=1), counts,
                           out=np.full(counts.shape, np.nan), where=counts > 0)
    if err_type == "RMSE":
        per_window = np.sqrt(per_window)
    return np.array([np.std(col[np.isfinite(col)]) if np.isfinite(col).any() else np.nan
                     for col in per_window.T])



def make_bootstrap(subject_ids, n_boot=2000):
    """Resample whole participants, retaining all of their valid frames."""
    subjects, subject_ix = np.unique(subject_ids, return_inverse=True)
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(subjects), np.ones(len(subjects)) / len(subjects), size=n_boot)
    return subject_ix, weights


def calc_err_ci_3d(data1, data2, err_type, subject_ix, weights):
    """95% percentile CI of the SAME pooled-frame MAE/RMSE (participant bootstrap)."""
    if weights.shape[1] < 2:
        return np.full((2, data1.shape[-1]), np.nan)
    diff = data1 if data2 is None else data1 - data2
    errors = np.abs(diff) if err_type == "MAE" else diff ** 2
    sums = np.zeros((weights.shape[1], errors.shape[-1]))
    counts = np.zeros_like(sums)
    np.add.at(sums, subject_ix, np.nansum(errors, axis=1))
    np.add.at(counts, subject_ix, np.sum(np.isfinite(errors), axis=1))
    numerator, denominator = weights @ sums, weights @ counts
    estimates = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    if err_type == "RMSE":
        estimates = np.sqrt(estimates)
    # At least two distinct participants must contribute valid observations
    # to each coordinate; otherwise its participant-bootstrap CI is undefined.
    ci = np.full((2, errors.shape[-1]), np.nan)
    valid = np.sum(counts > 0, axis=0) >= 2
    if np.any(valid):
        ci[:, valid] = np.nanpercentile(estimates[:, valid], [2.5, 97.5], axis=0)
    return ci


def format_ci(data1, data2, err_type, subject_ix, weights, digits, scale=1):
    lower, upper = calc_err_ci_3d(data1, data2, err_type, subject_ix, weights) * scale
    if len(lower) == 1:
        return f" (95% CI: [{lower[0]:.{digits}f}, {upper[0]:.{digits}f}])"
    return f" (95% CI: {np.round(lower, digits)} to {np.round(upper, digits)})"


def calc_f1_ci(pred, true, subject_ix, weights, threshold=0.5):
    """Bootstrap pooled F1 using subject-level TP/FP/FN totals."""
    if weights.shape[1] < 2:
        return np.array([np.nan, np.nan])
    p, t = pred > threshold, true.astype(bool)
    totals = [np.bincount(subject_ix, weights=v.sum(axis=(1, 2)), minlength=weights.shape[1])
              for v in (p & t, p & ~t, ~p & t)]
    tp, fp, fn = (weights @ values for values in totals)
    return np.percentile(np.divide(2 * tp, 2 * tp + fp + fn,
                                   out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) > 0), [2.5, 97.5])


def write_regression_errors(
    file,
    error_data: Dict[str, Dict[str, Any]],
    regression_output_keys: List[str],
    regression_output_units: Dict[str, Dict[str, Any]],
    outputs_ref_frame: str,
    cop_key: str,
    num_round_digs: int,
    yaw_only_root_frame: bool,
    subject_ix: ndarray,
    boot_weights: ndarray
):
    """Write pooled MAE/RMSE, window SD, and participant-bootstrap CIs."""
    combined_error_data = {}
    for key in regression_output_keys:
        pred = error_data[key]["pred"]
        true = error_data[key]["true"]

        if isinstance(pred, list):
            pred = np.concatenate(pred, axis=0)
            true = np.concatenate(true, axis=0)

        combined_error_data[key] = {"pred": pred, "true": true}

    file.write("\nErrors: pooled MAE/RMSE ± sample/window SD; 95% participant-bootstrap CI (2000 replicates).\n")
    file.write("Peak-GRF normalized confidence intervals use the observed dataset peak as a fixed denominator.\n")
    def ci(a, b, err_type, scale=1):
        if len(a) == 2 * len(subject_ix):
            ids = np.tile(subject_ix, 2)
        elif len(a) == len(subject_ix):
            ids = subject_ix
        else:
            raise ValueError("Array length does not match participant indices.")

        return format_ci(a, b, err_type, ids, boot_weights, num_round_digs, scale)

    for err_type in ["MAE", "RMSE"]:
        file.write("\n")
        for key in regression_output_keys:
            units = regression_output_units[key]["unit"]
            if key == cop_key:
                metric_frame = ("calcaneus/body" if outputs_ref_frame == "root" else "world")
            elif yaw_only_root_frame:
                metric_frame = "yaw-only pelvis"
            else:
                metric_frame = outputs_ref_frame
            file.write(f"{err_type} for {key} in {metric_frame} frame:\n")

            pred = combined_error_data[key]["pred"]
            true = combined_error_data[key]["true"]

            # Per-coordinate errors for each foot separately
            err_per_coord = calc_err_3d(pred, true, err_type)
            sd_per_coord = calc_err_sd_3d(pred, true, err_type)
            file.write(f"\t all coords: {np.round(err_per_coord, num_round_digs)} "
                       f"± {np.round(sd_per_coord, num_round_digs)} {units}{ci(pred, true, err_type)}\n")

            # Pool the raw right- and left-foot data before calculating aggregate metrics
            pred_both_feet = np.concatenate([pred[:, :, 0:3], pred[:, :, 3:6]], axis=0)
            true_both_feet = np.concatenate([true[:, :, 0:3], true[:, :, 3:6]], axis=0)

            normalized_mag_diff_both_feet = []
            for side_ix, side in enumerate(["right", "left"]):
                coord_slice = slice(3 * side_ix, 3 * side_ix + 3)
                pred_mag = np.linalg.norm(pred[:, :, coord_slice], axis=-1)[..., None]
                true_mag = np.linalg.norm(true[:, :, coord_slice], axis=-1)[..., None]
                
                # Magnitude-difference error
                err_mag_foot = calc_err_3d(pred_mag, true_mag, err_type).item()
                sd_mag_foot = calc_err_sd_3d(pred_mag, true_mag, err_type).item()
                file.write(f"\t magnitude for {side} foot: "
                    f"{err_mag_foot:.{num_round_digs}f} ± {sd_mag_foot:.{num_round_digs}f} {units}"
                    f"{ci(pred_mag, true_mag, err_type)}\n")
                
                # L2 error
                l2_error = np.linalg.norm(pred[:, :, coord_slice] - true[:, :, coord_slice], axis=-1)[..., None]
                l2_err_foot = calc_err_3d(l2_error, None, err_type).item()
                sd_l2_foot = calc_err_sd_3d(l2_error, None, err_type).item()
                file.write(f"\t L2 error for {side} foot: "
                    f"{l2_err_foot:.{num_round_digs}f} ± {sd_l2_foot:.{num_round_digs}f} {units}"
                    f"{ci(l2_error, None, err_type)}\n")
                
                # For GRF only, calc magnitude error relative to measured peak magnitude (over whole activity or all activities)
                if key == OutputDataKeys.GROUND_CONTACT_FORCES:
                    peak_true_mag = np.nanmax(true_mag)
                    normalized_mag_diff = ((pred_mag - true_mag) / peak_true_mag if peak_true_mag > 0 else np.full_like(true_mag, np.nan))
                    err_pct_peak = 100 * calc_err_3d(normalized_mag_diff, None, err_type).item()
                    normalized_mag_diff_both_feet.append(normalized_mag_diff)
                    sd_pct_peak = 100 * calc_err_sd_3d(normalized_mag_diff, None, err_type).item()
                    file.write(f"\t magnitude for {side} foot: "
                        f"{err_pct_peak:.{num_round_digs}f} ± {sd_pct_peak:.{num_round_digs}f} "
                        f"% peak true GRF magnitude ({np.round(peak_true_mag, num_round_digs)} %BW) "
                        f"{ci(normalized_mag_diff, None, err_type, 100)}\n")
                    
            # Pooled magnitude error over both feet
            pred_mag_both_feet = np.linalg.norm(pred_both_feet, axis=-1)[..., None]
            true_mag_both_feet = np.linalg.norm(true_both_feet, axis=-1)[..., None]
            avg_mag_error = calc_err_3d(pred_mag_both_feet, true_mag_both_feet, err_type).item()
            sd_mag_both = calc_err_sd_3d(pred_mag_both_feet, true_mag_both_feet, err_type).item()
            file.write(f"\t average magnitude over both feet: "
                f"{avg_mag_error:.{num_round_digs}f} ± {sd_mag_both:.{num_round_digs}f} {units}"
                f"{ci(pred_mag_both_feet, true_mag_both_feet, err_type)}\n")

            # Pooled L2 error over both feet
            l2_error_both_feet = np.linalg.norm(pred_both_feet - true_both_feet, axis=-1)[..., None]
            avg_l2_error = calc_err_3d(l2_error_both_feet, None, err_type).item()
            sd_l2_both = calc_err_sd_3d(l2_error_both_feet, None, err_type).item()
            file.write("\t average L2 error over both feet: "
                f"{avg_l2_error:.{num_round_digs}f} ± {sd_l2_both:.{num_round_digs}f} {units}"
                f"{ci(l2_error_both_feet, None, err_type)}\n")
            
            # Pooled error as perc peak force over both feet
            if key == OutputDataKeys.GROUND_CONTACT_FORCES:
                normalized_mag_diff_both_feet = np.concatenate(normalized_mag_diff_both_feet, axis=0)
                avg_err_pct_peak = 100 * calc_err_3d(normalized_mag_diff_both_feet, None, err_type).item()
                sd_pct_peak_both = 100 * calc_err_sd_3d(normalized_mag_diff_both_feet, None, err_type).item()
                file.write("\t average magnitude over both feet: "
                    f"{avg_err_pct_peak:.{num_round_digs}f} ± {sd_pct_peak_both:.{num_round_digs}f} "
                    f"% peak true GRF magnitude "
                    f"{ci(normalized_mag_diff_both_feet, None, err_type, 100)}\n")

            # Pooled coord errors over both feet
            avg_err_per_coord = calc_err_3d(pred_both_feet, true_both_feet, err_type)
            sd_err_per_coord = calc_err_sd_3d(pred_both_feet, true_both_feet, err_type)
            for coord_ix, avg_coord_error in enumerate(avg_err_per_coord):
                file.write(f"\t average for coord {coord_ix}: "
                    f"{avg_coord_error:.{num_round_digs}f} ± {sd_err_per_coord[coord_ix]:.{num_round_digs}f} {units}"
                    f"{ci(pred_both_feet[:, :, coord_ix:coord_ix+1], true_both_feet[:, :, coord_ix:coord_ix+1], err_type)}\n")


def compute_f1_score_numpy(output_array: np.ndarray, label_array: np.ndarray, threshold: float = 0.5) -> float:
    """
    Compute binary F1 score between predicted contact probabilities and labels using NumPy.
    
    Args:
        output_array (np.ndarray): Predicted contact probabilities, shape (B, T, 2).
        label_array (np.ndarray): Ground-truth contact labels, shape (B, T, 2).
        threshold (float): Classification threshold (default = 0.5).

    Returns:
        float: F1 score (0.0-1.0).
    """
    # --- Sanity checks ---
    if output_array.shape != label_array.shape:
        raise ValueError(f'Output and label arrays must have the same shape: {output_array.shape} vs {label_array.shape}')
    if output_array.ndim != 3:
        raise ValueError('Output and label arrays must be 3-dimensional: (batch, time, feet)')
    if output_array.size == 0:
        raise ValueError('Output and label arrays must not be empty')

    # --- Flatten and binarize ---
    outputs_flat = output_array.ravel()
    labels_flat = label_array.ravel()

    preds = (outputs_flat > threshold).astype(np.int32)
    labels = labels_flat.astype(np.int32)

    # --- Confusion matrix components ---
    TP = np.sum((labels == 1) & (preds == 1))
    FP = np.sum((labels == 0) & (preds == 1))
    FN = np.sum((labels == 1) & (preds == 0))

    # --- Precision, Recall, F1 ---
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    f1 = 2 * (precision * recall) / (precision + recall)

    return float(f1)


def rotate_vectors_batch(vectors, R_all):
    """
    Rotate vectors (GRF, GRM, etc.) in batch.
    vectors: (B, T, 2, 3)
    R_all: (B, T, 3, 3)
    Returns: rotated vectors of same shape
    """
    v_out = np.zeros_like(vectors)
    v_out[..., 0, :] = np.einsum('btij,btj->bti', R_all, vectors[..., 0, :])
    v_out[..., 1, :] = np.einsum('btij,btj->bti', R_all, vectors[..., 1, :])
    return v_out


def get_root_to_yaw_rotation(p_R_g: np.ndarray) -> np.ndarray:
    """
    Construct the rotation from the full pelvis/root frame to a yaw-only
    pelvis frame.

    Output coordinates:
        0 = horizontal pelvis-forward direction
        1 = world vertical
        2 = horizontal pelvis-mediolateral direction

    p_R_g: (B, T, 3, 3), world -> full pelvis/root
    """

    # Pelvis-forward axis expressed in world coordinates.
    forward = p_R_g[..., 0, :].copy()

    # Project pelvis forward onto the world ground plane.
    forward[..., 1] = 0.0
    forward /= np.maximum(np.linalg.norm(forward, axis=-1, keepdims=True), 1e-8)

    # Preserve world vertical.
    vertical = np.zeros_like(forward)
    vertical[..., 1] = 1.0

    # Complete a right-handed horizontal pelvis frame.
    lateral = np.cross(forward, vertical)

    # World -> yaw-only pelvis.
    yaw_R_g = np.stack((forward, vertical, lateral), axis=-2)

    # Full pelvis/root -> world -> yaw-only pelvis.
    return yaw_R_g @ np.swapaxes(p_R_g, -1, -2)


def select_output_frames(data: ndarray, num_output_frames: int) -> ndarray:
    """Match saved per-frame transforms to the model output time dimension."""
    if data.shape[1] == num_output_frames:
        return data
    if data.shape[1] > num_output_frames:
        return data[:, -num_output_frames:, ...]
    raise ValueError(
        f"Transform has only {data.shape[1]} frames, but "
        f"{num_output_frames} output frames are required."
    )


def transform_origin_moments_batch(
    moments: ndarray,
    forces: ndarray,
    T_all: ndarray,
) -> ndarray:
    """
    Transform independently predicted moments about the source-frame origin.

    moments: (B, T, 2, 3), about the source-frame origin
    forces:  (B, T, 2, 3), expressed in the source frame
    T_all:   (B, T, 4, 4), source-frame points -> target-frame points
    """
    R_all = T_all[..., :3, :3]
    t_all = T_all[..., :3, 3]

    forces_target = rotate_vectors_batch(forces, R_all)
    moments_rotated = rotate_vectors_batch(moments, R_all)

    return moments_rotated + np.cross(
        t_all[:, :, None, :],
        forces_target,
        axis=-1)


def to_np(x):
    """Torch/list/scalar -> NumPy."""
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def append_id_predictions(
    pred_store: Dict,
    dataset: AddBiomechanicsDataset,
    subject_indices,
    trial_names,
    window_starts,
    outputs: Dict[str, ndarray],
    cop_key: str,
    history_len: int,
):
    """
    Store only what is needed later to reconstruct predicted external loads
    for OpenSim ID: trial name, target frame index, force, CoP, and free torque.
    Assumes output_data_format == "last_frame".
    """
    subj_ix = to_np(subject_indices).astype(np.int32)
    trial_names = np.asarray(trial_names, dtype=str)
    frame_indices = to_np(window_starts).astype(np.int32) + history_len - 1

    pred_forces = to_np(outputs[OutputDataKeys.GROUND_CONTACT_FORCES]).astype(np.float32).squeeze(1)
    pred_cops = to_np(outputs[cop_key]).astype(np.float32).squeeze(1)
    pred_torques = to_np(outputs[OutputDataKeys.GROUND_CONTACT_TORQUES]).astype(np.float32).squeeze(1)

    for s in np.unique(subj_ix):
        mask = subj_ix == s
        subject_h5_name = Path(dataset.subject_paths[int(s)]).name
        d = pred_store[subject_h5_name]

        d["trial_names"].append(trial_names[mask])
        d["frame_indices"].append(frame_indices[mask])
        d[OutputDataKeys.GROUND_CONTACT_FORCES].append(pred_forces[mask])
        d[cop_key].append(pred_cops[mask])
        d[OutputDataKeys.GROUND_CONTACT_TORQUES].append(pred_torques[mask])


def write_id_prediction_h5s(
    pred_store: Dict,
    outdir: str,
    ref_frame: str,
    cop_frame: str,
    cop_key: str,
    output_data_format: str,
    history_len: int,
    stride: int,
):
    """
    Write one subject-level HDF5 file using the same filename as the
    corresponding precompute_features subject .h5:
        <subject>.h5
            attrs...
            <trial_name>/
                frame_indices
                ground_contact_forces
                ground_contact_cops OR ground_contact_cops_in_body_frame
                ground_contact_torques
    """
    os.makedirs(outdir, exist_ok=True)

    for subject_h5_name, d in pred_store.items():
        trial_names = np.concatenate(d["trial_names"], axis=0)
        frame_indices = np.concatenate(d["frame_indices"], axis=0)
        pred_forces = np.concatenate(d[OutputDataKeys.GROUND_CONTACT_FORCES], axis=0)
        pred_cops = np.concatenate(d[cop_key], axis=0)
        pred_torques = np.concatenate(d[OutputDataKeys.GROUND_CONTACT_TORQUES], axis=0)

        outpath = os.path.join(outdir, subject_h5_name)
        with h5py.File(outpath, "w") as f:
            f.attrs["subject_h5_name"] = subject_h5_name
            f.attrs["subject_name"] = Path(subject_h5_name).stem
            f.attrs["ref_frame"] = ref_frame
            f.attrs["cop_frame"] = cop_frame
            f.attrs["cop_key"] = cop_key
            f.attrs["output_data_format"] = output_data_format
            f.attrs["history_len"] = history_len
            f.attrs["stride"] = stride
            f.attrs["note"] = (
                "Predicted external loads for OpenSim ID. "
                "Forces are N/kg, CoPs are m, torques are Nm/kg. "
                "frame_indices are original trial frame indices."
            )

            for trial in np.unique(trial_names):
                mask = trial_names == trial
                order = np.argsort(frame_indices[mask])

                # Guard for duplicate frame predictions
                trial_frame_indices = frame_indices[mask][order]
                if len(np.unique(trial_frame_indices)) != len(trial_frame_indices):
                    raise ValueError(f"Duplicate frame indices found for {subject_h5_name}, {trial}.")

                g = f.create_group(str(trial))
                g.create_dataset("frame_indices", data=trial_frame_indices.astype(np.int32))
                g.create_dataset(OutputDataKeys.GROUND_CONTACT_FORCES, data=pred_forces[mask][order].astype(np.float32))
                g.create_dataset(cop_key, data=pred_cops[mask][order].astype(np.float32))
                g.create_dataset(OutputDataKeys.GROUND_CONTACT_TORQUES, data=pred_torques[mask][order].astype(np.float32))

        print(f"Wrote prediction file for OpenSim ID: {outpath}")



class AnalyzeCommand(AbstractCommand):
    def __init__(self):
        super().__init__()

    
    def register_subcommand(self, subparsers: argparse._SubParsersAction):
        subparser = subparsers.add_parser('analyze', help='Evaluate the performance of a model on dataset.')

        subparser.add_argument('--dataset-home', type=str, default='../data', 
                               help='The path to the AddBiomechanics dataset.')
        subparser.add_argument('--feats-dataset-home', type=str, default=None,
                               help='The path to the AddBiomechanics dataset, .h5 files containing pre-computed features. This should have the same sub-structure as dataset_home.')
        subparser.add_argument('--model-type', type=str, default='feedforward-reg-and-class', choices=['analytical', 'feedforward-reg-and-class', 'feedforward-reg-and-class-autoreg', 'groundlink', 'transformer', 'lstm', 'spl', 'basic-spl', 'zmp-spl', 'tcn', 'gnn'], help='The model to train.')
        subparser.add_argument('--output-data-format', type=str, default='all_frames', choices=['all_frames', 'last_frame'],
                               help='Output for all frames in a window or only the last frame.')
        subparser.add_argument('--device', type=str, default='cpu', help='Where to run the code, either cpu or gpu.')
        subparser.add_argument('--checkpoint-dir', type=str, default='../checkpoints',
                               help='The path to a model checkpoint to load. Also, starts from the latest checkpoint in this directory.')
        subparser.add_argument('--geometry-folder', type=str, default=None,
                               help='Path to the Geometry folder with bone mesh data.')
        subparser.add_argument('--history-len', type=int, default=50,
                               help='The number of timesteps of context to show when constructing the inputs.')
        subparser.add_argument('--stride', type=int, default=1,
                               help='The number of timesteps of context to show when constructing the inputs.')
        subparser.add_argument('--hidden-dims', type=int, nargs='+', default=[512, 512],
                               help='Hidden dims across different layers.')
        subparser.add_argument('--std-output-size', type=int, default=128,
                               help='Standard output size for SPL model or input feature standardization size for GNN model.')
        subparser.add_argument('--batchnorm', action='store_true', help='Apply batchnorm?')
        subparser.add_argument('--layernorm', action='store_true', help='Apply layernorm?')
        subparser.add_argument('--activation', type=str, default='tanh', help='Which activation func?')
        subparser.add_argument('--batch-size', type=int, default=32,
                               help='The batch size to use when batch eval-ing the model.')
        subparser.add_argument('--short', action='store_true', 
                               help='Use very short datasets to test without loading a bunch of data.')
        subparser.add_argument('--data-loading-workers', type=int, default=0,
                               help='Number of separate processes to spawn to load data in parallel.')
        subparser.add_argument('--predict-grf-components', type=int, nargs='+', default=[i for i in range(6)],
                               help='Which grf components to train.')
        subparser.add_argument('--predict-cop-components', type=int, nargs='+', default=[i for i in range(6)],
                               help='Which cop components to train.')
        subparser.add_argument('--predict-moment-components', type=int, nargs='+', default=[i for i in range(6)],
                               help='Which moment components to train.')
        subparser.add_argument('--predict-wrench-components', type=int, nargs='+', default=[i for i in range(12)],
                               help='Which wrench components to train.')
        subparser.add_argument('--filter-cop', action='store_true',
                               help='Whether to filter the CoP model outputs during training.')
        subparser.add_argument('--not-constrain-cop', action='store_true',
                               help="Whether to remove constraining CoP predictions to a 'box' region.")
        subparser.add_argument('--cop-frame', type=str, default='ref_frame', choices=['body', 'ref_frame'],
                               help='Frame to predict CoPs in. If ref_frame, frame will be the same as --ref-frame param.')
        subparser.add_argument('--output-history-as-inputs', action='store_true',
                               help='Whether to use the context window of outputs as inputs.')
        subparser.add_argument('--output-history-noise', action='store_true',
                               help='Whether to add noise to the output history inputs.')
        subparser.add_argument('--com-physics-as-inputs', action='store_true',
                               help='Whether to use COM physics as inputs (i.e., CoM acceleration, etc.)')
        subparser.add_argument('--wbam-as-inputs', action='store_true',
                               help='Whether to use whole-body angular momentum (WBAM) as an input.')
        subparser.add_argument('--zmp-as-inputs', action='store_true',
                               help='Whether to use ZMP based features as inputs.')
        subparser.add_argument('--root-history-as-inputs', action='store_true',
                               help='Whether to use the root history (position and Euler angles) as input.')
        subparser.add_argument('--tau-as-outputs', action='store_true',
                               help='Whether to have joint torques (taus) as outputs.')
        subparser.add_argument('--not-predict-contact', action='store_true',
                               help="Whether to remove predicting contact classification (and use for GRF scaliing).")
        subparser.add_argument('--node-type', type=str,
                               default='mlp', choices=['mlp', 'lstm'],
                               help='For SPL model, the architecture of each node.')
        subparser.add_argument('--total-loads-node-type', type=str,
                               default='mlp', choices=['mlp', 'lstm', 'tcn'],
                               help='For SPL model, the architecture of the total loads nodes.')
        subparser.add_argument('--use-intermed-supervision', action='store_true', help='Whether to use intermediate supervision in SPL-based models.')
        subparser.add_argument('--gnn-add-lstm', action='store_true', help='Whether to add LSTM after GNN layers or not (if using GNN model).')
        subparser.add_argument('--autoreg-history-len', type=int, default=10, help='Number of frames for history inputs for autoreg model.')
        subparser.add_argument('--seed', type=int, default=42)

        subparser.add_argument('--data-splits', type=str, nargs='+', default=['test'], help='The dataset splits to evaluate on (train, dev, test).')
        subparser.add_argument('--cv-activities', type=str, nargs='+', default=['walking', 'running', 'squat', 'stairs', 'jump', 'lunge', 'standing', 'other'],
                               help='The activities to eval on in dev/test set.')
        subparser.add_argument('--wandb-run-name', type=str, help='The name of the run on wandb for tracking.')
        subparser.add_argument('--report-basedir', type=str, help='Base directory for saving results to. Will append the wandb-run-name.')

        subparser.add_argument('--ref-frame', type=str, choices=['root', 'world'], default='world', help='What ref frame the features are in.')
        
        subparser.add_argument('--normalize-inputs', action='store_true',
                               help='Whether to normalize input data by mean and std stats or not.')
        subparser.add_argument('--normalize-outputs', action='store_true',
                               help='Whether to normalize output data by mean and std stats or not.')
        
        subparser.add_argument('--gnn-adaptive', action='store_true',
                               help='Whether to use adaptive param for AAGCN in GNN model or not (adaptive node connection weights).')
        
        subparser.add_argument('--ik-dofs-to-remove', type=str, nargs='+', default=["pelvis_"], help='Base string names of DoFs to remove from IK features.')
        subparser.add_argument('--ik-types-to-use', type=str, nargs='+', default=["pos"], help='The joint kinematics inputs to use, choices are pos, vel, acc.')
        subparser.add_argument('--mask-zmp-feats', action='store_true', help='Whether to mask ZMP input features by thresholding Fzmp.')

        subparser.add_argument('--num-round-digs', type=int, default=2, help='The number of decimal points to round results to.')
        subparser.add_argument('--outputs-ref-frame', type=str, choices=['root', 'world'], default='root', help='Which ref frame to express the output results in (for output metrics that have a ref frame).')
        subparser.add_argument('--dataset-window-method', type=str, default='exclude_first_last', choices=['exclude_first_two_last', 'exclude_first_last', 'exclude_last', 'exclude_none'], help="When constructing dataset windows, whether to exclude the first/last frame of a trial (due to GRF = 0 issue in AddB Dataset for training, but not needed if using other data)")
        subparser.add_argument('--window-last-frame', action='store_true', help='Whether to only check if the last frame of a given window has valid GRF or not (when making windows in dataloader).')

        subparser.add_argument('--save-predictions', action='store_true',
                               help='Save per-subject .h5 files with predicted external loads for later OpenSim ID.')
        subparser.add_argument('--prediction-outdir', type=str, default=None,
                               help='Directory to save prediction .h5 files. Defaults to report_basedir/wandb_run_name/predictions/data_split. Files use the same basename as the source feature .h5 files.')
        
        subparser.add_argument('--yaw-only-root-frame', action='store_true',
                               help='Report GRF, vert torque, origin moment components in a yaw-only root (pelvis) ref frame with world vertical preserved.')

    
    def _evaluate_split(self, data_split: str, geometry: str, args: argparse.Namespace):
        dataset_home = args.dataset_home
        feats_dataset_home = args.feats_dataset_home
        if feats_dataset_home is None:
            feats_dataset_home = dataset_home
        model_type: str = args.model_type
        checkpoint_dir: str = args.checkpoint_dir
        if len(checkpoint_dir) > 0:
            checkpoint_dir: str = os.path.join(os.path.abspath(checkpoint_dir), model_type) 
        history_len: int = args.history_len
        hidden_dims: List[int] = args.hidden_dims
        std_output_size: int = args.std_output_size
        device: str = args.device
        if device == 'gpu':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using {device} for analyzing...")
        short: bool = args.short
        data_loading_workers: int = args.data_loading_workers
        batch_size: int = args.batch_size
        stride: int = args.stride
        batchnorm: bool = args.batchnorm
        layernorm: bool = args.layernorm
        root_history_len: int = 5
        activation: str = args.activation
        output_data_format: str = args.output_data_format
        filter_cop: bool = args.filter_cop
        constrain_cop: bool = not(args.not_constrain_cop)
        cop_frame: str = args.cop_frame
        output_history_as_inputs: bool = args.output_history_as_inputs
        output_history_noise: bool = args.output_history_noise
        com_physics_as_inputs: bool = args.com_physics_as_inputs
        wbam_as_inputs: bool = args.wbam_as_inputs
        zmp_as_inputs: bool = args.zmp_as_inputs
        root_history_as_inputs: bool = args.root_history_as_inputs
        tau_as_outputs: bool = args.tau_as_outputs
        predict_contact: bool = not(args.not_predict_contact)
        node_type: str = args.node_type
        total_loads_node_type: str = args.total_loads_node_type
        use_intermed_supervision: bool = args.use_intermed_supervision
        gnn_add_lstm: bool = args.gnn_add_lstm
        autoreg_history_len: int = args.autoreg_history_len
        seed: int = args.seed
        cv_activities: List[str] = args.cv_activities
        wandb_run_name: str = args.wandb_run_name
        report_basedir: str = args.report_basedir
        ref_frame: str = args.ref_frame
        normalize_inputs: bool = args.normalize_inputs
        normalize_outputs: bool = args.normalize_outputs
        gnn_adaptive: bool = args.gnn_adaptive
        ik_dofs_to_remove: List[str] = args.ik_dofs_to_remove
        ik_types_to_use: List[str] = args.ik_types_to_use
        mask_zmp_feats: bool = args.mask_zmp_feats
        
        num_round_digs: int = args.num_round_digs
        outputs_ref_frame: str = args.outputs_ref_frame
        dataset_window_method: str = args.dataset_window_method
        window_last_frame: bool = args.window_last_frame

        save_predictions: bool = args.save_predictions
        split_report_dir = os.path.join(report_basedir, wandb_run_name, data_split)
        os.makedirs(split_report_dir, exist_ok=True)
        if args.prediction_outdir is None:
            prediction_outdir = os.path.join(split_report_dir, "predictions")
        else:
            prediction_outdir = os.path.join(args.prediction_outdir, data_split)
        if save_predictions:
            assert output_data_format == "last_frame", "OpenSim ID prediction saving assumes --output-data-format last_frame."

        yaw_only_root_frame: bool = args.yaw_only_root_frame

        # Ref frame checks (support other option combos later)
        if ref_frame == "root":
            assert cop_frame == "body"
        elif ref_frame == "world":
            assert cop_frame == "ref_frame"

        if yaw_only_root_frame: assert outputs_ref_frame == "root"
        
        # Final settings for DynamicsNet initial publication; could be implemented later
        assert normalize_inputs == False
        assert normalize_outputs == False

        # For output results
        metrics_frame_name = ("yaw_root" if yaw_only_root_frame else outputs_ref_frame)

        # Create an instance of the model
        model = self.get_model(23,  # NOTE: hard-coded for AddB dataset model
                               12,
                               model_type,
                               history_len=history_len,
                               hidden_dims=hidden_dims,
                               std_output_size=std_output_size,
                               activation=activation,
                               stride=stride,
                               batchnorm=batchnorm,
                               layernorm=layernorm,
                               dropout_prob=0.0,
                               root_history_len=root_history_len,
                               output_data_format=output_data_format,
                               device=device,
                               filter_cop=filter_cop,
                               constrain_cop=constrain_cop,
                               cop_frame=cop_frame,
                               output_history_as_inputs=output_history_as_inputs,
                               com_physics_as_inputs=com_physics_as_inputs,
                               wbam_as_inputs=wbam_as_inputs,
                               zmp_as_inputs=zmp_as_inputs,
                               root_history_as_inputs=root_history_as_inputs,
                               tau_as_outputs=tau_as_outputs,
                               predict_contact=predict_contact,
                               node_type=node_type,
                               total_loads_node_type=total_loads_node_type,
                               use_intermed_supervision=use_intermed_supervision,
                               autoreg_history_len=autoreg_history_len,
                               seed=seed,
                               gnn_adaptive=gnn_adaptive,
                               ik_dofs_to_remove=ik_dofs_to_remove,
                               ik_types_to_use=ik_types_to_use,
                               gnn_add_lstm=gnn_add_lstm)
        model.to(device)
        if model_type != 'analytical':
            self.load_latest_checkpoint(model, device, checkpoint_dir=checkpoint_dir)

        # Keep track of regression errors over all activities
        total_num_samples_over_all_activities = 0
        all_activities_error_data = defaultdict(lambda: {"pred": [], "true": []})
        # Init storage for contact classification
        all_activities_contact_pred: List[ndarray] = []
        all_activities_contact_true: List[ndarray] = []
        all_activities_subject_ids = []
        pred_store: Dict[str, Dict[str, List[ndarray]]] = defaultdict(lambda: defaultdict(list))

        # Inference timing (model forward pass only)
        split_inference_time = 0.0
        split_num_batches = 0
        
        # Init name keys
        cop_key = OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME if cop_frame == "body" else OutputDataKeys.GROUND_CONTACT_COPS
        id_cop_key = OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME if outputs_ref_frame == "root" else OutputDataKeys.GROUND_CONTACT_COPS
        id_cop_frame = "body" if outputs_ref_frame == "root" else "ref_frame"

        for activity in cv_activities:
            print(f"Processing for activity type: {activity}...")
            # Create an instance of the dataset for the given split and activity type
            print(f'## Loading ' + data_split + ' dataset with skeletons:')

            # Load data for this activity
            dataset_path = os.path.abspath(os.path.join(dataset_home, data_split))
            feats_dataset_path = os.path.abspath(os.path.join(feats_dataset_home, data_split))
            dataset = AddBiomechanicsDataset(dataset_path,
                                            feats_dataset_path,
                                            window_size=history_len,
                                            geometry_folder=geometry,
                                            device=torch.device(device),
                                            testing_with_short_dataset=short,
                                            stride=stride,
                                            output_data_format=output_data_format,
                                            output_history_as_inputs=output_history_as_inputs,
                                            output_history_noise=output_history_noise,
                                            is_training=False,
                                            only_activity=activity,
                                            ref_frame=ref_frame,
                                            use_intermed_supervision=use_intermed_supervision,
                                            normalize_inputs=normalize_inputs, 
                                            normalize_outputs=normalize_outputs,
                                            mask_zmp_feats=mask_zmp_feats,
                                            dataset_window_method=dataset_window_method,
                                            window_last_frame=window_last_frame)
            
            num_samples = len(dataset)
            if num_samples == 0:  # no data for current activity
                print(f"Skipping {activity} because no data for this activity...")
                continue
        
            persistent_workers = True if data_loading_workers > 0 else False
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=data_loading_workers, persistent_workers=persistent_workers, pin_memory=(device == 'cuda'))
            num_batches = len(dataloader)
            activity_inference_time = 0.0

            # Init storage of predictions and labels to calculate dataset wide errors
            error_data: Dict[str, ndarray] = {}
            regression_output_keys = [cop_key,
                                      OutputDataKeys.GROUND_CONTACT_FORCES,
                                      OutputDataKeys.GROUND_CONTACT_TORQUES,
                                      OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT]
            regression_output_units: Dict[str, Dict[str, Any]] = {}
            for k in regression_output_keys:
                regression_output_units[k] = {}
                if k == cop_key: scale_factor, unit = 100, "cm"
                elif k == OutputDataKeys.GROUND_CONTACT_FORCES: scale_factor, unit = (100/9.81), "%BW"
                else: scale_factor, unit = 1, "Nm/kg"
                regression_output_units[k]["scale_factor"] = scale_factor
                regression_output_units[k]["unit"] = unit
            
            num_output_frames = history_len if output_data_format == "all_frames" else 1
            for key in regression_output_keys:
                error_data[key] = {}
                for measure_type in ["true", "pred"]:
                    error_data[key][measure_type] = np.zeros((num_samples, num_output_frames, 6), dtype=np.float32)  # for two contact bodies (feet) only
            
            # Init storage for (per activity) contact F1 score
            pred_contact = np.zeros((num_samples, num_output_frames, 2), dtype=np.float32)
            true_contact = np.zeros((num_samples, num_output_frames, 2), dtype=np.float32)
            subject_ids = np.empty(num_samples, dtype=object)
           
            curr_start_ix = 0
            with torch.no_grad():
                model.eval()  # Turn dropout off, etc.
                for i, batch in enumerate(dataloader):
                
                    inputs: Dict[str, torch.Tensor]
                    labels: Dict[str, torch.Tensor]
                    batch_subject_indices: List[int]
                    (   inputs,
                        labels,
                        batch_subject_indices,
                        batch_trial_names,
                        _,
                        batch_window_starts,
                        _,
                        _,
                        _,
                        _,
                    ) = batch
                    if device != 'cpu':
                        inputs = {key: tensor.to(device, non_blocking=True) for key, tensor in inputs.items()}
                        labels = {key: tensor.to(device, non_blocking=True) for key, tensor in labels.items()}

                    curr_batch_size = len(batch_subject_indices)
                    subject_ids[curr_start_ix:curr_start_ix+curr_batch_size] = [
                        Path(dataset.subject_paths[int(i)]).stem.rsplit("_split", 1)[0]
                        for i in to_np(batch_subject_indices)]

                    # Time model forward pass only. Inputs are already on the GPU, and
                    # CUDA synchronization makes the wall-clock measurement accurate.
                    if device == 'cuda':
                        torch.cuda.synchronize()
                    inference_start = perf_counter()
                    if model_type == 'feedforward-reg-and-class-autoreg':
                        outputs = model(inputs, labels, use_labels_prob=0.0)
                    else:
                        outputs = model(inputs)
                    if device == 'cuda':
                        torch.cuda.synchronize()
                    batch_inference_time = perf_counter() - inference_start
                    activity_inference_time += batch_inference_time
                    split_inference_time += batch_inference_time
                    split_num_batches += 1

                    # contact masking for GRF, GRM, vert torque and CoPs
                    if OutputDataKeys.CONTACT in outputs:
                        full_predicted_contact_mask = BaseLossEvaluator.make_full_contact_mask(outputs[OutputDataKeys.CONTACT])
                        outputs[OutputDataKeys.GROUND_CONTACT_FORCES] = outputs[OutputDataKeys.GROUND_CONTACT_FORCES] * full_predicted_contact_mask
                        outputs[OutputDataKeys.GROUND_CONTACT_TORQUES] = outputs[OutputDataKeys.GROUND_CONTACT_TORQUES] * full_predicted_contact_mask
                        outputs[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT] = outputs[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT] * full_predicted_contact_mask
                        outputs[cop_key] = outputs[cop_key] * full_predicted_contact_mask                        

                    # only calc CoP errors during stance
                    cop_mask_tensor = BaseLossEvaluator.get_mask_by_threes(labels[OutputDataKeys.GROUND_CONTACT_FORCES], threshold = 0.01) > 0

                    # Convert tensors to NumPy once per batch
                    outputs: Dict[str, ndarray] = {key: tensor.detach().cpu().numpy() for key, tensor in outputs.items()}
                    labels: Dict[str, ndarray] = {key: tensor.detach().cpu().numpy() for key, tensor in labels.items()}
                    cop_mask = cop_mask_tensor.detach().cpu().numpy()

                    # Aggregate contact classification preds and labels
                    if OutputDataKeys.CONTACT in outputs:
                        pred_contact[curr_start_ix:curr_start_ix+curr_batch_size, :, :] = outputs[OutputDataKeys.CONTACT]
                        true_contact[curr_start_ix:curr_start_ix+curr_batch_size, :, :] = labels[OutputDataKeys.CONTACT]
                    
                    # # Aggregate preds and labels difference # #
                    # ---------------------------------------------------------
                    # Transform regression outputs and labels if frame mismatch
                    # ---------------------------------------------------------
                    if outputs_ref_frame != ref_frame:
                        # --- Extract transforms for all batch elements ---
                        p_R_g_all = select_output_frames(labels["p_R_g_all"], num_output_frames)
                        p_T_g_all = select_output_frames(labels["p_T_g_all"], num_output_frames)
                        calcn_r_T_g_all = select_output_frames(labels["calcn_r_T_g_all"], num_output_frames)
                        calcn_l_T_g_all = select_output_frames(labels["calcn_l_T_g_all"], num_output_frames)

                        # --- Pick correct direction ---
                        if ref_frame == "root" and outputs_ref_frame == "world":
                            # root → world (invert)
                            R_all = np.transpose(p_R_g_all, (0, 1, 3, 2))  # (B,T,3,3)
                            T_all = invert_transforms_batch(p_T_g_all)
                            T_r_all = invert_transforms_batch(calcn_r_T_g_all)
                            T_l_all = invert_transforms_batch(calcn_l_T_g_all)
                        elif ref_frame == "world" and outputs_ref_frame == "root":
                            R_all = p_R_g_all
                            T_all = p_T_g_all
                            T_r_all, T_l_all = calcn_r_T_g_all, calcn_l_T_g_all
                        else:
                            raise ValueError(f"Unexpected frame conversion: {ref_frame} → {outputs_ref_frame}")

                        # --- Transform CoPs (positions) ---
                        cop_pred = outputs[cop_key].reshape(curr_batch_size, num_output_frames, 2, 3)
                        cop_true = labels[cop_key].reshape(curr_batch_size, num_output_frames, 2, 3)
                        cop_pred_t = np.zeros_like(cop_pred)
                        cop_true_t = np.zeros_like(cop_true)
                        for foot_ix, T_foot_all in enumerate([T_r_all, T_l_all]):  # 0: right, 1: left
                            cop_pred_t[..., foot_ix, :] = transform_points_batch(cop_pred[..., foot_ix, :], T_foot_all)
                            cop_true_t[..., foot_ix, :] = transform_points_batch(cop_true[..., foot_ix, :], T_foot_all)
                        error_data[cop_key]["pred"][curr_start_ix:curr_start_ix+curr_batch_size] = cop_pred_t.reshape(curr_batch_size, num_output_frames, 6) * regression_output_units[cop_key]["scale_factor"]
                        error_data[cop_key]["true"][curr_start_ix:curr_start_ix+curr_batch_size] = cop_true_t.reshape(curr_batch_size, num_output_frames, 6) * regression_output_units[cop_key]["scale_factor"]

                        # --- Transform GRFs, free vertical torques ---
                        for key in [OutputDataKeys.GROUND_CONTACT_FORCES,
                            OutputDataKeys.GROUND_CONTACT_TORQUES]:
                            pred = outputs[key].reshape(curr_batch_size, num_output_frames, 2, 3)
                            true = labels[key].reshape(curr_batch_size, num_output_frames, 2, 3)
                            pred_t = rotate_vectors_batch(pred, R_all)
                            true_t = rotate_vectors_batch(true, R_all)
                            error_data[key]["pred"][curr_start_ix:curr_start_ix+curr_batch_size] = pred_t.reshape(curr_batch_size, num_output_frames, 6) * regression_output_units[key]["scale_factor"]
                            error_data[key]["true"][curr_start_ix:curr_start_ix+curr_batch_size] = true_t.reshape(curr_batch_size, num_output_frames, 6) * regression_output_units[key]["scale_factor"]

                        # --- Transform origin moment ---
                        grm_pred = outputs[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT].reshape(curr_batch_size, num_output_frames, 2, 3)
                        grm_true = labels[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT].reshape(curr_batch_size, num_output_frames, 2, 3)
                        grf_pred = outputs[OutputDataKeys.GROUND_CONTACT_FORCES].reshape(curr_batch_size, num_output_frames, 2, 3)
                        grf_true = labels[OutputDataKeys.GROUND_CONTACT_FORCES].reshape(curr_batch_size, num_output_frames, 2, 3)
                        grm_pred_t = transform_origin_moments_batch(grm_pred, grf_pred, T_all)
                        grm_true_t = transform_origin_moments_batch(grm_true, grf_true, T_all)
                        error_data[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT]["pred"][curr_start_ix:curr_start_ix+curr_batch_size] = grm_pred_t.reshape(curr_batch_size, num_output_frames, 6) * regression_output_units[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT]["scale_factor"]
                        error_data[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT]["true"][curr_start_ix:curr_start_ix+curr_batch_size] = grm_true_t.reshape(curr_batch_size, num_output_frames, 6) * regression_output_units[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT]["scale_factor"]

                    else:
                        # --- No frame change: direct differencing as is ---
                        for key in regression_output_keys:
                            error_data[key]["pred"][curr_start_ix:curr_start_ix+curr_batch_size, ...] = outputs[key] * regression_output_units[key]["scale_factor"]
                            error_data[key]["true"][curr_start_ix:curr_start_ix+curr_batch_size, ...] = labels[key] * regression_output_units[key]["scale_factor"]
                    
                    
                    # Save transformed predictions in their original physical units,
                    # before applying the true-stance CoP metric mask
                    batch_slice = slice(curr_start_ix, curr_start_ix + curr_batch_size)
                    if save_predictions:
                        id_outputs = {
                            OutputDataKeys.GROUND_CONTACT_FORCES:
                                error_data[OutputDataKeys.GROUND_CONTACT_FORCES]["pred"][batch_slice]
                                / regression_output_units[OutputDataKeys.GROUND_CONTACT_FORCES]["scale_factor"],

                            id_cop_key:
                                error_data[cop_key]["pred"][batch_slice]
                                / regression_output_units[cop_key]["scale_factor"],

                            OutputDataKeys.GROUND_CONTACT_TORQUES:
                                error_data[OutputDataKeys.GROUND_CONTACT_TORQUES]["pred"][batch_slice]
                                / regression_output_units[OutputDataKeys.GROUND_CONTACT_TORQUES]["scale_factor"],
                        }

                        append_id_predictions(
                            pred_store=pred_store,
                            dataset=dataset,
                            subject_indices=batch_subject_indices,
                            trial_names=batch_trial_names,
                            window_starts=batch_window_starts,
                            outputs=id_outputs,
                            cop_key=id_cop_key,
                            history_len=history_len)
                        
                    if yaw_only_root_frame:
                        p_R_g = select_output_frames(labels["p_R_g_all"], num_output_frames)
                        root_to_yaw = get_root_to_yaw_rotation(p_R_g)

                        for key in [OutputDataKeys.GROUND_CONTACT_FORCES,
                            OutputDataKeys.GROUND_CONTACT_TORQUES,
                            OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT]:
                            for measure_type in ["pred", "true"]:
                                values = error_data[key][measure_type][batch_slice].reshape(curr_batch_size, num_output_frames, 2, 3)

                                error_data[key][measure_type][batch_slice] = (
                                    rotate_vectors_batch(values, root_to_yaw)
                                    .reshape(curr_batch_size, num_output_frames, 6))

                    # Mask CoP only for metric calculations
                    error_data[cop_key]["pred"][batch_slice] = np.where(cop_mask, error_data[cop_key]["pred"][batch_slice], np.nan)
                    error_data[cop_key]["true"][batch_slice] = np.where(cop_mask, error_data[cop_key]["true"][batch_slice], np.nan)
                    
                    # Batch loop indexing and checks
                    curr_start_ix += curr_batch_size
                    if (i + 1) % 100 == 0 or i == num_batches - 1:
                        print(f'  - Batch ' + str(i + 1) + '/' + str(num_batches))

                assert curr_start_ix == num_samples, (f"Stored {curr_start_ix} samples, but dataset contains {num_samples}.")

            activity_throughput = num_samples / activity_inference_time if activity_inference_time > 0 else np.nan
            activity_timing_path = os.path.join(split_report_dir, f"{activity}_inference_timing.txt")
            with open(activity_timing_path, "w") as f:
                f.write(f"Inference time: {activity_inference_time:.6f} s\n")
                f.write(f"Number of samples: {num_samples}\n")
                f.write(f"Number of batches: {num_batches}\n")
                f.write(f"Configured batch size: {batch_size}\n")
                f.write(f"Throughput: {activity_throughput:.2f} samples/s\n")
                f.write(f"Device: {device}\n")
            print(f"Inference timing for {activity}: {num_samples} samples in "
                  f"{activity_inference_time:.6f} s ({activity_throughput:.2f} samples/s)")

            # Bootstrap participants (not frames); reuse identical draws for every metric.
            subject_ix, boot_weights = make_bootstrap(subject_ids)
            all_activities_subject_ids.append(subject_ids)

            # Aggregating errors across all batches for each activity
            for key in regression_output_keys:
                all_activities_error_data[key]["pred"].append(error_data[key]["pred"])
                all_activities_error_data[key]["true"].append(error_data[key]["true"])
                
            # Calculate and write out errors:
            activity_results_filepath = os.path.join(split_report_dir, f"{activity}_{metrics_frame_name}.txt")
            os.makedirs(os.path.dirname(activity_results_filepath), exist_ok=True)
            with open(activity_results_filepath, 'w') as file:
                file.write('Final ' + data_split + ' ' + activity + ' results:\n')
                file.write(f"Sample size: {num_samples}\n")
                file.write(f"Unique participants: {boot_weights.shape[1]}\n")
                total_num_samples_over_all_activities += num_samples
                # Sample size for stance-only CoP
                right_cop_count = np.sum(np.all(~np.isnan(error_data[cop_key]["true"][:, :, 0:3]), axis=-1))
                left_cop_count = np.sum(np.all(~np.isnan(error_data[cop_key]["true"][:, :, 3:6]), axis=-1))
                file.write(f"Valid right-foot CoP frames: {right_cop_count}\n")
                file.write(f"Valid left-foot CoP frames: {left_cop_count}\n")
                

                # Contact F1 score:
                if predict_contact:
                    file.write("\n")
                    f1_score = compute_f1_score_numpy(pred_contact, true_contact)
                    f1_ci = calc_f1_ci(pred_contact, true_contact, subject_ix, boot_weights)
                    file.write(f"Contact classification F1 score: {np.round(f1_score, num_round_digs)} "
                               f"(95% CI: [{f1_ci[0]:.{num_round_digs}f}, {f1_ci[1]:.{num_round_digs}f}])\n")

                    # Keep track for error over all activities
                    all_activities_contact_pred.append(pred_contact)
                    all_activities_contact_true.append(true_contact)

                write_regression_errors(
                    file=file,
                    error_data=error_data,
                    regression_output_keys=regression_output_keys,
                    regression_output_units=regression_output_units,
                    outputs_ref_frame=outputs_ref_frame,
                    cop_key=cop_key,
                    num_round_digs=num_round_digs,
                    yaw_only_root_frame=yaw_only_root_frame,
                    subject_ix=subject_ix, boot_weights=boot_weights)
                    
        if total_num_samples_over_all_activities == 0:
            print(f"No samples found for split: {data_split}")
            return
        
        split_throughput = total_num_samples_over_all_activities / split_inference_time if split_inference_time > 0 else np.nan
        split_timing_path = os.path.join(split_report_dir, "inference_timing.txt")
        with open(split_timing_path, "w") as f:
            f.write(f"Inference time: {split_inference_time:.6f} s\n")
            f.write(f"Total number of samples: {total_num_samples_over_all_activities}\n")
            f.write(f"Total number of batches: {split_num_batches}\n")
            f.write(f"Configured batch size: {batch_size}\n")
            f.write(f"Throughput: {split_throughput:.2f} samples/s\n")
            f.write(f"Device: {device}\n")
        print(f"Total {data_split} inference timing: {total_num_samples_over_all_activities} samples in "
              f"{split_inference_time:.6f} s ({split_throughput:.2f} samples/s)")

        if save_predictions:
            write_id_prediction_h5s(
                pred_store=pred_store,
                outdir=prediction_outdir,
                ref_frame=outputs_ref_frame,
                cop_frame=id_cop_frame,
                cop_key=id_cop_key,
                output_data_format=output_data_format,
                history_len=history_len,
                stride=stride,
            )

        # Resample the SAME participants across all their activities.
        all_subject_ix, all_boot_weights = make_bootstrap(np.concatenate(all_activities_subject_ids))

        # Report errors over all activities
        all_activities_results_filepath = os.path.join(split_report_dir, f"all_activities_{metrics_frame_name}.txt")
        os.makedirs(os.path.dirname(all_activities_results_filepath), exist_ok=True)
        with open(all_activities_results_filepath, 'w') as file:
            file.write(f"Final {data_split} results over all activities:\n")
            file.write(f"Total sample size: {total_num_samples_over_all_activities}\n")
            file.write(f"Unique participants: {all_boot_weights.shape[1]}\n")
            # Sample size for stance-only CoP
            all_cop_true = np.concatenate(all_activities_error_data[cop_key]["true"], axis=0)
            right_cop_count = np.sum(np.all(~np.isnan(all_cop_true[:, :, 0:3]), axis=-1))
            left_cop_count = np.sum(np.all(~np.isnan(all_cop_true[:, :, 3:6]), axis=-1))
            file.write(f"Valid right-foot CoP frames: {right_cop_count}\n")
            file.write(f"Valid left-foot CoP frames: {left_cop_count}\n")

            # Contact F1 score:
            if predict_contact:
                file.write("\n")
                all_activities_contact_pred = np.concatenate(all_activities_contact_pred, axis=0)  # over num samples axis
                all_activities_contact_true = np.concatenate(all_activities_contact_true, axis=0)
                all_f1 = compute_f1_score_numpy(all_activities_contact_pred, all_activities_contact_true)
                f1_ci = calc_f1_ci(all_activities_contact_pred, all_activities_contact_true, all_subject_ix, all_boot_weights)
                file.write(f"Contact classification F1 score: {all_f1:.{num_round_digs}f} "
                           f"(95% CI: [{f1_ci[0]:.{num_round_digs}f}, {f1_ci[1]:.{num_round_digs}f}])\n")
            
            write_regression_errors(
                file=file,
                error_data=all_activities_error_data,
                regression_output_keys=regression_output_keys,
                regression_output_units=regression_output_units,
                outputs_ref_frame=outputs_ref_frame,
                cop_key=cop_key,
                num_round_digs=num_round_digs,
                yaw_only_root_frame=yaw_only_root_frame,
                subject_ix=all_subject_ix, boot_weights=all_boot_weights)
              
                
    def run(self, args: argparse.Namespace):
        """
        Perform evaluation on a trained model for given dataset splits.
        """
        if 'command' in args and args.command != 'analyze':
            return False

        data_splits: List[str] = args.data_splits
        geometry = self.ensure_geometry(args.geometry_folder)

        # Evaluate for each data split
        for data_split in data_splits:
            self.save_args_to_file(args, os.path.join(args.report_basedir, args.wandb_run_name, data_split))
            self._evaluate_split(data_split, geometry, args)            

        return True
    