import os
import torch
import argparse
import numpy as np
from numpy import ndarray
from typing import List, Dict
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn
from time import perf_counter

from data.OpenSimDataset import OpenSimDataset
from data.AddBiomechanicsDataset import InputDataKeys, OutputDataKeys, SkeletonNames
from data.helpers import *
from misc_utils.helpers import COLORS, write_to_log
from cli.abstract_command import AbstractCommand
from results.eval_osim_runners import opencap_runner



# # # GENERAL HELPERS # # # 
def make_pred_plot(time: ndarray, pred: ndarray, side: str, true: ndarray, sim: ndarray, ylabel: str, outpath: str, figsize = (15,5)):
    pred_color = "r" if side == "right" else "b"
    plt.figure(figsize=figsize)
    plt.plot(time, pred, pred_color, label = f"pred {side} foot")
    if true is not None:
        plt.plot(time, true, 'k--', label=f"true {side} foot")
    if sim is not None:
        plt.plot(time, sim, 'g--', label=f"sim {side} foot")
    plt.legend()
    plt.ylabel(ylabel)
    plt.xlabel("time (sec)")
    plt.savefig(outpath)
    plt.close()


def _compute_window_importance(model: torch.nn.Module,
                               inputs: Dict[str, torch.Tensor],
                               target: str) -> Dict[str, np.ndarray]:
    """
    target in {'vgrf_right','vgrf_left'}.
    Returns per-key mean |∂target/∂inputs[key]| over (batch,time).
    Handles keys with no grad path by returning zeros.
    """
    assert target in ('vgrf_right','vgrf_left')
    model.eval()

    # Enable grads explicitly
    with torch.enable_grad():
        # Only float tensors can require grad
        X: Dict[str, torch.Tensor] = {}
        feat_dims: Dict[str, int] = {}
        for k, v in inputs.items():
            if torch.is_floating_point(v):
                xk = v.detach().clone().requires_grad_(True)
                X[k] = xk
                feat_dims[k] = xk.shape[-1]
            else:
                # keep a placeholder to emit zeros later
                feat_dims[k] = v.shape[-1] if v.ndim >= 2 else 1

        outs = model(X)[OutputDataKeys.GROUND_CONTACT_FORCES]  # (1,1,6): [Rx,Ry,Rz,Lx,Ly,Lz] when output_data_format == "last_frame"
        scalar = outs[..., 1].sum() if target == 'vgrf_right' else outs[..., 4].sum()

        model.zero_grad(set_to_none=True)
        scalar.backward()

        grads: Dict[str, np.ndarray] = {}
        missing_keys = []
        for k in feat_dims.keys():
            if k not in X:
                # non-float input: no gradients by definition
                grads[k] = np.zeros(feat_dims[k], dtype=np.float32)
                continue
            g = X[k].grad
            if g is None:
                # no grad path from this input to target this window
                grads[k] = np.zeros(feat_dims[k], dtype=np.float32)
                missing_keys.append(k)
            else:
                grads[k] = g.detach().abs().mean(dim=(0, 1)).cpu().numpy()  # over batch and time dims

        # if len(missing_keys) > 0:
        #     print(f"[feature-importance] No grad path for keys (treated as zeros): {', '.join(missing_keys)}")

        return grads
    

def _column_names_for_key(key: str, length: int) -> List[str]:
    if key in (InputDataKeys.POS, InputDataKeys.VEL, InputDataKeys.ACC):
        # match DOF ordering
        names = list(SkeletonNames.DOF_NAMES)
        return names[:length]
    if key == InputDataKeys.JOINT_CENTERS:
        # 3 * num_joints → joint_x, joint_y, joint_z
        cols = []
        for jn in SkeletonNames.JOINT_NAMES:
            cols += [f'{jn}_x', f'{jn}_y', f'{jn}_z']
        return cols[:length]
    # Otherwise just index with the original key prefix
    return [f'{key}_{i}' for i in range(length)]


def _topk_named(vec: np.ndarray, names: List[str], k: int) -> List[str]:
    k = min(k, len(vec))
    idx = np.argsort(-vec)[:k]
    return [f'{names[i]}: {vec[i]:.4g}' for i in idx]


def _append_imp(buf: Dict[str, Dict[str, List[np.ndarray]]],
                target: str,
                curr: Dict[str, np.ndarray]) -> Dict[str, Dict[str, List[np.ndarray]]]:
    if buf is None: buf = {}
    tgt = buf.setdefault(target, {})
    for k, v in curr.items():
        tgt.setdefault(k, []).append(v)
    return buf


def _finalize_and_plot_imp(report_dir: str, trial_name: str,
                           imp_over_time: Dict[str, Dict[str, List[np.ndarray]]],
                           do_plot: bool):
    outdir = os.path.join(report_dir, "feature_importance")
    os.makedirs(outdir, exist_ok=True)
    for target, perkey in imp_over_time.items():
        for key, vecs in perkey.items():
            arr = np.vstack(vecs)  # [num_windows, feat_dim]
            cols = _column_names_for_key(key, arr.shape[1])
            #df = pd.DataFrame(arr, columns=cols)  # rows = windows
            #df.to_csv(os.path.join(outdir, f"{trial_name}_imp_{target}_{key}.csv"), index_label="window")
            if do_plot:
                plt.figure(figsize=(12,5))
                plt.imshow(arr.T, aspect='auto', origin='lower')
                plt.yticks(np.arange(len(cols)), cols)
                plt.xlabel('Inference window (window num)')
                plt.ylabel('Features')
                plt.title(f'|∂{target}/∂input| over time — {key}')
                plt.colorbar(label='importance')
                plt.tight_layout()
                plt.savefig(os.path.join(outdir, f"{trial_name}_imp_{target}_{key}.png"))
                plt.close()


class EvalOpenSimCommand(AbstractCommand):
    def __init__(self):
        super().__init__()

    def register_subcommand(self, subparsers: argparse._SubParsersAction):
        subparser = subparsers.add_parser('eval-osim', help='Make prediction files for a given trial.')

        subparser.add_argument('--model-type', type=str, default='feedforward-reg-and-class', choices=['analytical', 'feedforward-reg-and-class', 'feedforward-reg-and-class-autoreg', 'groundlink', 'transformer', 'lstm', 'spl', 'basic-spl', 'zmp-spl', 'tcn', 'gnn'], help='The model to train.')
        subparser.add_argument('--output-data-format', type=str, default='all_frames', choices=['all_frames', 'last_frame'], 
                               help='Output for all frames in a window or only the last frame.')
        subparser.add_argument('--device', type=str, default='cpu', help='Where to run the code, either cpu or gpu.')
        subparser.add_argument('--checkpoint-dir', type=str, default='../checkpoints',
                               help='The path to a model checkpoint to load. Also, starts from the '
                                    'latest checkpoint in this directory.')
        subparser.add_argument('--history-len', type=int, default=50,
                               help='The number of timesteps of context to show when constructing the inputs.')
        subparser.add_argument('--autoreg-history-len', type=int, default=10, help='Number of frames for history inputs for autoreg model.')
        subparser.add_argument('--stride', type=int, default=1,
                               help='The number of timesteps of context to show when constructing the inputs.')
        subparser.add_argument('--hidden-dims', type=int, nargs='+', default=[512, 512],
                               help='Hidden dims across different layers.')
        subparser.add_argument('--std-output-size', type=int, default=128,
                               help='Standard output size for SPL model or input feature standardization size for GNN model.')
        subparser.add_argument('--batchnorm', action='store_true', help='Apply batchnorm?')
        subparser.add_argument('--layernorm', action='store_true', help='Apply layernorm?')
        subparser.add_argument('--activation', type=str, default='tanh', help='Which activation func?')
        subparser.add_argument('--short', action='store_true',
                               help='Use very short datasets to test without loading a bunch of data.')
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
                               help="Whether to remove predicting contact classification (and use for GRF scaling).")
        subparser.add_argument('--node-type', type=str,
                               default='mlp', choices=['mlp', 'lstm'],
                               help='For SPL model, the architecture of each node.')
        subparser.add_argument('--total-loads-node-type', type=str,
                               default='mlp', choices=['mlp', 'lstm', 'tcn'],
                               help='For SPL model, the architecture of the total loads nodes.')
        subparser.add_argument('--use-intermed-supervision', action='store_true', help='Whether to use intermediate supervision in SPL-based models.')
        subparser.add_argument('--gnn-add-lstm', action='store_true', help='Whether to add LSTM after GNN layers or not (if using GNN model).')
        subparser.add_argument('--seed', type=int, default=42)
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

        subparser.add_argument('--not-constrain-cop', action='store_true',
                               help="Whether to remove constraining CoP predictions to a 'box' region.")
        subparser.add_argument('--cop-frame', type=str, default='ref_frame', choices=['body', 'ref_frame'],
                               help='Frame to predict CoPs in. If ref_frame, frame will be the same as --ref-frame param.')
        subparser.add_argument('--adjust-treadmill', action='store_true',
                               help='Whether to adjust pelvis ant-post translation for treadmill data.')
        subparser.add_argument('--treadmill-speed', type=float, default=None, 
                               help='Signed forward treadmill speed in m/s.')
        subparser.add_argument('--adjust-pelvis-orientation', action='store_true',
                               help='Whether to adjust the median pelvis orientation of a trial to zero, such that all moving directions are aligned (based on Tan et al., 2025 method).')
        subparser.add_argument('--model-sampling-rate', type=int, default=100,
            help='Sampling rate of data (in Hz) that the model was trained with and thus should be evaluated with. Default is 100 Hz.')
        
        # Args specific to eval-osim:
        subparser.add_argument('--report-basedir', type=str, help='Base directory for saving results to. Will append the wandb-run-name.')
        subparser.add_argument('--plot-preds', action='store_true',
                               help='Whether to plot predictions or not.')
        subparser.add_argument('--plot-inputs', nargs='*', choices=['joint_kin', 'feqma', 'vecs', 'joint_centers', 'feet'], default=[],
                               help='Whether to plot input features or not.')
        subparser.add_argument('--outputs-ref-frame', choices=['root', 'world'], default='world', help='Which ref frame to express the outputs in, for plotting and error calculations.')
        subparser.add_argument('--remove-contact-mask', action='store_true', help='If model predicts contact, remove the contact mask to regression outputs.')
        
        subparser.add_argument('--vel-feats-cutoff', type=int, default=None,
                               help='Use this cutoff frequency (in Hz) for filtering vel used for acc-based input features.')
        subparser.add_argument('--acc-feats-cutoff', type=int, default=None,
                               help='Use this cutoff frequency (in Hz) for filtering acceleration and ZMP input features instead of default activity-specific cutoffs.')
        subparser.add_argument('--filter-preds-cutoff', type=int, default=None,
                               help='Use this filter cutoff to filter preds. If None, does no filtering.')
        subparser.add_argument('--id-cutoff', type=int, default=None,
                               help='Use this cutoff frequency (in Hz) for filtering coordinates in inverse dynamics.')
                               
        subparser.add_argument('--prepend', action='store_true',
                               help='Whether to prepend the trial data to produce predictions at the first frame of the trial.')
        subparser.add_argument('--num-frames', type=int, default=None,
                               help='If specified, how many frames to run inference on, plot, calc errors, etc.')
        subparser.add_argument('--assert-sampling-rate', type=int, default=None, help='If specified, assert that the data evaluating on is at this sampling rate.')
        subparser.add_argument('--not-resample', action='store_true', help="If added, the input data will not be resampled to the model's sampling rate. This flag is likely only added for testing or one-off cases.")
        subparser.add_argument('--resample-method', type=str, choices=['polyphase', 'linear'], default='linear', help='The resampling method to use, if --sample-rate is specified.')
        subparser.add_argument('--not-unwrap-angles', action='store_true', help="If resampling, joint angles will not be unwrapped / re-wrapped when resampling.")

        subparser.add_argument("--filter-method", type=str, choices=["scipy", "numpy"], default="numpy",
                    help="Filtering method to use. NOTE: using 'numpy' will recreate results using numpy implementation, where the internal filter state was initialized to zero instead of using the endpoints of the given trial.")
        
        subparser.add_argument('--not-run-id-for-pred', action='store_true', help="Turn off running ID on preds")
        subparser.add_argument('--run-id-for-true', action='store_true', help="Whether to run ID using provided force plate data or not.")

        subparser.add_argument('--num-decimals-round-grf', type=int, default=3, help="For evaluating against force plate data")
        
        # # Additional arguments for evaluating a given trial:
        # For individual trial run:
        subparser.add_argument('--osim-model-path', type=str, help='Path to scaled subject model. osim file.')
        subparser.add_argument('--grf-data-path', type=str, default="", help='Path to force plate .mot file. Should contain at least the time range of the IK results file.')
        subparser.add_argument('--full-ik-path', type=str, help='Path to IK results .mot or .sto file.')
        subparser.add_argument('--trial-name', type=str)
        subparser.add_argument('--subject-mass', type=float, default=0.0, help='Mass of subject. If not provided, will be calculated from the .osim model.')
        subparser.add_argument('--first-target-timestamp', type=float, default=None, help='If need to prepend, specify what the first timestamp (sec) of interest is to determine how much prepending is needed.')
        subparser.add_argument('--t-start', type=float, default=None, help='Start time (sec) for GRF data.')
        subparser.add_argument('--t-end', type=float, default=None, help='End time (sec) for GRF data.')
        
        # For batch:
        subparser.add_argument('--batch-dataset', type=str, default=None,
                                help='If specified, will batch process the given dataset. Will find the corresponding [datsetname]_runner.py script in results/eval_osim_runners/.')
        subparser.add_argument('--batch-process-basedir', type=str, help='Base directory of data files for batch processing.')
        subparser.add_argument('--demo-lookup-dir', type=str, default=None, help='Directory path containing a.csv of demographic info, if needed for force plate data column selection, etc.')

        # Overall params:
        subparser.add_argument('--data-source', type=str, default="addb", choices=["addb", "right-left-format"],
                               help='Dataset source / type for reading force plate data.')
        subparser.add_argument('--activity-type', type=str, choices=['transition_stop', 'sit-to-stand', 'transition_start', 'walking_ramp', 'jump_squatjump', 'running_treadmill', 'running', 'lunge', 'squat', 'jump_dropjump', 'standing', 'walking_treadmill', 'walking_overground', 'walking', 'stairs_descent', 'jump', 'standing_singlesupport', 'stairs_climb', 'stairs', 'other'])  # (or specified in eval runner)
        subparser.add_argument('--calc-error', action='store_true', help='Whether to calculate errors between the model predictions and force plate data.')

        # For feature importance:
        subparser.add_argument('--feat-importance', action='store_true', help='Compute per-window feature importance via input gradients.')
        subparser.add_argument('--feat-imp-topk', type=int, default=8, help='How many top features to print per window.')
        subparser.add_argument('--feat-imp-plot', action='store_true', help='Save heatmaps of importance over time per input key.')

        # Import runner-specific args
        opencap_runner.add_arguments(subparser)
     
    def _eval_osim_calc_err(self, report_basedir: str, trial_name: str, err_data: Dict):
        with open(os.path.join(report_basedir, f"{trial_name}_errors_{self.outputs_ref_frame}_frame.txt"), "w") as file:
            for err_type in ["mae", "rmse"]:
                for output_type in ["grf", "cop"]:
                    # Units and scaling factors
                    unit = "% BW" if output_type == "grf" else "cm"
                    scale = 100 if output_type == "grf" else 1

                    for foot in ["right", "left"]:
                        pred_data = err_data[f"{output_type}_{foot}_pred"]
                        true_data = err_data[f"{output_type}_{foot}_true"]

                        # Magnitude error
                        err = self.calc_err_1d(np.linalg.norm(true_data, axis=-1), np.linalg.norm(pred_data, axis=-1), err_type)
                        file.write(f"{output_type.upper()} {err_type.upper()} magnitude for {foot}: {np.round(err * scale, 2)} {unit}\n")

                        # Coordinate errors
                        for c, ax in enumerate(["x", "y", "z"]):
                            err = self.calc_err_1d(true_data[:, c], pred_data[:, c], err_type)
                            file.write(f"\t{output_type.upper()} {err_type.upper()} {ax} coord for {foot}: {np.round(err * scale, 2)} {unit}\n")


    def _filter_metrics(self, filter_preds_cutoff: int, output_data_dict: Dict, output_types: List[str], order: int = 4):
        print(f"Using cutoff {filter_preds_cutoff} Hz for filtering predictions: {output_types}")

        for output_type in output_types:
            for side in ["right", "left"]:
                values = output_data_dict[output_type][side]["pred"]
                values[:] = butter_lowpass_filter(values, filter_preds_cutoff, self.model_sampling_rate, order=order)


    def _process_osim_trial(self, model: nn.Module, osim_model_path: str, grf_data_path: str, full_ik_path: str, trial_name: str, activity_type: str, report_dir: str, first_target_timestamp: float = None, subject_mass: float = 0.0, sim_grf_data_path: str = None, vel_feats_cutoff: int = None, acc_feats_cutoff: int = None, filter_preds_cutoff: int = None, ik_time_delay: float = None, num_decimals_round_grf: int = None, t_start: float = None, t_end: float = None, resample_err_log = None, id_cutoff: int = None, filter_preds_order: int = 4) -> Dict[str, ndarray]:
        """
        Returns dict of GRF values if calc_error is True.
        """
        os.makedirs(report_dir, exist_ok=True)

        if not grf_data_path and (self.calc_error or self.run_id_for_true):
            raise ValueError("Measured GRF data are required for error calculation or running ID on measured data.")

        # Init dataset for input features and processing GRF data
        if self.demo_lookup_dir is not None:
            demo_lookup = load_demo_lookup(self.demo_lookup_dir)
        else: demo_lookup = None
        if num_decimals_round_grf is None: num_decimals_round_grf = self.num_decimals_round_grf
        trial_dataset = OpenSimDataset(osim_model_path, full_ik_path, activity_type, self.history_len, self.device, subject_mass=subject_mass, stride=1, ref_frame=self.ref_frame, mask_zmp_feats=self.mask_zmp_feats,
                                       vel_feats_cutoff=vel_feats_cutoff, acc_feats_cutoff=acc_feats_cutoff, prepend=self.prepend, 
                                       first_target_timestamp=first_target_timestamp, adjust_treadmill=self.adjust_treadmill, treadmill_speed=self.treadmill_speed, adjust_pelvis_orientation=self.adjust_pelvis_orientation, 
                                       model_sampling_rate=self.model_sampling_rate, resample=self.resample, ik_time_delay=ik_time_delay,
                                       grf_data_path=grf_data_path, sim_grf_data_path=sim_grf_data_path, trial_name=trial_name, num_decimals_round_grf=num_decimals_round_grf, output_data_format=self.output_data_format, data_source=self.data_source, 
                                       assert_sampling_rate=self.assert_sampling_rate, resample_method=self.resample_method, resample_unwrap_angles=self.resample_unwrap_angles, demo_lookup=demo_lookup, filter_method=self.filter_method)
        total_num_inference_windows = len(trial_dataset) if self.num_frames is None else self.num_frames
        if total_num_inference_windows == 0:
            raise ValueError(f"No inference windows for trial {trial_name}. Trial is likely too short.")
        assert trial_dataset.subject_mass > 0, f"Invalid subject mass detected: {trial_dataset.subject_mass} kg"

        # Run inference with the model over the trial and aggregate results for the trial
        # Init storage:  # NOTE: if do output_data_format == "all_frames", shape will not equal total_num_inference_windows
        output_data_dict = {key: {side: {measure: np.zeros((total_num_inference_windows, 3))
                                        for measure in (["pred", "true"] if sim_grf_data_path is None else ["pred", "true", "sim"])}
                                for side in ["right", "left"]}
                            for key in ["grf", "cop", "torque"]}
        output_pred_contact = np.zeros((total_num_inference_windows, 2))
        
        # Init sim grf data mask for later comparisons
        if sim_grf_data_path is not None: sim_data_mask: List[bool] = [False] * total_num_inference_windows

        # Get CoP key
        cop_key = OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME if self.cop_frame == "body" else OutputDataKeys.GROUND_CONTACT_COPS

        if self.plot_inputs:  # Plot input features for debugging and validation
            first_timestamp = None
            num_addb_dofs = len(SkeletonNames.DOF_NAMES)
            num_addb_joints = len(SkeletonNames.JOINT_NAMES)
            plot_inputs_dict: Dict[ndarray] = {}
            if "joint_kin" in self.plot_inputs:
                plot_inputs_dict[InputDataKeys.POS] = np.zeros((self.history_len + total_num_inference_windows, num_addb_dofs))
                plot_inputs_dict[InputDataKeys.VEL] = np.zeros((self.history_len + total_num_inference_windows, num_addb_dofs))
                plot_inputs_dict[InputDataKeys.ACC] = np.zeros((self.history_len + total_num_inference_windows, num_addb_dofs))
            if "feqma" in self.plot_inputs:
                plot_inputs_dict[InputDataKeys.ROOT_LINEAR_ACC] = np.zeros((self.history_len + total_num_inference_windows, 3))
                plot_inputs_dict[InputDataKeys.COM_ACC_KIN] = np.zeros((self.history_len + total_num_inference_windows, 3))
                plot_inputs_dict[InputDataKeys.F_ZMP] = np.zeros((self.history_len + total_num_inference_windows, 3))
            if "vecs" in self.plot_inputs:
                plot_inputs_dict[InputDataKeys.ROOT_LINEAR_VEL] = np.zeros((self.history_len + total_num_inference_windows, 3))
                plot_inputs_dict[InputDataKeys.ROOT_ANGULAR_VEL] = np.zeros((self.history_len + total_num_inference_windows, 3))
                plot_inputs_dict[InputDataKeys.ROOT_ANGULAR_ACC] = np.zeros((self.history_len + total_num_inference_windows, 3))
                plot_inputs_dict[InputDataKeys.COM_POS_KIN] = np.zeros((self.history_len + total_num_inference_windows, 3))
                plot_inputs_dict[InputDataKeys.WHOLE_BODY_ANGULAR_MOMENTUM] = np.zeros((self.history_len + total_num_inference_windows, 3))
                plot_inputs_dict[InputDataKeys.M_ZMP] = np.zeros((self.history_len + total_num_inference_windows, 3))
                plot_inputs_dict[InputDataKeys.R_ZMP] = np.zeros((self.history_len + total_num_inference_windows, 3))
            if "joint_centers" in self.plot_inputs:
                plot_inputs_dict[InputDataKeys.JOINT_CENTERS] = np.zeros((self.history_len + total_num_inference_windows, num_addb_joints*3))
            if "feet" in self.plot_inputs:
                plot_inputs_dict[InputDataKeys.HEEL_POS] = np.zeros((self.history_len + total_num_inference_windows, 6))
                plot_inputs_dict[InputDataKeys.HEEL_VEL] = np.zeros((self.history_len + total_num_inference_windows, 6))
                plot_inputs_dict[InputDataKeys.TOES_POS] = np.zeros((self.history_len + total_num_inference_windows, 6))
                plot_inputs_dict[InputDataKeys.TOES_VEL] = np.zeros((self.history_len + total_num_inference_windows, 6))      
        
        if self.feat_importance: feature_importance_over_time = {}  

        first_last_timestamp = None
        total_inference_time = 0.0
        print(f"Processing {total_num_inference_windows} windows...")
        target_times = np.zeros(total_num_inference_windows)
        for window in range(total_num_inference_windows):
            inputs, labels, target_timestamp = trial_dataset[window]
            target_times[window] = target_timestamp
            if first_last_timestamp is None:
                first_last_timestamp = target_timestamp
            if self.plot_inputs and window == 0:
                first_timestamp = target_timestamp - (self.history_len - 1)/self.model_sampling_rate

            # Run inference on the model
            inputs = {feat: data.unsqueeze(0).to(self.device, non_blocking=True) for feat, data in inputs.items()}
            if self.device == "cuda": torch.cuda.synchronize()
            inference_start = perf_counter()
            with torch.no_grad():
                outputs = model(inputs)
            if self.device == "cuda": torch.cuda.synchronize()
            total_inference_time += perf_counter() - inference_start
            # Move outputs and labels back to CPU if was using GPU for model
            outputs = {feat: data.cpu() for feat, data in outputs.items()}

            if self.feat_importance:
                imp_r = _compute_window_importance(model, inputs, target='vgrf_right')
                imp_l = _compute_window_importance(model, inputs, target='vgrf_left')
                feature_importance_over_time = _append_imp(feature_importance_over_time, 'vgrf_right', imp_r)
                feature_importance_over_time = _append_imp(feature_importance_over_time, 'vgrf_left', imp_l)

            # Store predictions
            grf_pred_bothfeet = outputs[OutputDataKeys.GROUND_CONTACT_FORCES].detach().numpy()
            cop_pred_bothfeet = outputs[cop_key].detach().numpy()
            torque_pred_bothfeet = outputs[OutputDataKeys.GROUND_CONTACT_TORQUES].detach().numpy()
                        
            # Contact masking (if applicable)
            if self.predict_contact and not self.remove_contact_mask:
                predicted_contact_mask = (outputs[OutputDataKeys.CONTACT] > 0.5).float().detach().numpy()
            else:
                predicted_contact_mask = np.ones_like(grf_pred_bothfeet[..., :2])
            output_pred_contact[window, :] = predicted_contact_mask[0, 0, :]
            # Store data
            output_data_dict["grf"]["right"]["pred"][window, :] = grf_pred_bothfeet[0, 0, 0:3]  # iterate through each single batch; and predicting last frame
            output_data_dict["grf"]["left"]["pred"][window, :] = grf_pred_bothfeet[0, 0, 3:6]
            output_data_dict["cop"]["right"]["pred"][window, :] = cop_pred_bothfeet[0, 0, 0:3]
            output_data_dict["cop"]["left"]["pred"][window, :] = cop_pred_bothfeet[0, 0, 3:6]
            output_data_dict["torque"]["right"]["pred"][window, :] = torque_pred_bothfeet[0, 0, 0:3]
            output_data_dict["torque"]["left"]["pred"][window, :] = torque_pred_bothfeet[0, 0, 3:6]    

            # Get corresponding force plate measurements:
            measure_types = []
            if len(grf_data_path) != 0: measure_types.append("true")
            if sim_grf_data_path is not None: measure_types.append("sim")
            for measure_type in measure_types:  # -1 indexing for output_data_format == "last_frame" and "window" indexing for output_data_format
                for metric in ["grf", "cop", "torque"]:
                    for side_ix, side in enumerate(["right", "left"]):
                        output_data_dict[metric][side][measure_type][window, :] = labels[f"{metric}_{measure_type}"][-1, side_ix*3:side_ix*3+3]
                if measure_type == "sim": sim_data_mask[window] = np.isfinite(labels[f"grf_{measure_type}"][-1, :]).all()

            if self.plot_inputs:  # Input features analysis for key features
                if window == 0:  # add whole history_len inputs for first window, then last frame inputs for subsequent windows
                    window_slices = (slice(0, self.history_len), slice(None))
                else:
                    window_slices = ((self.history_len-1) + window, -1)
                for input_key, input_data in plot_inputs_dict.items():
                    input_data[window_slices[0], :] = inputs[input_key].detach().numpy()[0, window_slices[1], :]

        # Report model inference timing for this trial using the actual
        # time span covered by the model prediction timestamps.
        motion_duration = target_times[-1] - target_times[0]
        realtime_factor = motion_duration / total_inference_time if total_inference_time > 0 else np.nan
        timing_path = os.path.join(report_dir, f"{trial_name}_inference_timing.txt")
        with open(timing_path, "w") as f:
            f.write(f"Motion trial duration: {motion_duration:.3f} s\n")
            f.write(f"DynamicsNet inference time: {total_inference_time:.6f} s\n")
            f.write(f"Real-time factor: {realtime_factor:.2f}x\n")
            f.write(f"Number of inference windows: {total_num_inference_windows}\n")
            f.write(f"Model sampling rate: {self.model_sampling_rate} Hz\n")
        print(f"Inference timing for {trial_name}: {motion_duration:.3f} s motion -> "
              f"{total_inference_time:.6f} s DynamicsNet inference ({realtime_factor:.2f}x real time)")

        # After inference window loop, construct time vec
        time = target_times
        assert len(time) == output_data_dict["grf"]["right"]["pred"].shape[0], f"len time: {len(time)}, num frames = {output_data_dict['grf']['right']['pred'].shape[0]}"
        
        # # # Apply transformations, filtering, and contact masking to predictions as needed # # #
        # If filtering, we filter CoP in original frame before transformation; other metrics are filtered after transformation.

        # # COP # #
        if filter_preds_cutoff is not None: self._filter_metrics(filter_preds_cutoff, output_data_dict, ["cop"], order = filter_preds_order)

        # Transformation:
        if cop_key == OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME:
            rfoot_T_g_all = trial_dataset.feat_data[f"{SkeletonNames.CONTACT_BODY_NAMES[0]}_T_g_all"][self.history_len - 1:, ...]
            lfoot_T_g_all = trial_dataset.feat_data[f"{SkeletonNames.CONTACT_BODY_NAMES[1]}_T_g_all"][self.history_len - 1:, ...]
            if self.outputs_ref_frame == "world":  # transform CoP pred from body frame to world frame
                g_T_rfoot_all = invert_transforms_batch(rfoot_T_g_all)
                g_T_lfoot_all = invert_transforms_batch(lfoot_T_g_all)
                output_data_dict["cop"]["right"]["pred"] = transform_points_batch(output_data_dict["cop"]["right"]["pred"], g_T_rfoot_all)
                output_data_dict["cop"]["left"]["pred"] = transform_points_batch(output_data_dict["cop"]["left"]["pred"], g_T_lfoot_all)
            elif self.outputs_ref_frame == "root":  # transform CoP true (force plate) from world frame to body frame
                output_data_dict["cop"]["right"]["true"] = transform_points_batch(output_data_dict["cop"]["right"]["true"], rfoot_T_g_all)
                output_data_dict["cop"]["left"]["true"] = transform_points_batch(output_data_dict["cop"]["left"]["true"], lfoot_T_g_all)
        elif cop_key == OutputDataKeys.GROUND_CONTACT_COPS and self.ref_frame == "root" and self.outputs_ref_frame == "world":
            raise ValueError("Need to implement transformation of CoP in root frame to world frame.")

        # # GRF, GRMS # #
        # Transformations:
        if self.ref_frame == "root":
            g_R_p_all = trial_dataset.feat_data["p_R_g_all"][self.history_len - 1:, ...].transpose(0, 2, 1)
            if self.outputs_ref_frame == "world":  # transform GRF pred to world frame
                for metric in ["grf", "torque"]:
                    output_data_dict[metric]["right"]["pred"] = np.einsum("nij,nj->ni", g_R_p_all, output_data_dict[metric]["right"]["pred"])
                    output_data_dict[metric]["left"]["pred"] = np.einsum("nij,nj->ni", g_R_p_all, output_data_dict[metric]["left"]["pred"])
            elif self.outputs_ref_frame == "root":  # transform GRF true (force plate) to root frame
                p_R_g_all = trial_dataset.feat_data["p_R_g_all"][self.history_len - 1:, ...]
                for metric in ["grf", "torque"]:
                    output_data_dict[metric]["right"]["true"] = np.einsum("nij,nj->ni", p_R_g_all, output_data_dict[metric]["right"]["true"])
                    output_data_dict[metric]["left"]["true"] = np.einsum("nij,nj->ni", p_R_g_all, output_data_dict[metric]["left"]["true"])
        if self.adjust_pelvis_orientation and self.outputs_ref_frame == "world":
            pelvis_orientation_rot_mat_transp = trial_dataset.feat_data['pelvis_orientation_rot_mat'].T  # shape = (3,3)
            for metric in ["grf", "torque", "cop"]:
                output_data_dict[metric]["right"]["pred"] = (pelvis_orientation_rot_mat_transp @ output_data_dict[metric]["right"]["pred"].T).T
                output_data_dict[metric]["left"]["pred"] = (pelvis_orientation_rot_mat_transp @ output_data_dict[metric]["left"]["pred"].T).T
        
        # Filtering:
        if filter_preds_cutoff is not None: self._filter_metrics(filter_preds_cutoff, output_data_dict, ["grf", "torque"], order = filter_preds_order)

        # Reverse treadmill displacement for world-frame CoPs
        if self.outputs_ref_frame == "world" and "treadmill_displacement" in trial_dataset.feat_data:
            target_ixs = [start + self.history_len - 1 for start, _ in trial_dataset.windows[:total_num_inference_windows]]
            displacement = trial_dataset.feat_data["treadmill_displacement"][target_ixs]
            for side in ["right", "left"]:
                for measure_type in ["pred"] + trial_dataset.measure_types:
                    output_data_dict["cop"][side][measure_type] -= displacement

        # # Apply contact masking to pred data # #
        for otype in ["grf", "cop", "torque"]:
            for side_ix, side in enumerate(["right", "left"]):
                contact_mask = output_pred_contact[:, side_ix]
                output_data_dict[otype][side]["pred"] *= contact_mask[:, None]


        # # INVERSE DYNAMICS # #
        if self.run_id_for_pred and self.outputs_ref_frame == "world":  # preds need to be in world frame for ID

            # Construct new IK file if need to apply a time delay
            if ik_time_delay is not None:
                ik_path = os.path.join(report_dir, f"{trial_name}_ik_time_delay.mot")
                write_time_shifted_ik(full_ik_path, ik_path, ik_time_delay)
            else:  # no time delay, can use original
                ik_path = full_ik_path

            id_measure_types = ["pred"] + (["true"] if self.run_id_for_true else [])
            for mt in id_measure_types:
                grf_scale_factor = trial_dataset.subject_mass if mt == "pred" else 1
                out_data_mot = {}
                out_data_mot["forces"] =  np.hstack((output_data_dict["grf"]["right"][mt], output_data_dict["grf"]["left"][mt])) * grf_scale_factor  # to units of N
                out_data_mot["cops"] =  np.hstack((output_data_dict["cop"]["right"][mt], output_data_dict["cop"]["left"][mt]))
                out_data_mot["torques"] =  np.hstack((output_data_dict["torque"]["right"][mt], output_data_dict["torque"]["left"][mt])) * grf_scale_factor  # to units of Nm
                out_data_mot["time_arr"] = time
                write_grf_mot(out_data_mot, f"{trial_name}_{mt}", report_dir)
                grf_path = os.path.join(report_dir, f"{trial_name}_{mt}_grf.mot")

                # Construct external loads XML setup
                ext_loads_path = os.path.join(report_dir, f"{trial_name}_{mt}_external_loads.xml")
                write_external_loads_xml(trial_name, grf_path, ext_loads_path)            

                # Run OpenSim-based ID for the time overlap between {measure_type} and IK file and GRF file
                ik_sto, grf_sto = osim.Storage(ik_path), osim.Storage(grf_path)
                ik_start, ik_end = ik_sto.getFirstTime(), ik_sto.getLastTime()
                grf_start, grf_end = grf_sto.getFirstTime(), grf_sto.getLastTime()
                id_start, id_end = max(ik_start, grf_start, time[0]), min(ik_end, grf_end, time[-1])
                # Determine cutoff used for filtering coordinates inside ID function
                if id_cutoff is None: id_cutoff = CUTOFF_FREQS_LOOKUP[self.activity_type.split('_')[0]]
                print(f"Using {id_cutoff} Hz to filter coordinates for inverse dynamics...")
                run_opensim_id(f"{mt}_{trial_name}", id_start, id_end, osim_model_path, ik_path, ext_loads_path, report_dir, cutoff=id_cutoff)


        # Put output metrics into correct units for plotting and evaluation (% BW, cm, etc.); keep ground reaction moment and vertical torque in units of Nm/kg
        for side in ["right", "left"]:
            output_data_dict["grf"][side]["pred"] = output_data_dict["grf"][side]["pred"] / 9.81
            output_data_dict["grf"][side]["true"] = output_data_dict["grf"][side]["true"] / (trial_dataset.subject_mass*9.81)
            
            output_data_dict["cop"][side]["pred"] = output_data_dict["cop"][side]["pred"] * 100
            output_data_dict["cop"][side]["true"] = output_data_dict["cop"][side]["true"] * 100

            if "sim" in output_data_dict["grf"][side]:
                output_data_dict["grf"][side]["sim"] = output_data_dict["grf"][side]["sim"] / (trial_dataset.subject_mass*9.81)
                output_data_dict["cop"][side]["sim"] = output_data_dict["cop"][side]["sim"] * 100

        # # CALC ERROR # #
        err_data: Dict[str, ndarray] = {}
        if self.calc_error:
            measure_types = ["true", "pred"]
            if sim_grf_data_path is not None: measure_types.append("sim")

            for output_type in ["grf", "cop"]:
                for side in ["right", "left"]:
                    for measure in measure_types:
                        data = output_data_dict[output_type][side][measure]
                        key = f"{output_type}_{side}_{measure}"
                        if "sim" in measure_types:  # only calculate error for frames that have sim data
                            err_data[key] = data[sim_data_mask, :]
                        else:
                            err_data[key] = data

        # # SAVE PREDS (AND TRUE) # #
        for measure_type in ["pred"] + (["true"] if grf_data_path else []):
            out_data = pd.DataFrame({"time (sec)": time})
            for output_type, side_dict in output_data_dict.items():
                for side, measures_dict in side_dict.items():
                    if measure_type not in measures_dict:
                        continue
                    if output_type == "grf":
                        out_data_curr = measures_dict[measure_type]
                        unit = "BW"
                    elif output_type == "cop":
                        out_data_curr = measures_dict[measure_type]
                        unit = "cm"
                    elif output_type == "torque":
                        out_data_curr = measures_dict[measure_type]
                        unit = "Nm/kg"
                    for c, ax in enumerate(["x", "y", "z"]):
                        out_data[f"{output_type}_{ax}_{side} ({unit})"] = out_data_curr[:, c]
            out_data.to_csv(os.path.join(report_dir, f"{trial_name}_{measure_type}_{self.outputs_ref_frame}.csv"), index=True)
            
        # # PLOTTING # #
        if self.plot_preds:
            if "walk" in activity_type and ("treadmill" not in activity_type):
                figsize = (6.4, 4.8) # default
            else:
                figsize =  (15, 5)

            for output_type in ["grf", "cop"]:
                if output_type == "grf":
                    unit = "BW"
                elif output_type == "cop":
                    unit = "cm"
                for side in ["right", "left"]:
                    make_pred_plot(time, pred = np.linalg.norm(output_data_dict[output_type][side]["pred"], axis=-1), side = side,
                                        true = np.linalg.norm(output_data_dict[output_type][side]["true"], axis=-1) if len(grf_data_path) != 0 else None,
                                        sim = np.linalg.norm(output_data_dict[output_type][side]["sim"], axis=-1) if sim_grf_data_path is not None else None,
                                        ylabel=f"{output_type} magnitude ({unit})",
                                        outpath=os.path.join(report_dir, f"{trial_name}_{output_type}_mag_{side}_in_{self.outputs_ref_frame}_frame.png"),
                                        figsize=figsize)
                    
                    for c, ax in enumerate(["x", "y", "z"]):
                        make_pred_plot(time, pred = output_data_dict[output_type][side]["pred"][:, c], side = side,
                                        true = output_data_dict[output_type][side]["true"][:, c] if len(grf_data_path) != 0 else None,
                                        sim = output_data_dict[output_type][side]["sim"][:, c] if sim_grf_data_path is not None else None,
                                        ylabel=f"{output_type} {ax} ({unit})",
                                        outpath=os.path.join(report_dir, f"{trial_name}_{output_type}_mag_{ax}_{side}_in_{self.outputs_ref_frame}_frame.png"),
                                        figsize=figsize)

        # Input feature plots:
        if self.plot_inputs:
            time_inputs = np.linspace(first_timestamp, first_last_timestamp + (total_num_inference_windows - 1)/self.model_sampling_rate, total_num_inference_windows + self.history_len)
            
            # Plot kinematics
            if "joint_kin" in self.plot_inputs:
                os.makedirs(os.path.join(report_dir, "inputs_kinematics"), exist_ok = True)
                for kin in [InputDataKeys.POS, InputDataKeys.VEL, InputDataKeys.ACC]:
                    for dof_ix, dof in enumerate(SkeletonNames.DOF_NAMES):
                        plt.figure(figsize=figsize)
                        plt.plot(time_inputs, plot_inputs_dict[kin][:,dof_ix])
                        plt.axvline(first_last_timestamp, linestyle='--', color='black')  # distinguish where we can start getting GRF predictions (since need history_len of frames lead time)
                        plt.xlabel("time (sec)")
                        plt.savefig(os.path.join(report_dir, "inputs_kinematics", f"{trial_name}_inputs_{dof}_{kin}.png"))
                        plt.close()
                    
            # Plot of F = ma like features
            if "feqma" in self.plot_inputs:
                plt.figure(figsize=figsize)
                plt.plot(time_inputs, np.linalg.norm(plot_inputs_dict[InputDataKeys.ROOT_LINEAR_ACC], axis=-1), label='root lin acc (m/s2)')
                plt.plot(time_inputs, np.linalg.norm(plot_inputs_dict[InputDataKeys.F_ZMP], axis=-1), label='F zmp (N/kg)')
                plt.plot(time_inputs, np.linalg.norm(plot_inputs_dict[InputDataKeys.COM_ACC_KIN], axis=-1), '--', label='com acc (m/s2)')
                # Calculate total true GRF in correct frame
                if self.ref_frame == "root":
                    if self.outputs_ref_frame == "world":
                        total_true_grf = np.einsum("nij,nj->ni", np.transpose(g_R_p_all, (0, 2, 1)), output_data_dict["grf"]["right"]["true"] + output_data_dict["grf"]["left"]["true"])
                    elif self.outputs_ref_frame == "root":  # already rotated to root frame
                        total_true_grf = output_data_dict["grf"]["right"]["true"] + output_data_dict["grf"]["left"]["true"]
                else:  # keep in world frame
                    total_true_grf = output_data_dict["grf"]["right"]["true"] + output_data_dict["grf"]["left"]["true"]
                plt.plot(time, np.linalg.norm(total_true_grf * 9.81, axis=-1), label='total GRF (N/kg)')
                plt.axvline(first_last_timestamp, linestyle='--', color='black')
                plt.xlabel("time (sec)")
                plt.legend()
                plt.savefig(os.path.join(report_dir, f"{trial_name}_inputs_feqma_in_{self.ref_frame}_frame.png"))
                plt.close()
                for c in range(3):
                    plt.figure(figsize=figsize)
                    plt.plot(time_inputs, plot_inputs_dict[InputDataKeys.ROOT_LINEAR_ACC][:, c], label='root lin acc (m/s2)')
                    plt.plot(time_inputs, plot_inputs_dict[InputDataKeys.F_ZMP][:, c], label='F zmp (N/kg)')
                    plt.plot(time_inputs, plot_inputs_dict[InputDataKeys.COM_ACC_KIN][:, c], '--', label='com acc (m/s2)')
                    plt.plot(time, (total_true_grf * 9.81)[:, c], label='total GRF (N/kg)')
                    plt.axvline(first_last_timestamp, linestyle='--', color='black')
                    plt.xlabel("time (sec)")
                    plt.legend()
                    plt.savefig(os.path.join(report_dir, f"{trial_name}_inputs_feqma_coord{c}_in_{self.ref_frame}_frame.png"))
                    plt.close()

                # Flag potential resampling errors by calculating diff metrics between Fzmp and CoM acc, vertical components
                abstr_cmd = AbstractCommand()
                fzmp_y = plot_inputs_dict[InputDataKeys.F_ZMP][:, 1]
                comacc_y = plot_inputs_dict[InputDataKeys.COM_ACC_KIN][:, 1]
                rmse_diff = abstr_cmd.calc_err_1d(fzmp_y, comacc_y, method="rmse")
                p99_diff = np.percentile(np.abs(fzmp_y - comacc_y), 99)
                if rmse_diff > 25.0:
                    write_to_log(resample_err_log, f"report dir: {report_dir} trial name: {trial_name} rmse diff value: {rmse_diff}\n")
                elif p99_diff > 30.0:
                    write_to_log(resample_err_log, f"report_dir: {report_dir} trial name: {trial_name} p99 diff value: {p99_diff}\n")

            # Plot rest of root kin features and other 3D features
            if "vecs" in self.plot_inputs:
                for root_feat in [InputDataKeys.ROOT_LINEAR_VEL, InputDataKeys.ROOT_ANGULAR_VEL, InputDataKeys.ROOT_ANGULAR_ACC, InputDataKeys.COM_POS_KIN, 
                                    InputDataKeys.WHOLE_BODY_ANGULAR_MOMENTUM, InputDataKeys.M_ZMP, InputDataKeys.R_ZMP]:
                    plt.figure(figsize=figsize)
                    plt.plot(time_inputs, np.linalg.norm(plot_inputs_dict[root_feat], axis=-1))
                    plt.axvline(first_last_timestamp, linestyle='--', color='black')
                    plt.xlabel("time (sec)")
                    plt.savefig(os.path.join(report_dir, f"{trial_name}_inputs_{root_feat}_in_{self.ref_frame}_frame.png"))
                    plt.close()

            # Plot joint center trajectories
            if "joint_centers" in self.plot_inputs:
                plt.figure(figsize=figsize)
                for j in range(num_addb_joints):
                    plt.plot(time_inputs, np.linalg.norm(plot_inputs_dict[InputDataKeys.JOINT_CENTERS][:, 3*j:3*j+3], axis=-1), color=COLORS[j], label=f"{SkeletonNames.JOINT_NAMES[j]}")
                plt.axvline(first_last_timestamp, linestyle='--', color='black')
                plt.xlabel("time (sec)")
                plt.legend()
                plt.savefig(os.path.join(report_dir, f"{trial_name}_inputs_joint_centers_in_{self.ref_frame}_frame.png"))
                plt.close()
                # Per coordinate:
                for c in range(3):
                    plt.figure(figsize=figsize)
                    for j in range(num_addb_joints):
                        plt.plot(time_inputs, plot_inputs_dict[InputDataKeys.JOINT_CENTERS][:, 3*j:3*j+3][:, c], color=COLORS[j], label=f"{SkeletonNames.JOINT_NAMES[j]}")
                    plt.axvline(first_last_timestamp, linestyle='--', color='black')
                    plt.xlabel("time (sec)")
                    plt.legend()
                    plt.savefig(os.path.join(report_dir, f"{trial_name}_inputs_joint_centers_coord{c}_in_{self.ref_frame}_frame.png"))
                    plt.close()

            # Plot feet features
            if "feet" in self.plot_inputs:
                for feet_kin in [(InputDataKeys.HEEL_POS, InputDataKeys.TOES_POS), (InputDataKeys.HEEL_VEL, InputDataKeys.TOES_VEL)]:
                    for c in range(3):
                        plt.figure(figsize=figsize)
                        for i, foot in enumerate(["R", "L"]):
                            plt.plot(time_inputs, plot_inputs_dict[feet_kin[0]][:, 3*i+c], color=COLORS[i], label=f'{foot} {feet_kin[0]}')
                            plt.plot(time_inputs, plot_inputs_dict[feet_kin[1]][:, 3*i+c], color=COLORS[i], linestyle='--', label=f'{foot} {feet_kin[1]}')
                        plt.axvline(first_last_timestamp, linestyle='--', color='black') 
                        plt.xlabel("time (sec)")
                        plt.legend()
                        plt.savefig(os.path.join(report_dir, f"{trial_name}_inputs_{feet_kin[0]}_{feet_kin[1]}_coord{c}_in_{self.ref_frame}_frame.png"))
                        plt.close()

        # Record OG sampling rate
        with open(os.path.join(report_dir, f"{trial_name}_og_sampling_rate.txt"), 'w') as f:
            f.write(f"{trial_dataset.og_sampling_rate} Hz")

        if self.feat_importance: _finalize_and_plot_imp(report_dir, trial_name, feature_importance_over_time, do_plot=self.feat_imp_plot)
        
        return err_data  # for calculating errors
    

    def get_model_in_eval(self):
        # Load trained model in eval mode
        model = self.get_model(len(SkeletonNames.DOF_NAMES),
                               len(SkeletonNames.JOINT_NAMES),
                               self.model_type,
                               history_len=self.history_len,
                               stride=self.stride,
                               hidden_dims=self.hidden_dims,
                               std_output_size=self.std_output_size,
                               activation=self.activation,
                               batchnorm=self.batchnorm,
                               layernorm=self.layernorm,
                               dropout_prob=0.0,
                               root_history_len=self.root_history_len,
                               output_data_format=self.output_data_format,
                               device=self.device,
                               filter_cop=False,
                               constrain_cop=self.constrain_cop,
                               cop_frame=self.cop_frame,
                               output_history_as_inputs=self.output_history_as_inputs,
                               com_physics_as_inputs=self.com_physics_as_inputs,
                               wbam_as_inputs=self.wbam_as_inputs,
                               zmp_as_inputs=self.zmp_as_inputs,
                               root_history_as_inputs=self.root_history_as_inputs,
                               tau_as_outputs=self.tau_as_outputs,
                               predict_contact=self.predict_contact,
                               node_type=self.node_type,
                               total_loads_node_type=self.total_loads_node_type,
                               use_intermed_supervision=self.use_intermed_supervision,
                               autoreg_history_len=self.autoreg_history_len,
                               seed=self.seed,
                               gnn_adaptive=self.gnn_adaptive,
                               ik_dofs_to_remove=self.ik_dofs_to_remove,
                               ik_types_to_use=self.ik_types_to_use,
                               gnn_add_lstm=self.gnn_add_lstm)
        model.to(self.device)
        if self.model_type != 'analytical':
            self.load_latest_checkpoint(model, self.device, checkpoint_dir=self.checkpoint_dir)
        
        with torch.no_grad():
            model.eval()

        return model
    

    def _run_batch(self, model):
        from results.eval_osim_runners import REGISTRY, available_datasets
        run_batch = REGISTRY.get(self.batch_dataset)
        if run_batch is None:
            raise ValueError(
                f"Unknown dataset '{self.batch_dataset}'. "
                f"Available: {', '.join(available_datasets()) or '(none found)'}"
            )
        run_batch(self, model)  # call the runner for selected dataset


    def run(self, args: argparse.Namespace):
        if 'command' in args and args.command != 'eval-osim':
            return False

        self.runner_args = args
        self.save_args_to_file(args, args.report_basedir)
        
        self.model_type: str = args.model_type
        self.output_data_format: str = args.output_data_format
        self.device: str = args.device
        if self.device == 'gpu':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using {self.device}...")
        self.checkpoint_dir: str = args.checkpoint_dir
        if len(self.checkpoint_dir) > 0:
            self.checkpoint_dir: str = os.path.join(os.path.abspath(self.checkpoint_dir), self.model_type)
        self.history_len: int = args.history_len
        self.autoreg_history_len: int = args.autoreg_history_len
        self.root_history_len: int = 5
        self.stride: int = args.stride
        self.hidden_dims: List[int] = args.hidden_dims
        self.std_output_size: int = args.std_output_size
        self.batchnorm: bool = args.batchnorm
        self.layernorm: bool = args.layernorm
        self.activation: str = args.activation
        self.short: bool = args.short
        self.output_history_as_inputs: bool = args.output_history_as_inputs
        self.output_history_noise: bool = args.output_history_noise
        self.com_physics_as_inputs: bool = args.com_physics_as_inputs
        self.wbam_as_inputs: bool = args.wbam_as_inputs
        self.zmp_as_inputs: bool = args.zmp_as_inputs
        self.root_history_as_inputs: bool = args.root_history_as_inputs
        self.tau_as_outputs: bool = args.tau_as_outputs
        self.predict_contact: bool = not(args.not_predict_contact)
        self.node_type: str = args.node_type
        self.total_loads_node_type: str = args.total_loads_node_type
        self.use_intermed_supervision: bool = args.use_intermed_supervision
        self.gnn_add_lstm: bool = args.gnn_add_lstm
        self.seed: int = args.seed
        self.ref_frame: str = args.ref_frame
        self.normalize_inputs: bool = args.normalize_inputs
        self.normalize_outputs: bool = args.normalize_outputs
        self.gnn_adaptive: bool = args.gnn_adaptive
        self.ik_dofs_to_remove: List[str] = args.ik_dofs_to_remove
        self.ik_types_to_use: List[str] = args.ik_types_to_use
        self.mask_zmp_feats: bool = args.mask_zmp_feats

        self.constrain_cop: bool = not(args.not_constrain_cop)
        self.cop_frame: str = args.cop_frame
        self.adjust_treadmill: bool = args.adjust_treadmill
        self.treadmill_speed: float = args.treadmill_speed
        self.adjust_pelvis_orientation: bool = args.adjust_pelvis_orientation
        self.model_sampling_rate: int = args.model_sampling_rate

        self.report_basedir: str = args.report_basedir

        self.plot_preds: bool = args.plot_preds
        self.plot_inputs: bool = args.plot_inputs
        self.outputs_ref_frame: str = args.outputs_ref_frame
        self.remove_contact_mask: bool = args.remove_contact_mask

        vel_feats_cutoff: int = args.vel_feats_cutoff
        acc_feats_cutoff: int = args.acc_feats_cutoff
        filter_preds_cutoff: int = args.filter_preds_cutoff
        id_cutoff: int = args.id_cutoff

        self.prepend: bool = args.prepend
        self.num_frames: int = args.num_frames
        self.resample: bool = not(args.not_resample)
        self.assert_sampling_rate: int = args.assert_sampling_rate
        self.resample_method: str = args.resample_method
        self.resample_unwrap_angles = not(args.not_unwrap_angles)
        self.filter_method = str(args.filter_method)
        self.run_id_for_pred: bool = not(args.not_run_id_for_pred)
        self.run_id_for_true: bool = args.run_id_for_true
        self.num_decimals_round_grf: int = args.num_decimals_round_grf

        self.data_source: str = args.data_source

        self.calc_error: bool = args.calc_error

        self.batch_dataset: str = args.batch_dataset
        self.batch_process_basedir: str = args.batch_process_basedir
        self.demo_lookup_dir: str = args.demo_lookup_dir
        
        osim_model_path: str = args.osim_model_path
        grf_data_path: str = args.grf_data_path
        full_ik_path: str = args.full_ik_path
        trial_name: str = args.trial_name
        self.activity_type: str = args.activity_type
        subject_mass: float = args.subject_mass
        first_target_timestamp: float = args.first_target_timestamp
        if first_target_timestamp is not None:
            self.prepend = True  # in case user did not set to True before
        t_start = args.t_start
        t_end = args.t_end

        self.feat_importance: bool = args.feat_importance
        self.feat_imp_topk: int = args.feat_imp_topk
        self.feat_imp_plot: bool = args.feat_imp_plot


        # Some checks, to work for this current implementation:
        assert self.output_data_format == "last_frame"
        assert self.normalize_outputs == False  # could be implemented later
        if self.prepend: assert self.output_data_format == "last_frame" 
        if self.batch_dataset is not None and not self.batch_dataset == "opencap" and not self.batch_process_basedir:
            raise ValueError("--batch-process-basedir must be set when using --batch-dataset")
        if self.adjust_pelvis_orientation: assert self.ref_frame == "world"
        assert self.stride == 1

        model = self.get_model_in_eval()

        if self.batch_dataset is not None:
            self._run_batch(model)
        else:  # single trial eval
            resample_err_log = open(os.path.join(self.report_basedir, "potential_resample_errs.txt"), "a")
            err_data = self._process_osim_trial(model, osim_model_path, grf_data_path, full_ik_path, trial_name, self.activity_type, self.report_basedir, first_target_timestamp, subject_mass, vel_feats_cutoff=vel_feats_cutoff, acc_feats_cutoff=acc_feats_cutoff, filter_preds_cutoff=filter_preds_cutoff, t_start=t_start, t_end=t_end, resample_err_log=resample_err_log, id_cutoff=id_cutoff, num_decimals_round_grf=self.num_decimals_round_grf)
            if self.calc_error: self._eval_osim_calc_err(self.report_basedir, trial_name, err_data)
            