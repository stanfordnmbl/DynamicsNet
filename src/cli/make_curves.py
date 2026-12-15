import os
import torch
import argparse
from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
from numpy import ndarray
from typing import List, Dict

from data.AddBiomechanicsDataset import AddBiomechanicsDataset, OutputDataKeys, InputDataKeys, SkeletonNames
from cli.abstract_command import AbstractCommand
from loss.BaseLossEvaluator import BaseLossEvaluator


# # # PLOTTING CONSTANTS # # #
PRED_COLOR_IPSI = "#B23537"
PRED_COLOR_CONTRA = "blue"
TRUE_COLOR = "gray"
MEAN_PLOT_LINEWIDTH = 2
# # # # # # # # # # # # # # #

# # # HELPERS FOR PLOTTING # # #
def make_aggregate_curve_plots(all_grf_true: ndarray, all_grf_pred: ndarray, outdir: str, figname: str, plot_mean: bool = True, true_linestyle = '-', true_color = TRUE_COLOR, pred_linestyle = '-', pred_color = PRED_COLOR_IPSI, figsize = (6,6), add_legend = False, yaxis_tick_increment: float = None):
    plt.figure(figsize=figsize)
    if (all_grf_true is not None) and (all_grf_pred is not None): assert all_grf_true.shape[0] == all_grf_pred.shape[0]
    if all_grf_true is not None and all_grf_true.shape[0] > 1: assert all_grf_true.shape[-1] == 101  # interp to stance phase
    if all_grf_pred is not None and all_grf_pred.shape[0] > 1: assert all_grf_pred.shape[-1] == 101  

    if plot_mean:
        percent_stance = np.linspace(0, 100, 101)
        if all_grf_pred is not None:
            mean_pred = np.mean(all_grf_pred, axis=0)
            std_pred = np.std(all_grf_pred, axis=0)
            plt.plot(percent_stance, mean_pred, linestyle = pred_linestyle, color = pred_color, label='pred', linewidth=MEAN_PLOT_LINEWIDTH)
            if all_grf_pred.shape[0] > 1: plt.fill_between(percent_stance, mean_pred - std_pred, mean_pred + std_pred, alpha = 0.25, color = pred_color)
        if all_grf_true is not None:
            mean_true = np.mean(all_grf_true, axis=0)
            std_true = np.std(all_grf_true, axis=0)
            plt.plot(percent_stance, mean_true, linestyle = true_linestyle, color = true_color, label='true', linewidth=MEAN_PLOT_LINEWIDTH)
            if all_grf_true.shape[0] > 1: plt.fill_between(percent_stance, mean_true - std_true, mean_true + std_true, alpha = 0.25, color = true_color)
        
    else:  # plot predictions for individual steps
        if all_grf_true is not None:
            plt.plot(all_grf_true.T, color = true_color, alpha=0.2)
        elif all_grf_pred is not None:
            plt.plot(all_grf_pred.T, color = pred_color, alpha=0.2)
        else:
            raise ValueError("If not plotting mean, only can plot individual plots for true or preds")
    
    if not((all_grf_true is not None and all_grf_true.shape[0] > 1) or (all_grf_pred is not None and all_grf_pred.shape[0] > 1)):
        plt.xlabel('num frames', fontsize=18)
    #plt.ylabel('force (BW)')
    #plt.ylim(bottom=0.0)
    #ymin, ymax = plt.gca().get_ylim()
    #plt.yticks(np.linspace(ymin, ymax, 4))
    plt.tick_params(axis='both', which='major', labelsize=24)
    plt.xticks([0, 50, 100])
    #plt.tight_layout()
    if add_legend:
        plt.legend(fontsize=18)
    ax = plt.gca()
    if yaxis_tick_increment is not None: ax.yaxis.set_major_locator(MultipleLocator(yaxis_tick_increment))
    os.makedirs(outdir, exist_ok=True)
    plt.savefig(os.path.join(outdir, figname), bbox_inches='tight', dpi=300)
    plt.close()


def get_cop_x_z_stats(all_cop_true: np.ndarray, all_cop_pred: np.ndarray):
    data_dict = {"true_x": all_cop_true[..., 0], "true_z": all_cop_true[..., 2], "pred_x": all_cop_pred[..., 0], "pred_z": all_cop_pred[..., 2]}
    out_dict = {stat: {out: {} for out in ["true", "pred"]} for stat in ["mean", "std"]}
    for output_type in ["true", "pred"]:
        for coord in ["x", "z"]:
            arr = data_dict[f"{output_type}_{coord}"]
            out_dict["mean"][output_type][coord] = np.mean(arr, axis=0)
            out_dict["std"][output_type][coord] = np.std(arr, axis=0)
    return out_dict


def make_cop_time_plots(all_cop_true: np.ndarray, all_cop_pred: np.ndarray, outdir: str, figname: str,
                        pred_color=PRED_COLOR_IPSI, true_color=TRUE_COLOR, figsize=(6, 4), plot_mean=True, add_legend=False, ylim=None, ml_ylim=None, ml_tick_increment=None):
    """
    Plot CoP A-P and M-L components vs percent stance.
    - If plot_mean=True: plots mean ± std over all steps.
    - If plot_mean=False: plots each step individually (faint lines).
    Args:
        all_cop_true, all_cop_pred: arrays of shape (num_steps, 101, 3)
    """
    percent_stance = np.linspace(0, 100, 101)
    components = {"ant-post": 0, "medio-lat": 2}

    for component, idx in components.items():
        true = all_cop_true[..., idx] if all_cop_true is not None else None
        pred = all_cop_pred[..., idx] if all_cop_pred is not None else None

        fig, ax = plt.subplots(figsize=figsize)

        if plot_mean:
            # Compute mean ± std across steps
            mean_true, std_true = np.mean(true, axis=0), np.std(true, axis=0)
            mean_pred, std_pred = np.mean(pred, axis=0), np.std(pred, axis=0)

            ax.plot(percent_stance, mean_true, color=true_color, linestyle="--", label="true", linewidth=MEAN_PLOT_LINEWIDTH)
            ax.fill_between(percent_stance, mean_true - std_true, mean_true + std_true, color=true_color, alpha=0.25)
            ax.plot(percent_stance, mean_pred, color=pred_color, label="pred", linewidth=MEAN_PLOT_LINEWIDTH)
            ax.fill_between(percent_stance, mean_pred - std_pred, mean_pred + std_pred, color=pred_color, alpha=0.25)
        else:
            # Plot each step individually
            if true is not None: ax.plot(percent_stance, true.T, color=true_color, alpha=0.25)
            if pred is not None: ax.plot(percent_stance, pred.T, color=pred_color, alpha=0.25)

        #ax.set_xlabel("Percent stance phase", fontsize=16)
        #ax.set_ylabel(f"CoP {component} (cm)", fontsize=16)
        title_type = "Mean" if plot_mean else "Individual"
        #ax.set_title(f"{title_type} CoP {component} trajectory vs. time", fontsize=16)
        if plot_mean and component == "ant-post" and ylim is not None: ax.set_ylim(ylim)
        if plot_mean and component == "medio-lat":
            if ml_ylim is not None:
                ax.set_ylim(ml_ylim)
            if ml_tick_increment is not None:
                ax.yaxis.set_major_locator(MultipleLocator(ml_tick_increment))
        ax.tick_params(axis="both", labelsize=20)
        ax.set_xticks([0, 50, 100])
        if plot_mean and add_legend:
            ax.legend(fontsize=12, frameon=False)
        #ax.grid(alpha=0.3)
        plt.tight_layout()

        os.makedirs(outdir, exist_ok=True)
        plt.savefig(os.path.join(outdir, f"{figname}_{component}.png"), bbox_inches='tight', dpi=300)
        plt.close(fig)


def compute_shared_cop_limits(right, left, buffer_ratio=0.05):
    """Compute shared CoP A–P time limits with safety against empty data."""
    def concat_safe(*arrays):
        arr = np.concatenate([a for a in arrays if a is not None and a.size > 0]) if any(a.size for a in arrays if a is not None) else np.array([])
        return arr if arr.size else np.array([0.0])

    def limits(arr):
        lo, hi = np.nanmin(arr), np.nanmax(arr)
        span = max(hi - lo, 1e-6)
        buf = span * buffer_ratio
        return lo - buf, hi + buf

    # Time A–P limits (mean ± std)
    ap = concat_safe(
        *(stats["mean"][k]["x"] + s * stats["std"][k]["x"]
          for stats in [right, left] for k in ["true", "pred"] for s in [-1, 1])
    )
    shared_ap_ylim = limits(ap)
    return shared_ap_ylim


def compute_cop_ml_limits_same_scale(right, left, tick_increment=2.0, buffer_ratio=0.05):
    """
    Compute separate M-L CoP y-limits for right and left,
    but force both axes to have the same total span.
    """

    def get_limits(stats):
        vals = np.concatenate([
            stats["mean"]["true"]["z"] - stats["std"]["true"]["z"],
            stats["mean"]["true"]["z"] + stats["std"]["true"]["z"],
            stats["mean"]["pred"]["z"] - stats["std"]["pred"]["z"],
            stats["mean"]["pred"]["z"] + stats["std"]["pred"]["z"],
        ])

        lo = np.nanmin(vals)
        hi = np.nanmax(vals)

        span = hi - lo
        buffer = span * buffer_ratio

        return lo - buffer, hi + buffer

    right_lo, right_hi = get_limits(right)
    left_lo, left_hi = get_limits(left)

    # Same total range for both plots
    common_span = max(right_hi - right_lo, left_hi - left_lo)

    # Round span up so it is an integer number of tick increments
    common_span = np.ceil(common_span / tick_increment) * tick_increment

    def centered_limits(lo, hi):
        center = (lo + hi) / 2
        return (
            center - common_span / 2,
            center + common_span / 2,
        )

    return centered_limits(right_lo, right_hi), centered_limits(left_lo, left_hi)



class MakeCurvesCommand(AbstractCommand):
    def __init__(self):
        super().__init__()

    def register_subcommand(self, subparsers: argparse._SubParsersAction):
        subparser = subparsers.add_parser('make-curves', help='Plot measurements vs predictions.')

        subparser.add_argument('--dataset-home', type=str, default='../data',
                               help='The path to the AddBiomechanics dataset, base files (.b3d, activity classification dict .npy, scaled model .osim). This should have the same sub-structure as feats_dataset_home.')
        subparser.add_argument('--feats-dataset-home', type=str, default=None,
                               help='The path to the AddBiomechanics dataset, .h5 files containing pre-computed features. This should have the same sub-structure as dataset_home.')
        subparser.add_argument('--model-type', type=str, default='feedforward-reg-and-class', choices=['analytical', 'feedforward-reg-and-class', 'feedforward-reg-and-class-autoreg', 'groundlink', 'transformer', 'lstm', 'spl', 'basic-spl', 'zmp-spl', 'tcn', 'gnn'], help='The model to train.')
        subparser.add_argument('--output-data-format', type=str, default='all_frames', choices=['all_frames', 'last_frame'], 
                               help='Output for all frames in a window or only the last frame.')
        subparser.add_argument('--device', type=str, default='cpu', help='Where to run the code, either cpu or gpu.')
        subparser.add_argument('--checkpoint-dir', type=str, default='../checkpoints',
                               help='The path to a model checkpoint to load. Also, starts from the '
                                    'latest checkpoint in this directory.')
        subparser.add_argument('--geometry-folder', type=str, default=None,
                               help='Path to the Geometry folder with bone mesh data.')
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
        subparser.add_argument('--node-type', type=str,
                               default='mlp', choices=['mlp', 'lstm'],
                               help='For SPL model, the architecture of each node.')
        subparser.add_argument('--total-loads-node-type', type=str,
                               default='mlp', choices=['mlp', 'lstm', 'tcn'],
                               help='For SPL model, the architecture of the total loads nodes.')
        subparser.add_argument('--use-intermed-supervision', action='store_true', help='Whether to use intermediate supervision in SPL-based models.')
        subparser.add_argument('--gnn-add-lstm', action='store_true', help='Whether to add LSTM after GNN layers or not (if using GNN model).')
        subparser.add_argument('--only-activity', type=str, default='', choices=['transition_stop', 'sit-to-stand', 'transition_start', 'walking_ramp', 'jump_squatjump', 'running_treadmill', 'running', 'lunge', 'squat', 'jump_dropjump', 'standing', 'walking_treadmill', 'walking_overground', 'walking', 'stairs_descent', 'jump', 'standing_singlesupport', 'stairs_climb', 'stairs', 'other'],
                               help='Only this activity type will be selected.')
        subparser.add_argument('--only-datasets', type=str, nargs='+', default=None, help="Only trials from these dataset(s) will be selected.")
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
        subparser.add_argument('--not-predict-contact', action='store_true',
                               help="Whether to remove predicting contact classification (and use for GRF scaliing).")
        subparser.add_argument('--cop-frame', type=str, default='ref_frame', choices=['body', 'ref_frame'],
                               help='Frame to predict CoPs in. If ref_frame, frame will be the same as --ref-frame param.')
        
        subparser.add_argument('--first-foot-stance', action='store_true',
                               help='Whether to analyze only for stance phase (on first foot, usually the right) or not.')
        subparser.add_argument('--second-foot-stance', action='store_true',
                               help='Whether to analyze only for stance phase (on second foot, usually the left) or not.')
        subparser.add_argument('--plot-both-feet-as-main', action='store_true',
                               help='Whether to plot both feet within main GRF curves or not. Relevant for double-leg activities like squats.')
        subparser.add_argument('--cop-ipsi-contra-plots-same-axes', action='store_true',
                               help='Whether to make CoP time plots for ispi- and contralateral sides have the same axis limits, like how right/left ipsi plots do.')
        subparser.add_argument('--only-trial', type=str, default='',
                               help='Only include this specific trial name substring (i.e., all trials containing the substring) in the loaded dataset.')
        
        subparser.add_argument('--wandb-run-name', type=str, help='The name of the run on wandb for tracking.')
        subparser.add_argument('--report-basedir', type=str, help='Base directory for saving results to. Will append the wandb-run-name.')

        subparser.add_argument('--plot-window-inputs', action='store_true',
                               help='Whether to plot input features for each window or not.')
        subparser.add_argument('--plot-aggregate-inputs', action='store_true',
                               help='Whether to plot input features over all valid steps or not.')
        subparser.add_argument('--save-plot-data', action='store_true')
        subparser.add_argument('--dataset-window-method', type=str, default='exclude_first_last', choices=['exclude_first_two_last', 'exclude_first_last', 'exclude_last', 'exclude_none'], help="When constructing dataset windows, whether to exclude the first/last frame of a trial (due to GRF = 0 issue in AddB Dataset for training, but not needed if using other data)")
        subparser.add_argument('--window-last-frame', action='store_true', help='Whether to only check if the last frame of a given window is "valid" (passed cleaning criteria and has valid GRF measurement) or not when making windows in dataloader.')
        
        subparser.add_argument("--plot-id", action='store_true', help='Whether to plot ID results or not.')

        subparser.add_argument('--batch-size', type=int, default=512,
                               help='The batch size to use when batch eval-ing the model.')
        

    def run(self, args: argparse.Namespace):
        if 'command' in args and args.command != 'make-curves':
            return False
        
        dataset_home: str = args.dataset_home
        feats_dataset_home: str = args.feats_dataset_home
        if feats_dataset_home is None:
            feats_dataset_home = dataset_home

        dataset_path = os.path.abspath(os.path.join(dataset_home, 'test'))
        feats_dataset_path = os.path.abspath(os.path.join(feats_dataset_home, 'test'))

        model_type: str = args.model_type
        output_data_format: str = args.output_data_format
        device: str = args.device
        if device == 'gpu':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using {device} for making curve plots...")
        checkpoint_dir: str = args.checkpoint_dir
        if len(checkpoint_dir) > 0:
            checkpoint_dir: str = os.path.join(os.path.abspath(checkpoint_dir), model_type)
        geometry = self.ensure_geometry(args.geometry_folder)
        history_len: int = args.history_len
        autoreg_history_len: int = args.autoreg_history_len
        root_history_len: int = 5
        stride: int = args.stride
        hidden_dims: List[int] = args.hidden_dims
        std_output_size: int = args.std_output_size
        batchnorm: bool = args.batchnorm
        layernorm: bool = args.layernorm
        activation: str = args.activation
        short: bool = args.short
        output_history_as_inputs: bool = args.output_history_as_inputs
        output_history_noise: bool = args.output_history_noise
        com_physics_as_inputs: bool = args.com_physics_as_inputs
        wbam_as_inputs: bool = args.wbam_as_inputs
        zmp_as_inputs: bool = args.zmp_as_inputs
        root_history_as_inputs: bool = args.root_history_as_inputs
        tau_as_outputs: bool = args.tau_as_outputs
        node_type: str = args.node_type
        total_loads_node_type: str = args.total_loads_node_type
        use_intermed_supervision: bool = args.use_intermed_supervision
        gnn_add_lstm: bool = args.gnn_add_lstm
        only_activity: str = args.only_activity
        only_datasets: List[str] = args.only_datasets
        seed: int = args.seed
        ref_frame: str = args.ref_frame
        normalize_inputs: bool = args.normalize_inputs
        normalize_outputs: bool = args.normalize_outputs
        gnn_adaptive: bool = args.gnn_adaptive
        ik_dofs_to_remove: List[str] = args.ik_dofs_to_remove
        ik_types_to_use: List[str] = args.ik_types_to_use
        mask_zmp_feats: bool = args.mask_zmp_feats

        constrain_cop: bool = not(args.not_constrain_cop)
        predict_contact: bool = not(args.not_predict_contact)
        cop_frame: str = args.cop_frame
        
        first_foot_stance: bool = args.first_foot_stance
        second_foot_stance: bool = args.second_foot_stance
        plot_both_feet_as_main: bool = args.plot_both_feet_as_main
        cop_ipsi_contra_plots_same_axes: bool = args.cop_ipsi_contra_plots_same_axes
        only_trial: str = args.only_trial

        wandb_run_name: str = args.wandb_run_name
        report_basedir: str = args.report_basedir

        plot_window_inputs: bool = args.plot_window_inputs
        plot_aggregate_inputs: bool = args.plot_aggregate_inputs
        save_plot_data: bool = args.save_plot_data
        dataset_window_method: str = args.dataset_window_method
        window_last_frame: bool = args.window_last_frame

        plot_id: bool = args.plot_id
        batch_size: int = args.batch_size

        assert output_data_format == "last_frame"
        assert normalize_outputs == False  # could be implemented later

        num_output_frames = history_len if output_data_format == "all_frames" else 1

        # Load dataset
        test_dataset = AddBiomechanicsDataset(dataset_path, feats_dataset_path, history_len, device=torch.device("cpu"), stride=stride, output_data_format=output_data_format,
                                                geometry_folder=geometry, testing_with_short_dataset=short, output_history_as_inputs=output_history_as_inputs, 
                                                output_history_noise=output_history_noise, is_training=False, only_activity=only_activity, ref_frame=ref_frame, 
                                                use_intermed_supervision=use_intermed_supervision, normalize_inputs=normalize_inputs, normalize_outputs=normalize_outputs, mask_zmp_feats=mask_zmp_feats,
                                                first_foot_stance=first_foot_stance, second_foot_stance=second_foot_stance, only_trial=only_trial, dataset_window_method=dataset_window_method, window_last_frame=window_last_frame, only_datasets=only_datasets)
        
        # Load trained model
        model = self.get_model(test_dataset.num_dofs,
                               test_dataset.num_joints,
                               model_type,
                               history_len=history_len,
                               stride=stride,
                               hidden_dims=hidden_dims,
                               std_output_size=std_output_size,
                               activation=activation,
                               batchnorm=batchnorm,
                               layernorm=layernorm,
                               dropout_prob=0.0,
                               root_history_len=root_history_len,
                               output_data_format=output_data_format,
                               device=device,
                               filter_cop=False,
                               constrain_cop=constrain_cop,
                               cop_frame=cop_frame,
                               predict_contact=predict_contact,
                               output_history_as_inputs=output_history_as_inputs,
                               com_physics_as_inputs=com_physics_as_inputs,
                               wbam_as_inputs=wbam_as_inputs,
                               zmp_as_inputs=zmp_as_inputs,
                               root_history_as_inputs=root_history_as_inputs,
                               tau_as_outputs=tau_as_outputs,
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

        
        # For plotting inputs:
        if not plot_aggregate_inputs:
            plot_input_keys = []
        else:
            plot_input_keys = [InputDataKeys.POS, InputDataKeys.VEL, InputDataKeys.ACC, InputDataKeys.JOINT_CENTERS,
                            InputDataKeys.ROOT_LINEAR_VEL, InputDataKeys.ROOT_ANGULAR_VEL, InputDataKeys.ROOT_LINEAR_ACC, InputDataKeys.ROOT_ANGULAR_ACC,
                            InputDataKeys.HEEL_POS, InputDataKeys.HEEL_VEL, InputDataKeys.TOES_POS, InputDataKeys.TOES_VEL
                            ]
            if com_physics_as_inputs:
                plot_input_keys = plot_input_keys + [InputDataKeys.COM_ACC_KIN, InputDataKeys.COM_POS_KIN]
            if wbam_as_inputs:
                plot_input_keys = plot_input_keys + [InputDataKeys.WHOLE_BODY_ANGULAR_MOMENTUM]
            if zmp_as_inputs:
                plot_input_keys = plot_input_keys + [InputDataKeys.F_ZMP, InputDataKeys.M_ZMP, InputDataKeys.R_ZMP]

        # For storing output data in right order
        all_grf_data = defaultdict(lambda: {"grf_true": [], "grf_pred": [], "cop_true": [], "cop_pred": [], **{key: [] for key in (["tau_true", "tau_pred"] if plot_id else [])}, **{key: [] for key in plot_input_keys}})
        cop_key = OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME if cop_frame == "body" else OutputDataKeys.GROUND_CONTACT_COPS
        total_num_stance_frames = len(test_dataset)
        output_types = ["grf", "cop"] + (["tau"] if plot_id else [])
        
        # Iterate through dataset, corresponding to each valid stance phase frame, and aggregate measured and predicted GRF (and input feats) for valid stance phases
        # Construct batches for batch evaluation on model
        with torch.no_grad():
            model.eval()
            for batch_start in range(0, total_num_stance_frames, batch_size):
                batch_end = min(batch_start + batch_size, total_num_stance_frames)
                batch = [test_dataset[i] for i in range(batch_start, batch_end)]
                (inputs_list, labels_list, subject_ixs, trial_names, _, _, feet, stance_nums, subject_masses, _,) = zip(*batch)
                # Stack individual windows into a batch
                inputs = {feat: torch.stack([x[feat] for x in inputs_list], dim=0).to(device, non_blocking=True) for feat in inputs_list[0]}
                labels = {feat: torch.stack([x[feat] for x in labels_list], dim=0) for feat in labels_list[0]}

                # Make predictions on this batch
                outputs = model(inputs)
                # Move to CPU
                inputs = {feat: data.cpu() for feat, data in inputs.items()}
                outputs = {feat: data.cpu() for feat, data in outputs.items()}
                labels = {feat: data.cpu() for feat, data in labels.items()}

                # Contact masking for GRF and CoP (if applicable)
                if predict_contact:
                    full_predicted_contact_mask = BaseLossEvaluator.make_full_contact_mask(outputs[OutputDataKeys.CONTACT])
                    outputs[OutputDataKeys.GROUND_CONTACT_FORCES] = outputs[OutputDataKeys.GROUND_CONTACT_FORCES] * full_predicted_contact_mask
                    outputs[cop_key] = outputs[cop_key] * full_predicted_contact_mask
                    outputs[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT] = outputs[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT] * full_predicted_contact_mask
                pred_grf = outputs[OutputDataKeys.GROUND_CONTACT_FORCES]
                pred_cop = outputs[cop_key]
                true_grf = labels[OutputDataKeys.GROUND_CONTACT_FORCES]
                true_cop = labels[cop_key]

                # Preserve each window's stance identity
                for b in range(len(batch)):
                    subject_ix = subject_ixs[b]
                    trial_name = trial_names[b]
                    foot = feet[b]
                    stance_num = stance_nums[b]
                    subject_mass = subject_masses[b]

                    if plot_window_inputs:  # Input features analysis for key features on each eval window
                        root_linear_acc = inputs[InputDataKeys.ROOT_LINEAR_ACC][b:b+1].numpy()
                        com_acc = inputs[InputDataKeys.COM_ACC_KIN][b:b+1].numpy()
                        F_zmp = inputs[InputDataKeys.F_ZMP][b:b+1].numpy()
                        total_grf = labels[OutputDataKeys.GROUND_CONTACT_FORCES][b:b+1].numpy()
                        plt.figure()
                        plt.plot(np.linalg.norm(root_linear_acc.reshape(root_linear_acc.shape[1], root_linear_acc.shape[2]), axis=-1), label='root linear acc')
                        plt.plot(np.linalg.norm(com_acc.reshape(root_linear_acc.shape[1], root_linear_acc.shape[2]), axis=-1), label='com acc')
                        plt.plot(np.linalg.norm(F_zmp.reshape(root_linear_acc.shape[1], root_linear_acc.shape[2]), axis=-1), label='F_zmp')
                        plt.scatter(50, np.linalg.norm(total_grf[:, :, 0:3]+total_grf[:, :, 3:6]))
                        plt.legend()
                        plt.title("input feats")
                        plt.show()

                    if plot_id:  # NOTE: obsolete, implement osim-based ID
                        # Calculate joint torque predictions via ID, and store joint torque labels
                        tau_true = labels[OutputDataKeys.TAU][b:b+1] # in units of Nm/kg
                        skel = test_dataset.skeletons[subject_ix]
                        contact_bodies = test_dataset.skeletons_contact_bodies[subject_ix]
                        tau_pred = torch.zeros_like(tau_true)
                        for frame in range(num_output_frames):
                            tau_pred_curr_frame = BaseLossEvaluator.compute_tau_pred(b, frame, num_output_frames, skel, inputs, outputs, contact_bodies, 
                                                                                outputs[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT], False, False, None, None)
                            tau_pred[0, frame, :] = torch.from_numpy(tau_pred_curr_frame).float()
                        tau_pred = tau_pred / subject_mass  # to units of Nm/kg

                    # Store labels and predictions
                    assert true_grf.shape == outputs[OutputDataKeys.GROUND_CONTACT_FORCES].shape
                    assert true_cop.shape == outputs[cop_key].shape
                    step_id = (subject_ix, trial_name, foot, stance_num)
                    all_grf_data[step_id]["grf_true"].append(true_grf[b:b+1])
                    all_grf_data[step_id]["grf_pred"].append(pred_grf[b:b+1])
                    all_grf_data[step_id]["cop_true"].append(true_cop[b:b+1])
                    all_grf_data[step_id]["cop_pred"].append(pred_cop[b:b+1])
                    if plot_id:
                        all_grf_data[step_id]["tau_true"].append(tau_true)
                        all_grf_data[step_id]["tau_pred"].append(tau_pred)
                
                    # Store input features
                    # only last frame of inputs to align with GRF data
                    for key in plot_input_keys:
                        all_grf_data[step_id][key].append(inputs[key][b:b+1, -1, :])

                print(f"Finished aggregating windows {batch_end} of {total_num_stance_frames}...")


        # Once aggregated all predictions for each step in given dataset, calculate errors and make plots (interpolated to percent stance phase)
        total_num_steps = len(all_grf_data)
        num_plot_frames = 101  # interpolate to percent stance
        percent_stance = np.linspace(0, 100, 101)  # one data point for each percent of stance

        # For interpolating to stance phase and plotting:
        num_tau_dofs = {
            "ipsi":   len([n for n in SkeletonNames.DOF_NAMES if n.endswith("_r")]),
            "contra": len([n for n in SkeletonNames.DOF_NAMES if n.endswith("_l")]),
            "pelvis": 6,
            "lumbar": 3,
        }
        combined_stance_data_dict = {
            output_type: {
                measure_type: {
                    side: (
                        np.zeros((total_num_steps, num_plot_frames, 3))
                        if output_type in ["grf", "cop"]
                        else np.zeros((total_num_steps, num_plot_frames, num_tau_dofs.get(side, 0)))
                    )
                    for side in (["ipsi", "contra"] if output_type in ["grf", "cop"] else ["ipsi", "contra", "pelvis", "lumbar"])
                }
                for measure_type in ["true", "pred"]
            }
            for output_type in output_types
        }
        
        # For calculating errors:
        all_frames_dict = {
            output_type: {
                measure_type: {
                    side: []
                    for side in (["ipsi", "contra"] if output_type in ["grf", "cop"] else ["ipsi", "contra", "pelvis", "lumbar"])
                }
                for measure_type in ["true", "pred"]
            }
            for output_type in output_types
            }
        
        # For plotting input feats:
        num_addb_dofs = len(SkeletonNames.DOF_NAMES)
        num_addb_joints = len(SkeletonNames.JOINT_NAMES)
        plot_inputs_dict: Dict[str, ndarray] = {}
        if plot_aggregate_inputs:
            plot_inputs_dict[InputDataKeys.POS] = np.zeros((total_num_steps, num_plot_frames, num_addb_dofs))
            plot_inputs_dict[InputDataKeys.VEL] = np.zeros((total_num_steps, num_plot_frames, num_addb_dofs))
            plot_inputs_dict[InputDataKeys.ACC] = np.zeros((total_num_steps, num_plot_frames, num_addb_dofs))
            plot_inputs_dict[InputDataKeys.ROOT_LINEAR_VEL] = np.zeros((total_num_steps, num_plot_frames, 3))
            plot_inputs_dict[InputDataKeys.ROOT_ANGULAR_VEL] = np.zeros((total_num_steps, num_plot_frames, 3))
            plot_inputs_dict[InputDataKeys.ROOT_LINEAR_ACC] = np.zeros((total_num_steps, num_plot_frames, 3))
            plot_inputs_dict[InputDataKeys.ROOT_ANGULAR_ACC] = np.zeros((total_num_steps, num_plot_frames, 3))
            plot_inputs_dict[InputDataKeys.JOINT_CENTERS] = np.zeros((total_num_steps, num_plot_frames, num_addb_joints*3))
            plot_inputs_dict[InputDataKeys.HEEL_POS] = np.zeros((total_num_steps, num_plot_frames, 6))
            plot_inputs_dict[InputDataKeys.HEEL_VEL] = np.zeros((total_num_steps, num_plot_frames, 6))
            plot_inputs_dict[InputDataKeys.TOES_POS] = np.zeros((total_num_steps, num_plot_frames, 6))
            plot_inputs_dict[InputDataKeys.TOES_VEL] = np.zeros((total_num_steps, num_plot_frames, 6))
            plot_inputs_dict[InputDataKeys.COM_ACC_KIN] = np.zeros((total_num_steps, num_plot_frames, 3))
            plot_inputs_dict[InputDataKeys.COM_POS_KIN] = np.zeros((total_num_steps, num_plot_frames, 3))
            plot_inputs_dict[InputDataKeys.WHOLE_BODY_ANGULAR_MOMENTUM] = np.zeros((total_num_steps, num_plot_frames, 3))
            plot_inputs_dict[InputDataKeys.F_ZMP] = np.zeros((total_num_steps, num_plot_frames, 3))
            plot_inputs_dict[InputDataKeys.M_ZMP] = np.zeros((total_num_steps, num_plot_frames, 3))
            plot_inputs_dict[InputDataKeys.R_ZMP] = np.zeros((total_num_steps, num_plot_frames, 3))

        # Log how many steps are from right vs. left foots
        total_num_right_steps, total_num_left_steps = 0, 0

        # Combine the data for each step into one matrix
        for step, (step_id, data_dict) in enumerate(all_grf_data.items()):
            assert len(data_dict["grf_true"]) > 1, f"Step {step_id} has only {len(data_dict['grf_true'])} frame(s)"
            grf_true_both_feet = torch.stack(data_dict["grf_true"], dim=0).squeeze().numpy()  # final shape: num frames in step x 6 (3 coords per foot)
            grf_pred_both_feet = torch.stack(data_dict["grf_pred"], dim=0).squeeze().numpy()
            cop_true_both_feet = torch.stack(data_dict["cop_true"], dim=0).squeeze().numpy()
            cop_pred_both_feet = torch.stack(data_dict["cop_pred"], dim=0).squeeze().numpy()
            if plot_id:
                tau_true = torch.stack(data_dict["tau_true"], dim=0).squeeze().numpy()
                tau_pred = torch.stack(data_dict["tau_pred"], dim=0).squeeze().numpy()
            step_num_frames = grf_true_both_feet.shape[0]
            print(f"num frames in current step {step}: {step_num_frames}")
            orig_percent = np.linspace(0, 100, step_num_frames)

            # Only use GRF and CoP data for relevant foot for current stance phase based on labeled foot assignment
            right_slice, left_slice = slice(0, 3), slice(3, 6)
            if step_id[2] == 0:  # right stance
                foot_slice, foot_slice_contra = (right_slice, left_slice) if first_foot_stance else (left_slice, right_slice)
                total_num_right_steps += 1
            elif step_id[2] == 1:  # left stance
                foot_slice, foot_slice_contra = (left_slice, right_slice) if second_foot_stance else (right_slice, left_slice)
                total_num_left_steps += 1
            else:  # what default to if step_id is invalid
                foot_slice, foot_slice_contra = right_slice, left_slice
            # Partition and put into right units
            slices = {"ipsi": foot_slice, "contra": foot_slice_contra}
            data = {}
            for side, sl in slices.items():
                data[f"grf_true_{side}"] = grf_true_both_feet[:, sl] / 9.81  # from N/kg to BW
                data[f"grf_pred_{side}"] = grf_pred_both_feet[:, sl] / 9.81
                data[f"cop_true_{side}"] = cop_true_both_feet[:, sl] * 100  # from m to cm
                data[f"cop_pred_{side}"] = cop_pred_both_feet[:, sl] * 100
            # Separate joint torques into ispi and contra sides:
            stance_side = "r" if step_id[2] in [0, None] else "l"
            ipsi_leg_dof_ixs, contra_leg_dof_ixs = [[i for i, n in enumerate(SkeletonNames.DOF_NAMES) if n.endswith(f"_{s}")]
                                                    for s in (stance_side, "l" if stance_side == "r" else "r")]
            if plot_id:
                for measure_type, curr_data in zip(["true", "pred"], [tau_true, tau_pred]):
                    data[f"tau_{measure_type}_ipsi"] = curr_data[:, ipsi_leg_dof_ixs]
                    data[f"tau_{measure_type}_contra"] = curr_data[:, contra_leg_dof_ixs]
                    data[f"tau_{measure_type}_pelvis"] = curr_data[:, 0:6]
                    data[f"tau_{measure_type}_lumbar"] = curr_data[:, 20:23]

            # Save all frames (and for later error calculation) and save interpolated too
            for output_type in ["grf", "cop"]:
                for measure_type in ["true", "pred"]:
                    for side in ["ipsi", "contra"]:
                        curr_data = data[f"{output_type}_{measure_type}_{side}"]
                        all_frames_dict[output_type][measure_type][side].append(curr_data)
                        target = combined_stance_data_dict[output_type][measure_type][side]
                        if num_plot_frames == 101:
                            for c in range(3):
                                target[step, :, c] = np.interp(percent_stance, orig_percent, curr_data[:, c])
                        else:
                            target[step, :, :] = curr_data
            if plot_id:  # Joint torques
                for measure_type in ["true", "pred"]:
                    for region in ["ipsi", "contra", "pelvis", "lumbar"]:
                        curr_data = data[f"tau_{measure_type}_{region}"]
                        all_frames_dict["tau"][measure_type][region].append(curr_data)
                        target = combined_stance_data_dict["tau"][measure_type][region]
                        if num_plot_frames == 101:
                            for c in range(target.shape[-1]):
                                target[step, :, c] = np.interp(percent_stance, orig_percent, curr_data[:, c])
                        else:
                            target[step, :, :] = curr_data

            # For input feats:
            for key in plot_input_keys:
                input_data = torch.stack(data_dict[key], dim=0).squeeze().numpy()
                if num_plot_frames == 101:
                    for c in range(plot_inputs_dict[key].shape[-1]):
                        plot_inputs_dict[key][step, :, c] = np.interp(percent_stance, np.linspace(0, 100, input_data[:, c].shape[0]), input_data[:, c])
                else:
                    plot_inputs_dict[key][step, :, :] = input_data

            print(f"Finished step processing for step number {step} of {total_num_steps}...")

    
        # # # # # OUTPUT RESULTS # # # # #
        outdir = os.path.join(report_basedir, wandb_run_name, "test")
        os.makedirs(outdir, exist_ok=True)

        region_to_dof_names = {
            "ipsi": ["hip_flexion_ipsi", "hip_adduction_ipsi", "hip_rotation_ipsi",
                      "knee_angle_ipsi", "ankle_angle_ipsi", "subtalar_angle_ipsi", "mtp_angle_ipsi"],
            "contra": ["hip_flexion_contra", "hip_adduction_contra", "hip_rotation_contra",
                      "knee_angle_contra", "ankle_angle_contra", "subtalar_angle_contra", "mtp_angle_contra"],
            "pelvis": SkeletonNames.DOF_NAMES[0:6],
            "lumbar": SkeletonNames.DOF_NAMES[20:23],
            "combined": ["hip_flexion", "hip_adduction", "hip_rotation",
                      "knee_angle", "ankle_angle", "subtalar_angle", "mtp_angle"]
            }

        # === COMPUTE ERRORS ===
        # Preserve raw per-step GRF data for relative-to-peak and peak metrics
        grf_step_data = {
            m: {s: all_frames_dict["grf"][m][s] for s in ["ipsi", "contra"]}
            for m in ["true", "pred"]}
        if plot_both_feet_as_main:
            for m in ["true", "pred"]:
                grf_step_data[m]["combined"] = grf_step_data[m]["ipsi"] + grf_step_data[m]["contra"]

        # Concatenate all step data together
        for o in output_types:
            for m in ["true", "pred"]:
                if o in ["grf", "cop"]: regions = ["ipsi", "contra"]
                elif o == "tau": regions = ["ipsi", "contra", "pelvis", "lumbar"]
                for r in regions:
                    arrs = all_frames_dict[o][m][r]
                    all_frames_dict[o][m][r] = np.concatenate(arrs, axis=0)

        # Calculate errors over ipsi and contra together
        # Also create interpolated combined stance/ROI data for plotting.
        if plot_both_feet_as_main:
            for o in output_types:
                for m in ["true", "pred"]:
                    ipsi, contra = all_frames_dict[o][m]["ipsi"], all_frames_dict[o][m]["contra"]
                    all_frames_dict[o][m]["combined"] = np.vstack([x for x in [ipsi, contra] if x.size])

                    ipsi_stance = combined_stance_data_dict[o][m]["ipsi"]
                    contra_stance = combined_stance_data_dict[o][m]["contra"]
                    combined_stance_data_dict[o][m]["combined"] = np.vstack([
                        x for x in [ipsi_stance, contra_stance] if x.size
                    ])

        error_log_path = os.path.join(outdir, f"{only_activity}_errors.txt")
        with open(error_log_path, "w") as f:
            f.write(f"TOTAL NUM STEPS: {total_num_steps}\n")
            f.write(f"TOTAL NUM RIGHT STEPS: {total_num_right_steps}\n")
            f.write(f"TOTAL NUM LEFT STEPS: {total_num_left_steps}\n\n")

            # --- GRF and CoP errors ---
            sides = ["ipsi", "contra"] + (["combined"] if plot_both_feet_as_main else [])
            for o, unit in zip(["grf", "cop"], ["%BW", "cm"]):
                for err in ["rmse", "mae"]:
                    for s in sides:
                        t = all_frames_dict[o]["true"].get(s, np.empty((0, 3)))
                        p = all_frames_dict[o]["pred"].get(s, np.empty((0, 3)))
                        if not t.size: continue
                        true_norm, pred_norm = np.linalg.norm(t, axis=-1), np.linalg.norm(p, axis=-1)
                        mag_err = self.calc_err_1d(true_norm, pred_norm, err)
                        l2_norm = np.linalg.norm(p - t, axis=-1)
                        l2_err = self.calc_err_1d(np.zeros_like(l2_norm), l2_norm, err)

                        if o == "grf":
                            # Normalize each raw frame's error by the true peak from its own stance/ROI
                            t_steps, p_steps = grf_step_data["true"][s], grf_step_data["pred"][s]
                            rel_norm_errs, rel_l2_errs = [], []
                            for t_step, p_step in zip(t_steps, p_steps):
                                true_norm_step = np.linalg.norm(t_step, axis=-1)
                                pred_norm_step = np.linalg.norm(p_step, axis=-1)
                                peak_true_norm = np.nanmax(true_norm_step)

                                if peak_true_norm > 0:
                                    rel_norm_errs.append((true_norm_step - pred_norm_step) / peak_true_norm)
                                    rel_l2_errs.append(np.linalg.norm(p_step - t_step, axis=-1) / peak_true_norm)
                                else:
                                    rel_norm_errs.append(np.full_like(true_norm_step, np.nan))
                                    rel_l2_errs.append(np.full_like(true_norm_step, np.nan))

                            rel_norm_err = np.concatenate(rel_norm_errs)
                            rel_l2_err = np.concatenate(rel_l2_errs)
                            rel_norm = self.calc_err_1d(np.zeros_like(rel_norm_err), rel_norm_err, err) * 100
                            rel_l2 = self.calc_err_1d(np.zeros_like(rel_l2_err), rel_l2_err, err) * 100

                            f.write(f"{o.upper()} {s.upper()} {err.upper()} (norm): {mag_err * 100:.3f} {unit} ({rel_norm:.3f}% peak force mag)\n")
                            f.write(f"{o.upper()} {s.upper()} {err.upper()} (L2): {l2_err * 100:.3f} {unit} ({rel_l2:.3f}% peak force mag)\n")
                        else:
                            f.write(f"{o.upper()} {s.upper()} {err.upper()} (norm): {mag_err:.3f} {unit}\n")
                            f.write(f"{o.upper()} {s.upper()} {err.upper()} (L2): {l2_err:.3f} {unit}\n")

                        for i, direction in enumerate(["ant-post", "vertical", "medio-lat"]):
                            ec = self.calc_err_1d(t[:, i], p[:, i], err)
                            if o == "grf":
                                rel_comp_errs = []
                                for t_step, p_step in zip(t_steps, p_steps):
                                    step_comp_peak = np.nanmax(np.abs(t_step[:, i]))
                                    comp_err = t_step[:, i] - p_step[:, i]
                                    rel_comp_errs.append(comp_err / step_comp_peak if step_comp_peak > 0 else np.full_like(comp_err, np.nan))
                                rel_comp_err = np.concatenate(rel_comp_errs)
                                rel_comp = self.calc_err_1d(np.zeros_like(rel_comp_err), rel_comp_err, err) * 100
                                f.write(f"\t{direction}: {ec * 100:.3f} {unit} ({rel_comp:.3f}% peak {direction} force)\n")
                            else:
                                f.write(f"\t{direction}: {ec:.3f} {unit}\n")

            # --- GRF peak errors over raw stance/ROI frames ---
            f.write("\nGRF PEAK ERRORS OVER STANCE/ROI:\n")
            for err in ["rmse", "mae"]:
                f.write(f"\t{err.upper()}:\n")
                for s in sides:
                    t_steps, p_steps = grf_step_data["true"][s], grf_step_data["pred"][s]
                    if not t_steps: continue

                    for label, true_peak, pred_peak in [
                        ("peak norm",
                         np.array([np.nanmax(np.linalg.norm(x, axis=-1)) for x in t_steps]),
                         np.array([np.nanmax(np.linalg.norm(x, axis=-1)) for x in p_steps])),
                        ("peak vertical",
                         np.array([np.nanmax(x[:, 1]) for x in t_steps]),
                         np.array([np.nanmax(x[:, 1]) for x in p_steps])),
                    ]:
                        # Absolute peak-value error in BW
                        e = self.calc_err_1d(true_peak, pred_peak, err)

                        # Signed bias in BW: negative = underpredicts peak
                        bias = np.nanmean(pred_peak - true_peak)

                        # Relative peak-value error:
                        # First compute true - pred peak error for each stance/ROI,
                        # then divide by that stance/ROI's true peak,
                        # then apply MAE/RMSE at the end.
                        rel_peak_err = np.divide(true_peak - pred_peak, true_peak,
                            out=np.full_like(true_peak, np.nan), where=true_peak > 0)
                        rel_peak = self.calc_err_1d(np.zeros_like(rel_peak_err), rel_peak_err, err) * 100

                        # Peak ratio: >1 means true peak > predicted peak, i.e. underprediction
                        peak_ratio = np.nanmean(np.divide(true_peak, pred_peak,
                                out=np.full_like(true_peak, np.nan), where=pred_peak > 0))

                        f.write(f"\t\tGRF {s.upper()} {label} error: "
                                f"{e * 100:.3f} %BW "
                                f"({rel_peak:.3f}% true {label}; "
                                f"true/pred {label}={peak_ratio:.3f}; "
                                f"bias={bias * 100:.3f} %BW)\n")
            
            if plot_id:
                # --- Joint torque (τ) errors ---
                for err in ["rmse", "mae"]:
                    f.write(f"\nJoint Torque {err.upper()} (Nm/kg):\n")
                    
                    for region in ["ipsi", "contra", "pelvis", "lumbar"] + (["combined"] if plot_both_feet_as_main else []):
                        t = all_frames_dict["tau"]["true"].get(region)
                        p = all_frames_dict["tau"]["pred"].get(region)
                        if t is None or not t.size:
                            continue

                        f.write(f"\t{region.upper()}:\n")

                        # Compute per-DOF errors and mean
                        tau_errs = np.array([self.calc_err_1d(t[:, i], p[:, i], err) for i in range(t.shape[-1])])
                        for name, val in zip(region_to_dof_names[region], tau_errs):
                            f.write(f"\t\t{name}: {val:.3f}\n")
                        f.write(f"\t\tMean of {region} region: {np.mean(tau_errs):.3f} Nm/kg\n")

                    # Global mean across all non-root DoFs (if available)
                    all_tau_true = np.hstack([all_frames_dict["tau"]["true"][r]
                                            for r in ["ipsi", "contra", "lumbar"]
                                            if all_frames_dict["tau"]["true"][r].size])
                    all_tau_pred = np.hstack([all_frames_dict["tau"]["pred"][r]
                                            for r in ["ipsi", "contra", "lumbar"]
                                            if all_frames_dict["tau"]["pred"][r].size])
                    if all_tau_true.size:
                        tau_errs_all = np.array([self.calc_err_1d(all_tau_true[:, i], all_tau_pred[:, i], err)
                                                for i in range(all_tau_true.shape[-1])])
                        f.write(f"\tGlobal mean (excluding root): {np.mean(tau_errs_all):.3f} Nm/kg\n")
        
        # === MAKE PLOTS ===
        #figsize = (6.4, 4.8)
        figsize=(6, 6)
        add_legend = False
        color_ipsi, color_contra = PRED_COLOR_IPSI, PRED_COLOR_IPSI

        # --- Plot GRF and CoP norm and components ---
        if cop_ipsi_contra_plots_same_axes:
            cop_stats_ipsi = get_cop_x_z_stats(combined_stance_data_dict["cop"]["true"]["ipsi"], combined_stance_data_dict["cop"]["pred"]["ipsi"])
            cop_stats_contra = get_cop_x_z_stats(combined_stance_data_dict["cop"]["true"]["contra"], combined_stance_data_dict["cop"]["pred"]["contra"])
            shared_ap_ylim_ic = compute_shared_cop_limits(cop_stats_ipsi, cop_stats_contra)
        else:
            shared_ap_ylim_ic = None
        
        for side, color in zip(["ipsi", "contra"] + (["combined"] if plot_both_feet_as_main else []), [color_ipsi, color_contra] + ([color_ipsi] if plot_both_feet_as_main else [])):
            
            # # # GRF # # #
            true = combined_stance_data_dict["grf"]["true"][side]
            pred = combined_stance_data_dict["grf"]["pred"][side]
            if not true.size:
                continue

            # Norm
            make_aggregate_curve_plots(
                np.linalg.norm(true, axis=-1),
                np.linalg.norm(pred, axis=-1),
                outdir, f"{only_activity}_grf_norm_{side}.png",
                true_linestyle="--", pred_color=color, figsize=figsize, add_legend=add_legend, yaxis_tick_increment=0.5
            )

            # Individual (no mean)
            make_aggregate_curve_plots(np.linalg.norm(true, axis=-1), None, outdir,
                f"{only_activity}_grf_norm_{side}_true_ind.png", plot_mean=False, figsize=figsize, add_legend=add_legend, yaxis_tick_increment=0.5)
            make_aggregate_curve_plots(None, np.linalg.norm(pred, axis=-1), outdir,
                f"{only_activity}_grf_norm_{side}_pred_ind.png", plot_mean=False, figsize=figsize, add_legend=add_legend, yaxis_tick_increment=0.5)

            # Each coordinate
            for i, direction in enumerate(["ant-post", "vertical", "medio-lat"]):
                make_aggregate_curve_plots(true[:, :, i], pred[:, :, i], outdir,
                    f"{only_activity}_grf_{direction}_{side}.png",
                    true_linestyle="--", pred_color=color, figsize=figsize, add_legend=add_legend, yaxis_tick_increment=0.5)
                make_aggregate_curve_plots(true[:, :, i], None, outdir,
                    f"{only_activity}_grf_{direction}_{side}_true_ind.png", plot_mean=False, add_legend=add_legend, yaxis_tick_increment=0.5)
                make_aggregate_curve_plots(None, pred[:, :, i], outdir,
                    f"{only_activity}_grf_{direction}_{side}_pred_ind.png", plot_mean=False, add_legend=add_legend, yaxis_tick_increment=0.5)
            
            # # # COP # # #
            true_cop = combined_stance_data_dict["cop"]["true"][side]
            pred_cop = combined_stance_data_dict["cop"]["pred"][side]
            if not true_cop.size:
                continue

            make_cop_time_plots(true_cop, pred_cop, outdir, f"{only_activity}_cop_time_{side}", pred_color=color, true_color=TRUE_COLOR, add_legend=add_legend, figsize=(3, 3), ylim=shared_ap_ylim_ic)
            # Individual trial time plots
            make_cop_time_plots(true_cop, None, outdir, f"{only_activity}_cop_time_{side}_true_ind", pred_color=color, true_color=TRUE_COLOR, plot_mean=False, add_legend=add_legend, figsize=(3, 3))
            make_cop_time_plots(None, pred_cop, outdir, f"{only_activity}_cop_time_{side}_pred_ind", pred_color=color, true_color=TRUE_COLOR, plot_mean=False, add_legend=add_legend, figsize=(3, 3))
        
        if plot_id:
            # --- Plot joint torques ---
            for region, color in zip(["ipsi", "contra", "pelvis", "lumbar"] + (["combined"] if plot_both_feet_as_main else []),
                [PRED_COLOR_IPSI, PRED_COLOR_CONTRA, PRED_COLOR_IPSI, PRED_COLOR_IPSI] + ([PRED_COLOR_IPSI] if plot_both_feet_as_main else [])):

                true_tau = combined_stance_data_dict["tau"]["true"][region]
                pred_tau = combined_stance_data_dict["tau"]["pred"][region]
                if not true_tau.size:
                    continue

                dof_names = region_to_dof_names.get(region, [f"DOF{i}" for i in range(true_tau.shape[-1])])

                for i, dof_name in enumerate(dof_names):
                    # Mean plots
                    make_aggregate_curve_plots(
                        true_tau[:, :, i], pred_tau[:, :, i],
                        outdir, f"{only_activity}_tau_{region}_{dof_name}.png",
                        true_linestyle="--", pred_color=color, figsize=figsize, add_legend=add_legend
                    )
                    # Individual plots
                    make_aggregate_curve_plots(true_tau[:, :, i], None, outdir,
                        f"{only_activity}_tau_{region}_{dof_name}_true_ind.png",
                        plot_mean=False, figsize=figsize, add_legend=add_legend)
                    make_aggregate_curve_plots(None, pred_tau[:, :, i], outdir,
                        f"{only_activity}_tau_{region}_{dof_name}_pred_ind.png",
                        plot_mean=False, figsize=figsize, add_legend=add_legend)

        # === COP PLOTS BY LEG FOR STANCE LEG (IPSI) ===
        cop_by_leg = {
            "right": {"true": [], "pred": []},
            "left":  {"true": [], "pred": []},
        }

        # Aggregate CoP data per stance leg
        for step, (step_id, _) in enumerate(all_grf_data.items()):
            side_key = "right" if step_id[2] == 0 else "left"
            cop_by_leg[side_key]["true"].append(combined_stance_data_dict["cop"]["true"]["ipsi"][step])
            cop_by_leg[side_key]["pred"].append(combined_stance_data_dict["cop"]["pred"]["ipsi"][step])

        # Convert to arrays
        for leg in ["right", "left"]:
            if len(cop_by_leg[leg]["true"]) > 0:
                cop_by_leg[leg]["true"] = np.stack(cop_by_leg[leg]["true"], axis=0)  # shape = num steps, 101, 3
                cop_by_leg[leg]["pred"] = np.stack(cop_by_leg[leg]["pred"], axis=0)
            else:
                cop_by_leg[leg]["true"] = np.empty((0, 101, 3))
                cop_by_leg[leg]["pred"] = np.empty((0, 101, 3))
        
        # Plot per-leg CoP plots
        cop_stats_right = (
            get_cop_x_z_stats(cop_by_leg["right"]["true"], cop_by_leg["right"]["pred"])
            if cop_by_leg["right"]["true"].size else None
        )
        cop_stats_left = (
            get_cop_x_z_stats(cop_by_leg["left"]["true"], cop_by_leg["left"]["pred"])
            if cop_by_leg["left"]["true"].size else None
        )

        # If only one leg is available, use its statistics for axis limits
        if cop_stats_right is None:
            cop_stats_right = cop_stats_left
        if cop_stats_left is None:
            cop_stats_left = cop_stats_right

        shared_ap_ylim = compute_shared_cop_limits(cop_stats_right, cop_stats_left)
        ml_tick_increment = 4.0 if only_activity == "walking" else 1.0
        right_ml_ylim, left_ml_ylim = compute_cop_ml_limits_same_scale(
            cop_stats_right, cop_stats_left, tick_increment=ml_tick_increment
        )
        
        for leg, color in zip(["right", "left"], [PRED_COLOR_IPSI, PRED_COLOR_IPSI]):
            if not cop_by_leg[leg]["true"].size:
                continue
    
            ml_ylim = right_ml_ylim if leg == "right" else left_ml_ylim
            
            make_cop_time_plots(
                cop_by_leg[leg]["true"], cop_by_leg[leg]["pred"],
                outdir, f"{only_activity}_cop_time_ipsi_{leg}",
                pred_color=color, true_color=TRUE_COLOR, add_legend=add_legend, figsize=(3, 3), ylim=shared_ap_ylim, ml_ylim=ml_ylim, ml_tick_increment=ml_tick_increment
            )


        # --- Plot input features ---
        if plot_aggregate_inputs:
            assert first_foot_stance != second_foot_stance, \
                "Plotting inputs requires only one stance at a time"

            for key in plot_input_keys:
                data = plot_inputs_dict[key]
                if key in [InputDataKeys.HEEL_POS, InputDataKeys.HEEL_VEL,
                        InputDataKeys.TOES_POS, InputDataKeys.TOES_VEL]:
                    continue  # handled later

                # 1D: dof-level
                if key in [InputDataKeys.POS, InputDataKeys.VEL, InputDataKeys.ACC]:
                    for i, name in enumerate(SkeletonNames.DOF_NAMES):
                        make_aggregate_curve_plots(
                            data[:, :, i], None, outdir,
                            f"{only_activity}_{name}_{key}.png",
                            plot_mean=True, figsize=figsize)
                # 3D joint-level
                elif key == InputDataKeys.JOINT_CENTERS:
                    for j, name in enumerate(SkeletonNames.JOINT_NAMES):
                        make_aggregate_curve_plots(
                            np.linalg.norm(data[:, :, 3*j:3*j+3], axis=-1), None, outdir,
                            f"{only_activity}_{name}_{key}.png",
                            plot_mean=True, figsize=figsize)
                # Generic 3D vectors
                else:
                    make_aggregate_curve_plots(
                        np.linalg.norm(data, axis=-1), None, outdir,
                        f"{only_activity}_{key}.png",
                        plot_mean=True, figsize=figsize)

            # --- Plot feet features ---
            for c in range(3):
                for base_key, label in [
                    (InputDataKeys.HEEL_POS, "heelPos"),
                    (InputDataKeys.HEEL_VEL, "heelVel"),
                    (InputDataKeys.TOES_POS, "toesPos"),
                    (InputDataKeys.TOES_VEL, "toesVel")
                ]:
                    make_aggregate_curve_plots(
                        plot_inputs_dict[base_key][:, :, c],
                        plot_inputs_dict[base_key][:, :, 3 + c],
                        outdir, f"{only_activity}_{label}_coord{c}.png",
                        plot_mean=True, figsize=figsize
                    )

        # --- Save data if requested ---
        if save_plot_data:
            np.savez(
                os.path.join(outdir, f"{only_activity}_plot_data.npz"),
                stance_foot_ids=np.array([step_id[2] for step_id in all_grf_data]),
                **{
                    f"combined_stance_{o}_{m}_{s}": arr
                    for o, out_dict in combined_stance_data_dict.items()
                    for m, measure_dict in out_dict.items()
                    for s, arr in measure_dict.items()
                }
            )

        return True
    