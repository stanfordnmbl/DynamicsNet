import argparse
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from typing import Dict, List
import os
import time
import wandb
import logging
import subprocess
from torchviz import make_dot
import json
from ray import train
from collections import Counter
from torch.utils.data import WeightedRandomSampler
import numpy as np
import random

from data.AddBiomechanicsDataset import AddBiomechanicsDataset
from loss.RegAndClassOffsetMinLossEvaluator import RegAndClassOffsetMinLossEvaluator
from cli.abstract_command import AbstractCommand
from data.AddBiomechanicsDataset import InputDataKeys, OutputDataKeys
from loss.BaseLossEvaluator import BaseLossEvaluator

os.environ["WANDB__SERVICE_WAIT"] = "300"

# # # HELPERS # # #
def seed_everything(seed: int):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# Utility to get the current repo's git hash, which is useful for replicating runs later
def get_git_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('ascii').strip()
    except subprocess.CalledProcessError:
        return "Git hash could not be found."

# Utility to check if the current repo has uncommited changes, which is useful for debugging why we can't replicate
# runs later.
def has_uncommitted_changes():
    try:
        # The command below checks for changes including untracked files.
        # You can modify this command as per your requirement.
        status = subprocess.check_output(['git', 'status', '--porcelain']).decode('ascii').strip()
        return bool(status)
    except subprocess.CalledProcessError:
        return "Could not determine if there are uncommitted changes."
    

def debug_spiky_batches(
    outputs: Dict[str, torch.Tensor],
    labels: Dict[str, torch.Tensor],
    batch_subject_indices,
    batch_trial_names,
    batch_activity_types,
    batch_window_starts,
    step: int,
    dataset,
    *,
    f1_thresh: float = 0.6,
    grf_err_thresh: float = 2.0,   # (N/kg) tune this
    topk: int = 5,
    contact_key: str = OutputDataKeys.CONTACT,
    force_key: str = OutputDataKeys.GROUND_CONTACT_FORCES,
):
    if contact_key not in outputs or contact_key not in labels:
        return
    if force_key not in outputs or force_key not in labels:
        return

    with torch.no_grad():
        # --- batch-level metrics ---
        f1 = BaseLossEvaluator.compute_f1_score(outputs[contact_key], labels[contact_key], threshold=0.5)
        grf_err = BaseLossEvaluator.get_mean_norm_error(outputs[force_key], labels[force_key], vec_size=3).item()

        if (f1 >= f1_thresh) and (grf_err <= grf_err_thresh):
            return

        # --- per-sample GRF error ---
        diffs = outputs[force_key] - labels[force_key]                    # [B, T, 6]
        diffs = diffs.view(diffs.shape[0], diffs.shape[1], 2, 3)          # [B, T, 2, 3]
        per_frame = torch.norm(diffs, dim=-1)                             # [B, T, 2]
        per_sample_grf = per_frame.mean(dim=(1, 2))                       # [B]

        k = min(topk, per_sample_grf.numel())
        worst_vals, worst_ixs = torch.topk(per_sample_grf, k=k, largest=True)

        print(
            f"\n[DEBUG step={step}] batch_contact_f1={f1:.3f} (th<{f1_thresh}) | "
            f"batch_grf_err={grf_err:.3f} N/kg (th>{grf_err_thresh}) | top {k} worst samples:"
        )

        # --- per-sample contact F1 for the worst samples ---
        # outputs/labels contact expected shape [B, T, 2] (or [B, T, num_contacts])
        contact_pred = outputs[contact_key]
        contact_lab = labels[contact_key]

        for rank, (val, b) in enumerate(zip(worst_vals.tolist(), worst_ixs.tolist()), start=1):
            # Slice one sample: [T, C]
            pred_b = contact_pred[b:b+1, :, :]   # keep 3D for your helper
            lab_b  = contact_lab[b:b+1, :, :]

            sample_f1 = BaseLossEvaluator.compute_f1_score(pred_b, lab_b, threshold=0.5)

            print(
                f"  #{rank}: sample_grf_err={val:.3f} N/kg | sample_contact_f1={sample_f1:.3f} | "
                f"subj={dataset.subject_paths[batch_subject_indices[b]]} "
                f"trial='{batch_trial_names[b]}' act='{batch_activity_types[b]}' window_start={batch_window_starts[b]}"
            )

# For model finetuning:
def init_model_weights(model, checkpoint_file, device):
    checkpoint = torch.load(
        checkpoint_file,
        map_location=torch.device('cpu') if device == 'cpu' else None
    )
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)  # change to strict=False in future if finetuning with diff params
    print(f"Initialized model weights from: {checkpoint_file}")


def freeze_except_prefixes(model, prefixes):
    """
    Freeze all params except those whose names start with one of the given prefixes.
    """
    if prefixes is None:
        print("No --trainable-prefixes set; training all parameters.")
        return

    for name, param in model.named_parameters():
        param.requires_grad = any(name.startswith(prefix) for prefix in prefixes)

    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for _, p in trainable)

    print(f"Trainable prefixes: {prefixes}")
    print(f"Training {len(trainable)} parameter tensors.")
    print(f"Trainable params: {trainable_params:,} / {total_params:,} "
          f"({100.0 * trainable_params / total_params:.2f}%)")

    for name, p in trainable:
        print(f"  {name:90s} shape={tuple(p.shape)}")

    assert len(trainable) > 0, "No trainable parameters. Check --trainable-prefixes."


def get_trainable_params(model):
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable_params) > 0, "No trainable parameters."
    return trainable_params


def make_activity_sampler(dataset, seed: int, target_probs: Dict[str, float] = None):
    activity_types = [w[4] if "walking" in w[4] else w[4].lower().split("_")[0] for w in dataset.windows]
    activity_counts = Counter(activity_types)

    if target_probs is None:
        # soft inverse-frequency rebalancing.
        activity_weights = {
            act: 1.0 / np.sqrt(count)
            for act, count in activity_counts.items()
        }
        print("Using sqrt inverse-frequency activity sampler.")

    else:
        # Target-distribution sampler. Example:
        #   {"cut": 0.20, "jump": 0.35, "__rest__": 0.45}
        target_probs = {k.lower(): float(v) for k, v in target_probs.items()}
        rest_prob = target_probs.pop("__rest__", 0.0)

        rest_activities = [act for act in activity_counts if act not in target_probs]
        if rest_prob > 0:
            assert rest_activities, "No activities available for __rest__."
            for act in rest_activities:
                target_probs[act] = rest_prob / len(rest_activities)

        prob_sum = sum(target_probs.values())
        assert abs(prob_sum - 1.0) < 1e-6, \
            f"Target activity probabilities must sum to 1. Got {prob_sum}"

        missing = [act for act in target_probs if activity_counts.get(act, 0) == 0]
        assert not missing, f"Target activities not found in train set: {missing}"

        activity_weights = {
            act: target_probs[act] / activity_counts[act]
            for act in target_probs
        }
        print(f"Using target activity sampler: {target_probs}")

    sample_weights = torch.DoubleTensor([activity_weights.get(act, 0.0) for act in activity_types])

    generator = torch.Generator()
    generator.manual_seed(seed)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
        generator=generator)

    probs = {act: (activity_weights[act] * activity_counts[act]) /
             sum(activity_weights[a] * activity_counts[a] for a in activity_weights)
        for act in activity_weights
        }
    print(f"Sampler activity counts: {activity_counts}")
    print(f"Sampler activity probabilities: {probs}")

    return sampler


def set_frozen_batchnorm_eval(model):
    """
    Keep BatchNorm running stats fixed only for BatchNorm layers whose
    affine params are frozen.

    This should be called after model.train(), because model.train() resets
    all BatchNorm modules back to training mode.
    """
    frozen_bn_count = 0

    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            bn_is_trainable = any(p.requires_grad for p in module.parameters(recurse=False))

            if not bn_is_trainable:
                module.eval()
                frozen_bn_count += 1

    return frozen_bn_count


class TrainCommand(AbstractCommand):
    def __init__(self):
        super().__init__()

    def register_subcommand(self, subparsers: argparse._SubParsersAction):
        subparser = subparsers.add_parser('train', help='Train a model on the AddBiomechanics dataset')
        
        subparser.add_argument('--dataset-home', type=str, default='../data',
                               help='The path to the AddBiomechanics dataset, base files (.b3d, activity classification dict .npy, scaled model .osim). This should have the same sub-structure as feats_dataset_home.')
        subparser.add_argument('--feats-dataset-home', type=str, default=None,
                               help='The path to the AddBiomechanics dataset, .h5 files containing pre-computed features. This should have the same sub-structure as dataset_home.')
        subparser.add_argument('--no-wandb', action='store_true', default=False,
                               help='Whether or not to log this run to Weights and Biases.')
        subparser.add_argument('--wandb-dir', type=str,
                               help='Dir for saving wandb output.')
        subparser.add_argument('--wandb-entity', type=str, default=None,
                               help='wandb account ID.')
        subparser.add_argument('--wandb-project', type=str, default=None,
                               help='wandb project name where this training run will be logged.')
        subparser.add_argument('--make-computation-graph', action='store_true',
                               help='Whether to output computation graph.')
        subparser.add_argument('--output-gradients', action='store_true',
                               help='Whether to print out the gradients attributed to each loss function term.')

        subparser.add_argument('--model-type', type=str, default='feedforward-reg-and-class', choices=['analytical', 'feedforward-reg-and-class', 'feedforward-reg-and-class-autoreg', 'groundlink', 'transformer', 'lstm', 'spl', 'basic-spl', 'zmp-spl', 'tcn', 'gnn'], help='The model to train.')
        subparser.add_argument('--loss-type', type=str, default='reg', choices=['reg', 'reg-and-class', 'reg-and-class-offset', 'reg-and-class-offset-min', 'spl', 'zmp-spl'],
                               help='Type of loss function to use.')
        subparser.add_argument('--output-data-format', type=str, default='all_frames', choices=['all_frames', 'last_frame'],
                               help='Output for all frames in a window or only the last frame.')
        subparser.add_argument('--device', type=str, default='cpu', help='Where to run the code, either cpu or gpu.')
        subparser.add_argument('--checkpoint-dir', type=str, default='../checkpoints',
                               help='The path to a model checkpoint to save during training. Also, starts from the '
                                    'latest checkpoint in this directory.')
        subparser.add_argument('--geometry-folder', type=str, default=None,
                               help='Path to the Geometry folder with bone mesh data.')
        subparser.add_argument('--history-len', type=int, default=50,
                               help='The number of timesteps of context to show when constructing the inputs.')
        subparser.add_argument('--stride', type=int, default=1,
                               help='The number of timesteps of context to show when constructing the inputs.')
        subparser.add_argument('--learning-rate', type=float, default=1e-4,
                               help='The learning rate for weight updates.')
        subparser.add_argument('--dropout-prob', type=float, default=0.0, help='Dropout probability. 0 for no dropout')
        subparser.add_argument('--hidden-dims', type=int, nargs='+', default=[512, 512],
                               help='Hidden dims across different layers.')
        subparser.add_argument('--std-output-size', type=int, default=128,
                               help='Standard output size for SPL model or input feature standardization size for GNN model.')
        subparser.add_argument('--batchnorm', action='store_true', help='Apply batchnorm?')
        subparser.add_argument('--layernorm', action='store_true', help='Apply layernorm?')
        subparser.add_argument('--activation', type=str, default='tanh', help='Which activation func?')
        subparser.add_argument('--epochs', type=int, default=10, help='The number of epochs to run training for.')
        subparser.add_argument('--opt-type', type=str, default='rmsprop',
                               help='The optimizer to use when adapting the weights of the model during training.')
        subparser.add_argument('--batch-size', type=int, default=32,
                               help='The batch size to use when training the model.')
        subparser.add_argument('--short', action='store_true',
                               help='Use very short datasets to test without loading a bunch of data.')
        subparser.add_argument('--data-loading-workers', type=int, default=3,
                               help='Number of separate processes to spawn to load data in parallel.')
        subparser.add_argument('--predict-grf-components', type=int, nargs='+', default=[i for i in range(6)],
                               help='Which grf components to train.')
        subparser.add_argument('--predict-cop-components', type=int, nargs='+', default=[i for i in range(6)],
                               help='Which cop components to train.')
        subparser.add_argument('--predict-moment-components', type=int, nargs='+', default=[i for i in range(6)],
                               help='Which moment components to train.')
        subparser.add_argument('--predict-wrench-components', type=int, nargs='+', default=[i for i in range(12)],
                               help='Which wrench components to train.')
        subparser.add_argument('--trial-filter', type=str, nargs='+', default=[""],
                               help='What kind of trials to train/test on.')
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
                               help="Whether to remove predicting contact classification (and use for GRF scaling).")
        subparser.add_argument('--node-type', type=str,
                               default='mlp', choices=['mlp', 'lstm'],
                               help='For SPL model, the architecture of each node.')
        subparser.add_argument('--total-loads-node-type', type=str,
                               default='mlp', choices=['mlp', 'lstm', 'tcn'],
                               help='For SPL model, the architecture of the total loads nodes.')
        subparser.add_argument('--use-intermed-supervision', action='store_true', help='Whether to use intermediate supervision in SPL-based models.')
        subparser.add_argument('--gnn-add-lstm', action='store_true', help='Whether to add LSTM after GNN layers or not (if using GNN model).')

        default_loss_term_weights = {'force_loss': 1.0,
                                    'cop_loss': 1.0,
                                    'moment_loss': 1.0,
                                    'origin_moment_loss': 1.0,
                                    'contact_loss': 1.0,
                                    'force_offset_loss': 1.0,
                                    'phys_consistency_loss': 1.0,
                                    'tau_loss': 1.0
                                    }
        subparser.add_argument('--loss_term_weights', type=str, default=json.dumps(default_loss_term_weights),
                               help='Loss term weights as a JSON string')
        
        subparser.add_argument('--leave-out-activity', type=str, default='', choices=['running', 'squat', 'stairs', 'jump', 'lunge', 'standing', 'other'],
                               help='Activity type to leave out during training. Default is to leave out no activities.')
        subparser.add_argument('--only-activity', type=str, default='', choices=['running', 'squat', 'stairs', 'jump', 'lunge', 'standing', 'other', 'walking'],
                               help='Activity type to solely train on during training.')
        
        subparser.add_argument('--autoreg-history-len', type=int, default=10, help='Number of frames for history inputs for autoreg model.')
        subparser.add_argument('--seed', type=int, default=42)

        subparser.add_argument('--early-stopping-patience', type=int, default=15,
                               help='How many epochs allow dev loss to not improve before triggering early stopping')
        subparser.add_argument('--early-stopping-min-delta', type=float, default=0.01,
                               help='Min change in validation loss that defines an improvement for early stopping')
        
        subparser.add_argument('--use-activity-weights', type=str, choices=['default', 'sep-walking'], default=None,
                               help='Whether to use activity imbalance weights in loss terms during training, and if yes, whether to separate our walking trial types (treadmill, overground, etc.) or not.')
        subparser.add_argument('--use-activity-sampler', action='store_true',
                               help='Whether to use WeightedRandomSampler for batch construction based on activity imbalance or not.')
        subparser.add_argument('--target-activity-sampler', type=str, default=None,
                               help='JSON dict of target activity sampling probabilities. Example: \'{"cut":0.20,"jump":0.35,"__rest__":0.45}\'')
        
        subparser.add_argument('--tuning', action='store_true',
                               help='Whether you are running hyperparam tuning or not.')
        
        subparser.add_argument('--ref-frame', type=str, choices=['root', 'world'], default='world', help='What ref frame the features are in.')

        subparser.add_argument('--normalize-inputs', action='store_true',
                               help='Whether to normalize input data by mean and std stats or not.')
        subparser.add_argument('--normalize-outputs', action='store_true',
                               help='Whether to normalize output data by mean and std stats or not.')
        
        subparser.add_argument('--gnn-adaptive', action='store_true',
                               help='Whether to use adaptive param for AAGCN in GNN model or not (adaptive node connection weights).')
        subparser.add_argument('--ik-dofs-to-remove', type=str, nargs='+', default=["pelvis_"], help='Base string names of DoFs to remove from IK features.')
        subparser.add_argument('--ik-types-to-use', type=str, nargs='+', default=["pos"], help='The joint kinematics inputs to use, choices are pos, vel, acc.')
        
        subparser.add_argument('--mask-zmp-feats', action='store_true',
                               help='Whether to mask ZMP input features by thresholding Fzmp.')
        subparser.add_argument('--filter-vel-feats', action='store_true',
                               help='Whether to low-pass filter the velocity-based input features, using the same cutoffs for the acc-based input features.')
        
        subparser.add_argument('--debug-spiky', action='store_true',
                               help='Whether to use debug_spiky_batches function or not.')
        subparser.add_argument('--leave-out-datasets', type=str, nargs='+', default=None, help='Leave out these dataset(s) / subject IDs from training and dev set eval.')

        # For model finetuning:
        subparser.add_argument('--init-checkpoint-file', type=str, default=None,
            help='Checkpoint file to initialize model weights from for fine-tuning.')
        subparser.add_argument('--trainable-prefixes', type=str, nargs='+', default=None,
            choices=["node_input_mlps",  # specific to final model, firm-dream-953
                    "gnn_layers",
                    "gnn_layers.0",
                    "gnn_layers.2",
                    "gnn_layers.4",
                    "lstm",
                    "node_importance",
                    "output_layer"],
            help='If set, freeze all GNNRegAndClass model params except names starting with these prefixes. Currently only relevant if --model-type is gnn.'
        )
        subparser.add_argument('--dataset-window-method', type=str, default='exclude_first_last', choices=['exclude_first_two_last', 'exclude_first_last', 'exclude_last', 'exclude_none'], help="When constructing dataset windows, whether to exclude the first/last frame of a trial (due to GRF = 0 issue in AddB Dataset for training, but not needed if using other data)")
        subparser.add_argument('--window-last-frame', action='store_true', help='Whether to only check if the last frame of a given window is "valid" (passed cleaning criteria and has valid GRF measurement) or not when making windows in dataloader.')

    def run(self, args: argparse.Namespace, train_dataset=None, dev_dataset=None, train_dataloader=None, dev_dataloader=None):
        if 'command' in args and args.command != 'train':
            return False
        model_type: str = args.model_type
        loss_type: str = args.loss_type
        output_data_format: str = args.output_data_format #'all_frames' if args.model_type == 'groundlink' else 'last_frame'
        opt_type: str = args.opt_type
        checkpoint_dir: str = args.checkpoint_dir
        history_len: int = args.history_len
        root_history_len: int = 5
        hidden_dims: List[int] = args.hidden_dims
        std_output_size: int = args.std_output_size
        learning_rate: float = args.learning_rate
        epochs: int = args.epochs
        batch_size: int = args.batch_size
        device: str = args.device
        if device == 'gpu':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using {device} for training...")
        short: bool = args.short
        dataset_home: str = args.dataset_home
        feats_dataset_home: str = args.feats_dataset_home
        if feats_dataset_home is None:
            feats_dataset_home = dataset_home
        log_to_wandb: bool = not args.no_wandb
        wandb_dir: str = args.wandb_dir
        wandb_entity: str = args.wandb_entity
        wandb_project: str = args.wandb_project
        make_computation_graph: bool = args.make_computation_graph
        output_gradients: bool = args.output_gradients
        data_loading_workers: int = args.data_loading_workers
        stride: int = args.stride
        batchnorm: bool = args.batchnorm
        layernorm: bool = args.layernorm
        dropout_prob: float = args.dropout_prob
        activation: str = args.activation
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
        if type(args.loss_term_weights) == dict:
            loss_term_weights: Dict = args.loss_term_weights
        else:
            loss_term_weights: Dict = json.loads(args.loss_term_weights)
        if not tau_as_outputs:
            loss_term_weights['tau_loss'] = 0
        if not predict_contact:
            loss_term_weights['contact_loss'] = 0
        print(f"LOSS TERM WEIGHTS: {loss_term_weights}")
        leave_out_activity: str = args.leave_out_activity
        only_activity: str = args.only_activity
        geometry = self.ensure_geometry(args.geometry_folder)
        autoreg_history_len: int = args.autoreg_history_len
        seed: int = args.seed
        early_stopping_patience: int = args.early_stopping_patience
        early_stopping_min_delta: float = args.early_stopping_min_delta
        use_activity_weights: str = args.use_activity_weights
        use_activity_sampler: bool = args.use_activity_sampler
        target_activity_sampler = json.loads(args.target_activity_sampler) if args.target_activity_sampler is not None else None
        tuning: bool = args.tuning
        verbose = True if not tuning else False
        ref_frame: str = args.ref_frame
        normalize_inputs: bool = args.normalize_inputs
        normalize_outputs: bool = args.normalize_outputs
        if normalize_inputs or normalize_outputs: assert predict_contact  # need to properly zero out reverse norms in loss
        gnn_adaptive: bool = args.gnn_adaptive
        ik_dofs_to_remove: List[str] = args.ik_dofs_to_remove
        ik_types_to_use: List[str] = args.ik_types_to_use

        mask_zmp_feats: bool = args.mask_zmp_feats
        filter_vel_feats: bool = args.filter_vel_feats

        debug_spiky: bool = args.debug_spiky
        leave_out_datasets: List[str] = args.leave_out_datasets
        dataset_window_method: str = args.dataset_window_method
        window_last_frame: bool = args.window_last_frame

        if args.trainable_prefixes is not None and model_type != "gnn":
            raise ValueError("--trainable-prefixes is currently only supported for --model-type gnn.")

        # # # SET RANDOM SEEDS ! # # #
        seed_everything(seed)
        # # # # # # # # # # # # # # # #

        has_uncommitted = has_uncommitted_changes()
        if has_uncommitted and verbose:
            logging.error("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            logging.error("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            logging.error("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            logging.error(
                "ERROR: UNCOMMITTED CHANGES IN REPO! THIS WILL MAKE IT HARD TO REPLICATE THIS EXPERIMENT LATER")
            logging.error("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            logging.error("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            logging.error("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")

        if log_to_wandb:
            # Grab all cmd args and add current git hash
            config = dict(args.__dict__)
            config["git_hash"] = get_git_hash()

            if verbose: logging.info('Initializing wandb...')
            try:
                wandb.init(
                    # Set the group name
                    entity=wandb_entity,
                    # set the wandb project where this run will be logged
                    project=wandb_project,
                    # track hyperparameters and run metadata
                    config=config,
                    # Specify dir for locally saving runs
                    dir = wandb_dir)
            
            except Exception as e:
                print(f"W&B online init failed: {e}")
                print("Falling back to W&B offline mode.")

                try:
                    wandb.init(
                        entity=wandb_entity,
                        project=wandb_project,
                        config=config,
                        dir=wandb_dir,
                        mode="offline")
                except Exception as e2:
                    print(f"W&B offline init also failed: {e2}")
                    print("Disabling W&B for this run.")
                    log_to_wandb = False

        #torch.autograd.set_detect_anomaly(True)  # Enable anomaly detection

        if not tuning:  # need to instantiate datasets here; otherwise passed in
            train_dataset_path = os.path.abspath(os.path.join(dataset_home, 'train'))
            feats_train_dataset_path = os.path.abspath(os.path.join(feats_dataset_home, 'train'))
            dev_dataset_path = os.path.abspath(os.path.join(dataset_home, 'dev'))
            feats_dev_dataset_path = os.path.abspath(os.path.join(feats_dataset_home, 'dev'))
            if verbose: logging.info('## Loading datasets with skeletons:')

            # Construct input and output feature keys
            inputs_keys = [ InputDataKeys.POS,
                            InputDataKeys.VEL,
                             InputDataKeys.ACC,
                InputDataKeys.ROOT_LINEAR_VEL,
                InputDataKeys.ROOT_ANGULAR_VEL,
                InputDataKeys.ROOT_LINEAR_ACC,
                InputDataKeys.ROOT_ANGULAR_ACC,
                InputDataKeys.JOINT_CENTERS,
                InputDataKeys.HEEL_POS,
                InputDataKeys.HEEL_VEL,
                InputDataKeys.TOES_POS,
                InputDataKeys.TOES_VEL]
            if com_physics_as_inputs:
                inputs_keys.extend([InputDataKeys.COM_ACC_KIN, InputDataKeys.COM_POS_KIN])
            if wbam_as_inputs:
                inputs_keys.append(InputDataKeys.WHOLE_BODY_ANGULAR_MOMENTUM)
            if zmp_as_inputs:
                inputs_keys.extend([InputDataKeys.F_ZMP, InputDataKeys.M_ZMP, InputDataKeys.R_ZMP])

            outputs_keys = [OutputDataKeys.GROUND_CONTACT_FORCES,
                            OutputDataKeys.GROUND_CONTACT_TORQUES,
                            OutputDataKeys.GROUND_CONTACT_WRENCHES,
                            OutputDataKeys.TAU]
            if cop_frame == "ref_frame":
                outputs_keys.append(OutputDataKeys.GROUND_CONTACT_COPS)
            elif cop_frame == "body":
                outputs_keys.append(OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME)
            if predict_contact:
                outputs_keys.append(OutputDataKeys.CONTACT)
            
            train_dataset = AddBiomechanicsDataset(train_dataset_path, feats_train_dataset_path, history_len, device=torch.device(device), stride=stride, output_data_format=output_data_format,
                                                geometry_folder=geometry, testing_with_short_dataset=short, output_history_as_inputs=output_history_as_inputs, output_history_noise=output_history_noise, is_training=True, 
                                                leave_out_activity=leave_out_activity, only_activity=only_activity, ref_frame=ref_frame, use_intermed_supervision=use_intermed_supervision, 
                                                normalize_inputs=normalize_inputs, normalize_outputs=normalize_outputs, mask_zmp_feats=mask_zmp_feats, filter_vel_feats=filter_vel_feats, use_activity_weights=use_activity_weights,
                                                inputs_keys=inputs_keys, outputs_keys=outputs_keys, leave_out_datasets=leave_out_datasets, dataset_window_method=dataset_window_method, window_last_frame=window_last_frame)
            
            dev_dataset = AddBiomechanicsDataset(dev_dataset_path, feats_dev_dataset_path, history_len, device=torch.device(device), stride=stride, output_data_format=output_data_format,
                                                geometry_folder=geometry, testing_with_short_dataset=short, output_history_as_inputs=output_history_as_inputs, output_history_noise=output_history_noise, is_training=False, 
                                                leave_out_activity=leave_out_activity, only_activity=only_activity, ref_frame=ref_frame, use_intermed_supervision=use_intermed_supervision, 
                                                normalize_inputs=normalize_inputs, normalize_outputs=normalize_outputs, mask_zmp_feats=mask_zmp_feats, filter_vel_feats=filter_vel_feats, use_activity_weights=use_activity_weights,
                                                inputs_keys=inputs_keys, outputs_keys=outputs_keys, leave_out_datasets=leave_out_datasets, dataset_window_method=dataset_window_method, window_last_frame=window_last_frame)
            
            # Make dataloaders
            persistent_workers = True if data_loading_workers > 0 else False
            dl_generator = torch.Generator()
            dl_generator.manual_seed(seed)
            
            sampler = None
            if target_activity_sampler is not None:
                sampler = make_activity_sampler(train_dataset, seed=seed, target_probs=target_activity_sampler)
            elif use_activity_sampler:
                sampler = make_activity_sampler(train_dataset, seed=seed)

            train_dataloader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, shuffle=(sampler is None), num_workers=data_loading_workers, persistent_workers=persistent_workers,
                                          pin_memory=True, worker_init_fn=seed_worker if data_loading_workers > 0 else None, generator=dl_generator)
            
            dev_dataloader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, num_workers=data_loading_workers, persistent_workers=persistent_workers, 
                                        pin_memory=True, worker_init_fn=seed_worker if data_loading_workers > 0 else None, generator=dl_generator)

        # Get loss evaluators
        if loss_type == 'reg-and-class-offset-min':
            loss_evaluator_class = RegAndClassOffsetMinLossEvaluator
        else:
            raise ValueError(f"Invalid loss type: {loss_type}")

        train_loss_evaluator = loss_evaluator_class(dataset=train_dataset, split='train')
        dev_loss_evaluator = loss_evaluator_class(dataset=dev_dataset, split='dev')


        # Create an instance of the model
        model = self.get_model(train_dataset.num_dofs,
                               train_dataset.num_joints,
                               model_type,
                               history_len=history_len,
                               stride=stride,
                               hidden_dims=hidden_dims,
                               std_output_size=std_output_size,
                               activation=activation,
                               batchnorm=batchnorm,
                               layernorm=layernorm,
                               dropout_prob=dropout_prob,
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
        if verbose:
            print(f"MODEL ARCHITECTURE: ")
            print(model)

        model.to(device)

        # Fine-tuning init: load model weights only.
        if args.init_checkpoint_file is not None:
            init_model_weights(model, args.init_checkpoint_file, device)

        # Freeze selected layers before creating optimizer.
        freeze_except_prefixes(model, args.trainable_prefixes)

        trainable_params = get_trainable_params(model)

        # Define the optimizer over trainable params only.
        if opt_type == 'adagrad':
            optimizer = torch.optim.Adagrad(trainable_params, lr=learning_rate)
        elif opt_type == 'adam':
            optimizer = torch.optim.Adam(trainable_params, lr=learning_rate)
        elif opt_type == 'sgd':
            optimizer = torch.optim.SGD(trainable_params, lr=learning_rate)
        elif opt_type == 'rmsprop':
            optimizer = torch.optim.RMSprop(trainable_params, lr=learning_rate)
        elif opt_type == 'adadelta':
            optimizer = torch.optim.Adadelta(trainable_params, lr=learning_rate)
        elif opt_type == 'adamax':
            optimizer = torch.optim.Adamax(trainable_params, lr=learning_rate)
        else:
            logging.error('Invalid optimizer type: ' + opt_type)
            assert False

        if len(checkpoint_dir) > 0:
            wandb_run_name = wandb.run.name if wandb.run is not None else ""
            checkpoint_dir: str = os.path.join(os.path.abspath(checkpoint_dir), wandb_run_name, model_type)  # change to abs path if checkpoint dir provided
            
        if args.init_checkpoint_file is None:
            epoch_start, batch_start, best_score, earlystop_counter = self.load_latest_checkpoint(
                model,
                device,
                checkpoint_dir=checkpoint_dir,
                optimizer=optimizer,
                is_training=True)
        else:
            epoch_start, batch_start, best_score, earlystop_counter = None, None, None, 0

        if epoch_start is None:
            epoch_start = 0
        if batch_start is None:
            batch_start = 0

        early_stopping = EarlyStopping(patience=early_stopping_patience, min_delta=early_stopping_min_delta, best_epoch=epoch_start, best_score=best_score, counter=earlystop_counter)

        for epoch in range(epoch_start, epochs):

            if verbose: 
                print('Running Train Epoch '+str(epoch))
                print(f"Current best epoch: {early_stopping.best_epoch}")
            
            model.train()  # Turn dropout back on
            # If partially fine-tuning, keep frozen BatchNorm running stats fixed.
            if args.trainable_prefixes is not None:
                set_frozen_batchnorm_eval(model)
            
            for i, batch in enumerate(train_dataloader):
                if epoch == epoch_start and i < batch_start:
                    continue  # Skip batches until reaching the saved batch number

                inputs: Dict[str, torch.Tensor]
                labels: Dict[str, torch.Tensor]
                batch_subject_indices: List[int]
                inputs, labels, batch_subject_indices, batch_trial_names, batch_activity_types, batch_window_starts, _, _, _, _ = batch
                inputs = {key: tensor.to(device, non_blocking=True) for key, tensor in inputs.items()}
                labels = {key: tensor.to(device, non_blocking=True) for key, tensor in labels.items()}

                # Create activity weights tensor for this batch
                if use_activity_weights is not None:
                    batch_activity_type_weights = []
                    for activity in batch_activity_types:
                        if "walking" in activity and (use_activity_weights == "sep-walking"):
                            key = activity  # keep parsed out by walking type
                        else:
                            key = activity.split('_')[0]
                        batch_activity_type_weights.append(train_dataset.activity_type_weights[key])
                    batch_activity_type_weights = torch.tensor(batch_activity_type_weights, dtype=torch.float32).to(device, non_blocking=True)
                else:
                    batch_activity_type_weights = None

                # Clear the gradients
                optimizer.zero_grad()

                outputs = model(inputs)

                if debug_spiky: debug_spiky_batches(outputs, labels,
                            batch_subject_indices,
                            batch_trial_names, batch_activity_types, batch_window_starts,
                            step=i + epoch * len(train_dataloader),
                            f1_thresh=0.6,
                            grf_err_thresh=2.0,
                            topk=5,
                            dataset=train_dataset)
                
                # Make computation graph
                if make_computation_graph and epoch == 0 and i == 0:
                    for output_feat_name in outputs:
                        make_dot(outputs[output_feat_name], params=dict(model.named_parameters()), show_attrs=True, show_saved=True).render("plots/comp_graph_" + output_feat_name, format="png")

                # Compute the loss and log
                compute_report = i % 100 == 0
                log_this_step = log_to_wandb and compute_report
                loss = train_loss_evaluator(inputs,
                                            outputs,
                                            labels,
                                            batch_subject_indices,
                                            args,
                                            compute_report=compute_report,
                                            log_reports_to_wandb=log_this_step,
                                            loss_term_weights=loss_term_weights,
                                            batch_activity_type_weights=batch_activity_type_weights
                                            )
                
                # Test gradient flow for different loss function terms
                #if output_gradients and epoch == 0 and i == 0:
                if output_gradients and i == 0:
                    loss_terms = ["force_losses", "moment_losses", "origin_moment_losses", "cop_losses", "contact_losses", "force_offset_losses", "phys_consistency_losses", "tau_losses"]
                    for loss_term in loss_terms:
                        losses = getattr(train_loss_evaluator, loss_term, None)
                        print(f"GRADIENTS FOR {loss_term}:")
                        if losses is not None:
                            for loss_type in losses:
                                grad_tensors = torch.ones_like(loss_type, device=device)  # Create gradient tensor
                                loss_type.backward(grad_tensors, retain_graph=True)
                                for name, param in model.named_parameters():
                                    if param.grad is not None:
                                        #print(f"Gradients for {name}: {param.grad.abs().mean()}")
                                        print(f"Gradients for {name}: {param.grad.norm().item()}")
                                    else:
                                        print(f"No gradients for {name}")
                                optimizer.zero_grad()  # Clear gradients before the next backward call
                        else:
                            print("losses are None type")

                if (i + 1) % 1000 == 0 or i == len(train_dataloader) - 1:
                    if verbose: logging.info('  - Batch ' + str(i + 1) + '/' + str(len(train_dataloader)))
                    train_loss_evaluator.print_report(args, reset=False, tuning=tuning)
               
                # Backward pass
                loss.backward()

                if model_type == 'lstm':  # grad clipping to avoid exploding gradients and training loss going up
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                # Update the model's parameters
                optimizer.step()

            # Report training loss on this epoch
            if verbose:
                logging.info(f"{epoch=} / {epochs}")
                logging.info('Training Set Evaluation: ')
            train_loss_evaluator.print_report(args, reset=True, log_to_wandb=log_to_wandb, tuning=tuning)


            if verbose: print(f'Evaluating Dev Set after training model on {epoch=}')
            with torch.no_grad():
                model.eval()  # Turn dropout off, etc.
                for i, batch in enumerate(dev_dataloader):
                    inputs: Dict[str, torch.Tensor]
                    labels: Dict[str, torch.Tensor]
                    batch_subject_indices: List[int]
                    data_time = time.time()
                    inputs, labels, batch_subject_indices, batch_trial_names, batch_activity_types, batch_window_starts, _, _, _, _ = batch
                    inputs = {key: tensor.to(device, non_blocking=True) for key, tensor in inputs.items()}
                    labels = {key: tensor.to(device, non_blocking=True) for key, tensor in labels.items()}

                    data_time = time.time() - data_time
                    forward_time = time.time()

                    if model_type == 'feedforward-reg-and-class-autoreg':
                        outputs = model(inputs, labels, use_labels_prob=0.0)
                    else:
                        outputs = model(inputs)

                    if debug_spiky: debug_spiky_batches(outputs, labels,
                            batch_subject_indices,
                            batch_trial_names, batch_activity_types, batch_window_starts,
                            step=i + epoch * len(dev_dataloader),
                            f1_thresh=0.6,
                            grf_err_thresh=2.0,
                            topk=5,
                            dataset=dev_dataset)
                    
                    forward_time = time.time() - forward_time
                    loss_time = time.time()
                    dev_loss = dev_loss_evaluator(inputs,
                                        outputs,
                                        labels,
                                        batch_subject_indices,
                                        args,
                                        compute_report=True,
                                        loss_term_weights=loss_term_weights)
                    loss_time = time.time() - loss_time
                    # logging.info(f"{data_time=}, {forward_time=}, {loss_time}")
                    if (i + 1) % 1000 == 0 or i == len(dev_dataloader) - 1 and verbose:
                        print('  - Batch ' + str(i + 1) + '/' + str(len(dev_dataloader)))
            
            # Report dev loss on this epoch
            if verbose: logging.info('Dev Set Evaluation: ')
            # Get final dev loss before print report and reset:
            final_dev_loss = torch.mean(torch.hstack(dev_loss_evaluator.losses))
            if tuning:
                train.report({"val_loss": final_dev_loss.item(), "epoch": epoch})
            dev_loss_evaluator.print_report(args, reset=True, log_to_wandb=log_to_wandb, tuning=tuning)

            # Check earlystopping conditions at the end of epoch
            early_stopping(final_dev_loss, model, optimizer, epoch, checkpoint_dir, verbose)
            if early_stopping.stop:
                if verbose:
                    print(f"*** EARLY STOPPING ***")
                    print(f"\tbest epoch: {early_stopping.best_epoch}")
                    print(f"\tbest score: {early_stopping.best_score}")
                    print(f"\tmin val loss: {early_stopping.val_loss_min}")
                    print(f"\tcurrent epoch: {epoch}")
                break       

        return True


class EarlyStopping:
    def __init__(self, patience: int = 7, min_delta: int = 0, best_epoch: int = None, best_score: float = None, counter: int = 0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = counter if counter is not None else 0
        self.best_score = best_score
        self.best_epoch = best_epoch
        self.stop = False
        self.val_loss_min = float('inf')

    def __call__(self, val_loss, model, optimizer, epoch, checkpoint_dir, verbose):
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score  # init
            self.best_epoch = epoch
            self.save_model_checkpoint(val_loss, model, optimizer, epoch, self.best_score, self.counter, checkpoint_dir)
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if verbose:
                print(f'*** EarlyStopping counter: {self.counter} out of {self.patience} ***')
                print(f"Current score: {score}")
                print(f"Current best score: {self.best_score}")
                print(f"Current best epoch: {self.best_epoch}")
            if self.counter >= self.patience:
                self.stop = True
        else:  # new best score achieved
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            self.save_model_checkpoint(val_loss, model, optimizer, epoch, self.best_score, self.counter, checkpoint_dir)

    def save_model_checkpoint(self, val_loss, model, optimizer, epoch, best_score, earlystop_counter, checkpoint_dir):
        """
        Saves the model checkpoint to the specified directory.
        """
        if len(checkpoint_dir) > 0:  # only save if checkpoint_dir not empty
            model_path = os.path.join(checkpoint_dir, "earlystop_checkpoint.pt")
            print(model_path)
            if not os.path.exists(os.path.dirname(model_path)):
                os.makedirs(os.path.dirname(model_path))
            # Save the model and optimizer states
            torch.save({
                'epoch': epoch,
                'val_loss': val_loss,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_score': best_score, 
                'earlystop_counter': earlystop_counter
            }, model_path)

        self.val_loss_min = val_loss
