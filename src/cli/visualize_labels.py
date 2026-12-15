# Visualize measured and optionally predicted ground contact loads; review missingGRF labels.
import argparse
import os
import re
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict
import nimblephysics as nimble
from nimblephysics import NimbleGUI
import numpy as np
from numpy import ndarray
import h5py

from cli.abstract_command import AbstractCommand
from misc_utils.helpers import load_class_dict


@dataclass
class ReviewItem:
    datapath: str
    trial_ix: int
    trial_name: str
    original_name: str
    split_ix: int


# for format of needs_manual_review.txt log from post_process.py
LOG_RE = re.compile(
    r'^(?P<datapath>.+?\.b3d)\s+trial name:\s+(?P<trial_name>.+?)\s+og trial name:\s+'
    r'(?P<og_name>.+?)\s+split ix:\s+(?P<split_ix>-?\d+)\s+trial ix:\s+(?P<trial_ix>\d+)\s*$'
)

def parse_needs_manual_review_log(log_path: str) -> List[ReviewItem]:
    items: List[ReviewItem] = []
    with open(log_path, "r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            m = LOG_RE.match(s)
            if m is None:
                # skip malformed lines quietly
                continue
            items.append(
                ReviewItem(
                    datapath=m.group("datapath"),
                    trial_ix=int(m.group("trial_ix")),
                    trial_name=m.group("trial_name"),
                    original_name=m.group("og_name"),
                    split_ix=int(m.group("split_ix")),
                )
            )
    return items


def save_modified_grf_reason(trial_protos, trial_ix, missing_grf_reasons, datapath, subj):
    print("Saving modified .b3d file with updated missingGRF labels.")
    trial_protos[trial_ix].setMissingGRFReason(missing_grf_reasons)
    nimble.biomechanics.SubjectOnDisk.writeB3D(datapath, subj.getHeaderProto())


def save_review_json(datapath: str, original_name: str, split_ix: int, missing_grf_reasons: List[nimble.biomechanics.MissingGRFReason], review_json_root: Optional[str] = None):
    """
    Saves review.json with boolean missing_grf_data compatible with post_process.
    """
    subj_dir = os.path.dirname(datapath)
    subject_name = os.path.basename(subj_dir)

    if review_json_root is not None:
        base_dir = os.path.join(review_json_root, subject_name)
    else:
        base_dir = subj_dir

    trials_dir = os.path.join(base_dir, "trials")
    seg_dir = os.path.join(trials_dir, original_name, f"segment_{split_ix + 1}")  # to retain original formatting/behavior
    os.makedirs(seg_dir, exist_ok=True)

    out_path = os.path.join(seg_dir, "review.json")
    missing_flags = {"missing_grf_data": [r != nimble.biomechanics.MissingGRFReason.notMissingGRF for r in missing_grf_reasons]}

    with open(out_path, "w") as f:
        json.dump(missing_flags, f, indent=2)

    reviewed_flag = os.path.join(seg_dir, "REVIEWED")
    if not os.path.exists(reviewed_flag):
        Path(reviewed_flag).touch()

    print(f"Saved review JSON: {out_path}")


def get_progress_path(review_log: Optional[str], progress_path_arg: Optional[str]) -> Optional[str]:
    if progress_path_arg:
        return progress_path_arg
    if review_log:
        return review_log + ".progress.json"
    return None  # single-item mode with no review log


def load_progress(progress_path: str) -> int:
    if not os.path.exists(progress_path):
        return 0
    try:
        with open(progress_path, "r") as f:
            obj = json.load(f)
        return int(obj.get("next_queue_ix", 0))
    except Exception:
        return 0


def save_progress(progress_path: str, next_queue_ix: int, queue_len: int, current_item: Optional[ReviewItem]):
    payload = {
        "next_queue_ix": int(next_queue_ix),   # the next item to review
        "queue_len": queue_len,
        "last_datapath": None if current_item is None else current_item.datapath,
        "last_trial_ix": None if current_item is None else int(current_item.trial_ix),
        "last_trial_name": None if current_item is None else current_item.trial_name,
    }
    tmp = progress_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, progress_path)  # atomic replace


def render_force_arrow(
    api,
    start,
    end,
    prefix,
    color=(0, 0, 0, 1),
    shaft_radius=0.008,
    head_radius=0.025,
    head_ratio=0.15,
    max_head_length=0.10,
):
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)

    vec = end - start
    length = np.linalg.norm(vec)

    cylinder_key = f"{prefix}_cylinder"
    cone_key = f"{prefix}_cone"

    # Remove arrow if force is zero or invalid
    if not np.isfinite(length) or length < 1e-6:
        api.deleteObject(cylinder_key)
        api.deleteObject(cone_key)
        return

    direction = vec / length

    # Determine arrowhead and shaft lengths
    head_length = min(length * head_ratio, max_head_length)
    shaft_length = length - head_length

    # Centers of the two geometric objects
    shaft_center = start + direction * shaft_length / 2
    head_center = end - direction * head_length / 2

    # Rotation matrix: align local Y axis with force direction
    y_axis = direction

    # Choose a reference axis that is not parallel to the force
    ref = np.eye(3)[np.argmin(np.abs(y_axis))]

    x_axis = np.cross(y_axis, ref)
    x_axis /= np.linalg.norm(x_axis)

    z_axis = np.cross(x_axis, y_axis)

    R = np.column_stack((x_axis, y_axis, z_axis))
    euler = nimble.math.matrixToEulerXYZ(R)

    # Create cylindrical shaft
    api.createCylinder(
        cylinder_key,
        shaft_radius,
        shaft_length,
        shaft_center,
        euler,
        color,
        castShadows=False,
        receiveShadows=False
    )

    # Create conical arrowhead
    api.createCone(
        cone_key,
        head_radius,
        head_length,
        head_center,
        euler,
        color,
        castShadows=False,
        receiveShadows=False
    )

    # api.setObjectScale(
    #     cone_key,
    #     [head_radius, head_length, head_radius]
    # )



def transform_loads_to_world(grf, cop, g_T_p):
    """Transform trial-aligned (T, 6) loads using Analyze's batched helpers."""
    from cli.analyze import rotate_vectors_batch
    from data.helpers import transform_points_batch

    if grf.shape != cop.shape or grf.shape != (g_T_p.shape[1], 6):
        raise ValueError("World-frame visualization requires matching two-foot GRF/CoP arrays.")
    grf_world = rotate_vectors_batch(grf.reshape(1, -1, 2, 3), g_T_p[..., :3, :3])
    cop_world = np.concatenate([transform_points_batch(cop[None, :, i:i+3], g_T_p)
                                for i in (0, 3)], axis=-1)
    return grf_world.reshape(grf.shape), cop_world[0]


def predict_trial(model, args, item, num_frames, geometry, device):
    """Run Analyze-style inference once; return GRF (N) and CoP (m) on the H5 timeline."""
    import torch
    from torch.utils.data import DataLoader, Subset
    from data.AddBiomechanicsDataset import AddBiomechanicsDataset, OutputDataKeys
    from loss.BaseLossEvaluator import BaseLossEvaluator
    from data.helpers import invert_transforms_batch, transform_points_batch

    dataset = AddBiomechanicsDataset(
        item.datapath, str(Path(item.datapath).with_suffix(".h5")),
        window_size=args.history_len, geometry_folder=geometry,
        device=torch.device(device), stride=args.stride,
        output_data_format=args.output_data_format,
        output_history_as_inputs=args.output_history_as_inputs,
        output_history_noise=args.output_history_noise, is_training=False,
        only_trial=item.trial_name, ref_frame=args.ref_frame,
        use_intermed_supervision=args.use_intermed_supervision,
        normalize_inputs=False, normalize_outputs=False,
        mask_zmp_feats=args.mask_zmp_feats,
        dataset_window_method=args.dataset_window_method,
        window_last_frame=args.window_last_frame)

    # only_trial is a substring filter in AddBiomechanicsDataset; select the exact trial.
    indices = [i for i, window in enumerate(dataset.windows) if window[1] == item.trial_name]
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size,
                        shuffle=False, num_workers=0)
    cop_key = (OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME
               if args.cop_frame == "body" else OutputDataKeys.GROUND_CONTACT_COPS)
    pred_grf = np.full((num_frames, 6), np.nan)
    pred_cop = np.full_like(pred_grf, np.nan)

    with torch.no_grad():
        for inputs, labels, _, _, _, starts, _, _, masses, _ in loader:
            inputs = {k: x.to(device) for k, x in inputs.items()}
            if args.model_type == "feedforward-reg-and-class-autoreg":
                outputs = model(inputs, {k: x.to(device) for k, x in labels.items()},
                                use_labels_prob=0.0)
            else:
                outputs = model(inputs)

            grf, cop = outputs[OutputDataKeys.GROUND_CONTACT_FORCES], outputs[cop_key]
            if OutputDataKeys.CONTACT in outputs:
                mask = BaseLossEvaluator.make_full_contact_mask(outputs[OutputDataKeys.CONTACT])
                grf, cop = grf * mask, cop * mask

            # Display the last output of each window, even for all_frames models.
            frame_ix = starts.cpu().numpy() + args.history_len - 1
            if np.any((frame_ix < 0) | (frame_ix >= num_frames)):
                raise ValueError("Prediction indices do not match the H5 trial timeline.")
            grf = grf[:, -1, :].cpu().numpy() * masses.cpu().numpy()[:, None]
            cop = cop[:, -1:, :].cpu().numpy().copy()

            if args.cop_frame == "body":
                # Calcaneus -> world -> pelvis, using the saved Analyze transforms.
                p_T_g = labels["p_T_g_all"][:, -1:, ...].cpu().numpy()
                for f, body in enumerate(dataset.contact_bodies):
                    xyz = slice(3 * f, 3 * (f + 1))
                    foot_T_g = labels[f"{body}_T_g_all"][:, -1:, ...].cpu().numpy()
                    cop[..., xyz] = transform_points_batch(
                        cop[..., xyz], p_T_g @ invert_transforms_batch(foot_T_g))

            pred_grf[frame_ix] = grf
            pred_cop[frame_ix] = cop[:, 0, :]

    print(f"Cached {len(indices)} predictions for {item.trial_name} "
          f"({num_frames} H5 frames).")
    return pred_grf, pred_cop


class VisualizeLabelsCommand(AbstractCommand):
    def __init__(self):
        super().__init__()

    def register_subcommand(self, subparsers: argparse._SubParsersAction):
        # Reuse Analyze's model/dataset flags without maintaining a second list.
        from cli.analyze import AnalyzeCommand
        analysis_parsers = argparse.ArgumentParser().add_subparsers()
        AnalyzeCommand().register_subcommand(analysis_parsers)
        subparser = subparsers.add_parser(
            'visualize-labels', parents=[analysis_parsers.choices["analyze"]],
            add_help=False, help='Visualize measured and predicted GRF; review missingGRF labels.')
        subparser.set_defaults(output_data_format="last_frame")
        
        subparser.add_argument('--view-predictions', action='store_true',
                               help='Run model inference once per trial using the matching H5 features.')
        subparser.add_argument('--no-skeleton-color', action='store_true',
                       help='Disable skeleton coloring based on missing GRF labels.')
        subparser.add_argument('--view-world-frame', action='store_true',
                               help='Render in world frame without changing the model or feature reference frame.')
        subparser.add_argument('--save-plots', action='store_true',
                       help='Save measured vs. predicted GRF and CoP plots.')
        subparser.add_argument('--center-world-frame', action='store_true',
                       help='Remove horizontal pelvis translation for visualization.')

        # Overall args
        subparser.add_argument('--geodir', type=str, help='Path Geometry dir.', default=os.getenv("GEOMETRY_DIR"))
        subparser.add_argument('--fix-grf-labels', action='store_true', help='Whether to save the new .b3d with potentially modified missingGRF labels or not.')
        subparser.add_argument('--use-h5-data', action='store_true', help='Whether to use pos, GRFs, etc. from the feats .h5 files or not (will be resampled, have treadmill speed adjustment, and is the exact data the ML model is seeing, etc.)')

        # Single trial mode
        subparser.add_argument('--datapath', type=str, help='Path to .b3d file to visualize.')
        subparser.add_argument('--trial-ix', type=int, default=None, help='Index of trial to visualize.')
        subparser.add_argument('--trial-name', type=str, default=None, help='Name of trial to visualize.')

        # Queue/log mode for manual review
        subparser.add_argument('--review-log', type=str, default=None, help='Path to needs_manual_review.txt; enables queue review mode.')
        subparser.add_argument('--queue-start', type=int, default=0, help='Start index in parsed queue.')
        subparser.add_argument('--queue-limit', type=int, default=None, help='Optional number of queue items to review.')
        subparser.add_argument('--filter-datapath-contains', type=str, default=None, help='Filter queue to items whose datapath contains this substring.')
        subparser.add_argument('--autosave-json', action='store_true', help='Save review.json/REVIEWED sidecar on every save action, if --fix-grf-labels is on.')
        subparser.add_argument('--review-json-path', type=str, default=None, help='Path to save review .json to. Default is to save to each .b3d datapath.')
        subparser.add_argument('--progress-path', type=str, default=None, help='Path to queue progress JSON. Default: <review-log>.progress.json')
        subparser.add_argument('--resume', action='store_true', help='Resume queue from saved progress file.')
        subparser.add_argument('--reset-progress', action='store_true', help='Ignore and overwrite any existing progress file.')
        subparser.add_argument('--port', type=int, default=8080, help='GUI port.')

    def run(self, args: argparse.Namespace):
        if 'command' in args and args.command != 'visualize-labels':
            return False
        
        geodir: str = args.geodir
        ref_frame: str = args.ref_frame
        view_ref_frame = "world" if (args.view_world_frame or args.center_world_frame) else ref_frame
        fix_grf_labels: bool = args.fix_grf_labels
        if fix_grf_labels:
            autosave_json: bool = args.autosave_json
        else: autosave_json: bool = False
        use_h5_data: bool = args.use_h5_data or args.view_predictions
        transform_to_world = use_h5_data and ref_frame == "root" and view_ref_frame == "world"

        model = None
        if args.view_predictions:
            import torch

            if fix_grf_labels:
                raise ValueError("Prediction mode is read-only; use the original .b3d timeline for label editing.")
            if args.stride != 1 or args.normalize_inputs or args.normalize_outputs:
                raise ValueError("Prediction visualization supports stride=1 and no statistical normalization.")
            if (ref_frame, args.cop_frame) not in (("root", "body"), ("world", "ref_frame")):
                raise ValueError("Use --cop-frame body for root, or ref_frame for world (as in Analyze).")

            geodir = self.ensure_geometry(args.geometry_folder or geodir)
            device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "gpu" else args.device
            model = self.get_model(
                23, 12, args.model_type, device=device, dropout_prob=0.0,
                root_history_len=5, constrain_cop=not args.not_constrain_cop,
                predict_contact=not args.not_predict_contact,
                **{k: getattr(args, k) for k in (
                    "history_len", "hidden_dims", "std_output_size", "activation",
                    "stride", "batchnorm", "layernorm", "output_data_format",
                    "filter_cop", "cop_frame", "output_history_as_inputs",
                    "com_physics_as_inputs", "wbam_as_inputs", "zmp_as_inputs",
                    "root_history_as_inputs", "tau_as_outputs", "node_type",
                    "total_loads_node_type", "use_intermed_supervision",
                    "autoreg_history_len", "seed", "gnn_adaptive",
                    "ik_dofs_to_remove", "ik_types_to_use", "gnn_add_lstm")})
            model.to(device)
            if args.model_type != "analytical":
                self.load_latest_checkpoint(
                    model, device, checkpoint_dir=os.path.join(os.path.abspath(args.checkpoint_dir), args.model_type))
            model.eval()

        queue: List[ReviewItem] = []
        queue_ix = 0
        progress_path: Optional[str] = None

        if args.review_log is not None:  # multi-trial mode
            queue = parse_needs_manual_review_log(args.review_log)
            if args.filter_datapath_contains:
                queue = [q for q in queue if args.filter_datapath_contains in q.datapath]
            if args.queue_start < 0:
                raise ValueError("--queue-start must be >= 0")
            queue = queue[args.queue_start:]
            if args.queue_limit is not None:
                queue = queue[:args.queue_limit]
            if len(queue) == 0:
                raise ValueError("Queue is empty after filters.")
            
            progress_path = get_progress_path(args.review_log, args.progress_path)
            resume_ix = 0
            if progress_path is not None:
                if args.reset_progress:
                    # overwrite old checkpoint behavior by starting at 0
                    resume_ix = 0
                elif args.resume:
                    resume_ix = load_progress(progress_path)
                    if resume_ix >= len(queue):
                        print(f"Queue already completed in progress file: {progress_path}")
                        print("Nothing to review.")
                        return True
            if resume_ix < 0:
                resume_ix = 0
            queue_ix = resume_ix
            print(f"Queue start index: {queue_ix}/{len(queue)}")
            if progress_path:
                print(f"Progress file: {progress_path}")
        
        else:  # single-item mode
            datapath: Optional[str] = args.datapath
            trial_ix: Optional[int] = args.trial_ix
            trial_name: Optional[str] = args.trial_name
            assert datapath is not None, "Need --datapath in single-item mode"
            assert trial_ix is not None or trial_name is not None, "Need --trial-ix or --trial-name"
            progress_path = None
            queue_ix = 0

            subj_tmp = nimble.biomechanics.SubjectOnDisk(datapath)
            # resolve trial_ix if trial_name was provided
            if trial_ix is None: 
                resolved_ix = None
                for i in range(subj_tmp.getNumTrials()):
                    if subj_tmp.getTrialName(i) == trial_name:
                        resolved_ix = i
                        break
                if resolved_ix is None:
                    raise ValueError(f"Could not find trial {trial_name}")
                trial_ix = resolved_ix
            
            resolved_trial_name = trial_name if trial_name is not None else subj_tmp.getTrialName(trial_ix)
            # remove trailing "_segment_<n>" if present, so folder naming matches queue/log mode
            base_name = re.sub(r"_segment_\d+$", "", resolved_trial_name)
            # Determine split_ix
            mseg = re.search(r"_segment_(\d+)$", resolved_trial_name)
            split_ix = int(mseg.group(1)) if mseg else 0

            queue = [ReviewItem(
                datapath=datapath,
                trial_ix=trial_ix,
                trial_name=resolved_trial_name,
                original_name=base_name,
                split_ix=split_ix
            )]

        # Set up the GUI
        world = nimble.simulation.World()
        world.setGravity([0, -9.81, 0])
        gui = NimbleGUI(world)
        gui.serve(args.port)
        ticker: nimble.realtime.Ticker = nimble.realtime.Ticker(
            0.01)
        
        # Trial-local mutable state
        subj = None
        skel = None
        frames = None
        h5data: Optional[Dict[str, ndarray]] = None
        pred_grf = pred_cop = None
        loading_item = False
        trial_protos = None
        missing_grf_reasons = None
        num_contact_bodies = 0
        contact_indices: List[int] = []
        frame = 0
        num_frames = 0
        auto_play = False
        range_start: Optional[int] = None
        range_end: Optional[int] = None
        undo_stack: List[List[nimble.biomechanics.MissingGRFReason]] = []
        current_item: Optional[ReviewItem] = None
        pass_ix = 0

        def print_edge_frame():
            if frame == 0:
                print(f"⏮ At FIRST frame: {frame} / {num_frames - 1}")
            elif frame == (num_frames - 1):
                print(f"⏭ At LAST frame: {frame} / {num_frames - 1}")

        def push_undo():
            nonlocal undo_stack, missing_grf_reasons
            undo_stack.append(list(missing_grf_reasons))
            if len(undo_stack) > 50:
                undo_stack = undo_stack[-50:]

        def set_range(a: int, b: int, make_missing: bool):
            nonlocal missing_grf_reasons
            lo, hi = (a, b) if a <= b else (b, a)
            push_undo()
            for t in range(lo, hi + 1):
                missing_grf_reasons[t] = (
                    nimble.biomechanics.MissingGRFReason.manualReview
                    if make_missing else
                    nimble.biomechanics.MissingGRFReason.notMissingGRF
                )
            print(f"Updated frames [{lo}, {hi}] -> {'manualReview' if make_missing else 'notMissingGRF'}")

        def set_whole_trial(make_missing: bool):
            nonlocal missing_grf_reasons, num_frames
            push_undo()
            new_reason = (
                nimble.biomechanics.MissingGRFReason.manualReview
                if make_missing else
                nimble.biomechanics.MissingGRFReason.notMissingGRF
            )
            for t in range(num_frames):
                missing_grf_reasons[t] = new_reason
            print(f"Updated WHOLE TRIAL ({num_frames} frames) -> {'manualReview' if make_missing else 'notMissingGRF'}")

        def save_current(next_ix_override: Optional[int] = None):
            nonlocal subj, trial_protos, current_item, missing_grf_reasons
            if subj is None or trial_protos is None or current_item is None:
                return
            # write sidecar if requested and item has names from log mode
            if autosave_json and current_item.original_name:
                save_review_json(current_item.datapath, current_item.original_name, current_item.split_ix, missing_grf_reasons, args.review_json_path)
            if fix_grf_labels:
                save_modified_grf_reason(
                    trial_protos=trial_protos,
                    trial_ix=current_item.trial_ix,
                    missing_grf_reasons=missing_grf_reasons,
                    datapath=current_item.datapath,
                    subj=subj
                )
            # checkpoint progress
            if progress_path is not None:
                # default: stay on current item
                next_ix = queue_ix if next_ix_override is None else next_ix_override
                save_progress(progress_path, next_ix, len(queue), current_item)

        def load_item(i: int):
            nonlocal subj, skel, frames, trial_protos, missing_grf_reasons, h5data
            nonlocal pred_grf, pred_cop, contact_indices
            nonlocal num_contact_bodies, frame, num_frames, auto_play, range_start, range_end, undo_stack, current_item, pass_ix

            if i < 0 or i >= len(queue):
                print("Reached end of queue.")
                return False

            current_item = queue[i]
            subj = nimble.biomechanics.SubjectOnDisk(current_item.datapath)
            subj.loadAllFrames(doNotStandardizeForcePlateData=True)
            trial_protos = subj.getHeaderProto().getTrials()

            if use_h5_data:
                h5data = {}
                frames = None
                with h5py.File(Path(current_item.datapath).with_suffix(".h5")) as f:
                    trial = f[current_item.trial_name]
                    h5data["pos"] = trial["pos"][:]
                    h5data["grf"] = trial[f"ground_contact_forces_in_{ref_frame}_frame"][:]
                    h5data["cop"] = trial[f"ground_contact_cops_in_{ref_frame}_frame"][:]
                    if transform_to_world:
                        h5data["p_T_g_all"] = trial["p_T_g_all"][:]
                    if "missing_grf" in trial:
                        h5data["missing_grf"] = trial["missing_grf"][:]

                num_frames = h5data["pos"].shape[0]
            else:
                h5data = None
                frames = subj.readFrames(current_item.trial_ix, 0, subj.getTrialLength(current_item.trial_ix))
                num_frames = len(frames)

            # load class_dict if exists
            classdict_path = current_item.datapath.replace(".b3d", ".npy")
            if os.path.exists(classdict_path):
                class_dict = load_class_dict(classdict_path)
                if current_item.trial_name in class_dict:
                    trial_activity_label = class_dict[current_item.trial_name]
                else: trial_activity_label = None
            else:
                trial_activity_label = None

            # bounds check in case b3d changed
            if current_item.trial_ix >= subj.getNumTrials():
                raise IndexError(f"trial_ix {current_item.trial_ix} out of range (num trials {subj.getNumTrials()})")
            
            print("\n" + "=" * 90)
            if fix_grf_labels: print(f"!!! IN FIX GRF LABELS MODE !!!")
            print(f"QUEUE {i+1}/{len(queue)}")
            print(f"File: {current_item.datapath}")
            print(f"Trial ix: {current_item.trial_ix}")
            if current_item.trial_name:
                print(f"Trial name (log): {current_item.trial_name}")
            if current_item.original_name:
                print(f"Original: {current_item.original_name} | split_ix: {current_item.split_ix}")
            print(f"Activity label: {trial_activity_label}")
            print("=" * 90)

            skel = subj.readSkel(pass_ix, geodir)
            # H5 loads are already standardized to right and left feet.
            # Raw .b3d loads may include other bodies (e.g., the seat/pelvis).
            if use_h5_data:
                if h5data["grf"].shape != (num_frames, 6) or h5data["cop"].shape != (num_frames, 6):
                    raise ValueError("H5 visualization expects standardized two-foot GRF/CoP arrays.")
                contact_indices = [0, 1]
            else:
                bodies = list(subj.getGroundForceBodies())
                feet = ["calcn_r", "calcn_l"]
                if not all(foot in bodies for foot in feet):
                    raise ValueError(f"Expected foot contact bodies {feet}, found {bodies}.")
                contact_indices = [bodies.index(foot) for foot in feet]
            num_contact_bodies = len(contact_indices)
            # Other inits
            frame = 0
            auto_play = False
            range_start = None
            range_end = None
            undo_stack = []

            if num_frames == 0:
                raise RuntimeError("No frames in trial.")

            missing_grf_reasons = list(trial_protos[current_item.trial_ix].getMissingGRFReason())
            if model is not None or (transform_to_world and not fix_grf_labels):
                # Use the H5 timeline for inference and read-only world-frame viewing.
                if "missing_grf" in h5data:
                    missing_grf_reasons = [
                        nimble.biomechanics.MissingGRFReason.manualReview if missing
                        else nimble.biomechanics.MissingGRFReason.notMissingGRF
                        for missing in h5data["missing_grf"]]
                if len(missing_grf_reasons) != num_frames:
                    raise ValueError("Missing-GRF labels do not match the H5 timeline.")
            elif len(missing_grf_reasons) != num_frames:
                # Original label-review behavior.
                n = min(len(missing_grf_reasons), num_frames)
                missing_grf_reasons = missing_grf_reasons[:n]
                print(f"Warning: label/frame length mismatch. Using first {n} frames.")

            if model is not None:
                if num_contact_bodies != 2 or h5data["grf"].shape != (num_frames, 6) or h5data["cop"].shape != (num_frames, 6):
                    raise ValueError("Prediction visualization expects two contact bodies and matching GRF/CoP arrays.")
                pred_grf, pred_cop = predict_trial(model, args, current_item, num_frames, geodir, device)

            # Convert measured and cached predicted loads once, before playback.
            if transform_to_world:
                from data.helpers import invert_transforms_batch
                p_T_g = h5data.pop("p_T_g_all")
                if p_T_g.shape != (num_frames, 4, 4):
                    raise ValueError("p_T_g_all does not match the H5 trial timeline.")
                g_T_p = invert_transforms_batch(p_T_g[None, ...])
                h5data["grf"], h5data["cop"] = transform_loads_to_world(
                    h5data["grf"], h5data["cop"], g_T_p)
                if pred_grf is not None:
                    pred_grf, pred_cop = transform_loads_to_world(pred_grf, pred_cop, g_T_p)
            
            if args.center_world_frame and use_h5_data:
                # Horizontal pelvis translation (X and Z)
                offset = np.zeros((num_frames, 3))
                offset[:, [0, 2]] = h5data["pos"][:, [3, 5]]

                # Center measured and predicted CoPs
                h5data["cop"] -= np.tile(offset, (1, 2))

                if pred_cop is not None:
                    pred_cop -= np.tile(offset, (1, 2))

                # Center skeleton
                h5data["pos"][:, [3, 5]] = 0.0

            if args.save_plots and pred_grf is not None:
                import matplotlib.pyplot as plt

                for name, true, pred, unit in [
                    ("GRF", h5data["grf"], pred_grf, "N"),
                    ("CoP", h5data["cop"], pred_cop, "m")
                ]:
                    fig, axes = plt.subplots(3, 2, figsize=(10, 7), sharex=True)

                    for f, foot in enumerate(["Right", "Left"]):
                        for c, coord in enumerate(["X", "Y", "Z"]):
                            ax = axes[c, f]
                            ix = f * 3 + c

                            ax.plot(true[:, ix], color="black", label="Measured")
                            ax.plot(pred[:, ix], color="red", label="Predicted")
                            ax.set_ylabel(f"{coord} ({unit})")

                            if c == 0:
                                ax.set_title(foot)
                            if c == 2:
                                ax.set_xlabel("Frame")

                    axes[0, 0].legend()
                    fig.suptitle(f"{name} — {current_item.trial_name} ({view_ref_frame} frame)")
                    fig.tight_layout()

                    outdir = Path("plots", "visualize_labels")
                    outdir.mkdir(exist_ok=True)
                    filename = f"{Path(current_item.datapath).stem}_{current_item.trial_name}_{name}_{view_ref_frame}.png"
                    fig.savefig(outdir / filename, dpi=300, bbox_inches="tight")
                    plt.close(fig)
                    print(f"Saved {filename}")

            print(f"Displaying trial: {subj.getTrialName(current_item.trial_ix)} ({num_frames} frames, {view_ref_frame} frame)")
            if model is not None:
                print("Black: measured GRF/CoP; red: predicted GRF/CoP.")
                print("Keys: a/f step, ,/. jump10, space play, d print frame, enter next, l missing GRF label")
            else:
                print("Keys: a/f step, ,/. jump10, space play, d print frame, m/n mark frame, [ and ] set range, b/g apply range, u undo, s save, enter next (auto-saves), l missing grf label")

            return True

        def goto_next_item():
            nonlocal queue_ix, loading_item, auto_play
            save_current(next_ix_override=min(queue_ix + 1, len(queue)))
            queue_ix += 1
            if queue_ix >= len(queue):
                print(f"✅ Finished queue. Next resume index: {len(queue)}")
                return
            auto_play = False
            loading_item = True
            try:
                load_item(queue_ix)
            finally:
                loading_item = False

        # initial load
        load_item(queue_ix)

        def onKeyPress(key):
            nonlocal auto_play, frame, range_start, range_end

            if loading_item or (model is not None and key in ('[', ']', 'b', 'g', 'B', 'G', 'm', 'n', 'u')):
                return
            if use_h5_data:
                if h5data is None:
                    return
            else:
                if frames is None:
                    return

            # navigation
            if key == 'f':  # +1
                frame = 0 if frame >= (num_frames - 1) else frame + 1
                print_edge_frame()
            elif key == 'a':  # -1
                frame = (num_frames - 1) if frame <= 0 else frame - 1
                print_edge_frame()
            elif key == '.':  # +10
                frame = min(num_frames - 1, frame + 10)
                print_edge_frame()
            elif key == ',':  # -10
                frame = max(0, frame - 10)
                print_edge_frame()
            elif key == 'd':
                print(f"ON FRAME {frame} / {num_frames-1}")
                print_edge_frame()
            elif key == ' ':
                auto_play = not auto_play
                print(f"auto_play={auto_play}")
            elif key == 'l':
                print(f"MISSING GRF REASON LABEL: {missing_grf_reasons[frame]}")

            # range scrub controls
            elif key == '[':
                range_start = frame
                print(f"range_start={range_start}")
            elif key == ']':
                range_end = frame
                print(f"range_end={range_end}")
            elif key == 'b':  # range -> bad (missing GRF)
                if range_start is None or range_end is None:
                    print("Set both range start [ and range end ] first.")
                else:
                    set_range(range_start, range_end, make_missing=True)
            elif key == 'g':  # range -> good (not missing GRF)
                if range_start is None or range_end is None:
                    print("Set both range start [ and range end ] first.")
                else:
                    set_range(range_start, range_end, make_missing=False)

            # modify whole trial
            elif key == 'B':  # whole trial bad (missing GRF)
                set_whole_trial(make_missing=True)
            elif key == 'G':  # whole trial good (not missing GRF)
                set_whole_trial(make_missing=False)

            # single-frame labels
            elif key == 'm':
                if missing_grf_reasons[frame] == nimble.biomechanics.MissingGRFReason.notMissingGRF:
                    push_undo()
                    missing_grf_reasons[frame] = nimble.biomechanics.MissingGRFReason.manualReview
                    print(f"FRAME {frame}: notMissingGRF -> manualReview")
                else:
                    print(f"FRAME {frame} already missing ({missing_grf_reasons[frame]})")
            elif key == 'n':
                if missing_grf_reasons[frame] != nimble.biomechanics.MissingGRFReason.notMissingGRF:
                    push_undo()
                    missing_grf_reasons[frame] = nimble.biomechanics.MissingGRFReason.notMissingGRF
                    print(f"FRAME {frame}: missing -> notMissingGRF")
                else:
                    print(f"FRAME {frame} already notMissingGRF")

            # undo
            elif key == 'u':
                if len(undo_stack) > 0:
                    prev = undo_stack.pop()
                    # copy back
                    for i in range(min(len(prev), len(missing_grf_reasons))):
                        missing_grf_reasons[i] = prev[i]
                    print("Undo applied.")
                else:
                    print("Undo stack empty.")

            # save / next
            elif key == 's':
                save_current()
                print("Saved.")
            elif key in ('Enter', 'Return', '\r'):
                print("Going to next item and saving...")
                goto_next_item()

        gui.nativeAPI().registerKeydownListener(onKeyPress)

        def onTick(now):
            nonlocal frame

            if loading_item:
                return
            if use_h5_data:
                if h5data is None:
                    return
            else:
                if frames is None:
                    return
                
            # set skeleton
            if use_h5_data:
                pos = np.copy(h5data["pos"][frame, :])
            else:
                pos = np.copy(frames[frame].processingPasses[pass_ix].pos)
            if view_ref_frame == "root":
                pos[0:6] = 0
            skel.setPositions(pos)

            # color by missing/current label
            skel_color = [0.40, 0.70, 1.00, 1] if missing_grf_reasons[frame] == nimble.biomechanics.MissingGRFReason.notMissingGRF else [1.00, 0.75, 0.80, 1]

            # render forces
            for f, body_ix in enumerate(contact_indices):
                xyz = slice(3 * body_ix, 3 * (body_ix + 1))
                if use_h5_data:
                    label_cop = h5data["cop"][frame, xyz]
                    label_force = h5data["grf"][frame, xyz]
                else:
                    processing_pass = frames[frame].processingPasses[pass_ix]
                    if view_ref_frame == "root":
                        label_cop = processing_pass.groundContactCenterOfPressureInRootFrame[xyz]
                        label_force = processing_pass.groundContactForceInRootFrame[xyz]
                    else:
                        label_cop = processing_pass.groundContactCenterOfPressure[xyz]
                        label_force = processing_pass.groundContactForce[xyz]

                loads = [("true", label_cop, label_force, (0, 0, 0, 1))]
                if pred_grf is not None:
                    xyz = slice(3 * f, 3 * (f + 1))
                    loads.append(("pred", pred_cop[frame, xyz], pred_grf[frame, xyz], (1, 0, 0, 1)))

                api = gui.nativeAPI()
                for prefix, cop, force, color in loads:
                    cop_key, force_key = f"{prefix}_cop_{f}", f"{prefix}_force_{f}"
                    # Hide unavailable predictions and transformed non-contact CoPs.
                    if (prefix == "pred" or transform_to_world) and (
                        not np.all(np.isfinite(cop)) or not np.all(np.isfinite(force))
                        or np.linalg.norm(force) == 0
                    ):
                        for key in (cop_key, f"{force_key}_cylinder", f"{force_key}_cone"):
                            api.deleteObject(key)
                        continue
                    api.createSphere(cop_key, [0.03, 0.03, 0.03], cop, color)
                    render_force_arrow(api=api, start=cop, end=cop + force * 0.0011,
                                       prefix=force_key, color=color, shaft_radius=0.005,
                                       head_radius=0.020, head_ratio=0.15, max_head_length=0.08)

            if args.no_skeleton_color:
                gui.nativeAPI().renderSkeleton(skel, overrideColor=[0.85, 0.85, 0.85, 0.5])
            else:
                gui.nativeAPI().renderSkeleton(skel, overrideColor=skel_color)

            if auto_play:
                frame += 1
                if frame >= num_frames - 1:
                    frame = num_frames - 1
                    print_edge_frame()   # prints LAST
                    frame = 0
                    print_edge_frame()   # prints FIRST after wrap

        ticker.registerTickListener(onTick)
        ticker.start()
        gui.blockWhileServing()
        return True
