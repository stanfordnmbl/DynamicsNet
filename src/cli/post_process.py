# Adapted from AddBiomechanics CLI: making own adjustments and settings
import argparse
import os
from typing import List, Tuple, Dict, Set, Literal
import json
from scipy.signal import butter, filtfilt, resample_poly, welch
import nimblephysics as nimble
import numpy as np
from itertools import groupby
from pathlib import Path
import matplotlib.pyplot as plt  # for debugging and testing
import sys
import traceback
import csv
import gc
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..')))
from misc_utils.helpers import load_class_dict
from data.helpers import linear_resample_data, wrap_to_pi
from data.AddBiomechanicsDatasetSkeletonNames import SkeletonNames
from data.AddBiomechanicsDatasetPostProcessPolicy import (
    dataset_name_from_path,
    make_trial_key,
    has_any_force_above_threshold,
    trial_tokens,
    sample_global_trial_keys_for_review,
    apply_dataset_policy_to_trials,
    log_trial_decisions,
    write_to_log
)

# # # CONSTANTS # # #
FLIPPING_GRF_THRESH = 30  # the number of allowed times that missing GRF flags can flip between missing and not missing in a given trial
# For dataset-specific trial selections, etc.
GLOBAL_SEED = 42
CAMARGO_QUOTAS = {"levelground": 12, "ramp": 12, "stair": 12}
HAN_OTHER_QUOTA = 35
RANDOM_SELECTION_DATASETS = {"camargo2021", "han2023"}  # these datasets will need random selection for manual review
IGNORE_REVIEWS_DATASETS = {"camargo2021": ["all"], "falisse2017": ["gait", "stair"]}  # ignore existing review files, if any, for these datasets
INIT_NO_MISSING_GRFS_DATASETS_TRIALS = {"carter2023": ["static"],
                                        "falisse2017": ["sts", "squat", "squatjump"],
                                        "wang2023": ["all"]}  # init these datasets/trials to no missing GRFs, but implement contact body filtering and CoP outside foot filtering
ROT_DOF_NAMES = [dof_name for dof_name in SkeletonNames.DOF_NAMES if dof_name not in ["pelvis_tx", "pelvis_ty", "pelvis_tz"]]  # remove translational
lumbar_rot_ix = SkeletonNames.DOF_NAMES.index("lumbar_rotation")


# # # INCORPORATE MANUAL REVIEWS HELPER # # #
def check_manual_review(log, trial_proto, trial_folder_path: str, missing_grf_reason: List[nimble.biomechanics.MissingGRFReason], retain_current: bool, verbose: bool) -> bool:
    original_name = trial_proto.getOriginalTrialName()
    split_index = trial_proto.getSplitIndex()
    review_flag_path = os.path.join(trial_folder_path, original_name, 'segment_'+str(split_index+1), 'REVIEWED')
    review_path = os.path.join(trial_folder_path, original_name, 'segment_'+str(split_index+1), 'review.json')
    user_reviewed = False
    if os.path.exists(review_path):
        with open(review_path, "r") as f:
            review_json = json.load(f)
            if 'missing_grf_data' not in review_json:
                write_to_log(log, f'Review file {review_path} missing the key "missing_grf_data". Skipping review file.\n')
            else:
                missing_flags: List[bool] = review_json['missing_grf_data']
                # There was a bug in the old UI which would add extra boolean onto the end of the
                # missing_grf_data file. These are harmless, and we should just ignore them.
                if (len(missing_flags) == len(missing_grf_reason)) or (len(missing_flags) == len(missing_grf_reason)+1):
                    for i in range(len(missing_grf_reason)):
                        if missing_flags[i]:  # means bad GRF data that was manually reviewed at frame i
                            missing_grf_reason[i] = nimble.biomechanics.MissingGRFReason.manualReview
                        else:
                            if retain_current:
                                pass
                            else:
                                missing_grf_reason[i] = nimble.biomechanics.MissingGRFReason.notMissingGRF
                    user_reviewed = True
                    if verbose: print('User reviews incorporated from ' + review_path)
                else:
                    write_to_log(log, f'Review file {review_path} has a different number of missing GRF flags ({len(missing_flags)}) than the B3D file ({len(missing_grf_reason)}). Skipping review file and marking as not reviewed.\n')
    elif os.path.exists(review_flag_path):
        user_reviewed = True  # this means that it was reviewed and it was all okay, i.e. no added scrubbing/flags
    
    return user_reviewed


def main():
    load_dotenv()
    
    parser = argparse.ArgumentParser(
        'post-process', description='This command will read a SubjectOnDisk binary file, or a folder full of them, '
                                'do some processing (e.g. lowpass filter the values and/or standardize the sample '
                                'rates), and then write out the result to a new binary file or folder with the '
                                'same relative paths.')
    parser.add_argument('input_path', type=str)
    parser.add_argument('output_path', type=str)
    parser.add_argument('--geometry-folder', type=str, default=os.getenv("GEOMETRY_DIR"))
    parser.add_argument(
        '--only-reviewed', action='store_true',
        help='Filter to only keep trial segments with reviews. All other trials will be dropped. Existing reviews will still be incorporated regardless of this flag setting.')
    parser.add_argument(
        '--only-dynamics', action='store_true',
        help='Filter to only trial segments with dynamics processing pass')
    parser.add_argument(
        '--low-pass-filter', action='store_true',
        help='Whether to low-pass filter the data or not, to have a similar frequency profile to the original signals.')
    parser.add_argument(
        '--elim-bad-cop', action='store_true',
        help='Whether to eliminate frames that have CoP outside a designated threshold. This will flag them as bad frames.')
    parser.add_argument(
        '--fix-com-acc', action='store_true',
        help='Whether to apply a CoM acceleration correction.')
    parser.add_argument(
        '--recompute-values', action='store_true',
        help='Load skeletons and recompute all values, which will fill any new fields in B3D that have been added '
                'since the original files were generated')
    parser.add_argument(
        '--root-history-len', type=int, default=5,
        help='The number of frames to use when recomputing the root position and rotation history, in the root frame.')
    parser.add_argument(
        '--root-history-stride', type=int, default=1,
        help='The stride to use when recomputing the root position and rotation history, in the root frame.')
    parser.add_argument(
        '--sample-rate', type=int, default=None,
        help='The new sample rate to enforce on all the data, if specified, either by up-sampling or down-sampling.')
    parser.add_argument(
        '--allowed-contact-bodies', nargs='+', type=str, default=['calcn_r', 'calcn_l'],
        help='The only contact bodies which are allowed non-zero contact forces in included trials. If specified '
                'we will mark frames with forces on other bodies as missing GRF.')
    parser.add_argument(
        '--skip-specific-b3ds', nargs='+', type=str, default=[],
        help='List of .b3d file names to skip.')
    parser.add_argument(
        '--skip-specific-datasets', nargs='+', type=str, default=[],
        help='Dataset folder IDs (_name_year_Formatted_No_Arm) to skip.')
    parser.add_argument(
        '--resample-method', type=str, choices=['polyphase', 'linear'], default='linear',
        help='The resampling method to use, if --sample-rate is specified.')
    parser.add_argument(
        '--manual-review-retain-current', action='store_true',
        help='For manual review, for frames not marked as manualReview, whether to retain the existing (current) flag. Without this arg, will mark those frames as not missing GRF.')
    parser.add_argument(
        '--verbose', action='store_true',
        help='Whether to have detailed print statements to console or not.')
    
    args = parser.parse_args()


    # # # HELPERS # # #
    def linear_resample_axis1(arr, original_fre, target_fre):
        # arr is (D, T); function expects time on axis 0 -> (T, D)
        return linear_resample_data(arr.T, original_fre, target_fre).T


    def resample_discrete(signal, new_length: int):
        # Get an array of indices for the new signal
        indices = np.round(np.linspace(0, len(signal) - 1, new_length)).astype(int)
        # Limit indices to the valid range
        indices = np.clip(indices, 0, len(signal) - 1)
        # Use advanced indexing to get the corresponding values
        resampled_signal = np.array(signal)[indices]
        return resampled_signal.tolist()
    

    def fix_angle_dofs_in_resampling_matrix(
        resampling_matrix: np.ndarray,
        *,
        mode: Literal["unwrap", "wrap"],
        pos_row0: int = 4,
        angle_dof_names: List[str] = ROT_DOF_NAMES,
        discont: float = np.pi,
    ) -> None:
        """
        resampling_matrix: (rows, T) where pos block starts at row offset `pos_row0`
        and has len(dof_names) rows.

        mode="unwrap": np.unwrap() selected DOF rows along time
        mode="wrap": wrap selected DOF rows to [-pi, pi)
        """
        name_to_ix = {name: i for i, name in enumerate(SkeletonNames.DOF_NAMES)}

        for name in angle_dof_names:
            j = name_to_ix.get(name, None)
            if j is None:
                continue
            row = pos_row0 + j

            if mode == "unwrap":
                resampling_matrix[row, :] = np.unwrap(resampling_matrix[row, :], discont=discont)
            elif mode == "wrap":
                resampling_matrix[row, :] = wrap_to_pi(resampling_matrix[row, :])
            else:
                raise ValueError(f"Unknown mode: {mode}")
            

    def is_two_level_signal(x: np.ndarray,
                            r2_thresh: float = 0.98,
                            sep_thresh: float = 2.0,
                            min_n: int = 30) -> tuple[bool, dict]:
        """
        Detects whether a 1D signal is essentially "two-level" (square-wave / quantized / clipped).

        Pure NumPy: uses a simple 1D 2-means (Lloyd's algorithm) to fit two centers, then measures:
        - r2: variance explained by snapping samples to nearest center
        - sep: separation between centers in units of signal std

        Returns:
        (is_two_level, info_dict)
        """
        x = np.asarray(x, dtype=float).ravel()
        x = x[np.isfinite(x)]
        info = {"r2": np.nan, "sep": np.nan, "centers": (np.nan, np.nan), "n": int(x.size)}

        if x.size < min_n:
            return False, info

        # Degenerate / constant signal
        sx = np.std(x)
        if sx < 1e-12:
            info.update({"r2": 1.0, "sep": 0.0, "centers": (float(x.mean()), float(x.mean()))})
            return False, info

        # Initialize centers from percentiles (stable)
        c1, c2 = np.quantile(x, [0.25, 0.75])
        if c1 > c2:
            c1, c2 = c2, c1

        # Lloyd iterations for 1D k=2
        for _ in range(50):
            d1 = np.abs(x - c1)
            d2 = np.abs(x - c2)
            labels = d2 < d1  # True -> cluster 2, False -> cluster 1

            # Avoid empty cluster
            if not np.any(labels) or np.all(labels):
                # fall back to median split
                labels = x >= np.median(x)

            new_c1 = x[~labels].mean()
            new_c2 = x[labels].mean()

            if np.abs(new_c1 - c1) + np.abs(new_c2 - c2) < 1e-10:
                c1, c2 = new_c1, new_c2
                break
            c1, c2 = new_c1, new_c2

        # Snap / reconstruct
        x_hat = np.where(np.abs(x - c1) <= np.abs(x - c2), c1, c2)

        # Variance explained (R^2-like)
        var_x = np.var(x) + 1e-12
        var_err = np.var(x - x_hat)
        r2 = 1.0 - (var_err / var_x)

        # Separation in std units
        sep = np.abs(c1 - c2) / (sx + 1e-12)

        info.update({"r2": float(r2), "sep": float(sep), "centers": (float(c1), float(c2))})

        return (r2 >= r2_thresh) and (sep >= sep_thresh), info
    

    def find_cutoff_frequency(signal, fs=100) -> float:
        frequencies, psd = welch(signal, fs, nperseg=min(1024, len(signal)))
        cumulative_power = np.cumsum(psd)
        total_power = np.sum(psd)
        cutoff_power = 0.997 * total_power
        cutoff_frequency_index = np.where(cumulative_power >= cutoff_power)[0][0]
        return frequencies[cutoff_frequency_index]
    

    def assert_trial_frame_consistency(trial_proto, trial_pass_protos, trial_name: str, input_path: str):
        m = trial_proto.getMissingGRFReason()
        tlen = len(m)
        if tlen == 0:
            raise ValueError(f"{input_path} trial {trial_name}: empty MissingGRFReason")

        # check markers
        markers = trial_proto.getMarkerObservations()
        if len(markers) != tlen:
            raise ValueError(f"{input_path} trial {trial_name}: marker len {len(markers)} != missingGRF len {tlen}")

        # check each pass matrix length
        for p_idx in range(len(trial_pass_protos)):
            rm = trial_pass_protos[p_idx].getResamplingMatrix()
            if rm.shape[1] != tlen:
                raise ValueError(f"{input_path} trial {trial_name}: pass {p_idx} resamplingMatrix T={rm.shape[1]} != {tlen}")

        # check force plate lengths
        plates = trial_proto.getForcePlates()
        for i, plate in enumerate(plates):
            if len(plate.forces) != tlen or len(plate.centersOfPressure) != tlen:
                raise ValueError(
                    f"{input_path} trial {trial_name}: plate {i} lengths "
                    f"forces={len(plate.forces)} cops={len(plate.centersOfPressure)} != {tlen}")
    

    def write_subject_output_and_actclass(
        *,
        subject,
        input_path: str,
        output_path: str,
        drop_trials: Set[int],
        dropped_trials_list_log,
        needs_manual_review_log,
        requires_manual_review: Dict[int, bool],
        reviewed_by_trial: Dict[int, bool],
        needs_actclass_log,
        actclass_basepath_new: str,
        actclass_basepath_og: str
    ) -> bool:
        drop_trials_sorted = sorted(drop_trials)
        if drop_trials_sorted:
            print('Dropping trials: ' + str(drop_trials_sorted))
            write_to_log(dropped_trials_list_log, f"{input_path}: {drop_trials_sorted} \n")

        all_trials = list(subject.getHeaderProto().getTrials())
        kept_old_indices = [i for i in range(len(all_trials)) if i not in drop_trials_sorted]
        filtered_trials = [all_trials[i] for i in kept_old_indices]

        if len(filtered_trials) == 0:
            print(f"No valid trials for {input_path}, skipping writing .b3d")
            return False

        # Log manual-review trials in FINAL saved .b3d index space
        old_to_new = {old_i: new_i for new_i, old_i in enumerate(kept_old_indices)}
        for old_i in kept_old_indices:
            needs_review = requires_manual_review.get(old_i, False)
            already_reviewed = reviewed_by_trial.get(old_i, False)
            if needs_review and (not already_reviewed):
                tp = all_trials[old_i]
                write_to_log(
                    needs_manual_review_log,
                    f"{output_path} trial name: {tp.getName()} og trial name: {tp.getOriginalTrialName()} "
                    f"split ix: {tp.getSplitIndex()} trial ix: {old_to_new[old_i]}\n"
                )

        # Double-check for conflicts
        for t, needs in requires_manual_review.items():
            if needs and t in drop_trials:
                write_to_log(policy_log, f"WARNING: trial {t} marked manual review but dropped\n")

        subject.getHeaderProto().setTrials(filtered_trials)
        directory = os.path.dirname(output_path)
        os.makedirs(directory, exist_ok=True)
        print('Writing SubjectOnDisk to {}...'.format(output_path))
        nimble.biomechanics.SubjectOnDisk.writeB3D(output_path, subject.getHeaderProto())

        # activity classification checks
        src = Path(input_path)
        subj_name, dataset_folder_name = src.stem, src.parents[1].name.replace("_Formatted_No_Arm", "")

        new_path = Path(actclass_basepath_new) / dataset_folder_name / subj_name / f"{subj_name}.npy"
        og_path = Path(actclass_basepath_og) / dataset_folder_name / subj_name / f"{subj_name}.npy"

        new_dict = load_class_dict(new_path) if new_path.is_file() else {}
        if og_path.is_file():
            og_dict = np.load(og_path, allow_pickle=True)
            og_dict = {trial['trial_name']: trial['motion_class'] for trial in og_dict}
        else:
            og_dict = {}

        if not new_dict and not og_dict:
            write_to_log(needs_actclass_log, f"{output_path}: no class dict for subject, needs labels for {len(filtered_trials)} trials\n")
        else:
            for trial in filtered_trials:
                tname = trial.getName()
                if tname in new_dict:
                    continue
                if tname in og_dict:
                    write_to_log(needs_actclass_log, f"{output_path}: {tname} using OG actclass label\n")
                    continue
                write_to_log(needs_actclass_log, f"{output_path}: {tname} missing activity label\n")

        return True
    

    # # # INIT LOGS # # #
    subj_errs_log = open('processing_logs/post_process/subj_errs.txt', 'w')
    dropped_trials_log = open('processing_logs/post_process/dropped_trials.txt', 'w')
    dropped_trials_list_log = open('processing_logs/post_process/dropped_trials_list.txt', 'w')
    review_issues_log = open('processing_logs/post_process/review_issues.txt', 'w')
    contact_bodies_filter_log = open('processing_logs/post_process/contact_bodies_filter.txt', 'w')
    com_acc_fix_log = open('processing_logs/post_process/com_acc_fix.txt', 'w')
    joint_vel_thresh_log = open('processing_logs/post_process/joint_vel_thresh.txt', 'w')
    acc_torque_diagnostics_log = open('processing_logs/post_process/acc_torque_diagnostics.txt', 'w')
    needs_manual_review_log = open('processing_logs/post_process/needs_manual_review.txt', 'w')
    
    needs_actclass_log = open('processing_logs/post_process/needs_actclass.txt', 'w')
    # Paths for checking activity classification labels
    actclass_basepath_og = os.getenv("ACTCLASS_OG_DIR")
    actclass_basepath_new = os.getenv("ACTCLASS_NEW_DIR")

    # For dataset-specific trial selections, etc.
    policy_log = open('processing_logs/post_process/policy_actions.txt', 'w')
    trial_decisions_csv_path = 'processing_logs/post_process/trial_decisions.csv'
    trial_decisions_csv = open(trial_decisions_csv_path, 'w', newline='')
    decisions_writer = csv.writer(trial_decisions_csv)
    decisions_writer.writerow([
        "input_path", "dataset", "trial_ix", "trial_name", "original_name", "split_ix",
        "reviewed", "selected_random_review", "requires_manual_review", "only_reviewed",
        "policy_drop_reason", "final_keep"
    ])

    # # # GET FLAGS # # #
    input_path_raw: str = os.path.abspath(args.input_path)
    output_path_raw: str = os.path.abspath(args.output_path)
    sample_rate: int = args.sample_rate
    recompute_values: bool = args.recompute_values
    only_reviewed: bool = args.only_reviewed
    only_dynamics: bool = args.only_dynamics
    root_history_len: int = args.root_history_len
    root_history_stride: int = args.root_history_stride
    geometry_folder: str = args.geometry_folder
    low_pass_filter: bool = args.low_pass_filter
    elim_bad_cop: bool = args.elim_bad_cop
    fix_com_acc: bool = args.fix_com_acc
    allowed_contact_bodies: List[str] = args.allowed_contact_bodies
    allowed_contact_bodies = sorted(allowed_contact_bodies)

    skip_specific_datasets: List[str] = args.skip_specific_datasets
    skip_specific_b3ds: List[str] = args.skip_specific_b3ds
    if len(skip_specific_b3ds) != 0: print(f"Will skip these .b3d files: {skip_specific_b3ds}")
    resample_method: str = args.resample_method
    manual_review_retain_current: bool = args.manual_review_retain_current
    verbose: bool = args.verbose
    if geometry_folder is not None:
        geometry_folder = os.path.abspath(geometry_folder) + '/'
    else:
        geometry_folder = os.path.abspath(os.path.join(os.path.dirname(input_path_raw), 'Geometry')) + '/'
    print('Geometry folder: ' + geometry_folder)

    input_output_pairs: List[Tuple[str, str]] = []

    if os.path.isfile(input_path_raw):
        input_output_pairs.append((input_path_raw, output_path_raw))
    elif os.path.isdir(input_path_raw):
        # Iterate over the directory structure, and append (input_path, output_path) pairs to
        # input_output_pairs for every file in the input_path_raw directory that ends with a *.b3d.
        # Output_path preserves the relative path to the file, but is in the output_path_raw directory instead.
        for dirpath, dirnames, filenames in os.walk(input_path_raw):
            # Prune skip datasets at root
            if os.path.abspath(dirpath) == input_path_raw:
                dirnames[:] = [d for d in dirnames if d not in skip_specific_datasets]
                print(f"Processing datasets: {dirnames}")
            for filename in filenames:
                if filename.endswith('.b3d') and not filename.startswith('.'):  # skip hidden files
                    if filename in skip_specific_b3ds:
                        print('*** SKIPPING ' + filename + ' ***')
                        continue
                    input_path = os.path.join(dirpath, filename)
                    # Create the output_path preserving the relative path
                    relative_path = os.path.relpath(input_path, input_path_raw)
                    output_path = os.path.join(output_path_raw, relative_path)
                    if os.path.exists(output_path):
                        print('SKIPPING ' + input_path + ' because the output file already exists at ' + output_path)
                    else:
                        # Ensure the directory structure for the output path exists
                        os.makedirs(os.path.dirname(output_path), exist_ok=True)

                        input_output_pairs.append((input_path, output_path))

    print('*** Will post-process '+str(len(input_output_pairs))+' file' + ("s***" if len(input_output_pairs) > 1 else " ***"))
    
    # For per-dataset trial selection:
    global_camargo_pool = {"levelground": [], "ramp": [], "stair": []}  # (input_path, trial_ix, trial_key)
    global_han_other_pool = []  # (input_path, trial_ix, trial_key)
    deferred_contexts: List[Dict] = []
    
    for file_index, (input_path, output_path) in enumerate(input_output_pairs):
        print('Reading SubjectOnDisk '+str(file_index+1)+'/'+str(len(input_output_pairs))+' at ' + input_path + '...')

        try:

            # Read all the contents from the current SubjectOnDisk
            subject: nimble.biomechanics.SubjectOnDisk = nimble.biomechanics.SubjectOnDisk(input_path)
            trial_protos = subject.getHeaderProto().getTrials()
            if verbose: print("Reading all frames...")
            subject.loadAllFrames(doNotStandardizeForcePlateData=True)
            trial_folder_path = os.path.join(os.path.dirname(input_path), 'trials')
            dataset_name = dataset_name_from_path(input_path)

            # Checking for allowed contact bodies
            subject_bodies: List[str] = subject.getGroundForceBodies()
            banned_contact_indices: List[int] = []  # banned indices for subject's ground force bodies
            for i in range(len(subject_bodies)):
                if subject_bodies[i] not in allowed_contact_bodies:
                    banned_contact_indices.append(i)

            # Bookkeeping for dataset-specific trial selections
            passed_standard: Set[int] = set()
            reviewed_by_trial: Dict[int, bool] = {}
            trial_name_by_trial: Dict[int, str] = {}
            original_name_by_trial: Dict[int, str] = {}
            split_ix_by_trial: Dict[int, int] = {}
            trial_key_by_trial: Dict[int, Tuple[str, str, int]] = {}
            requires_manual_review: Dict[int, bool] = {}
            selected_random_review: Dict[int, bool] = {}
            policy_drop_reason: Dict[int, str] = {}

            # Record dropped trials
            drop_trials: set[int] = set()

            # # # # # # # GOING INTO FILTERING AND CLEANING CHECKS, BY SUBJECTS AND TRIALS # # # # # # #
            
            # # # CLEANING FOR ONLY DYNAMICS (BY SUBJECT) # # #
            if only_dynamics:
                if verbose: print("Filtering for dynamics...")
                has_dynamics_pass = False
                for pass_num in range(subject.getNumProcessingPasses()):
                    if subject.getProcessingPassType(pass_num) == nimble.biomechanics.ProcessingPassType.DYNAMICS:
                        has_dynamics_pass = True
                        break
                if not has_dynamics_pass:
                    write_to_log(dropped_trials_log,'Skipping subject file ' + input_path + ' because it does not have any dynamics processing passes.\n')
                    continue

            # # # PRELOAD SKELS # # #
            pass_skels: List[nimble.dynamics.Skeleton] = []
            for processing_pass in range(subject.getNumProcessingPasses()):
                if verbose: print('Reading skeleton for processing pass ' + str(processing_pass) + '...')
                skel = subject.readSkel(processing_pass, geometryFolder=geometry_folder)
                if verbose: print('Pass type: ' + str(subject.getProcessingPassType(processing_pass)))
                pass_skels.append(skel)

            for i in range(len(pass_skels)):  # fill in missing skeletons
                if pass_skels[i] is None and i > 0:
                    if verbose: print('Filling in missing skeletons...')
                    subject.getHeaderProto().getProcessingPasses()[i].setOpenSimFileText(
                        subject.getHeaderProto().getProcessingPasses()[i - 1].getOpenSimFileText())
                    pass_skels[i] = pass_skels[i - 1]

            # # # ADD LOWPASS FILTER PASS IF APPLICABLE # # #
            if low_pass_filter:
                new_overall_pass = subject.getHeaderProto().addProcessingPass()
                new_overall_pass.setProcessingPassType(nimble.biomechanics.ProcessingPassType.LOW_PASS_FILTER)
                new_overall_pass.setOpenSimFileText(subject.getHeaderProto().getProcessingPasses()[-2].getOpenSimFileText())
                pass_skels.append(pass_skels[-1])
            

            # # # # MAIN TRIAL LOOP # # # #
            for trial in range(subject.getNumTrials()):
                trial_pass_protos = trial_protos[trial].getPasses()
                trial_name = subject.getTrialName(trial)
                trial_length = subject.getTrialLength(trial)

                # # # LOGGING FOR DATASET-SPECIFIC TRIAL SELECTIONS # # #
                trial_name_by_trial[trial] = trial_name
                original_name = trial_protos[trial].getOriginalTrialName()
                split_index = trial_protos[trial].getSplitIndex()
                original_name_by_trial[trial] = original_name
                split_ix_by_trial[trial] = split_index
                trial_key_by_trial[trial] = make_trial_key(trial_protos[trial], input_path)

                # # # MOORE2015 DATASET: DROP FIRST AND LAST TRIAL SEGMENTS # # #
                if dataset_name == "moore2015":
                    moore_splits = [int(tp.getSplitIndex()) for tp in trial_protos if str(tp.getOriginalTrialName()) == str(original_name)]
                    if moore_splits and int(split_index) in (min(moore_splits), max(moore_splits)):
                        drop_trials.add(trial)
                        policy_drop_reason[trial] = "Moore first/last segment excluded"
                        write_to_log(dropped_trials_log, f"{input_path} trial {trial_name} dropped early: Moore first/last segment excluded\n")
                        continue
            
                # # # FILTER OUT FILES WITH NO PROCESSING PASSES # # #
                if len(trial_pass_protos) == 0:
                    write_to_log(dropped_trials_log, f'{input_path} trial {trial_name} has no processing passes\n')
                    drop_trials.add(trial)
                    continue

                # # # CLEANING FOR ONLY DYNAMICS (BY TRIAL) # # #
                if only_dynamics:
                    has_dynamics_pass = False
                    for pass_num in range(subject.getTrialNumProcessingPasses(trial)):
                        if subject.getProcessingPassType(pass_num) == nimble.biomechanics.ProcessingPassType.DYNAMICS:
                            has_dynamics_pass = True
                            break
                    if not has_dynamics_pass:
                        write_to_log(dropped_trials_log, f'{input_path} trial {trial_name} has no dynamics pass\n')
                        drop_trials.add(trial)
                        continue
                    else:
                        missing_grf_reason: List[nimble.biomechanics.MissingGRFReason] = trial_protos[trial].getMissingGRFReason()
                        num_steps_not_missing_grf = len([reason for reason in missing_grf_reason if reason == nimble.biomechanics.MissingGRFReason.notMissingGRF])
                        if num_steps_not_missing_grf == 0:
                            write_to_log(dropped_trials_log, f'{input_path} trial {trial_name} has no steps with non-missing GRF, even though it has a dynamics pass\n')
                            drop_trials.add(trial)
                            continue

                # # # FILTER OUT SOME FREGLY2012 TRIAL TYPES # # #
                if dataset_name == "fregly2012":  # subject holding handrails on treadmill trials, and walking poles not force-instrumented; NOTE: excluded from regular processing for held-out, OpenSim-based processing testing
                    if "tmf" in trial_name or "wpgait" in trial_name:
                        write_to_log(dropped_trials_log, f'{input_path} trial {trial_name} for undetected forces \n')
                        drop_trials.add(trial)
                        continue

                # # # SKIP SHORT TRIALS # # #
                if trial_length <= 12:
                    drop_trials.add(trial)
                    write_to_log(dropped_trials_log, f'{input_path} trial {trial_name} shorter than 12 frames ({subject.getTrialLength(trial)} frames)\n')
                    continue               

                # # # INCORPORATING MANUAL REVIEWS AND FLIPPING GRF FLAGS # # #
                missing_grf_reason: List[nimble.biomechanics.MissingGRFReason] = trial_protos[
                    trial].getMissingGRFReason()
                
                # Adopt implementation from GaitDynamics that accounts for frequently "flipping" missing GRF flags. If detected, sets whole trial to not missing GRF.
                probably_missing_grf: List[bool] = [reason != nimble.biomechanics.MissingGRFReason.notMissingGRF for reason in missing_grf_reason]
                grf_flag_counts = [(val, sum(1 for _ in group)) for val, group in groupby(probably_missing_grf)]
                if len(grf_flag_counts) > FLIPPING_GRF_THRESH:
                    write_to_log(review_issues_log, f'{input_path} trial {trial_name} Detected frequent missing GRF flag flipping. Marking whole trial as not missing GRF, before manual review checking.\n')
                    missing_grf_reason = [nimble.biomechanics.MissingGRFReason.notMissingGRF] * len(missing_grf_reason)
                             
                # Evaluate existing manual review files:
                if dataset_name in IGNORE_REVIEWS_DATASETS and (any(s in trial_name.lower() for s in IGNORE_REVIEWS_DATASETS[dataset_name]) or "all" in IGNORE_REVIEWS_DATASETS[dataset_name]):
                    user_reviewed = False
                elif dataset_name in INIT_NO_MISSING_GRFS_DATASETS_TRIALS and (any(s in trial_name.lower() for s in INIT_NO_MISSING_GRFS_DATASETS_TRIALS[dataset_name]) or "all" in INIT_NO_MISSING_GRFS_DATASETS_TRIALS[dataset_name]):
                    user_reviewed = True  # saying these are all okay
                    missing_grf_reason = [nimble.biomechanics.MissingGRFReason.notMissingGRF] * len(missing_grf_reason)
                else:
                    user_reviewed = check_manual_review(review_issues_log, trial_protos[trial], trial_folder_path, missing_grf_reason, retain_current = manual_review_retain_current, verbose = verbose)
                    
                reviewed_by_trial[trial] = user_reviewed

                # Update trial protos
                trial_protos[trial].setMissingGRFReason(missing_grf_reason)

                # # # CLEANING FOR ALLOWED CONTACT BODIES # # #
                # If the lists are order-independent identical, then we can skip this filtering step
                if len(banned_contact_indices) > 0:
                    filtered_timesteps = 0
                    missing_grf_reason: List[nimble.biomechanics.MissingGRFReason] = trial_protos[trial].getMissingGRFReason()
                    first_pass_proto = trial_protos[trial].getPasses()[0]
                    grf: np.ndarray = first_pass_proto.getGroundBodyCopTorqueForce()
                    for t in range(grf.shape[1]):
                        for i in banned_contact_indices:
                            if np.linalg.norm(grf[9*i+6:9*i+9, t]) > 5:
                                filtered_timesteps += 1
                                missing_grf_reason[t] = nimble.biomechanics.MissingGRFReason.unmeasuredExternalForceDetected
                                break
                    trial_protos[trial].setMissingGRFReason(missing_grf_reason)
                    
                    if filtered_timesteps > 0:
                        write_to_log(contact_bodies_filter_log, f'{input_path} trial {trial_name} contact forces filtered on {filtered_timesteps} timesteps.\n')

                # # # FIX FORCE PLATE DATA # # #
                # Overwrite the force plates with the version from the feet, from a previous bug in AddBiomechanics raw force plate data encoding (https://github.com/keenon/AddBiomechanics/commit/764f063696462e994c3233a74c1b3dc59d28bc27)
                # If Carter dataset, adopt CoP fix from GaitDynamics: https://github.com/stanfordnmbl/GaitDynamics/blob/8857231f725ac5e28fd8184fc4a6dfb6e42b663f/data/addb_dataset.py#L417  
                if verbose: print(f'Overwriting force plates for trial {trial_name} with the version from the feet')
                num_contact_bodies = len(subject.getGroundForceBodies())
                cop_torque_force: np.ndarray = trial_pass_protos[-1].getGroundBodyCopTorqueForce()
                assert(cop_torque_force.shape[0] == 9 * num_contact_bodies)
                new_force_plates: List[nimble.biomechanics.ForcePlate] = []
                if "carter2023" in input_path.lower(): plates = subject.readForcePlates(trial)
                for i in range(num_contact_bodies):
                    new_plate: nimble.biomechanics.ForcePlate = nimble.biomechanics.ForcePlate()
                    raw_cops: List[np.ndarray] = []
                    raw_torques: List[np.ndarray] = []
                    raw_forces: List[np.ndarray] = []
                    for t in range(cop_torque_force.shape[1]):
                        raw_cops.append(cop_torque_force[9 * i:9 * i + 3, t])
                        raw_torques.append(cop_torque_force[9 * i + 3:9 * i + 6, t])
                        raw_forces.append(cop_torque_force[9 * i + 6:9 * i + 9, t])
                    if "carter2023" in input_path.lower():  # read CoP from plates, but mask by original 'raw_cops'
                        flight_mask = np.all(np.abs(np.array(raw_cops)) < 1e-6, axis=-1)
                        plate_ix = 1 if len(plates) == 2 and i == 0 else 0
                        raw_cops = [np.zeros(3) if m else v for v, m in zip(plates[plate_ix].centersOfPressure, flight_mask)]
                    new_plate.forces = raw_forces
                    new_plate.moments = raw_torques
                    new_plate.centersOfPressure = raw_cops
                    new_force_plates.append(new_plate)
                trial_protos[trial].setForcePlates(new_force_plates)

                # # # RESAMPLING # # #
                resampled = False
                if sample_rate is not None:
                    original_sample_rate = int(1.0 / subject.getTrialTimestep(trial))
                    if original_sample_rate != int(sample_rate):
                        resampled = True
                        if verbose:
                            print(f"Detected original sampling rate: {original_sample_rate}. Resampling to {sample_rate}...")
                            print('Warning! Re-sampling input source data (IMU, EMG) is not yet supported, so those will be zeroed out')
                        trial_protos[trial].setTimestep(1.0 / sample_rate)

                        raw_force_plates: List[nimble.biomechanics.ForcePlate] = trial_protos[trial].getForcePlates()
                        for force_plate in raw_force_plates:
                            resampling_matrix, ground_heights = force_plate.getResamplingMatrixAndGroundHeights()
                            if resample_method == "polyphase":
                                resampling_matrix = resample_poly(resampling_matrix, sample_rate, original_sample_rate, axis=1, padtype='line')
                            elif resample_method == "linear":
                                resampling_matrix = linear_resample_axis1(resampling_matrix, original_sample_rate, sample_rate)
                            ground_heights = resample_discrete(ground_heights, resampling_matrix.shape[1])
                            force_plate.setResamplingMatrixAndGroundHeights(resampling_matrix, ground_heights)
                        trial_protos[trial].setForcePlates(raw_force_plates)

                        trial_length = subject.getTrialLength(trial)
                        for processing_pass in range(subject.getTrialNumProcessingPasses(trial)):
                            resampling_matrix = trial_pass_protos[processing_pass].getResamplingMatrix()
                            # unwrap angle-based DoFs in 'pos' in resampling matrix
                            fix_angle_dofs_in_resampling_matrix(resampling_matrix, mode="unwrap")
                            if resample_method == "polyphase":
                                resampling_matrix = resample_poly(resampling_matrix, sample_rate, original_sample_rate, axis=1, padtype='line')
                            elif resample_method == "linear":
                                resampling_matrix = linear_resample_axis1(resampling_matrix, original_sample_rate, sample_rate)
                            # Wrap back to [-pi, pi) so saved poses look normal
                            fix_angle_dofs_in_resampling_matrix(resampling_matrix, mode="wrap")
                            trial_pass_protos[processing_pass].setResamplingMatrix(resampling_matrix)
                            trial_length = resampling_matrix.shape[1]

                        resampled_markers = resample_discrete(trial_protos[trial].getMarkerObservations(), trial_length)
                        if verbose: print(f'Resampled markers on trial {trial_name} from {len(trial_protos[trial].getMarkerObservations())} frames to {len(resampled_markers)} frames')
                        assert(len(resampled_markers) == trial_length)
                        trial_protos[trial].setMarkerObservations(resampled_markers)
                        # Re-sample the discrete values
                        trial_protos[trial].setMissingGRFReason(
                            resample_discrete(trial_protos[trial].getMissingGRFReason(),
                                                trial_length))
                              
                # # # ELIMINATE BAD COP # # #
                if elim_bad_cop:
                    # Check the CoP data to ensure it is physically plausible
                    # Thresholds and implementation adapted from https://github.com/stanfordnmbl/GaitDynamics/blob/8857231f725ac5e28fd8184fc4a6dfb6e42b663f/model/utils.py#L105
                    if verbose: print('Checking up CoP data for trial ' + str(trial))
                    pass_num = 0
                    poses = trial_pass_protos[pass_num].getPoses()
                    skel = pass_skels[pass_num]
                    foot_bodies = [skel.getBodyNode(name) for name in subject.getGroundForceBodies()]
                    dist_threshold_m = 0.30  # ~ 1 foot
                    cutoff_thresh = 0.01  # fraction of trial that will allow CoP deviations
                    trial_length = poses.shape[1]
                    num_frames_to_drop_trial = int(cutoff_thresh * trial_length)
                    missing_grf_reason: List[nimble.biomechanics.MissingGRFReason] = trial_protos[trial].getMissingGRFReason()
                    not_missing_grf = np.asarray([reason == nimble.biomechanics.MissingGRFReason.notMissingGRF for reason in missing_grf_reason],
                                                dtype=bool)

                    raw_force_plates = trial_protos[trial].getForcePlates()
                    cops = [force_plate.centersOfPressure for force_plate in raw_force_plates]
                    forces = [force_plate.forces for force_plate in raw_force_plates]

                    # Double-check sizes (after resampling)
                    assert trial_length == len(missing_grf_reason)
                    assert all(len(cops[f]) == trial_length for f in range(len(cops)))
                    assert all(len(forces[f]) == trial_length for f in range(len(forces)))

                    # Populate heel-to-CoP distances for whole trial
                    heel_to_cop_dists = {fp_num: np.zeros((trial_length, 3)) for fp_num in range(len(raw_force_plates))}
                    for t in range(trial_length):
                        skel.setPositions(poses[:, t])
                        foot_body_locations = [body.getWorldTransform().translation() for body in foot_bodies]
                        for f in range(len(raw_force_plates)):
                            heel_to_cop_dists[f][t, :] = cops[f][t] - foot_body_locations[f]

                    drop_this_trial = False
                    # Filtering criteria, vectorized over whole trial
                    for f in range(len(raw_force_plates)):
                        # First, mask out timesteps that are 2) not in stance phase and 3) have missing GRF labels
                        stance_phase = np.array(forces[f])[:, 1] > 15  # vertical GRF, threshold in Newtons
                        keep_frames = stance_phase & not_missing_grf
                        # Create (trial_length, 3) array indicating for each frame, which component directions violate threshold
                        # Calculate approx how many frames have CoP-heel distance violation by comparing each component direction separately
                        heel_to_cop_violations = (np.abs(heel_to_cop_dists[f][keep_frames, :]) > dist_threshold_m).sum() / 3
                        if heel_to_cop_violations > num_frames_to_drop_trial:
                            drop_this_trial = True
                            break  # don't need to check second force plate if one foot already violates
                        else:
                            # if trial survives but any frames had violations in the x and z directions, mark those as manual review (i.e. do not use)
                            # NOTE that this will be checked for all existing force plates (i.e., if at least one plate is bad, do not use frame)
                            bad_frames = keep_frames & np.any(np.abs(heel_to_cop_dists[f][:, (0, 2)]) > dist_threshold_m, axis=1)
                            for t in np.where(bad_frames)[0]:
                                missing_grf_reason[t] = nimble.biomechanics.MissingGRFReason.manualReview

                            # Also clean up force plate and CoP data by making flight phase values = 0
                            forces_arr = np.asarray(forces[f])  # (T,3)
                            cops_arr = np.asarray(cops[f])
                            forces_arr[~stance_phase, :] = 0.0
                            cops_arr[~stance_phase, :] = 0.0
                            forces[f], cops[f] = list(forces_arr), list(cops_arr)
                            raw_force_plates[f].forces = forces[f]
                            raw_force_plates[f].centersOfPressure = cops[f]

                    if drop_this_trial:
                        write_to_log(dropped_trials_log, f'{input_path} trial {trial_name} reached CoP threshold (~{heel_to_cop_violations} frames vs. {num_frames_to_drop_trial} frames threshold)\n')
                        drop_trials.add(trial)
                        continue
                    else:
                        # Update trial protos
                        trial_protos[trial].setMissingGRFReason(missing_grf_reason)
                        trial_protos[trial].setForcePlates(raw_force_plates)

                # # # LOW-PASS FILTER # # #
                # NOTE: this branch is a bit obsolete; if want to use again, need to make sure that aligns with other filtering steps
                if low_pass_filter:
                    # Add a lowpass filter pass to the end of the trial
                    last_pass_proto = trial_pass_protos[-1]
                    poses = last_pass_proto.getPoses()

                    fs = int(1.0 / trial_protos[trial].getTimestep())
                    cutoff_frequencies: List[float] = [find_cutoff_frequency(poses[i, :], fs) for i in range(poses.shape[0])]
                    cutoff = max(max(cutoff_frequencies), 1.0)
                    if verbose: print(f"Cutoff Frequency to preserve 99% of signal power: {cutoff} Hz")
                    nyq = 0.5 * fs
                    normal_cutoff = cutoff / nyq
                    if cutoff >= nyq:
                        write_to_log(dropped_trials_log, f'{input_path} trial {trial_name} cutoff frequency ({cutoff}) at or above Nyquist frequency ({nyq})\n')
                        drop_trials.add(trial)
                        continue
                    else:
                        b, a = butter(3, normal_cutoff, btype='low', analog=False)
                        new_pass = trial_protos[trial].addPass()
                        new_pass.copyValuesFrom(last_pass_proto)
                        new_pass.setType(nimble.biomechanics.ProcessingPassType.LOW_PASS_FILTER)
                        new_pass.setLowpassFilterOrder(3)
                        new_pass.setLowpassCutoffFrequency(cutoff)
                        accs = new_pass.getAccs()
                        if accs.shape[1] > 1:
                            accs[:, 0] = accs[:, 1]
                            accs[:, -1] = accs[:, -2]
                            new_pass.setAccs(accs)
                        vels = new_pass.getVels()
                        if vels.shape[1] > 1:
                            vels[:, 0] = vels[:, 1]
                            vels[:, -1] = vels[:, -2]
                            new_pass.setVels(vels)
                        if poses.shape[1] > 12:
                            new_pass.setResamplingMatrix(filtfilt(b, a, new_pass.getResamplingMatrix(), axis=1, padtype='constant'))

                        if fix_com_acc:
                            if verbose: print('Fixing COM acceleration for trial ' + str(trial))
                            new_poses = new_pass.getPoses()
                            new_vels = new_pass.getVels()
                            new_accs = new_pass.getAccs()
                            root_acc_correction_norms = np.zeros(new_poses.shape[1])
                            raw_force_plates = trial_protos[trial].getForcePlates()
                            forces = [force_plate.forces for force_plate in raw_force_plates]
                            for t in range(new_poses.shape[1]):
                                pass_skels[-1].setPositions(new_poses[:, t])
                                pass_skels[-1].setVelocities(new_vels[:, t])
                                pass_skels[-1].setAccelerations(new_accs[:, t])
                                com_acc = pass_skels[-1].getCOMLinearAcceleration() - pass_skels[-1].getGravity()
                                total_acc = np.sum(np.row_stack([forces[f][t] for f in range(len(raw_force_plates))]), axis=0) / pass_skels[-1].getMass()
                                root_acc_correction = total_acc - com_acc
                                new_accs[3:6, t] += root_acc_correction
                                root_acc_correction_norms[t] = np.linalg.norm(root_acc_correction)
                            write_to_log(com_acc_fix_log, f"{input_path} trial {trial_name}: avg root acc correction = {np.round(np.average(root_acc_correction_norms),2)} std = {np.round(np.std(root_acc_correction_norms),2)}\n")
                            trial_protos[trial].getPasses()[-1].setAccs(new_accs)

                # # # CHECK LUMBAR ROTATION # # #
                # Adapted from GaitDynamics: https://github.com/stanfordnmbl/GaitDynamics/blob/c426a64cb1157a336162234052f9a62fd74b554a/data/addb_dataset.py#L535
                poses = trial_pass_protos[0].getPoses()
                assert poses.shape[0] == len(SkeletonNames.DOF_NAMES)
                lumbar_rots = poses[lumbar_rot_ix, :]
                if np.abs(np.mean(lumbar_rots)) > np.deg2rad(45):
                    drop_trials.add(trial)
                    write_to_log(dropped_trials_log, f'{input_path} trial {trial_name} has avg trunk rotation angles larger than 45 deg\n')
                    continue

                # Added check: filter out trials with 90-deg torso flipping bug (from AddB processing)
                # Exclude Camargo dataset for this check because lumbar rotation is all 0 because no torso markers
                if dataset_name != "camargo2021":
                    lumbar_rot_bad, two_level_test_info = is_two_level_signal(lumbar_rots)
                    if lumbar_rot_bad:
                        drop_trials.add(trial)
                        write_to_log(dropped_trials_log, f'{input_path} trial {trial_name} likely has the 90-deg torso flipping bug (r2={two_level_test_info["r2"]})\n')
                        continue

                # # # CHECK JOINT ANGULAR VELS # # #
                # Adapted from GaitDynamics: https://github.com/stanfordnmbl/GaitDynamics/blob/c426a64cb1157a336162234052f9a62fd74b554a/data/addb_dataset.py#L545
                joint_ang_vel_thresh = np.deg2rad(2000)
                joint_vels = trial_pass_protos[0].getVels()[6:, :]  # exclude root DoFs (shape=DoFs,T); using first (kinematics) pass
                frame_violate_mask = np.any(np.abs(joint_vels) > joint_ang_vel_thresh, axis=0)  # frames where any joint violates (shape=T,)
                trial_length = joint_vels.shape[1]
                
                if np.any(frame_violate_mask):
                    violating_frames = np.flatnonzero(frame_violate_mask)
                    
                    if np.all(frame_violate_mask):
                        write_to_log(dropped_trials_log, f'{input_path} trial {trial_name} had all frames violating joint angular velocity threshold\n')
                        drop_trials.add(trial)
                        continue
                    
                    else:  # flag violating frames (and their surrounding frames) as bad
                        missing_grf_reason: List[nimble.biomechanics.MissingGRFReason] = trial_protos[trial].getMissingGRFReason()
                        assert len(missing_grf_reason) == trial_length
                        for t in violating_frames:
                            start = max(0, int(t) - 2)
                            end = min(trial_length - 1, int(t) + 2)
                            for tt in range(start, end+1):
                                missing_grf_reason[tt] = nimble.biomechanics.MissingGRFReason.manualReview
                        trial_protos[trial].setMissingGRFReason(missing_grf_reason)

                        # Log which joints had the violations for the given violating frames
                        dof_violate_mask = np.any(np.abs(joint_vels) > joint_ang_vel_thresh, axis=1)  # (DoFs-6,)
                        viol_idx = np.flatnonzero(dof_violate_mask) + 6  # back to global dof indices
                        violating_dofs = [SkeletonNames.DOF_NAMES[i] for i in viol_idx]
                        write_to_log(joint_vel_thresh_log, f"{output_path} {trial_name} ({len(violating_frames)}/{trial_length} frames): {violating_dofs}\n")

                        
                # # # RECOMPUTE VALUES AND DIAGNOSTICS # # #
                if recompute_values or resampled or low_pass_filter or elim_bad_cop:
                    if verbose: print('Recomputing values in the raw B3D')

                    subject.getHeaderProto().setNumJoints(pass_skels[0].getNumJoints())
                    timestep = subject.getTrialTimestep(trial)
                    raw_force_plates = trial_protos[trial].getForcePlates()
                    if verbose: print('##########')
                    if verbose: print('Trial '+str(trial)+':')
                    drop_this_trial = False
                    for processing_pass in range(subject.getTrialNumProcessingPasses(trial)):
                        poses = np.copy(trial_pass_protos[processing_pass].getPoses())
                        explicit_vel = np.copy(trial_pass_protos[processing_pass].getVels())
                        explicit_acc = np.copy(trial_pass_protos[processing_pass].getAccs())
                        # Check for NaNs in explicit_vel and explicit_acc
                        if np.any(np.isnan(explicit_vel)) or np.any(np.isnan(explicit_acc)):
                            drop_this_trial = True
                            break
                        assert(poses.shape == explicit_vel.shape)
                        assert(poses.shape == explicit_acc.shape)
                        trial_pass_protos[processing_pass].computeValuesFromForcePlates(pass_skels[processing_pass], timestep, poses, subject.getGroundForceBodies(), raw_force_plates, rootHistoryLen=root_history_len, rootHistoryStride=root_history_stride, explicitVels=explicit_vel, explicitAccs=explicit_acc)
                        assert(np.all(trial_pass_protos[processing_pass].getAccs() == explicit_acc))
                        assert(np.all(trial_pass_protos[processing_pass].getVels() == explicit_vel))

                        # Acc and torque range diagnostics for frames with no missing GRF
                        missing_grf_reason: List[nimble.biomechanics.MissingGRFReason] = trial_protos[trial].getMissingGRFReason()
                        valid_frame_mask = np.array([r == nimble.biomechanics.MissingGRFReason.notMissingGRF for r in missing_grf_reason], dtype=bool)
                        acc_torque_diagnostics_log.write(f"{input_path} trial {trial_name}: \n")
                        acc_torque_diagnostics_log.write(f"Pass {processing_pass} of {subject.getTrialNumProcessingPasses(trial)} type: {subject.getProcessingPassType(processing_pass)} \n")
                        if np.any(valid_frame_mask):
                            acc_torque_diagnostics_log.write('   Range on joint accelerations: '+str(np.min(trial_pass_protos[processing_pass].getAccs()[:, valid_frame_mask]))+' to '+str(np.max(trial_pass_protos[processing_pass].getAccs()[:, valid_frame_mask])) +'\n')
                            acc_torque_diagnostics_log.write('   Range on joint torques: '+str(np.min(trial_pass_protos[processing_pass].getTaus()[:, valid_frame_mask]))+' to '+str(np.max(trial_pass_protos[processing_pass].getTaus()[:, valid_frame_mask])) +'\n')
                            acc_torque_diagnostics_log.write('   Linear Residuals: '+str(np.mean(np.asarray(trial_pass_protos[processing_pass].getLinearResidual())[valid_frame_mask])) +'\n')
                            acc_torque_diagnostics_log.write('   Angular Residuals: '+str(np.mean(np.asarray(trial_pass_protos[processing_pass].getAngularResidual())[valid_frame_mask])) +'\n')
                            acc_torque_diagnostics_log.flush()
                        else:
                            acc_torque_diagnostics_log.write('   No valid frames for this trial / pass\n')
                            acc_torque_diagnostics_log.flush()
                    
                    if drop_this_trial:
                        write_to_log(dropped_trials_log, f'{input_path} trial {trial_name} has NaNs in the explicit_vel or _acc array\n')
                        drop_trials.add(trial)
                        continue
                
                # # # DROP TREADMILL TRIALS THAT DO NOT HAVE ANY FORCES # # #
                if ((dataset_name in ["moore2015", "tan2022", "vanderzee2022", "carter2023", "tan2021", "hamner2013", "li2021"])
                    or (dataset_name == "wang2023" and ("_run_" in trial_name.lower() or "_walk_" in trial_name.lower()))
                    or (dataset_name == "camargo2021" and "treadmill_" in trial_name.lower())):

                    if not has_any_force_above_threshold(trial_protos[trial], thresh_n=15.0):
                        write_to_log(dropped_trials_log, f'{input_path} trial {trial_name} treadmill walk/run with no measurable forces\n')
                        drop_trials.add(trial)
                        continue

                # # # DOUBLE-CHECKING SIZES # # #
                assert_trial_frame_consistency(trial_protos[trial], trial_pass_protos, trial_name, input_path)

                # # # LOG TRIALS THAT PASS FILTERING STEPS # # #
                passed_standard.add(trial)

            # # # RANDOM SELECTIONS FOR MANUAL REVIEW # # #
            if dataset_name == "camargo2021":
                for t in sorted(passed_standard):
                    tok = trial_tokens(trial_name_by_trial[t])
                    row = (input_path, t, trial_key_by_trial[t])
                    if tok["camargo_levelground"]:
                        global_camargo_pool["levelground"].append(row)
                    elif tok["camargo_ramp"]:
                        global_camargo_pool["ramp"].append(row)
                    elif tok["camargo_stair"]:
                        global_camargo_pool["stair"].append(row)

            if dataset_name == "han2023":
                for t in sorted(passed_standard):
                    tok = trial_tokens(trial_name_by_trial[t])
                    if (not tok["han_walk"]) and (not tok["han_step"]):
                        global_han_other_pool.append((input_path, t, trial_key_by_trial[t]))

            if dataset_name in RANDOM_SELECTION_DATASETS:
                deferred_contexts.append({
                    "file_index": file_index,
                    "total_files": len(input_output_pairs),
                    "dataset_name": dataset_name,
                    "subject": subject,
                    "output_path": output_path,
                    "passed_standard": set(passed_standard),
                    "drop_trials": set(drop_trials),
                    "reviewed_by_trial": dict(reviewed_by_trial),
                    "trial_name_by_trial": dict(trial_name_by_trial),
                    "original_name_by_trial": dict(original_name_by_trial),
                    "split_ix_by_trial": dict(split_ix_by_trial),
                    "trial_key_by_trial": dict(trial_key_by_trial),
                    "selected_random_review": dict(selected_random_review),
                    "requires_manual_review": dict(requires_manual_review),
                    "policy_drop_reason": dict(policy_drop_reason),
                    "input_path": input_path,
                })
            else:
                # # # APPLY POLICY IMMEDIATELY FOR NON-RANDOM SELECTION DATASETS # # #
                apply_dataset_policy_to_trials(
                    dataset_name=dataset_name,
                    input_path=input_path,
                    only_reviewed=only_reviewed,
                    passed_standard=passed_standard,
                    drop_trials=drop_trials,
                    reviewed_by_trial=reviewed_by_trial,
                    trial_name_by_trial=trial_name_by_trial,
                    trial_key_by_trial=trial_key_by_trial,
                    selected_random_review=selected_random_review,
                    requires_manual_review=requires_manual_review,
                    policy_drop_reason=policy_drop_reason,
                    camargo_selected_for_file={},
                    han_selected_for_file=set(),
                    dropped_trials_log=dropped_trials_log
                )

                log_trial_decisions(
                    decisions_writer=decisions_writer,
                    subject=subject,
                    input_path=input_path,
                    dataset_name=dataset_name,
                    only_reviewed=only_reviewed,
                    drop_trials=drop_trials,
                    reviewed_by_trial=reviewed_by_trial,
                    selected_random_review=selected_random_review,
                    requires_manual_review=requires_manual_review,
                    policy_drop_reason=policy_drop_reason,
                    trial_name_by_trial=trial_name_by_trial,
                    original_name_by_trial=original_name_by_trial,
                    split_ix_by_trial=split_ix_by_trial,
                )

                write_subject_output_and_actclass(
                    subject=subject,
                    input_path=input_path,
                    output_path=output_path,
                    drop_trials=drop_trials,
                    dropped_trials_list_log=dropped_trials_list_log,
                    needs_manual_review_log=needs_manual_review_log,
                    requires_manual_review=requires_manual_review,
                    reviewed_by_trial=reviewed_by_trial,
                    needs_actclass_log=needs_actclass_log,
                    actclass_basepath_new=actclass_basepath_new,
                    actclass_basepath_og=actclass_basepath_og,
                )

                # Cleanup to avoid OOM issues
                del subject
                del pass_skels
                gc.collect()

            print(f"*** FIRST PASS DONE {file_index + 1} / {len(input_output_pairs)} ***")

        except Exception as e:
            write_to_log(subj_errs_log, f"\n=== ERROR on {input_path} ===\n")
            write_to_log(subj_errs_log, f"{type(e).__name__}: {e}\n")
            write_to_log(subj_errs_log, traceback.format_exc() + "\n")
            print(f"*** ERROR on subject file, skipping: {input_path}\n    {type(e).__name__}: {e}")
            continue

    # # # GLOBAL SAMPLING # # #
    camargo_selected_global = {"levelground": set(), "ramp": set(), "stair": set()}
    han_selected_global = set()

    for group_key in ["levelground", "ramp", "stair"]:
        selected_keys, selected_rows = sample_global_trial_keys_for_review(
            pool=global_camargo_pool[group_key],
            seed_tag=f"camargo|{group_key}",
            quota=CAMARGO_QUOTAS[group_key],
            global_seed=GLOBAL_SEED,
        )
        camargo_selected_global[group_key] = selected_keys
        write_to_log(policy_log, f"GLOBAL Camargo {group_key}: selected {len(selected_rows)}/{len(global_camargo_pool[group_key])} for manual review\n")

    han_keys, han_rows = sample_global_trial_keys_for_review(
        pool=global_han_other_pool,
        seed_tag=f"han|other{HAN_OTHER_QUOTA}",
        quota=HAN_OTHER_QUOTA,
        global_seed=GLOBAL_SEED,
    )
    han_selected_global = han_keys
    write_to_log(policy_log, f"GLOBAL Han other: selected {len(han_rows)}/{len(global_han_other_pool)} for manual review\n")

    # Apply policy and write outputs:
    ordered_contexts = sorted(deferred_contexts, key=lambda c: c["file_index"])

    for second_ix, ctx in enumerate(ordered_contexts, start=1):
        input_path = ctx["input_path"]
        try:
            dataset_name = ctx["dataset_name"]
            subject = ctx["subject"]
            output_path = ctx["output_path"]
            trial_protos = subject.getHeaderProto().getTrials()
            passed_standard = ctx["passed_standard"]
            drop_trials = ctx["drop_trials"]
            reviewed_by_trial = ctx["reviewed_by_trial"]
            trial_name_by_trial = ctx["trial_name_by_trial"]
            original_name_by_trial = ctx["original_name_by_trial"]
            split_ix_by_trial = ctx["split_ix_by_trial"]
            trial_key_by_trial = ctx["trial_key_by_trial"]
            selected_random_review = ctx["selected_random_review"]
            requires_manual_review = ctx["requires_manual_review"]
            policy_drop_reason = ctx["policy_drop_reason"]

            apply_dataset_policy_to_trials(
                dataset_name=dataset_name,
                input_path=input_path,
                only_reviewed=only_reviewed,
                passed_standard=passed_standard,
                drop_trials=drop_trials,
                reviewed_by_trial=reviewed_by_trial,
                trial_name_by_trial=trial_name_by_trial,
                trial_key_by_trial=trial_key_by_trial,
                selected_random_review=selected_random_review,
                requires_manual_review=requires_manual_review,
                policy_drop_reason=policy_drop_reason,
                camargo_selected_for_file=camargo_selected_global,
                han_selected_for_file=han_selected_global,
                dropped_trials_log=dropped_trials_log
            )

            log_trial_decisions(
                decisions_writer=decisions_writer,
                subject=subject,
                input_path=input_path,
                dataset_name=dataset_name,
                only_reviewed=only_reviewed,
                drop_trials=drop_trials,
                reviewed_by_trial=reviewed_by_trial,
                selected_random_review=selected_random_review,
                requires_manual_review=requires_manual_review,
                policy_drop_reason=policy_drop_reason,
                trial_name_by_trial=trial_name_by_trial,
                original_name_by_trial=original_name_by_trial,
                split_ix_by_trial=split_ix_by_trial,
            )

            write_subject_output_and_actclass(
                subject=subject,
                input_path=input_path,
                output_path=output_path,
                drop_trials=drop_trials,
                dropped_trials_list_log=dropped_trials_list_log,
                needs_manual_review_log=needs_manual_review_log,
                requires_manual_review=requires_manual_review,
                reviewed_by_trial=reviewed_by_trial,
                needs_actclass_log=needs_actclass_log,
                actclass_basepath_new=actclass_basepath_new,
                actclass_basepath_og=actclass_basepath_og,
            )

            # >>> CHANGED: cleanup deferred object after final write
            del subject
            gc.collect()

            print(f"*** DONE {second_ix} / {len(ordered_contexts)} *** "
                f"(original file {ctx['file_index'] + 1} / {len(input_output_pairs)})")

        except Exception as e:
            write_to_log(subj_errs_log, f"\n=== ERROR in policy/write stage on {input_path} ===\n")
            write_to_log(subj_errs_log, f"{type(e).__name__}: {e}\n")
            write_to_log(subj_errs_log, traceback.format_exc() + "\n")
            print(f"*** ERROR in deferred second pass, skipping: {input_path}\n    {type(e).__name__}: {e}")
            continue
                

    # # # FINISHED LOOPING THRU SUBJECTS; CLOSE LOGS # # #
    subj_errs_log.close()
    dropped_trials_log.close()
    dropped_trials_list_log.close()
    review_issues_log.close()
    contact_bodies_filter_log.close()
    com_acc_fix_log.close()
    joint_vel_thresh_log.close()
    acc_torque_diagnostics_log.close()
    needs_manual_review_log.close()
    needs_actclass_log.close()
    policy_log.close()
    trial_decisions_csv.close()

    print('! ! ! ! ! Post-processing finished! ! ! ! ! !')


if __name__ == "__main__":
    main()
