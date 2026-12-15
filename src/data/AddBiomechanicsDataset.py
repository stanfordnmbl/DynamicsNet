import torch
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
import os
import numpy as np
from numpy import ndarray
import h5py
import json
from pathlib import Path
import nimblephysics as nimble

from misc_utils.helpers import load_class_dict
from data.helpers import CUTOFF_FREQS_LOOKUP, butterworth_lowpass_numpy, filtfilt_numpy
from data.AddBiomechanicsDatasetSkeletonNames import SkeletonNames


class InputDataKeys:
    # These are the joint kinematic quantities for the joints that we are observing
    POS = 'pos'
    VEL = 'vel'
    ACC = 'acc'

    # The location of the joint centers
    JOINT_CENTERS = 'jointCenters'

    # Root velocity and acceleration
    ROOT_LINEAR_VEL = 'rootLinearVel'
    ROOT_ANGULAR_VEL = 'rootAngularVel'
    ROOT_LINEAR_ACC = 'rootLinearAcc'
    ROOT_ANGULAR_ACC = 'rootAngularAcc'

    # Recent history of the root position and orientation (only for root frame for now)
    ROOT_POS_HISTORY_IN_ROOT_FRAME = 'rootPosHistoryInRootFrame'
    ROOT_EULER_HISTORY_IN_ROOT_FRAME = 'rootEulerHistoryInRootFrame'

    # Context window history for outputs
    OUTPUT_HISTORY_COPS = 'outputHistoryCenterOfPressure'
    OUTPUT_HISTORY_FORCES = 'outputHistoryForces'
    OUTPUT_HISTORY_TORQUES = 'outputHistoryTorques'
    OUTPUT_HISTORY_WRENCHES = 'outputHistoryWrenches'
    OUTPUT_HISTORY_ORIGIN_MOMENTS = 'outputHistoryOriginMoments'
    OUTPUT_HISTORY_CONTACTS = 'outputHistoryContact'

    # Whole-body physics features; need to get from kinematics pass since inputs
    COM_ACC_KIN = 'comAccKin'
    COM_POS_KIN = 'comPosKin'
    WHOLE_BODY_ANGULAR_MOMENTUM = 'wholeBodyAngularMomentum'

    # Feet kinematic features
    HEEL_POS = 'heelPos'
    HEEL_VEL = 'heelVel'
    TOES_POS = 'toesPos'
    TOES_VEL = 'toesVel'

    # ZMP
    F_ZMP = 'fZMP'
    M_ZMP = 'mZMP'
    R_ZMP = 'rZMP'

class OutputDataKeys:
    # Joint torques
    TAU = 'tau'

    # These are enough to compute ID
    GROUND_CONTACT_WRENCHES = 'groundContactWrenches'
    GROUND_CONTACT_ORIGIN_MOMENT = 'groundContactOriginMoment'  # the torque part of the wrench
    RESIDUAL_WRENCH = 'residualWrench'

    # These are various other things we might want to predict
    CONTACT = 'contact'
    COM_ACC = 'comAcc'
    GROUND_CONTACT_COPS = 'groundContactCenterOfPressure'
    GROUND_CONTACT_COPS_IN_BODY_FRAME = 'groundContactCenterOfPressureInBodyFrame'  # not a b3d attribute yet
    GROUND_CONTACT_TORQUES = 'groundContactTorque'
    GROUND_CONTACT_FORCES = 'groundContactForce'
    GROUND_CONTACT_FORCES_MAG = 'groundContactForceMag'
    FORCES_DIR_OFFSET_FROM_COM = 'groundContactForceDirOffsetFromCOM'
    FORCES_OFFSET_FROM_COP_TO_COM = 'groundContactForceOffsetFromCOPToCOM'

    # Other helpful / intermediate metrics
    COM_POS = 'comPos'

    # For predicting and distributing total loads
    TOTAL_GROUND_CONTACT_FORCES = 'totalGroundContactForce'
    TOTAL_GROUND_CONTACT_ORIGIN_MOMENT = 'totalGroundContactOriginMoment'
    TOTAL_GROUND_CONTACT_TORQUES = 'totalGroundContactTorques'
    TOTAL_GRF_DISTRIBUTION = 'totalGRFDistribution'
    TOTAL_GRM_DISTRIBUTION = 'totalGRMDistribution'
    TOTAL_VERT_TORQUES_DISTRIBUTION = 'totalVertTorquesDistribution'

    # For intermediate supervision
    TORSO_ACC = 'torso_Acc'
    PELVIS_ACC = 'pelvis_Acc'
    FEMUR_R_ACC = 'femur_r_Acc'
    FEMUR_L_ACC = 'femur_l_Acc'
    TIBIA_R_ACC = 'tibia_r_Acc'
    TIBIA_L_ACC = 'tibia_l_Acc'
    TALUS_R_ACC = 'talus_r_Acc'
    TALUS_L_ACC = 'talus_l_Acc'
    CALCN_R_ACC = 'calcn_r_Acc'
    CALCN_L_ACC = 'calcn_l_Acc'


# Helper function to convert preloaded data
def tensorfy_data(data: ndarray, window_start: int, window_size: int, og_trial_length: int, dtype: torch.dtype, start_index: int = None):
    assert data.shape[0] == og_trial_length
    sliced_data = data[window_start:window_start+window_size, ...]
    assert sliced_data.shape[0] == window_size
    if start_index is not None:  # means a label metric
        sliced_data = sliced_data[start_index:, ...]
    tensored_data = torch.tensor(sliced_data, dtype=dtype)
    if not torch.all(torch.isfinite(tensored_data)):
        raise AssertionError(f"Normalized sliced data contains NaNs or Infs: {tensored_data}")
    return tensored_data

# Helper functions to identify stance phases
def get_stance_ixs_gait(contact_arr: np.ndarray, window_size: int, sampling_rate: int = 100, expected_stance_time: float = 0.6, stance_time_buffer: float = 0.1, tail_off_buffer: float = 0.2):
    assert (contact_arr.ndim == 1 or (contact_arr.ndim > 1 and contact_arr.shape[-1] == 1)), "Contact array for only one contact body"
    contact_arr = np.asarray(contact_arr).flatten().astype(int)

    stance_ixs = []
    in_stance = False
    start_ix = None
    min_num_frames = int(sampling_rate * (expected_stance_time - stance_time_buffer))
    assert min_num_frames >= 0, "Cannot have negative min num frames. Adjust expected stance time and/or stance time buffer."
    max_num_frames = int(sampling_rate * (expected_stance_time + stance_time_buffer))
    tail_off_buffer_num_frames = int(tail_off_buffer * sampling_rate)

    for i, contact_class in enumerate(contact_arr):
        
        # Flag that stance has started
        if contact_class == 1 and not in_stance:
            in_stance = True
            start_ix = i

        # Check if a valid end of stance
        elif contact_class == 0 and in_stance:
            end_ix_contact = i - 1  # last ON frame

            # Ensure that there is a sufficient "no contact" tail at end of candidate stance window
            off_tail = contact_arr[i : i + tail_off_buffer_num_frames]
            # Require the no contact tail to exist (i.e., be long enough) and be all zeros
            if off_tail.size < tail_off_buffer_num_frames:
                in_stance = False
                continue
            clean_toe_off = np.all(off_tail == 0)

            # Check all conditions.
            # Stance duration is counted over ON frames only
            stance_len = (end_ix_contact + 1) - start_ix
            if clean_toe_off \
               and (min_num_frames <= stance_len <= max_num_frames) \
               and (start_ix >= (window_size - 1)):  # cond 3: not use stance phases without enough input context

                # This stance phase has passed all our checks, we can record it
                stance_ixs.append((start_ix, end_ix_contact))

            # Now signal that stance has ended after our previous checking
            in_stance = False

    return stance_ixs

# NOTE: this will just select the whole contact ranges, including both takeoff and landings
def get_stance_ixs_jump(contact_arr: ndarray, window_size: int, zero_pad_length: int = 5):
    assert (contact_arr.ndim == 1 or (contact_arr.ndim > 1 and contact_arr.shape[-1] == 1)), "Contact array for only one contact body"
    stance_ixs = []
    in_stance = False
    start_ix = None

    for i, contact_class in enumerate(contact_arr):
        if contact_class == 1 and not in_stance:
            in_stance = True
            start_ix = i
        elif contact_class == 0 and in_stance:
            in_stance = False
            end_ix = i-1  # frame before the 0 detected

            if start_ix - zero_pad_length >= 0 and end_ix + zero_pad_length <= (len(contact_arr)-1):  # not fall off front or back of array
                if np.all(contact_arr[start_ix-zero_pad_length : start_ix] == 0) and np.all(contact_arr[end_ix+1 : end_ix+zero_pad_length+1] == 0):  # checking buffer
                    if (start_ix >= (window_size-1)):  # cond 1: reasonable stance phase times; cond 2: not use stance phases without enough input context
                        stance_ixs.append((start_ix, end_ix))

    return stance_ixs

# with help from ChatGPT
def get_stance_ixs_squat(
    pelvis_ty: np.ndarray,
    window_size: int,
    min_depth: float = 0.02,
    stand_return_tol: float = 0.005,
    stand_hold_frames: int = 5,
    vel_eps: float = 1e-4,
) -> List[Tuple[int, int]]:
    assert pelvis_ty.ndim == 1

    y = np.asarray(pelvis_ty, dtype=float)
    n = len(y)
    if n < 5:
        return []

    # Smooth pelvis height
    win = 5
    pad = win // 2
    y_smooth = np.convolve(
        np.pad(y, (pad, pad), mode="edge"),
        np.ones(win) / win,
        mode="valid",
    )

    # Estimate standing and bottom heights
    y_stand = np.percentile(y_smooth, 90)
    y_bottom = np.percentile(y_smooth, 10)
    depth = y_stand - y_bottom

    if depth < min_depth:
        return []

    # Low pelvis = likely squat bottom / held-bottom plateau
    low_thresh = y_stand - 0.45 * depth
    low_mask = y_smooth <= low_thresh

    # Find contiguous low regions
    low_regions = []
    in_region = False

    for i, is_low in enumerate(low_mask):
        if is_low and not in_region:
            start = i
            in_region = True
        elif not is_low and in_region:
            low_regions.append((start, i - 1))
            in_region = False

    if in_region:
        low_regions.append((start, n - 1))

    if not low_regions:
        return []

    dy = np.diff(y_smooth)
    stance_ixs = []

    for rep_i, (low_start, low_end) in enumerate(low_regions):
        if low_end - low_start + 1 < 3:
            continue

        prev_low_end = low_regions[rep_i - 1][1] if rep_i > 0 else 0
        next_low_start = low_regions[rep_i + 1][0] if rep_i < len(low_regions) - 1 else n - 1

        left_search_start = prev_low_end
        left_search_end = low_start
        right_search_start = low_end
        right_search_end = next_low_start

        if left_search_end <= left_search_start:
            continue
        if right_search_end <= right_search_start:
            continue

        # Standing-ish peak before and after this squat repetition
        pre_stand_ix = left_search_start + int(
            np.argmax(y_smooth[left_search_start:left_search_end + 1])
        )
        post_stand_ix = right_search_start + int(
            np.argmax(y_smooth[right_search_start:right_search_end + 1])
        )

        trough_height = np.min(y_smooth[low_start:low_end + 1])
        pre_stand_height = y_smooth[pre_stand_ix]
        post_stand_height = y_smooth[post_stand_ix]

        # Require person to actually stand back up near pre-squat height
        if post_stand_height < pre_stand_height - stand_return_tol:
            continue

        # Require meaningful squat depth
        squat_depth = min(pre_stand_height, post_stand_height) - trough_height
        if squat_depth < min_depth:
            continue

        # Start = first consistent downward movement after pre-stand peak
        start_ix = pre_stand_ix
        for i in range(pre_stand_ix, low_start):
            if dy[i] < -vel_eps:
                start_ix = i
                break

        # End = first time after bottom that pelvis returns near standing height
        # and stays there briefly
        return_height = pre_stand_height - stand_return_tol
        end_ix = None

        for i in range(low_end, post_stand_ix + 1):
            hold = y_smooth[i:min(i + stand_hold_frames, n)]
            if len(hold) == stand_hold_frames and np.all(hold >= return_height):
                end_ix = i
                break

        if end_ix is None:
            continue

        if start_ix < window_size - 1:
            continue

        if start_ix < low_start < end_ix:
            stance_ixs.append((start_ix, end_ix))

    return stance_ixs

def get_stance_ixs_squatjump(
    contact_arr: np.ndarray,
    pelvis_ty: np.ndarray,
    window_size: int,
    zero_pad_length: int = 5,
    min_depth: float = 0.02,
    diff_eps: float = 1e-4,
) -> List[Tuple[int, int]]:
    """
    For squat jumps, return the *landing* range of interest:
      from landing (first frame of stance after flight)
      to standing up from the *first* landing squat.

    Inside each landing stance there are typically:
      - landing squat  (squat #1)
      - stand up
      - second squat preparing for the next takeoff (squat #2)

    We only want from landing to the stand-up after squat #1.

    Returns:
        List[(landing_start, stand_ix)]
    """
    assert pelvis_ty.ndim == 1
    assert (contact_arr.ndim == 1 or
            (contact_arr.ndim > 1 and contact_arr.shape[-1] == 1)), \
        "Contact array for only one contact body"
    assert len(contact_arr) == len(pelvis_ty)

    # 1) Get all stance segments from contact
    all_stances = get_stance_ixs_jump(contact_arr, window_size, zero_pad_length)

    landing_ranges: List[Tuple[int, int]] = []

    # 2) Look for [stance] -> flight (zeros) -> [stance] patterns
    for i in range(len(all_stances) - 1):
        #print(f"checking stance sequence {i}...")
        _, prev_end = all_stances[i]
        next_start, next_end = all_stances[i + 1]

        # frames between these stances
        mid_start = prev_end + 1
        mid_end = next_start - 1
        if mid_start > mid_end:
            continue

        # "flight" = all zeros between stances
        if not np.all(contact_arr[mid_start:mid_end + 1] == 0):
            #print("not flight between")
            continue  # not a jump, just continuous contact

        # This next stance is a *landing* stance
        landing_start = next_start
        landing_end = next_end

        # require enough input history for model
        if landing_start < window_size - 1:
            #print("not enough input context")
            continue

        # 3) Within the landing stance, isolate the first squat-and-stand:
        pelvis_segment = pelvis_ty[landing_start:landing_end + 1]
        if len(pelvis_segment) < 3:
            #print("pelvis segment too short")
            continue

        # derivative of pelvis height
        diff = np.diff(pelvis_segment)

        # (a) first local minimum after landing (landing squat)
        # sign change from - to >= 0
        local_min_candidates = np.where((diff[:-1] < -diff_eps) & (diff[1:] >= -diff_eps))[0] + 1

        if local_min_candidates.size == 0:
            # fall back to global min, but this might be the 2nd squat
            trough_rel_ix = int(np.argmin(pelvis_segment))
            #print("no clear local min, using global min")
        else:
            trough_rel_ix = int(local_min_candidates[0])

        trough_ix = landing_start + trough_rel_ix

        # (b) first local maximum AFTER that trough (standing up from landing squat)
        post_diff = diff[trough_rel_ix:]
        local_max_candidates = np.where((post_diff[:-1] > diff_eps) & (post_diff[1:] <= diff_eps))[0] + 1  # +1 because diff index is between samples

        if local_max_candidates.size == 0:
            # if we never see a clear local max, use max after trough
            stand_rel_ix = trough_rel_ix + int(np.argmax(pelvis_segment[trough_rel_ix:]))
            #print("no clear local max, using max after trough")
        else:
            stand_rel_ix = trough_rel_ix + int(local_max_candidates[0])

        stand_ix = landing_start + stand_rel_ix

        peak_height = pelvis_ty[stand_ix]
        trough_height = pelvis_ty[trough_ix]
        depth = peak_height - trough_height

        if depth < min_depth:
            #print(f"not enough depth: {depth} meters")
            continue

        # This range: landing -> stand from *first* squat
        landing_ranges.append((landing_start, stand_ix))

    return landing_ranges


class AddBiomechanicsDataset(Dataset):
    stride: int
    data_path: str
    window_size: int
    geometry_folder: str
    device: torch.device
    dtype: torch.dtype
    subject_paths: List[str]
    windows: List[Tuple[int, str, int, int, str, int, int]]  # (subject_index, trial_name, trial_length, window_start, activity_type, foot, stance_num)
    num_dofs: int
    num_joints: int
    contact_bodies: List[str]
    subject_indices: Dict[str, int]
    # Preload all possible input and output data
    all_data: Dict[int, Dict]
    # Map activity type to representation weight
    activity_type_weights: Dict[str, int]
    # Which reference frame the features will be in
    ref_frame: str
    # Whether to use intermed supervision or not
    use_intermed_supervision: bool
    # Whether to normalize inputs/outputs or not
    normalize_inputs: bool
    normalize_outputs: bool
    # Map dataset key names to h5 feat names, for those that are normalized
    datakey_to_h5_featname_inputs: Dict[str, str]
    datakey_to_h5_featname_outputs: Dict[str, str]  # excludes contact class since we do not normalize this
    h5_featname_to_datakey_all: Dict[str, str]  # reverse mapping, combo of inputs/outputs of above
    # Store training set normalization stats
    train_norm_stats: Dict[str, Dict[str, ndarray]]

    # Some helper functions for data loading, to help remain consistent with get/set state functions
    def _get_activity_if_valid(self, trial_name: str, class_dict: Dict[str, str], use_activity_weights: str):
        """
        Checks if the current trial should be processed, and retrieves activity classification info if yes.
        """
        if bool(self.only_trial) and (self.only_trial not in trial_name): return None

        activity_type = class_dict[trial_name]
        
        if "walking" in activity_type and (use_activity_weights == "sep-walking"):
            activity_type_coarse = activity_type  # keep walking specifications so can upweight overground vs. treadmill vs. ramp individually for activity type weights
        else:
            activity_type_coarse = activity_type.split('_')[0]
        # Modifications to stored class labels:
        if activity_type_coarse == 'sit-to-stand':  # grouping together
            activity_type_coarse = 'squat'
            activity_type = 'squat'
        if activity_type_coarse == 'transition':  # grouping together
            activity_type_coarse = 'other'
            activity_type = 'other'
        
        if self.is_training and bool(self.leave_out_activity) and (self.leave_out_activity in activity_type.lower()):  # only leave out activities during training
            return None
        
        if bool(self.only_activity):
            
            if self.only_activity == "squat":  # 'jump_squatjump' special case
                if "jump" in activity_type.lower():
                    return None
                if "squat" not in activity_type.lower():
                    return None
            else:  # regular cases
                if self.only_activity not in activity_type.lower():
                    return None
                
        return activity_type, activity_type_coarse

    def _get_trial_feats_data(self, trial_name: str, activity_type: str, h5_file: h5py.File) -> Tuple[Dict[str, ndarray], int]:
        """
        Loads and optionally normalizes a trial's features from an h5 file.
        """

        trial_data = {}

        # Store missing GRF labels from .h5 files
        if "missing_grf" in h5_file[trial_name]:
            trial_data["missing_grf"] = h5_file[trial_name]["missing_grf"][:]

        # Some additional pre-processing, building off of precompute_features:
        if self.mask_zmp_feats:  # get mask from F_zmp
            F_zmp = h5_file[trial_name][f'F_zmp_in_{self.ref_frame}_frame'][:]
            F_zmp = np.linalg.norm(F_zmp, axis=-1)
            zmp_mask = F_zmp < 10.0  # in Newtons

        if self.filter_vel_feats:
            fc = CUTOFF_FREQS_LOOKUP[activity_type.split('_')[0]]
            b, a = butterworth_lowpass_numpy(fs = 100, fc = fc, order = 4)

        # Process feature by feature:
        for feat in h5_file[trial_name].keys():

            if feat in self.h5_featname_to_datakey_all:
                curr_feat_data = h5_file[trial_name][feat][:]

                # Figure out if this feature is one we need to normalize
                feat_key = None
                if self.normalize_inputs and feat in self.datakey_to_h5_featname_inputs.values():
                    feat_key = self.h5_featname_to_datakey_all[feat]
                elif self.normalize_outputs and feat in self.datakey_to_h5_featname_outputs.values() and feat != "contact_class":
                    feat_key = self.h5_featname_to_datakey_all[feat]

                # If we have a valid feature key, do normalization
                if feat_key:
                    mean = self.train_norm_stats[feat_key]['mean']
                    std = self.train_norm_stats[feat_key]['std']
                    std_epsilon = 1e-8  # buffer for very small std
                    valid_std_mask = std > std_epsilon
                    curr_feat_data[:, valid_std_mask] = (curr_feat_data[:, valid_std_mask] - mean[valid_std_mask]) / std[valid_std_mask]
                    curr_feat_data[:, ~valid_std_mask] = 0
                    curr_feat_data = np.nan_to_num(curr_feat_data, nan=0.0)
                
                if self.mask_zmp_feats and 'zmp' in feat:
                    curr_feat_data[zmp_mask, :] = 0.0

                if self.filter_vel_feats and "vel" in feat:
                    for c in range(curr_feat_data.shape[-1]):
                        curr_feat_data[:, c] = filtfilt_numpy(curr_feat_data[:, c], b, a)

                trial_data[feat] = curr_feat_data

        # Preload transformation matrices used during analysis
        if not self.is_training:
            transform_keys = ["p_R_g_all", "p_T_g_all", 
                            *[f"{body_name}_T_g_all" for body_name in self.contact_bodies]]
            for key in transform_keys:
                if key in h5_file[trial_name]:
                    trial_data[key] = h5_file[trial_name][key][:]

        # Also return trial length
        trial_length = h5_file[trial_name]["pos"].shape[0]

        return trial_data, trial_length


    def __init__(self,
                 data_path: str,
                 feats_data_path: str,
                 window_size: int,
                 geometry_folder: str,
                 device: torch.device = torch.device('cpu'),
                 dtype: torch.dtype = torch.float32,
                 testing_with_short_dataset: bool = False,
                 stride: int = 1,
                 output_data_format: str = 'last_frame',
                 output_history_as_inputs: bool = False,
                 output_history_noise: bool = False,
                 is_training: bool = False,
                 leave_out_activity: str = '',
                 only_activity: str = '',
                 ref_frame: str = 'world',
                 use_intermed_supervision: bool = False,
                 normalize_inputs: bool = False,
                 normalize_outputs: bool = False,
                 first_foot_stance: bool = False,
                 second_foot_stance: bool = False,
                 only_trial: str = '',
                 mask_zmp_feats: bool = False,
                 filter_vel_feats: bool = False,
                 use_activity_weights: str = None,
                 dataset_window_method: str = "exclude_first_last",
                 window_last_frame: bool = False,
                 only_datasets: List[str] = None,
                 leave_out_datasets: List[str] = None,
                 inputs_keys: List[str] = None,
                 outputs_keys: List[str] = None):
        self.data_path = data_path
        self.feats_data_path = feats_data_path
        self.stride = stride
        self.output_data_format = output_data_format
        self.subject_paths = []
        self.window_size = window_size
        self.geometry_folder = geometry_folder
        self.device = device
        self.dtype = dtype
        self.windows = []
        self.contact_bodies = []
        self.output_history_as_inputs = output_history_as_inputs
        self.output_history_noise = output_history_noise
        self.is_training = is_training
        self.leave_out_activity = leave_out_activity.lower()
        self.only_activity = only_activity.lower()
        self.only_datasets = only_datasets
        self.leave_out_datasets = leave_out_datasets
        assert (bool(self.leave_out_activity) and not bool(self.only_activity)) or (bool(self.only_activity) and not bool(self.leave_out_activity)) or (not bool(self.leave_out_activity) and not bool(self.only_activity))
        self.ref_frame = ref_frame
        self.use_intermed_supervision = use_intermed_supervision
        self.normalize_inputs = normalize_inputs
        self.normalize_outputs = normalize_outputs
        self.first_foot_stance = first_foot_stance
        self.second_foot_stance = second_foot_stance
        if self.second_foot_stance: assert self.first_foot_stance
        self.only_trial = only_trial
        self.mask_zmp_feats = mask_zmp_feats
        self.filter_vel_feats = filter_vel_feats
        self.use_activity_weights = use_activity_weights
        self.dataset_window_method = dataset_window_method
        self.window_last_frame = window_last_frame
        if self.window_last_frame: assert self.output_data_format == "last_frame"
        self.inputs_keys = inputs_keys
        self.outputs_keys = outputs_keys

        self.all_data = {}
        self.activity_type_weights = {}
        self.datakey_to_h5_featname_inputs = {}
        self.datakey_to_h5_featname_outputs = {}
        self.h5_featname_to_datakey_all = {}
        self.train_norm_stats = {}

        # Walk the folder path and gather subject/subject split .h5 feature files
        if os.path.isdir(feats_data_path):
            for root, _, files in os.walk(feats_data_path):
                for file in files:
                    if file.endswith(".h5") and not file.startswith('.'):
                        self.subject_paths.append(os.path.join(root, file))
        else:
            assert feats_data_path.endswith(".h5") and not os.path.basename(feats_data_path).startswith('.')
            self.subject_paths.append(feats_data_path)
        
        # Dataset selection modifications
        if self.only_datasets is not None:
            self.subject_paths = [path for path in self.subject_paths if any(dataset.lower() in path.lower() for dataset in self.only_datasets)]

        if self.leave_out_datasets:
            leave_out = [d.lower() for d in self.leave_out_datasets]
            self.subject_paths = [path for path in self.subject_paths if not any(d in path.lower() for d in leave_out)]

        if testing_with_short_dataset:
            if len(self.subject_paths) >= 3:
                selected_indices = np.random.choice(len(self.subject_paths), len(self.subject_paths) // 3, replace=False)
                self.subject_paths = [self.subject_paths[i] for i in selected_indices]
            max_num_trials = 5
            print(f"Reduced number of subjects to {len(self.subject_paths)}.")
            print(f"Subjects list: {self.subject_paths}")
            print(f"Max num trials per subject: {max_num_trials}")
        
        print(f"Subject paths: {self.subject_paths=}")
        self.subject_indices = {subject_path: i for i, subject_path in enumerate(self.subject_paths)}

        # Get some dataset-wide params  (using AddBiomechanics Dataset msk model params)
        # Get the number of degrees of freedom for this dataset
        self.num_dofs = 23
        assert len(SkeletonNames.DOF_NAMES) == self.num_dofs, "Mismatch between provided num DoFs and DoF names"
        # Get the number of joints for this dataset
        self.num_joints = 12
        assert len(SkeletonNames.JOINT_NAMES) == self.num_joints, "Mismatch between provided num joints and joint names"
        # Get the contact bodies for this subject, and put them into a consistent order for the dataset
        self.contact_bodies = SkeletonNames.CONTACT_BODY_NAMES

        # Init a dict to store number of windows associated with each activity type:
        if self.use_activity_weights == "sep-walking":
            walking_keys = ['walking_treadmill', 'walking_overground', 'walking_ramp']
        # elif self.use_activity_weights == "default":
        else:
            walking_keys = ['walking']
        activity_type_counts = {key: 0 for key in ['running', 'squat', 'stairs', 'jump', 'lunge', 'standing', 'other', 'cut'] + walking_keys}

        # Map datakeys to h5 featnames
        self.datakey_to_h5_featname_inputs = {
                              InputDataKeys.POS: 'pos',
                              InputDataKeys.VEL: 'vel',
                              InputDataKeys.ACC: 'acc',
                              InputDataKeys.JOINT_CENTERS: f'joint_centers_in_{self.ref_frame}_frame',
                              InputDataKeys.ROOT_LINEAR_VEL: f'root_linear_vel_in_{self.ref_frame}_frame',
                              InputDataKeys.ROOT_LINEAR_ACC: f'root_linear_acc_in_{self.ref_frame}_frame',
                              InputDataKeys.ROOT_ANGULAR_VEL: f'root_angular_vel_in_{self.ref_frame}_frame',
                              InputDataKeys.ROOT_ANGULAR_ACC: f'root_angular_acc_in_{self.ref_frame}_frame',
                              InputDataKeys.COM_ACC_KIN: f'com_acc_in_{self.ref_frame}_frame_kin',
                              InputDataKeys.WHOLE_BODY_ANGULAR_MOMENTUM: f'wbam_in_{ref_frame}_frame',
                              InputDataKeys.COM_POS_KIN: f'com_pos_in_{self.ref_frame}_frame_kin',
                              InputDataKeys.ROOT_POS_HISTORY_IN_ROOT_FRAME: 'root_pos_history_in_root_frame',
                              InputDataKeys.ROOT_EULER_HISTORY_IN_ROOT_FRAME: 'root_euler_history_in_root_frame',
                              InputDataKeys.HEEL_POS: f'heel_pos_in_{self.ref_frame}_frame',
                              InputDataKeys.HEEL_VEL: f'heel_vel_in_{self.ref_frame}_frame',
                              InputDataKeys.TOES_POS: f'toes_pos_in_{self.ref_frame}_frame',
                              InputDataKeys.TOES_VEL: f'toes_vel_in_{self.ref_frame}_frame',
                              InputDataKeys.F_ZMP: f'F_zmp_in_{ref_frame}_frame',
                              InputDataKeys.R_ZMP: f'R_zmp_in_{ref_frame}_frame',
                              InputDataKeys.M_ZMP: f'M_zmp_in_{ref_frame}_frame'
        }

        if self.inputs_keys is not None: self.datakey_to_h5_featname_inputs = {k: v for k, v in self.datakey_to_h5_featname_inputs.items() if k in self.inputs_keys}
        self.h5_featname_to_datakey_all = {v: k for k, v in self.datakey_to_h5_featname_inputs.items()}

        self.datakey_to_h5_featname_outputs = {
                              OutputDataKeys.TAU: 'tau',
                              OutputDataKeys.GROUND_CONTACT_WRENCHES: f'ground_contact_wrenches_in_{ref_frame}_frame',
                              OutputDataKeys.GROUND_CONTACT_COPS: f'ground_contact_cops_in_{ref_frame}_frame',
                              OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME: 'cop_in_body_frame',
                              OutputDataKeys.GROUND_CONTACT_TORQUES: f'ground_contact_torques_in_{ref_frame}_frame',
                              OutputDataKeys.GROUND_CONTACT_FORCES: f'ground_contact_forces_in_{ref_frame}_frame',
                              OutputDataKeys.CONTACT: 'contact_class'
                              }
        if self.outputs_keys is not None: self.datakey_to_h5_featname_outputs = {k: v for k, v in self.datakey_to_h5_featname_outputs.items() if k in self.outputs_keys}
        
        # For intermediate supervision
        if self.use_intermed_supervision:
            self.body_acc_keys = [OutputDataKeys.TORSO_ACC, OutputDataKeys.PELVIS_ACC, OutputDataKeys.FEMUR_R_ACC, OutputDataKeys.FEMUR_L_ACC, OutputDataKeys.TIBIA_R_ACC, OutputDataKeys.TIBIA_L_ACC, OutputDataKeys.TALUS_R_ACC, OutputDataKeys.TALUS_L_ACC, OutputDataKeys.CALCN_R_ACC, OutputDataKeys.CALCN_L_ACC]
            for body_acc_key in self.body_acc_keys:
                body_name = body_acc_key.split('_Acc')[0]
                self.datakey_to_h5_featname_outputs[body_acc_key] = f'{body_name}_acc_in_{self.ref_frame}_frame'
        
        self.h5_featname_to_datakey_all.update({v: k for k, v in self.datakey_to_h5_featname_outputs.items()})

        # Load training set normalization stats
        if self.normalize_inputs or self.normalize_outputs:
            train_norm_stats_keys = list(self.datakey_to_h5_featname_inputs.keys()) if self.normalize_inputs else []
            if self.normalize_outputs: train_norm_stats_keys.extend(key for key in self.datakey_to_h5_featname_outputs if key!= OutputDataKeys.CONTACT)
            self.train_norm_stats = {key: {} for key in train_norm_stats_keys}
            with open(os.path.join(os.path.dirname(data_path), "train_norm_stats.json"), "r") as f:
                train_norm_stats_og = json.load(f)
                if self.normalize_inputs:
                    for datakey, h5_featname in self.datakey_to_h5_featname_inputs.items():
                        self.train_norm_stats[datakey]['mean'] = np.array(train_norm_stats_og[h5_featname]['mean'])
                        self.train_norm_stats[datakey]['std'] = np.array(train_norm_stats_og[h5_featname]['std'])
                if self.normalize_outputs:
                    for datakey, h5_featname in self.datakey_to_h5_featname_outputs.items():
                        self.train_norm_stats[datakey]['mean'] = np.array(train_norm_stats_og[h5_featname]['mean'])
                        self.train_norm_stats[datakey]['std'] = np.array(train_norm_stats_og[h5_featname]['std'])
        
        # count how many potential windows omitted
        total_possible_num_windows = 0
        num_excluded_windows = 0

        # # ITERATE THROUGH SUBJECT FILES AND PRELOAD DATA AND WINDOWS INFO # #
        for i, subject_path in enumerate(self.subject_paths):

            # Get subject's activity classifications:
            class_path = Path(subject_path).with_suffix(".npy")
            class_dict = load_class_dict(class_path)

            # Preload input/output data from h5 files, and normalize if needed
            with h5py.File(subject_path, 'r') as h5_file:
                subject_data = {}

                # Store mass/height from h5 file
                subject_data["__meta__"] = {"mass": float(h5_file.attrs["mass"]),
                                            "height": float(h5_file.attrs["height"])}
                
                # # ITERATE THROUGH TRIALS PER SUBJECT FILE # #
                for trial_index, trial_name in enumerate(h5_file.keys()):
                    if testing_with_short_dataset and trial_index >= max_num_trials: break

                    activity_info = self._get_activity_if_valid(trial_name, class_dict, self.use_activity_weights)
                    if activity_info is None: continue  # skip this trial
                    else: activity_type, activity_type_coarse = activity_info

                    if "tiziana2019" in subject_path.lower() and "stairs" in activity_type.lower(): continue  # skip Tiziana stairs trials because CoP is far below foot, but these are already excluded from data
                    
                    trial_data, trial_length = self._get_trial_feats_data(trial_name, activity_type, h5_file)
                    subject_data[trial_name] = trial_data

                    # # # # # # # # # # START PREP WINDOWS # # # # # # # # # # 
                    
                    # Collect missing GRF frame info
                    if "missing_grf" in trial_data:
                        probably_missing_grf: ndarray = trial_data["missing_grf"]
                    else:  # use old way from .b3d
                        subj = nimble.biomechanics.SubjectOnDisk(str(Path(subject_path).with_suffix(".b3d")))
                        b3d_trial_ix = None
                        for b3d_ti in range(subj.getNumTrials()):
                            if subj.getTrialName(b3d_ti) == trial_name:
                                b3d_trial_ix = b3d_ti
                                break
                        probably_missing_grf: List[bool] = [reason != nimble.biomechanics.MissingGRFReason.notMissingGRF for reason
                                                    in subj.getMissingGRF(b3d_trial_ix)]
                    #probably_missing_grf = [False] * trial_length  # set all to no missing GRF

                    # # # # ONLY LOOK AT STANCE (for plotting and inference) # # # #
                    if self.first_foot_stance or self.second_foot_stance:  
                        assert bool(self.only_activity)

                        # Detect stance phases
                        # Method 1: based on AddBiomechanics contact labels
                        #contact_array = trial_data['contact_class']

                        # Method 2: based on GRF data
                        grf_thresh = 5.0  # Newtons
                        grf_data = trial_data[f'ground_contact_forces_in_{self.ref_frame}_frame']
                        contact_array = np.zeros((grf_data.shape[0], 2))
                        contact_array[:, 0] = (grf_data[:, 1] > grf_thresh)
                        contact_array[:, 1] = (grf_data[:, 4] > grf_thresh)
                        
                        # For squat related tasks
                        pelvis_ty_ix = SkeletonNames.DOF_NAMES.index("pelvis_ty")
                        pelvis_ty = trial_data['pos'][:, pelvis_ty_ix]

                        assert contact_array.shape[-1] == 2, "Only two contact bodies"
                        stance_ixs: List[List] = []
                        if self.only_activity == "jump":
                            if self.first_foot_stance: stance_ixs.append(get_stance_ixs_jump(contact_array[:, 0], window_size=self.window_size, zero_pad_length=10))
                            if self.second_foot_stance: stance_ixs.append(get_stance_ixs_jump(contact_array[:, 1], window_size=self.window_size, zero_pad_length=10))
                        elif self.only_activity == "jump_squatjump":
                            if self.first_foot_stance: stance_ixs.append(get_stance_ixs_squatjump(contact_array[:, 0], pelvis_ty, self.window_size, zero_pad_length=10))
                            if self.second_foot_stance: stance_ixs.append(get_stance_ixs_squatjump(contact_array[:, 1], pelvis_ty, self.window_size, zero_pad_length=10))
                        elif "squat" in self.only_activity:
                            if self.first_foot_stance: stance_ixs.append(get_stance_ixs_squat(pelvis_ty, self.window_size))
                            if self.second_foot_stance: stance_ixs.append(get_stance_ixs_squat(pelvis_ty, self.window_size))
                        else:
                            if "walking" in self.only_activity:
                                expected_stance_time = 0.6
                                stance_time_buffer = 0.1
                                # for stroke:
                                # expected_stance_time = 2.1
                                # stance_time_buffer = 1.9
                            elif "running" in self.only_activity:
                                expected_stance_time = 0.20
                                stance_time_buffer = 0.15
                            elif "stairs" in self.only_activity:
                                expected_stance_time = 0.5
                                stance_time_buffer = 0.1
                            if self.first_foot_stance: stance_ixs.append(get_stance_ixs_gait(contact_array[:, 0], window_size=self.window_size, sampling_rate=100, expected_stance_time=expected_stance_time, stance_time_buffer=stance_time_buffer))
                            if self.second_foot_stance: stance_ixs.append(get_stance_ixs_gait(contact_array[:, 1], window_size=self.window_size, sampling_rate=100, expected_stance_time=expected_stance_time, stance_time_buffer=stance_time_buffer))
                        # Collect windows:
                        for foot, foot_stance_ixs in enumerate(stance_ixs):
                            for stance_num, foot_stance_ix in enumerate(foot_stance_ixs):
                                start_ix, end_ix = foot_stance_ix
                                stance_window_start = (start_ix - self.window_size) + 1  # the very start of the relevant data for given stance
                                stance_window_stop = (end_ix - self.window_size) + 2 # the very end of the relevant data for given stance (i.e., the start ix of last window); +2 since range is exclusive at end; create windows from current stance phase
                                
                                # additional boundary checks and calculating total num windows
                                assert 0 <= start_ix <= end_ix < trial_length
                                assert stance_window_start >= 0
                                num_stance_windows = stance_window_stop - stance_window_start
                                assert num_stance_windows == end_ix - start_ix + 1

                                # Require the detected stance to satisfy the trial-edge policy.
                                if self.dataset_window_method == "exclude_first_two_last":
                                    valid_bounds = (start_ix >= 1 and end_ix <= trial_length - 3)
                                elif self.dataset_window_method == "exclude_first_last":
                                    valid_bounds = (start_ix >= 1 and end_ix <= trial_length - 2)
                                elif self.dataset_window_method == "exclude_last":
                                    valid_bounds = (start_ix >= 0 and end_ix <= trial_length - 2)
                                elif self.dataset_window_method == "exclude_none":
                                    valid_bounds = (start_ix >= 0 and end_ix <= trial_length - 1)

                                if not valid_bounds:
                                    continue

                                # Require the entire stance to have valid GRF according to the selected
                                # GRF-validation behavior.
                                total_possible_num_windows += num_stance_windows
                                if self.window_last_frame:
                                    # Every prediction target in the stance must have valid GRF.
                                    valid_grf = not any(probably_missing_grf[start_ix:end_ix + 1])
                                else:
                                    # Every input-context and target frame used across the stance must
                                    # have valid GRF.
                                    valid_grf = not any(probably_missing_grf[stance_window_start:end_ix + 1])

                                if not valid_grf:
                                    num_excluded_windows += num_stance_windows
                                    continue
                                
                                # After all previous checks, entire stance is valid, so retain all windows
                                start_t, end_t = start_ix / 100, end_ix / 100
                                print(f"{os.path.basename(subject_path)} trial {trial_name}: START: {start_t} s --> END: {end_t} s")
                                for window_start in range(stance_window_start, stance_window_stop):
                                    last_frame = window_start + self.window_size - 1     
                                    assert start_ix <= last_frame <= end_ix
                                    self.windows.append((i, trial_name, trial_length, window_start, activity_type, foot, stance_num))
                                    activity_type_counts[activity_type_coarse] += 1


                    # # # # DON'T LOOK ONLY AT STANCE # # # #
                    else:
                        if self.dataset_window_method == "exclude_first_two_last":
                            window_start_range = range(1, max(trial_length - self.window_size - 1, 0))
                        elif self.dataset_window_method == "exclude_first_last":
                            window_start_range = range(1, max(trial_length - self.window_size, 0))
                        elif self.dataset_window_method == "exclude_last":
                            window_start_range = range(0, max(trial_length - self.window_size, 0))
                        elif self.dataset_window_method == "exclude_none":
                            window_start_range = range(0, max(trial_length - self.window_size + 1, 0))

                        for window_start in window_start_range:
                            total_possible_num_windows += 1
                            last_frame_ix = window_start + self.window_size - 1

                            if self.window_last_frame:
                                valid_grf = (last_frame_ix < trial_length) and (not probably_missing_grf[last_frame_ix])
                            else:
                                valid_grf = not any(probably_missing_grf[window_start:(last_frame_ix + 1)])

                            if valid_grf:
                                assert last_frame_ix < trial_length
                                self.windows.append((i, trial_name, trial_length, window_start, activity_type, -1, -1))
                                activity_type_counts[activity_type_coarse] += 1
                            else:
                                num_excluded_windows += 1

                    # # # # # # # # END PREP WINDOWS # # # # # # # # #

                self.all_data[i] = subject_data
                print(f"Finished preloading windows and h5 data {i+1} / {len(self.subject_paths)}")
            
        # Create activity imbalance weights dict
        activity_type_counts = {key: value for key, value in activity_type_counts.items() if value != 0}  # remove unrepresented activities
        total_windows = sum(activity_type_counts.values())
        self.activity_type_weights = {activity: total_windows / count for activity, count in activity_type_counts.items()}
        if self.only_activity: assert len(self.activity_type_weights) == 1, f"Using {self.only_activity} but num detected activity types != 1: {[k for k in self.activity_type_weights]}"
        print(f"ACTIVITY TYPE WEIGHTS: {self.activity_type_weights}")

        # Window calcs
        print(f"TOTAL POSSIBLE NUM WINDOWS: {total_possible_num_windows}")
        print(f"NUM EXCLUDED WINDOWS: {num_excluded_windows}")
        print(f"TOTAL VALID WINDOWS: {total_windows}")

    def __len__(self):
        return len(self.windows)
        #return 50  # for faster training

    def __getitem__(self, index: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], int, int, str, int, int, int]:
        
        assert self.stride == 1

        # Get the subject and trial info for this index
        subject_index, trial_name, trial_length, window_start, activity_type, foot, stance_num = self.windows[index]
        mass = self.all_data[subject_index]["__meta__"]["mass"]
        height = self.all_data[subject_index]["__meta__"]["height"]
        og_trial_length = trial_length

        # Init input and label dicts
        input_dict: Dict[str, torch.Tensor] = {}
        label_dict: Dict[str, torch.Tensor] = {}

        # Get preloaded data    
        curr_data: h5py.Group = self.all_data[subject_index][trial_name]

        with torch.no_grad():
            # # ADD INPUTS # #
            for datakey, h5_featname in self.datakey_to_h5_featname_inputs.items():
                # Special checks:
                if datakey in [InputDataKeys.ROOT_POS_HISTORY_IN_ROOT_FRAME, InputDataKeys.ROOT_EULER_HISTORY_IN_ROOT_FRAME]:
                    # if self.ref_frame == 'root':
                    #     input_dict[datakey] = tensorfy_data(curr_data[h5_featname][:], window_start, self.window_size, og_trial_length, self.dtype, start_index=None)
                    # elif self.ref_frame == 'world':
                        continue  # skip
                elif datakey in [InputDataKeys.F_ZMP, InputDataKeys.M_ZMP, InputDataKeys.R_ZMP] and f'F_zmp_in_{self.ref_frame}_frame' in curr_data:
                    input_dict[InputDataKeys.F_ZMP] = tensorfy_data(curr_data[self.datakey_to_h5_featname_inputs[InputDataKeys.F_ZMP]][:] / mass, window_start, self.window_size, og_trial_length, self.dtype, start_index=None)
                    input_dict[InputDataKeys.M_ZMP] = tensorfy_data(curr_data[self.datakey_to_h5_featname_inputs[InputDataKeys.M_ZMP]][:] / mass, window_start, self.window_size, og_trial_length, self.dtype, start_index=None)
                    input_dict[InputDataKeys.R_ZMP] = tensorfy_data(curr_data[self.datakey_to_h5_featname_inputs[InputDataKeys.R_ZMP]][:], window_start, self.window_size, og_trial_length, self.dtype, start_index=None)
                else:  # add normally
                    input_dict[datakey] = tensorfy_data(curr_data[h5_featname][:], window_start, self.window_size, og_trial_length, self.dtype, start_index=None)


            # # ADD OUTPUTS (and mass normalize) # #
            # The output dictionary contains a single frame, the last frame in the window if output_data_format is 2d
            # else it contains outputs for all the frames in first_passes
            start_index = 0 if self.output_data_format == 'all_frames' else -1

            label_dict[OutputDataKeys.TAU] = tensorfy_data(curr_data['tau'][:] / mass, window_start, self.window_size, og_trial_length, self.dtype, start_index=start_index)
            #label_dict[OutputDataKeys.COM_ACC] = tensorfy_data(curr_data[f'com_acc_in_{self.ref_frame}_frame_dyn'][:], window_start, self.window_size, og_trial_length, self.dtype, start_index=start_index)
            if self.outputs_keys is None or OutputDataKeys.GROUND_CONTACT_COPS in self.outputs_keys: label_dict[OutputDataKeys.GROUND_CONTACT_COPS] = tensorfy_data(curr_data[f'ground_contact_cops_in_{self.ref_frame}_frame'][:], window_start, self.window_size, og_trial_length, self.dtype, start_index=start_index)
            label_dict[OutputDataKeys.GROUND_CONTACT_TORQUES] = tensorfy_data(curr_data[f'ground_contact_torques_in_{self.ref_frame}_frame'][:] / mass, window_start, self.window_size, og_trial_length, self.dtype, start_index=start_index)
            label_dict[OutputDataKeys.GROUND_CONTACT_FORCES] = tensorfy_data(curr_data[f'ground_contact_forces_in_{self.ref_frame}_frame'][:] / mass, window_start, self.window_size, og_trial_length, self.dtype, start_index=start_index)
            if self.outputs_keys is None or OutputDataKeys.CONTACT in self.outputs_keys: label_dict[OutputDataKeys.CONTACT] = tensorfy_data(curr_data['contact_class'][:], window_start, self.window_size, og_trial_length, self.dtype, start_index=start_index)  # we do not normalize classification labels
            #label_dict[OutputDataKeys.COM_POS] = tensorfy_data(curr_data[f'com_pos_in_{self.ref_frame}_frame_dyn'][:], window_start, self.window_size, og_trial_length, self.dtype, start_index=start_index)
            if self.outputs_keys is None or OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME in self.outputs_keys: label_dict[OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME] = tensorfy_data(curr_data['cop_in_body_frame'][:], window_start, self.window_size, og_trial_length, self.dtype, start_index=start_index)

            # Wrench data
            wrench = curr_data[f'ground_contact_wrenches_in_{self.ref_frame}_frame'][:]
            label_dict[OutputDataKeys.GROUND_CONTACT_WRENCHES] = tensorfy_data(wrench / mass, window_start, self.window_size, og_trial_length, self.dtype, start_index=start_index)
            origin_moment_data = np.hstack((wrench[:, 0:3], wrench[:, 6:9]))
            label_dict[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT] = tensorfy_data(origin_moment_data / mass, window_start, self.window_size, og_trial_length, self.dtype, start_index=start_index)
            # Total loads + distribution
            # label_dict[OutputDataKeys.TOTAL_GROUND_CONTACT_FORCES] = label_dict[OutputDataKeys.GROUND_CONTACT_FORCES][:, 0:3] + label_dict[OutputDataKeys.GROUND_CONTACT_FORCES][:, 3:6]
            # label_dict[OutputDataKeys.TOTAL_GROUND_CONTACT_ORIGIN_MOMENT] = label_dict[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT][:, 0:3] + label_dict[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT][:, 3:6]
            # label_dict[OutputDataKeys.TOTAL_GROUND_CONTACT_TORQUES] = label_dict[OutputDataKeys.GROUND_CONTACT_TORQUES][:, 0:3] + label_dict[OutputDataKeys.GROUND_CONTACT_TORQUES][:, 3:6]
            # label_dict[OutputDataKeys.TOTAL_GRF_DISTRIBUTION] = torch.concat([torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_FORCES][:, 0:3])/(torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_FORCES][:, 0:3]) + torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_FORCES][:, 3:6])),
            #                                                              torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_FORCES][:, 3:6])/(torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_FORCES][:, 0:3]) + torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_FORCES][:, 3:6]))],
            #                                                              dim=-1)
            # label_dict[OutputDataKeys.TOTAL_GRM_DISTRIBUTION] = torch.concat([torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT][:, 0:3])/(torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT][:, 0:3]) + torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT][:, 3:6])),
            #                                                              torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT][:, 3:6])/(torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT][:, 0:3]) + torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT][:, 3:6]))],
            #                                                              dim=-1)
            # label_dict[OutputDataKeys.TOTAL_VERT_TORQUES_DISTRIBUTION] = torch.concat([torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_TORQUES][:, 0:3])/(torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_TORQUES][:, 0:3]) + torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_TORQUES][:, 3:6])),
            #                                                              torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_TORQUES][:, 3:6])/(torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_TORQUES][:, 0:3]) + torch.abs(label_dict[OutputDataKeys.GROUND_CONTACT_TORQUES][:, 3:6]))],
            #                                                              dim=-1)
            # # Replace nans in load dist with 0
            # label_dict[OutputDataKeys.TOTAL_GRF_DISTRIBUTION][torch.isnan(label_dict[OutputDataKeys.TOTAL_GRF_DISTRIBUTION])] = 0
            # assert torch.all(label_dict[OutputDataKeys.TOTAL_GRF_DISTRIBUTION] >= 0) and torch.all(label_dict[OutputDataKeys.TOTAL_GRF_DISTRIBUTION] <= 1), "OutputDataKeys.TOTAL_GRF_DISTRIBUTION values must be between 0 and 1."
            # label_dict[OutputDataKeys.TOTAL_GRM_DISTRIBUTION][torch.isnan(label_dict[OutputDataKeys.TOTAL_GRM_DISTRIBUTION])] = 0
            # assert torch.all(label_dict[OutputDataKeys.TOTAL_GRM_DISTRIBUTION] >= 0) and torch.all(label_dict[OutputDataKeys.TOTAL_GRM_DISTRIBUTION] <= 1), "OutputDataKeys.TOTAL_GRM_DISTRIBUTION values must be between 0 and 1."
            # label_dict[OutputDataKeys.TOTAL_VERT_TORQUES_DISTRIBUTION][torch.isnan(label_dict[OutputDataKeys.TOTAL_VERT_TORQUES_DISTRIBUTION])] = 0
            # assert torch.all(label_dict[OutputDataKeys.TOTAL_VERT_TORQUES_DISTRIBUTION] >= 0) and torch.all(label_dict[OutputDataKeys.TOTAL_VERT_TORQUES_DISTRIBUTION] <= 1), "OutputDataKeys.TOTAL_VERT_TORQUES_DISTRIBUTION values must be between 0 and 1."

            # For intermediate supervision
            if self.use_intermed_supervision:
                for body_acc_key in self.body_acc_keys:
                    label_dict[body_acc_key] = tensorfy_data(curr_data[self.datakey_to_h5_featname_outputs[body_acc_key]][:], window_start, self.window_size, og_trial_length, self.dtype, start_index=0)

            # Transformation matrices if saved
            if 'p_R_g_all' in list(curr_data.keys()): label_dict['p_R_g_all'] = tensorfy_data(curr_data['p_R_g_all'][:], window_start, self.window_size, og_trial_length, self.dtype, start_index=start_index)
            if 'p_T_g_all' in list(curr_data.keys()): label_dict['p_T_g_all'] = tensorfy_data(curr_data['p_T_g_all'][:], window_start, self.window_size, og_trial_length, self.dtype, start_index=start_index)
            for body_name in self.contact_bodies:
                body_T_g_all_name = f'{body_name}_T_g_all'
                if body_T_g_all_name in list(curr_data.keys()):
                    label_dict[body_T_g_all_name] = tensorfy_data(curr_data[body_T_g_all_name][:], window_start, self.window_size, og_trial_length, self.dtype, start_index=start_index)


            # Add context window history of outputs as inputs. We use the whole context window except for the last frame,
            # which we set to zeros.  # NOTE: OBSOLETE
            if self.output_history_as_inputs:
                assert (self.output_data_format == 'last_frame')
                # Init for iterating through contact bodies
                input_dict[InputDataKeys.OUTPUT_HISTORY_COPS]     = torch.zeros((self.window_size, len(self.contact_bodies) * 3), dtype=self.dtype)
                input_dict[InputDataKeys.OUTPUT_HISTORY_FORCES]   = torch.zeros((self.window_size, len(self.contact_bodies) * 3), dtype=self.dtype)
                input_dict[InputDataKeys.OUTPUT_HISTORY_TORQUES]  = torch.zeros((self.window_size, len(self.contact_bodies) * 3), dtype=self.dtype)
                input_dict[InputDataKeys.OUTPUT_HISTORY_WRENCHES] = torch.zeros((self.window_size, len(self.contact_bodies) * 6), dtype=self.dtype)
                input_dict[InputDataKeys.OUTPUT_HISTORY_ORIGIN_MOMENTS]  = torch.zeros((self.window_size, len(self.contact_bodies) * 3), dtype=self.dtype)
                input_dict[InputDataKeys.OUTPUT_HISTORY_CONTACTS] = torch.zeros((self.window_size, len(self.contact_bodies) * 1), dtype=self.dtype)

                input_dict[InputDataKeys.OUTPUT_HISTORY_COPS][:-1, :]     = label_dict[OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME][:-1, :]
                input_dict[InputDataKeys.OUTPUT_HISTORY_FORCES][:-1, :]   = label_dict[OutputDataKeys.GROUND_CONTACT_FORCES][:-1, :]
                input_dict[InputDataKeys.OUTPUT_HISTORY_TORQUES][:-1, :]  = label_dict[OutputDataKeys.GROUND_CONTACT_TORQUES][:-1, :]
                input_dict[InputDataKeys.OUTPUT_HISTORY_WRENCHES][:-1, :] = label_dict[OutputDataKeys.GROUND_CONTACT_WRENCHES][:-1, :]
                input_dict[InputDataKeys.OUTPUT_HISTORY_ORIGIN_MOMENTS][:-1, :] = label_dict[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT][:-1, :]
                input_dict[InputDataKeys.OUTPUT_HISTORY_CONTACTS][:-1, :] = label_dict[OutputDataKeys.CONTACT][:-1, :]
                # Instead of zeros for last frame in contact output history inputs, use second to last frame
                input_dict[InputDataKeys.OUTPUT_HISTORY_CONTACTS][-1, :]  = label_dict[OutputDataKeys.CONTACT][-2, :]

                # Add noise to the output history inputs (but keep zeros for last frame)
                if self.output_history_noise:
                    # Set up random seed for adding noise to output history inputs based on batch no. and if training set
                    seed_offset = 0 if self.is_training else 500000
                    torch.manual_seed(index + seed_offset)
                    noise_std = 0.1
                    input_dict[InputDataKeys.OUTPUT_HISTORY_COPS][:-1, :]     = input_dict[InputDataKeys.OUTPUT_HISTORY_COPS][:-1, :] + (torch.randn_like(input_dict[InputDataKeys.OUTPUT_HISTORY_COPS][:-1, :]) * noise_std)
                    input_dict[InputDataKeys.OUTPUT_HISTORY_FORCES][:-1, :]   = input_dict[InputDataKeys.OUTPUT_HISTORY_FORCES][:-1, :] + (torch.randn_like(input_dict[InputDataKeys.OUTPUT_HISTORY_FORCES][:-1, :]) * noise_std)
                    input_dict[InputDataKeys.OUTPUT_HISTORY_TORQUES][:-1, :]  = input_dict[InputDataKeys.OUTPUT_HISTORY_TORQUES][:-1, :] + (torch.randn_like(input_dict[InputDataKeys.OUTPUT_HISTORY_TORQUES][:-1, :]) * noise_std)
                    input_dict[InputDataKeys.OUTPUT_HISTORY_WRENCHES][:-1, :] = input_dict[InputDataKeys.OUTPUT_HISTORY_WRENCHES][:-1, :] + (torch.randn_like(input_dict[InputDataKeys.OUTPUT_HISTORY_WRENCHES][:-1, :]) * noise_std)
                    input_dict[InputDataKeys.OUTPUT_HISTORY_ORIGIN_MOMENTS][:-1, :] = input_dict[InputDataKeys.OUTPUT_HISTORY_ORIGIN_MOMENTS][:-1, :] + (torch.randn_like(input_dict[InputDataKeys.OUTPUT_HISTORY_ORIGIN_MOMENTS][:-1, :]) * noise_std)
                    # Binary noise for contact classification
                    contact_noise = torch.rand_like(input_dict[InputDataKeys.OUTPUT_HISTORY_CONTACTS][:-1, :]) < noise_std
                    input_dict[InputDataKeys.OUTPUT_HISTORY_CONTACTS] = input_dict[InputDataKeys.OUTPUT_HISTORY_CONTACTS].to(dtype=torch.int)
                    input_dict[InputDataKeys.OUTPUT_HISTORY_CONTACTS][:-1, :] = input_dict[InputDataKeys.OUTPUT_HISTORY_CONTACTS][:-1, :] ^ contact_noise
                    input_dict[InputDataKeys.OUTPUT_HISTORY_CONTACTS] = input_dict[InputDataKeys.OUTPUT_HISTORY_CONTACTS].to(dtype=self.dtype)

        # Return the input and output dictionaries at this timestep, as well as other info
        return input_dict, label_dict, subject_index, trial_name, activity_type, window_start, foot, stance_num, mass, height

    def __getstate__(self):
        state = self.__dict__.copy()
        # Remove the unpicklable entries.
        del state['all_data']
        return state

    def __setstate__(self, state):
        # Restore instance attributes.
        self.__dict__.update(state)
        self.all_data = {}
        print('Unpickling AddBiomechanicsDataset copy in reader worker thread')
        # Create the non picklable SubjectOnDisk objects.
        for i, subject_path in enumerate(self.subject_paths):

            # Get subject's activity classifications:
            class_path = Path(subject_path).with_suffix(".npy")
            class_dict = load_class_dict(class_path)

            # Preload input/output data from h5 files, and normalize if needed
            with h5py.File(subject_path, 'r') as h5_file:
                subject_data = {}

                # Store mass/height from h5 file
                subject_data["__meta__"] = {"mass": float(h5_file.attrs["mass"]),
                                            "height": float(h5_file.attrs["height"])}
                
                # # ITERATE THROUGH TRIALS PER SUBJECT FILE # #
                for trial_name in h5_file.keys():

                    activity_info = self._get_activity_if_valid(trial_name, class_dict, self.use_activity_weights)
                    if activity_info is None: continue  # skip this trial
                    else: activity_type, _ = activity_info

                    if "tiziana2019" in subject_path.lower() and "stairs" in activity_type.lower(): continue  # skip Tiziana stairs trials because CoP is far below foot
                    
                    trial_data, _ = self._get_trial_feats_data(trial_name, activity_type, h5_file)
                    subject_data[trial_name] = trial_data
                
                self.all_data[i] = subject_data
