# Helpers for computing features using OpenSim functions and other data related things
import numpy as np
from numpy import ndarray
import opensim as osim
import nimblephysics as nimble
import pandas as pd
from typing import Dict, Tuple, List, Union, Literal, Optional, Sequence, Any
from numpy.typing import ArrayLike
import matplotlib.pyplot as plt
import sys
import os
import warnings
import h5py
from pathlib import Path
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..')))
from data.AddBiomechanicsDatasetSkeletonNames import SkeletonNames


osim.Logger.setLevelString('error')

# # CONSTANTS # #
ADDB_DATASET_GENERIC_JOINT_NAMES = [j if "knee" not in j else j[j.index("knee"):] for j in SkeletonNames.JOINT_NAMES]  # make knee name generic so can use for diff knee models 
# For filtering acceleration-based input features, and the default for the kinematics filtering cutoff in opensim ID
CUTOFF_FREQS_LOOKUP = {'walking': 6, 
                        'running': 15, 
                        'squat': 5, 
                        'sit-to-stand': 5,
                        'stairs': 6, 
                        'jump': 30,
                        'cut': 30,
                        'lunge': 5, 
                        'standing': 3,
                        'transition': 6, 
                        'other': 15}
BUTTER_COEFFS_LOOKUP: Dict[int, Dict[int, Dict[str, ndarray]]] = {100: {3: {'a': np.array([1.0,
                                                    -3.5077862073907826,
                                                    4.640902412686707,
                                                    -2.7426528211203722,
                                                    0.6105348075612237]),
                                                'b': np.array([6.238698354847942e-05,
                                                    0.00024954793419391767,
                                                    0.0003743219012908765,
                                                    0.00024954793419391767,
                                                    6.238698354847942e-05])},
                                            4: {'a': np.array([ 1.0, 
                                                               -3.34406784,
                                                               4.23886395,
                                                               -2.40934286,
                                                               0.5174782]),
                                                'b': np.array([0.00018322,
                                                               0.00073286,
                                                               0.0010993 ,
                                                               0.00073286,
                                                               0.00018322])}, 
                                            5: {'a': np.array([1.0,
                                                    -3.180638548874719,
                                                    3.8611943489942133,
                                                    -2.1121553551109686,
                                                    0.43826514226197977]),
                                                'b': np.array([0.00041659920440659937,
                                                    0.0016663968176263975,
                                                    0.002499595226439596,
                                                    0.0016663968176263975,
                                                    0.00041659920440659937])},
                                            6: {'a': np.array([1.0,
                                                    -3.017555238686489,
                                                    3.5071937247162053,
                                                    -1.8475509441185773,
                                                    0.3708142159294547]),
                                                'b': np.array([0.0008063598650371013,
                                                    0.003225439460148405,
                                                    0.0048381591902226075,
                                                    0.003225439460148405,
                                                    0.0008063598650371013])},
                                            10: {'a': np.array([1.0,
                                                        -2.369513007182038,
                                                        2.3139884144158804,
                                                        -1.0546654058785678,
                                                        0.18737949236818502]),
                                                'b': np.array([0.004824343357716229,
                                                        0.019297373430864916,
                                                        0.028946060146297373,
                                                        0.019297373430864916,
                                                        0.004824343357716229])},
                                            15: {'a': np.array([1.0,
                                                        -1.570398851228172,
                                                        1.2756133249832797,
                                                        -0.4844033683350857,
                                                        0.0761970646103324]),
                                                'b': np.array([0.018563010626897174,
                                                        0.0742520425075887,
                                                        0.11137806376138304,
                                                        0.0742520425075887,
                                                        0.018563010626897174])},
                                            20: {'a': [1.0,
                                                        -0.7820951980233375,
                                                        0.6799785269162995,
                                                        -0.18267569775303227,
                                                        0.030118875043169235],
                                                'b': [0.046582906636443676,
                                                        0.1863316265457747,
                                                        0.27949743981866204,
                                                        0.1863316265457747,
                                                        0.046582906636443676]},
                                            30: {'a': np.array([1.0,
                                                        0.7820951980233368,
                                                        0.679978526916299,
                                                        0.18267569775303208,
                                                        0.03011887504316922]),
                                                'b': np.array([0.16717926860848986,
                                                        0.6687170744339594,
                                                        1.0030756116509392,
                                                        0.6687170744339594,
                                                        0.16717926860848986])}},
                                        200: {3: {'a': [1.0,
                                                        -3.7537627566711866,
                                                        5.291152584163472,
                                                        -3.318938604750522,
                                                        0.7816187402790018],
                                                    'b': [4.3726887978200715e-06,
                                                        1.7490755191280286e-05,
                                                        2.6236132786920427e-05,
                                                        1.7490755191280286e-05,
                                                        4.3726887978200715e-06]},
                                                5: {'a': [1.0,
                                                        -3.5897338871121756,
                                                        4.851275882519416,
                                                        -2.9240526561624582,
                                                        0.663010484385891],
                                                    'b': [3.123897691708264e-05,
                                                        0.00012495590766833055,
                                                        0.00018743386150249584,
                                                        0.00012495590766833055,
                                                        3.123897691708264e-05]},
                                                6: {'a': [1.0,
                                                        -3.5077862073907826,
                                                        4.640902412686707,
                                                        -2.7426528211203722,
                                                        0.6105348075612237],
                                                    'b': [6.238698354847942e-05,
                                                        0.00024954793419391767,
                                                        0.0003743219012908765,
                                                        0.00024954793419391767,
                                                        6.238698354847942e-05]},
                                                10: {'a': [1.0,
                                                            -3.180638548874719,
                                                            3.8611943489942133,
                                                            -2.1121553551109686,
                                                            0.43826514226197977],
                                                    'b': [0.00041659920440659937,
                                                            0.0016663968176263975,
                                                            0.002499595226439596,
                                                            0.0016663968176263975,
                                                            0.00041659920440659937]},
                                                15: {'a': [1.0,
                                                            -2.773682317548867,
                                                            3.019038699423853,
                                                            -1.50476505142532,
                                                            0.28793042942114017],
                                                    'b': [0.0017826099919254048,
                                                            0.007130439967701619,
                                                            0.010695659951552429,
                                                            0.007130439967701619,
                                                            0.0017826099919254048]},
                                                20: {'a': [1.0,
                                                            -2.369513007182038,
                                                            2.3139884144158804,
                                                            -1.0546654058785678,
                                                            0.18737949236818502],
                                                    'b': [0.004824343357716229,
                                                            0.019297373430864916,
                                                            0.028946060146297373,
                                                            0.019297373430864916,
                                                            0.004824343357716229]},
                                                30: {'a': [1.0,
                                                            -1.570398851228172,
                                                            1.2756133249832797,
                                                            -0.4844033683350857,
                                                            0.0761970646103324],
                                                    'b': [0.018563010626897174,
                                                            0.0742520425075887,
                                                            0.11137806376138304,
                                                            0.0742520425075887,
                                                            0.018563010626897174]}}}


# # FOR PLOTTING # #
# For debugging and other plotting needs
def make_plot(datas: List[ndarray], labels: List[str], ylabel: str, xlabel: str, savedir: str, figsize: Tuple[float, float] = (6.4, 4.8)):
    plt.figure(figsize=figsize)
    for i, data in enumerate(datas):
        plt.plot(data, label=labels[i] if labels else None)
    if labels: plt.legend()
    plt.ylabel(ylabel)
    plt.xlabel(xlabel)
    plt.savefig(savedir)
    plt.close()


def interp_to_percent_roi(arr: np.ndarray, num_points: int = 101) -> np.ndarray:
    """
    Interpolate a 1D or 2D array to percent ROI (0–100%) with num_points.
    
    arr : shape (frames,) or (frames, dims)
          Original signal to interpolate.
    num_points : int
          Number of points in normalized output (default 101 for 0..100%).
    
    Returns
    -------
    out : shape (num_points,) or (num_points, dims)
    """
    percent_stance = np.linspace(0, 100, num_points)
    old_percent = np.linspace(0, 100, arr.shape[0])
    if arr.ndim == 1:
        return np.interp(percent_stance, old_percent, arr)
    else:  # 2D: (frames, coords)
        out = np.zeros((num_points, arr.shape[1]))
        for d in range(arr.shape[1]):
            out[:, d] = np.interp(percent_stance, old_percent, arr[:, d])
        return out


# # FOR TREADMILL SPEED ADJUSTMENTS # #
# Methodology adapted from Tan et al. 2025 (https://pmc.ncbi.nlm.nih.gov/articles/PMC11957236/)
# implementation help from chatGPT
def get_heel_pos_and_grf_y_arrs_addb(trial_length: int, skeleton: nimble.dynamics.Skeleton, pos_og: ndarray, subj_mass: float, proc_passes: List[nimble.biomechanics.FramePass], sampling_rate: int, subject: nimble.biomechanics.SubjectOnDisk, filter_method: str):
    # Populate these values for whole trial to make treadmill speed estimates
    # Note: 'ground_force_bodies' shoud
    heel_r_pos = np.zeros((trial_length, 3))
    heel_l_pos = np.zeros((trial_length, 3))
    grf_r_y = np.zeros((trial_length))
    grf_l_y = np.zeros((trial_length))

    ground_force_bodies = subject.getGroundForceBodies()
    body_to_ix = {name: i for i, name in enumerate(ground_force_bodies)}
    r_ix = body_to_ix["calcn_r"]
    l_ix = body_to_ix["calcn_l"]

    for frame in range(trial_length):
        skeleton.setPositions(pos_og[frame, :])
        heel_r: nimble.dynamics.BodyNode = skeleton.getBodyNode('calcn_r')
        heel_l: nimble.dynamics.BodyNode = skeleton.getBodyNode('calcn_l')
        heel_r_pos[frame, :] = heel_r.getCOM()
        heel_l_pos[frame, :] = heel_l.getCOM()
        grf_r_y[frame] = proc_passes[frame].groundContactForce[3 * r_ix + 1] / (subj_mass*9.81)
        grf_l_y[frame] = proc_passes[frame].groundContactForce[3 * l_ix + 1] / (subj_mass*9.81)

    # Filter heel pos for later calculations
    heel_r_pos = filter_heel_pos(heel_r_pos, sampling_rate, method = filter_method)
    heel_l_pos = filter_heel_pos(heel_l_pos, sampling_rate, method = filter_method)
    
    return heel_r_pos, heel_l_pos, grf_r_y, grf_l_y


def get_heel_pos_and_grf_y_arrs_osim(trial_length: int, state_osim: osim.State, osim_model: osim.Model, time: ndarray, pos_all: ndarray, vel_all: ndarray, ik_coords_to_system_order: Dict[int, int], grf_data: pd.DataFrame, subj_mass: float, sampling_rate: int, filter_method: str):

    if grf_data is not None:
        assert len(grf_data.columns) == 3, "Only provide time col, grf_r_y col, grf_l_y col"
        assert grf_data.columns[0] == "time"
    
    # Populate these values for whole trial to make treadmill speed estimates (if GRF data is avail)
    grf_r_y = np.zeros((trial_length))
    grf_l_y = np.zeros((trial_length))

    heel_pos = np.zeros((trial_length, 6))
    for frame in range(trial_length):
        # Calc heel pos x based on original data
        update_osim_state(state_osim, osim_model, time[frame], pos_all[frame, :], vel_all[frame, :], ik_coords_to_system_order)
        calc_feet_kinematics(heel_pos, None, None, None, frame, osim_model, state_osim, "world", None, None)
        if grf_data is not None:
            grf_r_y[frame] = grf_data.iloc[frame, 1] / (subj_mass * 9.81)
            grf_l_y[frame] = grf_data.iloc[frame, 2] / (subj_mass * 9.81)

    heel_r_pos = heel_pos[:, 0:3]
    heel_l_pos = heel_pos[:, 3:6]

    # Filter heel pos for later calculations
    heel_r_pos = filter_heel_pos(heel_r_pos, sampling_rate, method = filter_method)
    heel_l_pos = filter_heel_pos(heel_l_pos, sampling_rate, method = filter_method)

    return heel_r_pos, heel_l_pos, grf_r_y, grf_l_y


def filter_heel_pos(heel_pos: ndarray, sampling_rate: int, method: str = "numpy"):
    """
    Low-pass filter heel body CoM position array (for later calculations).
    """
    assert (heel_pos.ndim == 2 and heel_pos.shape[-1] == 3)

    if method == "scipy":
        heel_pos[:] = butter_lowpass_filter(heel_pos, 10, sampling_rate, 4)
    
    elif method == "numpy":
        b, a = butterworth_lowpass_numpy(fs = sampling_rate, fc = 10, order = 4)
        for c in range(3):    
            heel_pos[:, c] = filtfilt_numpy(heel_pos[:, c], b, a)

    return heel_pos


def calc_signal_amplitude(arr: ndarray, p=(5, 95)):
    assert arr.ndim == 1
    lo, hi = np.percentile(arr, p)
    return (hi - lo) / 2.0  # "typical" half peak-to-peak


def calc_treadmill_moving_direction(heel_r_pos: ndarray, heel_l_pos: ndarray, subject_name: str, trial_name: str) -> int:
    """
    Detect which coordinate (x, y, or z) of heel body CoM position has the biggest amplitude.
    This would indicate which coordinate is the moving direction of the treadmill trial.

    Returns int of coordinate (0: x, 1: y, 2: z) of detected moving direction.
    """
    assert heel_r_pos.ndim == heel_l_pos.ndim == 2
    assert heel_r_pos.shape[-1] == heel_l_pos.shape[-1] == 3

    # Some hard-coded corrections
    if (subject_name == "Wang2023_Subj04" and trial_name == "Subj04_walk_18_segment_3"):
        moving_dir_r = moving_dir_l = 0
        print(f"Using coord {moving_dir_r} for treadmill moving direction for subject {subject_name} trial {trial_name}...")
    # elif (subject_name == "Camargo2021_AB19_split5" and (trial_name == "treadmill_03_01_segment_0" or trial_name == "treadmill_06_01_segment_0")):
    #     moving_dir_r = moving_dir_l = 2
    #     print(f"Using coord {moving_dir_r} for treadmill moving direction for subject {subject_name} trial {trial_name}...")
    # elif (subject_name == "vanderZee2022_p10" and trial_name == "standing_segment_0"):
    #     moving_dir_r = moving_dir_l = 2
    #     print(f"Using coord {moving_dir_r} for treadmill moving direction for subject {subject_name} trial {trial_name}...")

    else:  # calculate normally 
        # Calculate average signal amplitudes using percentiles
        r_amps, l_amps = [], []
        for c in range(3):
            r_amps.append(calc_signal_amplitude(heel_r_pos[:, c]))
            l_amps.append(calc_signal_amplitude(heel_l_pos[:, c]))
        moving_dir_r = np.argmax(r_amps)
        moving_dir_l = np.argmax(l_amps)

    assert moving_dir_r == moving_dir_l, f"Detected different moving directions between feet for subject {subject_name} trial {trial_name}: right = coord {moving_dir_r}, left = coord {moving_dir_l}"

    return moving_dir_r


def calc_treadmill_trial_speeds(heel_r_pos_antpost: ndarray, heel_l_pos_antpost: ndarray, grf_r_y: ndarray, grf_l_y: ndarray, grf_thresh: float, sampling_rate: int, calc_method: str = "med", root_dir: str = None, trial_name: str = None) -> ndarray:
    """
    Function to estimate treadmill speeds during an entire treadmill trial.
    'grf_thresh' in units of BW.

    'calc_method' possible options:
        'med': replace stance speeds with median speed over stance
        'avg': replace stance speeds with average speed over stance
        'over_stance': calc stance speed from first/last frame (and stance time)
    """

    assert heel_r_pos_antpost.shape == heel_l_pos_antpost.shape == grf_r_y.shape == grf_l_y.shape
    assert heel_r_pos_antpost.ndim == heel_l_pos_antpost.ndim == grf_r_y.ndim == grf_l_y.ndim == 1
    assert len(heel_r_pos_antpost) == len(heel_l_pos_antpost) == len(grf_r_y) == len(grf_l_y)
    
    # # Functions for median/averaging over stance method:
    def calc_foot_speed(heel_pos_antpost: ndarray, fs: int):
        return np.gradient(heel_pos_antpost, 1.0/fs)
    
    def smooth_stance(heel_speed: ndarray, calc_method: str):
        valid = ~np.isnan(heel_speed)
        if not np.any(valid):
            return heel_speed
        # Find where the valid mask changes
        change_points = np.where(np.diff(valid.astype(int)) != 0)[0] + 1
        segments = np.split(np.arange(len(heel_speed)), change_points)
        for segment in segments:
            if np.all(valid[segment]):  # only stance phases
                if calc_method == "med":
                    val = np.median(heel_speed[segment])
                elif calc_method == "avg":
                    val = np.mean(heel_speed[segment])
                else:
                    raise ValueError(f"Not a valid calc method: {calc_method}")
                heel_speed[segment] = val
        return heel_speed
    
    # # Functions for calculating speed using first/last frame of stance method:
    def calc_speed_over_stance(heel_pos_antpost: ndarray, fs: int):
        delta_x = heel_pos_antpost[-1] - heel_pos_antpost[0]  # meters
        delta_t = len(heel_pos_antpost) / fs  # sec
        return delta_x / delta_t

    def create_foot_speed_arr(foot_speed: ndarray, heel_pos_antpost: ndarray, fs: int):
        valid = ~np.isnan(heel_pos_antpost)
        change_points = np.where(np.diff(valid.astype(int)) != 0)[0] + 1
        segments = np.split(np.arange(len(heel_pos_antpost)), change_points)
        for segment in segments:
            if np.all(valid[segment]):  # only stance phases
                stance_speed = calc_speed_over_stance(heel_pos_antpost[segment], fs)
                foot_speed[segment] = stance_speed
        return foot_speed
    
    
    if calc_method in ["med", "avg"]:
        heel_r_speed = calc_foot_speed(heel_r_pos_antpost, sampling_rate)
        heel_r_speed[grf_r_y < grf_thresh] = np.nan
        heel_r_speed = smooth_stance(heel_r_speed, calc_method)
        
        heel_l_speed = calc_foot_speed(heel_l_pos_antpost, sampling_rate)
        heel_l_speed[grf_l_y < grf_thresh] = np.nan
        heel_l_speed = smooth_stance(heel_l_speed, calc_method)
    
    elif calc_method == "over_stance":
        heel_r_pos_antpost, heel_l_pos_antpost = heel_r_pos_antpost.copy(), heel_l_pos_antpost.copy()
        heel_r_pos_antpost[grf_r_y < grf_thresh] = np.nan
        heel_l_pos_antpost[grf_l_y < grf_thresh] = np.nan
        heel_r_speed = create_foot_speed_arr(np.full(len(heel_r_pos_antpost), np.nan), heel_r_pos_antpost, sampling_rate)
        heel_l_speed = create_foot_speed_arr(np.full(len(heel_l_pos_antpost), np.nan), heel_l_pos_antpost, sampling_rate)
    else:
        raise ValueError(f"Not a valid calc method: {calc_method}")

    # average feet speed if both not nan; else, use either foot speed.  
    trial_speed = np.where(np.isnan(heel_r_speed) & ~np.isnan(heel_l_speed), heel_l_speed, heel_r_speed)  # use l speed if r is nan; otherwise keep r
    both_feet_valid_speed = ~np.isnan(heel_r_speed) & ~np.isnan(heel_l_speed)
    trial_speed[both_feet_valid_speed] = (heel_r_speed[both_feet_valid_speed] + heel_l_speed[both_feet_valid_speed]) / 2

    # if both nans, use linear interpolation to fill in missing speeds
    is_nan = np.isnan(trial_speed)
    if np.any(~is_nan):  # need some valid values to do interp
        trial_speed[is_nan] = np.interp(np.where(is_nan)[0], np.where(~is_nan)[0], trial_speed[~is_nan])
    
    # edge case: for any remaining nans, make 0
    trial_speed[np.isnan(trial_speed)] = 0

    # Uncomment for debugging treadmill speed calculations
    # assert (root_dir is not None) and (trial_name is not None), f"Need root_dir and trial_name to output plots"
    #make_plot(datas=[heel_r_pos_antpost, heel_l_pos_antpost], labels=['heel_r', 'heel_l'], ylabel='m', xlabel='frames', savedir=os.path.join(root_dir, f"{trial_name}_heel_x_pos.png"))
    #make_plot(datas=[trial_speed], labels=None, ylabel='m/s', xlabel='frames', savedir=os.path.join(root_dir, f"{trial_name}.png"))
    
    # Test: make treadmill speed constant over trial
    #trial_speed = np.full_like(trial_speed, np.mean(trial_speed), dtype=np.float64)

    return trial_speed


def adjust_positions(coord_arr: ndarray, treadmill_speeds: ndarray, sampling_rate: float, flight_mask: ndarray = None):
    assert treadmill_speeds.ndim == coord_arr.ndim == 1, f"Data to adjust must be 1D array"
    assert treadmill_speeds.shape == coord_arr.shape
    if flight_mask is not None: assert (flight_mask.ndim == 1 and flight_mask.shape == coord_arr.shape)

    dt = 1.0 / sampling_rate
    # build a displacement correction arr with the same length and zero at frame 0
    disp = np.zeros_like(treadmill_speeds, dtype=float)
    if len(disp) > 1:
        # integrate -speed to turn treadmill trial into overground-like forward progression
        disp[1:] = np.cumsum(-treadmill_speeds[:-1] * dt)

    # add the correction to the ORIGINAL coord arr (preserves shape + offsets)
    adjusted_coord_arr = coord_arr + disp
    
    # if flight_mask is not None:  # replace flight phase values with OG values
    #     adjusted_coord_arr[flight_mask] = coord_arr[flight_mask]
    
    return adjusted_coord_arr


# # FOR PELVIS ORIENTATION ADJUSTMENTS # #
# Adapted from '_axis_angle_rotation' function from Tan et al., 2025 (https://github.com/stanfordnmbl/GaitDynamics)
def axis_angle_rotation(axis: str, angle: np.ndarray) -> np.ndarray:
    """
    Return the rotation matrices for one of the rotations about an axis
    of which Euler angles describe, for each value of the angle given.

    Args:
        axis: Axis label "X", "Y" or "Z".
        angle: any shape ndarray of Euler angles in radians

    Returns:
        Rotation matrices as ndarray of shape (..., 3, 3).
    """
    cos = np.cos(angle)
    sin = np.sin(angle)
    one = np.ones_like(angle)
    zero = np.zeros_like(angle)

    if axis == "X":
        R_flat = (one, zero, zero,
                  zero, cos, -sin,
                  zero, sin, cos)
    elif axis == "Y":
        R_flat = (cos, zero, sin,
                  zero, one, zero,
                  -sin, zero, cos)
    elif axis == "Z":
        R_flat = (cos, -sin, zero,
                  sin, cos, zero,
                  zero, zero, one)
    else:
        raise ValueError("Axis must be one of 'X', 'Y', or 'Z'.")

    R_stack = np.stack(R_flat, axis=-1)  # shape: (..., 9)
    return R_stack.reshape(angle.shape + (3, 3))


# Adapted from 'euler_angles_to_matrix' function from Tan et al., 2025 (https://github.com/stanfordnmbl/GaitDynamics)
def euler_angles_to_matrix(euler_angles: ndarray, convention: str) -> ndarray:
    """
    Convert rotations given as Euler angles in radians to rotation matrices.

    Args:
        euler_angles: Euler angles in radians as array of shape (..., 3).
        convention: Convention string of three uppercase letters from
            {"X", "Y", and "Z"}.

    Returns:
        Rotation matrices as array of shape (..., 3, 3).
    """
    if np.any(np.abs(euler_angles) > 2 * np.pi):
        raise ValueError("Euler angles must be in radians. Found values exceeding 2π.")
    if euler_angles.ndim == 0 or euler_angles.shape[-1] != 3:
        raise ValueError("Invalid input euler angles.")
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")

    matrices = [
        axis_angle_rotation(c, e)
        for c, e in zip(convention, np.moveaxis(euler_angles, -1, 0))
    ]

    return matrices[0] @ matrices[1] @ matrices[2]


# Adapted from '_angle_from_tan' function from Tan et al., 2025 (https://github.com/stanfordnmbl/GaitDynamics)
def angle_from_tan(axis: str, other_axis: str, data: np.ndarray, horizontal: bool, tait_bryan: bool) -> np.ndarray:
    """
    Extract the first or third Euler angle from matrix entries related to sine and cosine.

    Args:
        axis: Axis label "X", "Y", or "Z" for the angle we are computing.
        other_axis: Middle axis in the convention string.
        data: Rotation matrices (or slices thereof) as ndarray (..., 3) or (..., 3, 3).
        horizontal: If True, we're using row-wise entries (same row); else column-wise (same col).
        tait_bryan: True if first and third axes differ.

    Returns:
        Euler angles in radians (shape (...,))
    """
    i1, i2 = {"X": (2, 1), "Y": (0, 2), "Z": (1, 0)}[axis]
    if horizontal:
        i2, i1 = i1, i2
    even = (axis + other_axis) in {"XY", "YZ", "ZX"}

    if horizontal == even:
        return np.arctan2(data[..., i1], data[..., i2])
    if tait_bryan:
        return np.arctan2(-data[..., i2], data[..., i1])
    return np.arctan2(data[..., i2], -data[..., i1])


# Adapted from 'matrix_to_euler_angles' function from Tan et al., 2025 (https://github.com/stanfordnmbl/GaitDynamics)
def matrix_to_euler_angles(matrix: np.ndarray, convention: str) -> np.ndarray:
    """
    Convert rotations given as rotation matrices to Euler angles in radians.

    Args:
        matrix: Rotation matrices as array of shape (..., 3, 3).
        convention: Convention string of three uppercase letters.

    Returns:
        Euler angles in radians as array of shape (..., 3).
    """
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    index_from_letter: Dict[str, int] = {"X": 0, "Y": 1, "Z": 2}

    i0 = index_from_letter[convention[0]]
    i2 = index_from_letter[convention[2]]
    tait_bryan = i0 != i2

    if tait_bryan:
        sign = -1.0 if i0 - i2 in [-1, 2] else 1.0
        central_angle = np.arcsin(matrix[..., i0, i2] * sign)
    else:
        central_angle = np.arccos(matrix[..., i0, i0])

    o0 = angle_from_tan(convention[0], convention[1], matrix[..., i2], False, tait_bryan)
    o1 = central_angle
    o2 = angle_from_tan(convention[2], convention[1], matrix[..., i0, :], True, tait_bryan)

    return np.stack([o0, o1, o2], axis=-1)


# Adapted from 'align_moving_direction' function from Tan et al., 2025 (https://github.com/stanfordnmbl/GaitDynamics)
def align_moving_direction(pos: ndarray, dof_names: List[str]) -> Tuple[ndarray, ndarray]:
    """
    Detect what the median moving direction is for a given trial, and adjust the pelvis orientation and pelvis translation accordingly.
    """
    pos_clone = pos.copy()
    pelvis_orientation_names = ["pelvis_tilt", "pelvis_list", "pelvis_rotation"]
    pelvis_translation_names = ["pelvis_tx", "pelvis_ty", "pelvis_tz"]
    pelvis_orientation = pos_clone[:, [dof_names.index(dir_name) for dir_name in pelvis_orientation_names]]  # shape: trial length x 3
    pelvis_translation = pos_clone[:, [dof_names.index(dir_name) for dir_name in pelvis_translation_names]]
    
    pelvis_orientation_mat = euler_angles_to_matrix(pelvis_orientation, "ZXY")
    moving_dir_angles = np.arctan2(- pelvis_orientation_mat[:, 0, 2], pelvis_orientation_mat[:, 2, 2])
    
    # Calculate median moving direction:
    med_moving_dir_angle = np.median(moving_dir_angles)  # align to median moving direction of the trial
    print(f"Detected median moving angle: {med_moving_dir_angle} (radians) {np.degrees(med_moving_dir_angle)} (degrees)")
    rot_mat = np.array([[np.cos(med_moving_dir_angle), 0, np.sin(med_moving_dir_angle)], 
                        [0, 1, 0], 
                        [-np.sin(med_moving_dir_angle), 0, np.cos(med_moving_dir_angle)]])
    
    # Adjust pelvis orientation:
    pelvis_orientation_rot = np.matmul(rot_mat[None, :, :], pelvis_orientation_mat)  # (N, 3, 3)
    pos[:, [dof_names.index(dir_name) for dir_name in pelvis_orientation_names]] = matrix_to_euler_angles(pelvis_orientation_rot, "ZXY")

    # Adjust pelvis translation:
    pelvis_translation_rot = np.matmul(rot_mat, pelvis_translation.T).T
    pos[:, [dof_names.index(dir_name) for dir_name in pelvis_translation_names]] = pelvis_translation_rot

    return pos, rot_mat  # for later use


def adjust_pelvis_cop_translation(pos: np.ndarray,
                                cop_world_all: np.ndarray,
                                heel_r_pos: np.ndarray,
                                heel_l_pos: np.ndarray,
                                grf_r_y: np.ndarray,
                                grf_l_y: np.ndarray,
                                dof_names: List[str],
                                coord_to_pelvis_trans_dof_name: Dict[int, str],
                                sampling_rate: int,
                                subject_name: Optional[str] = None,
                                trial_name: Optional[str] = None,
                                datapath: Optional[str] = None,
                                debugging_mode: bool = False,
                                ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply treadmill translation correction to pelvis translation and world-frame CoP.

    This function is data-source agnostic. The caller provides heel trajectories
    and vertical GRFs from the appropriate source-specific helper. For b3d, `pos`
    should be in `SkeletonNames.DOF_NAMES` order. For MOT, `pos` can be `pos_all`
    in the original IK-file DOF order, as long as `dof_names` matches its columns.

    Returns the adjusted `pos` and `cop_world_all`. Both arrays are also modified
    in-place.
    """
        
    # Calculate treadmill speeds
    treadmill_moving_dir_coord = calc_treadmill_moving_direction(heel_r_pos, heel_l_pos, subject_name, trial_name)
    if debugging_mode: print(f"Detected treadmill moving direction coordinate of {treadmill_moving_dir_coord} for trial {trial_name}")
    assert treadmill_moving_dir_coord != 1, f"Detected vertical moving direction for trial {trial_name} for subject {subject_name}!"
    treadmill_speeds = calc_treadmill_trial_speeds(heel_r_pos[:, treadmill_moving_dir_coord], heel_l_pos[:, treadmill_moving_dir_coord], 
                                                    grf_r_y, grf_l_y, grf_thresh = 0.4, sampling_rate = sampling_rate, calc_method = "med")
    
    # Adjust pelvis ant-post translation, using correct moving direction coordinate                                   
    pelvis_ap_transl_index = dof_names.index(coord_to_pelvis_trans_dof_name[treadmill_moving_dir_coord])
    pelvis_ap_transl_og = pos[:, pelvis_ap_transl_index]
    pelvis_ap_transl_upd = adjust_positions(pelvis_ap_transl_og, treadmill_speeds, sampling_rate)
    pos[:, pelvis_ap_transl_index] = pelvis_ap_transl_upd
    
    # Adjust CoP ant-post translation, using correct moving direction coordinate
    num_contact_bodies = cop_world_all.shape[1] // 3
    for i in range(num_contact_bodies):
        #flight_mask = np.isclose(cop_world_all[:, (i*3 + treadmill_moving_dir_coord)], 0.0, atol=1e-3)  # for only during stance phases; but omit flight mask for now
        flight_mask = None
        cop_world_all[:, (i*3 + treadmill_moving_dir_coord)] = adjust_positions(cop_world_all[:, (i*3 + treadmill_moving_dir_coord)], treadmill_speeds, sampling_rate, flight_mask)  # detected ant-post coord of each contact body
    
    if debugging_mode:
        make_plot(datas=[treadmill_speeds], labels=None, ylabel='m/s', xlabel='frames', savedir=os.path.join(os.path.dirname(datapath), f"{trial_name}_treadmill_speeds.png"))
        make_plot(datas=[pelvis_ap_transl_upd], labels=None, ylabel='m', xlabel='frames', savedir=os.path.join(os.path.dirname(datapath), f"{trial_name}_pelvis_ap_transl.png"))
        make_plot(datas=[cop_world_all[:, treadmill_moving_dir_coord], cop_world_all[:, 3+treadmill_moving_dir_coord]], labels=["right", "left"], ylabel='m', xlabel='frames', savedir=os.path.join(os.path.dirname(datapath), f"{trial_name}_cop_ap_coord.png"))
        make_plot(datas=[cop_world_all[:, 2], np.array([grf_r_y > 0.4]).reshape(-1, 1)], labels=["right", "mask"], ylabel='m', xlabel='frames', savedir=os.path.join(os.path.dirname(datapath), f"{trial_name}_cop_ap_coord_mask.png"), figsize=(10,5)) 

    return pos, cop_world_all


def load_precompute_data_b3d(
        subject: nimble.biomechanics.SubjectOnDisk,
        trial_index: int,
        trial_name: str,
        trial_length: int,
        full_activity_classification: str,
        contact_indices: List[int],
        num_contact_bodies: int,
        skeleton_input_pass,
        mass: float,
        sampling_rate: int,
        subject_name: str,
        datapath: str,
        adjust_treadmill: bool,
        adjust_pelvis_orientation: bool,
        coord_to_pelvis_trans_dof_name: Dict[int, str],
        debugging_mode: bool = False,
        filter_method: str = "scipy"
    ) -> Dict[str, Any]:
    """
    Load and preprocess one b3d trial for feature precomputation.

    Reads Nimble frames/processing passes, extracts position trajectories, initializes
    world-frame CoP labels, optionally applies treadmill correction and pelvis
    orientation alignment, and computes velocity/acceleration by finite differences.

    Returns a dictionary containing:
        frames, first_passes, pos, vel, acc, time_arr, cop_world_all,
        pelvis_orientation_rot_mat.
    """
    # Load b3d frames / processing passes
    frames = subject.readFrames(trial_index, 0, trial_length, includeSensorData=False, includeProcessingPasses=True)
    first_passes: List[nimble.biomechanics.FramePass] = [frame.processingPasses[0] for frame in frames]
    assert len(first_passes) == trial_length

    # Pre-populate (original) IK joint angles for later calculations
    pos = np.array([first_pass.pos for first_pass in first_passes])
    assert pos.shape[-1] == len(SkeletonNames.DOF_NAMES)

    # Pre-populate world-frame CoP for later calculations
    cop_world_all = np.zeros(shape=(trial_length, 3*num_contact_bodies))
    for frame_ix, first_pass in enumerate(first_passes):
        for i in range(num_contact_bodies):
            if contact_indices[i] >= 0:
                cop_world_all[frame_ix, 3*i:3*i+3] = first_pass.groundContactCenterOfPressure[3*contact_indices[i]:3*contact_indices[i]+3]

    # Detect if a treadmill trial based on activity classification labels.
    # If yes, adjust pelvis and CoP ant-post translation from estimated treadmill speed throughout trial.
    if "treadmill" in full_activity_classification and adjust_treadmill:  # need to adjust pelvis ant-post translation from estimated treadmill speed throughout trial
       heel_r_pos, heel_l_pos, grf_r_y, grf_l_y = get_heel_pos_and_grf_y_arrs_addb(trial_length, skeleton_input_pass, pos, mass, first_passes, sampling_rate, subject, filter_method=filter_method)
       pos, cop_world_all = adjust_pelvis_cop_translation(pos=pos,
                                                        cop_world_all=cop_world_all,
                                                        heel_r_pos=heel_r_pos,
                                                        heel_l_pos=heel_l_pos,
                                                        grf_r_y=grf_r_y,
                                                        grf_l_y=grf_l_y,
                                                        dof_names=SkeletonNames.DOF_NAMES,
                                                        coord_to_pelvis_trans_dof_name=coord_to_pelvis_trans_dof_name,
                                                        sampling_rate=sampling_rate,
                                                        subject_name=subject_name,
                                                        trial_name=trial_name,
                                                        datapath=datapath,
                                                        debugging_mode=debugging_mode)

    if adjust_pelvis_orientation:
        pos, pelvis_orientation_rot_mat = align_moving_direction(pos, SkeletonNames.DOF_NAMES)
    else: pelvis_orientation_rot_mat = None

    # Finite diff pos for vel and acc
    time_arr = np.arange(trial_length) / sampling_rate
    vel = finite_difference_derivative(time_arr, pos)
    acc = finite_difference_derivative(time_arr, vel)

    return {
        "frames": frames,
        "first_passes": first_passes,
        "pos": pos,
        "vel": vel,
        "acc": acc,
        "time_arr": time_arr,
        "cop_world_all": cop_world_all,
        "pelvis_orientation_rot_mat": pelvis_orientation_rot_mat,
    }


def crop_df_to_time_region(
    df: pd.DataFrame,
    t_start: float = None,
    t_end: float = None,
    time_col: str = "time"
) -> pd.DataFrame:
    if df is None:
        return None

    if time_col in df.columns:
        time_vals = df[time_col].to_numpy()
    else:
        time_vals = df.index.to_numpy()

    mask = np.ones(len(df), dtype=bool)
    if t_start is not None:
        mask &= time_vals >= t_start
    if t_end is not None:
        mask &= time_vals <= t_end

    out = df.loc[mask].copy()
    if len(out) == 0:
        raise ValueError(f"No rows found in time region [{t_start}, {t_end}]")
    return out


def load_demo_lookup(datadir: str) -> pd.DataFrame:
    if os.path.isfile(datadir):
        demo_lookup_path = datadir
    else:
        csv_files = sorted(os.path.join(datadir, f)
            for f in os.listdir(datadir)
            if f.endswith(".csv") and not f.startswith("."))
        if not csv_files:
            raise FileNotFoundError(f"No demographics CSV found in {datadir}")
        if len(csv_files) > 1:
            raise ValueError(f"Multiple demographics CSVs found: {csv_files}")
        demo_lookup_path = csv_files[0]

    return pd.read_csv(demo_lookup_path)


def get_mot_grf_data_col_names(
    data_source: str,
    osim_model_path: str,
    trial_name: str,
    grf_data: pd.DataFrame,
    t_start: float = None,
    t_end: float = None,
    demo_lookup: pd.DataFrame = None,
    subject_dir: str = None
) -> List[str]:
    """
    Return GRF / CoP / torque column names for MOT-based precompute_features.

    The returned list is always in this standardized order:
        right GRF xyz, left GRF xyz,
        right CoP xyz, left CoP xyz,
        right torque xyz, left torque xyz

    This function is adapted from OpenSimDataset._get_grf_data_col_names(), but
    unlike that dataset helper, this precompute version must return all 18 columns
    because precompute_features needs forces, CoPs, and torques to construct labels,
    wrenches, and OpenSim external loads.
    """

    if data_source == "right-left-format":
        grf_data_col_names = [
            "R_ground_force_vx", "R_ground_force_vy", "R_ground_force_vz",
            "L_ground_force_vx", "L_ground_force_vy", "L_ground_force_vz",
            "R_ground_force_px", "R_ground_force_py", "R_ground_force_pz",
            "L_ground_force_px", "L_ground_force_py", "L_ground_force_pz",
            "R_ground_torque_x", "R_ground_torque_y", "R_ground_torque_z",
            "L_ground_torque_x", "L_ground_torque_y", "L_ground_torque_z",
        ]

    elif data_source == "addb":
        if any(name in osim_model_path.lower() for name in ["falisse", "fregly"]):
            fp_r = "ground_force_2"
            fp_l = "ground_force_1"
            tq_r = "ground_torque_2"
            tq_l = "ground_torque_1"
        elif "camargo" in osim_model_path.lower():
            fp_r = "ground_force_2"
            fp_l = "ground_force_6"
            tq_r = "ground_torque_2"
            tq_l = "ground_torque_6"
        elif "tan2021" in osim_model_path.lower():
            # Same plate duplicated because original OpenSimDataset did this for force-only.
            fp_r = "ground_force_1"
            fp_l = "ground_force_1"
            tq_r = "ground_torque_1"
            tq_l = "ground_torque_1"
        else:
            fp_r = "ground_force_1"
            fp_l = "ground_force_2"
            tq_r = "ground_torque_1"
            tq_l = "ground_torque_2"

        grf_data_col_names = [
            f"{fp_r}_vx", f"{fp_r}_vy", f"{fp_r}_vz",
            f"{fp_l}_vx", f"{fp_l}_vy", f"{fp_l}_vz",
            f"{fp_r}_px", f"{fp_r}_py", f"{fp_r}_pz",
            f"{fp_l}_px", f"{fp_l}_py", f"{fp_l}_pz",
            f"{tq_r}_x", f"{tq_r}_y", f"{tq_r}_z",
            f"{tq_l}_x", f"{tq_l}_y", f"{tq_l}_z",
        ]

    elif data_source == "myer":
        trial = trial_name.lower()
        if "_2021" in subject_dir:  # different force plate configuration
            if "box" in trial or "sll" in trial:
                right_fp, left_fp = "ground_force_2", "ground_force_1"
            elif "scd" in trial:  # Cross-drop trials switch plates
                right_fp, left_fp = "ground_force_1", "ground_force_2"
            else:
                raise ValueError(f"Invalid trial type detected: {trial_name}")
        else:  # force plate configuration for older years
            if "box" in trial or "sll" in trial:
                right_fp, left_fp = "ground_force_1", "ground_force_2"
            elif "scd" in trial:  # Cross-drop trials switch plates
                right_fp, left_fp = "ground_force_2", "ground_force_1"
            else:
                raise ValueError(f"Invalid trial type detected: {trial_name}")

        if "sll" in trial or "scd" in trial:
            kind = "sll" if "sll" in trial else "scd"
            side = trial.split(kind, 1)[1][:1]
            if side not in ("l", "r"):
                raise ValueError(f"Cannot determine landing leg from trial: {trial_name}")

            if side == "l":
                right_fp = "zero_ground_force"
            else:
                left_fp = "zero_ground_force"

            for suffix in ("vx", "vy", "vz", "px", "py", "pz", "x", "y", "z"):
                grf_data[f"zero_ground_force_{suffix}"] = 0.0

        grf_data_col_names = [
            f"{plate}_{suffix}"
            for suffixes in (("vx", "vy", "vz"), ("px", "py", "pz"), ("x", "y", "z"))
            for plate in (right_fp, left_fp)
            for suffix in suffixes]
    
    elif data_source == "epic":
        grf_data_col_names = [
                    "rFP_vx", "rFP_vy", "rFP_vz",
                    "lFP_vx", "lFP_vy", "lFP_vz",
                    "rFP_px", "rFP_py", "rFP_pz",
                    "lFP_px", "lFP_py", "lFP_pz",
                    "rFP_moment_x", "rFP_moment_y", "rFP_moment_z",
                    "lFP_moment_x", "lFP_moment_y", "lFP_moment_z"]
        
    else:
        raise ValueError(f"Invalid MOT GRF data_source: {data_source}")

    if len(grf_data_col_names) != 18:
        raise ValueError(
            f"Expected 18 GRF/CoP/torque columns for MOT precompute, "
            f"but got {len(grf_data_col_names)} columns for data_source={data_source}."
        )

    missing_cols = [col for col in grf_data_col_names if col not in grf_data.columns]
    if len(missing_cols) > 0:
        raise ValueError(
            f"GRF data for trial {trial_name} is missing expected columns: "
            f"{missing_cols}"
        )

    return grf_data_col_names


def map_dof_osim_to_addb(pos_all: ndarray, vel_all: ndarray, acc_all: ndarray, trial_name: str, trial_length: int, original_ik_results_dofs: List[str]):
    pos = np.zeros((trial_length, len(SkeletonNames.DOF_NAMES)))
    vel = np.zeros_like(pos)
    acc = np.zeros_like(pos)

    for dof_ix, dof_name in enumerate(SkeletonNames.DOF_NAMES):
        src_name = dof_name
        if src_name not in original_ik_results_dofs:
            src_name = SkeletonNames.DOF_ALIASES.get(dof_name, dof_name)
        if src_name not in original_ik_results_dofs:
            print(f"WARNING: {trial_name} missing DOF '{dof_name}'; using zeros.")
            continue
        src_ix = original_ik_results_dofs.index(src_name)

        pos[:, dof_ix] = pos_all[:, src_ix]
        vel[:, dof_ix] = vel_all[:, src_ix]
        acc[:, dof_ix] = acc_all[:, src_ix]

    return pos, vel, acc


def load_precompute_data_mot(
    subject_dir: str,
    osim_path: str,
    osim_model: osim.Model,
    state_osim: osim.State,
    num_osim_coords: int,
    trial_name: str,
    full_activity_classification: str,
    num_contact_bodies: int,
    mass: float,
    sampling_rate: int,
    subject_name: str,
    adjust_treadmill: bool,
    adjust_pelvis_orientation: bool,
    coord_to_pelvis_trans_dof_name: Dict[int, str],
    grf_data_source: str = "right-left-format",
    resample: bool = True,
    resample_method: str = "linear",
    resample_unwrap_angles: bool = True,
    debugging_mode: bool = False,
    demo_lookup: pd.DataFrame = None,
    filter_method: str = "scipy",
    ik_path: str = None,
    grf_path: str = None,
) -> Dict[str, Any]:
    """
    Load and preprocess one OpenSim/MOT trial for feature precomputation.

    IK and GRF may have different original sampling rates, numbers of rows,
    and start/end times. If resample=True, interpolate both onto an identical
    target-sampling-rate grid within their overlapping absolute time range.
    Angles can optionally be unwrapped before IK interpolation; GRF/CoP/torque
    values are interpolated without angular unwrapping. No anti-alias filter.

    If resample=False, IK and GRF must already share exactly matching times.
    Both files must refer to the same synchronized clock. If supplied, ik_path
    and grf_path override the default filenames under subject_dir.
    """
    ik_path = ik_path or os.path.join(subject_dir, f"{trial_name}_ik.mot")
    grf_path = grf_path or os.path.join(subject_dir, f"{trial_name}_grf.mot")

    if not os.path.exists(ik_path): raise FileNotFoundError(f"Could not find IK file: {ik_path}")
    if not os.path.exists(grf_path): raise FileNotFoundError(f"Could not find GRF file: {grf_path}")

    # -------------------------
    # Load IK and GRF MOT files
    # -------------------------
    ik_results, in_degrees, _ = read_storage_file(ik_path)
    grf_data, _, _ = read_storage_file(grf_path)

    # OpenSim StatesReporter-style IK columns: retain coordinate /value fields,
    # not /speed, and rename to plain DoF names. Flat-format IK is unchanged.
    if any(c.endswith("/value") for c in ik_results.columns):
        value_cols = [c for c in ik_results.columns if c.endswith("/value")]
        dof_names = [c.split("/")[-2] for c in value_cols]
        if len(set(dof_names)) != len(dof_names):
            raise ValueError(f"{trial_name}: duplicate IK coordinate names after stripping /value")
        ik_results = ik_results[["time", *value_cols]].copy()
        ik_results.columns = ["time", *dof_names]

    if in_degrees is None:
        raise ValueError(f"Could not detect whether IK results are in degrees for: {ik_path}")

    ik_time_og = ik_results["time"].to_numpy(dtype=float)
    grf_time_og = grf_data["time"].to_numpy(dtype=float)

    original_ik_results_dofs = ik_results.columns.tolist()
    original_ik_results_dofs.remove("time")

    # Convert IK angles from degrees to radians if needed.
    if in_degrees:
        print(f"Converting IK angles from degrees to radians for {trial_name}...")
        for col_name in original_ik_results_dofs:
            if col_name not in ["pelvis_tx", "pelvis_ty", "pelvis_tz"]:
                ik_results[col_name] = np.radians(ik_results[col_name])

    # Arrays before resampling.
    pos_all = ik_results.drop(columns=["time"]).to_numpy(dtype=float)
    grf_cols = [c for c in grf_data.columns if c != "time"]
    grf_arr = grf_data[grf_cols].to_numpy(dtype=float)

    # -------------------------
    # Resample IK and GRF onto ONE shared absolute time grid
    # -------------------------
    for label, t in (("IK", ik_time_og), ("GRF", grf_time_og)):
        if len(t) < 2 or not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
            raise ValueError(f"{trial_name}: {label} time must have >=2 finite, strictly increasing samples")

    ik_fs = (len(ik_time_og) - 1) / (ik_time_og[-1] - ik_time_og[0])
    grf_fs = (len(grf_time_og) - 1) / (grf_time_og[-1] - grf_time_og[0])
    print(f"{trial_name}: IK={ik_fs:.3f} Hz, GRF={grf_fs:.3f} Hz")

    if resample:
        if sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive")
        if resample_method != "linear":
            raise ValueError(
                "This shared-grid implementation supports resample_method='linear' only; "
                "it does not apply anti-aliasing."
            )

        # Select common physical time interval, snapping inward to a target-FS
        # absolute grid (multiples of 1/sampling_rate). No extrapolation.
        t_start = max(ik_time_og[0], grf_time_og[0])
        t_end = min(ik_time_og[-1], grf_time_og[-1])
        first_index = int(np.ceil(t_start * sampling_rate - 1e-8))
        last_index = int(np.floor(t_end * sampling_rate + 1e-8))
        if last_index < first_index:
            raise ValueError(f"{trial_name}: IK and GRF have no overlapping target-grid samples")

        time_arr = np.round(
            np.arange(first_index, last_index + 1, dtype=np.int64) / sampling_rate,
            8,
        )
        print(
            f"{trial_name}: aligning both signals to {sampling_rate} Hz "
            f"(linear interpolation, {time_arr.size} frames, "
            f"{time_arr[0]:.5f}-{time_arr[-1]:.5f} s)"
        )

        # Exclude pelvis translations from angular unwrapping.
        angle_ixs = [
            i for i, name in enumerate(original_ik_results_dofs)
            if name not in ("pelvis_tx", "pelvis_ty", "pelvis_tz")
        ]
        if resample_unwrap_angles and angle_ixs:
            pos_all[:, angle_ixs] = np.unwrap(pos_all[:, angle_ixs], axis=0)

        # Interpolate IK and GRF from THEIR OWN original timestamps.
        pos_all = np.column_stack([
            np.interp(time_arr, ik_time_og, pos_all[:, i])
            for i in range(pos_all.shape[1])
        ])
        grf_arr = np.column_stack([
            np.interp(time_arr, grf_time_og, grf_arr[:, i])
            for i in range(grf_arr.shape[1])
        ])
    else:
        if len(ik_time_og) != len(grf_time_og) or not np.allclose(
            ik_time_og, grf_time_og, atol=1e-8, rtol=0
        ):
            raise ValueError(
                f"{trial_name}: resample=False but IK and GRF timestamps do not match"
            )
        time_arr = ik_time_og

    # Rebuild GRF DataFrame on final time grid.
    grf_data = pd.DataFrame(grf_arr, columns=grf_cols)
    grf_data.insert(0, "time", time_arr)

    trial_length = pos_all.shape[0]
    assert len(grf_data) == trial_length

    # -------------------------
    # Map OpenSim coordinate order
    # -------------------------
    ik_coords_to_system_order = map_ik_coords_to_osim_system_order(osim_model, num_osim_coords, original_ik_results_dofs)

    # -------------------------
    # GRF column names
    # -------------------------
    grf_data_col_names = get_mot_grf_data_col_names(data_source=grf_data_source, osim_model_path=osim_path, trial_name=trial_name, grf_data=grf_data, demo_lookup=demo_lookup, subject_dir=subject_dir)

    missing_cols = [c for c in grf_data_col_names if c not in grf_data.columns]
    if len(missing_cols) > 0:
        raise ValueError(f"GRF file for {trial_name} is missing expected columns: {missing_cols}")

    # -------------------------
    # Pre-populate world-frame CoP
    # -------------------------
    cop_world_all = np.zeros(shape=(trial_length, 3 * num_contact_bodies))

    for body_ix in range(num_contact_bodies):
        cop_cols = grf_data_col_names[6 + 3*body_ix:6 + 3*body_ix + 3]
        cop_world_all[:, 3*body_ix:3*body_ix+3] = grf_data[cop_cols].to_numpy(dtype=float)

    # -------------------------
    # Optional treadmill adjustment
    # -------------------------
    if "treadmill" in full_activity_classification and adjust_treadmill:
        vel_all = finite_difference_derivative(time_arr, pos_all)
        heel_r_pos, heel_l_pos, grf_r_y, grf_l_y = get_heel_pos_and_grf_y_arrs_osim(trial_length, state_osim, osim_model, time_arr, pos_all, vel_all, ik_coords_to_system_order,
            grf_data[["time", grf_data_col_names[1], grf_data_col_names[4]]], mass, sampling_rate, filter_method=filter_method)

        pos_all, cop_world_all = adjust_pelvis_cop_translation(pos=pos_all,
                                                            cop_world_all=cop_world_all,
                                                            heel_r_pos=heel_r_pos,
                                                            heel_l_pos=heel_l_pos,
                                                            grf_r_y=grf_r_y,
                                                            grf_l_y=grf_l_y,
                                                            dof_names=original_ik_results_dofs,
                                                            coord_to_pelvis_trans_dof_name=coord_to_pelvis_trans_dof_name,
                                                            sampling_rate=sampling_rate,
                                                            subject_name=subject_name,
                                                            trial_name=trial_name,
                                                            datapath=osim_path,
                                                            debugging_mode=debugging_mode)

    # -------------------------
    # Optional pelvis orientation alignment
    # -------------------------
    if adjust_pelvis_orientation:
        pos_all, pelvis_orientation_rot_mat = align_moving_direction(pos_all, original_ik_results_dofs)

    else:
        pelvis_orientation_rot_mat = None

    # -------------------------
    # Compute (or re-compute) rest of joint kinematics based on (adjusted) pos
    # -------------------------
    vel_all = finite_difference_derivative(time_arr, pos_all)
    acc_all = finite_difference_derivative(time_arr, vel_all)

    # -------------------------
    # Map original IK order to AddBiomechanics DOF order
    # -------------------------
    pos, vel, acc = map_dof_osim_to_addb(pos_all, vel_all, acc_all, trial_name, trial_length, original_ik_results_dofs)

    return {
        # Common keys
        "frames": None,
        "first_passes": None,
        "pos": pos,
        "vel": vel,
        "acc": acc,
        "time_arr": time_arr,
        "cop_world_all": cop_world_all,
        "pelvis_orientation_rot_mat": pelvis_orientation_rot_mat,

        # MOT-specific keys
        "pos_all": pos_all,
        "vel_all": vel_all,
        "acc_all": acc_all,
        "original_ik_results_dofs": original_ik_results_dofs,
        "ik_coords_to_system_order": ik_coords_to_system_order,
        "grf_data": grf_data,
        "grf_data_col_names": grf_data_col_names,
    }


# # FOR DATA LOADING AND WRITING # #
def read_storage_file(file_path):
    """
    Reads (coordinate) data from an OpenSim file into a pandas DataFrame.
    
    Parameters:
    file_path (str): The path to the storage file.
    
    Returns:
    pd.DataFrame: A DataFrame containing the data from the storage file.
    in_degrees: bool of whether the coordinate data is in degrees or not.
    header_lines: the header of the storage file.
    """
    # Open the file and read all lines
    with open(file_path, 'r') as file:
        lines = file.readlines()

    # Determine if data is in degrees or not
    in_degrees = None
    for line in lines:
        if "indegrees" in line.lower():
            in_degrees = True if "yes" in line.lower() else False
            break

    # Find the index of the line containing 'endheader'
    header_end_idx = next(i for i, line in enumerate(lines) if 'endheader' in line)
    header_lines = lines[:header_end_idx+1]

    # Read the data into a DataFrame, skipping lines before 'endheader'
    data = pd.read_csv(file_path, sep=r'\s+', skiprows=header_end_idx + 1)
    return data, in_degrees, header_lines


def write_storage_file(file_path, df: pd.DataFrame, header_lines: list[str]):
    """
    Write a DataFrame back to .mot/.sto format, preserving header structure.
    Updates nRows and nColumns automatically.
    """
    n_rows, n_cols = df.shape

    new_header = []
    for line in header_lines:
        low = line.lower()
        if low.startswith("nrows="):
            new_header.append(f"nRows={n_rows}\n")
        elif low.startswith("ncolumns="):
            new_header.append(f"nColumns={n_cols}\n")
        else:
            new_header.append(line)

    with open(file_path, "w") as f:
        f.writelines(new_header)
        f.write("\t".join(df.columns) + "\n")
        for _, row in df.iterrows():
            f.write("\t".join(f"{val:.8f}" for val in row.values) + "\n")


def load_target_timestamps(path: str):
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, rhs = line.split(":", 1)
            start, end = rhs.strip().strip("[]").split(",")
            out[name.strip()] = (float(start), float(end))
    return out


# # FOR DATA FILTERING, RESAMPLING, AND MISC # #
def finite_difference_derivative(time, values):
    """
    Computes the derivative of `values` with respect to `time` using finite differences.
    
    Parameters:
    - time: A 1D array of time points.
    - values: A 2D array where each column corresponds to a different coordinate (e.g., x, y, z velocities).
    
    Returns:
    - derivative: A 2D array of the same shape as `values`, representing the derivative with respect to time.
    """
    # Initialize the derivative array
    derivative = np.zeros_like(values)
    
    # Compute time step differences
    dt = np.diff(time)
    
    # For internal points, use central difference
    derivative[1:-1] = (values[2:] - values[:-2]) / (time[2:] - time[:-2])[:, None]
    
    # For the boundary points, use forward and backward difference
    derivative[0] = (values[1] - values[0]) / dt[0]
    derivative[-1] = (values[-1] - values[-2]) / dt[-1]
    
    return derivative


# Butterworth filter implementation in Numpy (ChatGPT)
def butterworth_lowpass_numpy(fs, fc, order=4):
    # workaround since can't use scipy in my enviro due to library conflicts:
    # precompute b, a in another enviro for relevant cutoff frequencies (script in misc_utils)
    # assert order = 4 and fs = 100; implement other options later
    assert order == 4
    return BUTTER_COEFFS_LOOKUP[fs][fc]['b'], BUTTER_COEFFS_LOOKUP[fs][fc]['a']


# scipy filtfilt implementation with numpy (since can't use scipy in my osim enviro; from ChatGPT)
def filtfilt_numpy(x, b, a, padtype='odd', padlen=None):
    b = np.asarray(b)
    a = np.asarray(a)
    x = np.asarray(x)

    if x.ndim != 1:
        raise ValueError("This implementation only supports 1D signals.")

    # Normalize filter if needed
    if a[0] != 1.0:
        b = b / a[0]
        a = a / a[0]

    n = max(len(a), len(b))
    if padlen is None:
        padlen = 3 * (n - 1)
    padlen = min(padlen, len(x) - 1)

    if padlen < 1:
        raise ValueError("Signal too short for filtering. Try a smaller padlen or longer signal.")

    # Pad signal on both sides
    if padtype == 'odd':
        pre = 2 * x[0] - x[1:padlen + 1][::-1]
        post = 2 * x[-1] - x[-padlen - 1:-1][::-1]
    elif padtype == 'even':
        pre = x[1:padlen + 1][::-1]
        post = x[-padlen - 1:-1][::-1]
    elif padtype == 'constant':
        pre = np.full(padlen, x[0])
        post = np.full(padlen, x[-1])
    elif padtype is None:
        pre = post = np.zeros(0)
    else:
        raise ValueError(f"Unsupported padtype: {padtype}")

    x_padded = np.concatenate([pre, x, post])

    def lfilter_direct_form_ii(b, a, x):
        y = np.zeros_like(x)
        w = np.zeros(max(len(a), len(b)) - 1)
        for n in range(len(x)):
            y[n] = b[0] * x[n] + w[0]
            for i in range(1, len(w)):
                w[i - 1] = b[i] * x[n] + w[i] - a[i] * y[n]
            if len(w) > 0:
                w[-1] = b[-1] * x[n] - a[-1] * y[n]
        return y

    # Forward and backward filtering
    y = lfilter_direct_form_ii(b, a, x_padded)
    y = lfilter_direct_form_ii(b, a, y[::-1])[::-1]

    y_final = y[padlen:-padlen]
    assert len(x) == len(y_final)
    return y_final


def butter_lowpass_filter(data, cutoff, fs, order=4):
    """
    Assumes time dimension is the first dimension of the input 2D array.
    """
    from scipy.signal import butter, filtfilt  # lazy import to bypass Sherlock library issues
    assert data.ndim == 2, "Data to filter should be two dimensional"
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    if order == 2:  # opencap style for filtering DynamicsNet predictions
        print(f"Using OpenCap-style filtering...")
        y = filtfilt(b, a, data, axis=0, padtype='odd', padlen=3 * (max(len(b), len(a)) - 1))
    else:
        y = filtfilt(b, a, data, axis=0)  # time dim is first
    return y


# Different resampling methods:

# Adapted from GaitDynamics: https://github.com/stanfordnmbl/GaitDynamics/blob/c426a64cb1157a336162234052f9a62fd74b554a/example_usage/gait_dynamics.py#L2291
def linear_resample_data(trial_data, original_fre, target_fre):
    from scipy.interpolate import interp1d  # lazy import to bypass Sherlock library issues
    x, step = np.linspace(0., 1., trial_data.shape[0], retstep=True)
    new_x = np.arange(0., 1., step * original_fre / target_fre)
    f = interp1d(x, trial_data, axis=0)
    trial_data_resampled = f(new_x)
    return trial_data_resampled


# Functions for fixing Euler angle wrapping
def wrap_to_pi(x: np.ndarray) -> np.ndarray:
    # wrap to [-pi, pi)
    return (x + np.pi) % (2 * np.pi) - np.pi

def angle_wrap_transform(
    arr_TD: np.ndarray,
    angle_ixs: Optional[Sequence[int]] = None,
    mode: Literal["unwrap", "wrap"] = "unwrap",
    discont: float = np.pi,
    inplace: bool = False,
) -> np.ndarray:
    """
    Transform selected angle columns in (T, D) array.

    mode="unwrap": unwrap along time
    mode="wrap":   wrap to [-pi, pi)

    Returns transformed array (same object if inplace=True).
    """
    arr_TD = np.asarray(arr_TD)
    out = arr_TD if inplace else arr_TD.copy()

    if out.ndim != 2:
        raise ValueError("arr_TD must be 2D (T, D).")

    if angle_ixs is None:
        angle_ixs = range(out.shape[1])

    if mode == "unwrap":
        for j in angle_ixs:
            out[:, j] = np.unwrap(out[:, j], discont=discont)
        return out

    if mode == "wrap":
        for j in angle_ixs:
            out[:, j] = (out[:, j] + np.pi) % (2 * np.pi) - np.pi
        return out

    raise ValueError(f"Unknown mode='{mode}'. Use 'unwrap' or 'wrap'.")


def resample_data(
    time_og: ndarray,
    data: ndarray,
    target_fs: int,
    original_fs: Union[float, None] = None,
    padtype: str = "line",
    method: str = "linear",
    unwrap_angles: bool = False,
    angle_ixs: List[int] = None,
    round_time_num_digs: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Uses either polyphase or linear resampling
    """
    if time_og.ndim != 1:
        raise ValueError("time_og must be 1D (T,).")
    if len(time_og) < 2:
        raise ValueError("Need at least 2 samples.")
    if data.shape[0] != len(time_og):
        raise ValueError(f"Data must have same first dimension as time. Got {data.shape[0]=}, {len(time_og)=}.")

    # Uniform sampling check and infer original frequency if not provided
    dt = np.diff(time_og)
    if np.any(dt <= 0):
        raise ValueError("time_og must be strictly increasing.")
    if np.std(dt) / (np.mean(dt) + 1e-12) > 1e-2:
        raise ValueError("Non-uniform time.")
    if original_fs is None: original_fs = 1.0 / np.mean(dt)
    if round_time_num_digs is None: round_time_num_digs = max(0, int(np.ceil(np.log10(target_fs))))

    def construct_time_new(t0: float, n: int, target_fs: int, round_time_num_digs: int):
        time_new = t0 + np.arange(n, dtype=float) / float(target_fs)
        if round_time_num_digs is not None:
            time_new = np.round(time_new, round_time_num_digs)
        if np.any(np.diff(time_new) <= 0): raise ValueError("time must be strictly increasing.")
        return time_new

    # Unwrap angles in given input data if specified (and thus assuming data contains angles)
    if unwrap_angles:
        data = angle_wrap_transform(data, angle_ixs, "unwrap")

    # Resample data based on method and construct new time array
    if method.lower() == "linear":
        data_new = linear_resample_data(data, original_fs, target_fs)

        # Construct time array from the actual linear-resampling output length
        time_new = construct_time_new(time_og[0], data_new.shape[0], target_fs, round_time_num_digs)

    elif method.lower() == "polyphase":
        from scipy.signal import resample_poly

        up = int(target_fs)
        down = int(round(original_fs))

        # Discover canonical output length with the first continuous col
        probe = resample_poly(
            data[:, 0] if data.ndim > 1 else data,
            up,
            down,
            padtype=padtype
        )
        n_new = len(probe)

        # Construct new time arr
        time_new = construct_time_new(time_og[0], n_new, target_fs, round_time_num_digs)

        def resample_cont(x: np.ndarray) -> np.ndarray:
            y = resample_poly(x, up, down, padtype=padtype)
            # minimal align to n_new without re-interpolating
            if len(y) > n_new:
                return y[:n_new]
            if len(y) < n_new:
                return np.pad(y, (0, n_new - len(y)), mode="edge")
            return y

        if data.ndim == 1:
            data_new = resample_cont(data)
        else:
            data_new = np.empty((n_new, data.shape[1]), dtype=float)
            for j in range(data.shape[1]):
                data_new[:, j] = resample_cont(data[:, j])

    else:
        raise ValueError(f"Invalid resampling method: {method}")

    if unwrap_angles:
        data_new = angle_wrap_transform(data_new, angle_ixs, "wrap")

    return time_new, data_new


def calculate_sampling_rate(times: ndarray, tol: float = 5e-3):
    """
    Estimate sampling rate (Hz) from timestamps (s).
    Warn if max |Δt - median(Δt)| / median(Δt) > tol.
    """
    assert times.ndim == 1
    
    if times.size < 2:
        raise ValueError("Need ≥2 timestamps")

    # ensure meaningful diffs
    if np.any(np.diff(times) <= 0):
        raise ValueError("Timestamps not strictly increasing.")

    dt = np.diff(times)
    if np.any(dt == 0):
        raise ValueError("Duplicate timestamps found")
    if dt.size == 0:
        raise ValueError("No positive Δt found")

    dt_med = np.median(dt)
    fs = 1.0 / dt_med

    # simple jitter check
    max_rel_dev = np.max(np.abs(dt - dt_med)) / dt_med
    if max_rel_dev > tol:
        warnings.warn(f"Non-uniform Δt: max rel dev {max_rel_dev:.2%} (> {tol:.2%}).", RuntimeWarning)

    return int(np.rint(fs))


def filter_acc_feats(acc: ndarray, root_linear_acc: ndarray, root_angular_acc: ndarray, com_acc_kin: ndarray, F_zmp: ndarray, r_zmp: ndarray, M_zmp: ndarray, body_node_to_accs: Dict[str, ndarray],
                     fs: int, activity_type: str, custom_cutoff: int = None, method: str = "numpy"):
    fc = CUTOFF_FREQS_LOOKUP[activity_type]
    if custom_cutoff:  # override if specified
        fc = custom_cutoff
    print(f"Using {method} and cutoff {fc} Hz for filtering acc feats...")
    
    # Lowpass filter acc and ZMP feats
    if method == "scipy":
        acc[:] = butter_lowpass_filter(acc, fc, fs, 4)
        root_linear_acc[:] = butter_lowpass_filter(root_linear_acc, fc, fs, 4)
        root_angular_acc[:] = butter_lowpass_filter(root_angular_acc, fc, fs, 4)
        com_acc_kin[:] = butter_lowpass_filter(com_acc_kin, fc, fs, 4)
        F_zmp[:] = butter_lowpass_filter(F_zmp, fc, fs, 4)
        r_zmp[:] = butter_lowpass_filter(r_zmp, fc, fs, 4)
        M_zmp[:] = butter_lowpass_filter(M_zmp, fc, fs, 4)
        if body_node_to_accs is not None:
            for body_name in body_node_to_accs:
                body_node_to_accs[body_name[:]] = butter_lowpass_filter(body_node_to_accs[body_name], fc, fs, 4)
    
    elif method == "numpy":
        b, a = butterworth_lowpass_numpy(fs = fs, fc = fc, order = 4)
        for dof in range(len(SkeletonNames.DOF_NAMES)):
            acc[:, dof] = filtfilt_numpy(acc[:, dof], b, a)
        for c in range(3):
            root_linear_acc[:, c] = filtfilt_numpy(root_linear_acc[:, c], b, a)
            root_angular_acc[:, c] = filtfilt_numpy(root_angular_acc[:, c], b, a)
            com_acc_kin[:, c] = filtfilt_numpy(com_acc_kin[:, c], b, a)
            F_zmp[:, c] = filtfilt_numpy(F_zmp[:, c], b, a)
            r_zmp[:, c] = filtfilt_numpy(r_zmp[:, c], b, a)
            M_zmp[:, c] = filtfilt_numpy(M_zmp[:, c], b, a)
            if body_node_to_accs is not None:
                for body_name in body_node_to_accs:
                    body_node_to_accs[body_name][:, c] = filtfilt_numpy(body_node_to_accs[body_name][:, c], b, a)


def filter_vel_feats_for_acc(root_angular_vel: ndarray, root_linear_vel: ndarray, com_vel_kin: ndarray, fs: int, activity_type: str, custom_cutoff: int = None, method: str = "numpy"):
    fc = CUTOFF_FREQS_LOOKUP[activity_type]
    if custom_cutoff:  # override if specified
        fc = custom_cutoff
    print(f"Using cutoff {fc} Hz for filtering vel feats...")

    if method == "scipy":
        root_angular_vel[:] = butter_lowpass_filter(root_angular_vel, fc, fs, 4)
        root_linear_vel[:] = butter_lowpass_filter(root_linear_vel, fc, fs, 4)
        com_vel_kin[:] = butter_lowpass_filter(com_vel_kin, fc, fs, 4)

    elif method == "numpy":
        b, a = butterworth_lowpass_numpy(fs = fs, fc = fc, order = 4)
        for c in range(3):
            root_angular_vel[:, c] = filtfilt_numpy(root_angular_vel[:, c], b, a)
            root_linear_vel[:, c] = filtfilt_numpy(root_linear_vel[:, c], b, a)
            com_vel_kin[:, c] = filtfilt_numpy(com_vel_kin[:, c], b, a)


def filter_vel_feats(vel: ndarray, root_linear_vel: ndarray, root_angular_vel: ndarray, heel_vel: ndarray, toes_vel: ndarray,
                     fs: int, activity_type: str, custom_cutoff: int = None):
    fc = CUTOFF_FREQS_LOOKUP[activity_type]
    if custom_cutoff:  # override if specified
        fc = custom_cutoff
        print(f"Using custom cutoff {custom_cutoff} Hz for filtering acc feats")
    
    # Lowpass filter vel feats
    b, a = butterworth_lowpass_numpy(fs = fs, fc = fc, order = 4)
    for dof in range(len(SkeletonNames.DOF_NAMES)):
        vel[:, dof] = filtfilt_numpy(vel[:, dof], b, a)
    for c in range(3):
        root_linear_vel[:, c] = filtfilt_numpy(root_linear_vel[:, c], b, a)
        root_angular_vel[:, c] = filtfilt_numpy(root_angular_vel[:, c], b, a)
        heel_vel[:, c] = filtfilt_numpy(heel_vel[:, c], b, a)
        toes_vel[:, c] = filtfilt_numpy(toes_vel[:, c], b, a)


# # FOR TRANSFORMATIONS # #
def extract_ground_transform_matrix(body: osim.Body, state: osim.simbody.State):
    """
    Returns:
        g_R_b = rotation matrix from body to ground
        p_gb = translation vector from body to ground
    """
    g_T_b = body.getTransformInGround(state)
    # Extract rotation matrix
    g_R_b = np.array([[g_T_b.R().get(i, j) for j in range(3)] for i in range(3)])
    # Extract translation vector
    p_gb = np.array([g_T_b.p().get(i) for i in range(3)]).reshape(3, 1)
    return g_R_b, p_gb

def construct_inverse_transf_matrix(g_R_b: ndarray, p_gb: ndarray):
    """
    Inputs:
        g_R_b = rotation matrix from b to g
        p_gb = translation vector from b to g
    Returns:
        b_T_g = transformation matrix from g to b
    """
    b_R_g = g_R_b.T
    p_bg = -1 * np.matmul(b_R_g, p_gb)
    b_T_g = np.vstack((np.hstack((b_R_g, p_bg)), [0,0,0,1]))
    return b_T_g

def get_ground_to_body_transforms(body_name: str, osim_model: osim.Model, state: osim.simbody.State):
    """
    Returns: 
        p_T_g: transformation matrix from ground to body
        p_R_g: rotation matrix from ground to body
    """
    body = osim_model.getBodySet().get(body_name)
    g_R_b, p_gb = extract_ground_transform_matrix(body, state)
    b_R_g = g_R_b.T
    # Construct inverse transformation matrix
    b_T_g = construct_inverse_transf_matrix(g_R_b, p_gb)
    return b_T_g, b_R_g


def apply_transformation_matrix(transf_matrix: ndarray, data: ndarray):
    assert transf_matrix.shape == (4,4), f"Must be transformation matrix; current shape: {transf_matrix.shape}"
    assert data.shape == (3,), f"Data to transform must be 3D vector"
    data = np.append(data, 1)  # add homogeneous coordinate
    data = transf_matrix @ data
    data = data[0:3]  # remove homogeneous coordinate
    return data


def invert_transforms_batch(T):
    """
    Vectorized inversion of batched 4x4 transforms.
    T: (..., 4, 4), where leading dims can be B,T or N, etc.
    Returns: (..., 4, 4)
    """
    assert T.shape[-1] == T.shape[-2] == 4
    R = T[..., :3, :3]
    p = T[..., :3, 3]
    R_inv = np.swapaxes(R, -1, -2)
    p_inv = -np.einsum('...ij,...j->...i', R_inv, p)
    T_inv = np.zeros_like(T)
    T_inv[..., :3, :3] = R_inv
    T_inv[..., :3, 3] = p_inv
    T_inv[..., 3, 3] = 1.0
    return T_inv


def transform_points_batch(points: np.ndarray, transforms: np.ndarray) -> np.ndarray:
    """
    Vctorized position transformation using 4x4 transforms.

    Args:
        points: np.ndarray
            Shape (..., 3) — coordinates to transform (e.g., CoP in local frame).
        transforms: np.ndarray
            Shape (..., 4, 4) — corresponding 4x4 transforms.
            The leading dimensions before 4x4 must match those of `points`.

    Returns:
        np.ndarray of same leading shape as `points` — transformed positions.
    """
    assert points.shape[-1] == 3, f"Expected points[..., 3], got shape {points.shape}"
    assert transforms.shape[-2:] == (4, 4), f"Expected transforms[..., 4, 4], got shape {transforms.shape}"
    assert points.shape[:-1] == transforms.shape[:-2], (f"Leading dims before 4x4 must match: points {points.shape[:-1]} vs transforms {transforms.shape[:-2]}")
    R = transforms[..., :3, :3]   # (..., 3, 3)
    p = transforms[..., :3, 3]    # (..., 3)
    return np.einsum('...ij,...j->...i', R, points) + p


# # FOR OSIM # #
def write_osim_model(subject: nimble.biomechanics.SubjectOnDisk, pass_number: int, osim_out_path: str):
    subject_xml = subject.getOpensimFileText(pass_number)
    with open(osim_out_path, 'w') as file:
        file.write(subject_xml)


def load_osim_model(model_path: str):
    osim_model = osim.Model(model_path)
    num_coords = osim_model.getNumCoordinates()
    joint_set = osim_model.getJointSet()
    num_joints = osim_model.getNumJoints()
    osim_joint_names = [joint_set.get(i).getName() for i in range(num_joints)]
    return osim_model, num_coords, joint_set, osim_joint_names


def map_ik_coords_to_osim_system_order(osim_model: osim.Model, num_osim_coords: int, ik_coords_names: List[str]) -> Dict[int, int]:
    """
    Get indices of IK results coords for OpenSim system order.

    Note: 'ik_coords_names' should be in order of IK results file (if evaluating a .mot/sto IK results file),
    or the AddB Dataset DoF ordering.
    """
    system_order_coords = osim.createStateVariableNamesInSystemOrder(osim_model)[0:num_osim_coords]
    ik_coords_to_system_order: Dict[str, int] = {}
    for ik_coord_ix, ik_coord_name in enumerate(ik_coords_names):
        for system_coord_ix, system_coord_name in enumerate(system_order_coords):
            if f"/{ik_coord_name}/" in system_coord_name:
                ik_coords_to_system_order[ik_coord_ix] = system_coord_ix
    return ik_coords_to_system_order


def update_osim_state(state: osim.simbody.State, osim_model: osim.Model, time: float, pos_frame: ndarray, vel_frame: ndarray, ik_results_to_system_order: Dict):
    assert pos_frame.ndim == vel_frame.ndim == 1
    if time is not None: state.setTime(time)
    for k, v in ik_results_to_system_order.items():
        state.updQ()[v] = float(pos_frame[k])
        state.updU()[v] = float(vel_frame[k])
    osim_model.realizeVelocity(state)


# # FOR COMPUTING FEATURES # #
def calc_joint_center_trajectories(joint_centers: ndarray, frame: int, addb_dataset_joint_names: List[str], osim_joint_names: List[str], osim_joint_set: osim.JointSet, state_osim: osim.State, ref_frame: str = "root", p_T_g: ndarray = None):
    for joint_ix, joint_name in enumerate(addb_dataset_joint_names):
        if joint_name not in osim_joint_names:
            joint_name = SkeletonNames.JOINT_ALIASES.get(joint_name, joint_name)
        if "knee" in joint_name:
            knee_ix = next((i for i, s in enumerate(osim_joint_names) if joint_name in s), -1)
            if knee_ix == -1: raise ValueError("A knee joint was not found in OpenSim model.")
            joint = osim_joint_set.get(knee_ix)
        else:
            joint = osim_joint_set.get(joint_name)
        joint_center = np.array([joint.getChildFrame().getPositionInGround(state_osim).get(i) for i in range(3)])
        if ref_frame == "root":
            assert p_T_g.shape == (4,4), f"Must be transformation matrix; current shape: {p_T_g.shape}"
            joint_center = apply_transformation_matrix(p_T_g, joint_center)
        joint_centers[frame, joint_ix*3: joint_ix*3+3] = joint_center


def calc_root_velocities(root_angular_vel: ndarray, root_linear_vel: ndarray, root_angular_vel_world: ndarray, root_linear_vel_world: ndarray, frame: int, osim_model: osim.Model, state_osim: osim.State, ref_frame: str = "root", p_R_g: ndarray = None):
    """ Construct root body linear and angular kinematics feats
    """
    pelvis_body = osim_model.getBodySet().get("pelvis")
    pelvis_vel = pelvis_body.getVelocityInGround(state_osim)
    pelvis_angular_vel = np.array([pelvis_vel.get(0).get(i) for i in range(3)])
    pelvis_body_com = pelvis_body.get_mass_center()
    pelvis_linear_vel = pelvis_body.findStationVelocityInGround(state_osim, pelvis_body_com).to_numpy()
    root_angular_vel_world[frame, :] = pelvis_angular_vel
    root_linear_vel_world[frame, :] = pelvis_linear_vel
    if ref_frame == "root":
        assert p_R_g.shape == (3,3), f"Must be rotation matrix; current shape: {p_R_g.shape}"
    root_angular_vel[frame, :] = p_R_g @ pelvis_angular_vel if ref_frame == "root" else pelvis_angular_vel
    root_linear_vel[frame, :] = p_R_g @ pelvis_linear_vel if ref_frame == "root" else pelvis_linear_vel


def calc_wbam(wbam: ndarray, frame: int, osim_model: osim.Model, state_osim: osim.State, ref_frame: str = "root", p_R_g: ndarray = None):
    wbam_curr = osim_model.calcAngularMomentum(state_osim).to_numpy()
    if ref_frame == "root":
        assert p_R_g.shape == (3,3), f"Must be rotation matrix; current shape: {p_R_g.shape}"
    wbam[frame, :] = p_R_g @ wbam_curr if ref_frame == "root" else wbam_curr


def calc_com_kin(com_pos_kin: ndarray, com_vel_kin_world: ndarray, frame: int, osim_model: osim.Model, state_osim: osim.State, ref_frame: str = "root", p_R_g: ndarray = None, p_T_g: ndarray = None):
    com_pos_kin_curr = osim_model.calcMassCenterPosition(state_osim).to_numpy()
    com_vel_kin_curr = osim_model.calcMassCenterVelocity(state_osim).to_numpy()
    if ref_frame == "root":
        assert p_R_g.shape == (3,3), f"Must be rotation matrix; current shape: {p_R_g.shape}"
        assert p_T_g.shape == (4,4), f"Must be transformation matrix; current shape: {p_T_g.shape}"
    com_pos_kin[frame, :] = apply_transformation_matrix(p_T_g, com_pos_kin_curr) if ref_frame == "root" else com_pos_kin_curr
    com_vel_kin_world[frame,:] = com_vel_kin_curr


def calc_feet_kinematics(heel_pos: ndarray, toes_pos: ndarray, heel_vel: ndarray, toes_vel: ndarray, frame: int, osim_model: osim.Model, state_osim: osim.State, ref_frame: str = "root", p_R_g: ndarray = None, p_T_g: ndarray = None):
    """
    Construct feet kinematics feats
    """
    feet_body_names = ["calcn_r", "calcn_l", "toes_r", "toes_l"]  # order: right, then left
    assert all(foot_name in SkeletonNames.BODY_NAMES for foot_name in feet_body_names), \
    "One or more foot body names not found in SkeletonNames.BODY_NAMES"
    if ref_frame == "root":
        if p_R_g is not None: assert p_R_g.shape == (3,3), f"Must be rotation matrix; current shape: {p_R_g.shape}"
        if p_T_g is not None: assert p_T_g.shape == (4,4), f"Must be transformation matrix; current shape: {p_T_g.shape}"
    feet_body_coms: List[ndarray] = []
    feet_body_vels: List[ndarray] = []
    for body_name in feet_body_names:
        body = osim_model.getBodySet().get(body_name)
        body_com_local = body.get_mass_center()  # get CoM locations: (NOTE: get_mass_center() reports in body frame !)
        # Transform CoM location to world frame (and then pelvis frame if needed)
        if (heel_pos is not None) or (toes_pos is not None):
            body_com = body.findStationLocationInGround(state_osim, body_com_local).to_numpy()
            if ref_frame == "root": body_com = apply_transformation_matrix(p_T_g, body_com)
            feet_body_coms.append(body_com)
        if (heel_vel is not None) or (toes_vel is not None):
            body_vel = body.findStationVelocityInGround(state_osim, body_com_local).to_numpy()
            if ref_frame == "root": body_vel = p_R_g @ body_vel
            feet_body_vels.append(body_vel)
    # Store:
    if heel_pos is not None:
        heel_pos[frame, 0:3] = feet_body_coms[0]
        heel_pos[frame, 3:6] = feet_body_coms[1]
    if toes_pos is not None:
        toes_pos[frame, 0:3] = feet_body_coms[2]
        toes_pos[frame, 3:6] = feet_body_coms[3]
    if heel_vel is not None:
        heel_vel[frame, 0:3] = feet_body_vels[0]
        heel_vel[frame, 3:6] = feet_body_vels[1]
    if toes_vel is not None:
        toes_vel[frame, 0:3] = feet_body_vels[2]
        toes_vel[frame, 3:6] = feet_body_vels[3]


def calc_zmp_feats(F_zmp: ndarray, r_zmp: ndarray, M_zmp: ndarray, frame: int, osim_model: osim.Model, state_osim: osim.State, 
                   num_osim_coords: int, acc_frame: ndarray, ik_coords_to_system_order: Dict[int, int], pelvis_joint: osim.Joint, idSolver: osim.InverseDynamicsSolver,
                   ref_frame: str = "root", p_R_g: ndarray = None, p_T_g: ndarray = None):
    
    assert acc_frame.ndim == 1
    if ref_frame == "root":
        assert p_R_g.shape == (3,3), f"Must be rotation matrix; current shape: {p_R_g.shape}"
        assert p_T_g.shape == (4,4), f"Must be transformation matrix; current shape: {p_T_g.shape}"

    udot = osim.Vector(num_osim_coords, 0.0)
    for k, v in ik_coords_to_system_order.items():
        udot[v] = acc_frame[k]
    # Solve ID:
    genForces = idSolver.solve(state_osim, udot)
    # Convert the generalized forces from ID to an equivalent set of body forces and get pelvis spatial force:
    pelvisSpatialForce = pelvis_joint.calcEquivalentSpatialForce(state_osim, genForces)
    # Store accordingly:
    ang_resid_worldframe_all = np.array([pelvisSpatialForce.get(0)[0], pelvisSpatialForce.get(0)[1], pelvisSpatialForce.get(0)[2]])
    lin_resid_worldframe_all = np.array([pelvisSpatialForce.get(1)[0], pelvisSpatialForce.get(1)[1], pelvisSpatialForce.get(1)[2]])
    # # Express pelvis residuals at origin: Equation 16 in Xiang et al. (2009) # #
    # Get pelvis position in world frame:
    r_op_osim = pelvis_joint.getChildFrame().findStationLocationInGround(state_osim, osim.Vec3())
    r_op = np.array([r_op_osim.get(0), r_op_osim.get(1), r_op_osim.get(2)])
    ang_resid_origin = ang_resid_worldframe_all + np.cross(r_op, lin_resid_worldframe_all)
    lin_resid_origin = lin_resid_worldframe_all
    # # Express pelvis residuals at ZMP: Equation 17-20 in Xiang et al. (2009), adjusting for our coord system # #
    F_zmp_curr = lin_resid_origin
    r_zmp_curr = np.array([ang_resid_origin[2] / lin_resid_origin[1], 0, -1*ang_resid_origin[0] / lin_resid_origin[1]])
    M_zmp_curr = np.array([0, ang_resid_origin[1] - r_zmp_curr[2]*lin_resid_origin[0] + r_zmp_curr[0]*lin_resid_origin[2], 0])
    F_zmp[frame, :] = p_R_g @ F_zmp_curr if ref_frame == "root" else F_zmp_curr
    r_zmp[frame, :] = apply_transformation_matrix(p_T_g, r_zmp_curr) if ref_frame == "root" else r_zmp_curr
    M_zmp[frame, :] = p_R_g @ M_zmp_curr if ref_frame == "root" else M_zmp_curr


def calc_acc_feats(root_angular_vel: ndarray, root_linear_vel: ndarray, com_vel_kin: ndarray, body_node_to_vels: Dict[str, ndarray], time: ArrayLike, ref_frame: str = "root", p_R_g_all: ndarray = None):
    assert root_angular_vel.shape[0] == root_linear_vel.shape[0] == com_vel_kin.shape[0] == len(time)
    
    # root linear and angular acc:
    root_angular_acc = finite_difference_derivative(time, root_angular_vel)
    root_linear_acc = finite_difference_derivative(time, root_linear_vel)
    root_linear_acc[:, 1] += 9.81  # gravity offset in vertical world coordinate
    # com acc:
    com_acc_kin = finite_difference_derivative(time, com_vel_kin)
    com_acc_kin[:, 1] += 9.81  # gravity offset in vertical world coordinate
    # body node accs:
    body_node_to_accs = {name: np.zeros(shape=(len(time), 3)) for name in SkeletonNames.BODY_NAMES}
    if body_node_to_vels is not None:
        for body_node_name, body_node_vel in body_node_to_vels.items():
            body_node_to_accs[body_node_name] = finite_difference_derivative(time, body_node_vel)
            body_node_to_accs[body_node_name][:, 1] += 9.81  # gravity offset in vertical world coordinate
    else: body_node_to_accs = None

    if ref_frame == "root":
        assert p_R_g_all.shape[-2:] == (3,3), f"Must be vector of rotation matrices; current shape: {p_R_g_all.shape}"
        root_angular_acc = np.einsum('nij,nj->ni', p_R_g_all, root_angular_acc)
        root_linear_acc = np.einsum('nij,nj->ni', p_R_g_all, root_linear_acc)
        com_acc_kin = np.einsum('nij,nj->ni', p_R_g_all, com_acc_kin)
        if body_node_to_vels is not None:
            for body_node_name, body_node_acc in body_node_to_accs.items():
                body_node_to_accs[body_node_name] = np.einsum('nij,nj->ni', p_R_g_all, body_node_acc)

    return root_angular_acc, root_linear_acc, com_acc_kin, body_node_to_accs


def calc_body_node_vel_feats(body_node_to_vels: Dict[str, ndarray], frame: int, osim_model: osim.Model, state_osim: osim.State):
    for body_node_name, body_node_vel in body_node_to_vels.items():
        body = osim_model.getBodySet().get(body_node_name)
        body_com_local = body.get_mass_center()
        body_vel = body.findStationVelocityInGround(state_osim, body_com_local).to_numpy()
        body_node_vel[frame, :] = body_vel


# # INVERSE DYNAMICS # #
def run_opensim_id(
    trial_name: str,
    start_time: float,
    end_time: float,
    osim_model_path: str,
    ik_path: str,
    ext_loads_path: str,
    report_dir: str,
    cutoff: int = -1
) -> None:
    """
    Run OpenSim's InverseDynamicsTool using predicted external loads.
    """
    # Load model
    model = osim.Model(osim_model_path)

    # Configure the InverseDynamicsTool
    idTool = osim.InverseDynamicsTool()
    idTool.setModel(model)
    model.initSystem()

    # Low-pass filter cutoff for kinematics inside ID tool (Hz); -1 = no filtering
    idTool.setLowpassCutoffFrequency(cutoff)

    forces = osim.ArrayStr()
    forces.append("Muscles")
    idTool.setExcludedForces(forces)

    # Other trial-specific setup
    idTool.setName(trial_name)
    idTool.setStartTime(float(start_time))
    idTool.setEndTime(float(end_time))
    idTool.setCoordinatesFileName(ik_path)
    idTool.setExternalLoadsFileName(ext_loads_path)
    idTool.setOutputGenForceFileName(f"{trial_name}_ID_results.sto")
    idTool.setResultsDir(report_dir)
    
    print(f"[ID] Running InverseDynamicsTool for {trial_name} from {float(start_time)} sec to {float(end_time)} sec...")
    idTool.run()
    print(f"[ID] Done. Results in {report_dir}")


def write_external_loads_xml(trial_name: str, mot_path: str, out_xml_path: str):  
    # NOTE: currently hard-coded to write mot function
    extLoads = osim.ExternalLoads()
    extLoads.setName(trial_name)
    extLoads.setDataFileName(mot_path)

    for side in ["r", "l"]:
        ext_force = osim.ExternalForce()
        ext_force.setName(f"predicted_grfs_{side}")
        ext_force.set_applied_to_body(f"calcn_{side}")
        ext_force.set_force_expressed_in_body("ground")
        ext_force.set_point_expressed_in_body("ground")
        ext_force.set_force_identifier(f"{side.upper()}_ground_force_v")
        ext_force.set_point_identifier(f"{side.upper()}_ground_force_p")
        ext_force.set_torque_identifier(f"{side.upper()}_ground_torque_")
        extLoads.cloneAndAppend(ext_force)

    extLoads.printToXML(out_xml_path)
    print(f"Wrote ExternalLoads XML to {out_xml_path}")


def write_grf_mot(out_data: Dict[str, np.ndarray], trial_name: str, out_mot_dir: str):
    """
    Write a .mot file containing GRF, CoP, and origin moment values.

    Args:
        out_data: Dict containing GRF data
        trial_name: Name of the trial group in the HDF5 file
        out_mot_dir: Output .mot file path
    """
    forces = out_data['forces']
    cops = out_data['cops']
    torques = out_data['torques']
    time = out_data['time_arr']
    assert len(time) == forces.shape[0] == cops.shape[0] == torques.shape[0]

    nRows = forces.shape[0]

    # Extract per side
    R_grf = forces[:, 0:3]
    L_grf = forces[:, 3:6]
    R_cop = cops[:, 0:3]
    L_cop = cops[:, 3:6]
    R_torque = torques[:, 0:3]
    L_torque = torques[:, 3:6]

    data = np.hstack([time[:, None],
                      R_grf, R_cop, R_torque,
                      L_grf, L_cop, L_torque])
    nColumns = data.shape[1]

    # Column headers
    headers = [
        "time",
        "R_ground_force_vx", "R_ground_force_vy", "R_ground_force_vz",
        "R_ground_force_px", "R_ground_force_py", "R_ground_force_pz",
        "R_ground_torque_x", "R_ground_torque_y", "R_ground_torque_z",
        "L_ground_force_vx", "L_ground_force_vy", "L_ground_force_vz",
        "L_ground_force_px", "L_ground_force_py", "L_ground_force_pz",
        "L_ground_torque_x", "L_ground_torque_y", "L_ground_torque_z"
    ]

    # Write .mot file
    outpath = os.path.join(out_mot_dir, f"{trial_name}_grf.mot")
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    with open(outpath, 'w') as f:
        f.write(f"nColumns={nColumns}\n")
        f.write(f"nRows={nRows}\n")
        f.write("DataType=double\n")
        f.write("version=3\n")
        f.write("OpenSimVersion=4.1\n")
        f.write("endheader\n")
        f.write('\t'.join(headers) + '\n')
        for row in data:
            row_str = '\t'.join(f"{v:.8f}" for v in row)
            f.write(f"{row_str}\n")
    print(f"Wrote {trial_name}_grf.mot ({len(time)} frames, {1/np.mean(np.diff(time)):.8f} Hz)")


def write_ik_mot(out_data: Dict[str, np.ndarray], trial_name: str, out_mot_dir: str, in_degrees = False):
    """
    Write a .mot file from the 'pos' values in a given trial from an HDF5 or b3d file.

    NOTE: in_degrees will likely always be False, since coming from b3ds (AddBiomechanics in radians), and h5s from b3ds
    """
    pos = out_data['pos']
    time = out_data['time_arr']

    nRows, nColumns = pos.shape

    # Header lines
    in_degrees_line = "yes" if in_degrees else "no"
    header = [
        "Coordinates",
        "version=1",
        f"nRows={nRows}",
        f"nColumns={nColumns + 1}",  # extra for time column
        f"inDegrees={in_degrees_line}",
        "",
        "Units are S.I. units (second, meters, Newtons, ...)",
        "If the header above contains a line with 'inDegrees', this indicates whether rotational values are in degrees (yes) or radians (no).",
        "",
        "endheader"
    ]

    # Create column names
    columns = ['time'] + out_data['dof_names']

    # Write to file
    outpath = os.path.join(out_mot_dir, f"{trial_name}_ik.mot")
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    with open(outpath, 'w') as f:
        for line in header:
            f.write(line + '\n')
        f.write('\t'.join(columns) + '\n')
        for t, row in zip(time, pos):
            row_str = '\t'.join(f"{v:.8f}" for v in row)
            f.write(f"{t:.8f}\t{row_str}\n")
    print(f"Wrote {trial_name}_ik.mot ({len(time)} frames, {1/np.mean(np.diff(time)):.8f} Hz)")


def write_time_shifted_ik(ik_path: str, out_path: str, ik_time_delay: float):
    """
    Write a copy of `ik_path` with the time column shifted by -ik_time_delay.
    Convention: ik_time_delay > 0 means IK lags GRF, so we shift IK earlier.
    """
    # Load original IK storage
    storage = osim.Storage(ik_path)

    # Shift the time column *in place*
    storage.shiftTime(ik_time_delay)

    # Ensure output directory exists
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Python binding renames Storage::print(...) to printToFile(...)
    storage.printToFile(out_path, "w", "")

    print(f"Wrote time-shifted IK to: {out_path}")


# integrate in manual reviews from OpenSimDataReviewer
def use_osdr_manual_review(labels_path: str, time_arr: ndarray, missing_grf: ndarray):
    with open(labels_path) as f:
        labels = json.load(f)
    invalid_ranges = labels["plates"][0].get("invalid", []) if labels.get("plates") else []
    for start, end in invalid_ranges:
        missing_grf[(time_arr >= start) & (time_arr <= end)] = 1
    print(f"Incorporated OpenSimDataReviewer manual reviews: {invalid_ranges}")
