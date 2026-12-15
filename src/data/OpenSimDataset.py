# Dataset that inputs .sto/.mot inverse kinematic results and constructs input dict for model inference
import opensim as osim
import nimblephysics as nimble
import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np
from numpy import ndarray
from typing import Dict, List, Tuple, Iterable

from data.AddBiomechanicsDataset import InputDataKeys, OutputDataKeys, SkeletonNames, tensorfy_data
from data.helpers import *

np.random.seed(42)


# small helper for data extraction
def extract_fp_data(df, cols, t):
    if t in df["time"].values:
        return np.array([df.loc[df["time"] == t, col].values[0] for col in cols])
    else:
        print(f"could not find force plate value for t = {t}")
        return np.nan


class OpenSimDataset(Dataset):
    stride: int
    model_path: str
    subject_mass: float
    ik_path: str
    activity_type: str
    window_size: int
    device: torch.device
    dtype: torch.dtype
    windows: List[Tuple[int, float]]  # start frame of contiguous window
    num_dofs: int
    num_joints: int
    # Which reference frame the features will be in
    ref_frame: str
    # Whether to use intermed supervision or not
    use_intermed_supervision: bool
    # Whether to normalize inputs/outputs or not
    normalize_inputs: bool
    normalize_outputs: bool
    # Store training set normalization stats
    train_norm_stats: Dict[str, Dict[str, ndarray]]

    
    def __init__(self,
                 model_path: str,
                 ik_path: str,
                 activity_type: str,  # for filtering cutoff
                 window_size: int,
                 device: torch.device = torch.device('cpu'),
                 dtype: torch.dtype = torch.float32,
                 subject_mass: float = 0.0,
                 stride: int = 1,
                 ref_frame: str = 'root',
                 use_intermed_supervision: bool = False,
                 normalize_inputs: bool = False,
                 normalize_outputs: bool = False,
                 mask_zmp_feats: bool = False,
                 vel_feats_cutoff: int = None,
                 acc_feats_cutoff: int = None,
                 prepend: bool = False,
                 first_target_timestamp: float = None,
                 adjust_treadmill: bool = False,
                 treadmill_speed: float = None,
                 adjust_pelvis_orientation: bool = False,
                 assert_sampling_rate: int = None,
                 model_sampling_rate: int = 100,
                 resample: bool = True,
                 resample_method: str = "linear",
                 resample_unwrap_angles: bool = True,
                 ik_time_delay: float = None,
                 grf_data_path: str = "",
                 sim_grf_data_path: str = None,
                 trial_name: str = None,
                 num_decimals_round_grf: int = 2,
                 output_data_format: str = 'last_frame',
                 data_source: str = None,
                 t_start: float = None,
                 t_end: float = None,
                 demo_lookup: pd.DataFrame = None,
                 filter_method: str = "scipy",
                 ):
        self.model_path = model_path
        self.subject_mass = subject_mass
        self.ik_path = ik_path
        self.activity_type = activity_type
        self.window_size = window_size
        self.device = device
        self.dtype = dtype
        self.stride = stride
        self.ref_frame = ref_frame
        self.use_intermed_supervision = use_intermed_supervision
        self.normalize_inputs = normalize_inputs
        self.normalize_outputs = normalize_outputs
        self.mask_zmp_feats = mask_zmp_feats
        self.adjust_pelvis_orientation = adjust_pelvis_orientation
        self.assert_sampling_rate = assert_sampling_rate
        self.model_sampling_rate = model_sampling_rate
        self.resample = resample
        self.resample_method = resample_method
        self.ik_time_delay = ik_time_delay
        self.sim_grf_data_path = sim_grf_data_path
        self.output_data_format = output_data_format
        self.data_source = data_source
        self.t_start = t_start
        self.t_end = t_end

        print(f"Using the {self.ref_frame} ref frame...")

        # Some param checks and setup
        if self.adjust_pelvis_orientation: assert (self.ref_frame == "world" and not adjust_treadmill)
        coord_to_pelvis_trans_dof_name = {0: "pelvis_tx", 2: "pelvis_tz"} 

        # Init data storage
        self.windows = []
        self.feat_data: Dict[str, ndarray] = {}
    
        # Load opensim model
        osim_model, num_osim_coords, osim_joint_set, osim_joint_names = load_osim_model(self.model_path)
        contact_bodies = SkeletonNames.CONTACT_BODY_NAMES  # should always be the same as AddB dataset

        # # Preliminaries: init state, get mass, compute all joint kinematics, and process force plate data # #
        state_osim = osim_model.initSystem()

        # Get mass from osim model if not already provided
        if self.subject_mass == 0:
            print("Getting mass from OpenSim model...")  # for debugging
            self.subject_mass = osim_model.getTotalMass(state_osim)
            print(f"Subject mass from OpenSim model: {self.subject_mass}")

        # Read in IK data
        ik_results, in_degrees, _ = read_storage_file(self.ik_path)

        # Handle OpenSim state trajectory format (/value columns)
        value_cols = [col for col in ik_results.columns if col.endswith("/value")]
        if value_cols:
            ik_results = ik_results[["time"] + value_cols].rename(
                columns={col: col.split("/")[-2] for col in value_cols}
            )
            if in_degrees is None:
                in_degrees = False  # State trajectories generally use radians

        if in_degrees == None:
            raise ValueError("Could not detect if IK results are in degrees or not.")
        if self.ik_time_delay is not None:
            print(f"Adding time delay of {self.ik_time_delay} sec to IK data...")
            ik_results["time"] = ik_results["time"] + self.ik_time_delay
        original_ik_results_dofs = ik_results.columns.tolist()
        original_ik_results_dofs.remove("time")  # NOTE !!!: DOFs for original model/IK results file
        ik_coords_to_system_order = map_ik_coords_to_osim_system_order(osim_model, num_osim_coords, original_ik_results_dofs)
        time_og = ik_results["time"].to_numpy(dtype=float)
   
        # Convert IK results from deg to radians if needed
        if in_degrees:
            print("Converting from degrees to radians...")
            for col_name in original_ik_results_dofs:
                if col_name not in ["pelvis_tx", "pelvis_ty", "pelvis_tz"]:  # these are not angles
                    ik_results[col_name] = np.radians(ik_results[col_name])
        
        # Resample to model sampling rate if needed, and
        # Gather kinematic data (these arrs will contain all original DoFs in IK results file, not just the AddB ones)
        pos_all = ik_results.drop(columns=["time"]).to_numpy(dtype=float)
        #time = np.round(time_og, 2)
        time = time_og
        
        self.og_sampling_rate = calculate_sampling_rate(time_og)
        if self.assert_sampling_rate is not None: assert self.og_sampling_rate == self.assert_sampling_rate
        print(f"Detected sampling rate = {self.og_sampling_rate} Hz.")
        if resample and self.og_sampling_rate != self.model_sampling_rate:
            print(f"Converting to {self.model_sampling_rate} Hz...")
            print(f"Using {resample_method} resampling method with unwrap angles = {resample_unwrap_angles}...")
            
            # For angle unwrapping / wrapping
            angle_ixs = [original_ik_results_dofs.index(name)
                            for name in original_ik_results_dofs
                            if name not in ["pelvis_tx", "pelvis_ty", "pelvis_tz"]]
            
            time, pos_all = resample_data(time, pos_all, target_fs=self.model_sampling_rate, original_fs=self.og_sampling_rate, method=resample_method, unwrap_angles=resample_unwrap_angles, angle_ixs=angle_ixs, round_time_num_digs=num_decimals_round_grf)
        
        vel_all = finite_difference_derivative(time, pos_all)

        # Get trial length
        trial_length = pos_all.shape[0]
        self.trial_length = trial_length

        # Setup for ZMP calculations
        idSolver = osim.InverseDynamicsSolver(osim_model)
        pelvis_name = next((name for name in osim_joint_names if "pelvis" in name), None)
        pelvis_joint = osim_joint_set.get(pelvis_name)

        # Read in force plate data
        if len(grf_data_path) != 0:
            grf_data, _, _ = read_storage_file(grf_data_path)
            grf_data["time"] = grf_data["time"].round(num_decimals_round_grf)
            grf_data_col_names = get_mot_grf_data_col_names(data_source, model_path, trial_name, grf_data, t_start=self.t_start, t_end=self.t_end, demo_lookup=demo_lookup)
            # Keep only the force plate rows in the desired eval region
            grf_data = crop_df_to_time_region(grf_data, t_start=self.t_start, t_end=self.t_end)
        else: grf_data = None

        # Read in dynamic simulation data if provided
        if sim_grf_data_path is not None:
            sim_grf_data, _, _ = read_storage_file(sim_grf_data_path)
            sim_grf_data_col_names = ["ground_force_r_vx", "ground_force_r_vy", "ground_force_r_vz", "ground_force_l_vx", "ground_force_l_vy", "ground_force_l_vz", 
                                      "ground_force_r_px", "ground_force_r_py", "ground_force_r_pz", "ground_force_l_px", "ground_force_l_py", "ground_force_l_pz",
                                      "ground_torque_r_x", "ground_torque_r_y", "ground_torque_r_z", "ground_torque_l_x", "ground_torque_l_y", "ground_torque_l_z"]  # NOTE: names hard-coded to OpenCap / OpenSimAD outputs
            sim_grf_data["time"] = sim_grf_data["time"].round(num_decimals_round_grf)
            sim_grf_data = crop_df_to_time_region(sim_grf_data, t_start=self.t_start, t_end=self.t_end)

        self.measure_types = []
        if len(grf_data_path) != 0: self.measure_types.append("true")
        if sim_grf_data_path is not None: self.measure_types.append("sim")
        
        # Pre-populate world-frame CoP for later calculations; grab corresponding timestamps to IK, essentially resampling if needed
        if len(self.measure_types) > 0:
            cop_world_all: Dict[str, ndarray] = {measure_type: np.zeros(shape=(trial_length, 3*len(contact_bodies))) for measure_type in self.measure_types}
            for body_ix in range(len(contact_bodies)):
                for t_ix, timestamp in enumerate(time):
                    if grf_data is not None: cop_world_all["true"][t_ix, body_ix*3:body_ix*3+3] = extract_fp_data(grf_data, grf_data_col_names[body_ix*3+6:body_ix*3+9], timestamp)
                    if sim_grf_data_path is not None:
                        cop_world_all["sim"][t_ix, body_ix*3:body_ix*3+3] = extract_fp_data(sim_grf_data, sim_grf_data_col_names[body_ix*3+6:body_ix*3+9], timestamp)

        # Detect if a treadmill trial based on activity classification labels.
        # If yes, adjust pelvis and CoP ant-post translation from estimated treadmill speed throughout trial.
        if "treadmill" in self.activity_type and adjust_treadmill:  # need to adjust pelvis ant-post translation from estimated treadmill speed throughout trial
            
            if treadmill_speed is not None or grf_data is not None:
                print(f"Detected treadmill trial from activity label {self.activity_type}. Adjusting positions based on treadmill speed...")

                grf_y_data = grf_data[["time", grf_data_col_names[1], grf_data_col_names[4]]] if treadmill_speed is None else None
                heel_r_pos, heel_l_pos, grf_r_y, grf_l_y = get_heel_pos_and_grf_y_arrs_osim(trial_length, state_osim, osim_model, time, pos_all, vel_all, ik_coords_to_system_order, grf_y_data, self.subject_mass, self.model_sampling_rate, filter_method=filter_method)
                treadmill_moving_dir_coord = calc_treadmill_moving_direction(heel_r_pos, heel_l_pos, None, None)
                assert treadmill_moving_dir_coord != 1, f"Detected vertical moving direction for this trial!"
                
                if treadmill_speed is not None:
                    treadmill_speeds = np.full(trial_length, -treadmill_speed)
                else:
                    treadmill_speeds = calc_treadmill_trial_speeds(heel_r_pos[:, treadmill_moving_dir_coord], heel_l_pos[:, treadmill_moving_dir_coord], 
                                                                    grf_r_y, grf_l_y, grf_thresh = 0.4, sampling_rate = self.model_sampling_rate, calc_method = "med")

                # Adjust pelvis ant-post translation, using correct moving direction coordinate
                pelvis_ap_transl_index = original_ik_results_dofs.index(coord_to_pelvis_trans_dof_name[treadmill_moving_dir_coord])
                pelvis_ap_transl_og = pos_all[:, pelvis_ap_transl_index]
                pelvis_ap_transl_upd = adjust_positions(pelvis_ap_transl_og, treadmill_speeds, self.model_sampling_rate)
                self.feat_data["treadmill_displacement"] = np.zeros((trial_length, 3))  # NEW
                self.feat_data["treadmill_displacement"][:, treadmill_moving_dir_coord] = pelvis_ap_transl_upd - pelvis_ap_transl_og  # NEW
                pos_all[:, pelvis_ap_transl_index] = pelvis_ap_transl_upd
                
                # Adjust CoP ant-post translation, using correct moving direction coordinate
                for measure_type in self.measure_types:
                    for i in range(len(contact_bodies)):
                        #flight_mask = np.isclose(cop_world_all[:, (i*3 + treadmill_moving_dir_coord)], 0.0, atol=1e-3)  # for only during stance phases; but omit flight mask for now
                        flight_mask = None
                        cop_world_all[measure_type][:, (i*3 + treadmill_moving_dir_coord)] = adjust_positions(cop_world_all[measure_type][:, (i*3 + treadmill_moving_dir_coord)], treadmill_speeds, self.model_sampling_rate, flight_mask)  # detected ant-post coord of each contact body
                
            else:
                raise ValueError("Cannot adjust treadmill speed without GRF data or a provided treadmill speed.")
            
        if adjust_pelvis_orientation:
            print(f"Adjusting pelvis orientation...")
            pos_all, pelvis_orientation_rot_mat = align_moving_direction(pos_all, original_ik_results_dofs)
        
        # Compute (or re-compute) rest of joint kinematics based on (adjusted) pos
        vel_all = finite_difference_derivative(time, pos_all)
        if vel_feats_cutoff is not None:
            b, a = butterworth_lowpass_numpy(fs = self.model_sampling_rate, fc = vel_feats_cutoff, order = 4)
            for dof in range(vel_all.shape[-1]):
                vel_all[:, dof] = filtfilt_numpy(vel_all[:, dof], b, a)
        acc_all = finite_difference_derivative(time, vel_all)
      
        # Store kinematics in addb DoF order
        pos, vel, acc = map_dof_osim_to_addb(pos_all, vel_all, acc_all, trial_name, trial_length, original_ik_results_dofs)
        
        # Init storage for other features
        joint_centers = np.zeros((trial_length, len(SkeletonNames.JOINT_NAMES) * 3))
        root_linear_vel  = np.zeros(shape=(trial_length, 3))
        root_angular_vel = np.zeros(shape=(trial_length, 3))
        com_pos_kin = np.zeros(shape=(trial_length, 3))
        wbam = np.zeros(shape=(trial_length, 3))
        heel_pos = np.zeros(shape=(trial_length, 6))
        heel_vel = np.zeros(shape=(trial_length, 6))
        toes_pos = np.zeros(shape=(trial_length, 6))
        toes_vel = np.zeros(shape=(trial_length, 6))
        F_zmp = np.zeros(shape=(trial_length, 3))
        M_zmp = np.zeros(shape=(trial_length, 3))
        r_zmp = np.zeros(shape=(trial_length, 3))
        # Storage for velocity features to then calc acc features
        root_linear_vel_world = np.zeros(shape=(trial_length, 3))  # acc calculated by finite diff after loop
        root_angular_vel_world = np.zeros(shape=(trial_length, 3))
        com_vel_kin_world = np.zeros(shape=(trial_length, 3))
        # Store rotation matrices to transform predictions back to world frame (if needed)
        p_R_g_all = np.zeros(shape=(trial_length, 3, 3))
        contact_body_T_g_all: Dict[str, ndarray] = {contact_body: np.zeros(shape=(trial_length, 4, 4)) for contact_body in contact_bodies}
        # For debugging:
        state_qs = np.zeros(shape=(trial_length, num_osim_coords))
        state_us = np.zeros(shape=(trial_length, num_osim_coords))

        # Init storage for force labels
        ground_contact_forces: Dict[str, ndarray] = {measure_type: np.zeros(shape=(trial_length, 3*len(contact_bodies))) for measure_type in self.measure_types}
        ground_contact_cops: Dict[str, ndarray] = {measure_type: np.zeros(shape=(trial_length, 3*len(contact_bodies))) for measure_type in self.measure_types}
        ground_contact_torques: Dict[str, ndarray] = {measure_type: np.zeros(shape=(trial_length, 3*len(contact_bodies))) for measure_type in self.measure_types}
        
        # # Loop through frames, update state, and compute all input features # #
        for frame in range(trial_length):
            curr_timestamp = time[frame]

            # Update state:
            update_osim_state(state_osim, osim_model, curr_timestamp, pos_all[frame, :], vel_all[frame, :], ik_coords_to_system_order)
            # (store Qs and Us for debugging)
            state_qs[frame, :] = state_osim.getQ().to_numpy()
            state_us[frame, :] = state_osim.getU().to_numpy()

            # Get world to pelvis transformation and rotation matrices:
            p_T_g, p_R_g = get_ground_to_body_transforms("pelvis", osim_model, state_osim)
            p_R_g_all[frame, ...] = p_R_g
            # Get world to contact body transformation matrices:
            for body_name in contact_bodies:
                contact_body_T_g, _ = get_ground_to_body_transforms(body_name, osim_model, state_osim)
                contact_body_T_g_all[body_name][frame, ...] = contact_body_T_g

            # Calc features for this frame and update feature storage:
            calc_joint_center_trajectories(joint_centers, frame, ADDB_DATASET_GENERIC_JOINT_NAMES, osim_joint_names, osim_joint_set, state_osim, self.ref_frame, p_T_g)
            calc_root_velocities(root_angular_vel, root_linear_vel, root_angular_vel_world, root_linear_vel_world, frame, osim_model, state_osim, self.ref_frame, p_R_g)
            calc_wbam(wbam, frame, osim_model, state_osim, self.ref_frame, p_R_g)
            calc_com_kin(com_pos_kin, com_vel_kin_world, frame, osim_model, state_osim, self.ref_frame, p_R_g, p_T_g)
            calc_feet_kinematics(heel_pos, toes_pos, heel_vel, toes_vel, frame, osim_model, state_osim, self.ref_frame, p_R_g, p_T_g)
            calc_zmp_feats(F_zmp, r_zmp, M_zmp, frame, osim_model, state_osim, num_osim_coords, acc_all[frame, :], ik_coords_to_system_order, pelvis_joint, idSolver, self.ref_frame, p_R_g, p_T_g)

            # Store corresponding force label data
            for measure_type in ground_contact_forces.keys():
                if measure_type == "true": data, data_col_names = grf_data, grf_data_col_names
                elif measure_type == "sim": data, data_col_names = sim_grf_data, sim_grf_data_col_names
                for i in range(len(contact_bodies)):
                    ground_contact_forces[measure_type][frame, i*3:i*3+3] = extract_fp_data(data, data_col_names[i*3:i*3+3], curr_timestamp)
                    ground_contact_torques[measure_type][frame, i*3:i*3+3] = extract_fp_data(data, data_col_names[i*3+12:i*3+15], curr_timestamp)
                    ground_contact_cops[measure_type][frame, i*3:i*3+3] = cop_world_all[measure_type][frame, i*3:i*3+3]
                    # # Mask CoP for flight (for pred comparisons during plotting and error calcs).
                    # if np.linalg.norm(ground_contact_forces[measure_type][frame, i*3:i*3+3]) > 0:
                    #     ground_contact_cops[measure_type][frame, i*3:i*3+3] = cop_world_all[measure_type][frame, i*3:i*3+3]
                    # else:
                    #     #print(f"frame {frame} or {trial_length}, {trial_name}")
                    #     #print(f"grf norm val: {np.linalg.norm(ground_contact_forces[measure_type][frame, i*3:i*3+3])}")
                    #     ground_contact_cops[measure_type][frame, i*3:i*3+3] = np.nan

        # Use finite differencing to calc acc input feats over all vel trajectories
        if vel_feats_cutoff is not None:
            filter_vel_feats_for_acc(root_angular_vel_world, root_linear_vel_world, com_vel_kin_world, self.model_sampling_rate, self.activity_type.split('_')[0], vel_feats_cutoff, method=filter_method) 
        root_angular_acc, root_linear_acc, com_acc_kin, _ = calc_acc_feats(root_angular_vel_world, root_linear_vel_world, com_vel_kin_world, None, time, self.ref_frame, p_R_g_all)

        # Low-pass filter acc and ZMP feats
        filter_acc_feats(acc, root_linear_acc, root_angular_acc, com_acc_kin, F_zmp, r_zmp, M_zmp, None, self.model_sampling_rate, self.activity_type.split('_')[0], acc_feats_cutoff, method=filter_method)  # use base activity type

        if self.mask_zmp_feats:
            zmp_mask = np.linalg.norm(F_zmp, axis=-1) < 10.0  # in Newtons
            F_zmp[zmp_mask, :] = 0.0
            r_zmp[zmp_mask, :] = 0.0
            M_zmp[zmp_mask, :] = 0.0
        

        # Store feats data
        # Input feats:
        self.feat_data[InputDataKeys.POS] = pos
        self.feat_data[InputDataKeys.VEL] = vel
        self.feat_data[InputDataKeys.ACC] = acc
        self.feat_data[InputDataKeys.JOINT_CENTERS] = joint_centers
        self.feat_data[InputDataKeys.ROOT_LINEAR_VEL] = root_linear_vel
        self.feat_data[InputDataKeys.ROOT_LINEAR_ACC] = root_linear_acc
        self.feat_data[InputDataKeys.ROOT_ANGULAR_VEL] = root_angular_vel
        self.feat_data[InputDataKeys.ROOT_ANGULAR_ACC] = root_angular_acc
        self.feat_data[InputDataKeys.COM_ACC_KIN] = com_acc_kin
        self.feat_data['com_vel_world'] = com_vel_kin_world
        self.feat_data[InputDataKeys.COM_POS_KIN] = com_pos_kin
        self.feat_data[InputDataKeys.WHOLE_BODY_ANGULAR_MOMENTUM] = wbam
        self.feat_data[InputDataKeys.HEEL_POS] = heel_pos
        self.feat_data[InputDataKeys.HEEL_VEL] = heel_vel
        self.feat_data[InputDataKeys.TOES_POS] = toes_pos
        self.feat_data[InputDataKeys.TOES_VEL] = toes_vel
        self.feat_data[InputDataKeys.R_ZMP] = r_zmp
        self.feat_data[InputDataKeys.F_ZMP] = F_zmp
        self.feat_data[InputDataKeys.M_ZMP] = M_zmp
        # Transformation matrices and other:
        self.feat_data['p_R_g_all'] = p_R_g_all
        for body_name in contact_bodies:
            self.feat_data[f'{body_name}_T_g_all'] = contact_body_T_g_all[body_name]
        self.feat_data['state_qs'] = state_qs
        self.feat_data['state_us'] = state_us
        if adjust_pelvis_orientation: self.feat_data['pelvis_orientation_rot_mat'] = pelvis_orientation_rot_mat
        # Force labels:
        for measure_type in ground_contact_forces.keys():
            self.feat_data[f"grf_{measure_type}"] = ground_contact_forces[measure_type]
            self.feat_data[f"cop_{measure_type}"] = ground_contact_cops[measure_type]
            self.feat_data[f"torque_{measure_type}"] = ground_contact_torques[measure_type]

        if prepend:  # check and perform prepend trial with first frame data for as many frames as needed to allow for predictions on the first target timestamp (if output_data_format == "last_frame")
            assert self.output_data_format == "last_frame"
            if first_target_timestamp is None:  # target timestamp is beginning of actual data
                first_target_timestamp = time[0]
            assert first_target_timestamp >= time[0], f"First target timestamp ({first_target_timestamp}) must be after the start of the actual data ({time[0]})"

            eps = 1e-9
            if first_target_timestamp < time[0] + ((self.window_size-1) / self.model_sampling_rate) - eps:  # only perform prepend if needed, with tiny eps buffer for checking
                
                # Compute how much need to prepend
                dt = 1.0 / self.model_sampling_rate
                num_frames_valid = int(np.rint((first_target_timestamp - time[0]) * self.model_sampling_rate))
                prepend_len = max((self.window_size-num_frames_valid) - 1, 0)

                print(f"PREPENDING DATA:")
                print(f"\t first target timestamp = {first_target_timestamp}")
                print(f"\t data start = {time[0]}")
                print(f"\t number of frames prepending = {prepend_len}")
                
                # Update trial length
                self.trial_length += prepend_len
                
                # Update time array
                prepend_times = time[0] + np.arange(-prepend_len, 0) * dt
                time = np.concatenate([prepend_times, time])
                
                # Add 'freeze frame' frames to input data structures
                for feat, data in self.feat_data.items():
                    if feat == 'pelvis_orientation_rot_mat': continue
                    first_frame_data = data[0:1]
                    padding = np.repeat(first_frame_data, prepend_len, axis=0)
                    self.feat_data[feat] = np.concatenate([padding, data], axis=0)

        # Gather window start indices
        self.time = time
        for window_start in range(0, max(self.trial_length - self.window_size + 1, 0)):
            target_ix = window_start + self.window_size - 1
            target_time = time[target_ix]
            if self.t_start is not None and target_time < self.t_start:
                continue
            if self.t_end is not None and target_time > self.t_end:
                continue
            self.windows.append((window_start, target_time))  

    
    def __len__(self):
        return len(self.windows)
    

    def __getitem__(self, index: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], float]:

        # Get start index for this window
        window_start, timestamp = self.windows[index]

        # Construct input dict
        input_dict: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            input_dict[InputDataKeys.POS] = tensorfy_data(self.feat_data[InputDataKeys.POS], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.VEL] = tensorfy_data(self.feat_data[InputDataKeys.VEL], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.ACC] = tensorfy_data(self.feat_data[InputDataKeys.ACC], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.JOINT_CENTERS] = tensorfy_data(self.feat_data[InputDataKeys.JOINT_CENTERS], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.ROOT_LINEAR_VEL] = tensorfy_data(self.feat_data[InputDataKeys.ROOT_LINEAR_VEL], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.ROOT_LINEAR_ACC] = tensorfy_data(self.feat_data[InputDataKeys.ROOT_LINEAR_ACC], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.ROOT_ANGULAR_VEL] = tensorfy_data(self.feat_data[InputDataKeys.ROOT_ANGULAR_VEL], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.ROOT_ANGULAR_ACC] = tensorfy_data(self.feat_data[InputDataKeys.ROOT_ANGULAR_ACC], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.COM_ACC_KIN] = tensorfy_data(self.feat_data[InputDataKeys.COM_ACC_KIN], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict['com_vel_world'] = tensorfy_data(self.feat_data['com_vel_world'], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.COM_POS_KIN] = tensorfy_data(self.feat_data[InputDataKeys.COM_POS_KIN], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.WHOLE_BODY_ANGULAR_MOMENTUM] = tensorfy_data(self.feat_data[InputDataKeys.WHOLE_BODY_ANGULAR_MOMENTUM], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.HEEL_POS] = tensorfy_data(self.feat_data[InputDataKeys.HEEL_POS], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.HEEL_VEL] = tensorfy_data(self.feat_data[InputDataKeys.HEEL_VEL], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.TOES_POS] = tensorfy_data(self.feat_data[InputDataKeys.TOES_POS], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.TOES_VEL] = tensorfy_data(self.feat_data[InputDataKeys.TOES_VEL], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.R_ZMP] = tensorfy_data(self.feat_data[InputDataKeys.R_ZMP], window_start, self.window_size, self.trial_length, self.dtype, start_index=None)

            # These are normalized by mass
            input_dict[InputDataKeys.F_ZMP] = tensorfy_data(self.feat_data[InputDataKeys.F_ZMP] / self.subject_mass, window_start, self.window_size, self.trial_length, self.dtype, start_index=None)
            input_dict[InputDataKeys.M_ZMP] = tensorfy_data(self.feat_data[InputDataKeys.M_ZMP] / self.subject_mass, window_start, self.window_size, self.trial_length, self.dtype, start_index=None)

        # Construct force labels
        label_dict: Dict[str, ndarray] = {}
        start_ix = window_start + (0 if self.output_data_format == "all_frames" else self.window_size - 1)
        end_ix = window_start + self.window_size
        for measure_type in self.measure_types:
            label_dict[f"grf_{measure_type}"] = self.feat_data[f"grf_{measure_type}"][start_ix:end_ix, ...]
            label_dict[f"cop_{measure_type}"] = self.feat_data[f"cop_{measure_type}"][start_ix:end_ix, ...]
            label_dict[f"torque_{measure_type}"] = self.feat_data[f"torque_{measure_type}"][start_ix:end_ix, ...]

        return input_dict, label_dict, timestamp
