# Precompute all the data needed for training, rather than computing within dataloader, for faster data loading during training. 
import nimblephysics as nimble
import argparse
import opensim as osim
import numpy as np
import os
import shutil
from pathlib import Path
import h5py
from typing import List
from datetime import datetime

from cli.abstract_command import AbstractCommand
from misc_utils.helpers import load_class_dict
from data.AddBiomechanicsDatasetSkeletonNames import SkeletonNames
from data.helpers import *

NUM_ADDB_DOFS = 23

class PrecomputeFeaturesCommand(AbstractCommand):
    def __init__(self):
        super().__init__()
    
    def register_subcommand(self, subparsers: argparse._SubParsersAction):
        subparser = subparsers.add_parser('precompute-features', help='Precompute features and produce h5 files of data')
        subparser.add_argument(
            '--datadir',
            type=str,
            help='Path to folder of .b3d or .mot files')
        subparser.add_argument(
            '--geodir',
            type=str,
            default=None,
            help='Path to geometry folder. Only relevant if --data-source is b3d.')
        subparser.add_argument(
            '--data-source',
            type=str,
            choices=['b3d', 'mot'],
            default='b3d',
            help='Precomputing features from .b3d or .mot (osim). ' \
            'If .mot, need .mots for both IK and GRF data, with filenames "_ik.mot" and "_grf.mot.", and separate folders for each participant. The IK and GRF data can have different start/end times and sampling rates; the script will find the common time range, and also resample to the rate specified by --sampling-rate.' \
            'Also need to provide a CSV spreadsheet in the top level of the datadir that contains the masses and heights of all participants, with cols "subj_id", "mass (kg)", "height (m)". Can have additional relevant info as well (e.g., dominant limb). Can also manually specify the CSV dir below.' \
            'Will also look for a [trialname]_grf_labels.json for manual review labels, per OpenSimDataReviewer format; ensure the timestamps align with the input IK and GRF .mot data.' \
            'If provided, will integrate in the manual reviews, otherwise assumes that there are no missing GRFs.')
        subparser.add_argument("--demo-csv-dir", default=None,
                               help="For MOT: Direct path to demographics CSV.")
        subparser.add_argument('--mot-model-name', default=None,
                               help='For nested MOT layout: model filename under OpenSimData/Models (e.g. bilevel_scaled.osim).')
        subparser.add_argument('--default-activity', default=None,
                               help='For MOT: label all discovered trials with this activity instead of reading a subject .npy.')
        subparser.add_argument('--output-dir', default=None,
                               help='For MOT: write <subject>.osim/.npy/.h5 and ID files under this directory/<subject>/.')
        subparser.add_argument(
            '--grf-data-source',
            type=str,
            default=None,
            help='Source for force plate data, determines column naming. Only relevant if --data-source is mot.')
        subparser.add_argument(
            '--ref-frame',
            type=str,
            choices=['root', 'world'],
            default='world',
            help='Whether to compute features in the root (pelvis) or world reference frame.')
        subparser.add_argument(
            '--root-history-len',
            help='The number of frames to use when recomputing the root position and rotation history, in the root '
                    'frame.',
            type=int,
            default=5)
        subparser.add_argument(
            '--root-history-stride',
            help='The stride to use when recomputing the root position and rotation history, in the root '
                    'frame.',
            type=int,
            default=1)
        subparser.add_argument(
            '--regen-osim-file',
            help='Whether to regenerate the .osim file for each subject or not. Only relevant if --data-source is b3d.',
            action='store_true')
        subparser.add_argument(
            '--sampling-rate',
            help='Sampling rate of data in Hz. Default is 100 Hz. All data should be at the same sampling rate.',
            type=int,
            default=100)
        subparser.add_argument(
            '--adjust-treadmill',
            help='Whether to adjust pelvis ant-post translation for treadmill data.',
            action='store_true')
        subparser.add_argument(
            '--adjust-pelvis-orientation',
            help='Whether to adjust the median pelvis orientation of a trial to zero, such that all moving directions are aligned (based on Tan et al., 2025 method).',
            action='store_true')
        subparser.add_argument(
            '--save-transformation-matrices',
            help='Whether to save world-root frame and CoP body frame transformation matrices or not.',
            action='store_true')
        subparser.add_argument(
            '--id-method',
            help='OpenSim or nimblephysics for calculating inverse dynamics.',
            type=str, choices=['opensim', 'nimble'], default='opensim')
        subparser.add_argument(
            '--debugging-mode',
            help='If added, will make plots and print statements to help with debugging.',
            action='store_true')
        subparser.add_argument(
            "--grf-thresh",
            type=float, default=5.0, 
            help="Will zero out force plate values for time frames with associated vertical GRF below this threshold (in N). Relevant if --data-source is mot.")
        subparser.add_argument(
            "--filter-method",
            type=str, choices=["scipy", "numpy"], default="numpy",
            help="Filtering method to use. NOTE: using 'numpy' will recreate results using numpy implementation, where the internal filter state was initialized to zero instead of using the endpoints of the given trial."
        )

        subparser.add_argument(
                    '--skip-trial-substring',
                    type=str,
                    default=None,
                    help='Skip trials whose names contain this substring (case-insensitive).')
        subparser.add_argument(
            '--specific-subjs', nargs='+', type=str, default=[],
            help="Only process these specific participant IDs. If empty, process all.")
        subparser.add_argument(
            '--update-missing-grf-only',
            help='For existing .h5, only update missing GRF labels. If not using this flag, all .h5 will recompute. Relevant for --data-source mot.',
            action='store_true'
        )
        
    
    def run(self, args: argparse.Namespace):
        if 'command' in args and args.command != 'precompute-features':
            return False
        
        datadir: str = args.datadir
        geodir: str = args.geodir
        data_source: str = args.data_source
        grf_data_source: str = args.grf_data_source
        ref_frame: str = args.ref_frame
        regen_osim_file: bool = args.regen_osim_file
        sampling_rate: int = args.sampling_rate
        adjust_treadmill: bool = args.adjust_treadmill
        adjust_pelvis_orientation: bool = args.adjust_pelvis_orientation
        save_transformation_matrices: bool = args.save_transformation_matrices
        id_method: str = args.id_method
        debugging_mode: bool = args.debugging_mode
        grf_thresh: float = args.grf_thresh
        filter_method: str = args.filter_method

        # Error logging
        err_log_dir = "processing_logs/precompute_data/"
        os.makedirs(err_log_dir, exist_ok=True)
        error_log = open(f"processing_logs/precompute_data/error_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt", "w")

        # Some param checks and setup
        if adjust_pelvis_orientation: assert (ref_frame == "world" and not adjust_treadmill)
        contact_bodies_names = SkeletonNames.CONTACT_BODY_NAMES
        num_contact_bodies = len(contact_bodies_names)
        coord_to_pelvis_trans_dof_name = {0: "pelvis_tx", 2: "pelvis_tz"}
        if data_source == "mot": assert id_method == "opensim"

        # Discover subject files. Flat MOTs use <subject>.osim; nested MOTs use
        # --mot-model-name in OpenSimData/Models/.
        datapaths: List[str] = []
        assert os.path.exists(datadir), f"Data dir path not found: {datadir}"
        file_ending = ".b3d" if data_source == "b3d" else ".osim"
        output_root = os.path.abspath(args.output_dir) if data_source == "mot" and args.output_dir else None
        if output_root and os.path.commonpath([os.path.abspath(datadir), output_root]) == output_root:
            raise ValueError("--output-dir must not be equal to or contain --datadir")
        for root, _, files in os.walk(datadir):
            if output_root and os.path.commonpath([os.path.abspath(root), output_root]) == output_root:
                continue  # Avoid re-discovering generated models when output is within datadir.
            for file in files:
                if not file.endswith(file_ending) or file.startswith('.'):
                    continue
                if data_source == "mot":
                    folder = Path(root)
                    nested = (folder.name == "Models" and folder.parent.name == "OpenSimData")
                    if nested:
                        if not args.mot_model_name or file != args.mot_model_name:
                            continue
                    elif file != f"{folder.name}.osim":
                        continue
                datapaths.append(os.path.join(root, file))
        datapaths.sort()
        
        if data_source == "mot":  # load subject mass/height demographic info CSV
            demo_lookup_dir = args.demo_csv_dir if args.demo_csv_dir is not None else datadir
            demo_lookup = load_demo_lookup(demo_lookup_dir)

        # Iterate through datadir and find subject .b3d files
        for datapath_ix, datapath in enumerate(datapaths):
            if not any(id in datapath for id in args.specific_subjs) and len(args.specific_subjs) != 0:
                print(f"Skipping {datapath}...")
                continue
            print(f"PRECOMPUTING FEATURES for: {datapath} ({datapath_ix+1} / {len(datapaths)})...")
            
            # Resolve original subject directory and input locations.
            model_dir = Path(datapath).parent
            nested_mot = (data_source == "mot" and model_dir.name == "Models"
                          and model_dir.parent.name == "OpenSimData")
            if nested_mot:
                subject_ids = set(demo_lookup["subj_id"].astype(str))
                subject_path = next((p for p in model_dir.parents if p.name in subject_ids), None)
                if subject_path is None:
                    raise ValueError(f"Could not find subject folder matching demographics for {datapath}")
                subject_dir = str(subject_path)
            else:
                subject_dir = str(model_dir)
            subject_name = Path(subject_dir).name if nested_mot else Path(datapath).stem
            ik_dir = str(model_dir.parent / "IK") if nested_mot else subject_dir
            grf_dir = str(model_dir.parent / "ID") if nested_mot else subject_dir
            ik_suffix = "_kinematics.mot" if nested_mot else "_ik.mot"
            if nested_mot and not args.output_dir:
                raise ValueError("Nested MOT layout requires --output-dir to avoid writing to the shared source dataset")
            outdir = (os.path.join(args.output_dir, subject_name)
                      if data_source == "mot" and args.output_dir else subject_dir)
            outpath = os.path.join(outdir, f"{subject_name}.h5")

            # Shared by fresh processing and missing-GRF updates of existing H5 files.
            def load_mot_trial(trial_name, activity):
                return load_precompute_data_mot(
                    subject_dir=subject_dir,
                    ik_path=os.path.join(ik_dir, f"{trial_name}{ik_suffix}"),
                    grf_path=os.path.join(grf_dir, f"{trial_name}_grf.mot"),
                    osim_path=datapath, osim_model=osim_model,
                    state_osim=state_osim, num_osim_coords=num_osim_coords,
                    trial_name=trial_name, full_activity_classification=activity,
                    num_contact_bodies=num_contact_bodies, mass=mass,
                    sampling_rate=sampling_rate, subject_name=subject_name,
                    adjust_treadmill=adjust_treadmill,
                    adjust_pelvis_orientation=adjust_pelvis_orientation,
                    coord_to_pelvis_trans_dof_name=coord_to_pelvis_trans_dof_name,
                    grf_data_source=grf_data_source,
                    resample=True, resample_unwrap_angles=False,
                    debugging_mode=debugging_mode, demo_lookup=demo_lookup,
                    filter_method=filter_method)

            def build_missing_grf(trial_name, trial_length, trial_index=None, time_arr=None):
                if data_source == "b3d":
                    return np.array([
                        r != nimble.biomechanics.MissingGRFReason.notMissingGRF
                        for r in subject.getMissingGRF(trial_index)], dtype=np.uint8)
                missing_grf = np.zeros(trial_length, dtype=np.uint8)
                labels_path = os.path.join(grf_dir, f"{trial_name}_grf_labels.json")
                if os.path.exists(labels_path):
                    if time_arr is None:
                        raise ValueError(f"Missing timestamps for GRF labels: {trial_name}")
                    use_osdr_manual_review(labels_path, time_arr, missing_grf)
                return missing_grf

            # An existing H5 needs only its missing_grf labels checked/updated.
            if args.update_missing_grf_only and os.path.exists(outpath):
                try:
                    with h5py.File(outpath, 'r+') as h5_file:
                        if data_source == "b3d":
                            subject = nimble.biomechanics.SubjectOnDisk(datapath)
                            trial_indices = {subject.getTrialName(i): i for i in range(subject.getNumTrials())}
                        elif any(os.path.exists(os.path.join(grf_dir, f"{name}_grf_labels.json")) for name in h5_file):
                            demo_rows = demo_lookup.loc[demo_lookup['subj_id'].astype(str) == subject_name]
                            if len(demo_rows) != 1:
                                raise ValueError(f"Expected one demographics row for {subject_name}")
                            mass = float(demo_rows.iloc[0]['mass (kg)'])
                            osim_model, num_osim_coords, _, _ = load_osim_model(datapath)
                            state_osim = osim_model.initSystem()
                            class_dict = (None if args.default_activity else
                                          load_class_dict(os.path.join(subject_dir, f"{subject_name}.npy")))
                        for trial_name, trial_group in h5_file.items():
                            if data_source == "b3d" and trial_name not in trial_indices:
                                continue
                            if data_source == "mot" and args.skip_trial_substring and args.skip_trial_substring.lower() in trial_name.lower():
                                continue
                            try:
                                trial_length = trial_group['pos'].shape[0]
                                time_arr = None
                                if data_source == "mot":
                                    labels_path = os.path.join(grf_dir, f"{trial_name}_grf_labels.json")
                                    if os.path.exists(labels_path):
                                        # Recover the same timestamps as when the H5 was generated.
                                        activity = args.default_activity if args.default_activity else class_dict[trial_name]
                                        time_arr = load_mot_trial(trial_name, activity)["time_arr"]
                                        if len(time_arr) != trial_length:
                                            raise ValueError('Existing H5 length differs from resampled MOT')
                                missing_grf = build_missing_grf(
                                    trial_name, trial_length,
                                    trial_index=trial_indices[trial_name] if data_source == "b3d" else None,
                                    time_arr=time_arr)

                                if len(missing_grf) != trial_length:
                                    raise ValueError('Existing H5 length differs from source missing_grf')
                                if 'missing_grf' not in trial_group:
                                    trial_group.create_dataset('missing_grf', data=missing_grf, chunks=True, compression='gzip')
                                    print(f"Created missing_grf: {subject_name} {trial_name}")
                                elif not np.array_equal(trial_group['missing_grf'][:], missing_grf):
                                    if trial_group['missing_grf'].shape != missing_grf.shape:
                                        del trial_group['missing_grf']
                                        trial_group.create_dataset('missing_grf', data=missing_grf, chunks=True, compression='gzip')
                                    else:
                                        trial_group['missing_grf'][:] = missing_grf
                                    print(f"Updated missing_grf: {subject_name} {trial_name}")
                            except Exception as e:
                                error_log.write(f"Failed to update missing_grf in {outpath} {trial_name}: {e}\n")
                                error_log.flush()
                except Exception as e:
                    error_log.write(f"Failed to check existing HDF5 file {outpath}: {e}\n")
                    error_log.flush()
                continue

            if data_source == "b3d":
                subject = nimble.biomechanics.SubjectOnDisk(datapath)
                mass = subject.getMassKg()
                height = subject.getHeightM()
                contact_indices: List[int] = [subject.getGroundForceBodies().index(body) if body in subject.getGroundForceBodies() else -1 for body in contact_bodies_names]
                num_trials = subject.getNumTrials()

                # Get Nimble msk model
                skeleton_input_pass = subject.readSkel(0, geodir)
                
            elif data_source == "mot":
                demo_rows = demo_lookup.loc[demo_lookup["subj_id"].astype(str) == subject_name,
                    ["mass (kg)", "height (m)"]]
                if demo_rows.empty:
                    msg = f"Skipping {subject_name}: missing demographics row in demo lookup CSV.\n"
                    error_log.write(msg)
                    error_log.flush()
                    print(msg)
                    continue
                if len(demo_rows) > 1:
                    msg = f"Skipping {subject_name}: multiple demographics rows found in demo lookup CSV.\n"
                    error_log.write(msg)
                    error_log.flush()
                    print(msg)
                    continue
                mass, height = demo_rows.iloc[0][["mass (kg)", "height (m)"]].astype(float)           
                
                trial_names = sorted(f[:-len(ik_suffix)] for f in os.listdir(ik_dir) if f.endswith(ik_suffix) and not f.startswith("."))
                if args.skip_trial_substring:
                    trial_names = [name for name in trial_names if args.skip_trial_substring.lower() not in name.lower()]
                contact_indices = [0, 1]
                num_trials = len(trial_names)
                os.makedirs(outdir, exist_ok=True)
                # Copy and rename the model for training, while using the source model
                # for precomputation (preserves its relative geometry references).
                if args.output_dir:
                    dst_model = os.path.join(outdir, f"{subject_name}.osim")
                    if os.path.abspath(datapath) != os.path.abspath(dst_model):
                        shutil.copy2(datapath, dst_model)

            # Get OpenSim msk model
            osim_path = datapath if data_source == "mot" else os.path.join(subject_dir, subject_name + ".osim")
            if regen_osim_file and data_source == "b3d":
                write_osim_model(subject, pass_number=0, osim_out_path=osim_path)
            osim_model, num_osim_coords, osim_joint_set, osim_joint_names = load_osim_model(osim_path)
            # Init osim state
            state_osim = osim_model.initSystem()
            if data_source == "b3d":  # mot option implemented later
                ik_coords_to_system_order = map_ik_coords_to_osim_system_order(osim_model, num_osim_coords, SkeletonNames.DOF_NAMES)    
            
            # Set up for ZMP calculations
            idSolver = osim.InverseDynamicsSolver(osim_model)
            pelvis_name = next((name for name in osim_joint_names if "pelvis" in name), None)
            pelvis_joint = osim_joint_set.get(pelvis_name)

            # Generate a uniform activity label, or copy/read the existing .npy.
            npy_src = os.path.join(subject_dir, f"{subject_name}.npy")
            npy_dst = os.path.join(outdir, f"{subject_name}.npy")
            if data_source == "mot" and args.default_activity:
                class_dict = {trial: args.default_activity for trial in trial_names}
                np.save(npy_dst, class_dict)
            else:
                class_dict = load_class_dict(npy_src)
                if data_source == "mot" and args.output_dir and os.path.abspath(npy_src) != os.path.abspath(npy_dst):
                    shutil.copy2(npy_src, npy_dst)

            # Create an HDF5 file for storing this subject's data features
            try:  # subject-level try/except
                with h5py.File(outpath, 'w') as h5_file:

                    # Store subject mass and height
                    h5_file.attrs['mass'] = mass
                    h5_file.attrs['height'] = height
                    
                    # Iterate through trials and calc all features
                    for trial_index in range(num_trials):
                        
                        try:  # trial-level try/except
                            if data_source == "b3d":
                                trial_name = subject.getTrialName(trial_index)
                                trial_length = subject.getTrialLength(trial_index)
                            elif data_source == "mot":
                                trial_name = trial_names[trial_index]
                                # trial_length computed after potential resampling for mot branch
                            full_activity_classification = class_dict[trial_name]
                            activity_classification_coarse = full_activity_classification.split('_')[0]
                            if full_activity_classification == "bad_trial":
                                error_log.write(f"Skipping {outpath} {trial_name} because 'bad' trial, activity label = {full_activity_classification}\n")
                                error_log.flush()
                                continue
                            
                            if data_source == "b3d":
                                trial_data = load_precompute_data_b3d(subject=subject,
                                                                    trial_index=trial_index,
                                                                    trial_name=trial_name,
                                                                    trial_length=trial_length,
                                                                    full_activity_classification=full_activity_classification,
                                                                    contact_indices=contact_indices,
                                                                    num_contact_bodies=num_contact_bodies,
                                                                    skeleton_input_pass=skeleton_input_pass,
                                                                    mass=mass,
                                                                    sampling_rate=sampling_rate,
                                                                    subject_name=subject_name,
                                                                    datapath=datapath,
                                                                    adjust_treadmill=adjust_treadmill,
                                                                    adjust_pelvis_orientation=adjust_pelvis_orientation,
                                                                    coord_to_pelvis_trans_dof_name=coord_to_pelvis_trans_dof_name,
                                                                    debugging_mode=debugging_mode,
                                                                    filter_method=filter_method)
                                frames = trial_data["frames"]
                                first_passes = trial_data["first_passes"]
                            
                            elif data_source == "mot":
                                trial_data = load_mot_trial(trial_name, full_activity_classification)

                                pos_all = trial_data["pos_all"]
                                vel_all = trial_data["vel_all"]
                                acc_all = trial_data["acc_all"]
                                original_ik_results_dofs = trial_data["original_ik_results_dofs"]
                                ik_coords_to_system_order = trial_data["ik_coords_to_system_order"]
                                grf_data = trial_data["grf_data"]
                                grf_data_col_names = trial_data["grf_data_col_names"]

                                trial_length = trial_data["pos"].shape[0]  # re-define, in case resampled in this "mot" branch

                            # Shared outputs from both data loaders.
                            pos = trial_data["pos"]
                            vel = trial_data["vel"]
                            acc = trial_data["acc"]
                            time_arr = trial_data["time_arr"]
                            cop_world_all = trial_data["cop_world_all"]
                            pelvis_orientation_rot_mat = trial_data["pelvis_orientation_rot_mat"]
                            acc_for_zmp = acc if data_source == "b3d" else acc_all

                            # # After initial data loading and adjustments, iterate through and compute features # #
                            # Init storage for other features
                            joint_centers = np.zeros(shape=(trial_length, len(ADDB_DATASET_GENERIC_JOINT_NAMES) * 3))
                            root_linear_vel = np.zeros(shape=(trial_length, 3))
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
                            # Store transformation matrices for later use
                            p_R_g_all = np.zeros((trial_length, 3, 3))
                            p_T_g_all = np.zeros((trial_length, 4, 4))
                            if save_transformation_matrices:
                                contact_body_T_g_all: Dict[str, ndarray] = {}
                                for body_name in contact_bodies_names:
                                    contact_body_T_g_all[body_name] = np.zeros((trial_length, 4, 4))

                            # # LAST PASS DATA (OUTPUT FEATS + OTHERS) # #
                            tau = np.zeros(shape=(trial_length, NUM_ADDB_DOFS))
                            ground_contact_wrenches = np.zeros(shape=(trial_length, 6*num_contact_bodies))
                            ground_contact_cops = np.zeros(shape=(trial_length, 3*num_contact_bodies))
                            ground_contact_torques = np.zeros(shape=(trial_length, 3*num_contact_bodies))
                            ground_contact_forces = np.zeros(shape=(trial_length, 3*num_contact_bodies))
                            # store CoP, vert torque, GRF in world frame for opensim-based ID
                            if id_method == "opensim":
                                ground_contact_cops_world = np.zeros(shape=(trial_length, 3*num_contact_bodies))
                                ground_contact_torques_world = np.zeros(shape=(trial_length, 3*num_contact_bodies))
                                ground_contact_forces_world = np.zeros(shape=(trial_length, 3*num_contact_bodies))
                            contact = np.zeros(shape=(trial_length, 1*num_contact_bodies))
                            ground_contact_cops_body_frame = np.zeros(shape=(trial_length, 3*num_contact_bodies))
                            # storage for body node vels to then calc accs
                            body_node_to_vels = {name: np.zeros(shape=(trial_length, 3)) for name in SkeletonNames.BODY_NAMES}

                            # # Loop through frames, update state, and compute * all * features # #
                            for frame in range(trial_length):

                                # Update state:
                                if data_source == "b3d":
                                    update_osim_state(state_osim, osim_model, None, pos[frame, :], vel[frame, :], ik_coords_to_system_order)
                                elif data_source == "mot":
                                    curr_timestamp = time_arr[frame]
                                    update_osim_state(state_osim, osim_model, curr_timestamp, pos_all[frame, :], vel_all[frame, :], ik_coords_to_system_order)

                                # Get world to pelvis transformation and rotation matrices:
                                p_T_g, p_R_g = get_ground_to_body_transforms("pelvis", osim_model, state_osim)
                                p_R_g_all[frame, :, :] = p_R_g
                                p_T_g_all[frame, :, :] = p_T_g

                                # # ----------------- INPUT FEATS ----------------- # #

                                # Calc features for this frame and update feature storage:
                                calc_joint_center_trajectories(joint_centers, frame, ADDB_DATASET_GENERIC_JOINT_NAMES, osim_joint_names, osim_joint_set, state_osim, ref_frame, p_T_g)
                                calc_root_velocities(root_angular_vel, root_linear_vel, root_angular_vel_world, root_linear_vel_world, frame, osim_model, state_osim, ref_frame, p_R_g)
                                calc_wbam(wbam, frame, osim_model, state_osim, ref_frame, p_R_g)
                                calc_com_kin(com_pos_kin, com_vel_kin_world, frame, osim_model, state_osim, ref_frame, p_R_g, p_T_g)
                                calc_feet_kinematics(heel_pos, toes_pos, heel_vel, toes_vel, frame, osim_model, state_osim, ref_frame, p_R_g, p_T_g)
                                calc_zmp_feats(F_zmp, r_zmp, M_zmp, frame, osim_model, state_osim, num_osim_coords, acc_for_zmp[frame, :], ik_coords_to_system_order, pelvis_joint, idSolver, ref_frame, p_R_g, p_T_g)

                                # #  ----------------- OUTPUT FEATS  ----------------- # #
                                # # Append to metrics that depend on contact bodies # #
                                for i, body_name in enumerate(contact_bodies_names):
                                    if contact_indices[i] >= 0:  # -1 is our sentinel value for not a valid contact body
                                        cop_world = cop_world_all[frame, 3*i:3*i+3]
                                        if data_source == "b3d":
                                            first_pass = first_passes[frame]
                                            grf_world = first_pass.groundContactForce[3*contact_indices[i]:3*contact_indices[i]+3]
                                            vert_torque_world = first_pass.groundContactTorque[3*contact_indices[i]:3*contact_indices[i]+3]
                                            contact_val = first_pass.contact[contact_indices[i]]
                                        elif data_source == "mot":
                                            grf_world = grf_data.iloc[frame][grf_data_col_names[3*i:3*i+3]].to_numpy(dtype=float)
                                            vert_torque_world = grf_data.iloc[frame][grf_data_col_names[12 + 3*i:12 + 3*i + 3]].to_numpy(dtype=float)
                                            # Infer contact from vertical GRF in Newtons.
                                            contact_val = float(abs(grf_world[1]) > grf_thresh)
                                            # Zero out force plate data with no contact.
                                            if contact_val == 0.0:
                                                cop_world[:] = 0.0
                                                grf_world[:] = 0.0
                                                vert_torque_world[:] = 0.0
                                        if id_method == "opensim":  # need to store these for opensim-based ID
                                            ground_contact_forces_world[frame, 3*i:3*i+3] = grf_world
                                            ground_contact_torques_world[frame, 3*i:3*i+3] = vert_torque_world
                                            ground_contact_cops_world[frame, 3*i:3*i+3] = cop_world
                                        
                                        if adjust_pelvis_orientation:  # NOTE: in future if allow multiple settings, keeping if/else may not be accurate
                                            grf = pelvis_orientation_rot_mat @ grf_world
                                            vert_torque = pelvis_orientation_rot_mat @ vert_torque_world
                                            cop = pelvis_orientation_rot_mat @ cop_world
                                        elif ref_frame == "root":  # we want to use OpenSim-based transformation matrices, rather than native "inRootFrame" b3d attributes
                                            grf = p_R_g @ grf_world
                                            vert_torque = p_R_g @ vert_torque_world
                                            cop = apply_transformation_matrix(p_T_g, cop_world)
                                        else:  # keep in original world frame
                                            grf = grf_world
                                            vert_torque = vert_torque_world
                                            cop = cop_world
                                        
                                        # Calculate what the wrench torque component should be based on CoP, GRF, and vert torque
                                        wrench_torque = np.cross(cop, grf) + vert_torque
                                        wrench = np.concatenate([wrench_torque, grf])

                                        # Store:
                                        ground_contact_forces[frame, 3*i:3*i+3] = grf
                                        ground_contact_torques[frame, 3*i:3*i+3] = vert_torque
                                        ground_contact_cops[frame, 3*i:3*i+3] = cop
                                        ground_contact_wrenches[frame, 6*i:6*i+6] = wrench
                                        contact[frame, i] = contact_val

                                        # Also, calc CoP in body frame and store:
                                        contact_body_T_g, _ = get_ground_to_body_transforms(body_name, osim_model, state_osim)
                                        cop_for_body = pelvis_orientation_rot_mat @ cop_world if adjust_pelvis_orientation else cop_world
                                        ground_contact_cops_body_frame[frame, 3*i:3*i+3] = apply_transformation_matrix(contact_body_T_g, cop_for_body)
                                        if save_transformation_matrices:
                                            contact_body_T_g_all[body_name][frame, :, :] = contact_body_T_g

                                # If ID method is nimble, we calculate joint torques frame by frame
                                if id_method == "nimble":
                                    # pose skeleton
                                    skeleton_input_pass.setPositions(pos[frame, :])
                                    skeleton_input_pass.setVelocities(vel[frame, :])
                                    contact_bodies_nodes_list = [skeleton_input_pass.getBodyNode(body) for body in contact_bodies_names]
                                    contact_wrenches_list = [ground_contact_wrenches[frame, i * 6:i * 6 + 6] for i in
                                                                    range(num_contact_bodies)]
                                    if ref_frame == "world":  # need to express contact loads in *root* frame for function
                                        for i in range(len(contact_wrenches_list)):
                                            torque = contact_wrenches_list[i][0:3]
                                            force = contact_wrenches_list[i][3:6]
                                            torque_root = p_R_g @ torque
                                            force_root = p_R_g @ force
                                            contact_wrenches_list[i] = np.concatenate([torque_root, force_root])  # re-assign
                                    tau_curr = skeleton_input_pass.getInverseDynamicsFromPredictions(acc[frame, :], contact_bodies_nodes_list, 
                                                                                                contact_wrenches_list, np.zeros(6))
                                    
                                    tau[frame, :] = tau_curr

                                if debugging_mode:
                                    print(f"*** JOINT TORQUES FOR TRIAL {trial_name}, frame {frame} of {trial_length} ***")
                                    for dof in range(len(SkeletonNames.DOF_NAMES)):
                                        print(f"\t{SkeletonNames.DOF_NAMES[dof]}: {tau[dof]} Nm")

                                # # Accelerations for body nodes for intermediate supervision in SPL / graph models model # #
                                calc_body_node_vel_feats(body_node_to_vels, frame, osim_model, state_osim)  # always in world frame, for later finite diff to acc

                            # If ID method is OpenSim, we calculate joint torques over whole trial at once
                            if id_method == "opensim":
                                # NOTE: need to use contact loads in *world* frame for function
                                
                                # Construct 'out_data' struct to make ik and grf .mot files
                                if data_source == "mot":
                                    id_pos = pos_all
                                    id_dof_names = original_ik_results_dofs
                                else:
                                    id_pos = pos
                                    id_dof_names = SkeletonNames.DOF_NAMES
                                out_data = {"pos": id_pos, 
                                            "forces": ground_contact_forces_world, 
                                            "cops": ground_contact_cops_world,
                                            "torques": ground_contact_torques_world,
                                            "time_arr": time_arr,
                                            "dof_names": id_dof_names}

                                # Construct .mot files and external loads XML setup file
                                id_files_folder = os.path.join(outdir, f"{subject_name}_opensim_id_files")
                                os.makedirs(id_files_folder, exist_ok=True)
                                ik_path = os.path.join(id_files_folder, f"{subject_name}_{trial_name}_ik.mot")
                                grf_path = os.path.join(id_files_folder, f"{subject_name}_{trial_name}_grf.mot")
                                ext_loads_path = os.path.join(id_files_folder, f"{subject_name}_{trial_name}_ext_loads.xml")
                                write_ik_mot(out_data, f"{subject_name}_{trial_name}", id_files_folder)  # in_degrees = False (default) because converting all to radians (b3d and mot branches)
                                write_grf_mot(out_data, f"{subject_name}_{trial_name}", id_files_folder)
                                write_external_loads_xml(f"{subject_name}_{trial_name}", grf_path, ext_loads_path)

                                # Run ID!  # uses activity-specific cutoffs for coord filtering in ID function.
                                run_opensim_id(f"{subject_name}_{trial_name}", start_time=time_arr[0], end_time=time_arr[-1],
                                            osim_model_path=osim_path, ik_path=ik_path, ext_loads_path=ext_loads_path, report_dir=id_files_folder, cutoff=CUTOFF_FREQS_LOOKUP[activity_classification_coarse])

                                # Read in the ID results file
                                id_sto, _, _ = read_storage_file(os.path.join(id_files_folder, f"{subject_name}_{trial_name}_ID_results.sto"))
                                assert id_sto.shape[0] == trial_length
                                assert np.allclose(id_sto["time"].to_numpy(), time_arr, rtol=0, atol=1e-6), "OpenSim ID timestamps do not match input"
                                for dof_ix, dof_name in enumerate(SkeletonNames.DOF_NAMES):
                                    model_dof_name = dof_name
                                    if data_source == "mot" and dof_name not in original_ik_results_dofs:
                                        model_dof_name = SkeletonNames.DOF_ALIASES.get(dof_name, dof_name)
                                    suffix = "_force" if dof_name in ["pelvis_tx", "pelvis_ty", "pelvis_tz"] else "_moment"
                                    canonical_col = f"{dof_name}{suffix}"
                                    model_col = f"{model_dof_name}{suffix}"
                                    if canonical_col in id_sto.columns:
                                        tau[:, dof_ix] = id_sto[canonical_col]
                                    elif model_col in id_sto.columns:
                                        tau[:, dof_ix] = id_sto[model_col]
                                    else:
                                            if data_source == "mot": continue  # some mot source have welded joints
                                            raise ValueError(f"Could not find ID result for {dof_name}. "
                                                f"Tried {canonical_col} and {model_col}. "
                                                f"Available columns: {id_sto.columns.tolist()}")

                            # # ACC COMPUTATION STEPS AFTER FRAME LOOPING # #
                            # Use finite differencing to calc acc input feats over all vel trajectories
                            root_angular_acc, root_linear_acc, com_acc_kin, body_node_to_accs = calc_acc_feats(root_angular_vel_world, root_linear_vel_world, com_vel_kin_world, body_node_to_vels, time_arr, ref_frame, p_R_g_all)

                            # Filter acc and ZMP input features
                            filter_acc_feats(acc, root_linear_acc, root_angular_acc, com_acc_kin, F_zmp, r_zmp, M_zmp, body_node_to_accs, sampling_rate, activity_classification_coarse, method=filter_method)

                            
                            # # Store all data in HDF5 file # #
                            trial_group = h5_file.create_group(trial_name)

                            # Missing GRF labels (same logic as updating existing H5 files).
                            missing_grf = build_missing_grf(trial_name, trial_length, trial_index=trial_index, time_arr=time_arr)
                            trial_group.create_dataset("missing_grf", data=missing_grf, chunks=True, compression="gzip")
                            
                            # Possible inputs:
                            trial_group.create_dataset('pos', data=pos, chunks=True, compression='gzip')
                            trial_group.create_dataset('vel', data=vel, chunks=True, compression='gzip')
                            trial_group.create_dataset('acc', data=acc, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'joint_centers_in_{ref_frame}_frame', data=joint_centers, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'root_linear_vel_in_{ref_frame}_frame', data=root_linear_vel, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'root_linear_acc_in_{ref_frame}_frame', data=root_linear_acc, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'root_angular_vel_in_{ref_frame}_frame', data=root_angular_vel, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'root_angular_acc_in_{ref_frame}_frame', data=root_angular_acc, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'com_acc_in_{ref_frame}_frame_kin', data=com_acc_kin, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'wbam_in_{ref_frame}_frame', data=wbam, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'com_pos_in_{ref_frame}_frame_kin', data=com_pos_kin, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'heel_pos_in_{ref_frame}_frame', data=heel_pos, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'heel_vel_in_{ref_frame}_frame', data=heel_vel, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'toes_pos_in_{ref_frame}_frame', data=toes_pos, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'toes_vel_in_{ref_frame}_frame', data=toes_vel, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'F_zmp_in_{ref_frame}_frame', data=F_zmp, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'R_zmp_in_{ref_frame}_frame', data=r_zmp, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'M_zmp_in_{ref_frame}_frame', data=M_zmp, chunks=True, compression='gzip')

                            # Possible outputs:
                            trial_group.create_dataset('tau', data=tau, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'ground_contact_wrenches_in_{ref_frame}_frame', data=ground_contact_wrenches, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'ground_contact_cops_in_{ref_frame}_frame', data=ground_contact_cops, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'ground_contact_torques_in_{ref_frame}_frame', data=ground_contact_torques, chunks=True, compression='gzip')
                            trial_group.create_dataset(f'ground_contact_forces_in_{ref_frame}_frame', data=ground_contact_forces, chunks=True, compression='gzip')
                            trial_group.create_dataset('contact_class', data=contact, chunks=True, compression='gzip')
                            trial_group.create_dataset('cop_in_body_frame', data=ground_contact_cops_body_frame, chunks=True, compression='gzip')
                            for body_node_name in SkeletonNames.BODY_NAMES:
                                trial_group.create_dataset(body_node_name + f'_acc_in_{ref_frame}_frame', data=body_node_to_accs[body_node_name], chunks=True, compression='gzip')

                            if save_transformation_matrices:
                                trial_group.create_dataset('p_R_g_all', data=p_R_g_all, chunks=True, compression='gzip')
                                trial_group.create_dataset('p_T_g_all', data=p_T_g_all, chunks=True, compression='gzip')
                                for body_name in contact_bodies_names:
                                    trial_group.create_dataset(f'{body_name}_T_g_all', data=contact_body_T_g_all[body_name], chunks=True, compression='gzip')

                            # Log any NaNs in the saved features (across all frames).
                            nan_features = [name for name, ds in trial_group.items() if np.isnan(ds[...]).any()]
                            if nan_features:
                                error_log.write(f"NaN detected in {outpath} {trial_name}: {', '.join(nan_features)}\n")
                                error_log.flush()
                            
                            print(f"Finished trial {trial_name}: {trial_index} of {num_trials}")

                        except Exception as e:  # trial-level try/except
                            error_log.write(f"Failed on {outpath} {trial_name}: {e} \n")
                            error_log.flush()

            except Exception as e:  # subject-level try/except
                error_log.write(f"Failed to create valid HDF5 file {outpath}: {e} \n")
                error_log.flush()

        error_log.close()
