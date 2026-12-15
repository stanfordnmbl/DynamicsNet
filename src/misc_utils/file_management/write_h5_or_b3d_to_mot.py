# Write an IK .mot file and GRF .mot file using inverse kinematics values from an h5py file or b3d file.
# NOTE: if use h5 file results, then GRF will be in same ref frame as input features (possibly root!);
# NOTE: need to implement angle unwrap/wrap for resample_data function
from dotenv import load_dotenv
load_dotenv()

import os
import h5py
import numpy as np
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..')))
import argparse
import nimblephysics as nimble
from typing import Dict, List
import pandas as pd

from data.AddBiomechanicsDatasetSkeletonNames import SkeletonNames
from data.helpers import write_osim_model, resample_data, write_ik_mot, write_grf_mot


parser = argparse.ArgumentParser()
parser.add_argument('--data-path', type=str, help='Path to h5 or b3d to convert. If None, implement batch processing below.', default=None)
parser.add_argument('--batch-process', type=str, choices=["fregly2012", "santos2017"], help="Options for batch processing (implement folder logic below).", default=None)

parser.add_argument('--trial-name', type=str, help='Name of trial in h5 or b3d to convert. If None (default), will convert all trials in given h5 or b3d.', default=None)
parser.add_argument('--ref-frame', type=str, choices=['root', 'world'], default='world', help='What ref frame the features are in (only relevant for h5 processing).')
parser.add_argument('--outdir', type=str, help='Path to save .mots to', default=None)
parser.add_argument('--geodir', type=str, default=os.getenv("GEOMETRY_DIR"), help='Path to geometry folder.')
parser.add_argument('--og-fs', type=int, default=None, help="can specify original sampling rate instead of calculating from input data")
parser.add_argument('--target-fs', type=int, default=None, help="The target sampling rate of the output .mot. Will resample if needed. If None (default), will not resample and keep original sampling rate.")
parser.add_argument('--round-time-num-digs', type=int, default=None, help='Number of decimals to round time array in resampled data (only relevant if resampling).')
parser.add_argument('--generate-osim', action='store_true', help="Whether to generate .osim file or not")
parser.add_argument('--resample-method', type=str, choices=['linear', 'polyphase'], default='linear', help='Which method to use for data resampling')
parser.add_argument('--get-fp-data', action='store_true', help="Whether to also extract force plate data from input data or not.")

args = parser.parse_args()
data_path = args.data_path
batch_process = args.batch_process
trial_name = args.trial_name
ref_frame = args.ref_frame
outdir = args.outdir
geodir = args.geodir
og_fs = args.og_fs
target_fs = args.target_fs
round_time_num_digs = args.round_time_num_digs
generate_osim = args.generate_osim
resample_method = args.resample_method
get_fp_data = args.get_fp_data


def get_data(data_path: str, trial_name: str, ref_frame: str = None, target_fs: int = None, resample_method: str = "linear", get_fp_data: bool = False, round_time_num_digs: int = None, og_fs: int = None) -> Dict[str, np.ndarray]:
    
    out_data: Dict[str, np.ndarray] = {}

    if ".h5" in data_path:
        assert ref_frame is not None, "Need ref_frame arg for processing .h5 file."
        sampling_rate = 100  # always sampling rate for h5 because coming from processed b3ds
        with h5py.File(data_path, 'r') as f:
            out_data['pos'] = f[trial_name]['pos'][:]
            if get_fp_data:
                out_data['forces'] = f[trial_name][f'ground_contact_forces_in_{ref_frame}_frame'][:]  # shape (T, 6)
                out_data['cops'] = f[trial_name][f'ground_contact_cops_in_{ref_frame}_frame'][:]      # shape (T, 6)
                out_data['torques'] = f[trial_name][f'ground_contact_torques_in_{ref_frame}_frame'][:]  # shape (T, 6)
            out_data['time_arr'] = np.arange(out_data['pos'].shape[0]) / sampling_rate
            out_data['dof_names'] = SkeletonNames.DOF_NAMES  # we know these come from AddBiomechanicsDataset if in h5 format
    
    elif ".b3d" in data_path:
        subj = nimble.biomechanics.SubjectOnDisk(data_path)
        trial_index = [subj.getTrialName(i) for i in range(subj.getNumTrials())].index(trial_name)
        frames = subj.readFrames(trial_index, 0, subj.getTrialLength(trial_index))
        
        out_data['pos'] = np.array([frame.processingPasses[0].pos for frame in frames])
        if get_fp_data:
            out_data['forces'] = np.array([frame.processingPasses[0].groundContactForce for frame in frames])
            out_data['cops'] = np.array([frame.processingPasses[0].groundContactCenterOfPressure for frame in frames])
            out_data['torques'] = np.array([frame.processingPasses[0].groundContactTorque for frame in frames])
        
        if og_fs is None:
            timestep = subj.getTrialTimestep(trial_index)
            og_fs = 1.0 / timestep
        else:
            timestep = 1.0 / og_fs
        time = np.arange(len(frames)) * timestep
        out_data['time_arr'] = time

        if target_fs is not None and abs(og_fs - target_fs) > 1e-3:
            print(f"Resampling to {target_fs} Hz from {og_fs:.4f} Hz...")
            
            if get_fp_data:
                df = pd.DataFrame({
                    **{f"pos_{i}": out_data["pos"][:, i] for i in range(out_data["pos"].shape[1])},
                    **{f"force_{i}": out_data["forces"][:, i] for i in range(out_data["forces"].shape[1])},
                    **{f"cop_{i}": out_data["cops"][:, i] for i in range(out_data["cops"].shape[1])},
                    **{f"torque_{i}": out_data["torques"][:, i] for i in range(out_data["torques"].shape[1])},
                })
            else:
                df = pd.DataFrame({
                    **{f"pos_{i}": out_data["pos"][:, i] for i in range(out_data["pos"].shape[1])}
                })
            time, data_resampled = resample_data(time, df.to_numpy(dtype=float), target_fs=target_fs, original_fs=og_fs, method=resample_method, round_time_num_digs=round_time_num_digs)
            
            cols = df.columns
            df_resampled = pd.DataFrame(data_resampled, columns=cols)
            assert data_resampled.shape[1] == len(cols)

            # re-store in out_data
            out_data['pos'] = df_resampled[[c for c in cols if c.startswith("pos_")]].to_numpy()
            if get_fp_data:
                out_data['forces'] = df_resampled[[c for c in cols if c.startswith("force_")]].to_numpy()
                out_data['cops'] = df_resampled[[c for c in cols if c.startswith("cop_")]].to_numpy()
                out_data['torques'] = df_resampled[[c for c in cols if c.startswith("torque_")]].to_numpy()
            out_data['time_arr'] = time

        # Get dof names
        skel = subj.readSkel(0, geodir)
        dof_names: List[str] = [skel.getDofByIndex(i).getName() for i in range(skel.getNumDofs())]
        if len(dof_names) == len(SkeletonNames.DOF_NAMES): assert dof_names == SkeletonNames.DOF_NAMES
        out_data['dof_names'] = dof_names

    return out_data


# # Write the files # #
if data_path is not None:
    if trial_name is not None:
        # Single file processing:
        out_data = get_data(data_path, trial_name, ref_frame, target_fs, resample_method=resample_method, get_fp_data=get_fp_data, round_time_num_digs=round_time_num_digs, og_fs=og_fs)
        write_ik_mot(out_data, trial_name, outdir)
        if get_fp_data: write_grf_mot(out_data, trial_name, outdir)
    else:  # process all trials
        if ".h5" in data_path:
            with h5py.File(data_path, 'r') as f:
                trial_names = list(f.keys())
        elif ".b3d" in data_path:
            subj = nimble.biomechanics.SubjectOnDisk(data_path)
            if generate_osim: write_osim_model(subj, pass_number=0, osim_out_path=os.path.join(os.path.dirname(data_path), f"{os.path.splitext(os.path.basename(data_path))[0]}.osim"))
            trial_names = [subj.getTrialName(i) for i in range(subj.getNumTrials())]
        for trial_name in trial_names:
            out_data = get_data(data_path, trial_name, ref_frame, target_fs, resample_method=resample_method, get_fp_data=get_fp_data, round_time_num_digs=round_time_num_digs, og_fs=og_fs)
            write_ik_mot(out_data, trial_name, outdir)
            if get_fp_data: write_grf_mot(out_data, trial_name, outdir)


else:  # Batch processing ; comment out and add additional batch processing logic as necessary

    if batch_process in ["fregly2012", "santos2017"]:

        if batch_process == "fregly2012":
            # Batch processing of Fregly2012 (Grand Challenge) 3GC, 4GC, 6GC subjects
            outdir_base = "evaluation_data/fregly2012/"
            basedir = outdir_base # put .b3ds at this level
            subj_ids = ["Fregly2012_3GC", "Fregly2012_4GC", "Fregly2012_6GC"]

        elif batch_process == "santos2017":
            # Batch processing of Santos2017 test set subjects
            basedir = "training_data/test/"
            outdir_base = "evaluation_data/santos2017/"
            subj_ids = ["Santos2017_subject6", "Santos2017_subject10", "Santos2017_subject12", "Santos2017_subject21", "Santos2017_subject47"]
            
        # Main batch processing loop:
        for subj_id in subj_ids:
            b3dpath = os.path.join(basedir, f"{subj_id}.b3d")
            outdir = os.path.join(outdir_base, subj_id)
            subj = nimble.biomechanics.SubjectOnDisk(b3dpath)
            trial_names = [subj.getTrialName(i) for i in range(subj.getNumTrials())]
            for trial_name in trial_names:
                out_data = get_data(b3dpath, trial_name, ref_frame, target_fs, resample_method=resample_method, get_fp_data=get_fp_data, round_time_num_digs=round_time_num_digs, og_fs=og_fs)
                write_ik_mot(out_data, trial_name, outdir)
                if get_fp_data: write_grf_mot(out_data, trial_name, outdir)
                print(f"Finished processing {subj_id} {trial_name}")
