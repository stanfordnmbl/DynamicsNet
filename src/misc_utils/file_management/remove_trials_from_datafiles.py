# Remove certain trials from .b3d, .h5, and .npy files
import nimblephysics as nimble
import h5py
import numpy as np
from pathlib import Path
import argparse

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),'..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..')))

from helpers import extract_data_files, load_class_dict


parser = argparse.ArgumentParser(description="Remove certain trials from dataset")
parser.add_argument("datadir", type=str)
args = parser.parse_args()
datadir = args.datadir

b3dpaths = extract_data_files(datadir, ".b3d")

for b3d_ix, b3dpath in enumerate(b3dpaths):
    print(f"Processing {b3dpath}...")

    subj = nimble.biomechanics.SubjectOnDisk(b3dpath)
    num_trials = subj.getNumTrials()
    h5path = Path(b3dpath).with_suffix(".h5")
    classpath = Path(b3dpath).with_suffix(".npy")
    class_dict = load_class_dict(classpath)

    dropped_trials_ixs = []
    dropped_trial_names = []
    for trial_ix in range(num_trials):
        trial_name = subj.getTrialName(trial_ix)
        missing_grf = [r != nimble.biomechanics.MissingGRFReason.notMissingGRF for r in subj.getMissingGRF(trial_ix)]
        
        # Remove trials with activity classification as "bad" (NOTE: already done in .h5s, extra check)
        if "bad_trial" in class_dict[trial_name]:
            print(f"Dropping {Path(b3dpath).stem} {trial_name} (from .b3d and .npy) since 'bad_trial'")
            dropped_trials_ixs.append(trial_ix)
            dropped_trial_names.append(trial_name)
            continue

        # Remove trials with all missing GRF
        if all(missing_grf):
            print(f"Dropping {Path(b3dpath).stem} {trial_name} due to all missing GRF")
            dropped_trials_ixs.append(trial_ix)
            dropped_trial_names.append(trial_name)
            continue

        # Remove stairs trials from Tiziana dataset
        if "tiziana" in b3dpath.lower() and "stairs" in class_dict[trial_name]:
            print(f"Dropping {Path(b3dpath).stem} {trial_name} since stairs trial")
            dropped_trials_ixs.append(trial_ix)
            dropped_trial_names.append(trial_name)
            continue

    if len(dropped_trials_ixs) > 0:
        print(f"*** Dropping {len(dropped_trials_ixs)} trials (out of {num_trials}) for {Path(b3dpath).stem} ***")
        
        # Modify .b3d:
        subj.loadAllFrames(doNotStandardizeForcePlateData=True)
        filtered_trials = [trial for i, trial in enumerate(subj.getHeaderProto().getTrials()) if i not in dropped_trials_ixs]
        subj.getHeaderProto().setTrials(filtered_trials)
        nimble.biomechanics.SubjectOnDisk.writeB3D(b3dpath, subj.getHeaderProto())

        # Modify .h5:
        with h5py.File(h5path, "r+") as f:
            for trial_name in dropped_trial_names:
                if trial_name in f:  # other checks in precompute_features may have already excluded the trial
                    del f[trial_name]

        # Modify .npy class dict:
        for trial_name in dropped_trial_names:
            if trial_name in class_dict:
                class_dict.pop(trial_name, None)
        np.save(classpath, class_dict, allow_pickle=True)
        