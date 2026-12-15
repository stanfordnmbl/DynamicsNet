import os
from typing import Dict, Tuple
from results.helpers import OPENCAP_FILTER_PREDS_CUTOFFS
from dotenv import load_dotenv
load_dotenv()

# NOTE: 'mono' and 'addb' options were from previous evaluations

def add_arguments(parser):
    group = parser.add_argument_group("OpenCap batch settings")

    group.add_argument('--opencap-subj-nums', type=str, nargs='+',
                       default=[str(i) for i in range(2, 12)],
                       help='Subject numbers to evaluate.')

    group.add_argument('--opencap-input-types', type=str, nargs='+',
                       choices=['mocap', 'two-video'],
                       default=['mocap', 'two-video'],
                       help='Types of kinematic inputs to evaluate.')

    group.add_argument('--opencap-processing-type', type=str,
                       choices=['osim'], default='osim',
                       help='IK processing engine.')

    group.add_argument('--opencap-trial-type', type=str, default=None,
                       help='Trial name substring to filter by. Default evaluates all trials.')
    

def run_batch(cmd, model):
    
    # # # # SETTINGS # # # # #
    args = cmd.runner_args

    subj_nums = args.opencap_subj_nums
    input_types = args.opencap_input_types
    processing_type = args.opencap_processing_type
    trial_type = args.opencap_trial_type

    # The type of opencap-mono results to use (only relevant if running mono input_type.)
    mono_ik_type = "ik_sync"  # or just IK
    # # # # # # # # # # # # # #

    os.makedirs(cmd.report_basedir, exist_ok=True)
    resample_err_log = open(os.path.join(cmd.report_basedir, "potential_resample_errs.txt"), "a")

    for opencap_subj_num in subj_nums:

        opencap_basedirs: Dict[Tuple[str, str], str] = {
                    ("osim", "mocap"): os.path.join(os.getenv("OPENCAP_VALIDATION_DATASET_DIR"), f"subject{opencap_subj_num}/OpenSimData/Mocap/"),
                    ("osim", "two-video"): os.path.join(os.getenv("OPENCAP_VALIDATION_DATASET_DIR"), f"subject{opencap_subj_num}/OpenSimData/Video/HRNet/2-cameras/"),
                    }

        for input_type_name in input_types:
            
            print(f"Processing {input_type_name} input type...")

            opencap_basedir = opencap_basedirs[(processing_type, input_type_name)]
            print(f"Using {opencap_basedir=}")

            # Get correct scaled .osim model. (mono model is specified in trial loop)
            if processing_type == "osim" and input_type_name in ("mocap", "two-video"):
                osim_model_path = os.path.join(opencap_basedir, "Model", "LaiArnoldModified2017_poly_withArms_weldHand_scaled.osim")
            elif processing_type == "addb":
                osim_model_path = os.path.join(opencap_basedir, f"subject{opencap_subj_num}.osim")

            # Get trial names
            if input_type_name == "mono":
                trial_names = [d for d in os.listdir(opencap_basedir) if not d.startswith('.')]
            else:
                if processing_type == "osim":
                    trial_names = [os.path.splitext(f)[0] for f in os.listdir(os.path.join(opencap_basedir, "IK")) if f.endswith(".mot") and not f.startswith(".")]
                elif processing_type == "addb":
                    mot_filenames = [f for f in os.listdir(opencap_basedir) if f.endswith('.mot')]
                    trial_names = sorted({f.removesuffix('_ik.mot').removesuffix('_grf.mot') for f in mot_filenames if f.endswith(('_ik.mot', '_grf.mot'))})
            
            # Filter out trials not to run
            if not trial_type is None: trial_names = [trial_name for trial_name in trial_names if trial_type in trial_name]
            trial_names = [trial_name for trial_name in trial_names if "static" not in trial_name]
            
            
            for trial_name in trial_names:
                
                if input_type_name == "mono":
                    osim_model_path = os.path.join(opencap_basedir, trial_name, "model.osim")  # should be same model among all trials for same subject

                # Get IK
                if (input_type_name == "mocap") or (input_type_name == "two-video"):
                    if processing_type == "osim":
                        full_ik_path = os.path.join(opencap_basedir, "IK", f"{trial_name}.mot")
                    elif processing_type == "addb":
                        full_ik_path = os.path.join(opencap_basedir, f"{trial_name}_ik.mot")
                elif input_type_name == "mono":
                    full_ik_path = os.path.join(opencap_basedir, trial_name, f"{mono_ik_type}.mot")

                # Compare to force plate, and dynamic simulation results if video
                if processing_type == "osim":
                    grf_data_path_trial_id = trial_name
                elif processing_type == "addb":
                    grf_data_path_trial_id = trial_name.split("_segment")[0]
                grf_data_path = os.path.join(os.getenv("OPENCAP_VALIDATION_DATASET_DIR"), f"subject{opencap_subj_num}/ForceData/{grf_data_path_trial_id}_forces.mot")
                if (input_type_name == "two-video") or (input_type_name == "mono"):
                    sim_grf_data_path = os.path.join(os.path.dirname(os.path.normpath(
                        os.getenv("OPENCAP_VALIDATION_DATASET_DIR"))),
                        "sim_grf_aggregated",
                        f"subject{opencap_subj_num}",
                        "HRNet", "2-cameras",
                        grf_data_path_trial_id,
                        "forces_resultant.mot")
                else: sim_grf_data_path = None

                # For each activity, get activity type classification and filtering cutoffs:
                if "DJ" in trial_name:
                    activity_type = "jump"
                    acc_feats_cutoff_video = 15
                    filter_preds_cutoff = id_cutoff = OPENCAP_FILTER_PREDS_CUTOFFS["DJ"]
                elif "squats" in trial_name:
                    activity_type = "squat"
                    acc_feats_cutoff_video = 3
                    filter_preds_cutoff = id_cutoff = OPENCAP_FILTER_PREDS_CUTOFFS["squats"]
                elif "STS" in trial_name:
                    activity_type = "squat"
                    acc_feats_cutoff_video = 3
                    filter_preds_cutoff = id_cutoff = OPENCAP_FILTER_PREDS_CUTOFFS["STS"]
                elif "walking" in trial_name:
                    activity_type = "walking"
                    acc_feats_cutoff_video = 3
                    filter_preds_cutoff = id_cutoff = OPENCAP_FILTER_PREDS_CUTOFFS["walking"]
                else:
                    raise ValueError(f"Unrecognized OpenCap trial type: {trial_name}")

                if input_type_name in ("two-video", "mono"):
                    acc_feats_cutoff = acc_feats_cutoff_video
                else:
                    acc_feats_cutoff = None  # use defaults for mocap

                subj_trial_report_basedir = os.path.join(cmd.report_basedir, f"opencap_subject{opencap_subj_num}", processing_type, input_type_name, trial_name)
                os.makedirs(subj_trial_report_basedir, exist_ok=True)

                print(f"Processing OpenCap subject{opencap_subj_num} {trial_name}, activity type {activity_type}, {input_type_name} input...")
                err_data = cmd._process_osim_trial(model, osim_model_path, grf_data_path, full_ik_path, trial_name, activity_type, subj_trial_report_basedir, sim_grf_data_path=sim_grf_data_path, acc_feats_cutoff=acc_feats_cutoff, filter_preds_cutoff=filter_preds_cutoff, resample_err_log=resample_err_log, id_cutoff=id_cutoff, filter_preds_order = 2)
                if cmd.calc_error: cmd._eval_osim_calc_err(subj_trial_report_basedir, trial_name, err_data)
            