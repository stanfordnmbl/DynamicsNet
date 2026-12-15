# For evaluating test set subjects (or any other data set that has similar simpler structure; for example, dev subjects for visualizing performance)
import os

def run_batch(cmd, model):
    rerun_existing = True
    resample_err_log = open(os.path.join(cmd.report_basedir, "potential_resample_errs.txt"), "a")

    subjs = [d for d in os.listdir(cmd.batch_process_basedir) if (not d.startswith('.')) and os.path.isdir(os.path.join(cmd.batch_process_basedir, d))]
    print(f"Processing subjects {subjs=}")
    for subj in subjs:
        osim_model_path = os.path.join(cmd.batch_process_basedir, subj, f"{subj}.osim")
        
        mot_filenames = [f for f in os.listdir(os.path.join(cmd.batch_process_basedir, subj)) if f.endswith('.mot')]
        trial_names = sorted({f.removesuffix('_ik.mot').removesuffix('_grf.mot') for f in mot_filenames if f.endswith(('_ik.mot', '_grf.mot'))})
        
        subj_report_basedir = os.path.join(cmd.report_basedir, subj)
        os.makedirs(subj_report_basedir, exist_ok=True)
        
        for trial_name in trial_names:
            if os.path.exists(os.path.join(cmd.report_basedir, subj, f"{trial_name}_pred_{cmd.outputs_ref_frame}.csv")) and not rerun_existing:
                print(f"Skipping {subj} {trial_name} because already generated...")
                continue
            print(f"Processing {subj} {trial_name}...")

            grf_data_path = os.path.join(cmd.batch_process_basedir, subj, f"{trial_name}_grf.mot")
            full_ik_path = os.path.join(cmd.batch_process_basedir, subj, f"{trial_name}_ik.mot")
            err_data = cmd._process_osim_trial(model, osim_model_path, grf_data_path, full_ik_path, trial_name, cmd.activity_type, subj_report_basedir, resample_err_log=resample_err_log)
            if cmd.calc_error: cmd._eval_osim_calc_err(subj_report_basedir, trial_name, err_data)
