# This script copies previous manual review files, if applicable, to another dir of b3d files, and raises flags
# for differences in trial lengths, etc.

import nimblephysics as nimble
import numpy as np
import argparse
import shutil
import json
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..')))

from misc_utils.helpers import write_to_log


parser = argparse.ArgumentParser(description="Copy manual review files")
parser.add_argument("--og-reviews-dir", type=str, required=True, help="Path to folder containing original manual reviews from AddBiomechanics Dataset")
parser.add_argument("--data-dir", type=str, required=True, help="Path to folder where want to copy reviews to")
args = parser.parse_args()
reviews_dir = args.og_reviews_dir
data_dir = args.data_dir

# # LOGS # #
copy_log = open("processing_logs/copy_reviews_log.txt", "w")
move_log = open("processing_logs/move_log.txt", "w")
copy_error_log = open("processing_logs/copy_error_log.txt", "w")


# # HELPERS # #
def copy_file(src_file_path, dst_file_path):
    """
    Copy a file to a destination path, creating any necessary directories.

    src_file_path: The path to the source file.
    dst_file_path: The path to the destination file. Add the necessary subdirs from the source path to this path.
    """
    try:
        # Ensure the destination directory exists; create it if it does not
        os.makedirs(os.path.dirname(dst_file_path), exist_ok=True)
        # Copy the file to the destination
        shutil.copy2(src_file_path, dst_file_path)
    except Exception as e:
        write_to_log(copy_error_log, f"Error occurred while copying file from {src_file_path} to {dst_file_path}: {e} \n")


# # PROCESS DATA # #
for root, dirs, files in os.walk(data_dir):
    files = [f for f in files if not f[0] == '.']  # exclude hidden files (https://stackoverflow.com/questions/13454164/os-walk-without-hidden-folders)
    dirs[:] = [d for d in dirs if not d[0] == '.']

    for file in files:

        if file.endswith(".b3d"):
            print(f"Processing {os.path.join(root, file)}...")
            review_root = root.replace(data_dir, reviews_dir)
            review_root = os.path.normpath(review_root)
            
            if os.path.exists(review_root):  
                
                review_trials_folder_bool = os.path.isdir(os.path.join(review_root, "trials")) 
                data_trials_folder_bool = os.path.isdir(os.path.join(root, "trials"))

                subj = nimble.biomechanics.SubjectOnDisk(os.path.join(root, file))
                trial_name_to_ix = dict()
                trial_name_list = []
                for i in range(subj.getNumTrials()):
                    trial_name_to_ix[subj.getTrialName(i)] = i
                    trial_name_list.append(subj.getTrialName(i))
                
                review_subj = nimble.biomechanics.SubjectOnDisk(os.path.join(review_root, file))
                trial_name_list_rev = []
                for i in range(review_subj.getNumTrials()):
                    trial_name_list_rev.append(review_subj.getTrialName(i))

                if trial_name_list == trial_name_list_rev:

                    for trial_name in trial_name_to_ix:
                        
                        if review_trials_folder_bool:
                            trial_name_splits = trial_name.split("_segment_")
                            review_flag_path = os.path.join(review_root, "trials", trial_name_splits[0], "segment_" + str(int(trial_name_splits[1]) + 1), "REVIEWED")  # +1 for indexing off by one bug
                            review_json_path = os.path.join(review_root, "trials", trial_name_splits[0], "segment_" + str(int(trial_name_splits[1]) + 1), "review.json")
    
                            # CASE 1: b3d folder does not have trials folder (aka no reviews)
                            if not data_trials_folder_bool:    
                                if os.path.exists(review_flag_path):
                                    if os.path.exists(review_json_path):
                                        review = json.load(open(review_json_path, "r"))
                                        if 'missing_grf_data' not in review:
                                            write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 1: missing GRF data key in review file \n")
                                        elif subj.getTrialLength(trial_name_to_ix[trial_name]) != len(review['missing_grf_data']):
                                            write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 1: OG review length != trial length: review = {len(review['missing_grf_data'])}, trial = {subj.getTrialLength(trial_name_to_ix[trial_name])} \n")
                                        else:  # probs safe to copy
                                            write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 1: probs safe copy; review = {len(review['missing_grf_data'])}, trial = {subj.getTrialLength(trial_name_to_ix[trial_name])} \n")
                                            write_to_log(move_log, f"Copying {review_flag_path} and {review_json_path} to {root}: original review length matches current b3d trial length \n")
                                            copy_file(review_flag_path, review_flag_path.replace(reviews_dir, data_dir))
                                            copy_file(review_json_path, review_json_path.replace(reviews_dir, data_dir))

                                    else:  # flag but no review.json
                                        og_trial_length = review_subj.getTrialLength(trial_name_to_ix[trial_name])
                                        curr_trial_length = subj.getTrialLength(trial_name_to_ix[trial_name])
                                        write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 1: marked all as okay in original review; og trial length = {og_trial_length} curr trial length = {curr_trial_length} \n")
                                        if np.abs(og_trial_length - curr_trial_length) < 5:  # only move if diff in length is within some threshold
                                            write_to_log(move_log, f"Copying {review_flag_path} to {root}: marked all as okay in original review and length diff small; og trial length = {review_subj.getTrialLength(trial_name_to_ix[trial_name])} curr trial length = {subj.getTrialLength(trial_name_to_ix[trial_name])} \n")
                                            copy_file(review_flag_path, review_flag_path.replace(reviews_dir, data_dir))

                                elif os.path.exists(review_json_path):
                                    if 'missing_grf_data' not in review:
                                       write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 1: missing review flag and grf flag in review.json \n") 
                                    else:
                                        write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 1: missing review flag; review = {len(review['missing_grf_data'])}, trial = {subj.getTrialLength(trial_name_to_ix[trial_name])} \n")
                            
                                else:  # no review flag and json path, so no review done for that trial
                                    write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 1: missing original review \n")

                            # CASE 2: b3d folder has trials folder, see if all trials listed and compare
                            if data_trials_folder_bool:
                                if os.path.exists(review_flag_path):
                                    if os.path.exists(review_json_path):
                                        review = json.load(open(review_json_path, "r"))
                                        if os.path.exists(review_flag_path.replace(review_root, root)):
                                            if os.path.exists(review_json_path.replace(review_root, root)):
                                                data_review = json.load(open(review_json_path.replace(review_root, root), "r"))
                                                if 'missing_grf_data' not in review or 'missing_grf_data' not in data_review:
                                                    write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: missing GRF data key in og review or curr review file, CHECK BY HAND: in og review = {'missing_grf_data' in review} in curr review = {'missing_grf_data' in data_review} \n")
                                                elif review['missing_grf_data'] != data_review['missing_grf_data']:
                                                    write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: two different versions of manual reviews. CHECK BY HAND: Lengths: og review = {len(review['missing_grf_data'])} b3d path = {len(data_review['missing_grf_data'])} trial = {subj.getTrialLength(trial_name_to_ix[trial_name])} \n")
                                                    #if np.abs(len(review['missing_grf_data']) - subj.getTrialLength(trial_name_to_ix[trial_name])) < 5:
                                                        #write_to_log(move_log, f"Copying {review_flag_path} and {review_json_path} to "        
                                                else:  # identical, can keep either one
                                                    write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: reviews are identical, keep current review \n")
                                            else:
                                                write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: marked all as okay in data path review but there is an og review.json. CHECK BY HAND \n")
        
                                        elif os.path.exists(review_json_path.replace(review_root, root)):
                                            data_review = json.load(open(review_json_path.replace(review_root, root), "r"))
                                            if 'missing_grf_data' not in review or 'missing_grf_data' not in data_review:
                                                write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: data path is missing review flag, manual review path has, but missing GRF data key in review or data review file, CHECK BY HAND: in og review = {'missing_grf_data' in review} in curr review = {'missing_grf_data' in data_review} \n")
                                            else:
                                                write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: data path is missing review flag, but manual review path has; CHECK BY HAND; og review = {len(review['missing_grf_data'])}, b3d review = {len(data_review['missing_grf_data'])}, trial = {subj.getTrialLength(trial_name_to_ix[trial_name])} \n")
                                        
                                        else:  # review does not exist in data path, see if original manual reviews can apply
                                            if 'missing_grf_data' not in review:
                                                write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: missing GRF data key in original review file \n")
                                            elif subj.getTrialLength(trial_name_to_ix[trial_name]) != len(review['missing_grf_data']):
                                                write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: OG review length != trial length: review = {len(review['missing_grf_data'])}, trial = {subj.getTrialLength(trial_name_to_ix[trial_name])} \n")
                                            else:
                                                write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: probs safe to copy; review = {len(review['missing_grf_data'])}, trial = {subj.getTrialLength(trial_name_to_ix[trial_name])} \n")
                                                write_to_log(move_log, f"Copying {review_flag_path} and {review_json_path} to {root}: original review length matches current b3d trial length \n")
                                                copy_file(review_flag_path, review_flag_path.replace(reviews_dir, data_dir))
                                                copy_file(review_json_path, review_json_path.replace(reviews_dir, data_dir))

                                    else:  # no og review.json
                                        og_trial_length = review_subj.getTrialLength(trial_name_to_ix[trial_name])
                                        curr_trial_length = subj.getTrialLength(trial_name_to_ix[trial_name])
                                        write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: marked all as okay in original review; og trial length = {og_trial_length} curr trial length = {curr_trial_length} \n")
                                        if np.abs(og_trial_length - curr_trial_length) < 5:  # only move if diff in length is within some threshold
                                            write_to_log(move_log, f"Copying {review_flag_path} to {root}: marked all as okay in original review and length diff small; og trial length = {review_subj.getTrialLength(trial_name_to_ix[trial_name])} curr trial length = {subj.getTrialLength(trial_name_to_ix[trial_name])} \n")
                                            copy_file(review_flag_path, review_flag_path.replace(reviews_dir, data_dir))

                                elif os.path.exists(review_json_path):
                                    if os.path.exists(review_flag_path.replace(review_root, root)):
                                        if os.path.exists(review_json_path.replace(review_root, root)):
                                            data_review = json.load(open(review_json_path.replace(review_root, root), "r"))
                                            if 'missing_grf_data' in review and 'missing_grf_data' in data_review:
                                                write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: missing review flag in manual review path, but flag and review.json exists in data path, CHECK BY HAND: og review = {len(review['missing_grf_data'])}, b3d review = {len(data_review['missing_grf_data'])}, trial = {subj.getTrialLength(trial_name_to_ix[trial_name])}\n")
                                            else:
                                                write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: missing GRF data key in review or data review file, CHECK BY HAND: in review = {'missing_grf_data' in review} in data review = {'missing_grf_data' in data_review} \n")
                                        else:
                                            write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: marked all as okay in data path, but no flag in manual review path. CHECK BY HAND \n")

                                    elif os.path.exists(review_json_path.replace(review_root, root)):
                                        data_review = json.load(open(review_json_path.replace(review_root, root), "r"))
                                        if 'missing_grf_data' in review and 'missing_grf_data' in data_review:
                                            write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: missing review flag in manual review path, but review.json exists in data path; CHECK BY HAND: og review = {len(review['missing_grf_data'])}, b3d review = {len(data_review['missing_grf_data'])}, trial = {subj.getTrialLength(trial_name_to_ix[trial_name])}\n")
                                        else:
                                            write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: missing GRF data key in review or data review file; CHECK BY HAND: in review = {'missing_grf_data' in review} in data review = {'missing_grf_data' in data_review} \n")

                                else:  # no original reviews at all
                                    if os.path.exists(review_flag_path.replace(review_root, root)):
                                        if os.path.exists(review_json_path.replace(review_root, root)):
                                            data_review = json.load(open(review_json_path.replace(review_root, root), "r"))
                                            if 'missing_grf_data' not in data_review:
                                                write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: no original review file, but review file and flag in b3d path, but missing grf flag; CHECK BY HAND \n")
                                            else:
                                                write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: no original review file, but review file and flag in b3d path, DELETE if not similar length: b3d review = {len(data_review['missing_grf_data'])}, trial = {subj.getTrialLength(trial_name_to_ix[trial_name])}\n")
                                        else:
                                            write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: no original review file, marked all as okay in data path review, CHECK BY HAND \n")

                                    elif os.path.exists(review_json_path.replace(review_root, root)):
                                        data_review = json.load(open(review_json_path.replace(review_root, root), "r"))
                                        if 'missing_grf_data' not in data_review:
                                            write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: no original review file, but review file in b3d path, but missing grf flag \n")
                                        else:
                                            write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: no original review file, but review file in b3d path: DELETE if not same: b3d review = {len(data_review['missing_grf_data'])}, trial = {subj.getTrialLength(trial_name_to_ix[trial_name])}\n")
                                    # else:  # simply means was not reviewed; no need to log
                                    #     write_to_log(copy_log, f"{root}, trial {trial_name}: CASE 2: both original review and b3d path review missing \n")

                        else:  # no review trials folder bool
                            # CASE 3: trials folder level issue
                            if data_trials_folder_bool:
                                write_to_log(copy_log, f"{root}: CASE 3: b3d folder has trials folder, but review path does not! \n")
                            # else:  # simply means was not reviewed; no need to log
                            #     write_to_log(copy_log, f"{root}: CASE 3: neither b3d folder or review path has trials folder! \n")
                
                else:
                    write_to_log(copy_log, f"{root}: diff trial names across og b3d and current, reviews will be off; num og trials = {review_subj.getNumTrials()} num curr trials = {subj.getNumTrials()} \n") 

            else:
                write_to_log(copy_log, f"{root}: No corresponding subject folder in og data! \n")

copy_log.close()
move_log.close()
copy_error_log.close()
