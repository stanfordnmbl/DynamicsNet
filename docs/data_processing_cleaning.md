[← Back to README](../README.md)

# Data Processing and Cleaning

## Running `post_process`

Download the `post_process_classifications.zip` from [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317) and place the folder in the root of this repository. Then, run the following command, inputting the correct paths:

```bash
python3 src/cli/post_process.py \
    {insert path to *original* AddBiomechanics Dataset} \
    {insert path to store post-processed dataset} \
    --geometry-folder Geometry/ \
    --elim-bad-cop \
    --sample-rate 100 \
    --skip-specific-datasets Fregly2012_Formatted_No_Arm Uhlrich2023_Formatted_No_Arm \
    --skip-specific-b3ds P016_split5.b3d P018_split5.b3d P044_split4.b3d P044_split5.b3d
```
The skipped datasets were held out for our case study evaluations. The skipped specific .b3ds were from the Carter 2023 dataset, which was ultimately entirely excluded (see [post-processing policy and cleaning logic table](#post_process-policy-and-cleaning-logic-table)).

## Moore *et al.*, 2015 dataset: mass corrections from the original AddBiomechanics Dataset

The calculated masses for each participant:

| Subject ID | Mass (kg) |
| ----- | ----- |
| subject3 | 63.4 |
| subject5 | 68.7 |
| subject6 | 80.9 |
| subject8 | 73.2 |
| subject9 | 65.8 |
| subject10 | 97.9 |
| subject12 | 76.4  |
| subject15 | 82.0 |
| subject16 | 54.2 |

We re-ran AddBiomechanics processing with the updated participant masses for all of the participant’s trials. Note that `subject7`, `subject13`, and `subject17` had calculated masses within 0.1-0.3 kg of their original .b3d files, so these were not re-processed.

## Santos *et al.*, 2017 dataset numbering

The participant numbers in the AddBiomechanics Dataset are indexed at zero, so the participant numbers correspond to *ID number \- 1* in the original Santos *et al.*, 2017 dataset.

## Carrying over original manual reviews and data cleaning logic

**Relevant scripts:**

* `src/misc_utils/file_management/copy_reviews.py`
* `src/misc_utils/file_management/remove_trials_from_datafiles.py`

**Overview:**

* We incorporated the original reviews by adopting the missing GRF flags for those frames and then marking the other frames as not missing GRF. These were some of the conditions:  
  * If the review file was missing the `missing_grf_data` flag, we marked the trial as manually reviewed
  * If the original trial length (i.e., number of missing GRF labels) was different than the current trial length, than we marked the trial as not manually reviewed

### `post_process` policy and cleaning logic table
*Adapted from ChatGPT based on input code*

QC = quality checking

| Dataset | Trial type | Review / initial GRF handling | Selection / policy | Final treatment in this run | Additional special handling |
| ----- | ----- | ----- | ----- | ----- | ----- |
| **Camargo 2021** | `levelground_` | **Ignore any existing review** → `reviewed=False`; existing GRF flags otherwise retained unless other QC changes them | After automated QC, globally select up to **12** | **Selected trials kept and written to `needs_manual_review.txt`; nonselected trials dropped** | Camargo skips the two-level lumbar-rotation/torso-flip test |
|  | `ramp_` | **Ignore any existing review** → `reviewed=False`; existing GRF flags otherwise retained unless other QC changes them | Globally select up to **12** | Selected → **keep \+ stage for manual review**; rest drop | Same |
|  | `stair_` | **Ignore any existing review** → `reviewed=False`; existing GRF flags otherwise retained unless other QC changes them | Globally select up to **12** | Selected → **keep \+ stage for manual review**; rest drop | Same |
|  | `treadmill_` | Existing reviews ignored → `reviewed=False`; GRF flags are **not globally reset** | Exempt from review requirement | **Keep if automated QC passes; not staged for review** | Must contain at least one 3-D force vector with magnitude \>15 N |
|  | other Camargo not matching levelground/ramp/stair | Existing reviews ignored | Falls through to same Camargo exemption as treadmill | **Keep if QC passes; not staged for review** | No special \>15 N check unless name contains `treadmill_` |
| **Falisse 2017** | `gait_` | Existing review deliberately **ignored** → `reviewed=False` | `requires_manual_review=True` | **Keep \+ write to `needs_manual_review.txt`** | This is effectively staged for re-review |
|  | `stairdown_` | Existing review ignored because `"stair"` matches ignore rule | Requires review | **Keep \+ stage for re-review** | — |
|  | `stairup_` | Existing review ignored because `"stair"` matches ignore rule | Requires review | **Keep \+ stage for re-review** | — |
|  | `sts_` | Existing review not used; `reviewed=True`; **all frames reset to `notMissingGRF`** | Exempt | **Keep if QC passes; not staged for review** | Later QC may still re-flag frames; actual sitting segments were excluded |
|  | `squat_` | Existing review not used; `reviewed=True`; **all frames reset to `notMissingGRF`** | Exempt | **Keep if QC passes** | — |
|  | `squatjump_` | Existing review not used; `reviewed=True`; **all frames reset to `notMissingGRF`** | Exempt | **Keep if QC passes** | — |
|  | anything else | Existing review normally incorporated unless name happens to contain `"gait"`/`"stair"` | Safe-default Falisse policy → requires review | If unreviewed: **keep \+ stage for review**; if already reviewed: keep | — |
| **Han 2023** | `_walk_` | Existing reviews incorporated normally | All surviving walks require manual review | **Keep**; if not already reviewed, write to `needs_manual_review.txt` | — |
|  | `_step_` | Review status irrelevant | **Always drop** | **Drop** | Dropped due to center of pressure measurements far from feet |
|  | all other Han trials | Existing reviews incorporated normally | Globally select up to **35**; selected require review; rest drop | Selected → **keep**, and stage if not previously reviewed; nonselected → drop | Deterministic global sampling |
| **Tiziana 2019** | all surviving trials | Existing reviews incorporated normally | All require manual review | **Keep all QC-passing trials**; unreviewed ones go to `needs_manual_review.txt` | NOTE: stairs trials were eliminated since center of pressure measurements were not near feet; NOTE: many walking trials from this dataset did not end up being used even if they passed quality checks, since the valid GRF regions tended to be too short (i.e., less than 50 frames, only one force plate) |
| **Wang 2023** | all trials | Existing review not used; `reviewed=True`; **all frames reset to `notMissingGRF`** | Entire dataset exempt | **Keep if QC passes; not staged for review** | `_walk_` and `_run_` additionally require force magnitude \>15 N |
| **Moore 2015** | first and last split of each original trial | Never gets to review logic | Early explicit exclusion (dropped because no force plate measurements) | **Drop** | If there is only one split, it is both first and last → drop |
|  | interior splits | Existing reviews incorporated normally if present | Exempt | **Keep if QC passes regardless of review** | Every surviving Moore trial must contain force magnitude \>15 N; NOTE: some trials from this dataset were also manually reviewed when correcting the participant masses. |
| **Hamner 2013** | all trials | Existing reviews incorporated normally if present | Exempt | **Keep if QC passes regardless of review** | Every trial must contain force magnitude \>15 N |
| **Tan 2021** | all trials | Existing reviews incorporated normally | Exempt | **Keep if QC passes** | Every trial must contain force magnitude \>15 N |
| **Tan 2022** | all trials | Existing reviews incorporated normally | Exempt | **Keep if QC passes** | Every trial must contain force magnitude \>15 N |
| **Li 2021** | all trials | Existing reviews incorporated normally | Exempt | **Keep if QC passes** | Every trial must contain force magnitude \>15 N |
| **Vanderzee 2022** | all trials | Existing reviews incorporated normally | Exempt | **Keep if QC passes** | Every trial must contain force magnitude \>15 N |
| **Santos 2017** | all trials | Existing reviews incorporated normally | Exempt | **Keep if QC passes regardless of review** | No extra dataset-level \>15 N force-presence check |

**Entire dataset exclusions:**

* **Carter 2023** dataset, due to noisy center of pressure measurements and issues with AddBiomechanics processing.  
* **Li 2021** dataset, since there was only one participant, and to reserve for later held-out evaluations on clinical data.
