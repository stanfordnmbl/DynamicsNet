[← Back to README](../README.md)

# Instructions for Reproducing Paper Results
Follow these steps after [Installation](../README.md#installation).

Add `--help` to any of the `cli` commands or `results` scripts to learn more about the different input options.

## Data setup
The datasets, models, and results files associated with the results scripts are found in [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317). Please structure the downloaded `DynamicsNet` repository as follows. <strong>NOTE</strong> the nested folder structure and naming.

1. Download the main DynamicsNet model (`dynamicsnet_main_model.zip`) and any other of the trained models you would like to evaluate, and place the downloaded folders in `trained_model_checkpoints/`.
2. Download `evaluation_data.zip` and `results_data.zip`, and place the folders in this repository root. <strong>NOTE</strong> the steps below also recreate the `results_data.zip` contents, and thus would overwrite the downloaded files if evaluated on the same evaluation data.
3. <strong>For OpenCap:</strong> Download `opencap_sim_grf_aggregated.zip` and place the folder in `results_data/opencap/reference_data`. Then, download `LabValidation_withoutVideos.zip` from [the OpenCap SimTK](https://simtk.org/projects/opencap) and place the downloaded folder in `results_data/opencap/reference_data`.
4. Download `dynamicsnet_test.zip` and place the folder in `dynamicsnet_refined_addb_dataset/`. You can also download `dynamicsnet_{train,dev}.zip` to this folder to evaluate those dataset splits as well. <strong>NOTE</strong> the entire dataset (train, dev, and test combined) is about <strong>106 GB</strong> when unzipped.
5. Download `Geometry.zip` and place the folder in the root of this repository.

### Repository structure
```text
DynamicsNet/                               # cloned repository
├── src/results/                           # results scripts
├── Geometry/                              # meshes for analyze, if needed
├── trained_model_checkpoints/
│   ├── dynamicsnet_main/gnn/earlystop_checkpoint.pt
│   ├── heldout_jump/gnn/earlystop_checkpoint.pt
│   ├── heldout_jump_no_phys/gnn/earlystop_checkpoint.pt
│   └── ...                                # other CV and comparison models
├── dynamicsnet_refined_addb_dataset/{train,dev,test}/
├── evaluation_data/
│   ├── fregly2012/Fregly2012_3GC/         # subject .osim, .b3d, and paired trial *_ik.mot, *_grf.mot
│   └── santos2017/Santos2017_subject6/    # paired trial *_ik.mot, *_grf.mot
├── results_data/
│   ├── addb/dynamicsnet_main/test/             # *_yaw_root.txt summaries
│   ├── opencap/
│   │   ├── reference_data/
│   │   │   ├── LabValidation_withVideos/  # original OpenCap validation data
│   │   │   └── sim_grf_aggregated/        # aggregated simulation GRFs
│   │   ├── predictions/dynamicsnet_main/opencap_subject2/osim/
│   │   │   ├── two-video/walking1/        # per-trial .csv, ID .sto
│   │   │   └── mocap/walking1/
│   │   └── intermediates/dynamicsnet_main/two-video/  # peak and curve .npy
│   ├── fregly2012/
│   │   ├── predictions/dynamicsnet_main/Fregly2012_3GC/ # per-trial .csv
│   │   └── intermediates/dynamicsnet_main/     # peak .npy
│   └── santos2017/predictions/dynamicsnet_main/Santos2017_subject6/
└── results_outputs/                       # generated figures, tables and logs
```

## Refined AddBiomechanics Dataset split statistics (Table 2)
Download `dynamicsnet_{train,dev,test}.zip` from [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317), place the `train`, `dev`, and `test` folders in the `dynamicsnet_refined_addb_dataset` folder, and run the following command:

```bash
python src/results/results_paper_calc_split_stats.py \
    --datadir dynamicsnet_refined_addb_dataset --exclude-missing-grf \
    --csv-data window --percent-basis time \
    --outpath results_outputs/addb/split_stats/
```

## Overall DynamicsNet evaluations

These commands reproduce the data provided in `results_data.zip` calculated from `dynamicsnet_test.zip` and `evaluation_data.zip` in [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317), as well as from `LabValidation_withoutVideos.zip` from [the OpenCap SimTK](https://simtk.org/projects/opencap).

<strong>Thus, if downloading `results_data.zip` from Zenodo, you can skip this section.</strong>

### AddBiomechanics Dataset: running `cli/analyze.py`
This command was used to evaluate the refined AddBiomechanics Dataset test set on the main DynamicsNet model, cross validation models, baseline comparison models, and the activity imbalance ablation model. The example command below is for evaluating the main DynamicsNet model; see the [Model Training and Evaluation page](../docs/model_training_evaluation.md) for the full list of commands for the other trained models. Use `--help` with `cli/analyze.py` to learn more about the different input options.

<strong>NOTE:</strong> To run on a CUDA-enabled GPU, use `--device gpu`.

```bash
python3 src/main.py analyze \
    --device cpu \
    --geometry-folder Geometry/ \
    --checkpoint-dir trained_model_checkpoints/dynamicsnet_main \
    --dataset-home dynamicsnet_refined_addb_dataset \
    --report-basedir results_data/addb \
    --model-type gnn \
    --batch-size 512 \
    --stride 1 \
    --output-data-format last_frame \
    --hidden-dims 64 128 256 \
    --std-output-size 64 \
    --ref-frame root \
    --cop-frame body \
    --com-physics-as-inputs \
    --wbam-as-inputs \
    --zmp-as-inputs \
    --gnn-add-lstm \
    --gnn-adaptive \
    --mask-zmp-feats \
    --outputs-ref-frame root \
    --yaw-only-root-frame \
    --wandb-run-name dynamicsnet_main
```

### OpenSim: running `cli/eval_osim.py`
`eval_osim.py` enables DynamicsNet evaluation with OpenSim-format input files (i.e., .mot, .sto). The commands below were used to evaluate the main DynamicsNet model for the three case studies, producing `.csv` model prediction files and, if enabled, `.sto` inverse dynamics results files (using DynamicsNet predictions) for each trial.
#### OpenCap
```bash
python3 src/main.py eval-osim \
    --device cpu \
    --checkpoint-dir trained_model_checkpoints/dynamicsnet_main \
    --report-basedir results_data/opencap/predictions/dynamicsnet_main \
    --model-type gnn \
    --stride 1 \
    --output-data-format last_frame \
    --ref-frame root \
    --cop-frame body \
    --hidden-dims 64 128 256 \
    --std-output-size 64 \
    --com-physics-as-inputs \
    --wbam-as-inputs \
    --zmp-as-inputs \
    --gnn-add-lstm \
    --gnn-adaptive \
    --mask-zmp-feats \
    --outputs-ref-frame world \
    --batch-dataset opencap \
    --data-source right-left-format \
    --prepend \
    --num-decimals-round-grf 4
```
#### Fregly 2012
```bash
python3 src/main.py eval-osim \
    --device cpu \
    --checkpoint-dir trained_model_checkpoints/dynamicsnet_main \
    --report-basedir results_data/fregly2012/predictions/dynamicsnet_main \
    --model-type gnn \
    --stride 1 \
    --output-data-format last_frame \
    --ref-frame root \
    --cop-frame body \
    --hidden-dims 64 128 256 \
    --std-output-size 64 \
    --com-physics-as-inputs \
    --wbam-as-inputs \
    --zmp-as-inputs \
    --gnn-add-lstm \
    --gnn-adaptive \
    --mask-zmp-feats \
    --outputs-ref-frame world \
    --batch-dataset testset \
    --batch-process-basedir evaluation_data/fregly2012 \
    --data-source right-left-format \
    --activity-type walking \
    --prepend \
    --not-run-id-for-pred
```
#### Santos 2017
<strong>NOTE</strong>: copy each participant's `.osim` file from `dynamicsnet_test.zip` to each participant's folder in `evaluation_data/santos2017` before running this command.

```bash
python3 src/main.py eval-osim \
    --device cpu \
    --checkpoint-dir trained_model_checkpoints/dynamicsnet_main \
    --report-basedir results_data/santos2017/predictions/dynamicsnet_main \
    --model-type gnn \
    --stride 1 \
    --output-data-format last_frame \
    --ref-frame root \
    --cop-frame body \
    --hidden-dims 64 128 256 \
    --std-output-size 64 \
    --com-physics-as-inputs \
    --wbam-as-inputs \
    --zmp-as-inputs \
    --gnn-add-lstm \
    --gnn-adaptive \
    --mask-zmp-feats \
    --outputs-ref-frame world \
    --batch-dataset testset \
    --batch-process-basedir evaluation_data/santos2017 \
    --data-source right-left-format \
    --activity-type standing \
    --prepend \
    --not-run-id-for-pred \
    --num-decimals-round-grf 8
```


## Per-activity evaluation table (Table III, Supplementary Table VIII)
Run the following command using `dynamicsnet_main` in the paths to recreate Table III, and `activity_imbalance_ablation` in the paths to recreate Supplementary Table VIII.
```bash
python src/results/results_paper_activity_err_table.py \
    --results-dir results_data/addb/{dynamicsnet_main, activity_imbalance_ablation}/test \
    --outpath results_outputs/addb/{dynamicsnet_main, activity_imbalance_ablation}
```


## Ground reaction force and center of pressure curves (Figure 2, Supplementary Table III)
Recreate the curves and error metrics (in `{activity}_errors.txt`).

<strong>NOTE:</strong> To run on a CUDA-enabled GPU, use `--device gpu`.

### Base command:
```bash
    python3 src/main.py make-curves \
    --device cpu \
    --geometry-folder Geometry/ \
    --checkpoint-dir trained_model_checkpoints/dynamicsnet_main \
    --dataset-home dynamicsnet_refined_addb_dataset \
    --model-type gnn \
    --stride 1 \
    --output-data-format last_frame \
    --ref-frame root \
    --cop-frame body \
    --hidden-dims 64 128 256 \
    --std-output-size 64 \
    --com-physics-as-inputs \
    --wbam-as-inputs \
    --zmp-as-inputs \
    --gnn-add-lstm \
    --gnn-adaptive \
    --mask-zmp-feats \
    --wandb-run-name dynamicsnet_main
```

### Add the following arguments for each activity:

#### Walking:
```bash
--report-basedir results_outputs/addb/curves/walking/ --first-foot-stance --second-foot-stance --only-activity walking
```
#### Running:
```bash
--report-basedir results_outputs/addb/curves/running/ --first-foot-stance --second-foot-stance --only-activity running
```
#### Squat jump:
```bash
--report-basedir results_outputs/addb/curves/jump_squatjump/ --first-foot-stance --second-foot-stance --only-activity jump_squatjump
```
#### Squats:
```bash
--report-basedir results_outputs/addb/curves/squats/ --first-foot-stance --only-activity squat --plot-both-feet-as-main --cop-ipsi-contra-plots-same-axes
```

## Baseline comparisons (Supplementary Table II)
```bash
python src/results/results_paper_baseline_comp_table.py \
    --models "DynamicsNet=results_data/addb/dynamicsnet_main/test/all_activities_yaw_root.txt" \
    "ST-GCN=results_data/addb/baseline_gnn/test/all_activities_yaw_root.txt" \
    "LSTM=results_data/addb/baseline_lstm/test/all_activities_yaw_root.txt" \
    "GroundLinkNet=results_data/addb/baseline_groundlink/test/all_activities_yaw_root.txt" \
    "MLP=results_data/addb/baseline_feedforward/test/all_activities_yaw_root.txt" \
    "TCN=results_data/addb/baseline_tcn/test/all_activities_yaw_root.txt" \
    --outpath results_outputs/addb/baseline_comparisons
```


## Leave-one-activity-out cross validation bar charts (Figure 3, Supplementary Figure 1)
Run the following command to recreate Fig. 3:

```bash
python3 src/results/results_paper_cv_barchart.py \
    --results-dir results_data/addb \
    --outpath results_outputs/addb/cv_barchart \
    --main-wandb-id dynamicsnet_main \
    --cv-wandb-ids \
        jump=heldout_jump \
        lunge=heldout_lunge \
        running=heldout_running \
        squat=heldout_squat \
        stairs=heldout_stairs \
        standing=heldout_standing \
    --cv-wandb-ids-no-phys \
        jump=heldout_jump_no_phys \
        lunge=heldout_lunge_no_phys \
        running=heldout_running_no_phys \
        squat=heldout_squat_no_phys \
        stairs=heldout_stairs_no_phys \
        standing=heldout_standing_no_phys \
    --metric MAE \
    --remove-x-ticks \
    --quantity groundContactForce \
    --summary-key coord1 \
    --units percentBW
```
Adjust `--quantity`, `--summary-key`, `--units`, and `--ylim` for reproducing the different ground reaction force coordinate and center of pressure results in Supplementary Fig. 1.


## Case Study 1: OpenCap (Figure 4, Supplementary Table IV, Supplementary Figure 2, Supplementary Table V, Supplementary Figure 4, Supplementary Table VI)

First, run the following commands to generate the `intermediates` folder peak and curve `.npy` files (as well as aggregate error `.csv` files and curve plots for each instructed condition).

<strong>Squats:</strong> evaluate right and left knee flexion moments for natural and asymmetric conditions
```bash
for activity in squats squatsAsym; do
    for foot in right left; do
        python src/results/results_paper_opencap_curves.py \
            --basedir results_data/opencap --model-wandb-id dynamicsnet_main \
            --input-type two-video --outputs-ref-frame world --save-peaks-dict \
            --outdir results_outputs/opencap/dynamicsnet_main/ \
            --activity "$activity" --output-type "id_knee_angle_${foot:0:1}" --foot "$foot" --peak-type overall
    done
done
```

<strong>Drop jumps:</strong> evaluate right and left leg ground reaction force for natural and asymmetric conditions
```bash
for activity in DJ DJAsym; do
    for foot in right left; do
        python src/results/results_paper_opencap_curves.py \
            --basedir results_data/opencap --model-wandb-id dynamicsnet_main \
            --input-type two-video --outputs-ref-frame world --save-peaks-dict \
            --outdir results_outputs/opencap/dynamicsnet_main/ \
            --activity "$activity" --output-type grf --foot "$foot" --peak-type overall
    done
done
```

Next, run the following commands to generate receiver operator characteristic curves (Fig. 4A), area under the curve and optimal symmetry index thresholds (in `optimal_threshold_metrics_df.csv`; Supplementary Table IV), aggregate metric curves (Fig. 4B and C; Supplementary Fig. 2), and mean absolute errors over the region interest and at peaks (`curve_errors_by_ground_truth_class.csv`; Supplementary Table V).

```bash
python3 src/results/results_paper_opencap_asymmetry.py \
    --activity DJ \
    --involved-peaks "results_data/opencap/intermediates/dynamicsnet_main/two-video/opencap_DJAsym_osim_aggregate_grf_left_peaks_overall_world.npy" \
    --uninvolved-peaks "results_data/opencap/intermediates/dynamicsnet_main/two-video/opencap_DJAsym_osim_aggregate_grf_right_peaks_overall_world.npy" \
    --natural-involved-peaks "results_data/opencap/intermediates/dynamicsnet_main/two-video/opencap_DJ_osim_aggregate_grf_left_peaks_overall_world.npy" \
    --natural-uninvolved-peaks "results_data/opencap/intermediates/dynamicsnet_main/two-video/opencap_DJ_osim_aggregate_grf_right_peaks_overall_world.npy" \
    --out-path "results_outputs/opencap/dynamicsnet_main/asymmetry/" --curve-ylim 2.9 0
```

```bash
python3 src/results/results_paper_opencap_asymmetry.py \
    --activity squats \
    --involved-peaks "results_data/opencap/intermediates/dynamicsnet_main/two-video/opencap_squatsAsym_osim_aggregate_id_knee_angle_l_left_peaks_overall_world.npy" \
    --uninvolved-peaks "results_data/opencap/intermediates/dynamicsnet_main/two-video/opencap_squatsAsym_osim_aggregate_id_knee_angle_r_right_peaks_overall_world.npy" \
    --natural-involved-peaks "results_data/opencap/intermediates/dynamicsnet_main/two-video/opencap_squats_osim_aggregate_id_knee_angle_l_left_peaks_overall_world.npy" \
    --natural-uninvolved-peaks "results_data/opencap/intermediates/dynamicsnet_main/two-video/opencap_squats_osim_aggregate_id_knee_angle_r_right_peaks_overall_world.npy" \
    --out-path "results_outputs/opencap/dynamicsnet_main/asymmetry/" --curve-ylim 2.25 -8.5
```

### Supplementary Figure 4: knee adduction moment evaluation
First, run the following command to generate the `intermediates` folder peak and curve `.npy` files, as well as aggregate error `.csv` files and curve plots for each instructed condition (Supplementary Fig. 4B).

```bash
for activity in walking walkingTS; do
    python src/results/results_paper_opencap_curves.py \
        --basedir results_data/opencap --model-wandb-id dynamicsnet_main \
        --input-type two-video --outputs-ref-frame world --save-peaks-dict \
        --outdir results_outputs/opencap/dynamicsnet_main/ \
        --activity "$activity" --output-type kam --foot left --peak-type early
done
```

Next, run the following command to generate the change in peak knee adduction moment bar chart (Supplementary Fig. 4A):

```bash
python3 src/results/results_paper_opencap_peak_changes.py \
    --basedir results_data/opencap \
    --model-wandb-id dynamicsnet_main \
    --input-type two-video \
    --activity walking \
    --activity-mod walkingTS \
    --output-type kam \
    --foot left \
    --peak-type early \
    --outputs-ref-frame world \
    --connect-markers \
    --outdir results_outputs/opencap/dynamicsnet_main/peak_changes/
```

### Supplementary Table VI: Comparing video and optical motion capture inputs
Table results in `opencap_table1_style_errors.csv`.
```bash
python src/results/results_paper_opencap_err_table.py \
    --basedir results_data/opencap --model-wandb-id dynamicsnet_main \
    --outdir results_outputs/opencap/dynamicsnet_main/table1_errors/
```

### Inference timing
Aggregate inference timing statistics from `squats` and `squatsAsym` evaluations.
<strong>NOTE:</strong> You will need to run the `eval-osim` command on the OpenCap validation dataset ([instructions here](#opencap)) to generate the `inference_timing.txt` files used by this script, on your own device, since inference timing is subject to device hardware, etc.

```bash
python src/results/results_paper_opencap_inference_timing.py \
    --basedir results_data/opencap/predictions/dynamicsnet_main/ \
    --input-type two-video --activities squats squatsAsym --outdir results_outputs/opencap/dynamicsnet_main/inference_timing/
```

## Case Study 2: Fregly 2012 (Figure 5, Supplementary Table VII, Supplementary Figure 3)

First, run the following commands to generate the aggregate curve plots:

<strong>For ground reaction force</strong> (Fig. 5A):

```bash
python src/results/results_paper_fregly2012_curves.py \
    --basedir results_data/fregly2012/ --model-wandb-id dynamicsnet_main \
    --outputs-ref-frame world \
    --outdir results_outputs/fregly2012/dynamicsnet_main/ \
    --output-type grf --ylim 1.4 0 --y-bin-size 0.5
```

<strong>For knee adduction moment</strong> (Supplementary Fig. 3):

```bash
python src/results/results_paper_fregly2012_curves.py \
    --basedir results_data/fregly2012/ --model-wandb-id dynamicsnet_main \
    --outputs-ref-frame world \
    --outdir results_outputs/fregly2012/dynamicsnet_main/ \
    --reference-dir evaluation_data/fregly2012/ \
    --output-type kam --ylim 5.2 -2 --y-bin-size 2
```

Next, run the following command to generate the change in peak ground reaction force correlation plot (Fig. 5B):

```bash
python src/results/results_paper_fregly2012_correlation.py \
    --basedir results_data/fregly2012/ --model-wandb-id dynamicsnet_main \
    --analysis-type diff --peak-num 1 --output-type grf --outputs-ref-frame world \
    --outdir results_outputs/fregly2012/dynamicsnet_main/
```


## Case Study 3: Santos 2017 (Figure 6)
Generate 95% prediction ellipse plots and the average net center of pressure area bar chart:
```bash
python3 src/results/results_paper_santos2017.py \
    --model-wandb-id dynamicsnet_main \
    --basedir results_data/santos2017 \
    --reference-dir evaluation_data/santos2017 \
    --outdir results_outputs/santos2017/dynamicsnet_main \
    --trial-type-id CR
```
