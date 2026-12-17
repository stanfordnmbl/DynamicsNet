<p align="center">
  <img src="assets/dynamicsnet_logo.svg" alt="DynamicsNet" width="450">
</p>
<h3 align="center">
  <strong>A generalizable neural network for estimating human motion dynamics from kinematics across daily and athletic activities</strong>
</h3>

<p align="center">
Janelle M. Kaneda, Scott D. Uhlrich, Nicholas A. Bianco, Tian Tan, Scott L. Delp, and Jennifer L. Hicks
</p>

<p align="center">
  <a href="https://janellekaneda.github.io/DynamicsNet-project-page/">
   <img src="https://img.shields.io/badge/Project_Page-B23537?style=flat&logo=githubpages&logoColor=white" alt="Project Page">
  </a>
  <a href="https://doi.org/10.64898/2026.12.05.771653">
    <img src="https://img.shields.io/badge/bioRxiv_Preprint-B23537?style=flat&logo=doi&logoColor=white" alt="bioRxiv Preprint">
  </a>
  <a href="https://doi.org/10.5281/zenodo.24854317">
    <img src="https://img.shields.io/badge/Data_and_Trained_Models-B23537?style=flat&logo=zenodo&logoColor=white" alt="Data and Trained Models">
  </a>
  <img src="https://img.shields.io/badge/Demo:_Coming_Soon-B23537?style=flat&logo=huggingface&logoColor=white" alt="Demo Coming Soon">
</p>

<p align="center">
<a href="LICENSE">
  <img src="https://img.shields.io/badge/Code_License-PolyForm_NC_1.0.0-B23537.svg" alt="Code License">
</a>
</p>

<h2 align="center">
  <strong>Table of Contents</strong>
</h2>
<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#quick-start-running-inference-with-the-trained-dynamicsnet-model">Quick Start</a> •
  <a href="#dataset">Dataset</a> •
  <a href="#model-training">Training</a> •
  <a href="#evaluation-on-the-refined-addbiomechanics-dataset">Evaluation</a> •
  <a href="#reproducing-paper-results">Reproducing Results</a> •
  <a href="#license">License Info</a> •
  <a href="#acknowledgements">Acknowledgements</a> •
  <a href="#citation">Citation</a>
</p>

<h2 align="center">
  <strong>Additional Docs 📕</strong>
</h2>
<p align="center">
  <a href="docs/data_processing_cleaning.md">Data Processing and Cleaning</a> •
  <a href="docs/model_training_evaluation.md">Model Training and Evaluation</a> •
  <a href="docs/reproduce_paper_results.md">Reproducing Paper Results</a>
</p>

https://github.com/user-attachments/assets/8665de96-a1b8-424c-ba73-37614a9fff9d

# Installation

## macOS (Apple Silicon)
This environment was used for DynamicsNet evaluations.

1. Install [Conda](https://docs.conda.io/en/latest/) if not already
installed. We recommend using
[Miniforge](https://github.com/conda-forge/miniforge) as a Python environment manager.

2. Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/stanfordnmbl/DynamicsNet.git
cd DynamicsNet
```

3. Create and activate the Conda environment:

```bash
conda env create -f environments/environment.yml
conda activate dynamicsnet-env
```
All commands below should be run from the root of the DynamicsNet repository with the `dynamicsnet-env` Conda environment activated.

## Linux
Installation instructions for DynamicsNet: *Coming Soon*

This environment was used for DynamicsNet GPU training on the [Stanford Sherlock High-Performance Computing cluster](https://www.sherlock.stanford.edu/) (RRID:SCR_026161) and for some evaluations. See Supplementary Note 4 of the Supplementary Materials (link on [project page](https://janellekaneda.github.io/DynamicsNet-project-page/)) for additional software/hardware details.


# **Quick Start:** Running Inference with the Trained DynamicsNet Model

This example walks through running inference for a given motion trial (OpenSim format) on the trained DynamicsNet model.

## Download the model
Download the main DynamicsNet model checkpoint from
[our Zenodo repository](https://doi.org/10.5281/zenodo.24854317) and extract it into
`trained_model_checkpoints/`.

The expected directory structure is:

```text
DynamicsNet/        # cloned repository
├── trained_model_checkpoints/
│   └── dynamicsnet_main/
│       └── gnn/
│           └── earlystop_checkpoint.pt
```

## Prepare input data
**DynamicsNet takes as input:**
- participant's **scaled OpenSim skeletal model (`.osim`)**
  - should contain the degrees of freedom listed in [AddBiomechanicsDatasetSkeletonNames.py](src/data/AddBiomechanicsDatasetSkeletonNames.py)
- OpenSim **inverse kinematics file (`.mot`)**
- the trial's **"activity" type** (determines input feature filtering cutoff frequency)
  - Preset options are: `'transition_stop', 'sit-to-stand', 'transition_start', 'walking_ramp', 'jump_squatjump', 'running_treadmill', 'running', 'lunge', 'squat', 'jump_dropjump', 'standing', 'walking_treadmill', 'walking_overground', 'walking', 'stairs_descent', 'jump', 'standing_singlesupport', 'stairs_climb', 'stairs', 'other'`. Activity-specific filtering frequencies are defined in `CUTOFF_FREQS_LOOKUP` in [`src/data/helpers.py`](src/data/helpers.py)
  - You can also adjust the filtering settings using the `eval-osim` arguments.

> [!NOTE]
> If you are evaluating a **treadmill** trial, be sure to include `treadmill` in the activity type and add the flag `--adjust-treadmill` to the `eval-osim` command below.

Example input data from our manuscript case studies are in [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317).

## Run inference
Update the paths and activity type below to match your input data, and run the following command:
```bash
IK_PATH="/path/to/kinematics.mot"
OSIM_MODEL_PATH="/path/to/model.osim"
OUTPUT_DIR="predictions/"
TRIAL_NAME="trial_name"
ACTIVITY="walking"

mkdir -p "$OUTPUT_DIR"

python3 src/main.py eval-osim \
    --full-ik-path "$IK_PATH" \
    --osim-model-path "$OSIM_MODEL_PATH" \
    --report-basedir "$OUTPUT_DIR" \
    --trial-name "$TRIAL_NAME" \
    --activity-type "$ACTIVITY" \
    --device cpu \
    --checkpoint-dir trained_model_checkpoints/dynamicsnet_main \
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
    --prepend \
    --plot-preds
```

Run:
```bash
python src/main.py eval-osim --help
```
For more information on the input options and requirements.

## Expected outputs
- The predicted ground reaction forces, centers of pressure, and free torques are saved in the specified output directory in a CSV file (`<trial_name>_pred_world.csv`).
- `pred_<trial_name>_ID_results.sto` contains inverse dynamics results using DynamicsNet predictions. 
- The `--plot-preds` flag generates plots of the model's predictions.

# Dataset

We performed a series of data processing and cleaning steps on the [original AddBiomechanics Dataset](https://addbiomechanics.org/download_data.html) to create a curated version of the dataset for DynamicsNet's development, available in [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317).

**📕 See the [Data Processing and Cleaning page](docs/data_processing_cleaning.md)** for more details about the dataset curation steps.

**To try feature computation and model training:**

1. Download `dynamicsnet_{train,dev,test}.zip` from [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317) and place the folders with the following structure below.

2. Download `Geometry.zip` from [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317) and place the `Geometry` folder in this repository.

```text
DynamicsNet/        # cloned repository
├── trained_model_checkpoints/
│   └── dynamicsnet_main/
│       └── gnn/
│           └── earlystop_checkpoint.pt
├── Geometry/
└── dynamicsnet_refined_addb_dataset/
    ├── train/
    ├── dev/
    └── test/
```

## Computing DynamicsNet Input Features

We calculated DynamicsNet input and output features using `precompute_features.py`, stored in .h5 files for each participant in the refined AddBiomechanics Dataset. These .h5 files were distributed in [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317).

If you downloaded the data, you can skip this step. Otherwise, running the following command will overwrite the existing .h5 files.

```bash
DATA_PATH="dynamicsnet_refined_addb_dataset/"

python3 src/main.py precompute-features \
    --datadir "$DATA_PATH" \
    --geodir Geometry/ \
    --data-source b3d \
    --ref-frame root \
    --regen-osim-file \
    --adjust-treadmill \
    --save-transformation-matrices
```

**You can also run this script using OpenSim-format files (`.mot`) on your own dataset. .b3d format files are *NOT* required for training.** 

The OpenSim-format preprocessing workflow requires paired kinematics
and ground reaction force files, along with the associated scaled subject
models and metadata.

Run:
```bash
python src/main.py precompute-features --help
```
For more information on OpenSim-format inputs and requirements, as well as the complete list of input options.


# Model Training

Released model checkpoints in [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317) include:

| Model | Description |
| --- | --- |
| DynamicsNet | Main model trained across diverse activities |
| Leave-one-activity-out models | Models trained with individual activities held out |
| Comparison models | "Baseline" neural network architectures |

## Weights & Biases tracking
We used [Weights & Biases](https://wandb.ai/site/) for experiment tracking. To train with Weights & Biases, fill out the `WANDB_DIR`, `WANDB_ENTITY`, and `WANDB_PROJECT` information below after creating an account. If not training with Weights & Biases, use `""` for these `WANDB` arguments and add the flag `--no-wandb` to the below command.

## GPU training
To enable GPU training on a CUDA-compatible GPU, replace
`--device cpu` with `--device gpu` in the command below.

To verify CUDA availability in your Python environment, run:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

The default is using CPU. To explicitly run training on CPU, specify `--device cpu` as included below.

## Training command

**📕 See the [Model Training and Evaluation page](docs/model_training_evaluation.md)** for the full list of `train` commands for all trained models in our manuscript.

To try training DynamicsNet on the refined AddBiomechanics Dataset yourself, update the paths and run the command below.

**Be sure to use a new checkpoint directory when training a model from scratch.**

```bash
DATA_PATH="dynamicsnet_refined_addb_dataset/"
CHECKPOINT_DIR="checkpoints/"
WANDB_DIR="path/to/wandb_outputs/"
WANDB_ENTITY="wandb_account_id"
WANDB_PROJECT="wandb_project_name"

python3 src/main.py train \
    --dataset-home "$DATA_PATH" \
    --checkpoint-dir "$CHECKPOINT_DIR" \
    --wandb-dir "$WANDB_DIR" \
    --wandb-entity "$WANDB_ENTITY" \
    --wandb-project "$WANDB_PROJECT" \
    --geometry-folder Geometry/ \
    --model-type gnn \
    --loss-type reg-and-class-offset-min \
    --learning-rate 0.0001 \
    --opt-type adam \
    --epochs 100 \
    --stride 1 \
    --output-data-format last_frame \
    --device cpu \
    --batch-size 512 \
    --data-loading-workers 0 \
    --loss_term_weights "{\"force_loss\": 1.0, \"cop_loss\": 100.0, \"moment_loss\": 1.0, \"origin_moment_loss\": 1.0, \"contact_loss\": 1.0, \"force_offset_loss\": 0, \"phys_consistency_loss\": 0, \"tau_loss\": 0}" \
    --ref-frame root \
    --com-physics-as-inputs \
    --wbam-as-inputs \
    --zmp-as-inputs \
    --std-output-size 64 \
    --hidden-dims 64 128 256 \
    --cop-frame body \
    --use-activity-sampler \
    --gnn-add-lstm \
    --early-stopping-patience 10 \
    --early-stopping-min-delta 0.01 \
    --gnn-adaptive \
    --mask-zmp-feats \
    --dataset-window-method exclude_first_two_last
```

Run:
```bash
python src/main.py train --help
```
For more information on the input options and requirements.

> [!NOTE]
> Despite setting random seeds, training DynamicsNet with the same configurations and on the same dataset may yield slightly different evaluation results due to nondeterministic operations. We share our trained model checkpoints in [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317) to facilitate reproducing our paper results.

## Training with your own data

Ensure the dataset folder/file structure follows the one in `dynamicsnet_train.zip` in [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317). See the [Computing DynamicsNet Input Features](#computing-dynamicsnet-input-features) section for preparing your training data.


# Evaluation on the Refined AddBiomechanics Dataset

**📕 See the [Model Training and Evaluation page](docs/model_training_evaluation.md)** for the full list of `analyze` commands used to evaluate all trained models in our manuscript.

To evaluate the trained DynamicsNet model on the refined AddBiomechanics Dataset, update the paths below and run the following command:

```bash
CHECKPOINT_DIR="trained_model_checkpoints/dynamicsnet_main/"
DATA_PATH="dynamicsnet_refined_addb_dataset"
REPORT_DIR="path/to/output_files/"      # where to store output analysis files
WANDB_RUN_NAME="dynamicsnet_main"       # insert name of model folder; do not need wandb account, only used as an identifier

python3 src/main.py analyze \
    --device cpu \
    --geometry-folder Geometry/ \
    --checkpoint-dir "$CHECKPOINT_DIR" \
    --dataset-home "$DATA_PATH" \
    --report-basedir "$REPORT_DIR" \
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
    --wandb-run-name "$WANDB_RUN_NAME"
```
## Additional `analyze` flags
- As with [GPU training](#gpu-training), you can enable GPU evaluation using `--device gpu`.
- You can report results in the `root` or `world` reference frame using `--outputs-ref-frame`. `--yaw-only-root-frame` is only available with `--outputs-ref-frame root`.

Run:
```bash
python src/main.py analyze --help
```
For more information on the input options and requirements.


# Reproducing Paper Results
All scripts to reproduce our paper figures and tables are in `src/results/`.
Associated data, models, and results files are in [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317).

**📕 See the [Reproducing Paper Results page](docs/reproduce_paper_results.md)** for more detailed instructions on how to reproduce our paper results.


# LICENSE

## Software
DynamicsNet source code is licensed for **noncommercial use** under the
[PolyForm Noncommercial License 1.0.0](LICENSE).

DynamicsNet builds upon [InferBiomechanics](https://github.com/keenon/InferBiomechanics).
The inherited InferBiomechanics code retains its original
[MIT License](LICENSE-INFERBIOMECHANICS).

## Data and Trained Models
The trained model checkpoints, original contributions to the refined AddBiomechanics Dataset, model predictions, and analysis results are licensed for **noncommercial use** under the [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).

The underlying AddBiomechanics Dataset retains the original
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
license. Other third-party materials retain their respective
original licensing terms.

See the `README` in [our Zenodo repository](https://doi.org/10.5281/zenodo.24854317) for more licensing, attribution, and data provenance information.

***For commercial licensing inquiries, please contact the authors.***


# Acknowledgements
- This work was supported in part by the Joe and Clara Tsai Foundation through the [Wu Tsai Human Performance Alliance at Stanford University](https://humanperformance.stanford.edu/); in part by the [Center for Foundational Artificial Intelligence for Rehabilitation (the FAIR Center)](https://faircenter.stanford.edu/) under NIH Grant Number P50HD118632; in part by the [Mobilize Center](https://mobilize.stanford.edu/) under NIH Grant Number P41EB027060; in part by the [Stanford Graduate Fellowship in Science & Engineering](https://vpge.stanford.edu/fellowships-funding/sgf); in part by the [Siebel Scholars Foundation](https://www.siebelscholars.com/); and in part by the [National Institute on Aging of the National Institutes of Health](https://www.nia.nih.gov/) under Award Number R21AG098217.

- This work builds upon [the InferBiomechanics repository](https://github.com/keenon/InferBiomechanics) (associated with [the original AddBiomechanics Dataset](https://addbiomechanics.org/download_data.html)).

- This work uses [OpenSim](https://simtk.org/projects/opensim) and [nimblephysics](https://nimblephysics.org/).

- ChatGPT (OpenAI) was used to assist with code development, debugging, and documentation.


# Citation
We invite you to cite our [bioRxiv preprint](https://doi.org/10.64898/2026.12.05.771653) and [Zenodo repository](https://doi.org/10.5281/zenodo.24854317) containing trained models, data, and results:

```bibtex
@article{kaneda2026dynamicsnet,
  title   = {DynamicsNet: A generalizable neural network for estimating human motion dynamics from kinematics across daily and athletic activities},
  author  = {Kaneda, Janelle M. and Uhlrich, Scott D. and Bianco, Nicholas A. and Tan, Tian and Delp, Scott L. and Hicks, Jennifer L.},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.05.771653},
  url     = {https://doi.org/10.64898/2026.12.05.771653}
}
```

```bibtex
@misc{kaneda2026dynamicsnet_data,
  author    = {Kaneda, Janelle and Uhlrich, Scott and Bianco, Nicholas and Tan, Tian and Delp, Scott and Hicks, Jennifer},
  title     = {Datasets, Models, and Results for DynamicsNet: A generalizable neural network for estimating human motion dynamics from kinematics across daily and athletic activities},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0},
  doi       = {10.5281/zenodo.24854317},
  url       = {https://doi.org/10.5281/zenodo.24854317}
}
```
