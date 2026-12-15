[← Back to README](../README.md)

# Model Training and Evaluation


## Full Train and Analyze Commands
These commands use `gpu` for model training and evaluation.

### Main DynamicsNet Model
```bash
python3 src/main.py train --checkpoint-dir "trained_model_checkpoints/dynamicsnet_main" --model-type gnn --loss-type reg-and-class-offset-min --geometry-folder Geometry/ --learning-rate 0.0001 --opt-type adam --epochs 100 --stride 1 --output-data-format last_frame --device gpu --batch-size 512 --data-loading-workers 0 --wandb-dir wandb/ --loss_term_weights "{\"force_loss\": 1.0, \"cop_loss\": 100.0, \"moment_loss\": 1.0, \"origin_moment_loss\": 1.0, \"contact_loss\": 1.0, \"force_offset_loss\": 0, \"phys_consistency_loss\": 0, \"tau_loss\": 0}" --ref-frame root --com-physics-as-inputs --wbam-as-inputs --zmp-as-inputs --std-output-size 64 --hidden-dims 64 128 256 --cop-frame body --dataset-home dynamicsnet_refined_addb_dataset/ --use-activity-sampler --gnn-add-lstm --early-stopping-patience 10 --early-stopping-min-delta 0.01 --gnn-adaptive --mask-zmp-feats --dataset-window-method exclude_first_two_last
```
```bash
python3 src/main.py analyze --device gpu --geometry-folder Geometry/ --checkpoint-dir "trained_model_checkpoints/dynamicsnet_main" --dataset-home dynamicsnet_refined_addb_dataset/ --report-basedir results_data/addb --model-type gnn --batch-size 512 --stride 1 --output-data-format last_frame --hidden-dims 64 128 256 --std-output-size 64 --ref-frame root --cop-frame body --com-physics-as-inputs --wbam-as-inputs --zmp-as-inputs --gnn-add-lstm --gnn-adaptive --mask-zmp-feats --outputs-ref-frame root --yaw-only-root-frame --wandb-run-name dynamicsnet_main
```

### Cross Validation Models (with physics-based features)
Change `ACTIVITY` to one of the six held-out activities: 'running', 'squat', 'stairs', 'jump', 'lunge', 'standing', 'other'

```bash
ACTIVITY="running"

python3 src/main.py train --checkpoint-dir "trained_model_checkpoints/heldout_${ACTIVITY}" --model-type gnn --loss-type reg-and-class-offset-min --geometry-folder Geometry/ --learning-rate 0.0001 --opt-type adam --epochs 100 --stride 1 --output-data-format last_frame --device gpu --batch-size 512 --data-loading-workers 0 --wandb-dir wandb/ --loss_term_weights "{\"force_loss\": 1.0, \"cop_loss\": 100.0, \"moment_loss\": 1.0, \"origin_moment_loss\": 1.0, \"contact_loss\": 1.0, \"force_offset_loss\": 0, \"phys_consistency_loss\": 0, \"tau_loss\": 0}" --ref-frame root --com-physics-as-inputs --wbam-as-inputs --zmp-as-inputs --std-output-size 64 --hidden-dims 64 128 256 --cop-frame body --dataset-home dynamicsnet_refined_addb_dataset/ --use-activity-sampler --gnn-add-lstm --early-stopping-patience 10 --early-stopping-min-delta 0.01 --gnn-adaptive --mask-zmp-feats --dataset-window-method exclude_first_two_last --leave-out-activity "$ACTIVITY"
```
```bash
ACTIVITY="running"

python3 src/main.py analyze --device gpu --geometry-folder Geometry/ --checkpoint-dir "trained_model_checkpoints/heldout_${ACTIVITY}" --dataset-home dynamicsnet_refined_addb_dataset/ --report-basedir results_data/addb --model-type gnn --batch-size 512 --stride 1 --output-data-format last_frame --hidden-dims 64 128 256 --std-output-size 64 --ref-frame root --cop-frame body --com-physics-as-inputs --wbam-as-inputs --zmp-as-inputs --gnn-add-lstm --gnn-adaptive --mask-zmp-feats --outputs-ref-frame root --yaw-only-root-frame --wandb-run-name "heldout_${ACTIVITY}"
```

### Cross Validation Models (without physics-based features)
Change `ACTIVITY` to one of the six held-out activities: 'running', 'squat', 'stairs', 'jump', 'lunge', 'standing', 'other'

```bash
ACTIVITY="running"

python3 src/main.py train --checkpoint-dir "trained_model_checkpoints/heldout_${ACTIVITY}_no_phys" --model-type gnn --loss-type reg-and-class-offset-min --geometry-folder Geometry/ --learning-rate 0.0001 --opt-type adam --epochs 100 --stride 1 --output-data-format last_frame --device gpu --batch-size 512 --data-loading-workers 0 --wandb-dir wandb/ --loss_term_weights "{\"force_loss\": 1.0, \"cop_loss\": 100.0, \"moment_loss\": 1.0, \"origin_moment_loss\": 1.0, \"contact_loss\": 1.0, \"force_offset_loss\": 0, \"phys_consistency_loss\": 0, \"tau_loss\": 0}" --ref-frame root --std-output-size 64 --hidden-dims 64 128 256 --cop-frame body --dataset-home dynamicsnet_refined_addb_dataset/ --use-activity-sampler --gnn-add-lstm --early-stopping-patience 10 --early-stopping-min-delta 0.01 --gnn-adaptive --mask-zmp-feats --dataset-window-method exclude_first_two_last --leave-out-activity "$ACTIVITY"
```
```bash
ACTIVITY="running"

python3 src/main.py analyze --device gpu --geometry-folder Geometry/ --checkpoint-dir "trained_model_checkpoints/heldout_${ACTIVITY}_no_phys" --dataset-home dynamicsnet_refined_addb_dataset/ --report-basedir results_data/addb --model-type gnn --batch-size 512 --stride 1 --output-data-format last_frame --hidden-dims 64 128 256 --std-output-size 64 --ref-frame root --cop-frame body --com-physics-as-inputs --wbam-as-inputs --zmp-as-inputs --gnn-add-lstm --gnn-adaptive --mask-zmp-feats --outputs-ref-frame root --yaw-only-root-frame --wandb-run-name "heldout_${ACTIVITY}_no_phys"
```

### Baseline Comparison Models

#### Baseline ST-GCN
```bash
python3 src/main.py train --checkpoint-dir "trained_model_checkpoints/baseline_gnn" --loss-type reg-and-class-offset-min --geometry-folder Geometry/ --learning-rate 0.0001 --opt-type adam --epochs 100 --stride 1 --output-data-format last_frame --device gpu --batch-size 512 --data-loading-workers 0 --wandb-dir wandb/ --model-type gnn --loss_term_weights "{\"force_loss\": 1.0, \"cop_loss\": 100.0, \"moment_loss\": 1.0, \"origin_moment_loss\": 1.0, \"contact_loss\": 1.0, \"force_offset_loss\": 0, \"phys_consistency_loss\": 0, \"tau_loss\": 0}" --ref-frame root --std-output-size 64 --hidden-dims 64 128 256 --cop-frame body --dataset-home dynamicsnet_refined_addb_dataset/ --not-constrain-cop --not-predict-contact --early-stopping-patience 10 --early-stopping-min-delta 0.01 --dataset-window-method exclude_first_two_last
```
```bash
python3 src/main.py analyze --geometry-folder Geometry/ --stride 1 --output-data-format last_frame --batch-size 512 --report-basedir results_data/addb --device gpu --dataset-home dynamicsnet_refined_addb_dataset/ --model-type gnn --hidden-dims 64 128 256 --std-output-size 64 --cop-frame body --ref-frame root --not-constrain-cop --not-predict-contact --outputs-ref-frame root --yaw-only-root-frame --checkpoint-dir "trained_model_checkpoints/baseline_gnn" --wandb-run-name baseline_gnn
```

#### Baseline LSTM
```bash
python3 src/main.py train --checkpoint-dir "trained_model_checkpoints/lstm" --loss-type reg-and-class-offset-min --geometry-folder Geometry/ --learning-rate 0.0001 --opt-type adam --epochs 100 --stride 1 --output-data-format last_frame --device gpu --batch-size 512 --data-loading-workers 0 --wandb-dir wandb/ --model-type lstm --dataset-home dynamicsnet_refined_addb_dataset/ --loss_term_weights "{\"force_loss\": 1.0, \"cop_loss\": 100.0, \"moment_loss\": 1.0, \"origin_moment_loss\": 1.0, \"contact_loss\": 0, \"force_offset_loss\": 0, \"phys_consistency_loss\": 0, \"tau_loss\": 0}" --hidden-dims 256 256 --ref-frame root --not-constrain-cop --not-predict-contact --cop-frame body --early-stopping-patience 10 --early-stopping-min-delta 0.01 --dataset-window-method exclude_first_two_last
```
```bash
python3 src/main.py analyze --geometry-folder Geometry/ --stride 1 --output-data-format last_frame --batch-size 512 --report-basedir results_data/addb --device gpu --dataset-home dynamicsnet_refined_addb_dataset/ --model-type lstm --hidden-dims 256 256 --cop-frame body --ref-frame root --not-constrain-cop --not-predict-contact --outputs-ref-frame root --yaw-only-root-frame  --checkpoint-dir "trained_model_checkpoints/lstm" --wandb-run-name lstm
```


#### Baseline GroundLinkNet
```bash
python3 src/main.py train --checkpoint-dir "trained_model_checkpoints/groundlink" --loss-type reg-and-class-offset-min --geometry-folder Geometry/ --learning-rate 0.0001 --opt-type adam --epochs 100 --stride 1 --output-data-format last_frame --device gpu --batch-size 512 --data-loading-workers 0 --wandb-dir wandb/ --model-type groundlink --dataset-home dynamicsnet_refined_addb_dataset/ --loss_term_weights "{\"force_loss\": 1.0, \"cop_loss\": 100.0, \"moment_loss\": 1.0, \"origin_moment_loss\": 1.0, \"contact_loss\": 0, \"force_offset_loss\": 0, \"phys_consistency_loss\": 0, \"tau_loss\": 0}" --ref-frame root --cop-frame body --early-stopping-patience 10 --early-stopping-min-delta 0.01 --dataset-window-method exclude_first_two_last
```
```bash
python3 src/main.py analyze --device gpu --geometry-folder Geometry/ --checkpoint-dir "trained_model_checkpoints/groundlink" --dataset-home dynamicsnet_refined_addb_dataset/ --report-basedir results_data/addb --model-type groundlink --batch-size 512 --stride 1 --output-data-format last_frame --ref-frame root --cop-frame body --outputs-ref-frame root --yaw-only-root-frame --wandb-run-name "groundlink"
```

#### Baseline FeedForward (MLP)
```bash
python3 src/main.py train --checkpoint-dir "trained_model_checkpoints/feedforward" --loss-type reg-and-class-offset-min --geometry-folder Geometry/ --learning-rate 0.0001 --opt-type adam --epochs 100 --stride 1 --output-data-format last_frame --device gpu --batch-size 512 --data-loading-workers 0 --wandb-dir wandb/ --model-type feedforward-reg-and-class --hidden-dims 512 256 --dataset-home dynamicsnet_refined_addb_dataset/ --loss_term_weights "{\"force_loss\": 1.0, \"cop_loss\": 100.0, \"moment_loss\": 1.0, \"origin_moment_loss\": 1.0, \"contact_loss\": 0, \"force_offset_loss\": 0, \"phys_consistency_loss\": 0, \"tau_loss\": 0}" --ref-frame root --not-constrain-cop --not-predict-contact --cop-frame body --early-stopping-patience 10 --early-stopping-min-delta 0.01 --dataset-window-method exclude_first_two_last
```
```bash
python3 src/main.py analyze --geometry-folder Geometry/ --stride 1 --output-data-format last_frame --batch-size 512 --report-basedir results_data/addb --device gpu --dataset-home dynamicsnet_refined_addb_dataset/ --model-type feedforward-reg-and-class --hidden-dims 512 256 --cop-frame body --ref-frame root --not-constrain-cop --not-predict-contact --outputs-ref-frame root --yaw-only-root-frame --checkpoint-dir "trained_model_checkpoints/feedforward" --wandb-run-name feedforward
``` 

#### Baseline TCN
```bash
python3 src/main.py train --checkpoint-dir "trained_model_checkpoints/tcn" --loss-type reg-and-class-offset-min --geometry-folder Geometry/ --learning-rate 0.0001 --opt-type adam --epochs 100 --stride 1 --output-data-format last_frame --device gpu --batch-size 512 --data-loading-workers 0 --wandb-dir wandb/ --model-type tcn --dataset-home dynamicsnet_refined_addb_dataset/ --loss_term_weights "{\"force_loss\": 1.0, \"cop_loss\": 100.0, \"moment_loss\": 1.0, \"origin_moment_loss\": 1.0, \"contact_loss\": 0, \"force_offset_loss\": 0, \"phys_consistency_loss\": 0, \"tau_loss\": 0}" --ref-frame root --not-constrain-cop --not-predict-contact --cop-frame body --hidden-dims 64 128 256 256 --early-stopping-patience 10 --early-stopping-min-delta 0.01 --dataset-window-method exclude_first_two_last
```
```bash
python3 src/main.py analyze --geometry-folder Geometry/ --stride 1 --output-data-format last_frame --batch-size 512 --report-basedir results_data/addb --device gpu --dataset-home dynamicsnet_refined_addb_dataset/ --model-type lstm --hidden-dims 256 256 --cop-frame body --ref-frame root --not-constrain-cop --not-predict-contact --outputs-ref-frame root --yaw-only-root-frame --checkpoint-dir "trained_model_checkpoints/tcn" --wandb-run-name tcn
```

### Activity Imbalance Ablation Model
```bash
python3 src/main.py train --checkpoint-dir "trained_model_checkpoints/activity_imbalance_ablation" --model-type gnn --loss-type reg-and-class-offset-min --geometry-folder Geometry/ --learning-rate 0.0001 --opt-type adam --epochs 100 --stride 1 --output-data-format last_frame --device gpu --batch-size 512 --data-loading-workers 0 --wandb-dir wandb/ --loss_term_weights "{\"force_loss\": 1.0, \"cop_loss\": 100.0, \"moment_loss\": 1.0, \"origin_moment_loss\": 1.0, \"contact_loss\": 1.0, \"force_offset_loss\": 0, \"phys_consistency_loss\": 0, \"tau_loss\": 0}" --ref-frame root --com-physics-as-inputs --wbam-as-inputs --zmp-as-inputs --std-output-size 64 --hidden-dims 64 128 256 --cop-frame body --dataset-home dynamicsnet_refined_addb_dataset/ --gnn-add-lstm --early-stopping-patience 10 --early-stopping-min-delta 0.01 --gnn-adaptive --mask-zmp-feats --dataset-window-method exclude_first_two_last
```
```bash
python3 src/main.py analyze --device gpu --geometry-folder Geometry/ --checkpoint-dir "trained_model_checkpoints/activity_imbalance_ablation" --dataset-home dynamicsnet_refined_addb_dataset/ --report-basedir results_data/addb --model-type gnn --batch-size 512 --stride 1 --output-data-format last_frame --hidden-dims 64 128 256 --std-output-size 64 --ref-frame root --cop-frame body --com-physics-as-inputs --wbam-as-inputs --zmp-as-inputs --gnn-add-lstm --gnn-adaptive --mask-zmp-feats --outputs-ref-frame root --yaw-only-root-frame --wandb-run-name activity_imbalance_ablation
```


## Model development experiments and hyperparameter tuning

**Note on development dataset:**

* OpenCap validation dataset subject9 and a medial thrust gait trial from the Grand Challenge (Fregly 2012) dataset were used as development set data during early model development; however, these trials were not used for final model hyperparameter tuning, and thus remained completely held-out in the final case study evaluations.

*Tables below were adapted from ChatGPT based on input experiment log*

### Hyperparameters and model components evaluated for main graph convolutional network architecture

| Category | Experiment / hyperparameter | Values or alternatives tested |
| ----- | ----- | ----- |
| **Graph architecture** | Adaptive graph connections | off, on |
|  | Dropout | 0, 0.1 |
|  | Intermediate supervision (predicting body accelerations as intermediate outputs) | off, on |
| **Temporal modeling** | Post-GNN LSTM | off, on |
|  | Post-GNN LSTM hidden size | 256, 1024 |
|  | LSTM placement | per-node vs. after node pooling |
| **Physics / output formulation** | CoP loss weight | 1, 100 |
|  | ZMP residual graph assignment | toe nodes vs. heel nodes |
|  | ZMP feature masking | off, on |
| **Training procedure** | Early-stopping patience | 5, 10, plus default setting |
|  | Early-stopping minimum improvement | 0.03, 0.01, plus default setting |
| **Training-data formulation** | Activity sampler | on, off |
|  | Activity-imbalance weighting | on, off |

### Experiment summary for model development before main graph convolutional network architecture

#### Model architecture and size

| Experiment dimension | Values / alternatives explored |
| ----- | ----- |
| **Model architecture family** | Feedforward/MLP, autoregressive models, Transformer, LSTM, SPL-style models, GroundLink, TCN, preliminary GNNs |
| **Feedforward hidden-layer configurations** | \[256,256\], \[256,1024\], \[1024,256\], \[1024,1024\], \[512,512\], \[1024×3\], \[1024×4\], \[1024×5\], \[256×5\] |
| **Autoregressive history length** | 10, 25 frames |
| **SPL / node hidden width** | 128, 256, 512, 1024 |
| **Standardized SPL output / latent size** | 30, 32, 64, 128, 256, 1024 |
| **LSTM hidden size** | 128, 256, 512, 1024 |
| **TCN kernel size** | 4, 8 |
| **TCN depth** | 1, 4 layers |
| **Preliminary graph architecture** | GCNConv, GConvGRU, AAGCN |
| **Preliminary AAGCN standardized input size** | 16, 64 |
| **Preliminary AAGCN adaptive graph** | False, True |

#### Training optimization parameters

| Experiment dimension | Values / alternatives explored |
| ----- | ----- |
| **Optimizer** | Adam, RMSprop, SGD, Adadelta |
| **Learning rate** | $1{0}^{-4},1{0}^{-3},1{0}^{-2}$ |
| **Maximum training epochs** | 5, 10, 20, 50, 100 |
| **Early-stopping patience** | 5, 10, 15 epochs |
| **Early-stopping minimum improvement / tolerance** | 0.01, 2, 3 |
| **Dropout** | 0 / none, 0.1, 0.5 |
| **Normalization** | none, batch normalization, layer normalization |
| **Normalization placement** | Input only, output only, input \+ output |
| **Network activation** | ReLU, tanh |

#### Input features

| Experiment dimension | Values / alternatives explored |
| ----- | ----- |
| **Center of mass (COM) features** | COM position and/or COM acceleration |
| **Whole body angular momentum** | Excluded vs included |
| **Zero moment point features** | Excluded vs included |
| **Reference frame** | world vs. root |
| **Joint kinematic derivatives** | Joint position (angle) only vs. position \+ velocity \+ acceleration |
| **Kinematic/physics-feature filtering** | Activity-specific acceleration filtering |

#### Output features and loss terms

| Experiment dimension | Values / alternatives explored |
| ----- | ----- |
| **GRF/GRM output scaling** | Direct regression; element-wise sigmoid on force \+ moment; element-wise sigmoid on force only; learned force scaling per foot; learned force scaling per coordinate/foot |
| **GRF/GRM decomposition** | Direct prediction vs. total-load \+ left/right distribution formulations |
| **Total-load architecture** | Shared vs. separate GRF/GRM models; MLP vs. LSTM total-load components |
| **Force-offset formulation** | Direct GRF prediction vs. predicting an offset from COM-acceleration-derived force |
| **CoP preprocessing** | Raw/unfiltered approaches; Butterworth filtering; pooling/smoothing alternatives |
| **CoP filtering cutoff experiments** | Included comparisons such as 30 Hz vs 5 Hz |
| **CoP reference frame** | Body/foot frame vs. root frame |
| **CoP origin** | Absolute CoP vs. ankle-relative CoP |
| **CoP constraint / parameterization** | Unconstrained; box-constrained; multiple tanh-based scale/range/offset formulations |
| **Physical-consistency loss** | Off vs. on |
| **Force-offset loss** | Off vs. on |
| **Joint-moment ($\tau$) supervision weight** | 0.001, 0.01, 0.1 |
| **Intermediate-supervision weight** | 0.1, 100, 1000 |
| **Contact classification** | Off vs. on |
| **Use of predicted contact** | No prediction masking/scaling vs. using predicted contact to scale or mask outputs and/or regression losses |
| **Output temporal format** | Last frame, all frames |

### Activity-type balancing

* We evaluated using loss term weights to upweight underrepresented activities, and also an activity-balance sampler that upsampled underrepresented activities. We found the latter resulted in more stable model training.  
* We grouped walking types separately (e.g., `overground`, `ramp`, `treadmill`) in order to help upweight overground walking, since in early experiments, DynamicsNet tended to erroneously predict zero force during mid-stance for overground walking trials.


## Converting AddBiomechanics outputs to OpenSim format for case studies

We used `src/misc_utils/file_management/write_h5_or_b3d_to_mot.py` to convert the Fregly 2012 and Santos 2017 .b3d files, “kinematics pass” data to OpenSim .mot format for Case Studies 2 and 3\. **NOTE** that the “Download Results, OpenSim Format” from the AddBiomechanics tool downloads the “last pass” data (i.e., typically the “dynamics pass” that uses force plate measurements for fitting), so we implemented this script to convert “kinematics pass” data to .mot format.