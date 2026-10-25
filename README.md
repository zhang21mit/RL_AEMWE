# Dynamic trajectory optimization for AEM water electrolyzers

Code, experimental data, trained models and simulation results accompanying our study accepted in **Nature Chemical Engineering**. The final article title and DOI will be added when available.

This repository studies how operating history affects anion-exchange membrane water electrolyzers (AEMWEs). It combines a physics-informed hybrid neural voltage predictor with model-based, value-based reinforcement learning for **offline trajectory optimization**. The objective balances hydrogen production, electricity cost and degradation.

## Workflow and scope

1. Fit a voltage predictor to experimental operating trajectories, including aging, transient voltage responses and low-current relaxation.
2. Keep the predictor fixed and use it as the simulator for value-function learning.
3. Simulate operating trajectories and update a shared, bin-based value table from their discounted rewards. Use the updated table to improve subsequent action choices.
4. Construct a current-density and ramp-duration schedule for a specified electricity-price record. Fix that schedule before experimental deployment.

The baseline value table depends on one cumulative degradation variable, `tau`. The multidimensional study adds time, price and operating-history variables. These are tabulated value functions, not neural value networks. The experimental demonstration executes a schedule fixed in advance; it does not demonstrate an online adaptive feedback controller. Shifted versions of one price record are used during training, rather than independent market records.

## Installation

Use Python 3.9 or later. The core dependencies are PyTorch, NumPy, SciPy and Matplotlib. Run the commands below from the repository root. A CUDA-capable GPU is recommended for full training; use a PyTorch build compatible with your hardware.

```bash
git clone https://github.com/zhang21mit/RL_AEMWE.git
cd RL_AEMWE
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead. The supplied predictor allows value-function experiments to run without retraining the voltage model.

## Repository contents

| Path | Contents |
| --- | --- |
| `Data/Benchmark/` | Fitted baseline voltage parameters, including `fitted_parameters.json` |
| `Data/Test_sequence/` | Experimental operating protocols |
| `Data/Raw_test_data/` | Raw experimental durability data |
| `Data/Processed_segments/` | Segmented trajectories used for voltage-model training |
| `cost_200h.txt` | Electricity-price record and cost-model schedule used by the simulator |
| `Electricity_cost_mapping.ipynb` | Electricity-cost model calculation |
| `train_IV.py` | Hybrid voltage-model training |
| `train_IV_CV.py` | Voltage-model cross-validation and fixed-test-trajectory ablations |
| `value_training.py` | Original one-variable value-function training and simulator |
| `value_training_ablation_multidimension.py` | A0–A3 table-based value-function comparison |
| `plot_value_ablation.py` | Reports and plots from saved ablation results |
| `scripts/run_lambda_tau_sensitivity.py` | Degradation-penalty sensitivity runs |
| `Results/Voltage predictor/` | Supplied `model.pt` and its `model_sota_config.json` configuration |
| `Results/Ablation study/` | Voltage-predictor ablation results |
| `Results/Value function/` | Archived one-variable runs with degradation penalties of 1200 and 2400 |
| `Results/Lambda_tau_sensitivity/` | Additional degradation-penalty sensitivity results |
| `Results/Value_function_ablation_A3_729_original_training/` | Completed A0–A3 study, configurations, checkpoints, tables and plots |

The electricity prices originate from ERCOT, 14–21 January 2024. New reproduction commands below use separate output directories to preserve the included results.

## Voltage-model training

The supplied checkpoint is the starting point for the value-function experiments. To train a new voltage predictor using the 14 training trajectories listed in `train_IV.py`, with no trajectory held out:

```bash
python train_IV.py --run-name voltage_model --output-dir Results/reproduction/voltage_model --device cuda --epochs 5000 --holdout-names ""
```

The archived predictor configuration records the settings used for the supplied checkpoint. Training again can produce different weights; using the supplied checkpoint keeps downstream comparisons on the same simulator.

To evaluate voltage-model variants while holding out the complete `CM_01` trajectory:

```bash
python train_IV_CV.py --fixed-test-name CM_01 --run-name Benchmark --output-dir Results/reproduction/voltage_ablation
python train_IV_CV.py --fixed-test-name CM_01 --disable-vcorr --run-name No_transient_voltage --output-dir Results/reproduction/voltage_ablation
python train_IV_CV.py --fixed-test-name CM_01 --no-low-current-gate --no-low-current-exp --run-name No_low_current_gate --output-dir Results/reproduction/voltage_ablation
python train_IV_CV.py --fixed-test-name CM_01 --disable-vcorr --no-low-current-gate --no-low-current-exp --run-name No_transient_No_low_current --output-dir Results/reproduction/voltage_ablation
```

Omitting `--fixed-test-name` runs the cross-validation fold plan defined in `train_IV_CV.py`.

### Corrected Figure 4B and 4D reproduction

`--disable-vcorr` now removes only the transient-voltage correction. Figure 4B retains gated low-current relaxation; Figure 4D disables both branches. The unchanged `1e-12` decay floor is represented as a device tensor to prevent zero-time MPS gradient failures.

The corrected B/D reference configuration uses 5000 epochs, seed 42, 14 training trajectories and the complete `CM_01` held-out trajectory, without test downsampling. The local reference runs use Apple M5/MPS with 32 GiB memory, Python 3.12.3, PyTorch 2.8.0 and NumPy 2.3.3. Figure 4A/C retain the existing archived runs. The runner and per-run configurations contain all training settings; source/input hashes and runtime versions record provenance.

```bash
python scripts/reproduce_figure4_bd.py --device mps --output-dir Results/reproduction/figure4_bd --dry-run
python scripts/reproduce_figure4_bd.py --device mps --output-dir Results/reproduction/figure4_bd
python scripts/reproduce_figure4_bd.py --device mps --output-dir Results/reproduction/figure4_bd --resume
```

Use `cuda` or `cpu` for other hardware; backend differences can change results. Dry-run checks inputs and prints settings. Resume uses compatible checkpoints saved every 100 epochs and preserves completed runs.

With the retained `gate_inference_only=True` setting, logged **training MSE** uses the ungated main branch and averages the trajectory-mini-batch MSE values. It excludes smoothness regularization and B's low-current auxiliary loss, whose weight remains 0.5. **Test MSE** evaluates the complete prediction on `CM_01` after each epoch, including B's low-current branch. Thus B's two curves use different prediction definitions. The best checkpoint and saved prediction overlay are selected using `CM_01` MSE, so this trajectory also serves for checkpoint selection.

## Original one-variable value-function training

```bash
python value_training.py \
  --run-name value_training_lambda1200 \
  --output-dir Results/reproduction/value_training_lambda1200 \
  --device cuda --epochs 20 --rollouts-per-epoch 30 \
  --gamma 0.99 --lambda-tau 1200 --roll-shift 80 \
  --tau-max 0.4 --tau-points 81 --integration-points 90 \
  --max-delta-i 0.4 --max-ramp-a-per-s 0.2 \
  --model-file "Results/Voltage predictor/model.pt" \
  --v0-file Data/Benchmark/fitted_parameters.json \
  --cost-file cost_200h.txt --checkpoint-every 1 --auto-resume
```

The training uses 20 epochs and 30 rollouts per epoch. The first epoch follows the cost-model schedule. Later epochs use the learned table when evaluating candidate current and ramp-duration actions. With the supplied price record, the training loop evaluates 799 decision steps of 15 minutes each. The reward and return definitions are implemented in `value_training.py`; `--lambda-tau` controls the degradation penalty.

## Multidimensional value-function study: A0–A3

All four variants share the simulator, reward definition and training budget. Their table inputs and resolutions differ:

| Variant | Command name | Value-table inputs | Bins per input | Total entries |
| --- | --- | --- | --- | ---: |
| A0 | `tau` | Degradation variable `tau` | 81 | 81 |
| A1 | `tau_time` | `tau`, decision index | 9 × 9 | 81 |
| A2 | `tau_time_price` | `tau`, decision index, electricity price | 9 × 3 × 3 | 81 |
| A3 | `full` | `tau`, decision index, electricity price, current, preceding ramp duration, preceding ramp starting current | 3 × 3 × 3 × 3 × 3 × 3 | 729 |

The decision index counts 15-minute operating steps. A3 uses six coordinates; the current and preceding ramp variables describe the simulator's history at a decision boundary. A3 has nine times as many table entries as A0–A2, so this is not a strictly equal-capacity comparison. Adding inputs also coarsens the resolution of each input.

The following command reproduces the saved study settings in a new directory:

```bash
python value_training_ablation_multidimension.py \
  --models tau tau_time tau_time_price full --seeds 42 \
  --output-dir Results/reproduction/value_ablation_A3_729 \
  --device cuda --epochs 20 --rollouts-per-epoch 30 \
  --gamma 0.99 --lambda-tau 1200 --roll-shift 80 \
  --tau-max 0.4 --tau-points 81 --integration-points 90 \
  --max-delta-i 0.4 --max-ramp-a-per-s 0.2 \
  --table-budget 81 --a3-table-budget 729 \
  --bins-a1 9 9 --bins-a2 9 3 3 --bins-a3 3 3 3 3 3 3 \
  --coarse-tau-bins 3 \
  --model-file "Results/Voltage predictor/model.pt" \
  --v0-file Data/Benchmark/fitted_parameters.json \
  --cost-file cost_200h.txt --checkpoint-every 1 --auto-resume
```

Add `--dry-run` to validate the configuration without starting training. `--auto-resume` resumes compatible checkpoints. Use the same output path and settings when resuming; the archived run manifest contains Colab-specific absolute paths, so use a new directory when reproducing it on another machine. Checkpoints in a temporary Colab runtime should also be copied to persistent storage.

For the saved A0–A3 study, the final schedule includes the 799 optimized steps and a final unchanged-current hold; the hold is excluded from training-return targets. After training, the script automatically generates schedule outcomes, a separate value-prediction diagnostic, compute measurements, CSV/TXT reports and PNG/PDF figures. The diagnostic fits separate tables to returns from a common bank of cost-model schedules and tests on withheld whole schedules. Its reference is the simulator-computed discounted return, not A0 and not experimental ground truth. It is distinct from evaluating the final optimized schedules.

To regenerate plots and reports from the included results without training:

```bash
python plot_value_ablation.py --output-dir Results/Value_function_ablation_A3_729_original_training
```

This updates the report files and `plots/` directory. Each run's saved manifest records configuration, input hashes and hardware. Training time is measured rather than inferred from table dimension.

## Degradation-penalty sensitivity

The sensitivity driver runs the additional penalty values 600, 900, 1500, 1800 and 2100 by default; the 1200 and 2400 reference runs are already archived.

```bash
python scripts/run_lambda_tau_sensitivity.py --output-dir Results/reproduction/lambda_tau_sensitivity --device cuda
```

Use `--lambdas` to select other values and `--dry-run` to inspect the planned commands. Each script exposes its available options through `--help`.

## Publication

The associated study has been accepted in **Nature Chemical Engineering**. Bibliographic details will be updated after publication.
