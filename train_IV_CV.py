# -*- coding: utf-8 -*-
"""
Leave-one-trajectory-out CV for NN kinetics + segment-stat correction model.

For N trajectories, run N folds:
  - Train on N-1 trajectories
  - Test on the held-out trajectory

Outputs:
  - Per-epoch average train/test MSE across folds
  - Log file and log-log curve in Results
"""

import json
import math
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_

from train_IV import (
    apply_linear_init,
    build_lr_scheduler,
    build_optimizer,
)
from train_IV import zero_last_linear_layer

from train_IV import (
    CurrentToKineticsNN,
    LowCurrentEventDecayNN,
    VoltageCorrectionNN,
    LOW_CURRENT_ABS_THRESHOLD,
    CURRENT_SCALE_TO_PHYSICAL,
    build_error_region_stats,
    evaluate_error_region_stats,
    load_traj,
    loss_function,
    normalize_correction_features,
    predict,
    set_random_seed,
)


DEFAULT_RUN_NAME = "nn_corrVolt_LOOCV_entry_xx"


def _fmt_tag_float(x):
    """
    Compact float formatting for filenames.
    Examples: 0.005 -> '0p005', 1e-4 -> '1em04'
    """
    s = f"{float(x):g}"
    return s.replace("-", "m").replace(".", "p")


def evaluate_mse(
    dataset, kinetics_model, corr_model, low_current_model=None, corr_scale=1.0
):
    loss_fn = nn.MSELoss()
    kinetics_was_training = kinetics_model.training
    corr_was_training = corr_model.training
    low_current_was_training = (
        low_current_model.training if low_current_model is not None else False
    )
    kinetics_model.eval()
    corr_model.eval()
    if low_current_model is not None:
        low_current_model.eval()
    with torch.no_grad():
        mse = 0.0
        for dp in dataset:
            v_pred = predict(
                dp["t"],
                dp["I"],
                dp["V0"],
                dp["corr_x"],
                dp.get("t_relative_raw", dp["corr_x"][:, 6]),
                kinetics_model,
                corr_model,
                low_current_model=low_current_model,
                corr_scale=corr_scale,
            )
            mse = mse + loss_fn(dp["V"], v_pred) / len(dataset)
    if kinetics_was_training:
        kinetics_model.train()
    if corr_was_training:
        corr_model.train()
    if low_current_was_training and low_current_model is not None:
        low_current_model.train()
    return float(mse)


def apply_corr_normalization(dataset, corr_mean, corr_std):
    for dp in dataset:
        dp["corr_x"] = (dp["corr_x"] - corr_mean) / corr_std


def _build_downsample_indices(num_points, factor, mode="start", keep_last=True, device=None):
    n = int(num_points)
    if n <= 0:
        return torch.zeros((0,), dtype=torch.long, device=device)

    k = int(factor)
    if k <= 1:
        return torch.arange(n, dtype=torch.long, device=device)

    mode_norm = str(mode).strip().lower()
    if mode_norm not in {"start", "center", "end"}:
        raise ValueError(
            "test_downsample_mode must be one of: start, center, end."
        )

    block_starts = torch.arange(0, n, k, dtype=torch.long, device=device)
    if mode_norm == "start":
        idx = block_starts
    elif mode_norm == "center":
        idx = torch.clamp(block_starts + (k // 2), max=n - 1)
    else:
        idx = torch.clamp(block_starts + (k - 1), max=n - 1)

    if bool(keep_last) and idx[-1] != (n - 1):
        idx = torch.cat(
            [idx, torch.tensor([n - 1], dtype=torch.long, device=device)], dim=0
        )

    return torch.unique_consecutive(idx)


def _downsample_dp_for_eval(dp, factor=1, mode="start", keep_last=True):
    k = int(factor)
    if k <= 1:
        return dp

    n = int(dp["t"].shape[0])
    idx = _build_downsample_indices(
        num_points=n,
        factor=k,
        mode=mode,
        keep_last=keep_last,
        device=dp["t"].device,
    )
    if idx.numel() == n:
        return dp

    dp_out = dict(dp)
    for key in ("t", "I", "V", "segment_index", "corr_x", "t_relative_raw"):
        if key in dp and torch.is_tensor(dp[key]) and dp[key].ndim >= 1 and dp[key].shape[0] == n:
            dp_out[key] = dp[key].index_select(0, idx)
    return dp_out


def build_downsampled_eval_dataset(dataset, factor=1, mode="start", keep_last=True):
    return [
        _downsample_dp_for_eval(dp, factor=factor, mode=mode, keep_last=keep_last)
        for dp in dataset
    ]


def _predict_test_series(
    dataset,
    kinetics_model,
    corr_model,
    low_current_model,
    corr_scale=1.0,
):
    """
    Run prediction on test dataset[0] and return aligned series arrays.
    """
    if not dataset:
        return None

    kinetics_was_training = kinetics_model.training
    corr_was_training = corr_model.training
    low_current_was_training = (
        low_current_model.training if low_current_model is not None else False
    )
    kinetics_model.eval()
    corr_model.eval()
    if low_current_model is not None:
        low_current_model.eval()

    dp = dataset[0]
    with torch.no_grad():
        v_pred = predict(
            dp["t"],
            dp["I"],
            dp["V0"],
            dp["corr_x"],
            dp.get("t_relative_raw", dp["corr_x"][:, 6]),
            kinetics_model,
            corr_model,
            low_current_model=low_current_model,
            corr_scale=corr_scale,
        )

    t_np = dp["t"].detach().cpu().numpy()
    current_a_np = (
        dp["I"].detach().cpu().numpy() * float(CURRENT_SCALE_TO_PHYSICAL)
    )
    seg_np = dp["segment_index"].detach().cpu().numpy().astype(np.int64)
    v_true_np = dp["V"].detach().cpu().numpy()
    v_pred_np = v_pred.detach().cpu().numpy()

    if kinetics_was_training:
        kinetics_model.train()
    if corr_was_training:
        corr_model.train()
    if low_current_was_training and low_current_model is not None:
        low_current_model.train()

    return t_np, current_a_np, seg_np, v_true_np, v_pred_np


def save_test_voltage_overlay(
    dataset,
    test_name,
    kinetics_model,
    corr_model,
    low_current_model,
    output_dir,
    run_name,
    corr_scale=1.0,
    file_suffix="",
):
    """
    Save overlay plot of true and predicted voltage vs time on the test set.
    """
    series = _predict_test_series(
        dataset=dataset,
        kinetics_model=kinetics_model,
        corr_model=corr_model,
        low_current_model=low_current_model,
        corr_scale=corr_scale,
    )
    if series is None:
        return None

    t_np, _current_a_np, _seg_np, v_true_np, v_pred_np = series

    suffix = f"_{file_suffix}" if str(file_suffix).strip() else ""
    out_path = os.path.join(
        output_dir, f"{run_name}_{test_name}_predicted_vs_true_voltage_time{suffix}.png"
    )
    plt.figure(figsize=(10, 4.8))
    plt.plot(t_np, v_true_np, label="True voltage", linewidth=1.3)
    plt.plot(t_np, v_pred_np, label="Predicted voltage", linewidth=1.3)
    plt.xlabel("Time (s)")
    plt.ylabel("Voltage (V)")
    title = f"Predicted vs True Voltage over Time (test={test_name})"
    if suffix:
        title = f"{title} [{str(file_suffix)}]"
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    return out_path


def save_test_voltage_txt(
    dataset,
    test_name,
    kinetics_model,
    corr_model,
    low_current_model,
    output_dir,
    run_name,
    corr_scale=1.0,
    file_suffix="",
):
    """
    Save test set table with 5 columns:
    t_s, Current_A, segment_index, Voltage_true_V, Voltage_pred_V
    """
    series = _predict_test_series(
        dataset=dataset,
        kinetics_model=kinetics_model,
        corr_model=corr_model,
        low_current_model=low_current_model,
        corr_scale=corr_scale,
    )
    if series is None:
        return None

    t_np, current_a_np, seg_np, v_true_np, v_pred_np = series
    suffix = f"_{file_suffix}" if str(file_suffix).strip() else ""
    out_path = os.path.join(
        output_dir, f"{run_name}_{test_name}_predicted_vs_true_voltage_time{suffix}.txt"
    )
    with open(out_path, "w") as f:
        f.write("t_s,Current_A,segment_index,Voltage_true_V,Voltage_pred_V\n")
        for t_s, cur_a, seg_idx, v_true, v_pred in zip(
            t_np, current_a_np, seg_np, v_true_np, v_pred_np
        ):
            f.write(
                f"{float(t_s):.6f},{float(cur_a):.6f},{int(seg_idx)},"
                f"{float(v_true):.6f},{float(v_pred):.6f}\n"
            )
    return out_path


def run_leave_one_out_cv(
    trajectory_names,
    device=None,
    hidden_size=64,
    num_hidden_layers=2,
    corr_hidden_size=64,
    corr_num_hidden_layers=2,
    lr=0.01,
    lr_kinetics=None,
    lr_corr=None,
    weight_decay=1e-5,
    smoothness_lambda=1e-3,
    dropout_p=0.0,
    epochs=1500,
    traj_batch_size=None,
    optimizer_name="adam",
    momentum=0.9,
    scheduler_name="cosine",
    lr_step_size=None,
    lr_gamma=0.1,
    plateau_factor=0.5,
    plateau_patience=100,
    plateau_threshold=1e-3,
    plateau_cooldown=1,
    plateau_min_lr=1e-5,
    cosine_t_max=None,
    cosine_eta_min=0.0,
    cosine_warm_up=50,
    cosine_print_every=50,
    cosine_restart_t0=None,
    cosine_restart_t_mult=1,
    init_method=None,
    grad_clip_norm=None,
    freeze_corr_epochs=0,
    corr_ramp_epochs=0,
    freeze_kinetics_in_stage2=False,
    residual_gating=True,
    split_embed=False,
    corr_zero_last_layer=False,
    vcorr_l2_lambda=0.0,
    low_current_weight=1.0,
    low_current_exp=False,
    low_current_gate=False,
    gate_temperature=0.0002,
    gate_shared_layers=0,
    gate_exp_hidden_size=16,
    gate_exp_num_layers=1,
    learnable_gate_temp=False,
    gate_temp_anneal=False,
    gate_temp_start=0.01,
    gate_aux_loss_weight=0.0,
    gate_inference_only=False,
    loss_type="mse",
    early_stopping_patience=100,
    early_stopping_min_delta=1e-5,
    seed=42,
    output_dir=os.path.join("Results", "20260304"),
    run_name=DEFAULT_RUN_NAME,
    checkpoint_every=1,
    resume_from="",
    auto_resume=False,
    fixed_test_name=None,
    disable_vcorr=False,
    processed_segments_dir=os.path.join("Data", "Processed_segments"),
    test_downsample_factor=1,
    test_downsample_mode="start",
    test_downsample_keep_last=True,
):
    # Reject accidental resumes with different training settings. Output locations
    # and checkpoint frequency may change without changing the training problem.
    run_signature = dict(locals())
    for key in ("output_dir", "run_name", "checkpoint_every", "resume_from", "auto_resume"):
        run_signature.pop(key)
    run_signature["trajectory_names"] = list(trajectory_names)
    run_signature["device"] = str(device or "cuda")
    if len(trajectory_names) < 2:
        raise ValueError("Need at least 2 trajectories for CV.")
    if fixed_test_name is not None and fixed_test_name not in trajectory_names:
        raise ValueError(
            f"fixed_test_name='{fixed_test_name}' not found in trajectory_names."
        )

    if device is None:
        device = "cuda"

    base_output_dir = output_dir
    output_dir = os.path.join(base_output_dir, run_name)
    os.makedirs(output_dir, exist_ok=True)
    if int(checkpoint_every) <= 0:
        raise ValueError("checkpoint_every must be >= 1.")
    checkpoint_path = os.path.join(output_dir, f"{run_name}_checkpoint.pt")
    resume_path = str(resume_from).strip()
    if not resume_path and auto_resume and os.path.isfile(checkpoint_path):
        resume_path = checkpoint_path
    if resume_path and not os.path.exists(resume_path):
        raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")

    def _unpack_rng_state(state):
        if not isinstance(state, dict):
            return
        if "torch" in state:
            torch.set_rng_state(state["torch"])
        if "numpy" in state:
            np.random.set_state(state["numpy"])
        if "python" in state:
            random.setstate(state["python"])
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
        if "mps" in state and torch.backends.mps.is_available():
            torch.mps.set_rng_state(state["mps"])

    def _pack_rng_state():
        state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        if torch.backends.mps.is_available():
            state["mps"] = torch.mps.get_rng_state()
        return state

    def _cpu_copy(value):
        if torch.is_tensor(value):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: _cpu_copy(item) for key, item in value.items()}
        if isinstance(value, list):
            return [_cpu_copy(item) for item in value]
        if isinstance(value, tuple):
            return tuple(_cpu_copy(item) for item in value)
        return value

    def _save_checkpoint(payload):
        # A failed write never replaces the last complete checkpoint.
        temporary_path = checkpoint_path + ".tmp"
        with open(temporary_path, "wb") as handle:
            torch.save(_cpu_copy(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, checkpoint_path)

    # Resume files are locally generated, trusted checkpoints containing NumPy
    # arrays and Python RNG state, not weights-only model downloads.
    resume_ckpt = (
        torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_path else None
    )
    if resume_ckpt is not None and "run_signature" in resume_ckpt:
        saved_signature = resume_ckpt["run_signature"]
        changed = [key for key, value in run_signature.items()
                   if saved_signature.get(key) != value]
        if changed:
            raise ValueError("Resume training settings differ: " + ", ".join(changed))

    online_log_path = os.path.join(output_dir, f"{run_name}_loss_online.txt")
    # Rebuild from the checkpoint rather than appending duplicate/stale rows
    # written after the last checkpoint if the previous process was interrupted.
    if resume_ckpt is not None:
        saved_train = np.asarray(resume_ckpt["train_loss_mat"])
        saved_test = np.asarray(resume_ckpt["test_loss_mat"])
        expected_shape = (len(trajectory_names), int(epochs))
        if saved_train.shape != expected_shape or saved_test.shape != expected_shape:
            raise ValueError("Checkpoint loss-array shape does not match this run.")
    with open(online_log_path, "w") as f:
        f.write("fold_idx,test_name,epoch,train_mse,test_mse\n")
        if resume_ckpt is not None:
            for saved_fold, saved_name in enumerate(trajectory_names):
                for saved_epoch in np.flatnonzero(np.isfinite(saved_test[saved_fold])):
                    f.write(
                        f"{saved_fold + 1},{saved_name},{saved_epoch + 1},"
                        f"{saved_train[saved_fold, saved_epoch]},"
                        f"{saved_test[saved_fold, saved_epoch]}\n"
                    )
    with open(os.path.join("Data", "Benchmark", "fitted_parameters.json"), "r") as file:
        fitted_params = json.load(file)

    # Preload all trajectories once.
    full_dataset = {
        name: load_traj(
            name,
            device,
            fitted_params,
            processed_segments_dir=processed_segments_dir,
        )
        for name in trajectory_names
    }

    lr_k = float(lr if lr_kinetics is None else lr_kinetics)
    lr_c = float(lr if lr_corr is None else lr_corr)
    if int(freeze_corr_epochs) < 0:
        raise ValueError("freeze_corr_epochs must be >= 0")
    if int(corr_ramp_epochs) < 0:
        raise ValueError("corr_ramp_epochs must be >= 0")
    if bool(freeze_kinetics_in_stage2) and int(freeze_corr_epochs) <= 0:
        raise ValueError(
            "freeze_kinetics_in_stage2 requires two-stage training "
            "(freeze_corr_epochs > 0)."
        )
    if float(vcorr_l2_lambda) < 0:
        raise ValueError("vcorr_l2_lambda must be >= 0")
    if float(low_current_weight) <= 0:
        raise ValueError("low_current_weight must be > 0")
    if int(cosine_print_every) <= 0:
        raise ValueError("cosine_print_every must be >= 1")
    if int(cosine_warm_up) < 0:
        raise ValueError("cosine_warm_up must be >= 0")
    if int(early_stopping_patience) < 0:
        raise ValueError("early_stopping_patience must be >= 0")
    if float(early_stopping_min_delta) < 0:
        raise ValueError("early_stopping_min_delta must be >= 0")
    if int(test_downsample_factor) <= 0:
        raise ValueError("test_downsample_factor must be >= 1")

    test_downsample_mode = str(test_downsample_mode).strip().lower()
    if test_downsample_mode not in {"start", "center", "end"}:
        raise ValueError("test_downsample_mode must be one of: start, center, end.")

    cosine_tmax_auto = False
    cosine_tmax_k = int(cosine_t_max) if cosine_t_max is not None else int(epochs)
    cosine_tmax_c = int(cosine_t_max) if cosine_t_max is not None else int(epochs)
    if str(scheduler_name).lower().strip() == "cosine":
        if cosine_t_max is None:
            cosine_tmax_auto = True
            if bool(freeze_kinetics_in_stage2) and int(freeze_corr_epochs) > 0:
                active_k = min(int(epochs), int(freeze_corr_epochs))
                active_c = max(0, int(epochs) - int(freeze_corr_epochs))
                cosine_tmax_k = max(1, active_k)
                cosine_tmax_c = max(1, active_c)
            else:
                cosine_tmax_k = max(1, int(epochs))
                cosine_tmax_c = max(1, int(epochs))
        else:
            cosine_tmax_k = max(1, int(cosine_t_max))
            cosine_tmax_c = max(1, int(cosine_t_max))
    cosine_warm_k = int(cosine_warm_up)
    cosine_warm_c = int(cosine_warm_up)
    if str(scheduler_name).lower().strip() == "cosine":
        cosine_warm_k = min(cosine_warm_k, max(0, cosine_tmax_k - 1))
        cosine_warm_c = min(cosine_warm_c, max(0, cosine_tmax_c - 1))
        if cosine_tmax_auto:
            print(
                f"[CV][Cosine auto] T_max K={cosine_tmax_k}, C={cosine_tmax_c} "
                "(based on active epochs)"
            )
        if cosine_warm_k != int(cosine_warm_up) or cosine_warm_c != int(cosine_warm_up):
            print(
                f"[CV][Cosine auto] warm-up adjusted to K={cosine_warm_k}, C={cosine_warm_c} "
                f"from requested {int(cosine_warm_up)}"
            )
        if cosine_restart_t0 is not None and int(cosine_restart_t0) > 0:
            print(
                f"[CV][Cosine SGDR] warm restarts T_0={cosine_restart_t0}, "
                f"T_mult={cosine_restart_t_mult}"
            )

    def _corr_scale(epoch_num: int) -> float:
        freeze = int(freeze_corr_epochs)
        ramp = int(corr_ramp_epochs)
        e = int(epoch_num)
        if e <= freeze:
            return 0.0
        if ramp <= 0:
            return 1.0
        t = e - freeze
        if t <= ramp:
            return float(t) / float(ramp)
        return 1.0

    n_folds = len(trajectory_names)
    test_eval_corr_scale = 0.0 if bool(disable_vcorr) else 1.0
    train_loss_mat = np.full((n_folds, epochs), np.nan, dtype=np.float64)
    test_loss_mat = np.full((n_folds, epochs), np.nan, dtype=np.float64)
    fold_best_rows = []
    lr_change_epochs = set()
    cv_low_count = 0
    cv_low_sse = 0.0
    cv_low_ae = 0.0
    cv_high_count = 0
    cv_high_sse = 0.0
    cv_high_ae = 0.0
    fold_test_overlay_plot_paths = []
    fold_test_voltage_txt_paths = []
    fold_best_model_paths = []
    resume_fold_idx = 0
    resume_epoch_done = 0

    if resume_ckpt is not None:
        train_loss_mat = np.array(
            resume_ckpt.get("train_loss_mat", train_loss_mat), dtype=np.float64
        )
        test_loss_mat = np.array(
            resume_ckpt.get("test_loss_mat", test_loss_mat), dtype=np.float64
        )
        fold_best_rows = list(resume_ckpt.get("fold_best_rows", fold_best_rows))
        lr_change_epochs = set(int(x) for x in resume_ckpt.get("lr_change_epochs", []))
        cv_low_count = int(resume_ckpt.get("cv_low_count", cv_low_count))
        cv_low_sse = float(resume_ckpt.get("cv_low_sse", cv_low_sse))
        cv_low_ae = float(resume_ckpt.get("cv_low_ae", cv_low_ae))
        cv_high_count = int(resume_ckpt.get("cv_high_count", cv_high_count))
        cv_high_sse = float(resume_ckpt.get("cv_high_sse", cv_high_sse))
        cv_high_ae = float(resume_ckpt.get("cv_high_ae", cv_high_ae))
        fold_test_overlay_plot_paths = list(resume_ckpt.get("fold_test_overlay_plot_paths", []))
        fold_test_voltage_txt_paths = list(resume_ckpt.get("fold_test_voltage_txt_paths", []))
        fold_best_model_paths = list(resume_ckpt.get("fold_best_model_paths", []))
        resume_fold_idx = int(resume_ckpt.get("resume_fold_idx", 0))
        resume_epoch_done = int(resume_ckpt.get("resume_epoch_done", 0))
        print(
            f"[CV][Resume] fold index {resume_fold_idx}, "
            f"completed epochs in fold {resume_epoch_done}"
        )

    fold_plan = list(enumerate(trajectory_names))
    if fixed_test_name is not None:
        fold_plan = [(i, n) for i, n in fold_plan if n == fixed_test_name]
    n_folds_run = len(fold_plan)

    for fold_run_idx, (fold_idx, test_name) in enumerate(fold_plan):
        if fold_idx < resume_fold_idx:
            continue
        fold_seed = seed
        set_random_seed(fold_seed)

        train_names = [n for n in trajectory_names if n != test_name]
        train_dataset = []
        for n in train_names:
            dp = full_dataset[n]
            train_dataset.append(
                {
                    "t": dp["t"].clone(),
                    "I": dp["I"].clone(),
                    "V": dp["V"].clone(),
                    "V0": dp["V0"].clone(),
                    "segment_index": dp["segment_index"].clone(),
                    "corr_x": dp["corr_x"].clone(),
                    "t_relative_raw": dp["t_relative_raw"].clone(),
                    "info": dp["info"],
                }
            )

        test_dp = full_dataset[test_name]
        test_dataset = [
            {
                "t": test_dp["t"].clone(),
                "I": test_dp["I"].clone(),
                "V": test_dp["V"].clone(),
                "V0": test_dp["V0"].clone(),
                "segment_index": test_dp["segment_index"].clone(),
                "corr_x": test_dp["corr_x"].clone(),
                "t_relative_raw": test_dp["t_relative_raw"].clone(),
                "info": test_dp["info"],
            }
        ]

        corr_mean, corr_std = normalize_correction_features(train_dataset)
        apply_corr_normalization(test_dataset, corr_mean, corr_std)
        test_eval_dataset = build_downsampled_eval_dataset(
            test_dataset,
            factor=int(test_downsample_factor),
            mode=test_downsample_mode,
            keep_last=bool(test_downsample_keep_last),
        )
        if test_dataset and test_eval_dataset:
            n_full = int(test_dataset[0]["t"].shape[0])
            n_eval = int(test_eval_dataset[0]["t"].shape[0])
            if n_eval != n_full:
                print(
                    f"[Fold {fold_idx + 1}/{n_folds_run}] "
                    f"Test downsample active: factor={int(test_downsample_factor)}, "
                    f"mode={test_downsample_mode}, keep_last={bool(test_downsample_keep_last)} "
                    f"({n_full} -> {n_eval} points)"
                )

        kinetics_model = CurrentToKineticsNN(
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            dropout_p=dropout_p,
        ).to(device)
        corr_model = VoltageCorrectionNN(
            input_dim=9,
            hidden_size=corr_hidden_size,
            num_hidden_layers=corr_num_hidden_layers,
            dropout_p=dropout_p,
            residual_gating=bool(residual_gating),
            split_embed=bool(split_embed),
            low_current_gate=bool(low_current_gate),
            gate_temperature=float(gate_temperature),
            gate_shared_layers=int(gate_shared_layers),
            gate_exp_hidden_size=int(gate_exp_hidden_size),
            gate_exp_num_layers=int(gate_exp_num_layers),
            learnable_gate_temp=bool(learnable_gate_temp),
        ).to(device)
        apply_linear_init(kinetics_model, init_method=init_method)
        apply_linear_init(corr_model, init_method=init_method)
        if corr_zero_last_layer:
            zero_last_linear_layer(corr_model)
        if low_current_exp:
            low_current_model = LowCurrentEventDecayNN(
                input_dim=9,
                hidden_size=16,
                num_hidden_layers=1,
                dropout_p=dropout_p,
                split_embed=bool(split_embed),
            ).to(device)
            apply_linear_init(low_current_model, init_method=init_method)
        else:
            low_current_model = None
        if int(freeze_corr_epochs) > 0:
            for p in corr_model.parameters():
                p.requires_grad = False
            if low_current_model is not None:
                for p in low_current_model.parameters():
                    p.requires_grad = False
        optimizer_k = build_optimizer(
            optimizer_name=optimizer_name,
            parameters=kinetics_model.parameters(),
            lr=lr_k,
            weight_decay=weight_decay,
            momentum=momentum,
        )
        optimizer_c = build_optimizer(
            optimizer_name=optimizer_name,
            parameters=(
                list(corr_model.parameters()) + list(low_current_model.parameters())
                if low_current_model is not None
                else list(corr_model.parameters())
            ),
            lr=lr_c,
            weight_decay=weight_decay,
            momentum=momentum,
        )
        scheduler_k = build_lr_scheduler(
            optimizer=optimizer_k,
            scheduler_name=scheduler_name,
            lr_step_size=lr_step_size,
            lr_gamma=lr_gamma,
            plateau_factor=plateau_factor,
            plateau_patience=plateau_patience,
            plateau_threshold=plateau_threshold,
            plateau_cooldown=plateau_cooldown,
            plateau_min_lr=plateau_min_lr,
            cosine_t_max=cosine_tmax_k,
            cosine_eta_min=cosine_eta_min,
            cosine_warm_up=cosine_warm_k,
            cosine_restart_t0=cosine_restart_t0,
            cosine_restart_t_mult=cosine_restart_t_mult,
        )
        scheduler_c = build_lr_scheduler(
            optimizer=optimizer_c,
            scheduler_name=scheduler_name,
            lr_step_size=lr_step_size,
            lr_gamma=lr_gamma,
            plateau_factor=plateau_factor,
            plateau_patience=plateau_patience,
            plateau_threshold=plateau_threshold,
            plateau_cooldown=plateau_cooldown,
            plateau_min_lr=plateau_min_lr,
            cosine_t_max=cosine_tmax_c,
            cosine_eta_min=cosine_eta_min,
            cosine_warm_up=cosine_warm_c,
            cosine_restart_t0=cosine_restart_t0,
            cosine_restart_t_mult=cosine_restart_t_mult,
        )

        def _current_lr(optimizer_obj):
            if optimizer_obj is None or len(optimizer_obj.param_groups) == 0:
                return float("nan")
            return float(optimizer_obj.param_groups[0].get("lr", 0.0))

        print(f"[CV] Fold {fold_run_idx + 1}/{n_folds_run} | test={test_name}")
        best_test_mse = float("inf")
        best_train_mse = float("inf")
        best_epoch = 1
        epochs_without_improvement = 0
        best_eval_test_mse = float("inf")
        best_eval_epoch = 1
        best_eval_kinetics_state = None
        best_eval_corr_state = None
        best_eval_low_current_state = None
        epoch_start = 0

        if resume_ckpt is not None and fold_idx == resume_fold_idx:
            fold_state = resume_ckpt.get("fold_state", {})
            if isinstance(fold_state, dict) and fold_state:
                kinetics_model.load_state_dict(fold_state["kinetics_state_dict"])
                corr_model.load_state_dict(fold_state["corr_state_dict"])
                if (
                    low_current_model is not None
                    and fold_state.get("low_current_state_dict") is not None
                ):
                    low_current_model.load_state_dict(fold_state["low_current_state_dict"])
                optimizer_k.load_state_dict(fold_state["optimizer_k_state_dict"])
                optimizer_c.load_state_dict(fold_state["optimizer_c_state_dict"])
                # Optimizer.load_state_dict casts moment tensors to each
                # parameter's device, keeping non-capturable Adam step counts
                # on CPU as required by PyTorch.
                if (
                    scheduler_k is not None
                    and fold_state.get("scheduler_k_state_dict") is not None
                ):
                    scheduler_k.load_state_dict(fold_state["scheduler_k_state_dict"])
                if (
                    scheduler_c is not None
                    and fold_state.get("scheduler_c_state_dict") is not None
                ):
                    scheduler_c.load_state_dict(fold_state["scheduler_c_state_dict"])
                best_test_mse = float(fold_state.get("best_test_mse", best_test_mse))
                best_train_mse = float(fold_state.get("best_train_mse", best_train_mse))
                best_epoch = int(fold_state.get("best_epoch", best_epoch))
                epochs_without_improvement = int(
                    fold_state.get(
                        "epochs_without_improvement", epochs_without_improvement
                    )
                )
                best_eval_test_mse = float(
                    fold_state.get("best_eval_test_mse", best_eval_test_mse)
                )
                best_eval_epoch = int(fold_state.get("best_eval_epoch", best_eval_epoch))
                best_eval_kinetics_state = fold_state.get(
                    "best_eval_kinetics_state", best_eval_kinetics_state
                )
                best_eval_corr_state = fold_state.get(
                    "best_eval_corr_state", best_eval_corr_state
                )
                best_eval_low_current_state = fold_state.get(
                    "best_eval_low_current_state", best_eval_low_current_state
                )
                epoch_start = int(resume_epoch_done)
                if fold_state.get("early_stopped", False):
                    epoch_start = int(epochs)
                print(
                    f"[CV][Resume] fold {fold_idx + 1} continue at epoch {epoch_start + 1}"
                )

        n_traj = len(train_dataset)
        if traj_batch_size is not None and traj_batch_size <= 0:
            raise ValueError("traj_batch_size must be a positive int or None.")

        if int(freeze_corr_epochs) > 0:
            if epoch_start < int(freeze_corr_epochs):
                for p in corr_model.parameters():
                    p.requires_grad = False
                if low_current_model is not None:
                    for p in low_current_model.parameters():
                        p.requires_grad = False
                for p in kinetics_model.parameters():
                    p.requires_grad = True
            else:
                for p in corr_model.parameters():
                    p.requires_grad = True
                if low_current_model is not None:
                    for p in low_current_model.parameters():
                        p.requires_grad = True
                if bool(freeze_kinetics_in_stage2):
                    for p in kinetics_model.parameters():
                        p.requires_grad = False

        fold_anneal_active = bool(low_current_gate and gate_temp_anneal)
        fold_anneal_T_start = float(gate_temp_start) if fold_anneal_active else 0.0
        fold_anneal_T_end = float(gate_temperature) if fold_anneal_active else 0.0

        if resume_ckpt is not None and fold_idx == resume_fold_idx:
            # Restore only after reseeding and constructing/loading the models.
            _unpack_rng_state(resume_ckpt.get("rng_state"))

        for epoch in range(epoch_start, epochs):
            if fold_anneal_active:
                progress = epoch / max(epochs - 1, 1)
                cur_T = fold_anneal_T_end + 0.5 * (
                    fold_anneal_T_start - fold_anneal_T_end
                ) * (1 + math.cos(math.pi * progress))
                corr_model.set_temperature(cur_T)
            if (
                int(freeze_corr_epochs) > 0
                and (epoch + 1) == int(freeze_corr_epochs) + 1
            ):
                for p in corr_model.parameters():
                    p.requires_grad = True
                if low_current_model is not None:
                    for p in low_current_model.parameters():
                        p.requires_grad = True
                if bool(freeze_kinetics_in_stage2):
                    for p in kinetics_model.parameters():
                        p.requires_grad = False
                    print(
                        f"[CV][Stage switch] fold {fold_idx + 1} epoch {epoch + 1} | "
                        "correction unfrozen and kinetics frozen"
                    )

            corr_scale = 0.0 if bool(disable_vcorr) else _corr_scale(epoch + 1)

            if traj_batch_size is None or traj_batch_size >= n_traj:
                optimizer_k.zero_grad()
                optimizer_c.zero_grad()
                train_loss, train_mse_raw, _, vcorr_reg = loss_function(
                    train_dataset,
                    kinetics_model,
                    corr_model,
                    low_current_model,
                    smoothness_lambda=smoothness_lambda,
                    corr_scale=corr_scale,
                    low_current_weight=low_current_weight,
                    loss_type=loss_type,
                    gate_aux_loss_weight=gate_aux_loss_weight,
                    gate_inference_only=gate_inference_only,
                )
                if float(vcorr_l2_lambda) > 0:
                    train_loss = train_loss + float(vcorr_l2_lambda) * vcorr_reg
                train_loss.backward()
                if grad_clip_norm is not None:
                    params_to_clip = list(kinetics_model.parameters()) + list(
                        corr_model.parameters()
                    )
                    if low_current_model is not None:
                        params_to_clip += list(low_current_model.parameters())
                    clip_grad_norm_(params_to_clip, max_norm=float(grad_clip_norm))
                if any(p.requires_grad for p in kinetics_model.parameters()):
                    optimizer_k.step()
                corr_has_grad = any(p.requires_grad for p in corr_model.parameters())
                low_has_grad = (
                    any(p.requires_grad for p in low_current_model.parameters())
                    if low_current_model is not None
                    else False
                )
                if corr_has_grad or low_has_grad:
                    optimizer_c.step()
                train_mse = float(train_mse_raw)
            else:
                idx = list(range(n_traj))
                np.random.shuffle(idx)
                batch_mse_vals = []
                for start in range(0, n_traj, traj_batch_size):
                    batch_idx = idx[start : start + traj_batch_size]
                    batch = [train_dataset[i] for i in batch_idx]

                    optimizer_k.zero_grad()
                    optimizer_c.zero_grad()
                    train_loss, train_mse_raw, _, vcorr_reg = loss_function(
                        batch,
                        kinetics_model,
                        corr_model,
                        low_current_model,
                        smoothness_lambda=smoothness_lambda,
                        corr_scale=corr_scale,
                        low_current_weight=low_current_weight,
                        loss_type=loss_type,
                        gate_aux_loss_weight=gate_aux_loss_weight,
                        gate_inference_only=gate_inference_only,
                    )
                    if float(vcorr_l2_lambda) > 0:
                        train_loss = train_loss + float(vcorr_l2_lambda) * vcorr_reg
                    train_loss.backward()
                    if grad_clip_norm is not None:
                        params_to_clip = list(kinetics_model.parameters()) + list(
                            corr_model.parameters()
                        )
                        if low_current_model is not None:
                            params_to_clip += list(low_current_model.parameters())
                        clip_grad_norm_(params_to_clip, max_norm=float(grad_clip_norm))
                    if any(p.requires_grad for p in kinetics_model.parameters()):
                        optimizer_k.step()
                    corr_has_grad = any(
                        p.requires_grad for p in corr_model.parameters()
                    )
                    low_has_grad = (
                        any(p.requires_grad for p in low_current_model.parameters())
                        if low_current_model is not None
                        else False
                    )
                    if corr_has_grad or low_has_grad:
                        optimizer_c.step()
                    batch_mse_vals.append(float(train_mse_raw))

                train_mse = float(np.mean(batch_mse_vals))

            test_mse = evaluate_mse(
                test_eval_dataset,
                kinetics_model,
                corr_model,
                low_current_model=low_current_model,
                corr_scale=test_eval_corr_scale,
            )
            if not (math.isfinite(train_mse) and math.isfinite(test_mse)):
                raise FloatingPointError(
                    f"Non-finite MSE in fold {fold_idx + 1}, epoch {epoch + 1}; "
                    "the previous complete checkpoint has been preserved."
                )
            train_loss_mat[fold_idx, epoch] = train_mse
            test_loss_mat[fold_idx, epoch] = test_mse
            with open(online_log_path, "a") as f:
                f.write(
                    f"{fold_idx + 1},{test_name},{epoch + 1},{train_mse},{test_mse}\n"
                )
            if test_mse < best_eval_test_mse:
                best_eval_test_mse = float(test_mse)
                best_eval_epoch = int(epoch + 1)
                best_eval_kinetics_state = {
                    k: v.detach().cpu().clone()
                    for k, v in kinetics_model.state_dict().items()
                }
                best_eval_corr_state = {
                    k: v.detach().cpu().clone()
                    for k, v in corr_model.state_dict().items()
                }
                if low_current_model is not None:
                    best_eval_low_current_state = {
                        k: v.detach().cpu().clone()
                        for k, v in low_current_model.state_dict().items()
                    }

            # Clean scheduler policy:
            # - K scheduler runs across full fold timeline
            # - C scheduler timeline starts after correction unfreezes
            c_scheduler_started = (epoch + 1) > int(freeze_corr_epochs)
            if scheduler_k is not None:
                before_k = _current_lr(optimizer_k)
                if str(scheduler_name).lower().strip() == "plateau":
                    scheduler_k.step(float(test_mse))
                else:
                    scheduler_k.step()
                after_k = _current_lr(optimizer_k)
                if abs(after_k - before_k) > 1e-12:
                    effective_epoch = min((epoch + 1) + 1, epochs)
                    lr_change_epochs.add(int(effective_epoch))
                    should_print_lr = True
                    if str(scheduler_name).lower().strip() == "cosine":
                        epoch_idx = epoch + 1
                        should_print_lr = (
                            epoch_idx == 1
                            or epoch_idx == epochs
                            or (epoch_idx % int(cosine_print_every) == 0)
                        )
                    if should_print_lr:
                        print(
                            f"[CV][LR step][K] fold {fold_idx + 1} effective epoch {effective_epoch} | "
                            f"lr {before_k:.6g}->{after_k:.6g}"
                        )
            if scheduler_c is not None and c_scheduler_started:
                before_c = _current_lr(optimizer_c)
                if str(scheduler_name).lower().strip() == "plateau":
                    scheduler_c.step(float(test_mse))
                else:
                    scheduler_c.step()
                after_c = _current_lr(optimizer_c)
                if abs(after_c - before_c) > 1e-12:
                    effective_epoch = min((epoch + 1) + 1, epochs)
                    lr_change_epochs.add(int(effective_epoch))
                    should_print_lr = True
                    if str(scheduler_name).lower().strip() == "cosine":
                        epoch_idx = epoch + 1
                        should_print_lr = (
                            epoch_idx == 1
                            or epoch_idx == epochs
                            or (epoch_idx % int(cosine_print_every) == 0)
                        )
                    if should_print_lr:
                        print(
                            f"[CV][LR step][C] fold {fold_idx + 1} effective epoch {effective_epoch} | "
                            f"lr {before_c:.6g}->{after_c:.6g}"
                        )

            if test_mse < best_test_mse - early_stopping_min_delta:
                best_test_mse = test_mse
                best_train_mse = train_mse
                best_epoch = epoch + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            early_stopped = (
                early_stopping_patience > 0
                and epochs_without_improvement >= early_stopping_patience
            )
            if (
                (epoch + 1) % int(checkpoint_every) == 0
                or epoch + 1 == int(epochs)
                or early_stopped
            ):
                _save_checkpoint({
                    "checkpoint_version": 1,
                    "run_signature": run_signature,
                    "train_loss_mat": train_loss_mat,
                    "test_loss_mat": test_loss_mat,
                    "fold_best_rows": fold_best_rows,
                    "lr_change_epochs": sorted(lr_change_epochs),
                    "cv_low_count": cv_low_count,
                    "cv_low_sse": cv_low_sse,
                    "cv_low_ae": cv_low_ae,
                    "cv_high_count": cv_high_count,
                    "cv_high_sse": cv_high_sse,
                    "cv_high_ae": cv_high_ae,
                    "fold_test_overlay_plot_paths": fold_test_overlay_plot_paths,
                    "fold_test_voltage_txt_paths": fold_test_voltage_txt_paths,
                    "fold_best_model_paths": fold_best_model_paths,
                    "resume_fold_idx": int(fold_idx),
                    "resume_epoch_done": int(epoch + 1),
                    "rng_state": _pack_rng_state(),
                    "fold_state": {
                        "kinetics_state_dict": kinetics_model.state_dict(),
                        "corr_state_dict": corr_model.state_dict(),
                        "low_current_state_dict": (
                            low_current_model.state_dict() if low_current_model is not None else None
                        ),
                        "optimizer_k_state_dict": optimizer_k.state_dict(),
                        "optimizer_c_state_dict": optimizer_c.state_dict(),
                        "scheduler_k_state_dict": (
                            scheduler_k.state_dict() if scheduler_k is not None else None
                        ),
                        "scheduler_c_state_dict": (
                            scheduler_c.state_dict() if scheduler_c is not None else None
                        ),
                        "best_test_mse": best_test_mse,
                        "best_train_mse": best_train_mse,
                        "best_epoch": best_epoch,
                        "epochs_without_improvement": epochs_without_improvement,
                        "best_eval_test_mse": best_eval_test_mse,
                        "best_eval_epoch": best_eval_epoch,
                        "best_eval_kinetics_state": best_eval_kinetics_state,
                        "best_eval_corr_state": best_eval_corr_state,
                        "best_eval_low_current_state": best_eval_low_current_state,
                        "early_stopped": early_stopped,
                    },
                })

            if (epoch + 1) % 100 == 0:
                print(
                    f"[CV] fold {fold_idx + 1} epoch {epoch + 1:4d} | "
                    f"train {train_mse:.6f} | test {test_mse:.6f}"
                )

            if early_stopped:
                print(
                    f"[CV] fold {fold_idx + 1} early stop at epoch {epoch + 1} "
                    f"(best epoch {best_epoch}, best test {best_test_mse:.6f})"
                )
                break

        if best_eval_kinetics_state is not None:
            kinetics_model.load_state_dict(best_eval_kinetics_state)
            corr_model.load_state_dict(best_eval_corr_state)
            if (
                low_current_model is not None
                and best_eval_low_current_state is not None
            ):
                low_current_model.load_state_dict(best_eval_low_current_state)

        # Save best-epoch model weights for this fold (used for best-eval exports).
        fold_best_model_path = os.path.join(
            output_dir,
            f"{run_name}_{test_name}_best_epoch{int(best_eval_epoch):04d}_model.pt",
        )
        fold_best_payload = {
            "test_name": str(test_name),
            "fold_index": int(fold_idx),
            "best_epoch": int(best_epoch),
            "best_eval_epoch": int(best_eval_epoch),
            "best_train_mse": float(best_train_mse),
            "best_test_mse": float(best_test_mse),
            "best_eval_test_mse": float(best_eval_test_mse),
            "kinetics_state_dict": {
                k: v.detach().cpu().clone() for k, v in kinetics_model.state_dict().items()
            },
            "corr_state_dict": {
                k: v.detach().cpu().clone() for k, v in corr_model.state_dict().items()
            },
            "low_current_state_dict": (
                {k: v.detach().cpu().clone() for k, v in low_current_model.state_dict().items()}
                if low_current_model is not None
                else None
            ),
            "corr_mean": corr_mean.detach().cpu().clone(),
            "corr_std": corr_std.detach().cpu().clone(),
            "corr_scale_eval": float(test_eval_corr_scale),
            "meta": {
                "hidden_size": int(hidden_size),
                "num_hidden_layers": int(num_hidden_layers),
                "corr_hidden_size": int(corr_hidden_size),
                "corr_num_hidden_layers": int(corr_num_hidden_layers),
                "dropout_p": float(dropout_p),
                "residual_gating": bool(residual_gating),
                "split_embed": bool(split_embed),
                "low_current_gate": bool(low_current_gate),
                "low_current_exp": bool(low_current_exp),
                "gate_temperature": float(gate_temperature),
                "gate_shared_layers": int(gate_shared_layers),
                "gate_exp_hidden_size": int(gate_exp_hidden_size),
                "gate_exp_num_layers": int(gate_exp_num_layers),
                "learnable_gate_temp": bool(learnable_gate_temp),
                "disable_vcorr": bool(disable_vcorr),
                "correction_scale_scope": "high_current_transient_only",
                "gate_aux_loss_weight": float(gate_aux_loss_weight),
                "gate_inference_only": bool(gate_inference_only),
                "test_downsample_factor": int(test_downsample_factor),
                "test_downsample_mode": str(test_downsample_mode),
                "test_downsample_keep_last": bool(test_downsample_keep_last),
            },
        }
        torch.save(fold_best_payload, fold_best_model_path)
        fold_best_model_paths.append(fold_best_model_path)
        print(f"[CV] Saved: {fold_best_model_path}")

        fold_test_mse_best = evaluate_mse(
            test_eval_dataset,
            kinetics_model=kinetics_model,
            corr_model=corr_model,
            low_current_model=low_current_model,
            corr_scale=test_eval_corr_scale,
        )
        fold_region_stats = evaluate_error_region_stats(
            test_eval_dataset,
            kinetics_model=kinetics_model,
            corr_model=corr_model,
            low_current_model=low_current_model,
            corr_scale=test_eval_corr_scale,
            current_abs_threshold=LOW_CURRENT_ABS_THRESHOLD,
            current_scale_to_physical=CURRENT_SCALE_TO_PHYSICAL,
        )
        fold_overlay_path = save_test_voltage_overlay(
            dataset=test_eval_dataset,
            test_name=test_name,
            kinetics_model=kinetics_model,
            corr_model=corr_model,
            low_current_model=low_current_model,
            output_dir=output_dir,
            run_name=run_name,
            corr_scale=test_eval_corr_scale,
        )
        if fold_overlay_path is not None:
            fold_test_overlay_plot_paths.append(fold_overlay_path)
            print(f"[CV] Saved: {fold_overlay_path}")
        fold_txt_path = save_test_voltage_txt(
            dataset=test_eval_dataset,
            test_name=test_name,
            kinetics_model=kinetics_model,
            corr_model=corr_model,
            low_current_model=low_current_model,
            output_dir=output_dir,
            run_name=run_name,
            corr_scale=test_eval_corr_scale,
        )
        if fold_txt_path is not None:
            fold_test_voltage_txt_paths.append(fold_txt_path)
            print(f"[CV] Saved: {fold_txt_path}")
        low_region = fold_region_stats["regions"]["absI_lt_threshold"]
        high_region = fold_region_stats["regions"]["absI_ge_threshold"]
        cv_low_count += int(low_region["count"])
        cv_low_sse += float(low_region["sse"])
        cv_low_ae += (
            float(low_region["count"] * low_region["mae"])
            if low_region["count"] > 0
            else 0.0
        )
        cv_high_count += int(high_region["count"])
        cv_high_sse += float(high_region["sse"])
        cv_high_ae += (
            float(high_region["count"] * high_region["mae"])
            if high_region["count"] > 0
            else 0.0
        )

        fold_best_rows.append(
            {
                "test_name": test_name,
                "best_epoch": best_epoch,
                "best_train_mse": best_train_mse,
                "best_test_mse": best_test_mse,
                "best_eval_epoch": best_eval_epoch,
                "best_eval_test_mse": float(fold_test_mse_best),
                "lowI_error_fraction": float(low_region["sse_fraction"]),
                "lowI_sample_fraction": float(low_region["count_fraction"]),
            }
        )
    # Early stopping can leave tail epochs as all-NaN across folds.
    # Compute means with explicit valid-count handling to avoid RuntimeWarning.
    train_valid_counts = np.sum(~np.isnan(train_loss_mat), axis=0).astype(np.float64)
    test_valid_counts = np.sum(~np.isnan(test_loss_mat), axis=0).astype(np.float64)
    avg_train = np.full((epochs,), np.nan, dtype=np.float64)
    avg_test = np.full((epochs,), np.nan, dtype=np.float64)
    np.divide(
        np.nansum(train_loss_mat, axis=0),
        train_valid_counts,
        out=avg_train,
        where=train_valid_counts > 0,
    )
    np.divide(
        np.nansum(test_loss_mat, axis=0),
        test_valid_counts,
        out=avg_test,
        where=test_valid_counts > 0,
    )

    valid_epoch_mask = (~np.isnan(avg_train)) | (~np.isnan(avg_test))
    if not np.any(valid_epoch_mask):
        raise RuntimeError("No valid CV epochs were produced.")
    valid_epoch_idx = np.where(valid_epoch_mask)[0]
    epoch_axis = valid_epoch_idx + 1
    avg_train = avg_train[valid_epoch_idx]
    avg_test = avg_test[valid_epoch_idx]

    tag = "_".join(trajectory_names)
    batch_tag = f"b{traj_batch_size}" if traj_batch_size is not None else "bfull"
    hparam_tag = f"opt{optimizer_name}_lrK{_fmt_tag_float(lr_k)}_lrC{_fmt_tag_float(lr_c)}_{batch_tag}"
    if init_method is not None:
        hparam_tag = f"{hparam_tag}_init{init_method}"
    if grad_clip_norm is not None:
        hparam_tag = f"{hparam_tag}_clip{_fmt_tag_float(grad_clip_norm)}"
    if int(freeze_corr_epochs) > 0:
        hparam_tag = f"{hparam_tag}_frzC{int(freeze_corr_epochs)}"
    if int(corr_ramp_epochs) > 0:
        hparam_tag = f"{hparam_tag}_rampC{int(corr_ramp_epochs)}"
    if bool(freeze_kinetics_in_stage2):
        hparam_tag = f"{hparam_tag}_frzK2"
    hparam_tag = f"{hparam_tag}_sepSch"
    if str(loss_type).lower().strip() != "mse":
        hparam_tag = f"{hparam_tag}_loss{loss_type}"
    if float(low_current_weight) != 1.0:
        hparam_tag = f"{hparam_tag}_wLowI{_fmt_tag_float(low_current_weight)}"
    if bool(corr_zero_last_layer):
        hparam_tag = f"{hparam_tag}_corr0last"
    if bool(residual_gating):
        hparam_tag = f"{hparam_tag}_rgate"
    if bool(low_current_exp):
        hparam_tag = f"{hparam_tag}_lowIexp"
    if bool(low_current_gate):
        hparam_tag = f"{hparam_tag}_lcgate_t{_fmt_tag_float(gate_temperature)}"
        if bool(gate_temp_anneal):
            hparam_tag = f"{hparam_tag}_anneal{_fmt_tag_float(gate_temp_start)}"
        if int(gate_shared_layers) > 0:
            hparam_tag = (
                f"{hparam_tag}_sh{int(gate_shared_layers)}"
                f"_eH{int(gate_exp_hidden_size)}_eL{int(gate_exp_num_layers)}"
            )
    if float(vcorr_l2_lambda) > 0:
        hparam_tag = f"{hparam_tag}_vcL2{_fmt_tag_float(vcorr_l2_lambda)}"
    if bool(disable_vcorr):
        hparam_tag = f"{hparam_tag}_noVcorr"
    hparam_tag = f"{hparam_tag}_sch{scheduler_name}"
    if str(scheduler_name).lower().strip() == "step" and lr_step_size is not None:
        hparam_tag = f"{hparam_tag}_step{int(lr_step_size)}_g{_fmt_tag_float(lr_gamma)}"
    elif str(scheduler_name).lower().strip() == "plateau":
        hparam_tag = (
            f"{hparam_tag}_pf{_fmt_tag_float(plateau_factor)}"
            f"_pp{int(plateau_patience)}"
            f"_pth{_fmt_tag_float(plateau_threshold)}"
            f"_pcd{int(plateau_cooldown)}"
            f"_pmin{_fmt_tag_float(plateau_min_lr)}"
        )
    elif str(scheduler_name).lower().strip() == "cosine":
        if cosine_tmax_auto:
            hparam_tag = (
                f"{hparam_tag}_cTAK{cosine_tmax_k}_AC{cosine_tmax_c}"
                f"_cEta{_fmt_tag_float(cosine_eta_min)}"
            )
        else:
            hparam_tag = (
                f"{hparam_tag}_cT{int(cosine_t_max)}"
                f"_cEta{_fmt_tag_float(cosine_eta_min)}"
            )
        if max(int(cosine_warm_k), int(cosine_warm_c)) > 0:
            hparam_tag = f"{hparam_tag}_cWU{int(cosine_warm_k)}-{int(cosine_warm_c)}"
    if int(early_stopping_patience) > 0:
        hparam_tag = (
            f"{hparam_tag}_esP{int(early_stopping_patience)}"
            f"_d{_fmt_tag_float(early_stopping_min_delta)}"
        )
    file_prefix = run_name
    config_path = os.path.join(output_dir, f"{file_prefix}_cv_config.json")
    config_payload = {
        "run_name": run_name,
        "hparam_tag": hparam_tag,
        "trajectory_tag": tag,
        "trajectory_names": trajectory_names,
        "scheduler": scheduler_name,
        "cosine_tmax_auto": bool(cosine_tmax_auto),
        "cosine_tmax_k": int(cosine_tmax_k),
        "cosine_tmax_c": int(cosine_tmax_c),
        "cosine_warm_k": int(cosine_warm_k),
        "cosine_warm_c": int(cosine_warm_c),
        "cosine_restart_t0": cosine_restart_t0,
        "cosine_restart_t_mult": int(cosine_restart_t_mult),
        "loss_type": loss_type,
        "low_current_weight": float(low_current_weight),
        "residual_gating": bool(residual_gating),
        "split_embed": bool(split_embed),
        "low_current_exp": bool(low_current_exp),
        "low_current_gate": bool(low_current_gate),
        "fixed_test_name": fixed_test_name,
        "disable_vcorr": bool(disable_vcorr),
        "correction_scale_scope": "high_current_transient_only",
        "gate_aux_loss_weight": float(gate_aux_loss_weight),
        "gate_inference_only": bool(gate_inference_only),
        "test_downsample_factor": int(test_downsample_factor),
        "test_downsample_mode": str(test_downsample_mode),
        "test_downsample_keep_last": bool(test_downsample_keep_last),
        "gate_temperature": float(gate_temperature) if low_current_gate else None,
        "gate_shared_layers": int(gate_shared_layers) if low_current_gate else None,
        "gate_exp_hidden_size": int(gate_exp_hidden_size) if low_current_gate else None,
        "gate_exp_num_layers": int(gate_exp_num_layers) if low_current_gate else None,
        "epochs": int(epochs),
        "seed": int(seed),
    }
    with open(config_path, "w") as f:
        json.dump(config_payload, f, indent=2)

    log_path = os.path.join(output_dir, f"{file_prefix}_avg_loss.txt")
    with open(log_path, "w") as f:
        f.write("Epoch,avg_train_mse,avg_test_mse\n")
        for e, tr, te in zip(epoch_axis, avg_train, avg_test):
            f.write(f"{e},{tr},{te}\n")

    fold_best_log_path = os.path.join(
        output_dir,
        f"{file_prefix}_fold_best.txt",
    )
    with open(fold_best_log_path, "w") as f:
        f.write(
            "test_name,best_epoch,best_train_mse,best_test_mse,"
            "best_eval_epoch,best_eval_test_mse,lowI_error_fraction,lowI_sample_fraction\n"
        )
        for row in fold_best_rows:
            f.write(
                f"{row['test_name']},{row['best_epoch']},{row['best_train_mse']},{row['best_test_mse']},"
                f"{row['best_eval_epoch']},{row['best_eval_test_mse']},"
                f"{row['lowI_error_fraction']},{row['lowI_sample_fraction']}\n"
            )

    cv_error_region_stats = build_error_region_stats(
        low_count=cv_low_count,
        low_sse=cv_low_sse,
        low_ae=cv_low_ae,
        high_count=cv_high_count,
        high_sse=cv_high_sse,
        high_ae=cv_high_ae,
        current_abs_threshold=1e-3,
    )

    best_avg_idx = int(np.nanargmin(avg_test))
    best_avg_epoch = int(epoch_axis[best_avg_idx])
    best_avg_train = float(avg_train[best_avg_idx])
    best_avg_test = float(avg_test[best_avg_idx])

    print(f"[CV] Saved: {log_path}")
    print(f"[CV] Saved: {online_log_path}")
    print(f"[CV] Saved: {fold_best_log_path}")
    print(f"[CV] Saved: {config_path}")
    print(
        f"[CV] Best avg epoch {best_avg_epoch} | "
        f"avg train {best_avg_train:.6f} | avg test {best_avg_test:.6f}"
    )
    print(
        "[CV] Best-model test SSE fraction from |I|<1e-3: "
        f"{cv_error_region_stats['regions']['absI_lt_threshold']['sse_fraction']:.4f} | "
        f"sample fraction: {cv_error_region_stats['regions']['absI_lt_threshold']['count_fraction']:.4f}"
    )

    return {
        "avg_train_mse": avg_train,
        "avg_test_mse": avg_test,
        "best_avg_epoch": best_avg_epoch,
        "best_avg_train_mse": best_avg_train,
        "best_avg_test_mse": best_avg_test,
        "fold_best_log_path": fold_best_log_path,
        "fold_test_overlay_plot_paths": fold_test_overlay_plot_paths,
        "fold_test_voltage_txt_paths": fold_test_voltage_txt_paths,
        "fold_best_model_paths": fold_best_model_paths,
        "log_path": log_path,
        "online_log_path": online_log_path,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LOOCV for NN kinetics + correction.")
    parser.add_argument(
        "--run-name",
        type=str,
        default=DEFAULT_RUN_NAME,
        help="Prefix used for saved filenames in output_dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join("Results", "20260309"),
        help="Directory to save outputs (logs, plots).",
    )
    parser.add_argument(
        "--processed-segments-dir",
        type=str,
        default=os.path.join("Data", "Processed_segments"),
        help="Root folder containing per-trajectory segment CSV folders.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help=(
            "Learning rate (used for both nets unless --lr-kinetics/--lr-corr are set)."
        ),
    )
    parser.add_argument(
        "--lr-kinetics",
        type=float,
        default=0.01,
        help="Learning rate for kinetics network (overrides --lr).",
    )
    parser.add_argument(
        "--lr-corr",
        type=float,
        default=0.01,
        help="Learning rate for correction network (overrides --lr).",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=["step", "plateau", "cosine", "none", "off"],
        help="LR scheduler type. Use 'none' or 'off' to disable.",
    )
    parser.add_argument(
        "--lr-step-size",
        type=int,
        default=2000,
        help="StepLR step size in epochs (used when --scheduler step).",
    )
    parser.add_argument(
        "--lr-gamma",
        type=float,
        default=0.1,
        help="StepLR decay factor gamma (used when --scheduler step).",
    )
    parser.add_argument(
        "--plateau-factor",
        type=float,
        default=0.5,
        help="ReduceLROnPlateau multiplicative factor (used when --scheduler plateau).",
    )
    parser.add_argument(
        "--plateau-patience",
        type=int,
        default=500,
        help="ReduceLROnPlateau patience in scheduler steps (used when --scheduler plateau).",
    )
    parser.add_argument(
        "--plateau-threshold",
        type=float,
        default=1e-3,
        help="ReduceLROnPlateau relative threshold (used when --scheduler plateau).",
    )
    parser.add_argument(
        "--plateau-cooldown",
        type=int,
        default=1,
        help="ReduceLROnPlateau cooldown in scheduler steps (used when --scheduler plateau).",
    )
    parser.add_argument(
        "--plateau-min-lr",
        type=float,
        default=1e-5,
        help="ReduceLROnPlateau minimum LR (used when --scheduler plateau).",
    )
    parser.add_argument(
        "--cosine-t-max",
        type=int,
        default=None,
        help=(
            "CosineAnnealingLR T_max in epochs (used when --scheduler cosine). "
            "Default None uses --epochs."
        ),
    )
    parser.add_argument(
        "--cosine-eta-min",
        type=float,
        default=0.0,
        help="CosineAnnealingLR eta_min (used when --scheduler cosine).",
    )
    parser.add_argument(
        "--cosine-warm-up",
        type=int,
        default=50,
        help=(
            "Warm-up epochs for cosine scheduler. If >0, uses linear warm-up "
            "from 0.01*LR to LR before cosine decay."
        ),
    )
    parser.add_argument(
        "--cosine-restart-t0",
        type=int,
        default=None,
        help=(
            "If set, use CosineAnnealingWarmRestarts (SGDR) with this initial "
            "cycle length T_0. Overrides --cosine-t-max and --cosine-warm-up."
        ),
    )
    parser.add_argument(
        "--cosine-restart-t-mult",
        type=int,
        default=1,
        help=(
            "Cycle length multiplier for warm restarts. T_mult=1 gives fixed-length "
            "cycles, T_mult=2 doubles each cycle. Only used with --cosine-restart-t0."
        ),
    )
    parser.add_argument(
        "--cosine-print-every",
        type=int,
        default=50,
        help=(
            "For --scheduler cosine, print LR changes at most every N epochs "
            "(plot still marks all LR changes)."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5000,
        help="Number of training epochs per fold.",
    )
    parser.add_argument(
        "--init",
        type=str,
        default="xavier_tanh",
        choices=[
            "xavier_uniform",
            "xavier_normal",
            "xavier_tanh",
            "kaiming_uniform",
            "kaiming_normal",
            "orthogonal",
        ],
        help="Optional initialization method for nn.Linear layers.",
    )
    parser.add_argument(
        "--traj-batch-size",
        type=int,
        default=6,
        help=(
            "Number of trajectories per optimizer step. "
            "Default None uses full-dataset (all training trajectories) per step."
        ),
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["adam", "adamw", "sgd"],
        help="Optimizer type.",
    )
    parser.add_argument(
        "--loss-type",
        type=str,
        default="mse",
        choices=["mse", "huber"],
        help="Training loss type (Huber uses fixed internal delta).",
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,
        help="SGD momentum (only used if --optimizer sgd).",
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=2.0,
        help="If set, clip gradient global norm to this value before optimizer step.",
    )
    parser.add_argument(
        "--corr-hidden-size",
        type=int,
        default=64,
        help="Hidden size for the correction network.",
    )
    parser.add_argument(
        "--corr-num-hidden-layers",
        type=int,
        default=3,
        help="Number of hidden layers for the correction network.",
    )
    parser.add_argument(
        "--residual-gating",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable optional residual gating in NN_corr: "
            "v_corr = raw_corr * sigmoid(gate(x))."
        ),
    )
    parser.add_argument(
        "--split-embed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Split correction input into time (3-dim) and current (6-dim) groups, "
            "project each to hidden_size/2 before feeding into trunk."
        ),
    )
    parser.add_argument(
        "--freeze-corr-epochs",
        type=int,
        default=0,
        help="Freeze correction network parameters for the first N epochs (per fold).",
    )
    parser.add_argument(
        "--corr-ramp-epochs",
        type=int,
        default=0,
        help=(
            "After the frozen stage, linearly ramp correction contribution from 0->1 "
            "over this many epochs (per fold). Default 0 enables correction immediately."
        ),
    )
    parser.add_argument(
        "--freeze-kinetics-in-stage2",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "If set, freeze NN_K after stage-1 (when correction net is unfrozen). "
            "This is only valid for two-stage training (--freeze-corr-epochs > 0)."
        ),
    )
    parser.add_argument(
        "--corr-zero-last-layer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Zero-init correction net final Linear layer (recommended).",
    )
    parser.add_argument(
        "--vcorr-l2-lambda",
        type=float,
        default=0.0,
        help="If >0, adds lambda * mean((corr_scale*v_corr)^2) to the loss.",
    )
    parser.add_argument(
        "--low-current-weight",
        type=float,
        default=1.0,
        help=(
            "Soft weight for MSE contributions when |I|<0.001 (physical current). "
            "1.0 disables weighting; values in (0,1) down-weight low-current points."
        ),
    )
    parser.add_argument(
        "--low-current-exp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable physics-based exponential decay equation for |I| < 0.001 A/cm^2. "
            "When enabled, V = A*exp(-(t_rel/tau)^beta) replaces the main equation for low-current segments. "
            "Mutually exclusive with --low-current-gate."
        ),
    )
    parser.add_argument(
        "--low-current-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable soft-gated MoE dual-head architecture for low-current handling. "
            "Mutually exclusive with --low-current-exp."
        ),
    )
    parser.add_argument(
        "--gate-temperature",
        type=float,
        default=0.0001,
        help="Temperature for the current-magnitude sigmoid gate (in A/cm^2). Default 0.0001.",
    )
    parser.add_argument(
        "--gate-shared-layers",
        type=int,
        default=1,
        help="Number of shared trunk layers before branching into corr/exp heads. Only used with --low-current-gate.",
    )
    parser.add_argument(
        "--gate-exp-hidden-size",
        type=int,
        default=16,
        help="Hidden size for the exponential branch MLP. Only used with --gate-shared-layers > 0.",
    )
    parser.add_argument(
        "--gate-exp-num-layers",
        type=int,
        default=1,
        help="Number of hidden layers in the exponential branch MLP. Only used with --gate-shared-layers > 0.",
    )
    parser.add_argument(
        "--learnable-gate-temp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Make the gate temperature a learnable parameter.",
    )
    parser.add_argument(
        "--gate-aux-loss-weight",
        type=float,
        default=0.5,
        help="Weight for auxiliary expert-domain loss (direct MSE of exp branch on low-I samples). 0 disables.",
    )
    parser.add_argument(
        "--gate-inference-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bypass gate during training loss. Gate applied only at eval/inference.",
    )
    parser.add_argument(
        "--gate-temp-anneal",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Anneal gate temperature from --gate-temp-start to --gate-temperature over training (cosine decay).",
    )
    parser.add_argument(
        "--gate-temp-start",
        type=float,
        default=0.01,
        help="Starting (warm) temperature for annealing. Default 0.01.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=5000,
        help="Early stopping patience in epochs on fold validation loss. 0 disables.",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=1e-6,
        help="Minimum validation-loss improvement to reset early-stopping patience.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="Save CV checkpoint every N epochs inside each fold.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for model initialization and training.",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default="",
        help="Path to CV checkpoint for resume.",
    )
    parser.add_argument(
        "--auto-resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Auto-resume from default checkpoint in output dir when available.",
    )
    parser.add_argument(
        "--fixed-test-name",
        type=str,
        default=None,
        help=(
            "If set, only run the fold with this held-out trajectory "
            "(e.g., CM_01)."
        ),
    )
    parser.add_argument(
        "--disable-vcorr",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Disable high-current correction term by forcing corr_scale=0 in "
            "both training and evaluation; retain the low-current response "
            "when --low-current-gate or --low-current-exp is enabled."
        ),
    )
    parser.add_argument(
        "--test-downsample-factor",
        type=int,
        default=1,
        help=(
            "Downsample factor for test-time evaluation/exports. "
            "1 disables downsampling; 10 keeps about 1/10 points."
        ),
    )
    parser.add_argument(
        "--test-downsample-mode",
        type=str,
        default="start",
        choices=["start", "center", "end"],
        help=(
            "Point kept in each downsampling block: "
            "start (first), center, or end (last)."
        ),
    )
    parser.add_argument(
        "--test-downsample-keep-last",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Always keep the final test sample after downsampling.",
    )

    args = parser.parse_args()
    if args.low_current_exp and args.low_current_gate:
        parser.error("--low-current-exp and --low-current-gate are mutually exclusive.")

    run_leave_one_out_cv(
        trajectory_names=[
            "I1",
            "I2",
            "I3",
            "S1",
            "S2",
            "S3",
            "C1",
            "C2",
            "C3",
            "C4",
            "C5",
            "R1",
            "R2",
            "R3",
            "CM_01",
        ],
        hidden_size=64,
        num_hidden_layers=2,
        corr_hidden_size=args.corr_hidden_size,
        corr_num_hidden_layers=args.corr_num_hidden_layers,
        lr=args.lr,
        lr_kinetics=args.lr_kinetics,
        lr_corr=args.lr_corr,
        weight_decay=1e-5,
        smoothness_lambda=1e-3,
        dropout_p=0.0,
        epochs=args.epochs,
        traj_batch_size=args.traj_batch_size,
        optimizer_name=args.optimizer,
        momentum=args.momentum,
        scheduler_name=args.scheduler,
        lr_step_size=args.lr_step_size,
        lr_gamma=args.lr_gamma,
        plateau_factor=args.plateau_factor,
        plateau_patience=args.plateau_patience,
        plateau_threshold=args.plateau_threshold,
        plateau_cooldown=args.plateau_cooldown,
        plateau_min_lr=args.plateau_min_lr,
        cosine_t_max=args.cosine_t_max,
        cosine_eta_min=args.cosine_eta_min,
        cosine_warm_up=args.cosine_warm_up,
        cosine_print_every=args.cosine_print_every,
        cosine_restart_t0=args.cosine_restart_t0,
        cosine_restart_t_mult=args.cosine_restart_t_mult,
        init_method=args.init,
        grad_clip_norm=args.grad_clip_norm,
        freeze_corr_epochs=args.freeze_corr_epochs,
        corr_ramp_epochs=args.corr_ramp_epochs,
        freeze_kinetics_in_stage2=args.freeze_kinetics_in_stage2,
        residual_gating=args.residual_gating,
        split_embed=args.split_embed,
        corr_zero_last_layer=args.corr_zero_last_layer,
        vcorr_l2_lambda=args.vcorr_l2_lambda,
        low_current_weight=args.low_current_weight,
        low_current_exp=args.low_current_exp,
        low_current_gate=args.low_current_gate,
        gate_temperature=args.gate_temperature,
        gate_shared_layers=args.gate_shared_layers,
        gate_exp_hidden_size=args.gate_exp_hidden_size,
        gate_exp_num_layers=args.gate_exp_num_layers,
        learnable_gate_temp=args.learnable_gate_temp,
        gate_temp_anneal=args.gate_temp_anneal,
        gate_temp_start=args.gate_temp_start,
        gate_aux_loss_weight=args.gate_aux_loss_weight,
        gate_inference_only=args.gate_inference_only,
        loss_type=args.loss_type,
        run_name=args.run_name,
        output_dir=args.output_dir,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        seed=args.seed,
        checkpoint_every=args.checkpoint_every,
        resume_from=args.resume_from,
        auto_resume=args.auto_resume,
        fixed_test_name=args.fixed_test_name,
        disable_vcorr=args.disable_vcorr,
        processed_segments_dir=args.processed_segments_dir,
        test_downsample_factor=args.test_downsample_factor,
        test_downsample_mode=args.test_downsample_mode,
        test_downsample_keep_last=args.test_downsample_keep_last,
    )
