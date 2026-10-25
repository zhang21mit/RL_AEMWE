# -*- coding: utf-8 -*-
"""
NN kinetics + segment-stat voltage correction model for IV trajectories (AEMWE).

Data source:
  Data/Processed_segments/<protocol>/segment_001.csv, segment_002.csv, ...

For each protocol, segment CSVs are concatenated in segment-number order to
recover the full trajectory.

Model:
  For |I| >= 0.001 A/cm^2:
    V_pred = V0(I) + f(I) * tau + Vcorr(features_9)
  For |I| < 0.001 A/cm^2:
    V_pred = A * exp(-(t_relative / tau)^beta)
    where [A, tau, beta] are event-specific parameters predicted from corr features.
  where NN_kin(I) -> [f, g1, g2, g3], and tau follows the original dtau terms.

Correction features (9 dims) for a sample in segment k:
  [dur(k-2), startI(k-2), endI(k-2),
   dur(k-1), startI(k-1), endI(k-1),
   t_relative(k), startI(k), current(k)]

e.g command
python .\train_IV_nn_corrVolt_segmentStat.py --optimizer adamw --lr 0.01 --lr-step-size 2000 --init xavier_tanh --grad-clip-norm 2.0 --grad-monitor --epochs 5000 --holdout-names C3 --run-name "holdoutC3_adamw_lr001_clip1"
"""

import csv
import json
import math
import os
import random
import re

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import init as nn_init
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    ReduceLROnPlateau,
    StepLR,
)

HUBER_DELTA = 0.01
LOW_CURRENT_ABS_THRESHOLD = 2e-3
CURRENT_SCALE_TO_PHYSICAL = 4.0


class WarmupThenCosineScheduler:
    """
    Chainable warmup + cosine scheduler without deprecated epoch-style stepping.
    """

    def __init__(self, optimizer, warm_up, t_max, eta_min=0.0, start_factor=0.01):
        self.optimizer = optimizer
        self.warm_up = int(warm_up)
        self.t_max = int(t_max)
        self.eta_min = float(eta_min)
        self.start_factor = float(start_factor)
        self.base_lrs = [float(pg["lr"]) for pg in self.optimizer.param_groups]
        self.step_count = 0
        self.cosine_span = max(1, self.t_max - self.warm_up)

        if self.warm_up > 0:
            init_factor = self.start_factor
            for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                pg["lr"] = base_lr * init_factor

    def step(self):
        self.step_count += 1
        if self.warm_up > 0 and self.step_count <= self.warm_up:
            alpha = float(self.step_count) / float(self.warm_up)
            factor = self.start_factor + (1.0 - self.start_factor) * alpha
            for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                pg["lr"] = base_lr * factor
            return

        k = self.step_count - self.warm_up
        progress = min(max(float(k), 0.0), float(self.cosine_span)) / float(
            self.cosine_span
        )
        cosine_coeff = 0.5 * (1.0 + np.cos(np.pi * progress))
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = self.eta_min + (base_lr - self.eta_min) * cosine_coeff

    def state_dict(self):
        return {
            "warm_up": self.warm_up,
            "t_max": self.t_max,
            "eta_min": self.eta_min,
            "start_factor": self.start_factor,
            "base_lrs": list(self.base_lrs),
            "step_count": int(self.step_count),
            "cosine_span": int(self.cosine_span),
        }

    def load_state_dict(self, state_dict):
        self.warm_up = int(state_dict["warm_up"])
        self.t_max = int(state_dict["t_max"])
        self.eta_min = float(state_dict["eta_min"])
        self.start_factor = float(state_dict["start_factor"])
        self.base_lrs = [float(x) for x in state_dict["base_lrs"]]
        self.step_count = int(state_dict["step_count"])
        self.cosine_span = int(state_dict["cosine_span"])


def build_optimizer(
    optimizer_name,
    parameters,
    lr,
    weight_decay=0.0,
    momentum=0.9,
):
    name = str(optimizer_name).lower().strip()
    if name == "adam":
        return Adam(parameters, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return AdamW(parameters, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return SGD(parameters, lr=lr, momentum=momentum, weight_decay=weight_decay)
    raise ValueError(
        f"Unknown optimizer '{optimizer_name}'. Use one of: adam, adamw, sgd."
    )


def _fmt_tag_float(x):
    """
    Compact float formatting for filenames.
    Examples: 0.005 -> '0p005', 1e-4 -> '1em04'
    """
    s = f"{float(x):g}"
    return s.replace("-", "m").replace(".", "p")


def build_lr_scheduler(
    optimizer,
    scheduler_name="step",
    lr_step_size=None,
    lr_gamma=0.1,
    plateau_factor=0.5,
    plateau_patience=100,
    plateau_threshold=1e-4,
    plateau_cooldown=0,
    plateau_min_lr=0.0,
    cosine_t_max=None,
    cosine_eta_min=0.0,
    cosine_warm_up=50,
    cosine_restart_t0=None,
    cosine_restart_t_mult=1,
):
    """
    Build LR scheduler.
    Supported scheduler_name: step, plateau, cosine, none.
    If cosine_restart_t0 is set (>0), uses CosineAnnealingWarmRestarts (SGDR)
    instead of single-decay cosine.
    """
    name = str(scheduler_name).lower().strip()
    if name in {"none", "off", "disabled"}:
        return None
    if name == "step":
        if lr_step_size is None:
            return None
        if int(lr_step_size) <= 0:
            raise ValueError("lr_step_size must be a positive int or None.")
        if not (0.0 < float(lr_gamma) < 1.0):
            raise ValueError("lr_gamma must be in (0, 1).")
        return StepLR(optimizer, step_size=int(lr_step_size), gamma=float(lr_gamma))
    if name == "plateau":
        if not (0.0 < float(plateau_factor) < 1.0):
            raise ValueError("plateau_factor must be in (0, 1).")
        if int(plateau_patience) < 0:
            raise ValueError("plateau_patience must be >= 0.")
        if float(plateau_threshold) < 0:
            raise ValueError("plateau_threshold must be >= 0.")
        if int(plateau_cooldown) < 0:
            raise ValueError("plateau_cooldown must be >= 0.")
        if float(plateau_min_lr) < 0:
            raise ValueError("plateau_min_lr must be >= 0.")
        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(plateau_factor),
            patience=int(plateau_patience),
            threshold=float(plateau_threshold),
            threshold_mode="rel",
            cooldown=int(plateau_cooldown),
            min_lr=float(plateau_min_lr),
        )
    if name == "cosine":
        if float(cosine_eta_min) < 0:
            raise ValueError("cosine_eta_min must be >= 0.")

        if cosine_restart_t0 is not None and int(cosine_restart_t0) > 0:
            return CosineAnnealingWarmRestarts(
                optimizer,
                T_0=int(cosine_restart_t0),
                T_mult=int(cosine_restart_t_mult),
                eta_min=float(cosine_eta_min),
            )

        t_max = cosine_t_max
        if t_max is None:
            raise ValueError("cosine_t_max must be provided for cosine scheduler.")
        if int(t_max) <= 0:
            raise ValueError("cosine_t_max must be >= 1.")
        warm_up = int(cosine_warm_up)
        if warm_up < 0:
            raise ValueError("cosine_warm_up must be >= 0.")
        if warm_up > 0:
            if warm_up >= int(t_max):
                raise ValueError("cosine_warm_up must be < cosine_t_max.")
            return WarmupThenCosineScheduler(
                optimizer,
                warm_up=warm_up,
                t_max=int(t_max),
                eta_min=float(cosine_eta_min),
                start_factor=0.01,
            )
        return CosineAnnealingLR(
            optimizer,
            T_max=int(t_max),
            eta_min=float(cosine_eta_min),
        )
    raise ValueError(
        f"Unknown scheduler '{scheduler_name}'. Use one of: step, plateau, cosine, none."
    )


def apply_linear_init(model, init_method=None):
    """
    Optional initialization for nn.Linear layers.

    If init_method is None, does nothing (keeps PyTorch defaults).
    """
    if init_method is None:
        return

    method = str(init_method).lower().strip()
    if method not in {
        "xavier_uniform",
        "xavier_normal",
        "xavier_tanh",
        "kaiming_uniform",
        "kaiming_normal",
        "orthogonal",
    }:
        raise ValueError(
            "Unknown init_method. Use one of: "
            "xavier_uniform, xavier_normal, xavier_tanh, "
            "kaiming_uniform, kaiming_normal, orthogonal"
        )

    gain_tanh = nn_init.calculate_gain("tanh")

    for m in model.modules():
        if isinstance(m, nn.Linear):
            if method == "xavier_uniform":
                nn_init.xavier_uniform_(m.weight, gain=1.0)
            elif method == "xavier_normal":
                nn_init.xavier_normal_(m.weight, gain=1.0)
            elif method == "xavier_tanh":
                nn_init.xavier_uniform_(m.weight, gain=gain_tanh)
            elif method == "kaiming_uniform":
                nn_init.kaiming_uniform_(m.weight, nonlinearity="relu")
            elif method == "kaiming_normal":
                nn_init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif method == "orthogonal":
                nn_init.orthogonal_(m.weight, gain=1.0)

            if m.bias is not None:
                nn_init.zeros_(m.bias)


def zero_last_linear_layer(model):
    # Prefer explicit correction output head if present.
    if hasattr(model, "out_head") and isinstance(model.out_head, nn.Linear):
        nn_init.zeros_(model.out_head.weight)
        if model.out_head.bias is not None:
            nn_init.zeros_(model.out_head.bias)
        return

    last_linear = None
    for m in model.modules():
        if isinstance(m, nn.Linear):
            last_linear = m
    if last_linear is None:
        return
    nn_init.zeros_(last_linear.weight)
    if last_linear.bias is not None:
        nn_init.zeros_(last_linear.bias)


def apply_corr_normalization(dataset, corr_mean, corr_std):
    for dp in dataset:
        dp["corr_x"] = (dp["corr_x"] - corr_mean) / corr_std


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
                dp["t_relative_raw"],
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


def set_requires_grad(module, requires_grad: bool):
    for p in module.parameters():
        p.requires_grad = requires_grad


def correction_scale(epoch, freeze_corr_epochs=0, corr_ramp_epochs=0):
    """
    Option A + warm ramp:
      - corr_scale = 0 for the first `freeze_corr_epochs` epochs
      - then linearly ramp corr_scale from 0->1 over `corr_ramp_epochs` epochs
      - then corr_scale = 1

    If freeze_corr_epochs == 0, ramp begins at epoch 1.
    """
    freeze = int(freeze_corr_epochs)
    ramp = int(corr_ramp_epochs)
    if freeze < 0 or ramp < 0:
        raise ValueError("freeze_corr_epochs and corr_ramp_epochs must be >= 0")
    e = int(epoch)
    if e <= freeze:
        return 0.0
    if ramp <= 0:
        return 1.0
    t = e - freeze
    if t <= ramp:
        return float(t) / float(ramp)
    return 1.0


def grad_l2_norm(params, device):
    total = torch.zeros((), device=device)
    for p in params:
        if p.grad is None:
            continue
        total = total + p.grad.detach().pow(2).sum()
    return torch.sqrt(total).item()


def _segment_id_from_name(filename):
    m = re.match(r"segment_(\d+)\.csv$", filename)
    if not m:
        return None
    return int(m.group(1))


def _list_segment_files(protocol_dir):
    files = []
    for name in os.listdir(protocol_dir):
        sid = _segment_id_from_name(name)
        if sid is not None:
            files.append((sid, name))
    files.sort(key=lambda x: x[0])
    return files


def _read_segment_rows(path):
    rows = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def _to_float(row, key, default=0.0):
    v = row.get(key, "")
    if v is None or v == "":
        return default
    return float(v)


def load_traj(
    trajname,
    device,
    fitted_params=None,
    processed_segments_dir=os.path.join("Data", "Processed_segments"),
):
    if fitted_params is None:
        raise ValueError("fitted_params must be provided")

    protocol_dir = os.path.join(processed_segments_dir, trajname)
    if not os.path.isdir(protocol_dir):
        raise FileNotFoundError(f"Protocol folder not found: {protocol_dir}")

    segment_files = _list_segment_files(protocol_dir)
    if not segment_files:
        raise ValueError(f"No segment_*.csv files found in {protocol_dir}")

    seg_meta = {}
    seg_rows = {}
    for sid, filename in segment_files:
        full_path = os.path.join(protocol_dir, filename)
        rows = _read_segment_rows(full_path)
        if len(rows) == 0:
            continue
        seg_rows[sid] = rows
        start_current = _to_float(rows[0], "Current_A", 0.0)
        end_current = _to_float(rows[-1], "Current_A", start_current)
        duration_s = _to_float(rows[-1], "t_relative_s", 0.0)
        seg_meta[sid] = {
            "duration_s": duration_s,
            "start_current_A": start_current,
            "end_current_A": end_current,
        }

    t_vals = []
    v_vals = []
    i_vals = []
    corr_feats = []
    seg_idx_vals = []

    for sid, _filename in segment_files:
        rows = seg_rows.get(sid, [])
        if len(rows) == 0:
            continue

        cur_seg_start = _to_float(rows[0], "Current_A", 0.0)
        prev2 = seg_meta.get(
            sid - 2, {"duration_s": 0.0, "start_current_A": 0.0, "end_current_A": 0.0}
        )
        prev1 = seg_meta.get(
            sid - 1, {"duration_s": 0.0, "start_current_A": 0.0, "end_current_A": 0.0}
        )

        for row in rows:
            t_s = _to_float(row, "t_s", 0.0)
            v_v = _to_float(row, "Voltage_V", 0.0)
            cur_a = _to_float(row, "Current_A", 0.0)
            t_rel = _to_float(row, "t_relative_s", 0.0)
            seg_idx = int(_to_float(row, "segment_index", float(sid)))

            t_vals.append(t_s)
            v_vals.append(v_v)
            # Keep current scaling consistent with previous training scripts.
            i_vals.append(cur_a / 4.0)
            seg_idx_vals.append(seg_idx)

            corr_feats.append(
                [
                    prev2["duration_s"],
                    prev2["start_current_A"],
                    prev2["end_current_A"],
                    prev1["duration_s"],
                    prev1["start_current_A"],
                    prev1["end_current_A"],
                    t_rel,
                    cur_seg_start,
                    cur_a,
                ]
            )

    if len(t_vals) == 0:
        raise ValueError(
            f"No usable points found for protocol {trajname} in {protocol_dir}"
        )

    t = torch.tensor(t_vals, dtype=torch.float32, device=device)
    V = torch.tensor(v_vals, dtype=torch.float32, device=device)
    I = torch.tensor(i_vals, dtype=torch.float32, device=device)
    corr_x = torch.tensor(corr_feats, dtype=torch.float32, device=device)
    segment_index = torch.tensor(seg_idx_vals, dtype=torch.int64, device=device)

    V0_data = fitted_params[trajname + "_activate_bench"]
    V0 = torch.tensor(
        [V0_data["a"], V0_data["b"], V0_data["c"], V0_data["d"] - 0.01],
        dtype=torch.float32,
        device=device,
    )

    output = {
        "t": t,
        "I": I,
        "V": V,
        "V0": V0,
        "segment_index": segment_index,
        "corr_x": corr_x,
        # Raw t_relative for low-current event-specific decay equation.
        "t_relative_raw": corr_x[:, 6].clone(),
        "info": {},
    }
    return output


def active(p, I):
    return p[0] + p[1] * I + p[2] * torch.log(I + torch.abs(p[3]) + 0.01)


class CurrentToKineticsNN(nn.Module):
    def __init__(self, hidden_size=64, num_hidden_layers=2, dropout_p=0.0):
        super().__init__()
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")
        layers = [nn.Linear(1, hidden_size), nn.Tanh()]
        if dropout_p > 0:
            layers.append(nn.Dropout(p=dropout_p))
        for _ in range(num_hidden_layers - 1):
            layers.extend([nn.Linear(hidden_size, hidden_size), nn.Tanh()])
            if dropout_p > 0:
                layers.append(nn.Dropout(p=dropout_p))
        layers.append(nn.Linear(hidden_size, 4))
        self.net = nn.Sequential(*layers)

    def forward(self, I):
        x = I.reshape(-1, 1)
        y = self.net(x)
        f = y[:, 0]
        g = F.softplus(y[:, 1:])
        return torch.stack([f, g[:, 0], g[:, 1], g[:, 2]], dim=1)


class VoltageCorrectionNN(nn.Module):
    # Feature indices for the split-projection embedding.
    # corr_x layout: [dur(k-2), startI(k-2), endI(k-2),
    #                  dur(k-1), startI(k-1), endI(k-1),
    #                  t_relative, startI(k), current(k)]
    _TIME_INDICES = [0, 3, 6]  # dur(k-2), dur(k-1), t_relative
    _CURRENT_INDICES = [1, 2, 4, 5, 7, 8]  # startI/endI for k-2,k-1,k + current

    def __init__(
        self,
        input_dim=9,
        hidden_size=64,
        num_hidden_layers=2,
        dropout_p=0.0,
        residual_gating=False,
        split_embed=False,
        low_current_gate=False,
        gate_temperature=0.0002,
        gate_threshold=LOW_CURRENT_ABS_THRESHOLD,
        gate_shared_layers=0,
        gate_exp_hidden_size=16,
        gate_exp_num_layers=1,
        learnable_gate_temp=False,
    ):
        super().__init__()
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")
        self.residual_gating = bool(residual_gating)
        self.split_embed = bool(split_embed)
        self.low_current_gate = bool(low_current_gate)
        self.gate_threshold = float(gate_threshold)
        self.learnable_gate_temp = bool(learnable_gate_temp) and self.low_current_gate
        if self.learnable_gate_temp:
            import math

            init_raw = math.log(math.expm1(float(gate_temperature)))
            self.log_temperature = nn.Parameter(torch.tensor(init_raw))
            self.gate_temperature = float(gate_temperature)
        else:
            self.log_temperature = None
            self.gate_temperature = float(gate_temperature)

        if self.split_embed:
            t_dim = len(self._TIME_INDICES)
            i_dim = len(self._CURRENT_INDICES)
            half = hidden_size // 2
            self.time_proj = nn.Sequential(nn.Linear(t_dim, half), nn.Tanh())
            self.current_proj = nn.Sequential(
                nn.Linear(i_dim, hidden_size - half), nn.Tanh()
            )
            trunk_input_dim = hidden_size
        else:
            self.time_proj = None
            self.current_proj = None
            trunk_input_dim = input_dim

        if self.low_current_gate and gate_shared_layers > 0:
            shared_depth = min(int(gate_shared_layers), num_hidden_layers)
            shared_layers = [nn.Linear(trunk_input_dim, hidden_size), nn.Tanh()]
            if dropout_p > 0:
                shared_layers.append(nn.Dropout(p=dropout_p))
            for _ in range(shared_depth - 1):
                shared_layers.extend([nn.Linear(hidden_size, hidden_size), nn.Tanh()])
                if dropout_p > 0:
                    shared_layers.append(nn.Dropout(p=dropout_p))
            self.shared_trunk = nn.Sequential(*shared_layers)

            corr_remaining = num_hidden_layers - shared_depth
            if corr_remaining > 0:
                corr_layers = []
                for _ in range(corr_remaining):
                    corr_layers.extend([nn.Linear(hidden_size, hidden_size), nn.Tanh()])
                    if dropout_p > 0:
                        corr_layers.append(nn.Dropout(p=dropout_p))
                self.corr_branch = nn.Sequential(*corr_layers)
            else:
                self.corr_branch = nn.Identity()

            exp_layers = []
            exp_in = hidden_size
            for i in range(int(gate_exp_num_layers)):
                exp_layers.extend(
                    [nn.Linear(exp_in, int(gate_exp_hidden_size)), nn.Tanh()]
                )
                exp_in = int(gate_exp_hidden_size)
            self.exp_branch = nn.Sequential(*exp_layers)
            self.exp_out = nn.Linear(exp_in, 3)
            self.trunk = None
        else:
            self.shared_trunk = None
            self.corr_branch = None
            self.exp_branch = None
            self.exp_out = None
            layers = [nn.Linear(trunk_input_dim, hidden_size), nn.Tanh()]
            if dropout_p > 0:
                layers.append(nn.Dropout(p=dropout_p))
            for _ in range(num_hidden_layers - 1):
                layers.extend([nn.Linear(hidden_size, hidden_size), nn.Tanh()])
                if dropout_p > 0:
                    layers.append(nn.Dropout(p=dropout_p))
            self.trunk = nn.Sequential(*layers)

        self.out_head = nn.Linear(hidden_size, 1)
        self.gate_head = nn.Linear(hidden_size, 1) if self.residual_gating else None
        self.exp_head = (
            nn.Linear(hidden_size, 3)
            if self.low_current_gate and gate_shared_layers <= 0
            else None
        )

    def get_temperature(self):
        """Return gate temperature as a differentiable tensor or float."""
        if self.log_temperature is not None:
            return F.softplus(self.log_temperature) + 1e-8
        return self.gate_temperature

    def set_temperature(self, value):
        """Override gate temperature (used by annealing schedule)."""
        self.gate_temperature = float(value)

    def forward(self, x):
        if self.split_embed:
            x_t = x[:, self._TIME_INDICES]
            x_i = x[:, self._CURRENT_INDICES]
            h_t = self.time_proj(x_t)
            h_i = self.current_proj(x_i)
            h = torch.cat([h_t, h_i], dim=1)
        else:
            h = x

        if self.shared_trunk is not None:
            h_shared = self.shared_trunk(h)
            h_corr = self.corr_branch(h_shared)
            raw_corr = self.out_head(h_corr).reshape(-1)
            if self.gate_head is not None:
                gate = torch.sigmoid(self.gate_head(h_corr).reshape(-1))
                raw_corr = raw_corr * gate
            h_exp = self.exp_branch(h_shared)
            exp_raw = self.exp_out(h_exp)
            return raw_corr, exp_raw

        h = self.trunk(h)
        raw_corr = self.out_head(h).reshape(-1)
        if self.gate_head is not None:
            gate = torch.sigmoid(self.gate_head(h).reshape(-1))
            raw_corr = raw_corr * gate
        if self.exp_head is None:
            return raw_corr
        exp_raw = self.exp_head(h)
        return raw_corr, exp_raw


class LowCurrentEventDecayNN(nn.Module):
    # Same corr_x layout/split strategy as VoltageCorrectionNN.
    _TIME_INDICES = VoltageCorrectionNN._TIME_INDICES
    _CURRENT_INDICES = VoltageCorrectionNN._CURRENT_INDICES

    def __init__(
        self,
        input_dim=9,
        hidden_size=16,
        num_hidden_layers=1,
        dropout_p=0.0,
        split_embed=False,
    ):
        super().__init__()
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")
        self.split_embed = bool(split_embed)

        if self.split_embed:
            t_dim = len(self._TIME_INDICES)
            i_dim = len(self._CURRENT_INDICES)
            half = hidden_size // 2
            self.time_proj = nn.Sequential(nn.Linear(t_dim, half), nn.Tanh())
            self.current_proj = nn.Sequential(
                nn.Linear(i_dim, hidden_size - half), nn.Tanh()
            )
            trunk_input_dim = hidden_size
        else:
            self.time_proj = None
            self.current_proj = None
            trunk_input_dim = input_dim

        layers = [nn.Linear(trunk_input_dim, hidden_size), nn.Tanh()]
        if dropout_p > 0:
            layers.append(nn.Dropout(p=dropout_p))
        for _ in range(num_hidden_layers - 1):
            layers.extend([nn.Linear(hidden_size, hidden_size), nn.Tanh()])
            if dropout_p > 0:
                layers.append(nn.Dropout(p=dropout_p))
        self.trunk = nn.Sequential(*layers)
        # Raw outputs [A, tau, beta].
        self.out_head = nn.Linear(hidden_size, 3)

    def forward(self, x):
        if self.split_embed:
            x_t = x[:, self._TIME_INDICES]
            x_i = x[:, self._CURRENT_INDICES]
            h_t = self.time_proj(x_t)
            h_i = self.current_proj(x_i)
            h = torch.cat([h_t, h_i], dim=1)
        else:
            h = x
        h = self.trunk(h)
        return self.out_head(h)


def low_current_decay_voltage(t_relative_raw, decay_raw_params):
    """
    V = A * exp(-(t_rel / tau)^beta), with:
      A = softplus(raw_A) > 0
      tau = softplus(raw_tau) > 0
      beta = softplus(raw_beta) > 0
    """
    raw_A = decay_raw_params[:, 0]
    raw_tau = decay_raw_params[:, 1]
    raw_beta = decay_raw_params[:, 2]

    A = torch.clamp(F.softplus(raw_A), max=5.0)
    tau = torch.clamp(F.softplus(raw_tau), min=1e-6, max=1e4)
    beta = torch.clamp(F.softplus(raw_beta), min=1e-6, max=10.0)

    t_rel = torch.clamp(t_relative_raw, min=0.0)
    scaled = t_rel / tau
    # A tensor bound keeps MPS from conflating this tiny scalar floor with zero.
    scaled = torch.clamp(scaled, min=scaled.new_tensor(1e-12))
    exponent = torch.clamp(beta * torch.log(scaled), min=-80.0, max=80.0)
    scaled_pow_beta = torch.exp(exponent)
    return A * torch.exp(-scaled_pow_beta)


def build_event_decay_features(corr_x):
    """
    Build event-level features for [A, tau, beta] prediction.
    We keep the same 9-dim input layout as NN_corr, but remove point-wise time/current
    dependence so parameters are event-specific:
      - force t_relative feature to 0
      - tie current(k) to startI(k)
    """
    x = corr_x.clone()
    x[:, 6] = 0.0
    x[:, 8] = x[:, 7]
    return x


def predict(
    t,
    I,
    V0_params,
    corr_x,
    t_relative_raw,
    kinetics_model,
    corr_model,
    low_current_model=None,
    corr_scale=1.0,
    low_current_threshold=LOW_CURRENT_ABS_THRESHOLD,
    current_scale_to_physical=CURRENT_SCALE_TO_PHYSICAL,
):
    V0 = active(V0_params, I)
    kin = kinetics_model(I)
    f = kin[:, 0]
    g = [kin[:, 1], kin[:, 2], kin[:, 3]]

    dt = t[1:] - t[:-1]
    dI = I[1:] - I[:-1]
    dtau_0 = 0.5 * (g[0][1:] + g[0][:-1]) * dt
    dtau_1 = 0.5 * (g[1][1:] + g[1][:-1]) * torch.abs(dI)
    dtau_2 = 0.5 * (g[2][1:] + g[2][:-1]) * (dI**2) / dt
    dtau = (dtau_0 + dtau_1 + dtau_2) / 3600.0 / 24.0 / 30.0

    tau = torch.cumsum(dtau, dim=0)
    tau = torch.cat([torch.zeros([1], device=t.device), tau])

    use_gate = getattr(corr_model, "low_current_gate", False)
    cs = float(corr_scale)
    # corr_scale controls only the transient correction. The gated low-current
    # response uses separate outputs from this network and must remain active.
    if cs == 0.0 and not use_gate:
        v_corr = torch.zeros_like(V0)
        exp_raw = None
    else:
        corr_out = corr_model(corr_x)
        if use_gate:
            v_corr, exp_raw = corr_out
        else:
            v_corr = corr_out
            exp_raw = None
    v_main = V0 + f * tau + cs * v_corr

    if use_gate and exp_raw is not None:
        v_exp = low_current_decay_voltage(t_relative_raw, exp_raw)
        current_physical = I * float(current_scale_to_physical)
        temp = corr_model.get_temperature()
        current_gate = torch.sigmoid(
            (torch.abs(current_physical) - corr_model.gate_threshold) / temp
        )
        return current_gate * v_main + (1.0 - current_gate) * v_exp

    if low_current_model is not None:
        current_physical = I * float(current_scale_to_physical)
        low_mask = torch.abs(current_physical) < float(low_current_threshold)
        if not bool(torch.any(low_mask)):
            return v_main
        decay_raw = low_current_model(build_event_decay_features(corr_x))
        v_low = low_current_decay_voltage(
            t_relative_raw=t_relative_raw, decay_raw_params=decay_raw
        )
        return torch.where(low_mask, v_low, v_main)

    return v_main


def smoothness_regularizer_from_kin(I, kin_outputs):
    """
    Smoothness penalty for kinetics outputs as a function of current I.

    This computes a curvature-like penalty on kinetics_model(I) without
    re-evaluating the kinetics network, by sorting the already-computed outputs.
    """
    if I.numel() < 3:
        return I.new_tensor(0.0)

    perm = torch.argsort(I)
    I_sorted = I[perm]
    y_sorted = kin_outputs[perm]

    dI = torch.clamp(I_sorted[1:] - I_sorted[:-1], min=1e-6)
    dy = y_sorted[1:] - y_sorted[:-1]
    slopes = dy / dI[:, None]
    if slopes.shape[0] < 2:
        return I.new_tensor(0.0)
    return torch.mean((slopes[1:] - slopes[:-1]) ** 2)


def loss_function(
    dataset,
    kinetics_model,
    corr_model,
    low_current_model,
    smoothness_lambda=0.0,
    corr_scale=1.0,
    low_current_weight=1.0,
    low_current_threshold=LOW_CURRENT_ABS_THRESHOLD,
    current_scale_to_physical=CURRENT_SCALE_TO_PHYSICAL,
    loss_type="mse",
    gate_aux_loss_weight=0.0,
    gate_inference_only=False,
):
    mse_loss = 0.0
    smooth_reg = 0.0
    vcorr_reg = 0.0
    aux_loss = 0.0
    lt = str(loss_type).lower().strip()
    if lt == "mse":
        base_loss_fn = lambda pred, target: (target - pred) ** 2
    elif lt == "huber":
        # Huber / SmoothL1 in voltage units (fixed delta).
        def base_loss_fn(pred, target):
            e = target - pred
            ae = torch.abs(e)
            d = float(HUBER_DELTA)
            return torch.where(ae <= d, 0.5 * e * e, d * (ae - 0.5 * d))

    else:
        raise ValueError("loss_type must be 'mse' or 'huber'")

    for dp in dataset:
        t = dp["t"]
        I = dp["I"]
        V0_params = dp["V0"]
        corr_x = dp["corr_x"]
        t_relative_raw = dp["t_relative_raw"]

        V0 = active(V0_params, I)
        kin = kinetics_model(I)
        f = kin[:, 0]
        g = [kin[:, 1], kin[:, 2], kin[:, 3]]

        dt = t[1:] - t[:-1]
        dI = I[1:] - I[:-1]
        dtau_0 = 0.5 * (g[0][1:] + g[0][:-1]) * dt
        dtau_1 = 0.5 * (g[1][1:] + g[1][:-1]) * torch.abs(dI)
        dtau_2 = 0.5 * (g[2][1:] + g[2][:-1]) * (dI**2) / dt
        dtau = (dtau_0 + dtau_1 + dtau_2) / 3600.0 / 24.0 / 30.0

        tau = torch.cumsum(dtau, dim=0)
        tau = torch.cat([torch.zeros([1], device=t.device), tau])

        use_gate = getattr(corr_model, "low_current_gate", False)
        cs = float(corr_scale)
        # Retain the low-current outputs (and their auxiliary training loss)
        # when ablating only the transient correction.
        if cs == 0.0 and not use_gate:
            v_corr = torch.zeros_like(V0)
            exp_raw = None
        else:
            corr_out = corr_model(corr_x)
            if use_gate:
                v_corr, exp_raw = corr_out
            else:
                v_corr = corr_out
                exp_raw = None
        v_corr_scaled = cs * v_corr
        v_main = V0 + f * tau + v_corr_scaled

        current_physical = I * float(current_scale_to_physical)
        low_mask = torch.abs(current_physical) < float(low_current_threshold)

        if use_gate and exp_raw is not None:
            v_exp = low_current_decay_voltage(t_relative_raw, exp_raw)
            if gate_inference_only:
                V_pred = v_main
            else:
                temp = corr_model.get_temperature()
                current_gate = torch.sigmoid(
                    (torch.abs(current_physical) - corr_model.gate_threshold) / temp
                )
                V_pred = current_gate * v_main + (1.0 - current_gate) * v_exp
        elif low_current_model is not None:
            decay_raw = low_current_model(build_event_decay_features(corr_x))
            v_low = low_current_decay_voltage(
                t_relative_raw=t_relative_raw, decay_raw_params=decay_raw
            )
            V_pred = torch.where(low_mask, v_low, v_main)
        else:
            V_pred = v_main

        base_point_loss = base_loss_fn(V_pred, dp["V"])
        lw = float(low_current_weight)
        if lw != 1.0:
            weights = torch.ones_like(base_point_loss)
            weights[low_mask] = lw
            mse_weighted = torch.sum(weights * base_point_loss) / torch.clamp(
                torch.sum(weights), min=1e-12
            )
        else:
            mse_weighted = torch.mean(base_point_loss)
        mse_loss += mse_weighted / len(dataset)
        vcorr_reg += torch.mean(v_corr_scaled**2) / len(dataset)

        if smoothness_lambda > 0:
            smooth_reg += smoothness_regularizer_from_kin(I=I, kin_outputs=kin) / len(
                dataset
            )

        if use_gate and exp_raw is not None and float(gate_aux_loss_weight) > 0:
            if low_mask.any():
                v_exp_low = v_exp[low_mask]
                v_target_low = dp["V"][low_mask]
                aux_loss += torch.mean((v_target_low - v_exp_low) ** 2) / len(dataset)

    if smoothness_lambda <= 0:
        smooth_reg = torch.tensor(0.0, dtype=mse_loss.dtype, device=mse_loss.device)

    if isinstance(vcorr_reg, float):
        vcorr_reg = torch.tensor(0.0, dtype=mse_loss.dtype, device=mse_loss.device)

    total_loss = mse_loss + smoothness_lambda * smooth_reg
    if float(gate_aux_loss_weight) > 0 and not isinstance(aux_loss, float):
        total_loss = total_loss + float(gate_aux_loss_weight) * aux_loss
    return total_loss, mse_loss, smooth_reg, vcorr_reg


def normalize_correction_features(dataset, eps=1e-6):
    """
    Z-score normalize corr_x across the full training dataset.
    Returns (mean, std) for reuse at inference.
    """
    all_corr = torch.cat([dp["corr_x"] for dp in dataset], dim=0)
    corr_mean = torch.mean(all_corr, dim=0)
    corr_std = torch.std(all_corr, dim=0)
    corr_std = torch.clamp(corr_std, min=eps)

    for dp in dataset:
        dp["corr_x"] = (dp["corr_x"] - corr_mean) / corr_std

    return corr_mean, corr_std


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def export_squared_error_vs_time(
    kinetics_model,
    corr_model,
    low_current_model,
    dataset,
    traj_names,
    output_dir,
    run_name="nn_corrVolt",
):
    data_path = os.path.join(
        output_dir, f"{run_name}_squared_error_vs_time_all_trajectories.txt"
    )
    fig_path = os.path.join(
        output_dir, f"{run_name}_squared_error_vs_time_all_trajectories.png"
    )

    with torch.no_grad():
        with open(data_path, "w") as file:
            file.write("trajectory,time,error_squared\n")
            plt.figure()
            for name, dp in zip(traj_names, dataset):
                t = dp["t"]
                I = dp["I"]
                V_true = dp["V"]
                V_pred = predict(
                    t,
                    I,
                    dp["V0"],
                    dp["corr_x"],
                    dp["t_relative_raw"],
                    kinetics_model,
                    corr_model,
                    low_current_model=low_current_model,
                )
                err_sq = (V_pred - V_true) ** 2

                t_np = t.detach().cpu().numpy()
                err_sq_np = err_sq.detach().cpu().numpy()

                plt.plot(t_np, err_sq_np, label=name, linewidth=1.5)
                for ti, ei in zip(t_np, err_sq_np):
                    file.write(f"{name},{ti},{ei}\n")

            plt.xlabel("Time")
            plt.ylabel("(V_pred - V_true)^2")
            plt.title("Squared Voltage Error vs Time (All Trajectories)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(fig_path, dpi=300)
            plt.close()


def export_holdout_pred_vs_true_windows(
    kinetics_model,
    corr_model,
    low_current_model,
    dataset,
    traj_names,
    output_dir,
    run_name="nn_corrVolt",
    window_hours=10.0,
    suffix="holdout_final_epoch",
):
    """
    Save predicted-vs-true voltage plots on holdout trajectories for:
      1) full trajectory,
      2) first window_hours,
      3) last window_hours.
    Uses the current model parameters (typically called at end of training epoch loop).
    """
    if not dataset or not traj_names:
        return []

    kinetics_was_training = kinetics_model.training
    corr_was_training = corr_model.training
    low_current_was_training = (
        low_current_model.training if low_current_model is not None else False
    )
    kinetics_model.eval()
    corr_model.eval()
    if low_current_model is not None:
        low_current_model.eval()

    saved_paths = []

    def _plot_window(t_h, v_true, v_pred, mask, title, out_path):
        if int(np.sum(mask)) <= 0:
            return
        plt.figure(figsize=(10, 4.5))
        plt.plot(t_h[mask], v_true[mask], label="True voltage", linewidth=1.3)
        plt.plot(t_h[mask], v_pred[mask], label="Predicted voltage", linewidth=1.3)
        plt.xlabel("Time (hours)")
        plt.ylabel("Voltage (V)")
        plt.title(title)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path, dpi=300)
        plt.close()
        saved_paths.append(out_path)

    with torch.no_grad():
        for name, dp in zip(traj_names, dataset):
            t = dp["t"]
            I = dp["I"]
            V_true = dp["V"]
            V_pred = predict(
                t,
                I,
                dp["V0"],
                dp["corr_x"],
                dp["t_relative_raw"],
                kinetics_model,
                corr_model,
                low_current_model=low_current_model,
                corr_scale=1.0,
            )

            t_np = t.detach().cpu().numpy()
            v_true_np = V_true.detach().cpu().numpy()
            v_pred_np = V_pred.detach().cpu().numpy()
            if t_np.size == 0:
                continue

            t_hours = (t_np - float(t_np[0])) / 3600.0
            t_end_hours = float(t_hours[-1])
            win_h = float(max(window_hours, 0.0))

            mask_all = np.ones_like(t_hours, dtype=bool)
            mask_first = t_hours <= min(win_h, t_end_hours)
            mask_last = t_hours >= max(0.0, t_end_hours - win_h)

            base = f"{run_name}_{name}_{suffix}_predicted_vs_true_voltage"
            overall_path = os.path.join(output_dir, f"{base}_overall.png")
            first_path = os.path.join(output_dir, f"{base}_first_{int(win_h)}h.png")
            last_path = os.path.join(output_dir, f"{base}_last_{int(win_h)}h.png")

            _plot_window(
                t_hours,
                v_true_np,
                v_pred_np,
                mask_all,
                f"Predicted vs True Voltage ({name}) - Overall",
                overall_path,
            )
            _plot_window(
                t_hours,
                v_true_np,
                v_pred_np,
                mask_first,
                f"Predicted vs True Voltage ({name}) - First {win_h:g} Hours",
                first_path,
            )
            _plot_window(
                t_hours,
                v_true_np,
                v_pred_np,
                mask_last,
                f"Predicted vs True Voltage ({name}) - Last {win_h:g} Hours",
                last_path,
            )

    if kinetics_was_training:
        kinetics_model.train()
    if corr_was_training:
        corr_model.train()
    if low_current_was_training and low_current_model is not None:
        low_current_model.train()

    return saved_paths


def build_error_region_stats(
    low_count,
    low_sse,
    low_ae,
    high_count,
    high_sse,
    high_ae,
    current_abs_threshold=1e-3,
):
    total_count = int(low_count + high_count)
    total_sse = float(low_sse + high_sse)
    low_count_f = float(low_count / total_count) if total_count > 0 else 0.0
    high_count_f = float(high_count / total_count) if total_count > 0 else 0.0
    low_sse_f = float(low_sse / total_sse) if total_sse > 0 else 0.0
    high_sse_f = float(high_sse / total_sse) if total_sse > 0 else 0.0
    low_mse = float(low_sse / low_count) if low_count > 0 else float("nan")
    high_mse = float(high_sse / high_count) if high_count > 0 else float("nan")
    low_mae = float(low_ae / low_count) if low_count > 0 else float("nan")
    high_mae = float(high_ae / high_count) if high_count > 0 else float("nan")
    return {
        "current_abs_threshold": float(current_abs_threshold),
        "total_count": total_count,
        "total_sse": total_sse,
        "regions": {
            "absI_lt_threshold": {
                "count": int(low_count),
                "count_fraction": low_count_f,
                "sse": float(low_sse),
                "sse_fraction": low_sse_f,
                "mse": low_mse,
                "mae": low_mae,
            },
            "absI_ge_threshold": {
                "count": int(high_count),
                "count_fraction": high_count_f,
                "sse": float(high_sse),
                "sse_fraction": high_sse_f,
                "mse": high_mse,
                "mae": high_mae,
            },
        },
    }


def evaluate_error_region_stats(
    dataset,
    kinetics_model,
    corr_model,
    low_current_model,
    corr_scale=1.0,
    current_abs_threshold=LOW_CURRENT_ABS_THRESHOLD,
    current_scale_to_physical=CURRENT_SCALE_TO_PHYSICAL,
):
    kinetics_was_training = kinetics_model.training
    corr_was_training = corr_model.training
    low_current_was_training = (
        low_current_model.training if low_current_model is not None else False
    )
    kinetics_model.eval()
    corr_model.eval()
    if low_current_model is not None:
        low_current_model.eval()

    low_count = 0
    low_sse = 0.0
    low_ae = 0.0
    high_count = 0
    high_sse = 0.0
    high_ae = 0.0

    with torch.no_grad():
        for dp in dataset:
            v_pred = predict(
                dp["t"],
                dp["I"],
                dp["V0"],
                dp["corr_x"],
                dp["t_relative_raw"],
                kinetics_model,
                corr_model,
                low_current_model=low_current_model,
                corr_scale=corr_scale,
                low_current_threshold=current_abs_threshold,
                current_scale_to_physical=current_scale_to_physical,
            )
            err = v_pred - dp["V"]
            abs_err = torch.abs(err)
            sq_err = err**2

            current_physical = dp["I"] * float(current_scale_to_physical)
            low_mask = torch.abs(current_physical) < float(current_abs_threshold)
            high_mask = ~low_mask

            low_n = int(torch.sum(low_mask).item())
            high_n = int(torch.sum(high_mask).item())
            low_count += low_n
            high_count += high_n
            if low_n > 0:
                low_sse += float(torch.sum(sq_err[low_mask]).item())
                low_ae += float(torch.sum(abs_err[low_mask]).item())
            if high_n > 0:
                high_sse += float(torch.sum(sq_err[high_mask]).item())
                high_ae += float(torch.sum(abs_err[high_mask]).item())

    if kinetics_was_training:
        kinetics_model.train()
    if corr_was_training:
        corr_model.train()
    if low_current_was_training and low_current_model is not None:
        low_current_model.train()

    return build_error_region_stats(
        low_count=low_count,
        low_sse=low_sse,
        low_ae=low_ae,
        high_count=high_count,
        high_sse=high_sse,
        high_ae=high_ae,
        current_abs_threshold=current_abs_threshold,
    )


def save_error_region_distribution(
    stats,
    output_dir,
    run_name,
    suffix="test",
):
    txt_path = os.path.join(
        output_dir, f"{run_name}_error_region_distribution_{suffix}.txt"
    )
    png_path = os.path.join(
        output_dir, f"{run_name}_error_region_distribution_{suffix}.png"
    )

    th = float(stats["current_abs_threshold"])
    low = stats["regions"]["absI_lt_threshold"]
    high = stats["regions"]["absI_ge_threshold"]

    with open(txt_path, "w") as f:
        f.write("region,count,count_fraction,sse,sse_fraction,mse,mae\n")
        f.write(
            f"absI_lt_{th:g},{low['count']},{low['count_fraction']},"
            f"{low['sse']},{low['sse_fraction']},{low['mse']},{low['mae']}\n"
        )
        f.write(
            f"absI_ge_{th:g},{high['count']},{high['count_fraction']},"
            f"{high['sse']},{high['sse_fraction']},{high['mse']},{high['mae']}\n"
        )

    labels = [f"|I| < {th:g}", f"|I| >= {th:g}"]
    sample_fracs = [low["count_fraction"], high["count_fraction"]]
    error_fracs = [low["sse_fraction"], high["sse_fraction"]]

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.bar(labels, sample_fracs)
    plt.ylim(0, 1)
    plt.ylabel("Fraction")
    plt.title("Sample Fraction by Current Region")

    plt.subplot(1, 2, 2)
    plt.bar(labels, error_fracs)
    plt.ylim(0, 1)
    plt.ylabel("Fraction")
    plt.title("Squared Error Fraction by Current Region")

    plt.suptitle("Error Region Distribution")
    plt.tight_layout()
    plt.savefig(png_path, dpi=300)
    plt.close()

    return txt_path, png_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train NN kinetics + segment-stat voltage correction model."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="nn_corrVolt",
        help="Prefix used for saved filenames in output_dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join("Results", "20260309"),
        help="Directory to save outputs (model, logs, plots).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Compute device: 'cuda' or 'cpu'.",
    )
    parser.add_argument(
        "--fitted-params-file",
        type=str,
        default=os.path.join("Data", "Benchmark", "fitted_parameters.json"),
        help="Path to fitted_parameters.json containing V0 benchmark fits.",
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
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--traj-batch-size",
        type=int,
        default=6,
        help=(
            "Number of trajectories per optimizer step. "
            "Default None uses full-dataset (all trajectories) per step."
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
        help=(
            "Training loss type. Huber uses fixed delta " f"(delta={HUBER_DELTA:g})."
        ),
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,
        help="SGD momentum (only used if --optimizer sgd).",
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
        "--grad-monitor",
        action="store_true",
        help="If set, record and save gradient L2-norm per epoch.",
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=2.0,
        help="If set, clip gradient global norm to this value before optimizer step.",
    )
    parser.add_argument(
        "--holdout-names",
        type=str,
        default="C5",
        help=(
            "Comma-separated trajectory names to hold out as a test set "
            "(e.g. 'C3' or 'C3,R3'). Default '' trains on all trajectories."
        ),
    )
    parser.add_argument(
        "--eval-holdout-every",
        type=int,
        default=5,
        help="Evaluate holdout MSE every N epochs (only if --holdout-names is set).",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=5000,
        help=(
            "Early stopping patience measured in holdout evaluations. "
            "Only active when --holdout-names is set. 0 disables early stopping."
        ),
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=1e-6,
        help=(
            "Minimum holdout MSE improvement to reset early stopping patience "
            "(only used when early stopping is enabled)."
        ),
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
        help="Freeze correction network parameters for the first N epochs.",
    )
    parser.add_argument(
        "--corr-ramp-epochs",
        type=int,
        default=0,
        help=(
            "After the frozen stage, linearly ramp correction contribution from 0->1 "
            "over this many epochs. Default 0 enables correction immediately."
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
            "Uses a separate NN_lowI network with hard torch.where switch. Mutually exclusive with --low-current-gate."
        ),
    )
    parser.add_argument(
        "--low-current-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable soft-gated MoE dual-head architecture for low-current handling. "
            "NN_C gains a second head predicting [A, tau, beta] for exponential decay, "
            "and a smooth sigmoid gate based on |I| blends the two outputs. "
            "Mutually exclusive with --low-current-exp."
        ),
    )
    parser.add_argument(
        "--gate-temperature",
        type=float,
        default=0.0001,
        help=(
            "Temperature for the current-magnitude sigmoid gate (in A/cm^2). "
            "Smaller = sharper transition. Default 0.0001."
        ),
    )
    parser.add_argument(
        "--gate-shared-layers",
        type=int,
        default=1,
        help=(
            "Number of shared trunk layers before branching into corr/exp heads. "
            "0 means full trunk is shared (Phase 10a behavior). "
            ">0 branches after N shared layers. Only used with --low-current-gate."
        ),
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
        help="Make the gate temperature a learnable parameter (initialized at --gate-temperature).",
    )
    parser.add_argument(
        "--gate-aux-loss-weight",
        type=float,
        default=0.5,
        help="Weight for auxiliary expert-domain loss (direct MSE supervision of exp branch on low-I samples). 0 disables.",
    )
    parser.add_argument(
        "--gate-inference-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bypass gate during training (loss uses V_main like baseline). Gate is applied only at inference/eval. Requires --gate-aux-loss-weight > 0.",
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
        "--checkpoint-every",
        type=int,
        default=1,
        help="Save a full training checkpoint every N epochs.",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default="",
        help="Path to a saved training checkpoint to resume from.",
    )
    parser.add_argument(
        "--auto-resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If set and --resume-from is empty, resume from default checkpoint if it exists.",
    )
    args = parser.parse_args()
    if args.low_current_exp and args.low_current_gate:
        parser.error("--low-current-exp and --low-current-gate are mutually exclusive.")
    if args.gate_temp_anneal and args.learnable_gate_temp:
        parser.error(
            "--gate-temp-anneal and --learnable-gate-temp are mutually exclusive."
        )
    if args.gate_inference_only and not args.low_current_gate:
        parser.error("--gate-inference-only requires --low-current-gate.")
    if args.gate_inference_only and args.gate_aux_loss_weight <= 0:
        print("[Auto] --gate-inference-only requires aux loss; setting --gate-aux-loss-weight=1.0")
        args.gate_aux_loss_weight = 1.0

    random_seed = 42
    set_random_seed(random_seed)

    device = str(args.device).strip().lower()
    if device == "cuda" and not torch.cuda.is_available():
        print("[Info] CUDA is unavailable; falling back to CPU.")
        device = "cpu"
    if device not in {"cuda", "cpu"}:
        raise ValueError("--device must be 'cuda' or 'cpu'.")
    train_names = [
        "S1",
        "S2",
        "S3",
        "I1",
        "I2",
        "I3",
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",   
        "R1",
        "R2",
        "R3",
    ]  # edit if needed

    base_output_dir = args.output_dir
    output_dir = os.path.join(base_output_dir, args.run_name)
    os.makedirs(output_dir, exist_ok=True)
    file_prefix = args.run_name
    default_checkpoint_path = os.path.join(
        output_dir, f"{file_prefix}_train_checkpoint.pt"
    )
    resume_from = str(args.resume_from).strip()
    if not resume_from and bool(args.auto_resume) and os.path.exists(default_checkpoint_path):
        resume_from = default_checkpoint_path
        print(f"[Resume] Auto-resume from {resume_from}")
    if resume_from and not os.path.exists(resume_from):
        raise FileNotFoundError(f"--resume-from not found: {resume_from}")

    with open(args.fitted_params_file, "r") as file:
        fitted_params = json.load(file)

    holdout_names = [x.strip() for x in str(args.holdout_names).split(",") if x.strip()]
    for n in holdout_names:
        if n not in train_names:
            raise ValueError(
                f"Unknown holdout name '{n}'. Must be one of {train_names}."
            )

    effective_train_names = [n for n in train_names if n not in holdout_names]
    train_dataset = [
        load_traj(
            name,
            device,
            fitted_params,
            processed_segments_dir=args.processed_segments_dir,
        )
        for name in effective_train_names
    ]
    corr_mean, corr_std = normalize_correction_features(train_dataset)

    holdout_dataset = []
    if holdout_names:
        holdout_dataset = [
            load_traj(
                name,
                device,
                fitted_params,
                processed_segments_dir=args.processed_segments_dir,
            )
            for name in holdout_names
        ]
        apply_corr_normalization(holdout_dataset, corr_mean, corr_std)

    hidden_size = 64
    num_hidden_layers = 2
    corr_hidden_size = int(args.corr_hidden_size)
    corr_num_hidden_layers = int(args.corr_num_hidden_layers)
    lr_kinetics = args.lr if args.lr_kinetics is None else float(args.lr_kinetics)
    lr_corr = args.lr if args.lr_corr is None else float(args.lr_corr)
    weight_decay = 1e-5
    smoothness_lambda = 1e-3
    dropout_p = 0.0
    epochs = args.epochs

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
        residual_gating=args.residual_gating,
        split_embed=args.split_embed,
        low_current_gate=args.low_current_gate,
        gate_temperature=args.gate_temperature,
        gate_shared_layers=args.gate_shared_layers,
        gate_exp_hidden_size=args.gate_exp_hidden_size,
        gate_exp_num_layers=args.gate_exp_num_layers,
        learnable_gate_temp=args.learnable_gate_temp,
    ).to(device)
    apply_linear_init(kinetics_model, init_method=args.init)
    apply_linear_init(corr_model, init_method=args.init)
    if args.low_current_exp:
        low_current_hidden_size = 16
        low_current_num_hidden_layers = 1
        low_current_model = LowCurrentEventDecayNN(
            input_dim=9,
            hidden_size=low_current_hidden_size,
            num_hidden_layers=low_current_num_hidden_layers,
            dropout_p=dropout_p,
            split_embed=args.split_embed,
        ).to(device)
        apply_linear_init(low_current_model, init_method=args.init)
    else:
        low_current_model = None
        low_current_hidden_size = 0
        low_current_num_hidden_layers = 0
    if args.corr_zero_last_layer:
        zero_last_linear_layer(corr_model)
    if args.freeze_corr_epochs < 0:
        raise ValueError("--freeze-corr-epochs must be >= 0")
    if args.corr_ramp_epochs < 0:
        raise ValueError("--corr-ramp-epochs must be >= 0")
    if args.low_current_weight <= 0:
        raise ValueError("--low-current-weight must be > 0")
    if args.freeze_kinetics_in_stage2 and args.freeze_corr_epochs <= 0:
        raise ValueError(
            "--freeze-kinetics-in-stage2 requires two-stage training "
            "(set --freeze-corr-epochs > 0)."
        )
    if args.freeze_corr_epochs > 0:
        set_requires_grad(corr_model, False)
        if low_current_model is not None:
            set_requires_grad(low_current_model, False)

    cosine_tmax_auto = False
    cosine_tmax_k = (
        int(args.cosine_t_max) if args.cosine_t_max is not None else int(epochs)
    )
    cosine_tmax_c = (
        int(args.cosine_t_max) if args.cosine_t_max is not None else int(epochs)
    )
    if args.scheduler == "cosine":
        if args.cosine_t_max is None:
            cosine_tmax_auto = True
            if args.freeze_kinetics_in_stage2 and args.freeze_corr_epochs > 0:
                active_k = min(int(epochs), int(args.freeze_corr_epochs))
                active_c = max(0, int(epochs) - int(args.freeze_corr_epochs))
                cosine_tmax_k = max(1, active_k)
                cosine_tmax_c = max(1, active_c)
            else:
                cosine_tmax_k = max(1, int(epochs))
                cosine_tmax_c = max(1, int(epochs))
        else:
            cosine_tmax_k = max(1, int(args.cosine_t_max))
            cosine_tmax_c = max(1, int(args.cosine_t_max))

    cosine_warm_k = int(args.cosine_warm_up)
    cosine_warm_c = int(args.cosine_warm_up)
    if args.scheduler == "cosine":
        cosine_warm_k = min(cosine_warm_k, max(0, cosine_tmax_k - 1))
        cosine_warm_c = min(cosine_warm_c, max(0, cosine_tmax_c - 1))
        if cosine_tmax_auto:
            print(
                f"[Cosine auto] T_max K={cosine_tmax_k}, C={cosine_tmax_c} "
                "(based on active epochs)"
            )
        if cosine_warm_k != int(args.cosine_warm_up) or cosine_warm_c != int(
            args.cosine_warm_up
        ):
            print(
                f"[Cosine auto] warm-up adjusted to K={cosine_warm_k}, C={cosine_warm_c} "
                f"from requested {int(args.cosine_warm_up)}"
            )
        if args.cosine_restart_t0 is not None and int(args.cosine_restart_t0) > 0:
            print(
                f"[Cosine SGDR] warm restarts T_0={args.cosine_restart_t0}, "
                f"T_mult={args.cosine_restart_t_mult}"
            )

    optimizer_k = build_optimizer(
        optimizer_name=args.optimizer,
        parameters=kinetics_model.parameters(),
        lr=lr_kinetics,
        weight_decay=weight_decay,
        momentum=args.momentum,
    )
    optimizer_c = build_optimizer(
        optimizer_name=args.optimizer,
        parameters=(
            list(corr_model.parameters()) + list(low_current_model.parameters())
            if low_current_model is not None
            else list(corr_model.parameters())
        ),
        lr=lr_corr,
        weight_decay=weight_decay,
        momentum=args.momentum,
    )
    scheduler_k = build_lr_scheduler(
        optimizer=optimizer_k,
        scheduler_name=args.scheduler,
        lr_step_size=args.lr_step_size,
        lr_gamma=args.lr_gamma,
        plateau_factor=args.plateau_factor,
        plateau_patience=args.plateau_patience,
        plateau_threshold=args.plateau_threshold,
        plateau_cooldown=args.plateau_cooldown,
        plateau_min_lr=args.plateau_min_lr,
        cosine_t_max=cosine_tmax_k,
        cosine_eta_min=args.cosine_eta_min,
        cosine_warm_up=cosine_warm_k,
        cosine_restart_t0=args.cosine_restart_t0,
        cosine_restart_t_mult=args.cosine_restart_t_mult,
    )
    scheduler_c = build_lr_scheduler(
        optimizer=optimizer_c,
        scheduler_name=args.scheduler,
        lr_step_size=args.lr_step_size,
        lr_gamma=args.lr_gamma,
        plateau_factor=args.plateau_factor,
        plateau_patience=args.plateau_patience,
        plateau_threshold=args.plateau_threshold,
        plateau_cooldown=args.plateau_cooldown,
        plateau_min_lr=args.plateau_min_lr,
        cosine_t_max=cosine_tmax_c,
        cosine_eta_min=args.cosine_eta_min,
        cosine_warm_up=cosine_warm_c,
        cosine_restart_t0=args.cosine_restart_t0,
        cosine_restart_t_mult=args.cosine_restart_t_mult,
    )

    training_loss_l = []
    mse_loss_l = []
    reg_loss_l = []

    protocol_tag = "_".join(effective_train_names)
    hparam_tag = (
        f"opt{args.optimizer}"
        f"_lrK{_fmt_tag_float(lr_kinetics)}_lrC{_fmt_tag_float(lr_corr)}"
        f"_kL{num_hidden_layers}_kH{hidden_size}"
        f"_cL{corr_num_hidden_layers}_cH{corr_hidden_size}"
    )
    if args.init is not None:
        hparam_tag = f"{hparam_tag}_init{args.init}"
    if args.grad_clip_norm is not None:
        hparam_tag = f"{hparam_tag}_clip{_fmt_tag_float(args.grad_clip_norm)}"
    if args.traj_batch_size is not None:
        hparam_tag = f"{hparam_tag}_b{args.traj_batch_size}"
    hparam_tag = f"{hparam_tag}_sch{args.scheduler}"
    if args.scheduler == "step" and args.lr_step_size is not None:
        hparam_tag = f"{hparam_tag}_step{int(args.lr_step_size)}_g{_fmt_tag_float(args.lr_gamma)}"
    elif args.scheduler == "plateau":
        hparam_tag = (
            f"{hparam_tag}_pf{_fmt_tag_float(args.plateau_factor)}"
            f"_pp{int(args.plateau_patience)}"
            f"_pth{_fmt_tag_float(args.plateau_threshold)}"
            f"_pcd{int(args.plateau_cooldown)}"
            f"_pmin{_fmt_tag_float(args.plateau_min_lr)}"
        )
    elif args.scheduler == "cosine":
        if cosine_tmax_auto:
            hparam_tag = (
                f"{hparam_tag}_cTAK{cosine_tmax_k}_AC{cosine_tmax_c}"
                f"_cEta{_fmt_tag_float(args.cosine_eta_min)}"
            )
        else:
            hparam_tag = (
                f"{hparam_tag}_cT{int(args.cosine_t_max)}"
                f"_cEta{_fmt_tag_float(args.cosine_eta_min)}"
            )
        if max(int(cosine_warm_k), int(cosine_warm_c)) > 0:
            hparam_tag = f"{hparam_tag}_cWU{int(cosine_warm_k)}-{int(cosine_warm_c)}"
    if args.freeze_corr_epochs > 0:
        hparam_tag = f"{hparam_tag}_frzC{int(args.freeze_corr_epochs)}"
    if args.corr_ramp_epochs > 0:
        hparam_tag = f"{hparam_tag}_rampC{int(args.corr_ramp_epochs)}"
    if args.freeze_kinetics_in_stage2:
        hparam_tag = f"{hparam_tag}_frzK2"
    hparam_tag = f"{hparam_tag}_sepSch"
    if args.loss_type != "mse":
        hparam_tag = f"{hparam_tag}_loss{args.loss_type}"
    if float(args.low_current_weight) != 1.0:
        hparam_tag = f"{hparam_tag}_wLowI{_fmt_tag_float(args.low_current_weight)}"
    if args.corr_zero_last_layer:
        hparam_tag = f"{hparam_tag}_corr0last"
    if args.residual_gating:
        hparam_tag = f"{hparam_tag}_rgate"
    if args.low_current_exp:
        hparam_tag = f"{hparam_tag}_lowIexp"
    if args.low_current_gate:
        hparam_tag = f"{hparam_tag}_lcgate_t{_fmt_tag_float(args.gate_temperature)}"
        if args.learnable_gate_temp:
            hparam_tag = f"{hparam_tag}_learnT"
        if args.gate_temp_anneal:
            hparam_tag = f"{hparam_tag}_anneal{_fmt_tag_float(args.gate_temp_start)}"
        if float(args.gate_aux_loss_weight) > 0:
            hparam_tag = f"{hparam_tag}_aux{_fmt_tag_float(args.gate_aux_loss_weight)}"
        if args.gate_inference_only:
            hparam_tag = f"{hparam_tag}_infonly"
        if args.gate_shared_layers > 0:
            hparam_tag = (
                f"{hparam_tag}_sh{args.gate_shared_layers}"
                f"_eH{args.gate_exp_hidden_size}_eL{args.gate_exp_num_layers}"
            )
    if float(args.vcorr_l2_lambda) > 0:
        hparam_tag = f"{hparam_tag}_vcL2{_fmt_tag_float(args.vcorr_l2_lambda)}"
    if holdout_names:
        hparam_tag = f"{hparam_tag}_holdout{'-'.join(holdout_names)}"
    config_path = os.path.join(output_dir, f"{file_prefix}_config.json")
    config_payload = {
        "run_name": args.run_name,
        "hparam_tag": hparam_tag,
        "protocol_tag": protocol_tag,
        "train_names": effective_train_names,
        "holdout_names": holdout_names,
        "scheduler": args.scheduler,
        "cosine_tmax_auto": bool(cosine_tmax_auto),
        "cosine_tmax_k": int(cosine_tmax_k),
        "cosine_tmax_c": int(cosine_tmax_c),
        "cosine_warm_k": int(cosine_warm_k),
        "cosine_warm_c": int(cosine_warm_c),
        "cosine_restart_t0": args.cosine_restart_t0,
        "cosine_restart_t_mult": int(args.cosine_restart_t_mult),
        "loss_type": args.loss_type,
        "low_current_weight": float(args.low_current_weight),
        "residual_gating": bool(args.residual_gating),
        "split_embed": bool(args.split_embed),
        "low_current_exp": bool(args.low_current_exp),
        "low_current_gate": bool(args.low_current_gate),
        "low_current_threshold": float(LOW_CURRENT_ABS_THRESHOLD),
        "current_scale_to_physical": float(CURRENT_SCALE_TO_PHYSICAL),
        "args": vars(args),
    }
    if args.low_current_exp:
        config_payload["low_current_equation"] = "A*exp(-(t_rel/tau)^beta)"
        config_payload["low_current_hidden_size"] = int(low_current_hidden_size)
        config_payload["low_current_num_hidden_layers"] = int(
            low_current_num_hidden_layers
        )
    if args.low_current_gate:
        config_payload["low_current_gate_equation"] = (
            "gate*V_main + (1-gate)*A*exp(-(t_rel/tau)^beta)"
        )
        config_payload["gate_temperature"] = float(args.gate_temperature)
        config_payload["gate_threshold"] = float(LOW_CURRENT_ABS_THRESHOLD)
        config_payload["gate_shared_layers"] = int(args.gate_shared_layers)
        config_payload["gate_exp_hidden_size"] = int(args.gate_exp_hidden_size)
        config_payload["gate_exp_num_layers"] = int(args.gate_exp_num_layers)
        config_payload["learnable_gate_temp"] = bool(args.learnable_gate_temp)
        config_payload["gate_temp_anneal"] = bool(args.gate_temp_anneal)
        if args.gate_temp_anneal:
            config_payload["gate_temp_start"] = float(args.gate_temp_start)
        config_payload["gate_aux_loss_weight"] = float(args.gate_aux_loss_weight)
        config_payload["gate_inference_only"] = bool(args.gate_inference_only)
    with open(config_path, "w") as f:
        json.dump(config_payload, f, indent=2)

    log_path = os.path.join(output_dir, f"{file_prefix}_training_log.txt")
    log_mode = "a" if (resume_from and os.path.exists(log_path)) else "w"
    with open(log_path, log_mode) as file:
        if log_mode == "w":
            file.write("Training log\n")
            if holdout_names:
                file.write(
                    "Epoch, total loss, mse loss, smoothness reg, vcorr_l2, holdout_mse\n"
                )
            else:
                file.write("Epoch, total loss, mse loss, smoothness reg, vcorr_l2\n")

    grad_total_l = []
    grad_kin_l = []
    grad_corr_l = []
    grad_total_clipped_l = []
    grad_kin_clipped_l = []
    grad_corr_clipped_l = []
    if args.grad_monitor:
        grad_log_path = os.path.join(output_dir, f"{file_prefix}_grad_norm.txt")
        grad_mode = "a" if (resume_from and os.path.exists(grad_log_path)) else "w"
        with open(grad_log_path, grad_mode) as f:
            if grad_mode == "w":
                f.write(
                    "Epoch,grad_total_l2,grad_kinetics_l2,grad_correction_l2,"
                    "grad_total_l2_clipped,grad_kinetics_l2_clipped,grad_correction_l2_clipped\n"
                )

    gate_diag_path = None
    if args.low_current_gate:
        gate_diag_path = os.path.join(output_dir, f"{file_prefix}_gate_diagnostics.txt")
        gate_mode = "a" if (resume_from and os.path.exists(gate_diag_path)) else "w"
        with open(gate_diag_path, gate_mode) as f:
            if gate_mode == "w":
                f.write(
                    "epoch,temperature,grad_shared,grad_corr_branch,grad_exp_branch,"
                    "gate_mean,gate_min,gate_max,mean_A,mean_tau,mean_beta\n"
                )

    holdout_mse_l = []
    holdout_eval_corr_scale = 1.0
    if holdout_names:
        if args.eval_holdout_every <= 0:
            raise ValueError("--eval-holdout-every must be >= 1")
    if args.early_stopping_patience < 0:
        raise ValueError("--early-stopping-patience must be >= 0")
    if args.early_stopping_min_delta < 0:
        raise ValueError("--early-stopping-min-delta must be >= 0")
    if args.cosine_print_every <= 0:
        raise ValueError("--cosine-print-every must be >= 1")
    if args.checkpoint_every <= 0:
        raise ValueError("--checkpoint-every must be >= 1")
    early_stopping_enabled = bool(holdout_names) and args.early_stopping_patience > 0
    best_holdout_mse = float("inf")
    best_holdout_epoch = 0
    holdout_evals_without_improvement = 0
    best_kinetics_state = None
    best_corr_state = None
    best_low_current_state = None
    best_eval_epoch = 0
    best_eval_mse = float("inf")
    best_eval_kinetics_state = None
    best_eval_corr_state = None
    best_eval_low_current_state = None
    start_epoch = 1
    lr_change_epochs = set()

    def _pack_rng_state():
        state = {
            "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        }
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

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

    def _optimizer_to_device(optimizer_obj):
        for state in optimizer_obj.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(device)

    def _save_training_checkpoint(epoch_done):
        payload = {
            "epoch": int(epoch_done),
            "args": vars(args),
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
            "training_loss_l": training_loss_l,
            "mse_loss_l": mse_loss_l,
            "reg_loss_l": reg_loss_l,
            "holdout_mse_l": holdout_mse_l,
            "grad_total_l": grad_total_l,
            "grad_kin_l": grad_kin_l,
            "grad_corr_l": grad_corr_l,
            "grad_total_clipped_l": grad_total_clipped_l,
            "grad_kin_clipped_l": grad_kin_clipped_l,
            "grad_corr_clipped_l": grad_corr_clipped_l,
            "best_holdout_mse": best_holdout_mse,
            "best_holdout_epoch": best_holdout_epoch,
            "holdout_evals_without_improvement": holdout_evals_without_improvement,
            "best_kinetics_state": best_kinetics_state,
            "best_corr_state": best_corr_state,
            "best_low_current_state": best_low_current_state,
            "best_eval_epoch": best_eval_epoch,
            "best_eval_mse": best_eval_mse,
            "best_eval_kinetics_state": best_eval_kinetics_state,
            "best_eval_corr_state": best_eval_corr_state,
            "best_eval_low_current_state": best_eval_low_current_state,
            "lr_change_epochs": sorted(int(e) for e in lr_change_epochs),
            "rng_state": _pack_rng_state(),
        }
        torch.save(payload, default_checkpoint_path)

    if resume_from:
        ckpt = torch.load(resume_from, map_location=device)
        kinetics_model.load_state_dict(ckpt["kinetics_state_dict"])
        corr_model.load_state_dict(ckpt["corr_state_dict"])
        if low_current_model is not None and ckpt.get("low_current_state_dict") is not None:
            low_current_model.load_state_dict(ckpt["low_current_state_dict"])
        optimizer_k.load_state_dict(ckpt["optimizer_k_state_dict"])
        optimizer_c.load_state_dict(ckpt["optimizer_c_state_dict"])
        _optimizer_to_device(optimizer_k)
        _optimizer_to_device(optimizer_c)
        if scheduler_k is not None and ckpt.get("scheduler_k_state_dict") is not None:
            scheduler_k.load_state_dict(ckpt["scheduler_k_state_dict"])
        if scheduler_c is not None and ckpt.get("scheduler_c_state_dict") is not None:
            scheduler_c.load_state_dict(ckpt["scheduler_c_state_dict"])
        training_loss_l = list(ckpt.get("training_loss_l", []))
        mse_loss_l = list(ckpt.get("mse_loss_l", []))
        reg_loss_l = list(ckpt.get("reg_loss_l", []))
        holdout_mse_l = list(ckpt.get("holdout_mse_l", []))
        grad_total_l = list(ckpt.get("grad_total_l", []))
        grad_kin_l = list(ckpt.get("grad_kin_l", []))
        grad_corr_l = list(ckpt.get("grad_corr_l", []))
        grad_total_clipped_l = list(ckpt.get("grad_total_clipped_l", []))
        grad_kin_clipped_l = list(ckpt.get("grad_kin_clipped_l", []))
        grad_corr_clipped_l = list(ckpt.get("grad_corr_clipped_l", []))
        best_holdout_mse = float(ckpt.get("best_holdout_mse", best_holdout_mse))
        best_holdout_epoch = int(ckpt.get("best_holdout_epoch", best_holdout_epoch))
        holdout_evals_without_improvement = int(
            ckpt.get("holdout_evals_without_improvement", holdout_evals_without_improvement)
        )
        best_kinetics_state = ckpt.get("best_kinetics_state", best_kinetics_state)
        best_corr_state = ckpt.get("best_corr_state", best_corr_state)
        best_low_current_state = ckpt.get("best_low_current_state", best_low_current_state)
        best_eval_epoch = int(ckpt.get("best_eval_epoch", best_eval_epoch))
        best_eval_mse = float(ckpt.get("best_eval_mse", best_eval_mse))
        best_eval_kinetics_state = ckpt.get(
            "best_eval_kinetics_state", best_eval_kinetics_state
        )
        best_eval_corr_state = ckpt.get("best_eval_corr_state", best_eval_corr_state)
        best_eval_low_current_state = ckpt.get(
            "best_eval_low_current_state", best_eval_low_current_state
        )
        lr_change_epochs = set(int(e) for e in ckpt.get("lr_change_epochs", []))
        _unpack_rng_state(ckpt.get("rng_state"))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"[Resume] Loaded checkpoint {resume_from} (next epoch {start_epoch})")

    if args.freeze_corr_epochs > 0:
        if start_epoch <= args.freeze_corr_epochs:
            set_requires_grad(corr_model, False)
            if low_current_model is not None:
                set_requires_grad(low_current_model, False)
            set_requires_grad(kinetics_model, True)
        else:
            set_requires_grad(corr_model, True)
            if low_current_model is not None:
                set_requires_grad(low_current_model, True)
            set_requires_grad(kinetics_model, not args.freeze_kinetics_in_stage2)

    def _current_lr(optimizer_obj):
        if optimizer_obj is None or len(optimizer_obj.param_groups) == 0:
            return float("nan")
        return float(optimizer_obj.param_groups[0].get("lr", 0.0))

    n_traj = len(train_dataset)
    traj_batch_size = args.traj_batch_size
    if traj_batch_size is not None and traj_batch_size <= 0:
        raise ValueError("--traj-batch-size must be a positive int or None.")

    gate_anneal_active = bool(args.low_current_gate and args.gate_temp_anneal)
    gate_anneal_T_start = float(args.gate_temp_start) if gate_anneal_active else 0.0
    gate_anneal_T_end = float(args.gate_temperature) if gate_anneal_active else 0.0

    for epoch in range(start_epoch, epochs + 1):
        stop_early = False
        if gate_anneal_active:
            progress = (epoch - 1) / max(epochs - 1, 1)
            cur_T = gate_anneal_T_end + 0.5 * (
                gate_anneal_T_start - gate_anneal_T_end
            ) * (1 + math.cos(math.pi * progress))
            corr_model.set_temperature(cur_T)
        if args.freeze_corr_epochs > 0 and epoch == args.freeze_corr_epochs + 1:
            set_requires_grad(corr_model, True)
            if low_current_model is not None:
                set_requires_grad(low_current_model, True)
            if args.freeze_kinetics_in_stage2:
                set_requires_grad(kinetics_model, False)
                print(
                    "[Stage switch] correction unfrozen and kinetics frozen "
                    f"at epoch {epoch} (stage-2 correction-only training)"
                )

        corr_scale = correction_scale(
            epoch,
            freeze_corr_epochs=args.freeze_corr_epochs,
            corr_ramp_epochs=args.corr_ramp_epochs,
        )

        if traj_batch_size is None or traj_batch_size >= n_traj:
            optimizer_k.zero_grad()
            optimizer_c.zero_grad()
            # MSE is computed directly in voltage units (targets are not normalized).
            loss, mse_loss, smooth_reg, vcorr_reg = loss_function(
                train_dataset,
                kinetics_model,
                corr_model,
                low_current_model,
                smoothness_lambda=smoothness_lambda,
                corr_scale=corr_scale,
                low_current_weight=args.low_current_weight,
                loss_type=args.loss_type,
                gate_aux_loss_weight=args.gate_aux_loss_weight,
                gate_inference_only=args.gate_inference_only,
            )
            if float(args.vcorr_l2_lambda) > 0:
                loss = loss + float(args.vcorr_l2_lambda) * vcorr_reg
            loss.backward()

            kin_norm = grad_l2_norm(kinetics_model.parameters(), device=device)
            corr_norm = grad_l2_norm(corr_model.parameters(), device=device)
            low_event_norm = (
                grad_l2_norm(low_current_model.parameters(), device=device)
                if low_current_model is not None
                else 0.0
            )
            corr_branch_norm = float((corr_norm**2 + low_event_norm**2) ** 0.5)
            total_norm = float((kin_norm**2 + corr_norm**2 + low_event_norm**2) ** 0.5)

            if args.grad_clip_norm is not None:
                all_params = list(kinetics_model.parameters()) + list(
                    corr_model.parameters()
                )
                if low_current_model is not None:
                    all_params += list(low_current_model.parameters())
                clip_grad_norm_(all_params, max_norm=float(args.grad_clip_norm))

            kin_norm_c = grad_l2_norm(kinetics_model.parameters(), device=device)
            corr_norm_c = grad_l2_norm(corr_model.parameters(), device=device)
            low_event_norm_c = (
                grad_l2_norm(low_current_model.parameters(), device=device)
                if low_current_model is not None
                else 0.0
            )
            corr_branch_norm_c = float((corr_norm_c**2 + low_event_norm_c**2) ** 0.5)
            total_norm_c = float(
                (kin_norm_c**2 + corr_norm_c**2 + low_event_norm_c**2) ** 0.5
            )

            if args.grad_monitor:
                grad_total_l.append(total_norm)
                grad_kin_l.append(kin_norm)
                grad_corr_l.append(corr_branch_norm)
                grad_total_clipped_l.append(total_norm_c)
                grad_kin_clipped_l.append(kin_norm_c)
                grad_corr_clipped_l.append(corr_branch_norm_c)
            if any(p.requires_grad for p in kinetics_model.parameters()):
                optimizer_k.step()
            if any(p.requires_grad for p in corr_model.parameters()) or (
                low_current_model is not None
                and any(p.requires_grad for p in low_current_model.parameters())
            ):
                optimizer_c.step()

            training_loss = float(loss)
            mse_value = float(mse_loss)
            reg_value = float(smooth_reg)
            vcorr_value = float(vcorr_reg)
        else:
            idx = list(range(n_traj))
            random.shuffle(idx)

            batch_losses = []
            batch_mse = []
            batch_reg = []
            batch_vcorr = []
            batch_grad_total = []
            batch_grad_kin = []
            batch_grad_corr = []
            batch_grad_total_clipped = []
            batch_grad_kin_clipped = []
            batch_grad_corr_clipped = []
            for start in range(0, n_traj, traj_batch_size):
                batch_idx = idx[start : start + traj_batch_size]
                batch = [train_dataset[i] for i in batch_idx]

                optimizer_k.zero_grad()
                optimizer_c.zero_grad()
                loss, mse_loss, smooth_reg, vcorr_reg = loss_function(
                    batch,
                    kinetics_model,
                    corr_model,
                    low_current_model,
                    smoothness_lambda=smoothness_lambda,
                    corr_scale=corr_scale,
                    low_current_weight=args.low_current_weight,
                    loss_type=args.loss_type,
                    gate_aux_loss_weight=args.gate_aux_loss_weight,
                    gate_inference_only=args.gate_inference_only,
                )
                if float(args.vcorr_l2_lambda) > 0:
                    loss = loss + float(args.vcorr_l2_lambda) * vcorr_reg
                loss.backward()

                kin_norm = grad_l2_norm(kinetics_model.parameters(), device=device)
                corr_norm = grad_l2_norm(corr_model.parameters(), device=device)
                low_event_norm = (
                    grad_l2_norm(low_current_model.parameters(), device=device)
                    if low_current_model is not None
                    else 0.0
                )
                corr_branch_norm = float((corr_norm**2 + low_event_norm**2) ** 0.5)
                total_norm = float(
                    (kin_norm**2 + corr_norm**2 + low_event_norm**2) ** 0.5
                )

                if args.grad_clip_norm is not None:
                    all_params = list(kinetics_model.parameters()) + list(
                        corr_model.parameters()
                    )
                    if low_current_model is not None:
                        all_params += list(low_current_model.parameters())
                    clip_grad_norm_(all_params, max_norm=float(args.grad_clip_norm))

                kin_norm_c = grad_l2_norm(kinetics_model.parameters(), device=device)
                corr_norm_c = grad_l2_norm(corr_model.parameters(), device=device)
                low_event_norm_c = (
                    grad_l2_norm(low_current_model.parameters(), device=device)
                    if low_current_model is not None
                    else 0.0
                )
                corr_branch_norm_c = float(
                    (corr_norm_c**2 + low_event_norm_c**2) ** 0.5
                )
                total_norm_c = float(
                    (kin_norm_c**2 + corr_norm_c**2 + low_event_norm_c**2) ** 0.5
                )

                if args.grad_monitor:
                    batch_grad_total.append(total_norm)
                    batch_grad_kin.append(kin_norm)
                    batch_grad_corr.append(corr_branch_norm)
                    batch_grad_total_clipped.append(total_norm_c)
                    batch_grad_kin_clipped.append(kin_norm_c)
                    batch_grad_corr_clipped.append(corr_branch_norm_c)
                if any(p.requires_grad for p in kinetics_model.parameters()):
                    optimizer_k.step()
                if any(p.requires_grad for p in corr_model.parameters()) or (
                    low_current_model is not None
                    and any(p.requires_grad for p in low_current_model.parameters())
                ):
                    optimizer_c.step()

                batch_losses.append(float(loss))
                batch_mse.append(float(mse_loss))
                batch_reg.append(float(smooth_reg))
                batch_vcorr.append(float(vcorr_reg))

            training_loss = float(np.mean(batch_losses))
            mse_value = float(np.mean(batch_mse))
            reg_value = float(np.mean(batch_reg))
            vcorr_value = float(np.mean(batch_vcorr))
            if args.grad_monitor:
                grad_total_l.append(float(np.mean(batch_grad_total)))
                grad_kin_l.append(float(np.mean(batch_grad_kin)))
                grad_corr_l.append(float(np.mean(batch_grad_corr)))
                grad_total_clipped_l.append(float(np.mean(batch_grad_total_clipped)))
                grad_kin_clipped_l.append(float(np.mean(batch_grad_kin_clipped)))
                grad_corr_clipped_l.append(float(np.mean(batch_grad_corr_clipped)))

        training_loss_l.append(training_loss)
        mse_loss_l.append(mse_value)
        reg_loss_l.append(reg_value)
        # keep list length aligned for plotting/debug if needed
        # (not plotted by default)

        if args.grad_monitor:
            with open(grad_log_path, "a") as f:
                f.write(
                    f"{epoch},{grad_total_l[-1]},{grad_kin_l[-1]},{grad_corr_l[-1]},"
                    f"{grad_total_clipped_l[-1]},{grad_kin_clipped_l[-1]},{grad_corr_clipped_l[-1]}\n"
                )

        hold_mse = None
        with open(log_path, "a") as file:
            if holdout_names and (
                epoch % args.eval_holdout_every == 0 or epoch == 1 or epoch == epochs
            ):
                hold_mse = evaluate_mse(
                    holdout_dataset,
                    kinetics_model,
                    corr_model,
                    low_current_model,
                    corr_scale=holdout_eval_corr_scale,
                )
                holdout_mse_l.append((epoch, hold_mse))
                if hold_mse < best_eval_mse:
                    best_eval_mse = float(hold_mse)
                    best_eval_epoch = int(epoch)
                    best_eval_kinetics_state = {
                        k: v.detach().cpu().clone()
                        for k, v in kinetics_model.state_dict().items()
                    }
                    best_eval_corr_state = {
                        k: v.detach().cpu().clone()
                        for k, v in corr_model.state_dict().items()
                    }
                    best_eval_low_current_state = (
                        {
                            k: v.detach().cpu().clone()
                            for k, v in low_current_model.state_dict().items()
                        }
                        if low_current_model is not None
                        else None
                    )
                if hold_mse < best_holdout_mse - float(args.early_stopping_min_delta):
                    best_holdout_mse = float(hold_mse)
                    best_holdout_epoch = int(epoch)
                    holdout_evals_without_improvement = 0
                    best_kinetics_state = {
                        k: v.detach().cpu().clone()
                        for k, v in kinetics_model.state_dict().items()
                    }
                    best_corr_state = {
                        k: v.detach().cpu().clone()
                        for k, v in corr_model.state_dict().items()
                    }
                    best_low_current_state = (
                        {
                            k: v.detach().cpu().clone()
                            for k, v in low_current_model.state_dict().items()
                        }
                        if low_current_model is not None
                        else None
                    )
                else:
                    holdout_evals_without_improvement += 1
                file.write(
                    f"{epoch}, {training_loss}, {mse_value}, {reg_value}, {vcorr_value}, {hold_mse}\n"
                )
                print(
                    f"[Holdout {','.join(holdout_names)}] epoch {epoch} | "
                    f"train_mse {mse_value:.6f} | holdout_mse {hold_mse:.6f}"
                )
                if (
                    early_stopping_enabled
                    and holdout_evals_without_improvement
                    >= args.early_stopping_patience
                ):
                    print(
                        f"[Early stop] epoch {epoch} | "
                        f"best holdout_mse {best_holdout_mse:.6f} at epoch {best_holdout_epoch}"
                    )
                    stop_early = True
            elif holdout_names:
                file.write(
                    f"{epoch}, {training_loss}, {mse_value}, {reg_value}, {vcorr_value}, \n"
                )
            else:
                file.write(
                    f"{epoch}, {training_loss}, {mse_value}, {reg_value}, {vcorr_value}\n"
                )
                if mse_value < best_eval_mse:
                    best_eval_mse = float(mse_value)
                    best_eval_epoch = int(epoch)
                    best_eval_kinetics_state = {
                        k: v.detach().cpu().clone()
                        for k, v in kinetics_model.state_dict().items()
                    }
                    best_eval_corr_state = {
                        k: v.detach().cpu().clone()
                        for k, v in corr_model.state_dict().items()
                    }
                    best_eval_low_current_state = (
                        {
                            k: v.detach().cpu().clone()
                            for k, v in low_current_model.state_dict().items()
                        }
                        if low_current_model is not None
                        else None
                    )

        if gate_diag_path is not None and (epoch % 50 == 0 or epoch == 1):
            with torch.no_grad():
                temp_val = float(corr_model.get_temperature())
                g_shared, g_corr_b, g_exp_b = 0.0, 0.0, 0.0
                if corr_model.shared_trunk is not None:
                    g_shared = grad_l2_norm(
                        corr_model.shared_trunk.parameters(), device=device
                    )
                    if not isinstance(corr_model.corr_branch, nn.Identity):
                        g_corr_b = grad_l2_norm(
                            corr_model.corr_branch.parameters(), device=device
                        )
                    g_exp_b = grad_l2_norm(
                        list(corr_model.exp_branch.parameters())
                        + list(corr_model.exp_out.parameters()),
                        device=device,
                    )
                elif corr_model.trunk is not None:
                    g_shared = grad_l2_norm(
                        corr_model.trunk.parameters(), device=device
                    )
                    if corr_model.exp_head is not None:
                        g_exp_b = grad_l2_norm(
                            corr_model.exp_head.parameters(), device=device
                        )
                gate_vals = []
                a_vals, tau_vals, beta_vals = [], [], []
                eval_data = holdout_dataset if holdout_names else train_dataset
                for dp in eval_data:
                    cur_phys = dp["I"] * float(CURRENT_SCALE_TO_PHYSICAL)
                    gv = torch.sigmoid(
                        (torch.abs(cur_phys) - corr_model.gate_threshold) / temp_val
                    )
                    gate_vals.append(gv)
                    corr_out = corr_model(dp["corr_x"])
                    if isinstance(corr_out, tuple):
                        exp_raw = corr_out[1]
                        a_vals.append(
                            float(
                                torch.clamp(F.softplus(exp_raw[:, 0]), max=5.0).mean()
                            )
                        )
                        tau_vals.append(
                            float(
                                torch.clamp(
                                    F.softplus(exp_raw[:, 1]), min=1e-6, max=1e4
                                ).mean()
                            )
                        )
                        beta_vals.append(
                            float(
                                torch.clamp(
                                    F.softplus(exp_raw[:, 2]), min=1e-6, max=10.0
                                ).mean()
                            )
                        )
                all_gate = torch.cat(gate_vals)
                g_mean = float(all_gate.mean())
                g_min = float(all_gate.min())
                g_max = float(all_gate.max())
                m_a = sum(a_vals) / max(len(a_vals), 1) if a_vals else 0.0
                m_tau = sum(tau_vals) / max(len(tau_vals), 1) if tau_vals else 0.0
                m_beta = sum(beta_vals) / max(len(beta_vals), 1) if beta_vals else 0.0
            print(
                f"[Gate diag] ep {epoch} | T={temp_val:.6e} "
                f"| grad sh={g_shared:.4f} corr={g_corr_b:.4f} exp={g_exp_b:.4f} "
                f"| gate [{g_min:.4f}, {g_mean:.4f}, {g_max:.4f}] "
                f"| A={m_a:.3f} tau={m_tau:.3f} beta={m_beta:.3f}"
            )
            with open(gate_diag_path, "a") as gf:
                gf.write(
                    f"{epoch},{temp_val:.8e},{g_shared:.6f},{g_corr_b:.6f},{g_exp_b:.6f},"
                    f"{g_mean:.6f},{g_min:.6f},{g_max:.6f},"
                    f"{m_a:.6f},{m_tau:.6f},{m_beta:.6f}\n"
                )

        monitor_value = hold_mse if holdout_names else mse_value
        # Clean scheduler policy:
        # - K scheduler runs across full training timeline
        # - C scheduler timeline starts after correction unfreezes
        c_scheduler_started = epoch > int(args.freeze_corr_epochs)
        if scheduler_k is not None:
            before_k = _current_lr(optimizer_k)
            if args.scheduler == "plateau":
                if monitor_value is not None:
                    scheduler_k.step(float(monitor_value))
            else:
                scheduler_k.step()
            after_k = _current_lr(optimizer_k)
            if abs(after_k - before_k) > 1e-12:
                effective_epoch = min(epoch + 1, epochs)
                lr_change_epochs.add(int(effective_epoch))
                should_print_lr = True
                if args.scheduler == "cosine":
                    should_print_lr = (
                        epoch == 1
                        or epoch == epochs
                        or (epoch % int(args.cosine_print_every) == 0)
                    )
                if should_print_lr:
                    print(
                        f"[LR step][K] effective epoch {effective_epoch} | "
                        f"lr {before_k:.6g}->{after_k:.6g}"
                    )
        if scheduler_c is not None and c_scheduler_started:
            before_c = _current_lr(optimizer_c)
            if args.scheduler == "plateau":
                if monitor_value is not None:
                    scheduler_c.step(float(monitor_value))
            else:
                scheduler_c.step()
            after_c = _current_lr(optimizer_c)
            if abs(after_c - before_c) > 1e-12:
                effective_epoch = min(epoch + 1, epochs)
                lr_change_epochs.add(int(effective_epoch))
                should_print_lr = True
                if args.scheduler == "cosine":
                    should_print_lr = (
                        epoch == 1
                        or epoch == epochs
                        or (epoch % int(args.cosine_print_every) == 0)
                    )
                if should_print_lr:
                    print(
                        f"[LR step][C] effective epoch {effective_epoch} | "
                        f"lr {before_c:.6g}->{after_c:.6g}"
                    )

        if epoch % 50 == 0:
            print(
                f"Epoch {epoch}, total {training_loss}, mse {mse_value}, reg {reg_value}, vcorr {vcorr_value}"
            )
        if args.checkpoint_every > 0 and (
            epoch % int(args.checkpoint_every) == 0 or epoch == epochs
        ):
            _save_training_checkpoint(epoch_done=epoch)
        if stop_early:
            break

    _save_training_checkpoint(epoch_done=min(len(training_loss_l), epochs))

    holdout_pred_plot_paths = []
    holdout_final_eval_mse = float("nan")
    holdout_final_err_region_txt_path = None
    holdout_final_err_region_png_path = None
    holdout_final_error_region_stats = None
    if holdout_names:
        holdout_pred_plot_paths = export_holdout_pred_vs_true_windows(
            kinetics_model=kinetics_model,
            corr_model=corr_model,
            low_current_model=low_current_model,
            dataset=holdout_dataset,
            traj_names=holdout_names,
            output_dir=output_dir,
            run_name=args.run_name,
            window_hours=10.0,
            suffix="holdout_final_epoch",
        )
        holdout_final_eval_mse = evaluate_mse(
            holdout_dataset,
            kinetics_model=kinetics_model,
            corr_model=corr_model,
            low_current_model=low_current_model,
            corr_scale=1.0,
        )
        holdout_final_error_region_stats = evaluate_error_region_stats(
            holdout_dataset,
            kinetics_model=kinetics_model,
            corr_model=corr_model,
            low_current_model=low_current_model,
            corr_scale=1.0,
            current_abs_threshold=LOW_CURRENT_ABS_THRESHOLD,
            current_scale_to_physical=CURRENT_SCALE_TO_PHYSICAL,
        )
        (
            holdout_final_err_region_txt_path,
            holdout_final_err_region_png_path,
        ) = save_error_region_distribution(
            holdout_final_error_region_stats,
            output_dir=output_dir,
            run_name=args.run_name,
            suffix="holdout_final",
        )

    if best_eval_kinetics_state is not None:
        kinetics_model.load_state_dict(best_eval_kinetics_state)
        corr_model.load_state_dict(best_eval_corr_state)
        if low_current_model is not None and best_eval_low_current_state is not None:
            low_current_model.load_state_dict(best_eval_low_current_state)
        if holdout_names:
            print(
                f"Restored best holdout model from epoch {best_eval_epoch} "
                f"(holdout_mse {best_eval_mse:.6f})"
            )
        else:
            print(
                f"Restored best training model from epoch {best_eval_epoch} "
                f"(train_mse {best_eval_mse:.6f})"
            )

    model_path = os.path.join(
        output_dir, f"model_parameters_{args.run_name}_segmentStat.pt"
    )
    save_dict = {
        "kinetics_state_dict": kinetics_model.state_dict(),
        "corr_state_dict": corr_model.state_dict(),
        "corr_x_mean": corr_mean.detach().cpu().tolist(),
        "corr_x_std": corr_std.detach().cpu().tolist(),
        "kinetics_hidden_size": hidden_size,
        "kinetics_num_hidden_layers": num_hidden_layers,
        "corr_input_dim": 9,
        "corr_hidden_size": corr_hidden_size,
        "corr_num_hidden_layers": corr_num_hidden_layers,
        "corr_residual_gating": bool(args.residual_gating),
        "corr_split_embed": bool(args.split_embed),
        "low_current_threshold": float(LOW_CURRENT_ABS_THRESHOLD),
        "current_scale_to_physical": float(CURRENT_SCALE_TO_PHYSICAL),
        "dropout_p": dropout_p,
        "weight_decay": weight_decay,
        "smoothness_lambda": smoothness_lambda,
        "activation": "tanh",
        "outputs": ["f", "g1", "g2", "g3", "v_corr"],
    }
    if low_current_model is not None:
        save_dict["low_current_state_dict"] = low_current_model.state_dict()
        save_dict["low_current_hidden_size"] = int(low_current_hidden_size)
        save_dict["low_current_num_hidden_layers"] = int(low_current_num_hidden_layers)
        save_dict["outputs"] = ["f", "g1", "g2", "g3", "v_corr", "A", "tau", "beta"]
    torch.save(save_dict, model_path)

    x_epochs = np.arange(1, len(training_loss_l) + 1)
    eps = 1e-12
    safe_epochs = np.clip(x_epochs, eps, None)
    safe_training = np.clip(np.array(training_loss_l), eps, None)
    safe_mse = np.clip(np.array(mse_loss_l), eps, None)

    curve_path = os.path.join(output_dir, f"{file_prefix}_training_curve_loglog.png")
    plt.figure()
    plt.loglog(safe_epochs, safe_training, label="Total loss")
    plt.loglog(safe_epochs, safe_mse, label="MSE")
    if args.scheduler != "cosine" and lr_change_epochs:
        first = True
        for e in sorted(int(x) for x in lr_change_epochs):
            plt.axvline(
                x=e,
                color="gray",
                linestyle="--",
                linewidth=1.0,
                alpha=0.6,
                label="LR change" if first else None,
            )
            first = False
    if holdout_names and holdout_mse_l:
        ep = np.array([e for e, _ in holdout_mse_l], dtype=np.float64)
        hv = np.array([v for _, v in holdout_mse_l], dtype=np.float64)
        ep = np.clip(ep, eps, None)
        hv = np.clip(hv, eps, None)
        plt.loglog(
            ep,
            hv,
            marker="o",
            markersize=3,
            linewidth=1.0,
            label=f"Holdout MSE ({','.join(holdout_names)})",
        )
    plt.xlabel("Epoch (log scale)")
    plt.ylabel("Loss (log scale)")
    plt.title("NN + segment-stat correction Training Loss (Log-Log)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(curve_path, dpi=300)
    plt.close()
    curve_linear_path = os.path.join(
        output_dir, f"{file_prefix}_training_curve_linear.png"
    )
    plt.figure()
    plt.plot(x_epochs, np.array(training_loss_l), label="Total loss")
    plt.plot(x_epochs, np.array(mse_loss_l), label="MSE")
    if args.scheduler != "cosine" and lr_change_epochs:
        first = True
        for e in sorted(int(x) for x in lr_change_epochs):
            plt.axvline(
                x=e,
                color="gray",
                linestyle="--",
                linewidth=1.0,
                alpha=0.6,
                label="LR change" if first else None,
            )
            first = False
    if holdout_names and holdout_mse_l:
        ep_l = np.array([e for e, _ in holdout_mse_l], dtype=np.float64)
        hv_l = np.array([v for _, v in holdout_mse_l], dtype=np.float64)
        plt.plot(
            ep_l,
            hv_l,
            marker="o",
            markersize=3,
            linewidth=1.0,
            label=f"Holdout MSE ({','.join(holdout_names)})",
        )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("NN + segment-stat correction Training Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(curve_linear_path, dpi=300)
    plt.close()

    if holdout_names and holdout_mse_l:
        hold_curve_path = os.path.join(
            output_dir,
            f"{file_prefix}_holdout_curve_loglog.png",
        )
        ep = np.array([e for e, _ in holdout_mse_l], dtype=np.float64)
        hv = np.array([v for _, v in holdout_mse_l], dtype=np.float64)
        eps = 1e-12
        ep = np.clip(ep, eps, None)
        hv = np.clip(hv, eps, None)
        plt.figure()
        plt.loglog(ep, hv, label=f"Holdout MSE ({','.join(holdout_names)})")
        plt.xlabel("Epoch (log scale)")
        plt.ylabel("MSE (log scale)")
        plt.title("Holdout MSE vs Epoch (evaluated periodically)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(hold_curve_path, dpi=300)
        plt.close()

    if args.grad_monitor:
        grad_fig_path = os.path.join(output_dir, f"{file_prefix}_grad_norm.png")
        x = np.arange(1, len(grad_total_l) + 1)
        eps = 1e-12
        gt = np.clip(np.array(grad_total_l, dtype=np.float64), eps, None)
        gk = np.clip(np.array(grad_kin_l, dtype=np.float64), eps, None)
        gc = np.clip(np.array(grad_corr_l, dtype=np.float64), eps, None)
        gt_c = np.clip(np.array(grad_total_clipped_l, dtype=np.float64), eps, None)
        gk_c = np.clip(np.array(grad_kin_clipped_l, dtype=np.float64), eps, None)
        gc_c = np.clip(np.array(grad_corr_clipped_l, dtype=np.float64), eps, None)
        plt.figure()
        plt.semilogy(x, gt, label="grad total (L2, pre-clip)")
        plt.semilogy(x, gk, label="grad kinetics (L2, pre-clip)")
        plt.semilogy(x, gc, label="grad correction (L2, pre-clip)")
        if args.grad_clip_norm is not None:
            plt.semilogy(x, gt_c, label="grad total (L2, post-clip)")
            plt.semilogy(x, gk_c, label="grad kinetics (L2, post-clip)")
            plt.semilogy(x, gc_c, label="grad correction (L2, post-clip)")
        plt.xlabel("Epoch")
        plt.ylabel("Gradient L2 norm (log scale)")
        plt.title("Gradient Norm vs Epoch")
        plt.legend()
        plt.tight_layout()
        plt.savefig(grad_fig_path, dpi=300)
        plt.close()

    if holdout_names:
        eval_dataset = holdout_dataset
        eval_names = holdout_names
        eval_suffix = "holdout_best"
        export_squared_error_vs_time(
            kinetics_model=kinetics_model,
            corr_model=corr_model,
            low_current_model=low_current_model,
            dataset=holdout_dataset,
            traj_names=holdout_names,
            output_dir=output_dir,
            run_name=args.run_name,
        )
    else:
        eval_dataset = train_dataset
        eval_names = effective_train_names
        eval_suffix = "train_best"
        export_squared_error_vs_time(
            kinetics_model=kinetics_model,
            corr_model=corr_model,
            low_current_model=low_current_model,
            dataset=train_dataset,
            traj_names=effective_train_names,
            output_dir=output_dir,
            run_name=args.run_name,
        )

    final_eval_mse = evaluate_mse(
        eval_dataset,
        kinetics_model=kinetics_model,
        corr_model=corr_model,
        low_current_model=low_current_model,
        corr_scale=1.0,
    )
    error_region_stats = evaluate_error_region_stats(
        eval_dataset,
        kinetics_model=kinetics_model,
        corr_model=corr_model,
        low_current_model=low_current_model,
        corr_scale=1.0,
        current_abs_threshold=LOW_CURRENT_ABS_THRESHOLD,
        current_scale_to_physical=CURRENT_SCALE_TO_PHYSICAL,
    )
    err_region_txt_path, err_region_png_path = save_error_region_distribution(
        error_region_stats,
        output_dir=output_dir,
        run_name=args.run_name,
        suffix=eval_suffix,
    )

    best_train_epoch = int(np.argmin(np.array(mse_loss_l)) + 1) if mse_loss_l else 0
    best_train_mse = float(np.min(np.array(mse_loss_l))) if mse_loss_l else float("nan")

    if holdout_names and holdout_mse_l:
        best_hold_epoch, best_hold_mse = min(holdout_mse_l, key=lambda x: x[1])
        best_hold_epoch = int(best_hold_epoch)
        best_hold_mse = float(best_hold_mse)
    else:
        best_hold_epoch, best_hold_mse = 0, float("nan")

    print(f"Saved: {model_path}")
    print(f"Saved: {config_path}")
    print(f"Saved: {log_path}")
    print(f"Saved: {curve_path}")
    print(f"Saved: {curve_linear_path}")
    for p in holdout_pred_plot_paths:
        print(f"Saved: {p}")
    if holdout_final_err_region_txt_path is not None:
        print(f"Saved: {holdout_final_err_region_txt_path}")
    if holdout_final_err_region_png_path is not None:
        print(f"Saved: {holdout_final_err_region_png_path}")
    print(f"Saved: {err_region_txt_path}")
    print(f"Saved: {err_region_png_path}")
    print(f"Best-model eval MSE on {','.join(eval_names)}: " f"{final_eval_mse:.6f}")
    if holdout_names and holdout_final_error_region_stats is not None:
        print(
            f"Final-epoch eval MSE on {','.join(holdout_names)}: "
            f"{holdout_final_eval_mse:.6f}"
        )
        print(
            f"Final-epoch error fraction from |I|<1e-3: "
            f"{holdout_final_error_region_stats['regions']['absI_lt_threshold']['sse_fraction']:.4f} | "
            f"sample fraction: {holdout_final_error_region_stats['regions']['absI_lt_threshold']['count_fraction']:.4f}"
        )
    print(
        f"Error fraction from |I|<1e-3: "
        f"{error_region_stats['regions']['absI_lt_threshold']['sse_fraction']:.4f} | "
        f"sample fraction: {error_region_stats['regions']['absI_lt_threshold']['count_fraction']:.4f}"
    )
    print(f"Best train MSE: {best_train_mse:.6f} @ epoch {best_train_epoch}")
    if holdout_names:
        print(
            f"Best holdout MSE ({','.join(holdout_names)}): {best_hold_mse:.6f} @ epoch {best_hold_epoch}"
        )
