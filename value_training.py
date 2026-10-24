# -*- coding: utf-8 -*-
"""
Created on Tue Apr 29 22:12:34 2025

@author: haota
"""

import argparse
import json
import os
import random
import matplotlib.pyplot as plt
import numpy as np
import matplotlib
import torch


def torch_load_compat(path, map_location):
    """
    Load checkpoints compatibly across PyTorch versions.
    PyTorch 2.6 changed torch.load default to weights_only=True.
    For trusted local training checkpoints we need full object loading.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        # Older PyTorch versions don't support weights_only arg.
        return torch.load(path, map_location=map_location)


def log_print(log_handle, *args, sep=" ", end="\n", flush=True):
    message = sep.join(str(arg) for arg in args)
    print(message, end=end, flush=flush)
    log_handle.write(message + end)
    if flush:
        log_handle.flush()

from train_IV import (
    CurrentToKineticsNN,
    VoltageCorrectionNN,
    low_current_decay_voltage,
)


class environment(object):

    def __init__(
        self,
        V0_file=os.path.join("Data", "Benchmark", "fitted_parameters.json"),
        # Previous default kept for reference:
        model_file="Results/Voltage predictor/model.pt",
        cost_file="cost_200h_5min.txt",
        device="cuda",
        tau_penalty_coeff=1200.0,
    ):

        with open(V0_file, "r") as file:
            fitted = json.load(file)
        if "cost_model_200h_activate_bench" in fitted:
            V0 = fitted["cost_model_200h_activate_bench"]
        else:
            # Backward-compatible fallback when benchmark key naming differs.
            first_key = sorted(fitted.keys())[1]
            V0 = fitted[first_key]
        self.V0 = torch.tensor(
            [V0["a"], V0["b"], V0["c"], V0["d"] - 0.01], device=device
        )

        with open(cost_file, "r") as file:
            C = file.readlines()[1:]
        self.C = torch.tensor(
            [[float(u) for u in c[:-1].split("\t")[-2:]] for c in C], device=device
        )
        self.device = device
        self.area = 4.0
        self.interval_seconds = 900.0  # protocol step is now 5 minutes
        self.num_integration_points = 20
        # Per-step degradation penalty in reward units:
        # reward_step = original_reward_step - tau_penalty_coeff * delta_tau_step
        self.tau_penalty_coeff = float(tau_penalty_coeff)
        self.segment_history = []

        checkpoint = torch_load_compat(model_file, map_location=device)
        ckpt_meta = checkpoint.get("meta", {}) if isinstance(checkpoint, dict) else {}
        if not isinstance(ckpt_meta, dict):
            ckpt_meta = {}

        # Backward/forward compatibility:
        # - legacy training checkpoints store keys like kinetics_hidden_size directly
        # - CV best/final checkpoints store many architecture fields under "meta"
        kinetics_hidden_size = int(
            checkpoint.get(
                "kinetics_hidden_size",
                ckpt_meta.get("hidden_size", 64),
            )
        )
        kinetics_num_hidden_layers = int(
            checkpoint.get(
                "kinetics_num_hidden_layers",
                ckpt_meta.get("num_hidden_layers", 2),
            )
        )
        dropout_p = float(checkpoint.get("dropout_p", ckpt_meta.get("dropout_p", 0.0)))
        self.kinetics_model = CurrentToKineticsNN(
            hidden_size=kinetics_hidden_size,
            num_hidden_layers=kinetics_num_hidden_layers,
            dropout_p=dropout_p,
        ).to(device)
        self.kinetics_model.load_state_dict(checkpoint["kinetics_state_dict"])
        self.kinetics_model.eval()

        corr_state = checkpoint["corr_state_dict"]
        low_current_gate = any(k.startswith("shared_trunk.") for k in corr_state)
        gate_shared_layers = len(
            [
                k
                for k in corr_state
                if k.startswith("shared_trunk.") and k.endswith(".weight")
            ]
        )
        gate_exp_num_layers = len(
            [
                k
                for k in corr_state
                if k.startswith("exp_branch.") and k.endswith(".weight")
            ]
        )
        if "exp_out.weight" in corr_state:
            gate_exp_hidden_size = int(corr_state["exp_out.weight"].shape[1])
        else:
            gate_exp_hidden_size = 16

        self.corr_model = VoltageCorrectionNN(
            input_dim=int(checkpoint.get("corr_input_dim", 9)),
            hidden_size=int(checkpoint.get("corr_hidden_size", ckpt_meta.get("corr_hidden_size", 64))),
            num_hidden_layers=int(
                checkpoint.get("corr_num_hidden_layers", ckpt_meta.get("corr_num_hidden_layers", 2))
            ),
            dropout_p=dropout_p,
            residual_gating=bool(
                checkpoint.get("corr_residual_gating", ckpt_meta.get("residual_gating", False))
            ),
            split_embed=bool(
                checkpoint.get("corr_split_embed", ckpt_meta.get("split_embed", False))
            ),
            low_current_gate=low_current_gate,
            gate_temperature=float(ckpt_meta.get("gate_temperature", 0.0002)),
            gate_threshold=float(checkpoint.get("low_current_threshold", 0.001)),
            gate_shared_layers=int(gate_shared_layers),
            gate_exp_hidden_size=int(gate_exp_hidden_size),
            gate_exp_num_layers=(
                int(gate_exp_num_layers) if gate_exp_num_layers > 0 else 1
            ),
            learnable_gate_temp=("log_temperature" in corr_state),
        ).to(device)
        self.corr_model.load_state_dict(corr_state)
        self.corr_model.eval()

        self.use_low_current_gate = low_current_gate
        self.low_current_threshold = float(
            checkpoint.get("low_current_threshold", 0.001)
        )
        self.current_scale_to_physical = float(
            checkpoint.get("current_scale_to_physical", 4.0)
        )
        self.corr_scale = 1.0

        corr_x_mean = checkpoint.get("corr_x_mean", checkpoint.get("corr_mean", [0.0] * 9))
        corr_x_std = checkpoint.get("corr_x_std", checkpoint.get("corr_std", [1.0] * 9))
        self.corr_x_mean = torch.as_tensor(corr_x_mean, device=device, dtype=torch.float32)
        self.corr_x_std = torch.clamp(
            torch.as_tensor(corr_x_std, device=device, dtype=torch.float32), min=1e-6
        )

    def roll(self, Nsteps):
        self.C = torch.roll(self.C, Nsteps, dims=0)

    def initialize_state(self):
        self.s = {"tau": 0, "c": self.C[0][0], "I": self.C[0][1] * 4, "tstep": 0}
        self.segment_history = []

    def active(self, p, I):
        return p[0] + p[1] * I + p[2] * torch.log(I + torch.abs(p[3]) + 0.01)

    def action_space(self):
        I = torch.linspace(0, 12, 600, device=self.device)
        dt = torch.linspace(1, 200, 600, device=self.device)
        return {"I": I, "dt": dt}

    def _integration_time(self):
        return torch.linspace(
            0,
            self.interval_seconds,
            self.num_integration_points,
            device=self.device,
        )

    def _broadcast_to_prefix(self, value, prefix_shape, dtype):
        v = torch.as_tensor(value, device=self.device, dtype=dtype)
        if len(prefix_shape) == 0:
            if v.ndim == 0:
                return v
            if v.numel() == 1:
                return v.reshape(())
            raise ValueError(f"Cannot broadcast shape {tuple(v.shape)} to scalar prefix.")

        # Common convenience for reward_batch:
        # allow [nI] to map to [nI, nDt] and [nDt] to map to [nI, nDt].
        if v.ndim == 1 and len(prefix_shape) == 2:
            if v.shape[0] == prefix_shape[0]:
                v = v[:, None]
            elif v.shape[0] == prefix_shape[1]:
                v = v[None, :]

        try:
            return torch.broadcast_to(v, prefix_shape)
        except RuntimeError as exc:
            raise ValueError(
                f"Cannot broadcast shape {tuple(v.shape)} to prefix {tuple(prefix_shape)}."
            ) from exc

    def _zero_segment(self, dtype):
        z = torch.tensor(0.0, device=self.device, dtype=dtype)
        return {"duration": z, "start": z, "end": z}

    def _previous_segment(self, n_back, dtype):
        if len(self.segment_history) >= n_back:
            seg = self.segment_history[-n_back]
            return {
                "duration": seg["duration"].to(dtype=dtype),
                "start": seg["start"].to(dtype=dtype),
                "end": seg["end"].to(dtype=dtype),
            }
        return self._zero_segment(dtype=dtype)

    def _append_segment(self, duration_s, start_i_a, end_i_a):
        dur = torch.as_tensor(duration_s, device=self.device, dtype=torch.float32).detach()
        start = torch.as_tensor(start_i_a, device=self.device, dtype=torch.float32).detach()
        end = torch.as_tensor(end_i_a, device=self.device, dtype=torch.float32).detach()
        seg = {
            "duration": dur,
            "start": start,
            "end": end,
        }
        self.segment_history.append(seg)
        if len(self.segment_history) > 2:
            self.segment_history = self.segment_history[-2:]

    def _build_corr_features(self, t, I_total, action_I, action_dt):
        full_shape = I_total.shape
        prefix_shape = full_shape[:-1]
        t_full = t.reshape((1,) * len(prefix_shape) + (-1,)).expand(full_shape)

        dtype = I_total.dtype
        start_i = self._broadcast_to_prefix(self.s["I"], prefix_shape, dtype=dtype)
        end_i = self._broadcast_to_prefix(action_I, prefix_shape, dtype=dtype)
        dt = self._broadcast_to_prefix(action_dt, prefix_shape, dtype=dtype)
        dt = torch.clamp(dt, min=0.0, max=float(self.interval_seconds))
        hold_dt = torch.clamp(float(self.interval_seconds) - dt, min=0.0)

        start_i_full = start_i[..., None].expand(full_shape)
        end_i_full = end_i[..., None].expand(full_shape)
        dt_full = dt[..., None].expand(full_shape)
        hold_dt_full = hold_dt[..., None].expand(full_shape)

        is_ramp = t_full < dt_full
        t_relative = torch.where(
            is_ramp,
            t_full,
            torch.clamp(t_full - dt_full, min=0.0),
        )

        prev1 = self._previous_segment(1, dtype=dtype)  # most recent completed segment
        prev2 = self._previous_segment(2, dtype=dtype)
        prev1_dur = self._broadcast_to_prefix(prev1["duration"], prefix_shape, dtype)[
            ..., None
        ].expand(full_shape)
        prev1_start = self._broadcast_to_prefix(prev1["start"], prefix_shape, dtype)[
            ..., None
        ].expand(full_shape)
        prev1_end = self._broadcast_to_prefix(prev1["end"], prefix_shape, dtype)[
            ..., None
        ].expand(full_shape)
        prev2_dur = self._broadcast_to_prefix(prev2["duration"], prefix_shape, dtype)[
            ..., None
        ].expand(full_shape)
        prev2_start = self._broadcast_to_prefix(prev2["start"], prefix_shape, dtype)[
            ..., None
        ].expand(full_shape)
        prev2_end = self._broadcast_to_prefix(prev2["end"], prefix_shape, dtype)[
            ..., None
        ].expand(full_shape)

        ramp_dur_full = dt_full
        ramp_start_full = start_i_full
        ramp_end_full = end_i_full

        # If the current sample is in ramp: [k-1, k-2] are historical segments.
        # If in hold: k-1 becomes current ramp and k-2 becomes previous historical segment.
        feat_prev2_dur = torch.where(is_ramp, prev2_dur, prev1_dur)
        feat_prev2_start = torch.where(is_ramp, prev2_start, prev1_start)
        feat_prev2_end = torch.where(is_ramp, prev2_end, prev1_end)

        feat_prev1_dur = torch.where(is_ramp, prev1_dur, ramp_dur_full)
        feat_prev1_start = torch.where(is_ramp, prev1_start, ramp_start_full)
        feat_prev1_end = torch.where(is_ramp, prev1_end, ramp_end_full)

        curr_start = torch.where(is_ramp, start_i_full, end_i_full)
        curr_current = I_total

        corr_x = torch.stack(
            [
                feat_prev2_dur,
                feat_prev2_start,
                feat_prev2_end,
                feat_prev1_dur,
                feat_prev1_start,
                feat_prev1_end,
                t_relative,
                curr_start,
                curr_current,
            ],
            dim=-1,
        )
        corr_x = (corr_x - self.corr_x_mean) / self.corr_x_std
        return corr_x, t_relative

    def _predict_voltage(self, I_total, tau, action_I=None, action_dt=None):
        I_density = I_total / self.area
        kin = self.kinetics_model(I_density.reshape(-1)).reshape(*I_density.shape, 4)
        f = kin[..., 0]
        V0 = self.active(self.V0, I_density)

        if action_I is None:
            action_I = I_total[..., -1]
        if action_dt is None:
            action_dt = torch.tensor(self.interval_seconds, device=self.device, dtype=I_total.dtype)

        corr_x, t_relative = self._build_corr_features(
            self._integration_time(), I_total, action_I=action_I, action_dt=action_dt
        )
        corr_out = self.corr_model(corr_x.reshape(-1, corr_x.shape[-1]))
        if self.use_low_current_gate:
            v_corr, exp_raw = corr_out
        else:
            v_corr, exp_raw = corr_out, None
        v_corr = v_corr.reshape(I_density.shape)

        v_main = V0 + tau * f + self.corr_scale * v_corr
        if exp_raw is None:
            return v_main

        v_exp = low_current_decay_voltage(
            t_relative_raw=t_relative.reshape(-1),
            decay_raw_params=exp_raw,
        ).reshape(I_density.shape)
        current_physical = I_density * self.current_scale_to_physical
        temperature = self.corr_model.get_temperature()
        gate = torch.sigmoid(
            (torch.abs(current_physical) - self.low_current_threshold) / temperature
        )
        return gate * v_main + (1.0 - gate) * v_exp

    def step(self, a):
        t = self._integration_time()
        prev_i = self.s["I"]
        I = (
            torch.ones_like(t, device=self.device) * a["I"]
            + (self.s["I"] - a["I"]) * (t < a["dt"]) * (a["dt"] - t) / a["dt"]
        )

        I_density = I / self.area
        kin = self.kinetics_model(I_density)
        g = [kin[:, 1], kin[:, 2], kin[:, 3]]

        dtau_0 = 1 / 2 * (g[0][1:] + g[0][:-1]) * (t[1:] - t[:-1])
        dtau_1 = (
            1 / 2 * (g[1][1:] + g[1][:-1]) * torch.abs(I_density[1:] - I_density[:-1])
        )
        dtau_2 = (
            1
            / 2
            * (g[2][1:] + g[2][:-1])
            * (I_density[1:] - I_density[:-1]) ** 2
            / (t[1:] - t[:-1])
        )
        dtau = ((dtau_0 + dtau_1 + dtau_2) / 3600 / 24 / 30) 

        delta_tau = torch.sum(dtau, dim=0)

        tp = self.s["tstep"] + 1
        tau = self.s["tau"] + delta_tau

        ramp_dt = torch.clamp(a["dt"], min=0.0, max=float(self.interval_seconds))
        hold_dt = torch.clamp(float(self.interval_seconds) - ramp_dt, min=0.0)
        self._append_segment(ramp_dt, prev_i, a["I"])
        self._append_segment(hold_dt, a["I"], a["I"])

        self.s = {"tau": tau, "c": self.C[tp][0], "I": a["I"], "dt": a["dt"], "tstep": tp}

    def reward(self, a):

        pH2 = 2.79
        M_H2 = 2
        F = 96485

        t = self._integration_time()
        I = (
            torch.ones_like(t, device=self.device) * a["I"]
            + (self.s["I"] - a["I"]) * (t < a["dt"]) * (a["dt"] - t) / a["dt"]
        )
        V = self._predict_voltage(
            I_total=I,
            tau=self.s["tau"],
            action_I=a["I"],
            action_dt=a["dt"],
        )

        Pi_dot = (
            I / 2 / F * M_H2 * pH2 - self.s["c"] * I * torch.clamp(V, min=0) / 3.6 / 1e6
        )
        kappa = 10

        Pi = kappa * torch.sum((Pi_dot[1:] + Pi_dot[:-1]) / 2 * (t[1:] - t[:-1]))

        I_density = I / self.area
        kin = self.kinetics_model(I_density)
        g = [kin[:, 1], kin[:, 2], kin[:, 3]]
        dtau_0 = 1 / 2 * (g[0][1:] + g[0][:-1]) * (t[1:] - t[:-1])
        dtau_1 = (
            1 / 2 * (g[1][1:] + g[1][:-1]) * torch.abs(I_density[1:] - I_density[:-1])
        )
        dtau_2 = (
            1
            / 2
            * (g[2][1:] + g[2][:-1])
            * (I_density[1:] - I_density[:-1]) ** 2
            / (t[1:] - t[:-1])
        )
        dtau = (dtau_0 + dtau_1 + dtau_2) / 3600 / 24 / 30
        delta_tau = torch.sum(dtau, dim=0)
        penalty = self.tau_penalty_coeff * delta_tau

        return Pi - penalty

    def reward_batch(self, action_space=None):

        if action_space is None:
            action_space = self.action_space()
        pH2 = 2.79
        M_H2 = 2
        F = 96485

        t = self._integration_time()
        I1 = (
            torch.ones_like(t, device=self.device)[None, None, :]
            * action_space["I"][:, None, None]
        )
        I2 = -(self.s["I"] - action_space["I"][:, None, None])
        mask = t < action_space["dt"][None, :, None]
        slope = (t - action_space["dt"][None, :, None]) / action_space["dt"][
            None, :, None
        ]
        I = I1 + I2 * mask * slope

        V = self._predict_voltage(
            I_total=I,
            tau=self.s["tau"],
            action_I=action_space["I"][:, None],
            action_dt=action_space["dt"][None, :],
        )

        Pi_dot = (
            I / 2 / F * M_H2 * pH2 - self.s["c"] * I * torch.clamp(V, min=0) / 3.6 / 1e6
        )
        kappa = 10

        Pi = kappa * torch.sum(
            (Pi_dot[:, :, 1:] + Pi_dot[:, :, :-1])
            / 2
            * (t[None, None, 1:] - t[None, None, :-1]),
            axis=-1,
        )

        I_density = I / self.area
        kin = self.kinetics_model(I_density.reshape(-1)).reshape(*I_density.shape, 4)
        g = [kin[..., 1], kin[..., 2], kin[..., 3]]

        dtau_0 = (
            1
            / 2
            * (g[0][:, :, 1:] + g[0][:, :, :-1])
            * (t[None, None, 1:] - t[None, None, :-1])
        )
        dtau_1 = (
            1
            / 2
            * (g[1][:, :, 1:] + g[1][:, :, :-1])
            * torch.abs(I_density[:, :, 1:] - I_density[:, :, :-1])
        )
        dtau_2 = (
            1
            / 2
            * (g[2][:, :, 1:] + g[2][:, :, :-1])
            * (I_density[:, :, 1:] - I_density[:, :, :-1]) ** 2
            / (t[None, None, 1:] - t[:-1])
        )
        dtau = (dtau_0 + dtau_1 + dtau_2) / 3600 / 24 / 30

        delta_tau = torch.sum(dtau, dim=-1) 

        penalty = self.tau_penalty_coeff * delta_tau
        Pi_penalized = Pi - penalty

        return Pi_penalized, delta_tau


class policy(object):

    def __init__(
        self,
        value=None,
        device="cuda",
        tau_max=0.3,
        tau_points=61,
        max_delta_i=0.4,
        max_ramp_a_per_s=0.2,
    ):
        self.device = device
        self.value_tau = torch.linspace(0, float(tau_max), int(tau_points), device=device)
        self.tau_interval = float(self.value_tau[1] - self.value_tau[0])
        self.max_delta_i = float(max_delta_i)
        self.max_ramp_a_per_s = float(max_ramp_a_per_s)
        if self.max_delta_i < 0.0:
            raise ValueError("max_delta_i must be >= 0")
        if self.max_ramp_a_per_s <= 0.0:
            raise ValueError("max_ramp_a_per_s must be > 0")

        if value is None:
            value = torch.zeros((len(self.value_tau),), device=device, dtype=torch.float32)
        self.value = torch.as_tensor(value, device=device, dtype=torch.float32)
        if self.value.shape != (len(self.value_tau),):
            raise ValueError(
                "Initial value shape must be (tau_points,). "
                f"Got {tuple(self.value.shape)}."
            )

    def set_gamma(self, gamma):

        self.gamma = gamma

    def load_value(self, raw_value):
        value_tensor = torch.as_tensor(raw_value, device=self.device, dtype=torch.float32)
        tau_points = len(self.value_tau)

        if value_tensor.ndim == 1 and value_tensor.shape[0] == tau_points:
            pass
        elif (
            value_tensor.ndim == 2
            and value_tensor.shape[0] == 2
            and value_tensor.shape[1] == tau_points
        ):
            # Backward compatibility: old format was [tau_grid; value_tau_only].
            value_tensor = value_tensor[1]
        elif (
            value_tensor.ndim == 2
            and value_tensor.shape[0] == tau_points
            and value_tensor.shape[1] > 0
        ):
            # Backward compatibility: collapse old 2D V(tau, i_bin) to V(tau).
            value_tensor = torch.mean(value_tensor, dim=1)
        else:
            raise ValueError(
                "Checkpoint value shape unsupported. "
                f"Got {tuple(value_tensor.shape)}, expected "
                f"({tau_points},) or backward-compatible legacy formats."
            )
        self.value = value_tensor

    def _tau_bin_index(self, tau):
        tau = torch.clamp(tau, min=0.0)
        idx_tau = torch.floor(tau / self.tau_interval).to(dtype=torch.long)
        idx_tau = torch.clamp(idx_tau, min=0, max=len(self.value_tau) - 1)
        return idx_tau

    def value_fn(self, tau):
        idx_tau = self._tau_bin_index(tau)
        return self.value[idx_tau]

    def policy(self, env, anchor_action=None):
        full_action_space = env.action_space()
        i_full = full_action_space["I"]
        dt_full = full_action_space["dt"]

        # Cross-epoch action anchoring:
        # constrain (I, dt) at epoch e / rollout r / step t
        # around action from epoch e-1 / rollout r / step t.
        if anchor_action is None:
            local_action_space = full_action_space
            valid_pair = torch.ones(
                (i_full.shape[0], dt_full.shape[0]), device=self.device, dtype=torch.bool
            )
        else:
            if isinstance(anchor_action, dict):
                anchor_i = float(anchor_action["I"])
                anchor_dt = float(anchor_action["dt"])
            else:
                anchor_i = float(anchor_action[0])
                anchor_dt = float(anchor_action[1])

            anchor_i_t = torch.tensor(anchor_i, device=self.device, dtype=i_full.dtype)
            anchor_dt_t = torch.tensor(anchor_dt, device=self.device, dtype=dt_full.dtype)

            max_delta_dt = 20.0
            i_close = torch.abs(i_full - anchor_i_t) <= self.max_delta_i
            if not bool(i_close.any()):
                nearest_i_idx = torch.argmin(torch.abs(i_full - anchor_i_t))
                i_close = torch.zeros_like(i_full, dtype=torch.bool)
                i_close[nearest_i_idx] = True

            dt_close = torch.abs(dt_full - anchor_dt_t) <= max_delta_dt
            if not bool(dt_close.any()):
                nearest_dt_idx = torch.argmin(torch.abs(dt_full - anchor_dt_t))
                dt_close = torch.zeros_like(dt_full, dtype=torch.bool)
                dt_close[nearest_dt_idx] = True

            i_candidates = i_full[i_close]
            dt_candidates = dt_full[dt_close]
            d_i = torch.abs(i_candidates[:, None] - anchor_i_t)
            dt_den = torch.clamp(dt_candidates[None, :], min=1e-9)
            valid_pair = (d_i / dt_den) <= self.max_ramp_a_per_s

            if not bool(valid_pair.any()):
                # Fallback: relax dt locality while keeping I locality.
                dt_candidates = dt_full
                dt_den = torch.clamp(dt_candidates[None, :], min=1e-9)
                valid_pair = (d_i / dt_den) <= self.max_ramp_a_per_s

            if not bool(valid_pair.any()):
                # Last-resort fallback: nearest-I and max-dt
                nearest_i_idx = torch.argmin(torch.abs(i_full - anchor_i_t))
                i_candidates = i_full[nearest_i_idx : nearest_i_idx + 1]
                dt_candidates = dt_full[-1:]
                valid_pair = torch.ones(
                    (i_candidates.shape[0], dt_candidates.shape[0]),
                    device=self.device,
                    dtype=torch.bool,
                )

            local_action_space = {"I": i_candidates, "dt": dt_candidates}

        r, delta_tau = env.reward_batch(local_action_space)
        next_tau = env.s["tau"] + delta_tau
        Vstar = self.value_fn(next_tau)
        total = r + self.gamma * Vstar

        neg_inf = torch.tensor(float("-inf"), device=total.device, dtype=total.dtype)
        masked_total = torch.where(valid_pair, total, neg_inf)

        if not bool(valid_pair.any()):
            masked_total = total

        indices = torch.argmax(masked_total)
        n_dt = masked_total.shape[1]
        indices_2d = (indices // n_dt, indices % n_dt)
        action = {
            "I": local_action_space["I"][indices_2d[0]],
            "dt": local_action_space["dt"][indices_2d[1]],
        }

        return action

    def update(self, X_tau, Y):
        if len(Y) == 0:
            return

        tau = np.asarray(X_tau, dtype=float)
        y = np.asarray(Y, dtype=float)

        tau_idx = np.floor(np.clip(tau, a_min=0.0, a_max=None) / self.tau_interval).astype(
            np.int64
        )
        tau_idx = np.clip(tau_idx, 0, len(self.value_tau) - 1)

        sums = np.zeros((len(self.value_tau),), dtype=np.float64)
        counts = np.zeros((len(self.value_tau),), dtype=np.int64)
        np.add.at(sums, tau_idx, y)
        np.add.at(counts, tau_idx, 1)

        valid = counts > 0
        updated = self.value.detach().cpu().numpy()
        updated[valid] = (sums[valid] / counts[valid]).astype(np.float32)
        self.value = torch.tensor(updated, device=self.device, dtype=torch.float32)

    def export_value_pair(self):
        return [
            self.value_tau.detach().cpu().tolist(),
            self.value.detach().cpu().tolist(),
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train value function for RL policy.")
    parser.add_argument("--run-name", type=str, default="value_training_200h_5min")
    parser.add_argument(
        "--output-dir", type=str, default=os.path.join("Results", "value_training")
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument(
        "--lambda-tau",
        type=float,
        default=1200.0,
        help="Degradation-penalty coefficient multiplying each delta-tau increment.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--rollouts-per-epoch", type=int, default=30)
    parser.add_argument("--roll-shift", type=int, default=80)
    parser.add_argument("--max-delta-i", type=float, default=0.4)
    parser.add_argument("--max-ramp-a-per-s", type=float, default=0.2)
    parser.add_argument("--tau-max", type=float, default=0.4)
    parser.add_argument("--tau-points", type=int, default=81)
    parser.add_argument("--integration-points", type=int, default=90)
    parser.add_argument(
        "--v0-file",
        type=str,
        default=os.path.join("Data", "Benchmark", "fitted_parameters.json"),
    )
    parser.add_argument(
        "--model-file",
        type=str,
        default=os.path.join("Results", "Voltage predictor", "model.pt"),
    )
    parser.add_argument("--cost-file", type=str, default="cost_200h.txt")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--resume-from", type=str, default="")
    parser.add_argument(
        "--auto-resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Auto-resume from default checkpoint in output dir if available.",
    )
    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError("--epochs must be >= 1")
    if args.rollouts_per_epoch <= 0:
        raise ValueError("--rollouts-per-epoch must be >= 1")
    if args.lambda_tau < 0:
        raise ValueError("--lambda-tau must be >= 0")
    if args.max_delta_i < 0:
        raise ValueError("--max-delta-i must be >= 0")
    if args.max_ramp_a_per_s <= 0:
        raise ValueError("--max-ramp-a-per-s must be > 0")
    if args.tau_points < 2:
        raise ValueError("--tau-points must be >= 2")
    if args.integration_points < 2:
        raise ValueError("--integration-points must be >= 2")
    if args.checkpoint_every <= 0:
        raise ValueError("--checkpoint-every must be >= 1")

    device = str(args.device).strip().lower()
    if device == "cuda" and not torch.cuda.is_available():
        print("[value_training] CUDA unavailable; falling back to CPU.")
        device = "cpu"
    if device not in {"cpu", "cuda"}:
        raise ValueError("--device must be 'cpu' or 'cuda'")
    try:
        torch.set_default_device(device)
    except AttributeError:
        pass

    os.makedirs(args.output_dir, exist_ok=True)
    log_file_path = os.path.join(args.output_dir, f"{args.run_name}_training_log.txt")
    value_out_path = os.path.join(
        args.output_dir, f"value_function_{args.run_name}_gamma{args.gamma:.4f}.json"
    )
    discounted_plot_file = os.path.join(
        args.output_dir, f"{args.run_name}_discounted_return_start_vs_epoch.png"
    )
    reward_plot_file = os.path.join(
        args.output_dir, f"{args.run_name}_reward_sum_vs_epoch.png"
    )
    checkpoint_path = os.path.join(args.output_dir, f"{args.run_name}_checkpoint.pt")
    resume_from = str(args.resume_from).strip()
    if not resume_from and bool(args.auto_resume) and os.path.exists(checkpoint_path):
        resume_from = checkpoint_path
        print(f"[value_training][Resume] Auto-resume from {resume_from}")
    if resume_from and not os.path.exists(resume_from):
        raise FileNotFoundError(f"--resume-from not found: {resume_from}")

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
            try:
                torch_state = state["torch"]
                if not isinstance(torch_state, torch.Tensor):
                    torch_state = torch.as_tensor(torch_state, dtype=torch.uint8)
                else:
                    torch_state = torch_state.to(dtype=torch.uint8)
                torch.set_rng_state(torch_state)
            except Exception as exc:
                print(f"[value_training][Resume] Skip restoring torch RNG state: {exc}")
        if "numpy" in state:
            try:
                np_state = state["numpy"]
                if isinstance(np_state, list):
                    np_state = tuple(np_state)
                if (
                    isinstance(np_state, tuple)
                    and len(np_state) >= 2
                    and not isinstance(np_state[1], np.ndarray)
                ):
                    np_state = (
                        np_state[0],
                        np.asarray(np_state[1], dtype=np.uint32),
                        *np_state[2:],
                    )
                np.random.set_state(np_state)
            except Exception as exc:
                print(f"[value_training][Resume] Skip restoring numpy RNG state: {exc}")
        if "python" in state:
            try:
                random.setstate(state["python"])
            except Exception as exc:
                print(f"[value_training][Resume] Skip restoring python RNG state: {exc}")
        if "cuda" in state and torch.cuda.is_available():
            try:
                cuda_state = state["cuda"]
                if isinstance(cuda_state, (list, tuple)):
                    cuda_state = [
                        s.to(dtype=torch.uint8)
                        if isinstance(s, torch.Tensor)
                        else torch.as_tensor(s, dtype=torch.uint8)
                        for s in cuda_state
                    ]
                torch.cuda.set_rng_state_all(cuda_state)
            except Exception as exc:
                print(f"[value_training][Resume] Skip restoring CUDA RNG state: {exc}")

    pi = policy(
        device=device,
        tau_max=args.tau_max,
        tau_points=args.tau_points,
        max_delta_i=args.max_delta_i,
        max_ramp_a_per_s=args.max_ramp_a_per_s,
    )
    pi.set_gamma(args.gamma)
    X_tau = []
    Y = []
    epoch_avg_reward_sums = []
    epoch_avg_discounted_return_starts = []
    prev_epoch_action_traces = None
    first_epoch_first_rollout_trace = None
    last_epoch_first_rollout_trace = None
    start_epoch = 1

    if resume_from:
        ckpt = torch_load_compat(resume_from, map_location=device)
        saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
        saved_lambda_tau = (
            saved_args.get("lambda_tau") if isinstance(saved_args, dict) else None
        )
        if saved_lambda_tau is not None and not np.isclose(
            float(saved_lambda_tau), float(args.lambda_tau)
        ):
            raise ValueError(
                "Checkpoint lambda_tau does not match --lambda-tau: "
                f"{saved_lambda_tau} != {args.lambda_tau}"
            )
        pi.load_value(ckpt["policy_value"])
        pi.set_gamma(float(ckpt.get("gamma", args.gamma)))
        X_tau = list(ckpt.get("X_tau", ckpt.get("X", [])))
        Y = list(ckpt.get("Y", []))
        epoch_avg_reward_sums = list(ckpt.get("epoch_avg_reward_sums", []))
        epoch_avg_discounted_return_starts = list(
            ckpt.get(
                "epoch_avg_discounted_return_starts",
                epoch_avg_discounted_return_starts,
            )
        )
        prev_epoch_action_traces = ckpt.get("prev_epoch_action_traces", None)
        _unpack_rng_state(ckpt.get("rng_state"))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(
            f"[value_training][Resume] Loaded {resume_from} "
            f"(next epoch {start_epoch})"
        )

    def _save_checkpoint(epoch_done):
        payload = {
            "epoch": int(epoch_done),
            "gamma": float(pi.gamma),
            "policy_value": pi.value.detach().cpu(),
            "X": X_tau,  # backward compatibility for older checkpoint readers
            "X_tau": X_tau,
            "Y": Y,
            "epoch_avg_reward_sums": epoch_avg_reward_sums,
            "epoch_avg_discounted_return_starts": epoch_avg_discounted_return_starts,
            "prev_epoch_action_traces": prev_epoch_action_traces,
            "rng_state": _pack_rng_state(),
            "args": vars(args),
        }
        torch.save(payload, checkpoint_path)

    def _save_rollout_trace_txt(trace_rows, txt_path):
        if not trace_rows:
            return

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(
                "timestep\taction_I\taction_dt\tvoltage_end\treward\t"
                "tau_penalty\tcumulative_reward\ttau_increment\tH2_produced_kg\n"
            )
            for row in trace_rows:
                f.write(
                    f"{row['timestep']}\t{row['action_I']:.10f}\t{row['action_dt']:.10f}\t"
                    f"{row['voltage_end']:.10f}\t{row['reward']:.10f}\t"
                    f"{row['tau_penalty']:.10f}\t{row['cumulative_reward']:.10f}\t"
                    f"{row['tau_increment']:.10f}\t{row['H2_produced_kg']:.10f}\n"
                )

    def _save_rollout_trace_and_plot(trace_rows, txt_path, png_path, title):
        if not trace_rows:
            return

        _save_rollout_trace_txt(trace_rows=trace_rows, txt_path=txt_path)

        steps = [row["timestep"] for row in trace_rows]
        voltages = [row["voltage_end"] for row in trace_rows]
        currents = [row["action_I"] for row in trace_rows]
        costs = [row.get("electricity_cost", np.nan) for row in trace_rows]

        fig, (ax1, ax3) = plt.subplots(
            2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
        )
        ax1.plot(steps, voltages, color="tab:blue", linewidth=1.2)
        ax1.set_ylabel("Predicted voltage at step end (V)", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:blue")
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(steps, currents, color="tab:red", linewidth=1.2)
        ax2.set_ylabel("Action current I (A)", color="tab:red")
        ax2.tick_params(axis="y", labelcolor="tab:red")

        ax3.plot(steps, costs, color="tab:green", linewidth=1.2)
        ax3.set_xlabel("Timestep")
        ax3.set_ylabel("Electricity cost ($/MWh)", color="tab:green")
        ax3.tick_params(axis="y", labelcolor="tab:green")
        ax3.grid(True, alpha=0.3)

        ax1.set_title(title)
        fig.tight_layout()
        fig.savefig(png_path, dpi=200)
        plt.close(fig)

    log_mode = "a" if (resume_from and os.path.exists(log_file_path)) else "w"
    with open(log_file_path, log_mode, encoding="utf-8", buffering=1) as log_file:
        if device == "cuda":
            log_print(log_file, f"Using CUDA device: {torch.cuda.get_device_name(0)}")
        else:
            log_print(log_file, "Using CPU device")
        log_print(log_file, f"lambda_tau={args.lambda_tau:g}")

        for epoch_idx in range(start_epoch, args.epochs + 1):
            X_tau = []
            Y = []
            curr_epoch_action_traces = []
            rollout_reward_sums = []
            rollout_discounted_return_starts = []
            for i in range(args.rollouts_per_epoch):
                taul = []
                rl = []
                rollout_actions = []
                trace_rows = []
                collect_trace = i == 0
                cumulative_reward = 0.0

                env = environment(
                    device=device,
                    V0_file=args.v0_file,
                    model_file=args.model_file,
                    cost_file=args.cost_file,
                    tau_penalty_coeff=args.lambda_tau,
                )
                env.num_integration_points = int(args.integration_points)
                env.roll(args.roll_shift * i)
                env.initialize_state()
                T = len(env.C) - 1

                for step_idx in range(T):
                    tau_before = float(env.s["tau"])
                    taul.append(tau_before)
                    if prev_epoch_action_traces is None:
                        # Epoch 1 bootstrap policy:
                        # use cost-file current density trajectory (column 3)
                        # converted to absolute current by multiplying area, with dt=1.
                        seeded_i = torch.clamp(
                            env.C[env.s["tstep"]][1] * env.area,
                            min=0.0,
                            max=float(env.action_space()["I"][-1]),
                        )
                        a1 = {
                            "I": seeded_i,
                            "dt": torch.tensor(10.0, device=device, dtype=seeded_i.dtype),
                        }
                    else:
                        anchor_action = None
                        if i < len(prev_epoch_action_traces):
                            prev_rollout_actions = prev_epoch_action_traces[i]
                            if step_idx < len(prev_rollout_actions):
                                anchor_action = prev_rollout_actions[step_idx]
                        a1 = pi.policy(env, anchor_action=anchor_action)
                    rollout_actions.append((float(a1["I"]), float(a1["dt"])))
                    t_int = env._integration_time()
                    I_trace = (
                        torch.ones_like(t_int, device=device) * a1["I"]
                        + (env.s["I"] - a1["I"]) * (t_int < a1["dt"]) * (a1["dt"] - t_int) / a1["dt"]
                    )
                    V_trace = env._predict_voltage(
                        I_total=I_trace,
                        tau=env.s["tau"],
                        action_I=a1["I"],
                        action_dt=a1["dt"],
                    )
                    voltage_end = float(V_trace[-1])

                    r = float(env.reward(a1))
                    cumulative_reward += r
                    env.step(a1)
                    tau_after = float(env.s["tau"])
                    tau_increment = tau_after - tau_before
                    tau_penalty = float(env.tau_penalty_coeff * tau_increment)
                    current_area_as = torch.sum(
                        0.5 * (I_trace[1:] + I_trace[:-1]) * (t_int[1:] - t_int[:-1])
                    )
                    h2_produced_kg = float(current_area_as / 96485.0 / 1000.0)
                    rl.append(r)

                    if collect_trace:
                        trace_rows.append(
                            {
                                "timestep": step_idx,
                                "action_I": float(a1["I"]),
                                "action_dt": float(a1["dt"]),
                                "voltage_end": voltage_end,
                                "electricity_cost": float(env.s["c"]),
                                "reward": r,
                                "tau_penalty": tau_penalty,
                                "cumulative_reward": cumulative_reward,
                                "tau_increment": tau_increment,
                                "H2_produced_kg": h2_produced_kg,
                            }
                        )

                Rl = []
                for k in range(len(rl)):
                    Rl.append(
                        np.dot(
                            rl[k:],
                            pi.gamma ** np.linspace(0, len(rl) - k - 1, len(rl) - k),
                        )
                    )
                X_tau += taul
                Y += Rl
                rollout_reward_sum = float(np.sum(rl)) if rl else 0.0
                rollout_return_start = float(Rl[0]) if Rl else 0.0
                rollout_reward_sums.append(rollout_reward_sum)
                rollout_discounted_return_starts.append(rollout_return_start)
                curr_epoch_action_traces.append(rollout_actions)
                if collect_trace:
                    epoch_trace_txt = os.path.join(
                        args.output_dir, f"{args.run_name}_rollout1_epoch{epoch_idx:03d}_trace.txt"
                    )
                    _save_rollout_trace_txt(trace_rows=trace_rows, txt_path=epoch_trace_txt)
                    log_print(log_file, f"[trace] saved {epoch_trace_txt}")
                    if epoch_idx == 1:
                        first_epoch_first_rollout_trace = trace_rows
                    if epoch_idx == args.epochs:
                        last_epoch_first_rollout_trace = trace_rows
                tau_end = float(env.s["tau"])
                tau_min = min(taul + [tau_end]) if taul else tau_end
                tau_max = tau_end
                log_print(
                    log_file,
                    f"[rollout] {i + 1}/{args.rollouts_per_epoch} | steps={len(rl)} | "
                    f"reward_sum={rollout_reward_sum:.6f} | "
                    f"discounted_return_start={rollout_return_start:.6f} | "
                    f"tau_min={tau_min:.6f} | tau_max={tau_max:.6f}",
                )
            pi.update(X_tau, Y)
            epoch_avg_reward_sum = (
                float(np.mean(rollout_reward_sums)) if rollout_reward_sums else 0.0
            )
            epoch_avg_discounted_return_start = (
                float(np.mean(rollout_discounted_return_starts))
                if rollout_discounted_return_starts
                else 0.0
            )
            epoch_avg_reward_sums.append(epoch_avg_reward_sum)
            epoch_avg_discounted_return_starts.append(epoch_avg_discounted_return_start)
            prev_epoch_action_traces = curr_epoch_action_traces
            log_print(
                log_file,
                f"[epoch] {epoch_idx}/{args.epochs} | "
                f"avg_reward_sum={epoch_avg_reward_sum:.6f} | "
                f"avg_discounted_return_start={epoch_avg_discounted_return_start:.6f}",
            )
            log_print(log_file, json.dumps(pi.export_value_pair()))
            if (
                (epoch_idx % int(args.checkpoint_every) == 0)
                or (epoch_idx == args.epochs)
            ):
                _save_checkpoint(epoch_done=epoch_idx)

        _save_checkpoint(epoch_done=min(args.epochs, len(epoch_avg_discounted_return_starts)))

        with open(value_out_path, "w") as file:
            json.dump(pi.export_value_pair(), file)
        log_print(log_file, f"[value] saved {value_out_path}")

        if epoch_avg_reward_sums:
            epochs_axis = np.arange(1, len(epoch_avg_reward_sums) + 1)
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(
                epochs_axis,
                epoch_avg_reward_sums,
                marker="o",
            )
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Average reward_sum")
            ax.set_title("Average reward_sum vs Epoch")
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(reward_plot_file, dpi=200)
            plt.close(fig)
            log_print(log_file, f"[plot] saved {reward_plot_file}")

        if epoch_avg_discounted_return_starts:
            epochs_axis = np.arange(1, len(epoch_avg_discounted_return_starts) + 1)
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(
                epochs_axis,
                epoch_avg_discounted_return_starts,
                marker="o",
            )
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Average discounted_return_start")
            ax.set_title("Average discounted_return_start vs Epoch")
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(discounted_plot_file, dpi=200)
            plt.close(fig)
            log_print(log_file, f"[plot] saved {discounted_plot_file}")

        first_epoch_txt = os.path.join(
            args.output_dir, f"{args.run_name}_first_rollout_first_epoch_trace.txt"
        )
        first_epoch_png = os.path.join(
            args.output_dir, f"{args.run_name}_first_rollout_first_epoch_voltage_current_vs_time.png"
        )
        _save_rollout_trace_and_plot(
            trace_rows=first_epoch_first_rollout_trace,
            txt_path=first_epoch_txt,
            png_path=first_epoch_png,
            title="First rollout in first epoch (cost-model bootstrap)",
        )
        if first_epoch_first_rollout_trace:
            log_print(log_file, f"[trace] saved {first_epoch_txt}")
            log_print(log_file, f"[plot] saved {first_epoch_png}")

        last_epoch_txt = os.path.join(
            args.output_dir, f"{args.run_name}_first_rollout_last_epoch_trace.txt"
        )
        last_epoch_png = os.path.join(
            args.output_dir, f"{args.run_name}_first_rollout_last_epoch_voltage_current_vs_time.png"
        )
        _save_rollout_trace_and_plot(
            trace_rows=last_epoch_first_rollout_trace,
            txt_path=last_epoch_txt,
            png_path=last_epoch_png,
            title="First rollout in last epoch (optimized policy)",
        )
        if last_epoch_first_rollout_trace:
            log_print(log_file, f"[trace] saved {last_epoch_txt}")
            log_print(log_file, f"[plot] saved {last_epoch_png}")
