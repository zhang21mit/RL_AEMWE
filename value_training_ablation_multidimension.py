#!/usr/bin/env python3
"""Controlled continuation-value ablations using the existing frozen simulator.

All value estimators use bin means. A0 has 81 tau bins, A1 9x9, A2 9x3x3.
A3 has 3^6 independent-coordinate bins, with a separate 729-cell budget.
Actual cell capacity, memory, coverage and timing are reported per estimator.
Original action grids, cross-pass anchors, fallbacks and tie ordering are reused
by calling value_training.policy.policy, not copied or reimplemented.

All variants preserve the original last-action continuation lookup, including
optional legacy_table. Discounted targets use the original suffix-dot routine.
The last 15-minute hold is reported separately and never enters training targets.
No surrogate weights are trained. See --help and --self-test.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import platform
import threading
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import torch

from value_training import environment, policy, torch_load_compat


FEATURE_NAMES = [
    "tau", "decision_index", "price_usd_per_mwh", "previous_current_a",
    "history_older_duration_s", "history_older_start_a", "history_older_end_a",
    "history_latest_duration_s", "history_latest_start_a", "history_latest_end_a",
]
MODEL_FEATURE_INDICES = {"tau": [0], "tau_time": [0, 1], "tau_time_price": [0, 1, 2],
                         "full": [0, 1, 2, 3, 4, 5], "legacy_table": [0], "tau_coarse": [0]}
MODEL_DIMS = {name: len(indices) for name, indices in MODEL_FEATURE_INDICES.items()}
DEFAULT_MODELS = ["tau", "tau_time", "tau_time_price", "full"]
MODEL_LABELS = {"tau": "A0", "tau_time": "A1", "tau_time_price": "A2", "full": "A3",
                "legacy_table": "Original table (A0 alias)", "tau_coarse": "Coarsened tau diagnostic"}
METHOD_NOTES = {
    "terminal": "Original behavior for EVERY variant: score every action, including the last optimized decision, with r + gamma*V(next_state). Realized return targets end at the last optimized reward with no terminal value. The original action-scoring/target distinction is preserved for A0 fidelity.",
    "history": "Ten raw state fields are recorded. At decision boundaries, history is exactly the preceding ramp followed by a constant-current hold. Current, prior ramp duration and prior ramp start current determine all six history fields (900 s total); initial missing history has zero duration/start and decision_index=0. A3 bins these six independent coordinates, not redundant history endpoints. Coarse bins still aggregate different histories.",
    "hold": "Original len(price)-1 optimized intervals, then one unchanged-current hold reported separately. Hold excluded from all return targets.",
    "anchors": "Original policy.policy implementation; rate constraint uses previous-pass anchor current, not preceding physical current. Same pass budgets; realized candidate counts may differ with learned anchors.",
    "prices": "Circular offsets reuse one observed price record, not independent market data. No phase or future-price feature is supplied; even full remains an approximation across pooled offsets.",
    "diagnostic": "Separate bin tables fit common fixed CM-policy returns, with entire circular offsets withheld. A0 is the original tau-bin estimator refitted to these targets, not ground truth. A tau-only diagnostic matching A3 tau bins helps distinguish coarsening from additional conditioning. No test-target tuning.",
    "evaluation": "Replay/report final optimized schedule, without an extra policy-improvement pass. Final saved critic is fitted after that schedule was generated.",
    "voltage_metric": "degradation_component_at_3acm2_mv = 1000*f_theta(3 A/cm2)*terminal_tau; excludes transient correction and low-current relaxation, and is not a measured voltage increment.",
    "reward_units": "Original simulator reward = 10000*net_revenue_USD - lambda_tau*delta_tau, subject to floating-point integration roundoff. Within-step voltage uses tau before the interval, as in the original implementation.",
    "error_target": "G_k = sum from j=k to H-1 of gamma^(j-k)*r_j, computed directly from COMMON fixed CM-policy simulator trajectories. This is not experimental ground truth, an optimal value, or the saved table. Diagnostic critics are fitted separately from control critics.",
    "compute": "A0/A1/A2 default to81 value slots each; A3 has a separate default729-cell budget (nine times larger). Effective cells and allocated capacity are reported separately. Timings are measured, not assumed slower for A3. Action selection is a SUBSET of rollout time. runtime_seconds excludes setup, diagnostics, plotting and final saves. CPU seconds are not GPU time; sampled RSS/CUDA allocator peaks include the frozen voltage simulator. Equal-resolution dense size is calculated only, never allocated.",
    "budget_interpretation": "A3 is allowed more cells than A0/A1/A2, so this is not a strictly equal-capacity comparison. Adding information still changes per-axis resolution; worse A3 does not establish that tau is sufficient. The coarsened tau-only diagnostic matches A3 tau resolution. Future neural value approximators are a possibility, not evaluated here.",
    "missing_bins": "Original behavior: unvisited cells start at zero; cells visited in prior epochs retain their previous value until updated. There is no tau-only fallback, interpolation, or extra neural model. Control miss rate counts all evaluated continuation lookups, including the last decision and candidates later rejected by constraints.",
    "return_calculation": "Original numerical routine: np.dot(rewards[k:], gamma**np.linspace(0, H-k-1, H-k)) for every k. No backwards-recursion replacement; reward_sum and discounted_return_start are logged separately for every rollout and averaged separately per epoch.",
    "execution": "Frozen voltage predictor loaded once per model and reset to the same initial state for every rollout; no gradient graphs are built. Extra voltage/physical reporting is computed only for the first rollout of each epoch. These avoid repeated loading and unused computations; all variants share these optimizations. This is not a benchmark of the original script's implementation overhead.",
    "repeats": "Table fitting and simulator are deterministic. Seed repeats measure timing variability, not independent outcome uncertainty; the diagnostic train/test split is fixed separately.",
}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def discounted_returns(rewards, gamma):
    """Use the original suffix-dot calculation, including its summation order."""
    return np.asarray([
        np.dot(rewards[k:], gamma ** np.linspace(0, len(rewards) - k - 1,
                                                len(rewards) - k))
        for k in range(len(rewards))
    ], dtype=np.float64)


def state_features(env):
    """Decision-boundary state; initial missing segments match simulator zeros."""
    history = [[0.0, 0.0, 0.0]] * (2 - len(env.segment_history[-2:]))
    history += [[float(seg[key]) for key in ("duration", "start", "end")]
                for seg in env.segment_history[-2:]]
    return np.asarray([float(env.s["tau"]), float(env.s["tstep"]),
                       float(env.s["c"]), float(env.s["I"]),
                       *history[0], *history[1]], dtype=np.float32)


def next_state_features(env, action_space, next_tau):
    """Vectorized candidate successor states, with no mutation of the simulator.

    Every original step appends ramp then hold, replacing its two-slot history.
    Therefore the six successor history fields below are exact, not summaries.
    """
    shape = next_tau.shape
    dtype, device = next_tau.dtype, next_tau.device
    current = action_space["I"][:, None].expand(shape)
    duration = action_space["dt"][None, :].expand(shape)
    duration = duration.clamp(0.0, float(env.interval_seconds))
    preceding = torch.as_tensor(env.s["I"], device=device, dtype=dtype).expand(shape)
    k = int(env.s["tstep"]) + 1
    price = torch.as_tensor(env.C[k, 0], device=device, dtype=dtype).expand(shape)
    return torch.stack([
        next_tau, torch.full_like(next_tau, float(k)), price, current,
        duration, preceding, current,
        float(env.interval_seconds) - duration, current, current,
    ], dim=-1)


def bin_shape(name, args):
    return {"tau": (args.tau_points,), "legacy_table": (args.tau_points,),
            "tau_coarse": (args.bins_a3[0] if args.coarse_tau_bins is None else args.coarse_tau_bins,), "tau_time": tuple(args.bins_a1),
            "tau_time_price": tuple(args.bins_a2), "full": tuple(args.bins_a3)}[name]


def table_config(name, args):
    shape = bin_shape(name, args)
    effective = math.prod(shape)
    capacity = args.a3_table_budget if name == "full" else args.table_budget
    if len(shape) != MODEL_DIMS[name] or min(shape) < 2 or effective > capacity:
        raise ValueError(f"{name}: each coordinate needs at least two bins and product {effective} must fit its capacity {capacity}")
    return {"bin_counts": list(shape), "table_budget": capacity,
            "tau_bin_interval": (float(torch.linspace(0, float(args.tau_max), shape[0], device=args.device)[1])
                                 if name in ("tau", "legacy_table") else float(np.float32(args.tau_max / shape[0]))),
            "table_effective_cells": effective, "unused_storage_slots": capacity - effective,
            "table_axis_features": [FEATURE_NAMES[i] for i in MODEL_FEATURE_INDICES[name]],
            "feature_bounds": args.feature_bounds,
            "tau_bin_rule": ("original float32 linspace interval, endpoint/overflow clipped" if name in ("tau", "legacy_table")
                             else "uniform finite intervals tau_max/n_tau, endpoint/overflow clipped"),
            "other_bin_rule": "uniform intervals over declared bounds; endpoint/overflow clipped",
            "unvisited_value": 0.0, "update_rule": "mean of this epoch's returns per visited bin; retain prior values for unvisited bins",
            "value_parameter_count": capacity,
            "equal_resolution_dense_cells": args.tau_points ** MODEL_DIMS[name],
            "equal_resolution_dense_value_bytes": 4 * args.tau_points ** MODEL_DIMS[name],
            "representation": "bin-based table; declared per-model capacity, no value neural network"}


class BinnedValue:
    """Small bounded grid, updated by the original per-bin sample mean rule."""
    def __init__(self, name, args):
        self.name, self.device, self.args = name, args.device, args
        self.indices = MODEL_FEATURE_INDICES[name]
        self.shape = bin_shape(name, args)
        self.metadata = table_config(name, args)
        self.capacity = self.metadata["table_budget"]
        self.values = torch.zeros(self.capacity, dtype=torch.float32, device=self.device)
        # Counts measure cumulative support only, never reweight the epoch mean.
        self.counts = torch.zeros(self.capacity, dtype=torch.int64, device=self.device)

    def _check_history(self, x):
        if self.name != "full":
            return
        active = x[:, 1] > 0
        if np.any(active):
            selected = x[active]
            np.testing.assert_allclose(selected[:, 6], selected[:, 3], atol=1e-4)
            np.testing.assert_allclose(selected[:, 8], selected[:, 3], atol=1e-4)
            np.testing.assert_allclose(selected[:, 9], selected[:, 3], atol=1e-4)
            np.testing.assert_allclose(selected[:, 7], 900. - selected[:, 4], atol=1e-4)
        if np.any(~active):
            np.testing.assert_allclose(x[~active, 4:], 0., atol=1e-4)

    def index_tensor(self, x):
        x = x.to(self.device)
        if not bool(torch.isfinite(x[..., self.indices]).all()):
            raise ValueError("Non-finite table input")
        index = torch.zeros(x.shape[:-1], dtype=torch.long, device=self.device)
        for field, bins in zip(self.indices, self.shape):
            if field == 0:
                coordinate = torch.floor(x[..., field].clamp_min(0) / self.metadata["tau_bin_interval"])
            else:
                low, high = self.args.feature_bounds[field]
                coordinate = torch.floor((x[..., field] - low) / (high - low) * bins)
            index = index * bins + coordinate.long().clamp(0, bins - 1)
        return index

    def index_numpy(self, x):
        # Original fitting bins use float64 NumPy, as in policy.update.
        x = np.asarray(x, dtype=np.float64)
        if not np.isfinite(x[:, self.indices]).all():
            raise ValueError("Non-finite table input")
        index = np.zeros(len(x), dtype=np.int64)
        for field, bins in zip(self.indices, self.shape):
            if field == 0:
                coordinate = np.floor(np.clip(x[:, field], 0., None) / self.metadata["tau_bin_interval"])
            else:
                low, high = self.args.feature_bounds[field]
                coordinate = np.floor((x[:, field] - low) / (high - low) * bins)
            index = index * bins + np.clip(coordinate.astype(np.int64), 0, bins - 1)
        return index

    def predict_tensor(self, features):
        return self.values[self.index_tensor(features)]

    @torch.no_grad()
    def predict(self, x):
        return self.predict_tensor(torch.as_tensor(x, dtype=torch.float32, device=self.device)).cpu().numpy()

    @torch.no_grad()
    def unseen_mask(self, x):
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        return (self.counts[self.index_tensor(x)] == 0).cpu().numpy()

    def metrics(self):
        effective = self.metadata["table_effective_cells"]
        occupied = int((self.counts[:effective] > 0).sum())
        return {"table_allocated_cells": len(self.values), "table_effective_cells": effective,
                "table_occupied_cells": occupied, "table_coverage_fraction": occupied / effective,
                "table_value_storage_bytes": self.values.numel() * self.values.element_size(),
                "table_auxiliary_storage_bytes": self.counts.numel() * self.counts.element_size(),
                "equal_resolution_dense_cells": self.metadata["equal_resolution_dense_cells"],
                "equal_resolution_dense_value_bytes": self.metadata["equal_resolution_dense_value_bytes"]}

    def fit(self, x, y, epoch=1):
        x, y = np.asarray(x), np.asarray(y, dtype=np.float64)
        if len(x) != len(y) or not len(y) or not np.isfinite(y).all():
            raise ValueError("Fitting needs finite state/return rows of matching nonzero length")
        self._check_history(x)
        index = self.index_numpy(x)
        sums = np.zeros(self.capacity, dtype=np.float64)
        counts = np.zeros(self.capacity, dtype=np.int64)
        np.add.at(sums, index, y)
        np.add.at(counts, index, 1)
        values = self.values.detach().cpu().numpy().copy()
        visited = counts > 0
        values[visited] = (sums[visited] / counts[visited]).astype(np.float32)
        self.values = torch.tensor(values, dtype=torch.float32, device=self.device)
        self.counts += torch.tensor(counts, dtype=torch.int64, device=self.device)
        return {"fit_rmse": float(np.sqrt(np.mean((self.predict(x) - y) ** 2))),
                "gradient_updates": 0, "fit_tau_min": float(x[:, 0].min()),
                "fit_tau_max": float(x[:, 0].max()), **self.metrics()}

    def pack(self):
        return {"kind": "budgeted_bin_table_v2", "metadata": self.metadata,
                "values": self.values, "counts": self.counts}

    def unpack(self, data):
        if data.get("kind") != "budgeted_bin_table_v2" or data["metadata"] != self.metadata:
            raise ValueError("Checkpoint is not this budgeted bin table; use a new output directory")
        self.values = data["values"].to(self.device)
        self.counts = data["counts"].to(self.device)
        if self.values.shape != (self.capacity,) or self.counts.shape != self.values.shape:
            raise ValueError("Checkpoint table capacity mismatch")


def make_value(name, args, seed):
    return BinnedValue(name, args)


class RecordingEnvironment:
    """Transparent adapter: observe the exact candidates chosen by original code."""
    def __init__(self, env):
        self.env, self.last_action_space = env, None
        self.reward_calls, self.candidate_evaluations = 0, 0

    def __getattr__(self, key):
        return getattr(self.env, key)

    def reward_batch(self, action_space=None):
        if action_space is None:
            action_space = self.env.action_space()
        self.last_action_space = action_space
        self.reward_calls += 1
        self.candidate_evaluations += len(action_space["I"]) * len(action_space["dt"])
        return self.env.reward_batch(action_space)


class AblationPolicy(policy):
    def __init__(self, value_model, args, horizon):
        super().__init__(device=args.device, tau_max=args.tau_max,
                         tau_points=args.tau_points, max_delta_i=args.max_delta_i,
                         max_ramp_a_per_s=args.max_ramp_a_per_s)
        self.set_gamma(args.gamma)
        self.value_model, self.horizon = value_model, horizon
        self.recorder = None
        self.candidate_evaluations, self.reward_batch_calls = 0, 0
        self.action_selection_seconds, self.action_selection_cpu_seconds = 0.0, 0.0
        self.value_queries, self.unseen_value_queries = 0, 0

    @torch.no_grad()
    def policy(self, env, anchor_action=None):
        sync_device(self.device)
        started, cpu_started = time.perf_counter(), time.process_time()
        self.recorder = RecordingEnvironment(env)
        action = super().policy(self.recorder, anchor_action=anchor_action)
        sync_device(self.device)
        self.action_selection_seconds += time.perf_counter() - started
        self.action_selection_cpu_seconds += time.process_time() - cpu_started
        self.candidate_evaluations += self.recorder.candidate_evaluations
        self.reward_batch_calls += self.recorder.reward_calls
        return action

    def value_fn(self, next_tau):
        env = self.recorder.env
        if isinstance(self.value_model, BinnedValue):
            if self.value_model.name in ("tau", "legacy_table", "tau_coarse"):
                index = torch.floor(next_tau.clamp_min(0) / self.value_model.metadata["tau_bin_interval"]).long().clamp(0, self.value_model.shape[0] - 1)
            else:
                features = next_state_features(env, self.recorder.last_action_space, next_tau)
                index = self.value_model.index_tensor(features)
            self.value_queries += index.numel()
            self.unseen_value_queries += int((self.value_model.counts[index] == 0).sum())
            return self.value_model.values[index]
        features = next_state_features(env, self.recorder.last_action_space, next_tau)
        return self.value_model.predict_tensor(features)


def sync_device(device):
    if device == "cuda":
        torch.cuda.synchronize()


def process_rss_mb():
    """Current resident process memory; Linux/Colab needs no extra dependency."""
    try:
        with open("/proc/self/statm") as stream:
            resident_pages = int(stream.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
    except (OSError, ValueError, IndexError):
        try:
            import psutil
            return psutil.Process().memory_info().rss / 2 ** 20
        except ImportError:
            return None


class ComputeMonitor:
    """Scoped timing and sampled RSS; CUDA peaks are per scope, not lifetime."""
    def __init__(self, device, reset_cuda=True):
        self.device, self.reset_cuda = device, reset_cuda
        self.stop = threading.Event()
        self.peak_rss = None

    def sample(self):
        rss = process_rss_mb()
        if rss is not None:
            self.peak_rss = rss if self.peak_rss is None else max(self.peak_rss, rss)

    def __enter__(self):
        sync_device(self.device)
        if self.device == "cuda" and self.reset_cuda:
            torch.cuda.reset_peak_memory_stats()
        self.sample()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()
        self.started, self.cpu_started = time.perf_counter(), time.process_time()
        return self

    def poll(self):
        while not self.stop.wait(.05):
            self.sample()

    def __exit__(self, *_):
        sync_device(self.device)
        self.seconds = time.perf_counter() - self.started
        self.cpu_seconds = time.process_time() - self.cpu_started
        self.stop.set()
        self.thread.join()
        self.sample()
        self.metrics = {"seconds": self.seconds, "cpu_seconds": self.cpu_seconds,
                        "peak_process_rss_mb": self.peak_rss,
                        "peak_cuda_allocated_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if self.device == "cuda" else None,
                        "peak_cuda_reserved_mb": torch.cuda.max_memory_reserved() / 2 ** 20 if self.device == "cuda" else None}


def optional_max(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return max(values) if values else None


def hardware_info(device):
    return {"platform": platform.platform(), "processor": platform.processor(),
            "torch_version": torch.__version__, "device": device,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name() if device == "cuda" else None,
            "cpu_threads": torch.get_num_threads(),
            "rss_sampling_period_seconds": .05}


@torch.no_grad()
def step_measurements(env, action, advance=True):
    """Physical/economic reporting uses the original within-step voltage model."""
    before = float(env.s["tau"])
    price = float(env.s["c"])
    t = env._integration_time()
    current = (torch.ones_like(t) * action["I"] +
               (env.s["I"] - action["I"]) * (t < action["dt"]) *
               (action["dt"] - t) / action["dt"])
    voltage = env._predict_voltage(current, env.s["tau"], action["I"], action["dt"])
    charge = torch.trapz(current, t)
    energy_j = torch.trapz(current * voltage.clamp_min(0), t)
    reward = float(env.reward(action))
    if advance:
        env.step(action)
        increment = float(env.s["tau"]) - before
    else:
        _, delta = env.reward_batch({"I": action["I"].reshape(1),
                                     "dt": action["dt"].reshape(1)})
        increment = float(delta[0, 0])
    h2 = float(charge) / 96485.0 / 1000.0
    cost = price * float(energy_j) / 3.6e9
    return {"reward": reward, "tau_before": before, "tau_after": before + increment,
            "tau_increment": increment, "tau_penalty": env.tau_penalty_coeff * increment,
            "price_usd_per_mwh": price, "h2_kg": h2, "energy_kwh": float(energy_j) / 3.6e6,
            "electricity_cost_usd": cost, "h2_revenue_usd": 2.79 * h2,
            "net_revenue_usd": 2.79 * h2 - cost, "voltage_end_v": float(voltage[-1])}


@torch.no_grad()
def rollout(env, controller, horizon, anchors=None, detailed=False):
    x, rewards, actions, trace = [], [], [], []
    for k in range(horizon):
        x.append(state_features(env))
        if anchors is None:
            current = (env.C[k, 1] * env.area).clamp(0, 12)
            action = {"I": current, "dt": torch.tensor(10., device=env.device)}
        else:
            action = controller.policy(env, anchor_action=anchors[k])
        actions.append([float(action["I"]), float(action["dt"])])
        if detailed:
            row = {"decision_index": k, "time_h": k * env.interval_seconds / 3600,
                   "action_I_a": actions[-1][0], "action_dt_s": actions[-1][1]}
            row.update(step_measurements(env, action))
            trace.append(row)
            reward = row["reward"]
        else:
            reward = float(env.reward(action))
            env.step(action)
        rewards.append(reward)
    returns = discounted_returns(rewards, controller.gamma)
    metrics = {"reward_sum": float(np.sum(rewards)), "discounted_return_start": float(returns[0]),
               "terminal_tau_optimized": float(env.s["tau"])}
    return np.asarray(x), returns, actions, trace, metrics


def summarize_schedule(trace, hold, args, degradation_prefactor):
    rows = trace + [hold]
    total_h2 = sum(row["h2_kg"] for row in rows)
    total_energy = sum(row["energy_kwh"] for row in rows)
    return {"optimized_intervals": len(trace), "hold_intervals": 1,
            "duration_h": len(rows) * 0.25,
            "reward_sum_optimized": sum(row["reward"] for row in trace),
            "discounted_return_optimized": float(discounted_returns([r["reward"] for r in trace], args.gamma)[0]),
            "reward_sum_with_hold": sum(row["reward"] for row in rows),
            "discounted_return_with_hold": float(discounted_returns([r["reward"] for r in rows], args.gamma)[0]),
            "terminal_tau_optimized": trace[-1]["tau_after"], "terminal_tau_with_hold": hold["tau_after"],
            "hydrogen_kg_with_hold": total_h2, "energy_kwh_with_hold": total_energy,
            "sec_kwh_per_kg_with_hold": total_energy / total_h2 if total_h2 > 0 else None,
            "electricity_cost_usd_with_hold": sum(r["electricity_cost_usd"] for r in rows),
            "hydrogen_revenue_usd_with_hold": sum(r["h2_revenue_usd"] for r in rows),
            "net_revenue_usd_with_hold": sum(r["net_revenue_usd"] for r in rows),
            "degradation_penalty_optimized": sum(r["tau_penalty"] for r in trace),
            "degradation_penalty_with_hold": sum(r["tau_penalty"] for r in rows),
            "degradation_component_at_3acm2_mv_optimized": 1000. * degradation_prefactor * trace[-1]["tau_after"],
            "degradation_component_at_3acm2_mv_with_hold": 1000. * degradation_prefactor * hold["tau_after"]}


def run_diagnostics(bank_path, output, args, models):
    # A0 is the original tau-bin reference. The cheap coarsened tau diagnostic
    # isolates tau coarsening; it is not another full control run.
    models = list(dict.fromkeys([*models, "tau", "tau_coarse"]))
    output.mkdir(parents=True, exist_ok=True)
    bank = np.load(bank_path)
    x, y, group = bank["x"], bank["y"], bank["offset"]
    groups = sorted(set(int(g) for g in group))
    if len(groups) < 2:
        write_json(output / "split.json", {"status": "not_run", "reason": "Need at least two distinct circular offsets; duplicate repeats are not independent."})
        return
    permutation = np.random.default_rng(args.diagnostic_split_seed).permutation(groups)
    count = max(1, min(len(groups) - 1, math.ceil(len(groups) * args.diagnostic_test_fraction)))
    test_groups = sorted(int(g) for g in permutation[:count])
    test = np.isin(group, test_groups)
    train = ~test
    scale = max(float(np.std(y[train])), 1e-9)
    write_json(output / "split.json", {"train_offsets": sorted(set(groups) - set(test_groups)),
               "test_offsets": test_groups, "train_states": int(train.sum()),
               "test_states": int(test.sum()), "return_normalization_std_train": scale,
               "train_tau_range": [float(x[train, 0].min()), float(x[train, 0].max())],
               "test_tau_range": [float(x[test, 0].min()), float(x[test, 0].max())],
               "fixed_policy": "CM current from each shifted cost record, 10 s ramps, no value-based choices.",
               "table_reference": "A0 uses original tau-bin averaging refitted to SAME CM targets; tau_coarse matches A3 tau resolution by default. Neither is ground truth.",
               "scope": "Held-out circular alignments from the SAME observed price record; not unseen market trajectories.",
               "separate_critic": True, "no_test_tuning": True})
    rows = []
    for seed in args.seeds:
        for name in models:
            completion_path = output / f"{name}_seed{seed}_metrics.json"
            if completion_path.exists():
                if not args.auto_resume:
                    raise FileExistsError(f"Diagnostic exists: {completion_path}. Use --auto-resume or a new directory.")
                continue
            value = make_value(name, args, seed)
            with ComputeMonitor(args.device) as fitting:
                fit_metrics = value.fit(x[train], y[train], epoch=1)
            with ComputeMonitor(args.device) as predicting:
                prediction = value.predict(x[test])
            residual = prediction - y[test]
            unseen = value.unseen_mask(x[test])
            rmse = float(np.sqrt(np.mean(residual ** 2)))
            row = {"model": name, "seed": seed, "rmse": rmse, "mae": float(np.mean(np.abs(residual))),
                   "ablation": MODEL_LABELS[name],
                   "bias": float(np.mean(residual)), "normalized_rmse": rmse / scale,
                   "train_states": int(train.sum()), "test_states": int(test.sum()),
                   "representation": "budgeted bin table fitted to common CM targets",
                   "bin_counts": list(value.shape),
                   "unseen_bin_fraction": float(np.mean(unseen)),
                   **value.metrics(),
                   "target": "held-out fixed-CM-policy discounted simulator return",
                   "return_normalization_std_train": scale,
                   "hardware": hardware_info(args.device),
                   "fit_seconds": fitting.seconds, "prediction_seconds": predicting.seconds,
                   "fit_cpu_seconds": fitting.cpu_seconds, "prediction_cpu_seconds": predicting.cpu_seconds,
                   "gradient_updates": fit_metrics["gradient_updates"],
                   "runtime_seconds": fitting.seconds + predicting.seconds,
                   **{key: optional_max([fitting.metrics, predicting.metrics], key) for key in
                      ("peak_process_rss_mb", "peak_cuda_allocated_mb", "peak_cuda_reserved_mb")}}
            rows.append(row)
            records = []
            for features, target, predicted, offset, is_unseen in zip(x[test], y[test], prediction, group[test], unseen):
                record = {"offset": int(offset), **dict(zip(FEATURE_NAMES, features.astype(float))),
                          "target_return": float(target), "predicted_return": float(predicted),
                          "residual": float(predicted - target), "unseen_bin": bool(is_unseen)}
                records.append(record)
            write_csv(output / f"{name}_seed{seed}_predictions.csv", records)
            torch.save(value.pack(), output / f"{name}_seed{seed}_critic.pt")
            write_json(output / f"{name}_seed{seed}_table_config.json", value.metadata)
            write_json(completion_path, row)
            del value
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()
    # Descriptive held-out within-tau-bin return dispersion, shared by all models.
    bins = np.clip(np.floor(x[test, 0].astype(np.float64) / table_config("tau", args)["tau_bin_interval"]),
                   0, args.tau_points - 1).astype(int)
    dispersion = [{"tau_bin": int(b), "n": int((bins == b).sum()),
                   "mean_return": float(np.mean(y[test][bins == b])),
                   "std_return": float(np.std(y[test][bins == b]))}
                  for b in sorted(set(bins))]
    write_csv(output / "within_tau_bin_return_dispersion.csv", dispersion)
    rows = [json.loads(path.read_text()) for path in sorted(output.glob("*_seed*_metrics.json"))]
    write_csv(output / "summary.csv", rows)


def run_model(name, seed, args, base_config):
    run_dir = args.output_dir / f"{name}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {**base_config, "model": name, "seed": seed,
              "active_features": [FEATURE_NAMES[i] for i in MODEL_FEATURE_INDICES[name]],
              **table_config(name, args)}
    config_path, checkpoint_path = run_dir / "config.json", run_dir / "checkpoint.pt"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError(f"Existing run configuration differs: {run_dir}. Choose a new --output-dir.")
        if not args.auto_resume:
            raise FileExistsError(f"Run exists: {run_dir}. Use --auto-resume or a new --output-dir.")
        if (run_dir / "summary.json").exists():
            print(f"[skip completed] {name} seed={seed}", flush=True)
            return json.loads((run_dir / "summary.json").read_text())
    else:
        write_json(config_path, config)
    setup_started = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    value = make_value(name, args, seed)
    env = environment(V0_file=args.v0_file, model_file=args.model_file,
                      cost_file=args.cost_file, device=args.device,
                      tau_penalty_coeff=args.lambda_tau)
    env.num_integration_points = args.integration_points
    for module in (env.kinetics_model, env.corr_model):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    prices = env.C.clone()
    horizon = len(prices) - 1 if args.max_steps is None else min(args.max_steps, len(prices) - 1)
    controller = AblationPolicy(value, args, horizon)
    sync_device(args.device)
    setup_seconds = time.perf_counter() - setup_started
    start_epoch, anchors, epoch_rows, rollout_rows = 1, None, [], []
    sessions = []
    elapsed_prior = 0.0
    if args.auto_resume and checkpoint_path.exists():
        saved = torch_load_compat(checkpoint_path, map_location=args.device)
        if saved["config"] != config:
            raise ValueError("Checkpoint configuration mismatch")
        value.unpack(saved["value"])
        anchors, epoch_rows, rollout_rows = saved["anchors"], saved["epoch_rows"], saved["rollout_rows"]
        controller.candidate_evaluations = saved["candidate_evaluations"]
        controller.reward_batch_calls = saved["reward_batch_calls"]
        controller.action_selection_seconds = saved.get("action_selection_seconds", 0.0)
        controller.action_selection_cpu_seconds = saved.get("action_selection_cpu_seconds", 0.0)
        controller.value_queries = saved["value_queries"]
        controller.unseen_value_queries = saved["unseen_value_queries"]
        elapsed_prior = saved["elapsed_seconds"]
        sessions = saved.get("compute_sessions", [])
        start_epoch = saved["epoch"] + 1
        if start_epoch > args.epochs:
            if "final_summary" in saved:
                write_json(run_dir / "summary.json", saved["final_summary"])
                return saved["final_summary"]
            raise ValueError("Completed checkpoint lacks final summary")
        # Do not retain duplicate loaded checkpoint tensors during measurement.
        del saved
        gc.collect()
        sync_device(args.device)
        if args.device == "cuda":
            torch.cuda.empty_cache()
    sessions.append({"start_epoch": start_epoch, "hardware": hardware_info(args.device),
                     "setup_seconds": setup_seconds})
    started = time.perf_counter()
    bank_path = args.output_dir / "diagnostics" / "fixed_policy_bank.npz"
    final_summary = None
    for epoch in range(start_epoch, args.epochs + 1):
        with ComputeMonitor(args.device) as epoch_compute:
            all_x, all_y, new_anchors, rewards, returns = [], [], [], [], []
            bank_x, bank_y, bank_groups, seen = [], [], [], set()
            count_before = controller.candidate_evaluations
            search_before = controller.action_selection_seconds
            queries_before, unseen_before = controller.value_queries, controller.unseen_value_queries
            rollout_started = time.perf_counter()
            unshifted_summary = None
            for rollout_index in range(args.rollouts_per_epoch):
                offset = (args.roll_shift * rollout_index) % len(prices)
                env.C = torch.roll(prices, offset, dims=0)
                env.initialize_state()
                x, y, actions, trace, metrics = rollout(
                    env, controller, horizon,
                    anchors=None if anchors is None else anchors[rollout_index], detailed=rollout_index == 0)
                all_x.append(x)
                all_y.append(y)
                new_anchors.append(actions)
                rewards.append(metrics["reward_sum"])
                returns.append(metrics["discounted_return_start"])
                rollout_rows.append({"epoch": epoch, "rollout_index": rollout_index,
                                     "offset": offset, **metrics})
                if epoch == 1 and offset not in seen:
                    seen.add(offset)
                    bank_x.append(x)
                    bank_y.append(y)
                    bank_groups.append(np.full(len(y), offset, dtype=np.int64))
                if rollout_index == 0:
                    write_csv(run_dir / "traces" / f"epoch{epoch:03d}_unshifted.csv", trace)
                    if epoch == args.epochs:
                        hold_action = {"I": env.s["I"], "dt": torch.tensor(10., device=args.device)}
                        hold = {"decision_index": horizon, "time_h": horizon * 0.25,
                                "action_I_a": float(hold_action["I"]), "action_dt_s": 10.0}
                        hold.update(step_measurements(env, hold_action, advance=False))
                        write_csv(run_dir / "final_schedule.csv", trace + [hold])
                        with torch.no_grad():
                            factor = float(env.kinetics_model(torch.tensor([3.], device=args.device))[0, 0])
                        unshifted_summary = summarize_schedule(trace, hold, args, factor)
                print(f"[{name} seed={seed}] epoch={epoch}/{args.epochs} rollout={rollout_index + 1}/{args.rollouts_per_epoch} steps={horizon} reward_sum={metrics['reward_sum']:.6f} discounted_return_start={metrics['discounted_return_start']:.6f}", flush=True)
            if epoch == 1 and not bank_path.exists():
                bank_path.parent.mkdir(parents=True, exist_ok=True)
                # Shared deterministic bootstrap data; no learned-critic decisions.
                temporary = bank_path.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, x=np.concatenate(bank_x), y=np.concatenate(bank_y),
                                    offset=np.concatenate(bank_groups))
                temporary.replace(bank_path)
            sync_device(args.device)
            rollout_seconds = time.perf_counter() - rollout_started
            x, y = np.concatenate(all_x), np.concatenate(all_y)
            with ComputeMonitor(args.device, reset_cuda=False) as fitting:
                fit = value.fit(x, y, epoch=epoch)
            fit_seconds = fitting.seconds
            anchors = new_anchors
        epoch_rows.append({"epoch": epoch, "mean_reward_sum": float(np.mean(rewards)),
                           "mean_discounted_return_start": float(np.mean(returns)),
                           "training_states": len(y), **fit, "fit_seconds": fit_seconds,
                           "fit_cpu_seconds": fitting.cpu_seconds,
                           "epoch_seconds": epoch_compute.seconds,
                           "rollout_seconds": rollout_seconds,
                           "action_selection_seconds": controller.action_selection_seconds - search_before,
                           "training_cpu_seconds": epoch_compute.cpu_seconds,
                           "cumulative_runtime_seconds": elapsed_prior + time.perf_counter() - started,
                           "control_value_queries": controller.value_queries - queries_before,
                           "control_unseen_bin_fraction": (controller.unseen_value_queries - unseen_before) / (controller.value_queries - queries_before) if controller.value_queries > queries_before else None,
                           **{key: epoch_compute.metrics[key] for key in
                              ("peak_process_rss_mb", "peak_cuda_allocated_mb", "peak_cuda_reserved_mb")},
                           "candidate_evaluations": controller.candidate_evaluations - count_before})
        print(f"[{name} seed={seed}] epoch={epoch}/{args.epochs} avg_reward_sum={np.mean(rewards):.6f} avg_discounted_return_start={np.mean(returns):.6f}", flush=True)
        write_csv(run_dir / "training_metrics.csv", epoch_rows)
        write_csv(run_dir / "rollout_metrics.csv", rollout_rows)
        elapsed = elapsed_prior + time.perf_counter() - started
        if epoch == args.epochs:
            final_summary = {"model": name, "seed": seed, "active_input_scalars": MODEL_DIMS[name],
                             "ablation": MODEL_LABELS[name],
                             "value_parameter_count": config["value_parameter_count"],
                             "bin_counts": list(value.shape), "table_budget": value.capacity,
                             **value.metrics(),
                             "control_value_queries": controller.value_queries,
                             "control_unseen_bin_fraction": controller.unseen_value_queries / controller.value_queries if controller.value_queries else None,
                             "epochs": args.epochs, "rollouts_per_epoch": args.rollouts_per_epoch,
                             "unique_training_offsets": len({(args.roll_shift * i) % len(prices) for i in range(args.rollouts_per_epoch)}),
                             "candidate_evaluations": controller.candidate_evaluations,
                             "candidate_reward_batch_calls": controller.reward_batch_calls,
                             "runtime_seconds": elapsed, "setup_seconds_current_session": setup_seconds,
                             "setup_seconds": sum(session["setup_seconds"] for session in sessions),
                             "fit_seconds_total": sum(row["fit_seconds"] for row in epoch_rows),
                             "rollout_seconds_total": sum(row["rollout_seconds"] for row in epoch_rows),
                             "action_selection_seconds_total": controller.action_selection_seconds,
                             "training_cpu_seconds_total": sum(row["training_cpu_seconds"] for row in epoch_rows),
                             "gradient_updates_total": sum(row["gradient_updates"] for row in epoch_rows),
                             "training_tau_min": min(row["fit_tau_min"] for row in epoch_rows),
                             "training_tau_max": max(row["fit_tau_max"] for row in epoch_rows),
                             **{key: optional_max(epoch_rows, key) for key in
                                ("peak_process_rss_mb", "peak_cuda_allocated_mb", "peak_cuda_reserved_mb")},
                             "hardware": hardware_info(args.device),
                             "compute_sessions": sessions,
                             "terminal_mode": "original_last_action_bootstrap_for_all_variants",
                             **unshifted_summary}
        if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            payload = {"config": config, "epoch": epoch, "value": value.pack(), "anchors": anchors,
                       "epoch_rows": epoch_rows, "rollout_rows": rollout_rows,
                       "candidate_evaluations": controller.candidate_evaluations,
                       "action_selection_seconds": controller.action_selection_seconds,
                       "action_selection_cpu_seconds": controller.action_selection_cpu_seconds,
                       "compute_sessions": sessions,
                       "value_queries": controller.value_queries,
                       "unseen_value_queries": controller.unseen_value_queries,
                       "reward_batch_calls": controller.reward_batch_calls, "elapsed_seconds": elapsed}
            if final_summary is not None:
                payload["final_summary"] = final_summary
            temporary = checkpoint_path.with_suffix(".tmp.pt")
            torch.save(payload, temporary)
            temporary.replace(checkpoint_path)
    write_json(run_dir / "summary.json", final_summary)
    return final_summary


def self_test(args):
    """Tiny deterministic checks; no checkpoints or learned surrogate are loaded."""
    from types import SimpleNamespace

    class FakeEnvironment(environment):
        def __init__(self):
            self.device, self.area = "cpu", 4.0
            self.interval_seconds, self.num_integration_points = 900., 5
            self.C = torch.tensor([[10., 1.], [20., 1.], [30., 1.], [40., 1.]])
            self.kinetics_model = lambda x: torch.stack([x * 0 + 1] * 4, -1)
            self.initialize_state()

        def action_space(self):
            return {"I": torch.tensor([0., 4., 8., 12.]), "dt": torch.tensor([1., 10., 200.])}

        def reward_batch(self, action_space=None):
            a = action_space or self.action_space()
            reward = -(a["I"][:, None] - 8.) ** 2 + a["dt"][None, :] * 0
            return reward, torch.ones_like(reward) * 0.001

    env = FakeEnvironment()
    args.device = "cpu"
    action = {"I": torch.tensor(8.), "dt": torch.tensor(10.)}
    old_state = state_features(env).copy()
    env.step(action)
    actual = state_features(env)
    after_tau = torch.tensor([[actual[0]]])
    env.initialize_state()
    predicted = next_state_features(env, {"I": action["I"].reshape(1),
                                         "dt": action["dt"].reshape(1)}, after_tau)
    np.testing.assert_allclose(predicted[0, 0].numpy(), actual, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(state_features(env), old_state)
    np.testing.assert_allclose(discounted_returns([1., 2.], .9), [2.8, 2.])
    probe_rewards = np.random.default_rng(2026).normal(size=799).tolist()
    expected_returns = np.asarray([
        np.dot(probe_rewards[k:], args.gamma ** np.linspace(
            0, len(probe_rewards) - k - 1, len(probe_rewards) - k))
        for k in range(len(probe_rewards))])
    np.testing.assert_array_equal(discounted_returns(probe_rewards, args.gamma), expected_returns)
    constant = SimpleNamespace(predict_tensor=lambda x: torch.ones(x.shape[:-1]) * 1234.)
    new = AblationPolicy(constant, args, horizon=1)
    old = policy(device="cpu", max_delta_i=args.max_delta_i,
                 max_ramp_a_per_s=args.max_ramp_a_per_s)
    old.set_gamma(args.gamma)
    old.value.fill_(1234.)
    for anchor in (None, [4., 10.], [8.001, 0.], [12., 200.]):
        expected = old.policy(env, anchor)
        got = new.policy(env, anchor)
        assert all(float(got[key]) == float(expected[key]) for key in ("I", "dt"))
        candidate_shape = (len(new.recorder.last_action_space["I"]),
                           len(new.recorder.last_action_space["dt"]))
        assert torch.equal(new.value_fn(torch.ones(candidate_shape)),
                           torch.ones(candidate_shape) * 1234.)
    current_value = SimpleNamespace(predict_tensor=lambda features: features[..., 3] * 1000.)
    nonterminal = AblationPolicy(current_value, args, horizon=3)
    assert float(nonterminal.policy(env)["I"]) == 12.
    # Bin updates match the original tau table, including retained unvisited bins.
    args.feature_bounds = [[0., args.tau_max], [0., 3.], [10., 40.], [0., 12.],
                           [0., 200.], [0., 12.], [0., 12.], [0., 900.], [0., 12.], [0., 12.]]
    x = np.zeros((6, 10), dtype=np.float32)
    x[:, 0] = [0., .005, .01, .01, .42, -.1]
    y = np.asarray([1., 2., 3., 7., 11., 5.])
    table = make_value("tau", args, 42)
    original = policy(device="cpu", tau_max=args.tau_max, tau_points=args.tau_points)
    for xx, yy in ((x, y), (x[[0, 4]], y[[0, 4]] + 10.)):
        table.fit(xx, yy)
        original.update(xx[:, 0], yy)
        assert torch.equal(table.values[:args.tau_points], original.value)
        np.testing.assert_array_equal(table.predict(x), original.value_fn(torch.tensor(x[:, 0])).numpy())
    np.testing.assert_array_equal(table.predict(x), table.predict(x + np.asarray([0.] + [1000.] * 9)))
    # Exact simulator history is validated; no neural value model is fitted.
    env.initialize_state()
    states = [state_features(env)]
    for _ in range(2):
        env.step(action)
        states.append(state_features(env))
    full = make_value("full", args, 42)
    full.fit(np.asarray(states), np.asarray([1., 2., 3.]))
    assert full.metadata["table_effective_cells"] == math.prod(args.bins_a3)
    assert full.values.numel() == args.a3_table_budget
    assert torch.all(full.counts[math.prod(args.bins_a3):] == 0)
    restored = make_value("full", args, 43)
    restored.unpack(full.pack())
    np.testing.assert_array_equal(full.predict(np.asarray(states)), restored.predict(np.asarray(states)))
    assert all(not value.requires_grad for value in (full.values, full.counts))
    coarse = make_value("tau_coarse", args, 42)
    probe = np.zeros((2, 10), dtype=np.float32)
    probe[:, 0] = [.1, .3]
    np.testing.assert_array_equal(coarse.index_numpy(probe), np.clip(np.floor(probe[:, 0].astype(np.float64) / coarse.metadata["tau_bin_interval"]), 0, coarse.shape[0] - 1))
    invalid = SimpleNamespace(**vars(args))
    invalid.bins_a3 = [4] * 6
    try:
        table_config("full", invalid)
        raise AssertionError("Over-budget grid was accepted")
    except ValueError:
        pass
    print("PASS: original search/anchor/tie behavior and last-action bootstrap; exact successor history; original suffix-dot discounted returns; original tau-bin update/prediction including unvisited retention; bounded multidimensional bin tables; checkpoint roundtrip; budget guard.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(MODEL_DIMS), default=DEFAULT_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--output-dir", type=Path, default=Path("Results/Value_function_ablation_A3_729_original_training"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--model-file", "--checkpoint", dest="model_file", default="Results/Voltage predictor/model.pt")
    parser.add_argument("--v0-file", default="Data/Benchmark/fitted_parameters.json")
    parser.add_argument("--cost-file", "--price-file", dest="cost_file", default="cost_200h.txt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--rollouts-per-epoch", type=int, default=30)
    parser.add_argument("--roll-shift", type=int, default=80)
    parser.add_argument("--gamma", type=float, default=.99)
    parser.add_argument("--lambda-tau", type=float, default=1200.)
    parser.add_argument("--max-delta-i", type=float, default=.4)
    parser.add_argument("--max-ramp-a-per-s", type=float, default=.2)
    parser.add_argument("--tau-max", type=float, default=.4)
    parser.add_argument("--tau-points", type=int, default=81)
    parser.add_argument("--integration-points", type=int, default=90)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional shortened-horizon smoke run; omit for manuscript experiments.")
    parser.add_argument("--table-budget", type=int, default=81, help="Maximum allocated entries for A0/A1/A2 and tau-only diagnostics.")
    parser.add_argument("--a3-table-budget", type=int, default=729, help="Separate maximum allocated entries for A3.")
    parser.add_argument("--bins-a1", nargs=2, type=int, default=[9, 9], metavar=("TAU", "TIME"))
    parser.add_argument("--bins-a2", nargs=3, type=int, default=[9, 3, 3], metavar=("TAU", "TIME", "PRICE"))
    parser.add_argument("--bins-a3", nargs=6, type=int, default=[3]*6, metavar="BINS", help="tau,time,price,current,prior-ramp-duration,prior-ramp-start-current")
    parser.add_argument("--coarse-tau-bins", type=int, default=None, help="Tau-only diagnostic bins; defaults to A3 tau bin count. No default full control run.")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--diagnostics-only", action="store_true", help="Fit diagnostics from an existing common CM bank; does not run the simulator.")
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True,
                        help="Generate PNG/PDF comparison plots and results_summary.txt after the run.")
    parser.add_argument("--plots-only", action="store_true", help="Regenerate reports from saved CSV/JSON files; no simulation or fitting.")
    parser.add_argument("--diagnostic-test-fraction", type=float, default=.2)
    parser.add_argument("--diagnostic-split-seed", type=int, default=2026)
    parser.add_argument("--self-test", action="store_true", help="Only small synthetic checks; no model checkpoint or training trajectories.")
    parser.add_argument("--dry-run", action="store_true", help="Validate paths/settings and print the run matrix, without loading the simulator or writing results.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        self_test(args)
        return
    if args.plots_only:
        from plot_value_ablation import generate_reports
        generate_reports(args.output_dir.resolve())
        return
    for key in ("epochs", "rollouts_per_epoch", "checkpoint_every", "table_budget", "a3_table_budget"):
        if getattr(args, key) < 1:
            raise ValueError(f"{key} must be >= 1")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be >= 1")
    if args.integration_points < 2 or args.tau_points < 2 or args.tau_max <= 0:
        raise ValueError("Invalid integration/grid settings")
    if not 0 <= args.gamma <= 1 or not 0 < args.diagnostic_test_fraction < 1:
        raise ValueError("Invalid gamma or diagnostic test fraction")
    if args.lambda_tau < 0 or args.max_delta_i < 0 or args.max_ramp_a_per_s <= 0:
        raise ValueError("Invalid penalty, search bound, or learning rate")
    if len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate models or seeds are not allowed")
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable; using CPU. Full default experiments can be expensive.")
        args.device = "cpu"
    for key in ("model_file", "v0_file", "cost_file"):
        path = Path(getattr(args, key)).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        setattr(args, key, str(path))
    # Predetermined bin bounds: physics/action limits and the known exogenous
    # price record. No reward targets or diagnostic test outcomes select bins.
    with open(args.cost_file) as stream:
        cost_rows = [[float(v) for v in row[:-1].split("\t")[-2:]] for row in stream.readlines()[1:]]
    prices = np.asarray(cost_rows)
    if len(prices) < 2 or not np.isfinite(prices).all():
        raise ValueError("Need at least two finite price/current rows")
    horizon = len(prices) - 1 if args.max_steps is None else min(args.max_steps, len(prices) - 1)
    low, high = float(prices[:, 0].min()), float(prices[:, 0].max())
    if high == low:
        high = low + 1.
    args.feature_bounds = [[0., args.tau_max], [0., float(horizon)], [low, high], [0., 12.],
                           [0., 200.], [0., 12.], [0., 12.], [0., 900.], [0., 12.], [0., 12.]]
    for name in dict.fromkeys([*args.models, "tau", "tau_coarse"]):
        table_config(name, args)
    args.output_dir = args.output_dir.resolve()
    settings = {key: value for key, value in vars(args).items() if key not in {
        "models", "seeds", "auto_resume", "diagnostics_only", "dry_run", "self_test", "output_dir", "diagnostics", "plots", "plots_only"}}
    settings["feature_schema"] = FEATURE_NAMES
    settings["method_notes"] = METHOD_NOTES
    settings["input_sha256"] = {key: file_hash(getattr(args, key)) for key in ("model_file", "v0_file", "cost_file")}
    settings["source_sha256"] = {"extension": file_hash(__file__),
                                  "simulator": file_hash(Path(__file__).with_name("value_training.py")),
                                  "surrogate_architecture": file_hash(Path(__file__).with_name("train_IV.py"))}
    if args.plots and not args.dry_run and not Path(__file__).with_name("plot_value_ablation.py").is_file():
        raise FileNotFoundError("Upload plot_value_ablation.py beside this script, or use --no-plots.")
    if args.dry_run:
        print(json.dumps({"models": args.models, "seeds": args.seeds,
                          "output_dir": str(args.output_dir), "settings": settings}, indent=2))
        return
    print(f"Training settings: lambda_tau={args.lambda_tau:g} gamma={args.gamma:g} "
          f"epochs={args.epochs} rollouts_per_epoch={args.rollouts_per_epoch} "
          f"steps_per_rollout={horizon} integration_points={args.integration_points} "
          "terminal_scoring=original_last_action_bootstrap "
          "returns=original_suffix_dot", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["shared_settings"] != settings:
            raise ValueError("Output directory has different shared settings; choose a new directory.")
    else:
        write_json(manifest_path, {"shared_settings": settings, "initial_models": args.models,
                                  "initial_seeds": args.seeds, "torch_version": torch.__version__,
                                  "hardware": hardware_info(args.device)})
    if not args.diagnostics_only:
        for seed in args.seeds:
            for name in args.models:
                run_model(name, seed, args, settings)
                summaries = [json.loads(p.read_text()) for p in sorted(args.output_dir.glob("*_seed*/summary.json"))]
                write_csv(args.output_dir / "summary.csv", summaries)
                gc.collect()
                if args.device == "cuda":
                    torch.cuda.empty_cache()
    if args.diagnostics or args.diagnostics_only:
        bank = args.output_dir / "diagnostics" / "fixed_policy_bank.npz"
        if not bank.exists():
            raise FileNotFoundError("No common fixed-policy bank. Run at least one complete bootstrap epoch first.")
        run_diagnostics(bank, args.output_dir / "diagnostics", args, args.models)
    if args.plots:
        from plot_value_ablation import generate_reports
        generate_reports(args.output_dir)
    print(f"Results: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
