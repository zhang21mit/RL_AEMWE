#!/usr/bin/env python3
"""Reproduce corrected Figure 4B/D with the frozen 5000-epoch configuration.

Run from a repository checkout. --dry-run prints both complete configurations
without importing PyTorch, creating output files, or starting training.
"""

import argparse
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import sys
import time
from datetime import datetime, timezone


# Explicit values include inactive scheduler options, so upstream default changes
# cannot silently alter the recorded reference configuration.
FROZEN_SETTINGS = {'hidden_size': 64,
 'num_hidden_layers': 2,
 'corr_hidden_size': 64,
 'corr_num_hidden_layers': 3,
 'lr': 0.01,
 'lr_kinetics': 0.01,
 'lr_corr': 0.01,
 'weight_decay': 1e-05,
 'smoothness_lambda': 0.001,
 'dropout_p': 0.0,
 'epochs': 5000,
 'traj_batch_size': 6,
 'optimizer_name': 'adamw',
 'momentum': 0.9,
 'scheduler_name': 'cosine',
 'lr_step_size': 2000,
 'lr_gamma': 0.1,
 'plateau_factor': 0.5,
 'plateau_patience': 500,
 'plateau_threshold': 0.001,
 'plateau_cooldown': 1,
 'plateau_min_lr': 1e-05,
 'cosine_t_max': 5000,
 'cosine_eta_min': 0.0,
 'cosine_warm_up': 50,
 'cosine_print_every': 50,
 'cosine_restart_t0': None,
 'cosine_restart_t_mult': 1,
 'init_method': 'xavier_tanh',
 'grad_clip_norm': 2.0,
 'freeze_corr_epochs': 0,
 'corr_ramp_epochs': 0,
 'freeze_kinetics_in_stage2': False,
 'residual_gating': True,
 'split_embed': False,
 'corr_zero_last_layer': True,
 'vcorr_l2_lambda': 0.0,
 'low_current_weight': 1.0,
 'low_current_exp': False,
 'gate_temperature': 0.0001,
 'gate_shared_layers': 1,
 'gate_exp_hidden_size': 16,
 'gate_exp_num_layers': 1,
 'learnable_gate_temp': False,
 'gate_temp_anneal': False,
 'gate_temp_start': 0.01,
 'gate_aux_loss_weight': 0.5,
 'gate_inference_only': True,
 'loss_type': 'mse',
 'early_stopping_patience': 5000,
 'early_stopping_min_delta': 1e-06,
 'seed': 42,
 'checkpoint_every': 100,
 'resume_from': '',
 'fixed_test_name': 'CM_01',
 'disable_vcorr': True,
 'processed_segments_dir': 'Data/Processed_segments',
 'test_downsample_factor': 1,
 'test_downsample_mode': 'start',
 'test_downsample_keep_last': True,
 'trajectory_names': ['I1',
                      'I2',
                      'I3',
                      'S1',
                      'S2',
                      'S3',
                      'C1',
                      'C2',
                      'C3',
                      'C4',
                      'C5',
                      'R1',
                      'R2',
                      'R3',
                      'CM_01']}
REFERENCE_SOURCE_SHA256 = {'train_IV.py': '3546fd673cb0217843b75b9a9f59a0ec2b2e0570a7c437a1d2feb0af26b9d66e',
 'train_IV_CV.py': '3501692edf08eb220234d973e3ad500cf6b7022b9dc26cc5e4c80cf57612bacd'}
PANELS = (
    ("4B", "No_transient_voltage", True),
    ("4D", "No_transient_No_low_current", False),
)


def repository_root():
    for candidate in Path(__file__).resolve().parents:
        if all((candidate / name).is_file() for name in ("train_IV.py", "train_IV_CV.py")):
            return candidate
    raise RuntimeError("Place this script under scripts/ in the repository checkout.")


def run_settings(device, output_dir, resume=False):
    return {
        panel: dict(
            FROZEN_SETTINGS, device=device, output_dir=str(output_dir),
            run_name=name, low_current_gate=gate, auto_resume=resume,
        )
        for panel, name, gate in PANELS
    }


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def input_files(root):
    baseline = root / "Data/Benchmark/fitted_parameters.json"
    if not baseline.is_file():
        raise FileNotFoundError(baseline)
    paths = [baseline]
    for name in FROZEN_SETTINGS["trajectory_names"]:
        segments = sorted((root / FROZEN_SETTINGS["processed_segments_dir"] / name).glob("segment_*.csv"))
        if not segments:
            raise FileNotFoundError("No processed segments for " + name)
        paths.extend(segments)
    return paths


def synchronize(torch, device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--output-dir", type=Path, default=Path("Results/reproduction/figure4_bd"))
    parser.add_argument("--resume", action="store_true", help="Resume compatible checkpoints in the same output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print settings without training or writing files.")
    args = parser.parse_args()
    root = repository_root()
    output_dir = args.output_dir.expanduser()
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir = output_dir.resolve()
    settings = run_settings(args.device, output_dir, args.resume)
    inputs = input_files(root)
    source_hashes = {name: sha256(root / name) for name in REFERENCE_SOURCE_SHA256}
    if args.dry_run:
        print(json.dumps({
            "settings": settings,
            "input_file_count": len(inputs),
            "source_sha256": source_hashes,
            "reference_source_matches": source_hashes == REFERENCE_SOURCE_SHA256,
            "cpu_threads": 4,
        }, indent=2))
        return

    manifest_path = output_dir / "reproduction_manifest.json"
    if args.resume:
        if not manifest_path.is_file():
            raise RuntimeError("--resume requires a manifest from this runner in --output-dir.")
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Output directory is not empty. Choose a new path or use --resume.")

    os.environ.setdefault("MPLBACKEND", "Agg")
    os.chdir(root)
    sys.path.insert(0, str(root))
    import numpy as np
    import torch
    import train_IV_CV as cv

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; select a supported --device.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; select a supported --device.")
    torch.set_num_threads(4)
    for panel_settings in settings.values():
        inspect.signature(cv.run_leave_one_out_cv).bind(**panel_settings)

    # Keep resume validation independent of the user's filesystem location.
    scientific_settings = {
        panel: {key: value for key, value in config.items() if key not in {"output_dir", "auto_resume"}}
        for panel, config in settings.items()
    }
    provenance = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "settings": scientific_settings,
        "source_sha256": source_hashes,
        "runner_sha256": sha256(Path(__file__)),
        "reference_source_sha256": REFERENCE_SOURCE_SHA256,
        "input_sha256": {path.relative_to(root).as_posix(): sha256(path) for path in inputs},
        "runtime": {
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__,
            "device": args.device, "cpu_threads": torch.get_num_threads(),
        },
        "metric_note": "Train MSE is the ungated main-branch MSE averaged over trajectory mini-batches. The optimized objective also contains smoothness regularization and, for 4B, the low-current auxiliary loss weighted by 0.5. Test MSE evaluates the complete prediction on CM_01.",
    }
    if args.resume:
        original = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("settings", "source_sha256", "runner_sha256", "input_sha256", "runtime"):
            if original.get(key) != provenance[key]:
                raise RuntimeError("Resume provenance differs: " + key)
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(manifest_path, provenance)

    records = []
    for panel, name, _ in PANELS:
        marker = output_dir / (panel + "_completed.json")
        if args.resume and marker.is_file():
            records.append(json.loads(marker.read_text(encoding="utf-8")))
            print("Keeping completed " + panel + " run.", flush=True)
            continue
        print("Starting " + panel + " (5000 epochs, " + args.device + ").", flush=True)
        started = time.perf_counter()
        result = cv.run_leave_one_out_cv(**settings[panel])
        synchronize(torch, args.device)
        record = {
            "panel": panel, "run_name": name,
            "elapsed_seconds_this_invocation": time.perf_counter() - started,
            "final_train_mse": float(result["avg_train_mse"][-1]),
            "final_test_mse": float(result["avg_test_mse"][-1]),
            "best_test_mse": float(result["best_avg_test_mse"]),
            "best_epoch": int(result["best_avg_epoch"]),
            "loss_log": Path(result["log_path"]).relative_to(output_dir).as_posix(),
        }
        write_json(marker, record)
        records.append(record)
        del result
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()
        elif args.device == "cuda":
            torch.cuda.empty_cache()
    write_json(output_dir / "completed.json", {"finished_utc": datetime.now(timezone.utc).isoformat(), "runs": records})
    print("Both Figure 4B/D runs completed.", flush=True)


if __name__ == "__main__":
    main()
