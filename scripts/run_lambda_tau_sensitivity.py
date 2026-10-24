#!/usr/bin/env python3
"""Run the missing lambda_tau value-function sensitivity trainings sequentially.

The archived lambda_tau=1200 and 2400 runs are intentionally not repeated by
default.  Every new case calls ``value_training.py`` with identical settings
apart from ``--lambda-tau`` and writes the usual training artifacts into its
own result directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
VALUE_TRAINING = REPO_ROOT / "value_training.py"
DEFAULT_LAMBDAS = (600.0, 900.0, 1500.0, 1800.0, 2100.0)
EXISTING_REFERENCE_RUNS = {
    "1200": "Results/Value function/value_train_run01",
    "2400": "Results/Value function/value_train_run02",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the missing lambda_tau sensitivity trainings."
    )
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=list(DEFAULT_LAMBDAS),
        help="lambda_tau values to train (default: 600 900 1500 1800 2100).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Results") / "Lambda tau sensitivity",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gamma", type=float, default=0.99)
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
        default=str(Path("Data") / "Benchmark" / "fitted_parameters.json"),
    )
    parser.add_argument(
        "--model-file",
        default=str(Path("Results") / "Voltage predictor" / "model.pt"),
    )
    parser.add_argument("--cost-file", default="cost_200h.txt")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument(
        "--skip-completed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip a case when its final value-function JSON already exists.",
    )
    parser.add_argument(
        "--auto-resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume a partial case from its standard checkpoint when available.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue to later lambda values if one training subprocess fails.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the manifest and print commands without starting training.",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def compact_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def directory_tag(value: float) -> str:
    if float(value).is_integer():
        return f"{int(value):04d}"
    return f"{value:g}".replace("-", "m").replace(".", "p")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    os.replace(temporary, path)


def action_csv_from_trace(trace_path: Path, action_path: Path) -> None:
    if not trace_path.exists():
        return
    with trace_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    with action_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("timestep", "I", "dt"))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "timestep": row["timestep"],
                    "I": row["action_I"],
                    "dt": row["action_dt"],
                }
            )


def summarize_final_trace(trace_path: Path, lambda_tau: float) -> dict | None:
    if not trace_path.exists():
        return None
    with trace_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows:
        return None
    return {
        "lambda_tau": lambda_tau,
        "steps": len(rows),
        "total_h2_kg": sum(float(row["H2_produced_kg"]) for row in rows),
        "total_tau_increment": sum(float(row["tau_increment"]) for row in rows),
        "total_degradation_penalty": sum(float(row["tau_penalty"]) for row in rows),
        "final_cumulative_reward": float(rows[-1]["cumulative_reward"]),
        "final_step_voltage_v": float(rows[-1]["voltage_end"]),
    }


def build_command(args: argparse.Namespace, lambda_tau: float, run_dir: Path) -> tuple[list[str], str]:
    lambda_text = compact_number(lambda_tau)
    run_name = f"Traj14_Gate_Penalty{lambda_text}"
    command = [
        sys.executable,
        str(VALUE_TRAINING),
        "--run-name",
        run_name,
        "--output-dir",
        str(run_dir),
        "--lambda-tau",
        lambda_text,
        "--device",
        args.device,
        "--gamma",
        str(args.gamma),
        "--epochs",
        str(args.epochs),
        "--rollouts-per-epoch",
        str(args.rollouts_per_epoch),
        "--roll-shift",
        str(args.roll_shift),
        "--max-delta-i",
        str(args.max_delta_i),
        "--max-ramp-a-per-s",
        str(args.max_ramp_a_per_s),
        "--tau-max",
        str(args.tau_max),
        "--tau-points",
        str(args.tau_points),
        "--integration-points",
        str(args.integration_points),
        "--v0-file",
        args.v0_file,
        "--model-file",
        args.model_file,
        "--cost-file",
        args.cost_file,
        "--checkpoint-every",
        str(args.checkpoint_every),
    ]
    if args.auto_resume:
        command.append("--auto-resume")
    return command, run_name


def main() -> int:
    args = parse_args()
    if not VALUE_TRAINING.exists():
        raise FileNotFoundError(VALUE_TRAINING)
    if any(value < 0 for value in args.lambdas):
        raise ValueError("All lambda_tau values must be non-negative")
    if len(set(args.lambdas)) != len(args.lambdas):
        raise ValueError("Duplicate lambda_tau values were supplied")

    lambdas = sorted(args.lambdas)
    output_root = args.output_dir
    if not output_root.is_absolute():
        output_root = REPO_ROOT / output_root
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "lambda_tau_sweep_manifest.json"

    manifest = {
        "created_utc": utc_now(),
        "updated_utc": utc_now(),
        "repository_root": str(REPO_ROOT),
        "value_training_script": str(VALUE_TRAINING),
        "new_lambda_tau_values": lambdas,
        "existing_reference_runs": EXISTING_REFERENCE_RUNS,
        "shared_settings": {
            "device": args.device,
            "gamma": args.gamma,
            "epochs": args.epochs,
            "rollouts_per_epoch": args.rollouts_per_epoch,
            "roll_shift": args.roll_shift,
            "max_delta_i": args.max_delta_i,
            "max_ramp_a_per_s": args.max_ramp_a_per_s,
            "tau_max": args.tau_max,
            "tau_points": args.tau_points,
            "integration_points": args.integration_points,
            "v0_file": args.v0_file,
            "model_file": args.model_file,
            "cost_file": args.cost_file,
        },
        "runs": [],
    }
    write_json(manifest_path, manifest)

    exit_code = 0
    for lambda_tau in lambdas:
        run_dir = output_root / f"lambda_tau_{directory_tag(lambda_tau)}"
        command, run_name = build_command(args, lambda_tau, run_dir)
        final_value = run_dir / f"value_function_{run_name}_gamma{args.gamma:.4f}.json"
        run_record = {
            "lambda_tau": lambda_tau,
            "run_name": run_name,
            "output_dir": str(run_dir),
            "command": command,
            "started_utc": utc_now(),
        }
        manifest["runs"].append(run_record)

        if args.skip_completed and final_value.exists():
            run_record["status"] = "skipped_complete"
            return_code = 0
        elif args.dry_run:
            run_record["status"] = "planned"
            return_code = 0
            print(shlex.join(command))
        else:
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n=== lambda_tau={compact_number(lambda_tau)} ===", flush=True)
            print(shlex.join(command), flush=True)
            completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
            return_code = int(completed.returncode)
            run_record["status"] = "complete" if return_code == 0 else "failed"

        run_record["return_code"] = return_code
        run_record["finished_utc"] = utc_now()

        if return_code == 0 and not args.dry_run:
            first_trace = run_dir / f"{run_name}_first_rollout_first_epoch_trace.txt"
            final_trace = run_dir / f"{run_name}_first_rollout_last_epoch_trace.txt"
            action_csv_from_trace(first_trace, run_dir / "Action_epoch0.csv")
            action_csv_from_trace(final_trace, run_dir / f"Action_epoch{args.epochs}.csv")
            summary = summarize_final_trace(final_trace, lambda_tau)
            if summary is not None:
                summary_path = run_dir / "run_summary.json"
                write_json(summary_path, summary)
                run_record["summary_file"] = str(summary_path)

        manifest["updated_utc"] = utc_now()
        write_json(manifest_path, manifest)

        if return_code != 0:
            exit_code = return_code
            if not args.continue_on_error:
                break

    print(f"\nSweep manifest: {manifest_path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
