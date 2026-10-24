#!/usr/bin/env python3
"""Create figures and readable summaries from saved value-ablation results.

This script only reads existing results; it never loads or updates a value table.
Missing metrics and incomplete runs remain missing, rather than becoming zero.
Use ``python plot_value_ablation.py --output-dir Results/Value_function_ablation_A3_729``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_ORDER = ["tau", "tau_time", "tau_time_price", "full", "tau_coarse", "legacy_table"]
LABELS = {"tau": "A0\ntau table", "tau_time": "A1: tau\n+ time",
          "tau_time_price": "A2\n+ price", "full": "A3\n+ current\n+ history",
          "tau_coarse": "Coarse tau\ndiagnostic",
          "legacy_table": "Original\n(A0 alias)"}
COLORS = dict(zip(MODEL_ORDER, ["#31688e", "#21918c", "#5ec962", "#b99b28", "#9e517c", "#777777"]))
PLOT_STYLE = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
              "axes.titlesize": 11, "figure.dpi": 110, "savefig.dpi": 220,
              "pdf.fonttype": 42, "ps.fonttype": 42}


def number(value):
    """Return a finite number, preserving absent/non-numeric values as missing."""
    if value in (None, ""):
        return None
    try:
        converted = float(value)
    except (ValueError, TypeError):
        return None
    return converted if math.isfinite(converted) else None


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_rows(root, pattern, fallback):
    """Prefer authoritative per-run JSON; use aggregate CSV for exported data."""
    rows = [json.loads(path.read_text()) for path in sorted(root.glob(pattern))]
    return rows if rows else read_csv(root / fallback)


def ordered_models(rows):
    names = {row.get("model") for row in rows if row.get("model")}
    return [name for name in MODEL_ORDER if name in names] + sorted(names - set(MODEL_ORDER))


def model_label(name):
    return LABELS.get(name, name)


def samples(rows, name, key):
    return [value for row in rows if row.get("model") == name
            if (value := number(row.get(key))) is not None]


def save_figure(figure, directory, stem, files):
    figure.savefig(directory / f"{stem}.png", bbox_inches="tight")
    figure.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)
    files.extend([directory / f"{stem}.png", directory / f"{stem}.pdf"])


def comparison_panel(ax, rows, models, key, title, unit, factor=1):
    """Mean and individual seeds, with min--max ranges (not uncertainty bounds)."""
    any_data = False
    for index, name in enumerate(models):
        values = np.asarray(samples(rows, name, key)) * factor
        if not len(values):
            missing_label = ("diagnostic only" if name == "tau_coarse"
                             and not any(row.get("model") == name for row in rows) else "not logged")
            ax.text(index, .5, missing_label, rotation=90, ha="center", va="center",
                    transform=ax.get_xaxis_transform(), color="#666666", fontsize=8)
            continue
        any_data = True
        mean = float(np.mean(values))
        color = COLORS.get(name, "#557799")
        ax.bar(index, mean, color=color, alpha=.65, width=.65)
        if len(values) > 1:
            ax.errorbar(index, mean, yerr=[[max(0., mean - float(values.min()))],
                                         [max(0., float(values.max()) - mean)]],
                        fmt="none", ecolor="#222222", capsize=3, linewidth=1)
        offsets = np.linspace(-.12, .12, len(values)) if len(values) > 1 else [0.]
        ax.scatter(index + np.asarray(offsets), values, s=19, color="#222222", zorder=4)
    ax.set_xticks(range(len(models)),
                  [f"{model_label(name)}\n(n={len(samples(rows, name, key))})"
                   if samples(rows, name, key) else model_label(name) for name in models], fontsize=8)
    ax.set_xlim(-.6, len(models) - .4)
    ax.set_ylabel(unit)
    ax.set_title(title)
    ax.grid(axis="y", alpha=.2)
    if not any_data:
        ax.set_ylim(0, 1)
        ax.set_yticks([])
    return any_data


def panel_grid(rows, directory, stem, metrics, files, caption, columns=3):
    models = ordered_models(rows)
    if not models or not any(samples(rows, name, metric[0])
                             for name in models for metric in metrics):
        return
    row_count = math.ceil(len(metrics) / columns)
    fig, axes = plt.subplots(row_count, columns, figsize=(5 * columns, 3.9 * row_count),
                             squeeze=False)
    for ax, metric in zip(axes.flat, metrics):
        key, title, unit, *factor = metric
        comparison_panel(ax, rows, models, key, title, unit, factor[0] if factor else 1)
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    fig.text(.5, .012, caption, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, 1))
    save_figure(fig, directory, stem, files)


def training_curves(root, directory, files, warnings):
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = set()
    for path in sorted(root.glob("*_seed*/training_metrics.csv")):
        run_name = path.parent.name
        if "_seed" not in run_name:
            continue
        name, seed = run_name.rsplit("_seed", 1)
        points, cumulative = [], 0.
        inferred = False
        for row in read_csv(path):
            elapsed = number(row.get("cumulative_runtime_seconds"))
            if elapsed is None:
                epoch_seconds = number(row.get("epoch_seconds"))
                if epoch_seconds is None:
                    continue
                cumulative += epoch_seconds
                elapsed, inferred = cumulative, True
            else:
                cumulative = elapsed
            value = number(row.get("mean_discounted_return_start"))
            if value is not None:
                points.append((elapsed / 3600., value))
        if not points:
            continue
        if inferred:
            warnings.append(f"{run_name}: curve time reconstructed from recorded epoch durations; checkpoint/I/O time may be excluded.")
        x, y = np.asarray(points).T
        ax.plot(x, y, color=COLORS.get(name, "#557799"), alpha=.65,
                marker="o", markersize=2.5,
                label=model_label(name).replace("\n", " ") if name not in plotted else None)
        plotted.add(name)
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("Cumulative training wall time (hours)")
    ax.set_ylabel("Mean simulated discounted return (reward units)")
    ax.set_title("Policy improvement during training")
    handles, labels = ax.get_legend_handles_labels()
    label_to_handle = dict(zip(labels, handles))
    legend_labels = [model_label(name).replace("\n", " ")
                     for name in MODEL_ORDER if name in plotted]
    legend_labels.extend(label for label in labels if label not in legend_labels)
    ax.legend([label_to_handle[label] for label in legend_labels], legend_labels, fontsize=9)
    ax.grid(alpha=.2)
    fig.text(.5, .012, "One line per seed; mean over training price offsets at each epoch. Curves can include partial runs.",
             ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, .04, 1, 1))
    save_figure(fig, directory, "training_return_vs_wall_time", files)


def diagnostic_tradeoff(rows, directory, files):
    pairs = [(row, number(row.get("fit_seconds")), number(row.get("normalized_rmse")))
             for row in rows]
    pairs = [(row, elapsed, error) for row, elapsed, error in pairs
             if elapsed is not None and error is not None]
    if not pairs:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in ordered_models(rows):
        points = [(elapsed, error) for row, elapsed, error in pairs if row.get("model") == name]
        if points:
            x, y = np.asarray(points).T
            ax.scatter(x, y, color=COLORS.get(name, "#557799"), s=45,
                       label=model_label(name).replace("\n", " "))
    ax.set_xlabel("Diagnostic table fitting wall time (seconds)")
    ax.set_ylabel("Held-out normalized RMSE")
    ax.set_title("Representation accuracy and diagnostic fitting cost")
    # Zero times can occur at timer resolution; do not silently discard them.
    if all(elapsed > 0 for _, elapsed, _ in pairs):
        ax.set_xscale("log")
    ax.legend(fontsize=9)
    ax.grid(alpha=.2)
    fig.text(.5, .012, "Common fixed-policy return targets; each point is one repeat. No fitted value table is ground truth.",
             ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, .04, 1, 1))
    save_figure(fig, directory, "diagnostic_error_vs_fit_time", files)


def table_coverage(training, diagnostics, directory, files):
    """Keep fitted-table occupancy distinct from unseen query fractions."""
    models = ordered_models([*training, *diagnostics])
    panels = [
        (training, "table_coverage_fraction", "Occupied effective table cells", "Fraction of effective cells"),
        (diagnostics, "unseen_bin_fraction", "Held-out queries in unseen bins", "Fraction of test queries"),
        (training, "control_unseen_bin_fraction", "Control queries in unseen bins", "Fraction of control value queries"),
        (training, "table_effective_cells", "Effective Cartesian table cells", "Number of effective cells"),
        (training, "table_occupied_cells", "Occupied table cells", "Number of occupied cells"),
        (training, "value_parameter_count", "Allocated value-cell budget", "Number of allocated cells"),
    ]
    if not models or not any(samples(rows, name, key)
                             for rows, key, _, _ in panels for name in models):
        return
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.8))
    for ax, (rows, key, title, unit) in zip(axes.flat, panels):
        comparison_panel(ax, rows, models, key, title, unit)
        if "fraction" in key and any(samples(rows, name, key) for name in models):
            ax.set_ylim(0, 1.05)
    fig.text(.5, .012,
             "Value-cell capacities differ across the default models; bars and saved configurations specify each allocation.\n"
             "State information, bin resolution and training coverage can all affect results; this is not a strictly equal-capacity comparison.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, 1))
    save_figure(fig, directory, "table_coverage", files)


def table_configuration_metadata(root):
    """Report saved bin/feature metadata rather than assuming an allocation."""
    records = []
    for path in sorted(root.glob("*_seed*/config.json")):
        config = json.loads(path.read_text())
        metadata = {key: value for key, value in config.items()
                    if key in {"model", "seed", "representation", "value_parameter_count"}
                    or any(token in key.lower() for token in ("bin", "table", "cell", "feature", "capacity"))}
        records.append({"run": path.parent.name, **metadata})
    for path in sorted((root / "diagnostics").glob("*_seed*_table_config.json")):
        records.append({"run": path.stem.replace("_table_config", ""),
                        "scope": "separate common-target diagnostic", **json.loads(path.read_text())})
    return records


def write_plot_data(path, groups):
    rows = []
    for category, records in groups.items():
        for record in records:
            for key, value in record.items():
                converted = number(value)
                if key != "seed" and converted is not None:
                    rows.append({"category": category, "model": record.get("model", ""),
                                 "label": model_label(record.get("model", "")).replace("\n", " "),
                                 "seed": record.get("seed", ""), "metric": key, "value": converted})
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["category", "model", "label", "seed", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)


def summary_text(root, training, diagnostics, files, warnings):
    lines = ["VALUE-FUNCTION ABLATION RESULTS", f"Results directory: {root}", "",
             "A0 = original tau table (default 81 bins); A1 adds decision index; A2 adds electricity price.",
             "A3 adds current and history; its exact bin coordinates and allocation are read from saved run metadata below.",
             "The default design allocates 81 value cells to each of A0, A1 and A2, and 729 cells to A3 (3 bins on each of 6 coordinates).",
             "These capacities are unequal; compare saved allocated/effective cell counts and storage bytes rather than assuming equal capacity.",
             "The effective Cartesian bin count depends on the allocation; any unused allocated cells do not add resolution.",
             "legacy_table is an optional alias of the original 1D A0 table, NOT ground truth or an independent fifth method.",
             "The optional tau_coarse diagnostic matches A3's tau-bin count (default 3) to help separate loss of tau resolution from adding state coordinates.",
             "Table coverage is occupied effective cells / effective Cartesian cells; unseen fractions count queries into unoccupied bins.", "",
             "ERROR DEFINITION",
             "Diagnostic target = sum of discounted simulated future rewards under the common fixed CM policy.",
             "Each separate diagnostic table is fitted on the same training targets and tested on the same held-out offsets.",
             "Residual = predicted return - target return; RMSE = sqrt(mean(residual^2)); MAE = mean(abs(residual)).",
             "Normalized RMSE = RMSE / standard deviation of the common training return targets.",
             "These are representation errors for that fixed policy, not errors relative to an optimal policy or measured experiments.",
             "Circular offsets reuse one observed price record; this is not validation on unseen market records.",
             "The saved optimized tables are not scored against each other's policy-dependent return targets.", "",
             "PLOTTING AND COMPUTE NOTES",
             "Bars show means, dots show available seeds, and whiskers show the observed seed min--max range (not confidence intervals).",
             "n counts available saved runs, not independent experiments; deterministic table fits can repeat across seeds.",
             "These table estimators are deterministic; seed repeats primarily measure timing variation, not statistical uncertainty in learned values.",
             "Training compute and diagnostic fitting compute are reported separately.",
             "Action-selection time is a subset of rollout time; do not add both when calculating total time.",
             "RSS is sampled peak process resident memory, not an isolated value-table footprint; CUDA allocation/reservation refer to the whole process.",
             "Training wall time excludes model setup, diagnostics, plotting and the final save; setup time is reported separately where logged.",
             "CPU seconds measure process CPU usage, not GPU kernel time. Missing CUDA metrics on CPU runs are unavailable, not zero.",
             "Absolute time and memory depend on hardware and background load; compare runs using the same device and rollout/training budgets.",
             "Missing fields are not converted to zero; incomplete runs appear only where logged data exist.", ""]
    if (root / "diagnostics" / "split.json").is_file():
        split = json.loads((root / "diagnostics" / "split.json").read_text())
        lines.extend(["DIAGNOSTIC SPLIT", json.dumps(split, indent=2), ""])
    if (root / "manifest.json").is_file():
        manifest = json.loads((root / "manifest.json").read_text())
        lines.extend(["HARDWARE AT RUN START", json.dumps(manifest.get("hardware", {}), indent=2), ""])
    metadata = table_configuration_metadata(root)
    if metadata:
        lines.extend(["SAVED TABLE CONFIGURATIONS", json.dumps(metadata, indent=2), ""])
    for row in training:
        if row.get("compute_sessions"):
            lines.extend([f"COMPUTE SESSIONS: {row['model']} seed {row['seed']}",
                          json.dumps(row["compute_sessions"], indent=2), ""])
    for row in diagnostics:
        if row.get("hardware"):
            lines.extend([f"DIAGNOSTIC HARDWARE: {row['model']} seed {row['seed']}",
                          json.dumps(row["hardware"], indent=2), ""])
    categories = [
        ("COMMON HELD-OUT REPRESENTATION ERRORS", diagnostics,
         ["rmse", "mae", "normalized_rmse", "bias", "fit_seconds", "prediction_seconds",
          "fit_cpu_seconds", "prediction_cpu_seconds", "peak_process_rss_mb",
          "peak_cuda_allocated_mb", "peak_cuda_reserved_mb", "unseen_bin_fraction",
          "table_effective_cells", "table_occupied_cells", "table_coverage_fraction",
          "table_value_storage_bytes", "table_auxiliary_storage_bytes"]),
        ("FINAL OPTIMIZED SCHEDULE AND TRAINING COST", training,
         ["discounted_return_optimized", "terminal_tau_with_hold",
          "degradation_component_at_3acm2_mv_with_hold", "hydrogen_kg_with_hold",
          "energy_kwh_with_hold", "sec_kwh_per_kg_with_hold", "net_revenue_usd_with_hold",
          "runtime_seconds", "setup_seconds", "fit_seconds_total", "rollout_seconds_total",
          "action_selection_seconds_total", "training_cpu_seconds_total",
          "value_parameter_count", "candidate_evaluations", "peak_process_rss_mb",
          "peak_cuda_allocated_mb", "peak_cuda_reserved_mb", "table_effective_cells",
          "table_occupied_cells", "table_coverage_fraction", "table_unseen_fraction",
          "table_value_storage_bytes", "table_auxiliary_storage_bytes", "control_value_queries",
          "control_unseen_bin_fraction", "training_tau_min", "training_tau_max",
          "equal_resolution_dense_cells", "equal_resolution_dense_value_bytes"]),
    ]
    for title, rows, metrics in categories:
        lines.append(title)
        if not rows:
            lines.extend(["No completed results available.", ""])
            continue
        for name in ordered_models(rows):
            lines.append(model_label(name).replace("\n", " "))
            for key in metrics:
                values = samples(rows, name, key)
                if values:
                    lines.append(f"  {key}: mean={np.mean(values):.8g}; min={min(values):.8g}; max={max(values):.8g}; n={len(values)}")
                else:
                    lines.append(f"  {key}: not logged")
        lines.append("")
    lines.extend(["INTERPRETATION", "A lower held-out error indicates a better approximation to the common fixed-policy return targets.",
                  "A higher final optimized return indicates better simulated performance for the prescribed price sequence.",
                  "The reported degradation voltage component is simulated f_theta(3 A/cm2)*tau, not a measured cell-voltage increment.",
                  "Final hydrogen, energy, economics and degradation include the extra final hold; optimized return excludes it.",
                  "The error and final policy performance measure different things; compare both before judging whether more state variables help.", ""])
    lines.extend(["CAPACITY AND BIN-RESOLUTION INTERPRETATION",
                  "A3 uses a larger value-cell budget than A0--A2 in the default design; this is not a strictly equal-capacity ablation.",
                  "Even with its larger total table, A3 has fewer bins along tau than A0; inspect the saved per-axis allocations.",
                  "Performance reflects that quantization and training-data coverage as well as the state information supplied.",
                  "Differences cannot be attributed solely to state dimension because capacity and per-axis resolution also change.",
                  "Poorer results for a multidimensional table do not establish that the extra state information is intrinsically unhelpful.",
                  "Value-storage bytes count the allocated values; auxiliary storage and process/GPU memory are separately reported.", ""])
    lines.extend(["FUTURE WORK",
                  "Neural value approximation could be investigated to represent additional state information without a dense Cartesian table.",
                  "It is not implemented or validated in this study, and improvement is not assumed.", ""])
    if warnings:
        lines.extend(["INCOMPLETE/OLDER LOG NOTES", *sorted(set(warnings)), ""])
    lines.extend(["FIGURES", *[str(path.relative_to(root)) for path in files]])
    return "\n".join(lines) + "\n"


def generate_reports(output_dir):
    """Generate all available plots and summaries; safe for partially completed runs."""
    root = Path(output_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Results directory does not exist: {root}")
    directory = root / "plots"
    directory.mkdir(exist_ok=True)
    training = read_rows(root, "*_seed*/summary.json", "summary.csv")
    diagnostics = read_rows(root / "diagnostics", "*_seed*_metrics.json", "summary.csv")
    files, warnings = [], []
    with plt.rc_context(PLOT_STYLE):
        panel_grid(diagnostics, directory, "held_out_value_errors", [
            ("rmse", "Held-out return RMSE", "Reward units"),
            ("mae", "Held-out return MAE", "Reward units"),
            ("normalized_rmse", "Normalized RMSE", "RMSE / training return standard deviation")], files,
            "Common fixed-policy targets for binned tables. Dots = seeds; bars = mean; whiskers = observed seed range.")
        panel_grid(training, directory, "final_schedule_outcomes", [
            ("discounted_return_optimized", "Optimized simulated return", "Discounted reward units"),
            ("degradation_component_at_3acm2_mv_with_hold", "Final simulated degradation component", "mV at 3 A/cm²"),
            ("hydrogen_kg_with_hold", "Hydrogen production", "kg"),
            ("net_revenue_usd_with_hold", "Net revenue", "USD")], files,
            "Return excludes the final hold; other outcomes include it. Dots = seeds; bars = mean; whiskers = observed seed range.", columns=2)
        panel_grid(training, directory, "training_compute", [
            ("runtime_seconds", "Total training wall time", "hours", 1 / 3600),
            ("fit_seconds_total", "Value-table fitting wall time", "hours", 1 / 3600),
            ("action_selection_seconds_total", "Action-selection wall time", "hours", 1 / 3600),
            ("candidate_evaluations", "Candidates evaluated", "Candidate count"),
            ("peak_process_rss_mb", "Sampled peak process RSS", "MiB"),
            ("peak_cuda_allocated_mb", "Peak CUDA allocation", "MiB")], files,
            "Compare the same hardware and rollout budget. RSS is sampled process memory; action selection is included in total time.")
        panel_grid(diagnostics, directory, "diagnostic_compute", [
            ("fit_seconds", "Diagnostic fitting wall time", "seconds"),
            ("prediction_seconds", "Diagnostic held-out prediction time", "seconds")], files,
            "Separate common-target diagnostic tables; these times exclude policy-improvement training.", columns=2)
        training_curves(root, directory, files, warnings)
        diagnostic_tradeoff(diagnostics, directory, files)
        table_coverage(training, diagnostics, directory, files)
    for path in sorted(root.glob("*_seed*/training_metrics.csv")):
        if not (path.parent / "summary.json").is_file():
            warnings.append(f"{path.parent.name}: partial training log; no completed final summary.")
    write_plot_data(directory / "plot_data.csv", {"training_summary": training, "held_out_diagnostic": diagnostics})
    (root / "results_summary.txt").write_text(summary_text(root, training, diagnostics, files, warnings))
    report = {"completed_training_runs": len(training), "completed_diagnostic_fits": len(diagnostics),
              "table_configurations": table_configuration_metadata(root),
              "figure_files": [str(path) for path in files],
              "plot_data_csv": str(directory / "plot_data.csv"),
              "results_summary_txt": str(root / "results_summary.txt"), "warnings": sorted(set(warnings))}
    (directory / "report_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("Results/Value_function_ablation_A3_729_original_training"))
    args = parser.parse_args(argv)
    report = generate_reports(args.output_dir)
    print(f"Generated {len(report['figure_files']) // 2} figures (PNG and PDF).")
    print(f"Readable summary: {report['results_summary_txt']}")
    print(f"Plot data: {report['plot_data_csv']}")


if __name__ == "__main__":
    main()
