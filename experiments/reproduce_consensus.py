#!/usr/bin/env python3
"""Reproduce paper Figure 4c using the KappaSMC implementation.

Run from the repository root:

    python -m experiments.reproduce_consensus --kappa-bin /path/to/kappa/bin

For a small smoke test:

    python -m experiments.reproduce_consensus --kappa-bin /path/to/kappa/bin \
        --runs 10 --zealots 0,10,20,30,40 --plot-period 0.1

Requires kappy, KaSim, numpy and matplotlib.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from kappa_smc.bltl import AP, BLTLMonitor, F_leq, G_leq, Or
from kappa_smc.estimation import hoeffding_sample_size
from kappa_smc.simulation import (
    KappaSimulator,
    SimulationConfig,
    process_simulation_results,
)

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Experiment:
    label: str
    m: float = 0.50
    d: int = 10
    t: int = 35
    h: int = 40


BASELINE = Experiment("Baseline experiment")
EXPERIMENTS = [
    BASELINE,
    replace(BASELINE, label="m=35", m=0.35),
    replace(BASELINE, label="m=65", m=0.65),
    replace(BASELINE, label="t=20", t=20),
    replace(BASELINE, label="t=50", t=50),
    replace(BASELINE, label="h=25", h=25),
    replace(BASELINE, label="h=55", h=55),
    replace(BASELINE, label="d=1", d=1),
    replace(BASELINE, label="d=20", d=20),
]


def parameterize_model(source: str, zealots: int) -> str:
    """Override Kappa variables without modifying the underlying rules."""
    if not 0 <= zealots <= 50:
        raise ValueError("Zealots per opinion must be between 0 and 50.")
    
    replacements = {
        "'ZX'": zealots,
        "'ZY'": zealots,
    }

    lines = source.splitlines()
    for name, value in replacements.items():
        prefix = f"%var: {name} "
        indices = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        if len(indices) != 1:
            raise ValueError(f"Expected one declaration of {name}, got {len(indices)}")
        lines[indices[0]] = f"{prefix}{value}"
    return "\n".join(lines) + "\n"

def formula_source(experiment: Experiment) -> str:
    return Or(F_leq(experiment.t, G_leq(experiment.h, AP("con_x", idx=0))),
        F_leq(experiment.t, G_leq(experiment.h, AP("con_y", idx=1))))

def save_checkpoint(path: Path, state: dict) -> None:
    """Write atomically, so interruption cannot corrupt the previous checkpoint."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)

def run_experiment(source: str, kappa_bin: str, zealots: int, runs: int, plot_period: float, checkpoint: dict, checkpoint_path: Path, checkpoint_every: int = 100) -> list[int]:
    # Restore saved progress, or initialize it if no checkpoint entry exists
    current = checkpoint["configurations"].setdefault(str(zealots), {"completed": 0, "successes": [0] * len(EXPERIMENTS)})
    completed = current["completed"]
    successes = list(current["successes"])
    if completed > runs:
        raise ValueError(f"Checkpoint has {completed} runs for z={zealots}, but --runs={runs}.")
    if completed == runs:
        tqdm.write(f"z={zealots}: already completed ({completed}/{runs}), skipping.")
        return successes

    model = parameterize_model(source, zealots)
    # Simulate long enough to evaluate every (t, h) combination
    max_horizon = max(experiment.t + experiment.h for experiment in EXPERIMENTS)
    
    simulator = KappaSimulator(
        kappa_bin_path=kappa_bin,
        config=SimulationConfig(max_time=max_horizon, plot_period=plot_period),
    )
    formulas = [formula_source(experiment) for experiment in EXPERIMENTS]
    
    for _ in tqdm(range(completed,runs), initial=completed, total=runs, desc=f"z={zealots}", ncols=100):
        raw = simulator.simulate(model)
        legend, series, times, _ = process_simulation_results(raw, ap_count=0, required_horizon=max_horizon)
        x = series[:, legend.index("X")]
        y = series[:, legend.index("Y")]
        population = 100  # Fixed by the model's initial conditions
        
        for i, (experiment, formula) in enumerate(zip(EXPERIMENTS, formulas)):
            # Evaluate the state predicates directly from X and Y
            conditions = np.column_stack((
                (x / population > experiment.m) & (x - y > experiment.d),
                (y / population > experiment.m) & (y - x > experiment.d),
            ))
            monitor = BLTLMonitor(times, conditions)
            successes[i] += int(monitor.holds(formula))

        # Save partial counts so interrupted sweeps can be resumed
        current["completed"] += 1
        if current["completed"] % checkpoint_every == 0:
            save_checkpoint(checkpoint_path, checkpoint)

    save_checkpoint(checkpoint_path, checkpoint)
    return successes

def reproduce(model_path: Path, kappa_bin: str, runs: int, zealot_counts: list[int], plot_period: float, out: Path) -> None:
    source = model_path.read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    records = []

    # Load a compatible checkpoint, or create one for a new sweep
    checkpoint_path = out / "checkpoint.json"
    signature = {
        "model_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "plot_period": plot_period,
        "experiments": [vars(e) for e in EXPERIMENTS],
    }
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("signature") != signature:
            raise ValueError(
                "Existing checkpoint is incompatible with the model, plot period, "
                "or experiments. Use a different --out directory to start fresh."
            )
        print(f"Resuming from {checkpoint_path}", flush=True)
    else:
        checkpoint = {"signature": signature, "configurations": {}}
        save_checkpoint(checkpoint_path, checkpoint)

    try:
        for z in tqdm(zealot_counts, desc="Zealot configurations", ncols=80):
            counts = run_experiment(source, kappa_bin, z, runs, plot_period, checkpoint, checkpoint_path)
            
            # Convert cumulative checkpoint counts into final probability estimates
            for experiment, successes in zip(EXPERIMENTS, counts):
                p = successes / runs
                records.append((experiment.label, experiment.m, experiment.d,
                                experiment.t, experiment.h, z, 2*z, successes, runs, p))
                tqdm.write(f"{experiment.label:20s} z={z:2d} "
                           f"successes={successes:4d}/{runs} p={p:.3f}")
    except KeyboardInterrupt:
        save_checkpoint(checkpoint_path, checkpoint)
        print("\nInterrupted: checkpoint saved. Rerun the same command to resume.", flush=True)
        raise SystemExit(130)

    with (out / "figure4c_consensus.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "m", "d", "t", "h", "zealots_per_opinion",
                         "total_zealots", "successes", "runs", "probability"])
        writer.writerows(records)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    styles = [
        ("black", "-"), ("blue", "--"), ("blue", "-"),
        ("red", "--"), ("red", "-"), ("green", "--"),
        ("green", "-"), ("purple", "--"), ("purple", "-"),
    ]
    for experiment, (color, linestyle) in zip(EXPERIMENTS, styles):
        subset = [row for row in records if row[0] == experiment.label]
        xs = [row[5] for row in subset]
        ys = [row[-1] for row in subset]
        ax.plot(xs, ys, color=color, linestyle=linestyle, linewidth=1.4,
                label=experiment.label)

    ax.set_xlim(min(zealot_counts), max(zealot_counts))
    ax.set_ylim(-0.025, 1.025)
    ax.set_xlabel(r"$(Z_x+Z_y)/2$ (zealots per opinion)")
    ax.set_ylabel("Probability to reach a consensus")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(out / f"figure4c_consensus.{extension}", dpi=220)
    plt.close(fig)
    print(f"Results saved to {out.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "consensus.ka")
    parser.add_argument("--kappa-bin", required=True, help="Directory containing KaSim binaries")
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--zealots", default="0:40", help="Inclusive range 0:40 or CSV, e.g. 0,10,20")
    parser.add_argument("--plot-period", type=float, default=0.01)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "consensus")
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--confidence-level", type=float, default=0.99)
    args = parser.parse_args()
    if args.epsilon is not None:
        args.runs = hoeffding_sample_size(args.epsilon, args.confidence_level)
    if args.runs <= 0 or args.plot_period <= 0:
        parser.error("--runs and --plot-period must be positive")
    if ":" in args.zealots:
        start, end = (int(v) for v in args.zealots.split(":"))
        zealots = list(range(start, end + 1))
    else:
        zealots = [int(v) for v in args.zealots.split(",")]
    if not zealots or any(z < 0 or z > 50 for z in zealots):
        parser.error("--zealots must contain values between 0 and 50")
    reproduce(args.model, args.kappa_bin, args.runs, zealots, args.plot_period, args.out)


if __name__ == "__main__":
    main()
