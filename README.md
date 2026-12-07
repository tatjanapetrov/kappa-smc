# Statistical Model Checking for rule-based models in the Kappa language

This repository contains a research prototype for statistical model checking of stochastic models written in the [Kappa](https://kappalanguage.org/) language. The method is described in details here: https://doi.org/10.1007/978-3-032-30870-2_5

Given a Kappa model and a bounded linear temporal logic (BLTL) property, the framework:

1. parses the BLTL formula and extracts its atomic propositions;
2. instruments the Kappa model with conditional observables that directly evaluate the truth values of atomic propositions, including at the initial state;
3. generates stochastic trajectories using KaSim through Kappy;
4. monitors the BLTL property over each trajectory;
5. estimates its satisfaction probability from independent simulation runs;
6. reports a Wilson confidence interval for the estimated probability.

The framework also supports temporal parameter sweeps over parametric BLTL properties, estimating satisfaction probabilities for multiple temporal bound configurations using shared stochastic trajectories.

The repository includes examples from systems biology and collective decision-making.

## Repository structure

```text
kappa-smc/
├── pyproject.toml
├── README.md
├── src/
│   └── kappa_smc/
│       ├── __init__.py
│       ├── bltl.py                 # BLTL formula representation, parsing, and offline monitoring
│       ├── instrumentation.py      # automatic instrumentation of Kappa models
│       ├── simulation.py           # execution of KaSim simulations and processing of trajectory data
│       └── estimation.py           # statistical model checking and result structures
├── models/                         # Kappa model definitions
├── experiments/                    # scripts for running and reproducing experiments
│   ├── reproduce_polymerization.py
│   └── reproduce_consensus.py
├── results/                        # generated experimental results and plots
│   └── polymerisation/
├── tests/                          # automated unit tests
└── notebooks/
    └── demonstration.ipynb         # executable demonstration of the complete workflow
```

## Requirements

The implementation requires:

- Python 3.10 or later;
- NumPy;
- Matplotlib;
- Kappy;
- a local Kappa installation containing the KaSim executables.

Kappa must be installed separately. The demonstration notebook requires the path to the local Kappa executable directory.

## Installation

Clone the repository and enter its root directory:

```bash
git clone https://github.com/tatjanapetrov/kappa-smc
cd kappa-smc
```

Creating a dedicated virtual environment is recommended.

### Windows

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

### Linux and macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The editable installation makes the `kappa_smc` package available while keeping the source files directly editable.

Verify the installation with:

```bash
python -c "import kappa_smc; print(kappa_smc.__file__)"
```

### Kappy on Windows

Kappy may not be installable directly from PyPI on native Windows. On Windows, a working Kappy installation must already be available in the selected Python environment.

Verify it with:

```powershell
python -c "import kappy; print(kappy.__file__)"
```

The notebook kernel and the terminal used for installation must use the same Python environment.

## Supported BLTL syntax

The current parser supports the following constructors:

```text
AP("variable>threshold")
Not(phi)
And(phi, psi)
Or(phi, psi)
F_leq(bound, phi)
G_leq(bound, phi)
U_leq(bound, phi, psi)
```

Examples:

```python
'F_leq(50, AP("I<2"))'
```

```python
(
    "And("
    'G_leq(50, AP("I<80")),'
    'F_leq(50, AP("I<2"))'
    ")"
)
```

Temporal bounds can be non-negative integers or symbolic parameter names written as quoted strings (e.g., `"t"` or `"h"`). For example:

```python
'F_leq("t", G_leq("h", AP("I<2")))'
```

Atomic propositions currently consist of:

- the name of a Kappa algebraic variable;
- a strict comparison operator, `<` or `>`;
- an integer threshold.

## Temporal parameter sweeps

The framework supports parametric BLTL properties, where temporal bounds can be specified as symbolic parameters. For example:

```python
'F_leq("t", G_leq("h", AP("X>50")))'
```

Given a domain of distinct non-negative integers for each parameter, the framework evaluates the property over the Cartesian product of the specified domains.

All parameter configurations are evaluated on the same set of stochastic trajectories, simulated up to the maximum horizon required by the instantiated formulas. This avoids running a separate set of simulations for each configuration.

```python
prepared = smc.prepare_sweep(
    model_path=model_path,
    formula_source='F_leq("t", G_leq("h", AP("X>50")))',
    parameters={
        "t": range(10, 41, 10),
        "h": range(5, 21, 5),
    },
)

result = smc.run_sweep(prepared, config)
```

The resulting `SMCSweepResult` provides the estimated probabilities (`estimated_probabilities`), their arrangement on the Cartesian grid (`probability_grid`), and pointwise Wilson confidence intervals (`confidence_intervals`). Individual probabilities can also be accessed by parameter assignment, e.g., `result.get_probability(t=20, h=10)`.

Sweeps over an arbitrary number of temporal parameters are supported. Built-in visualization is available for:

- **one parameter:** line plot with confidence intervals.
- **two parameters:** heatmap of satisfaction probabilities.

```python
fig, ax = result.plot()
```

Sweeps with more than two parameters are supported by the estimation procedure, but not by the plotting method. Since configurations share trajectories, their estimates may be correlated; the Wilson intervals are pointwise rather than simultaneous confidence intervals for the entire grid.

For complete executable examples, see the [demonstration notebook](notebooks/demonstration.ipynb).

## Reproducing the polymerization case study

The repository includes a script to reproduce Figure 4a of the reference paper, evaluating bounded reachability and safety properties for polymer chains of increasing length.

From the repository root, run:

```bash
python -m experiments.reproduce_polymerization --kappa-bin /path/to/kappa/bin --runs 1000
```

The experiment uses a simulation horizon of 10 time units and a default sampling period of 0.01. It estimates satisfaction probabilities for five chain-length thresholds and generates a CSV file and plots in `results/polymerisation/`.

The plotted error bars correspond to a fixed tolerance of ±0.05, truncated to the interval [0, 1], following the convention reported in the paper.

## Reproducing the consensus case study

The repository includes a script to reproduce Figure 4c of the reference paper.

From the repository root, run:

```bash
python -m experiments.reproduce_consensus --kappa-bin /path/to/kappa/bin
```

By default, the script evaluates nine property configurations for zealot counts from 0 to 40 per opinion, using a sampling period of 0.01. Results are written to `results/consensus/` as a CSV file and PNG/PDF plots.

Progress is stored in `checkpoint.json`. Rerunning the same command restores cumulative success counts, skips completed zealot configurations, and continues unfinished configurations. Checkpoints are saved every 100 completed simulations, after each zealot configuration, and on a handled keyboard interruption.

For a short smoke test:

```bash
python -m experiments.reproduce_consensus --kappa-bin /path/to/kappa/bin --runs 10 --zealots 0,20,40 --out results/consensus_smoke
```

Use a separate output directory for smoke tests to keep their checkpoints separate from the main experiment.

## Running tests

From the repository root, install the development dependencies and run the tests:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests/
```

The tests cover BLTL monitoring, Kappa instrumentation, and simulation result processing. They do not run KaSim. Kappy must still be importable in the selected environment.

## Cite us

> Salazar, A., Feret, J., & Petrov, T. (2027). Statistical Model Checking for Rule-Based Models in the Kappa Language. In P. T. Monteiro (Ed.), Computational Methods in Systems Biology: CMSB 2026 (Lecture Notes in Computer Science, Vol. 16678, pp. 73–103). Springer, Cham. https://doi.org/10.1007/978-3-032-30870-2_5

```bibtex
@inproceedings{SalazarFeretPetrov2027,
  author    = {Salazar, Albin and Feret, J{\'e}r{\^o}me and Petrov, Tatjana},
  editor    = {Monteiro, Pedro T.},
  title     = {Statistical Model Checking for Rule-Based Models in the Kappa Language},
  booktitle = {Computational Methods in Systems Biology},
  series    = {Lecture Notes in Computer Science},
  volume    = {16678},
  pages     = {73--103},
  year      = {2027},
  publisher = {Springer Nature Switzerland},
  address   = {Cham},
  doi       = {10.1007/978-3-032-30870-2_5},
  isbn      = {978-3-032-30870-2}
}
```

## Licence

See the `LICENSE` file for the terms under which this software is distributed.