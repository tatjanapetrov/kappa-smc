import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import product
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np

from .bltl import (
    BLTLMonitor,
    Formula,
    bind_ap_indices,
    bind_temporal_parameters,
    extract_atomic_propositions,
    extract_temporal_parameters,
    formula_horizon,
    parse_ap_string,
    parse_formula,
)
from .instrumentation import instrument_kappa_model
from .simulation import KappaSimulator, SimulationTrace, process_simulation_results


def hoeffding_sample_size(
    epsilon: float,
    confidence_level: float,
) -> int:
    """Minimum sample size satisfying Hoeffding's two-sided bound."""
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must be between 0 and 1.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    alpha = 1 - confidence_level

    return math.ceil(
        math.log(2 / alpha) / (2 * epsilon**2)
    )

@dataclass(frozen=True)
class SMCConfig:
    runs: int = 100
    progress_every: int = 10
    confidence_level: float = 0.95

    @classmethod
    def from_hoeffding(
        cls,
        epsilon: float,
        confidence_level: float = 0.95,
        progress_every: int = 10,
    ) -> "SMCConfig":
        return cls(
            runs=hoeffding_sample_size(epsilon, confidence_level),
            progress_every=progress_every,
            confidence_level=confidence_level,
        )
    
    def __post_init__(self) -> None:
        if self.runs <= 0:
            raise ValueError("runs must be positive.")

        if self.progress_every <= 0:
            raise ValueError("progress_every must be positive.")

        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must be between 0 and 1.")

@dataclass(frozen=True)
class PreparedProperty:
    """
    Formula and model after all preprocessing has been completed.
    """
    formula: Formula
    atomic_propositions: tuple[str, ...]
    instrumented_model: str

@dataclass(frozen=True)
class PreparedSweep:
    """
    Parametric BLTL property and preprocessed
    configurations for a temporal parameter sweep.
    """
    formula: Formula
    parameter_names: tuple[str, ...]
    parameter_values: tuple[tuple[int, ...], ...]
    configurations: tuple[tuple[int, ...], ...]
    formulas: tuple[Formula, ...]
    atomic_propositions: tuple[str, ...]
    instrumented_model: str
    required_horizon: int

    @property
    def size(self) -> int:
        return len(self.configurations)
    

@dataclass
class TraceResult(SimulationTrace):
    """
    Result of one stochastic simulation and one BLTL evaluation.
    """
    holds: bool


@dataclass(frozen=True)
class SMCResult:
    """
    Result of a fixed-sample statistical model checking experiment.
    """
    successes: int
    runs: int
    elapsed_seconds: float
    confidence_level: float = 0.95

    def __post_init__(self) -> None:
        if self.runs <= 0:
            raise ValueError("runs must be positive.")

        if not 0 <= self.successes <= self.runs:
            raise ValueError("successes must be between 0 and runs.")

        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must be between 0 and 1.")
        
    @property
    def estimated_probability(self) -> float:
        if self.runs == 0:
            return float("nan")

        return self.successes / self.runs

    @property
    def confidence_interval(self) -> tuple[float, float]:
        """
        Return the two-sided Wilson confidence interval.
        """
        p_hat = self.estimated_probability
        n = self.runs

        z = NormalDist().inv_cdf(0.5 + self.confidence_level / 2)
        z_squared = z**2

        denominator = 1.0 + z_squared / n

        centre = (p_hat+ z_squared / (2.0 * n)) / denominator

        half_width = (z/denominator * (p_hat * (1.0 - p_hat) / n + z_squared / (4.0 * n**2)) ** 0.5)

        lower = max(0.0, centre - half_width)
        upper = min(1.0, centre + half_width)

        return lower, upper

    @property
    def confidence_lower(self) -> float:
        return self.confidence_interval[0]

    @property
    def confidence_upper(self) -> float:
        return self.confidence_interval[1]

    def plot(
        self,
        *,
        label: str = "BLTL property",
        title: str = "Statistical model checking result",
    ):
        """
        Plot the estimated probability and its confidence interval.

        Returns
        -------
        fig, ax: Matplotlib figure and axes.
        """
        probability = self.estimated_probability
        lower, upper = self.confidence_interval

        lower_error = probability - lower
        upper_error = upper - probability

        fig, ax = plt.subplots(figsize=(5.5, 4.5))

        ax.errorbar(
            [0],
            [probability],
            yerr=[
                [lower_error],
                [upper_error],
            ],
            fmt="o",
            markersize=7,
            capsize=6,
        )

        ax.set_xticks([0])
        ax.set_xticklabels([label])
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(0.0, 1.0)

        ax.set_ylabel("Estimated satisfaction probability")
        ax.set_title(title)
        ax.grid(axis="y",alpha=0.3)

        confidence_percentage = (100 * self.confidence_level)

        ax.annotate(
            (
                rf"$\hat{{p}}={probability:.3f}$"
                "\n"
                f"{confidence_percentage:.0f}% CI: "
                f"[{lower:.3f}, {upper:.3f}]"
            ),
            xy=(0, probability),
            xytext=(15, 0),
            textcoords="offset points",
            va="center",
        )

        fig.tight_layout()

        return fig, ax


@dataclass(frozen=True)
class SMCSweepResult:
    """
    Result of a statistical model checking experiment
    over a grid of temporal parameter configurations.
    """
    parameter_names: tuple[str, ...]
    parameter_values: tuple[tuple[int, ...], ...]
    configurations: tuple[tuple[int, ...], ...]
    successes: tuple[int, ...]
    runs: int
    elapsed_seconds: float
    confidence_level: float = 0.95

    def __post_init__(self) -> None:
        if self.runs <= 0:
            raise ValueError("runs must be positive.")

        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must be between 0 and 1.")

        if len(self.configurations) != len(self.successes):
            raise ValueError("Each configuration must have a success count.")

        if not self.configurations:
            raise ValueError("The sweep must contain at least one configuration.")

        if any(not 0 <= count <= self.runs for count in self.successes):
            raise ValueError("Success counts must be between 0 and runs.")

        if len(self.parameter_names) != len(self.parameter_values):
            raise ValueError("Each parameter must have an associated domain.")

        if self.configurations != tuple(product(*self.parameter_values)):
            raise ValueError("Configurations do not match the parameter grid.")

    @property
    def size(self) -> int:
        """Number of parameter configurations."""
        return len(self.configurations)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the Cartesian parameter grid."""
        return tuple(len(values) for values in self.parameter_values)

    @property
    def estimated_probabilities(self) -> np.ndarray:
        """Estimated satisfaction probability per configuration."""
        return np.asarray(self.successes, dtype=float) / self.runs

    @property
    def probability_grid(self) -> np.ndarray:
        """Estimated probabilities arranged on the parameter grid."""
        return self.estimated_probabilities.reshape(self.shape)

    def get_result(self, index: int) -> SMCResult:
        """Return the individual SMC result of a configuration."""
        return SMCResult(
            successes=self.successes[index],
            runs=self.runs,
            elapsed_seconds=self.elapsed_seconds,
            confidence_level=self.confidence_level,
        )

    @property
    def confidence_intervals(self) -> np.ndarray:
        """
        Return pointwise Wilson confidence intervals.
        Shape: (number of configurations, 2).
        """
        return np.asarray([self.get_result(i).confidence_interval for i in range(self.size)])

    def get_probability(self, **parameters: int) -> float:
        """Return the estimated probability at a given configuration."""
        if set(parameters) != set(self.parameter_names):
            raise ValueError(f"Expected parameters: {self.parameter_names}.")

        configuration = tuple(parameters[name] for name in self.parameter_names)

        try:
            index = self.configurations.index(configuration)
        except ValueError as error:
            raise ValueError(f"Unknown parameter configuration: {configuration}.") from error

        return self.successes[index] / self.runs

    def plot(self, *, title: str = "Parameter sweep"):
        """
        Plot estimated satisfaction probabilities over the parameter grid.

        One parameter: line plot with Wilson confidence intervals.
        Two parameters: heatmap.

        Returns
        fig, ax: Matplotlib figure and axes.
        """
        n_params = len(self.parameter_names)

        if n_params == 1:
            name = self.parameter_names[0]
            x = np.asarray(self.parameter_values[0])
            y = self.estimated_probabilities

            intervals = self.confidence_intervals
            errors = np.vstack((y - intervals[:, 0], intervals[:, 1] - y))

            fig, ax = plt.subplots(figsize=(7, 4.5))

            ax.errorbar(x, y, yerr=errors, fmt="-o", capsize=3)

            ax.set_xlabel(name)
            ax.set_ylabel("Estimated satisfaction probability")
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)

        elif n_params == 2:
            x_name, y_name = self.parameter_names
            x_values, y_values = self.parameter_values

            # probability_grid axes follow parameter_names order.
            probabilities = self.probability_grid.T

            fig, ax = plt.subplots(figsize=(7, 5))

            im = ax.imshow(
                probabilities,
                origin="lower",
                aspect="auto",
                vmin=0,
                vmax=1,
                cmap="viridis",
            )

            ax.set_xticks(range(len(x_values)), x_values)
            ax.set_yticks(range(len(y_values)), y_values)

            ax.set_xlabel(x_name)
            ax.set_ylabel(y_name)

            fig.colorbar(im, ax=ax, label="Estimated satisfaction probability")

        else:
            raise ValueError("Plotting supports sweeps with one or two parameters.")

        ax.set_title(title)
        fig.tight_layout()

        return fig, ax

    
# Complete Kappa SMC workflow
class KappaSMC:
    """
    Coordinate formula parsing, model instrumentation, simulation and BLTL monitoring.
    """

    def __init__(self,simulator: KappaSimulator) -> None:
        self.simulator = simulator

    @staticmethod
    def _prepare_model(model_path: str, formula: Formula) -> tuple[Formula, tuple[str, ...], str]:
        """
        Prepare a Kappa model for monitoring a BLTL formula.

        Extract the atomic propositions, associate them with
        monitoring matrix columns, and instrument the model.

        This operation is independent of temporal parameter values.

        Returns:
            formula: formula with bound AP indices
            atomic_propositions: ordered atomic proposition names
            instrumented_model: instrumented Kappa model
        """
        ap_names = extract_atomic_propositions(formula)

        if not ap_names:
            raise ValueError("The formula does not contain any atomic propositions.")

        ap_triples = [parse_ap_string(name) for name in ap_names]
        bound_formula = bind_ap_indices(formula, ap_names)

        instrumented_model = instrument_kappa_model(model_path, ap_triples)

        return bound_formula, tuple(ap_names), instrumented_model


    def prepare(self, *, model_path: str, formula_source: str) -> PreparedProperty:
        """
        Prepare a BLTL property for statistical model checking.
        This is performed once before running one or more simulations.
        """
        formula = parse_formula(formula_source)

        parameter_names = extract_temporal_parameters(formula)
        if parameter_names:
            raise ValueError(
                "The formula contains symbolic temporal parameters: "
                f"{parameter_names}. Use prepare_sweep() instead."
            )
        
        required_horizon = formula_horizon(formula)

        if self.simulator.config.max_time < required_horizon:
            raise ValueError(
                "The requested simulation horizon is too short.\n"
                f"Formula horizon: {required_horizon:g}\n"
                f"Simulation max_time: {self.simulator.config.max_time:g}"
            )

        formula, ap_names, instrumented_model = self._prepare_model(model_path, formula)

        return PreparedProperty(
                    formula=formula,
                    atomic_propositions=ap_names,
                    instrumented_model=instrumented_model,
                )

    def prepare_sweep(
        self,
        *,
        model_path: str,
        formula_source: str,
        parameters: Mapping[str, Iterable[int]],
    ) -> PreparedSweep:
        """
        Prepare a parametric BLTL property for a temporal parameter sweep.

        Validate parameter domains, generate all parameter configurations,
        instantiate the corresponding formulas, compute the maximum
        required simulation horizon, and instrument the model once.
        """
        formula = parse_formula(formula_source)

        parameter_names = extract_temporal_parameters(formula)
        if not parameter_names:
            raise ValueError("The formula does not contain any symbolic temporal parameters. Use prepare() instead.")

        parameter_values = _validate_parameter_domains(parameter_names, parameters)

        formula, ap_names, instrumented_model = self._prepare_model(model_path, formula)

        configurations = tuple(product(*parameter_values))
        formulas = tuple(
            bind_temporal_parameters(formula, dict(zip(parameter_names, configuration)))
            for configuration in configurations
        )

        required_horizon = max(formula_horizon(f) for f in formulas)

        return PreparedSweep(
            formula=formula,
            parameter_names=tuple(parameter_names),
            parameter_values=parameter_values,
            configurations=configurations,
            formulas=formulas,
            atomic_propositions=ap_names,
            instrumented_model=instrumented_model,
            required_horizon=required_horizon,
        )


    def simulate_trace(
        self,
        instrumented_model: str,
        atomic_propositions: tuple[str, ...],
        required_horizon: int,
        *,
        max_time: float | None = None,
    ) -> SimulationTrace:
        """
        Generate and preprocess one stochastic trajectory
        without evaluating any BLTL formula.

        required_horizon: minimum temporal coverage required for monitoring
        max_time: optional override of the simulator's configured horizon
        """
        simulation_horizon = (self.simulator.config.max_time if max_time is None else max_time)
        if simulation_horizon < required_horizon:
            raise ValueError(
                "The simulation horizon is too short.\n"
                f"Required horizon: {required_horizon}\n"
                f"Simulation horizon: {simulation_horizon}"
            )
        
        raw_results = self.simulator.simulate(instrumented_model, max_time=max_time)

        legend, series, times, ap_values = process_simulation_results(
            raw_results,
            ap_count=len(atomic_propositions),
            required_horizon=required_horizon,
        )

        return SimulationTrace(
            times=times,
            ap_values=ap_values,
            atomic_propositions=atomic_propositions,
            legend=legend,
            series=series,
        )

    def run_trace(self, prepared: PreparedProperty, *, verbose_monitor: bool = False) -> TraceResult:
        """
        Execute and monitor one stochastic trajectory.
        """
        trace = self.simulate_trace(
            instrumented_model=prepared.instrumented_model,
            atomic_propositions=prepared.atomic_propositions,
            required_horizon=formula_horizon(prepared.formula),
        )

        monitor = BLTLMonitor(trace.times, trace.ap_values, verbose=verbose_monitor)

        holds = monitor.holds(prepared.formula)

        return TraceResult(
            holds=holds,
            times=trace.times,
            ap_values=trace.ap_values,
            atomic_propositions=(prepared.atomic_propositions),
            legend=trace.legend,
            series=trace.series,
        )


    def run_smc(self, prepared: PreparedProperty, config: SMCConfig) -> SMCResult:
        """
        Estimate the satisfaction probability of a concrete BLTL
        formula from independent stochastic simulations.
        """
        successes, elapsed_seconds = self._estimate_properties(
            formulas=(prepared.formula,),
            instrumented_model=prepared.instrumented_model,
            atomic_propositions=prepared.atomic_propositions,
            required_horizon=formula_horizon(prepared.formula),
            config=config,
        )

        return SMCResult(
            successes=int(successes[0]),
            runs=config.runs,
            elapsed_seconds=elapsed_seconds,
            confidence_level=config.confidence_level,
        )

    def run_sweep(self, prepared: PreparedSweep, config: SMCConfig) -> SMCSweepResult:
        """
        Estimate the satisfaction probabilities of all temporal
        parameter configurations using shared stochastic trajectories.

        Each Monte Carlo replicate is simulated once, up to the
        maximum horizon required by the sweep.
        """
        successes, elapsed_seconds = self._estimate_properties(
            formulas=prepared.formulas,
            instrumented_model=prepared.instrumented_model,
            atomic_propositions=prepared.atomic_propositions,
            required_horizon=prepared.required_horizon,
            max_time=prepared.required_horizon,
            config=config,
        )

        return SMCSweepResult(
            parameter_names=prepared.parameter_names,
            parameter_values=prepared.parameter_values,
            configurations=prepared.configurations,
            successes=tuple(int(count) for count in successes),
            runs=config.runs,
            elapsed_seconds=elapsed_seconds,
            confidence_level=config.confidence_level,
        )

    def _estimate_properties(
        self,
        *,
        formulas: tuple[Formula, ...],
        instrumented_model: str,
        atomic_propositions: tuple[str, ...],
        required_horizon: int,
        config: SMCConfig,
        max_time: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """
        Estimate the satisfaction probabilities of multiple BLTL
        formulas using shared independent stochastic trajectories.

        All formulas must be fully instantiated and use the same
        atomic proposition indexing.

        Returns
        successes: number of satisfying trajectories per formula

        elapsed_seconds: total elapsed time of the Monte Carlo experiment.
        """
        if not formulas:
            raise ValueError("At least one formula must be provided.")

        successes = np.zeros(len(formulas), dtype=int)
        start_time = time.perf_counter()

        for run_index in range(1, config.runs + 1):

            trace = self.simulate_trace(
                instrumented_model=instrumented_model,
                atomic_propositions=atomic_propositions,
                required_horizon=required_horizon,
                max_time=max_time,
            )

            monitor = BLTLMonitor(trace.times, trace.ap_values)

            for index, formula in enumerate(formulas):
                successes[index] += int(monitor.holds(formula))

            report_progress = (
                run_index % config.progress_every == 0
                or run_index == config.runs
            )

            if report_progress:
                estimates = successes / run_index

                if len(formulas) == 1:
                    print(f"[{run_index}/{config.runs}] p_hat = {estimates[0]:.4f}")
                else:
                    print(
                        f"[{run_index}/{config.runs}] "
                        f"Properties: {len(formulas)} | "
                        f"p_hat range: "
                        f"[{estimates.min():.4f}, "
                        f"{estimates.max():.4f}]"
                    )

        elapsed_seconds = time.perf_counter() - start_time

        return successes, elapsed_seconds

def _validate_parameter_domains(parameter_names: list[str], parameters: Mapping[str, Iterable[int]]) -> tuple[tuple[int, ...], ...]:
    """
    Validate the domains of the symbolic temporal parameters.
    Each parameter must have a non-empty domain of distinct non-negative integers.

    Returns the validated domains as tuples, following the order of parameter_names.
    """
    expected = set(parameter_names)
    provided = set(parameters)
    missing = expected - provided
    unexpected = provided - expected

    if missing:
        raise ValueError(f"Missing temporal parameters: {sorted(missing)}.")
    if unexpected:
        raise ValueError(f"Unknown temporal parameters: {sorted(unexpected)}.")

    domains: list[tuple[int, ...]] = []

    for name in parameter_names:
        values = tuple(parameters[name])

        if not values:
            raise ValueError(f"Domain of temporal parameter {name!r} is empty.")

        for value in values:
            if type(value) is not int:
                raise TypeError(f"Temporal parameter {name!r} requires integer values, got {value!r}.")
            if value < 0:
                raise ValueError(f"Temporal parameter {name!r} requires non-negative values, got {value}.")

        if len(values) != len(set(values)):
            raise ValueError(
                f"Domain of temporal parameter {name!r} contains duplicate values.")

        domains.append(values)

    return tuple(domains)