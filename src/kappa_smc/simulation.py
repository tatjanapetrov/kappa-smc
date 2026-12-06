from dataclasses import dataclass, replace

import kappy as kp
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class SimulationConfig:
    max_time: float = 100.0
    plot_period: float = 1.0

    @property
    def pause_condition(self) -> str:
        return f"[T] > {self.max_time}"

@dataclass
class SimulationTrace:
    """
    Processed stochastic simulation trace, independent
    of the BLTL formula evaluated on it.
    """
    times: np.ndarray
    ap_values: np.ndarray
    atomic_propositions: tuple[str, ...]
    legend: tuple[str, ...]
    series: np.ndarray

    def print_results_table(self, max_rows: int | None = None) -> None:
        """Print a simulation table in chronological order."""
        header = " | ".join(f"{column:>12}" for column in self.legend)
        print(header)
        print("-" * len(header))

        rows = self.series if max_rows is None else self.series[:max_rows]
        for row in rows:
            print(" | ".join(f"{value:12.3f}" for value in row))

        if (max_rows is not None and len(self.series) > max_rows):
            print(f"... {len(self.series) - max_rows} additional rows")

        
    def plot(
        self,
        variables: list[str] | None = None,
        *,
        title: str = "Kappa simulation trace",
        ylabel: str = "Value",
        step: bool = False,
    ):
        """
        Plot selected variables or observables over simulation time.

        Parameters
        variables: names of columns in `legend`. If omitted, all columns except `[T]` are plotted
        title: plot title
        ylabel: label of the vertical axis
        step: use a step plot instead of a line plot, useful for Boolean observables

        Returns
        fig, ax: Matplotlib figure and axes.
        """
        legend = list(self.legend)

        if "[T]" not in legend:
            raise ValueError("The trajectory does not contain the '[T]' column.")
        if variables is None:
            variables = [name for name in legend if name != "[T]"]

        missing = [variable for variable in variables if variable not in legend]
        if missing:
            raise ValueError(f"Variables not found: {missing}\n Available columns: {legend}")

        time_index = legend.index("[T]")
        times = self.series[:, time_index]

        fig, ax = plt.subplots()

        for variable in variables:
            variable_index = legend.index(variable)
            values = self.series[:, variable_index]
            if step:
                ax.step(times,values,where="post",label=variable)
            else:
                ax.plot(times,values,label=variable)

        ax.set_xlabel("Simulation time")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        plt.show()

        return fig, ax


class KappaSimulator:
    """
    Thin wrapper around kappy for executing one Kappa simulation.
    """

    def __init__(self, kappa_bin_path: str, config: SimulationConfig) -> None:
        self.kappa_bin_path = kappa_bin_path
        self.config = config

    def simulate(self, model: str, max_time: float | None = None) -> dict:
        """
        Execute one stochastic simulation and return the KaSim plot.
        If max_time is provided, it overrides the simulation horizon
        specified in the simulator configuration for this run.
        """
        if max_time is None:
            max_time = self.config.max_time

        config = self.config if max_time is None else replace(self.config, max_time=max_time)

        if not np.isfinite(config.max_time) or config.max_time < 0:
            raise ValueError("Simulation max_time must be finite and non-negative.")
        
        client = kp.KappaStd(kappa_bin_path=self.kappa_bin_path)

        try:
            client.add_model_string(model)
            client.project_parse()

            parameters = kp.SimulationParameter(
                pause_condition=config.pause_condition,
                plot_period=self.config.plot_period,
            )

            client.simulation_start(parameters)
            client.wait_for_simulation_stop()

            results = client.simulation_plot()

        finally:
            client.shutdown()

        return results


def process_simulation_results(results: dict, ap_count: int, required_horizon: float | None = None) -> tuple[tuple[str, ...],np.ndarray,np.ndarray,np.ndarray]:
    """
    Sort a KaSim trajectory by time and extract the values needed for monitoring.

    If KaSim stops before the required formula horizon because the model has reached a terminal 
    state, extend the trajectory by repeating its final state at the required final time.

    Returns:
        legend: names of all simulation columns;

        series: complete simulation table, ordered by time;

        times: values of the [T] column;

        ap_values: boolean matrix containing p_0, ..., p_n.
    """

    legend = tuple(results["legend"])
    series = np.asarray(results["series"],dtype=float)

    if series.ndim != 2 or len(series) == 0:
        raise ValueError(
            "The simulation returned an empty or invalid trajectory."
        )

    time_index = legend.index("[T]")
    
    ap_indices = []

    for index in range(ap_count):
        observable_name = f"p_{index}"

        try:
            ap_indices.append(legend.index(observable_name))
        except ValueError as error:
            raise ValueError(
                f"Observable {observable_name!r} is missing.\n"
                f"Available columns: {list(legend)}"
            ) from error

    # Sort the complete table using the actual location of [T].
    order = np.argsort(series[:, time_index],kind="stable")
    series = series[order]

    # KaSim may stop early when no rule is enabled anymore.
    # In that case, the final state persists indefinitely.
    if required_horizon is not None:
        initial_time = series[0, time_index]
        required_final_time = initial_time + required_horizon
        actual_final_time = series[-1, time_index]

        if actual_final_time < required_final_time:
            final_row = series[-1].copy()
            final_row[time_index] = required_final_time

            series = np.vstack([series, final_row])

    times = series[:, time_index]
    ap_values = series[:, ap_indices] != 0

    return legend, series, times, ap_values
