"""Integration tests for temporal sweeps, without launching KaSim.

Place in tests/test_smc_sweep.py and run:
    python -m pytest -q tests/test_smc_sweep.py
"""
from unittest.mock import Mock, patch

import numpy as np
import pytest

from kappa_smc import estimation
from kappa_smc.bltl import AP, F_leq, G_leq, formula_horizon
from kappa_smc.estimation import KappaSMC, SMCConfig, SMCSweepResult
from kappa_smc.simulation import KappaSimulator, SimulationConfig


@pytest.fixture
def model_path(tmp_path):
    path = tmp_path / "model.ka"
    path.write_text("%agent: A()\n%init: 1 A()\n%obs: 'P' |A()|\n", encoding="utf-8")
    return str(path)


@pytest.fixture
def simulator():
    # Deliberately shorter than some sweep horizons, to test the override.
    fake = Mock(spec=KappaSimulator)
    fake.config = SimulationConfig(max_time=2, plot_period=1)
    return fake


@pytest.fixture
def smc(simulator):
    return KappaSMC(simulator)


def raw_trace(values):
    """KaSim-shaped plot with reversed rows and a non-first time column."""
    return {
        "legend": ["P", "[T]", "p_0"],
        "series": [[int(v), t, int(v)] for t, v in reversed(list(enumerate(values)))],
    }


def prepare_one(smc, model_path, values=(0, 1, 2, 3)):
    return smc.prepare_sweep(
        model_path=model_path,
        formula_source='F_leq("h", AP("P>0"))',
        parameters={"h": values},
    )


def test_prepare_grid_and_instrument_once(smc, simulator, model_path):
    with patch.object(estimation, "instrument_kappa_model",
                      wraps=estimation.instrument_kappa_model) as instrument:
        prepared = smc.prepare_sweep(
            model_path=model_path,
            formula_source='F_leq("t", G_leq("h", AP("P>0")))',
            parameters={"h": [3, 1], "t": [2, 0]},
        )
    assert prepared.parameter_names == ("t", "h")
    assert prepared.parameter_values == ((2, 0), (3, 1))
    assert prepared.configurations == ((2, 3), (2, 1), (0, 3), (0, 1))
    assert prepared.size == 4
    assert prepared.required_horizon == 5
    assert prepared.atomic_propositions == ("P>0",)
    assert prepared.formulas == tuple(
        F_leq(t, G_leq(h, AP("P>0", idx=0)))
        for t, h in prepared.configurations
    )
    assert [formula_horizon(f) for f in prepared.formulas] == [5, 3, 3, 1]
    instrument.assert_called_once()
    simulator.simulate.assert_not_called()


@pytest.mark.parametrize("parameters, error", [
    ({}, ValueError),
    ({"t": [1]}, ValueError),
    ({"h": [1], "t": [2]}, ValueError),
    ({"h": []}, ValueError),
    ({"h": [1, 1]}, ValueError),
    ({"h": [-1]}, ValueError),
    ({"h": [1.0]}, TypeError),
    ({"h": [True]}, TypeError),
    ({"h": ["1"]}, TypeError),
    ({"h": 1}, TypeError),
])
def test_invalid_domains(smc, simulator, model_path, parameters, error):
    with patch.object(estimation, "instrument_kappa_model") as instrument:
        with pytest.raises(error):
            smc.prepare_sweep(model_path=model_path,
                              formula_source='F_leq("h", AP("P>0"))',
                              parameters=parameters)
        instrument.assert_not_called()
    simulator.simulate.assert_not_called()


def test_generator_domain(smc, model_path):
    prepared = prepare_one(smc, model_path, (i for i in [3, 0, 2]))
    assert prepared.parameter_values == ((3, 0, 2),)
    assert prepared.configurations == ((3,), (0,), (2,))
    assert prepared.required_horizon == 3


def test_prepare_rejects_symbolic_formula(smc, model_path):
    with pytest.raises(ValueError):
        smc.prepare(model_path=model_path, formula_source='F_leq("h", AP("P>0"))')


def test_prepare_sweep_rejects_concrete_formula(smc, model_path):
    with pytest.raises(ValueError):
        smc.prepare_sweep(model_path=model_path, formula_source='F_leq(1, AP("P>0"))', parameters={})


def test_standard_prepare_rejects_insufficient_horizon(smc, model_path):
    with pytest.raises(ValueError):
        smc.prepare(model_path=model_path, formula_source='F_leq(3, AP("P>0"))')


def test_repeated_parameter_and_shared_ap(smc, model_path):
    prepared = smc.prepare_sweep(
        model_path=model_path,
        formula_source='F_leq("h", G_leq("h", AP("P>0")))',
        parameters={"h": [1, 3]},
    )
    assert prepared.configurations == ((1,), (3,))
    assert prepared.required_horizon == 6
    assert prepared.atomic_propositions == ("P>0",)


def test_run_sweep_counts_calls_horizon_and_cache(smc, simulator, model_path):
    prepared = prepare_one(smc, model_path)
    simulator.simulate.side_effect = [
        raw_trace([0, 1, 1, 1]),
        raw_trace([0, 0, 0, 1]),
        raw_trace([0, 0, 0, 0]),
    ]
    config = SMCConfig(runs=3, progress_every=2, confidence_level=0.99)
    with patch.object(estimation, "BLTLMonitor", wraps=estimation.BLTLMonitor) as monitor:
        result = smc.run_sweep(prepared, config)
    assert simulator.simulate.call_count == config.runs
    assert monitor.call_count == config.runs  # one monitor per trace, not per formula
    for call in simulator.simulate.call_args_list:
        assert call.args == (prepared.instrumented_model,)
        assert call.kwargs["max_time"] == 3
    assert simulator.config.max_time == 2  # no permanent override
    assert result.successes == (0, 1, 1, 2)
    np.testing.assert_allclose(result.estimated_probabilities, [0, 1/3, 1/3, 2/3])
    assert result.runs == 3
    assert result.confidence_level == 0.99
    assert result.elapsed_seconds >= 0
    assert result.shape == (4,)
    assert result.size == 4
    assert result.get_probability(h=3) == pytest.approx(2/3)


def test_nested_two_parameter_sweep(smc, simulator, model_path):
    prepared = smc.prepare_sweep(
        model_path=model_path,
        formula_source='F_leq("t", G_leq("h", AP("P>0")))',
        parameters={"t": [0, 2, 3], "h": [0, 2, 3]},
    )
    simulator.simulate.side_effect = [
        raw_trace([0, 0, 1, 1, 1, 0, 0]),
        raw_trace([1, 1, 1, 1, 1, 1, 1]),
    ]
    result = smc.run_sweep(prepared, SMCConfig(runs=2))
    expected = np.array([[1, 1, 1], [2, 2, 1], [2, 2, 1]])
    assert result.shape == (3, 3)
    np.testing.assert_array_equal(result.successes, expected.ravel())
    np.testing.assert_allclose(result.probability_grid, expected / 2)
    assert result.get_probability(t=2, h=3) == 0.5
    assert result.get_probability(h=2, t=3) == 1.0
    assert simulator.simulate.call_count == 2
    assert all(c.kwargs["max_time"] == 6 for c in simulator.simulate.call_args_list)


def test_single_configuration_equivalent_to_standard(smc, simulator, model_path):
    concrete = smc.prepare(model_path=model_path, formula_source='F_leq(2, AP("P>0"))')
    sweep = prepare_one(smc, model_path, [2])
    traces = [raw_trace([0, 1, 0]), raw_trace([0, 0, 0]), raw_trace([0, 0, 1])]
    config = SMCConfig(runs=3)
    simulator.simulate.side_effect = traces
    standard = smc.run_smc(concrete, config)
    assert simulator.simulate.call_count == 3
    simulator.simulate.reset_mock()
    simulator.simulate.side_effect = traces
    result = smc.run_sweep(sweep, config)
    assert simulator.simulate.call_count == 3
    assert standard.successes == result.successes[0] == 2
    assert standard.estimated_probability == result.estimated_probabilities[0]
    np.testing.assert_allclose(standard.confidence_interval, result.confidence_intervals[0])


def test_run_trace_preserves_public_attributes(smc, simulator, model_path):
    prepared = smc.prepare(model_path=model_path, formula_source='F_leq(2, AP("P>0"))')
    simulator.simulate.return_value = raw_trace([0, 1, 0])
    result = smc.run_trace(prepared)
    assert result.holds is True
    assert result.atomic_propositions == ("P>0",)
    np.testing.assert_array_equal(result.times, [0, 1, 2])
    np.testing.assert_array_equal(result.ap_values, [[False], [True], [False]])
    assert callable(result.plot)
    assert callable(result.print_results_table)
    simulator.simulate.assert_called_once()


def test_simulate_trace_rejects_insufficient_requested_horizon(smc, simulator):
    with pytest.raises(ValueError):
        smc.simulate_trace("model", ("P>0",), required_horizon=3, max_time=2)
    simulator.simulate.assert_not_called()


def make_result(**overrides):
    args = dict(parameter_names=("h",), parameter_values=((0, 2),),
                configurations=((0,), (2,)), successes=(0, 4), runs=4,
                elapsed_seconds=1.0, confidence_level=0.95)
    args.update(overrides)
    return SMCSweepResult(**args)


def test_result_access_and_pointwise_intervals():
    result = make_result()
    intervals = result.confidence_intervals
    assert intervals.shape == (2, 2)
    assert np.all((0 <= intervals) & (intervals <= 1))
    np.testing.assert_allclose(intervals[0, 0], 0, atol=1e-12)
    np.testing.assert_allclose(intervals[1, 1], 1, atol=1e-12)
    assert intervals[0, 1] > 0
    assert intervals[1, 0] < 1
    assert result.get_result(1).successes == 4
    for query in ({}, {"h": 1}, {"t": 2}, {"h": 2, "t": 1}):
        with pytest.raises(ValueError):
            result.get_probability(**query)


@pytest.mark.parametrize("overrides", [
    {"runs": 0}, {"confidence_level": 1}, {"confidence_level": 0},
    {"successes": (0,)}, {"successes": (-1, 4)}, {"successes": (0, 5)},
    {"configurations": ((2,), (0,))}, {"parameter_names": ("t", "h")},
    {"configurations": (), "successes": ()},
])
def test_invalid_result(overrides):
    with pytest.raises(ValueError):
        make_result(**overrides)


@pytest.mark.parametrize("override, expected", [(None, 2), (5, 5), (0, 0)])
def test_kappa_simulator_horizon_override(override, expected):
    simulator = KappaSimulator("unused", SimulationConfig(max_time=2, plot_period=0.5))
    with patch("kappa_smc.simulation.kp.KappaStd") as client_class, \
         patch("kappa_smc.simulation.kp.SimulationParameter") as parameter_class:
        client = client_class.return_value
        client.simulation_plot.return_value = raw_trace([1, 1])
        result = simulator.simulate("model", max_time=override)
        assert result == client.simulation_plot.return_value
        kwargs = parameter_class.call_args.kwargs
        condition = kwargs["pause_condition"]
        # Accept equivalent integer/float formatting of the threshold.
        assert condition.startswith("[T] > ")
        assert float(condition.split(">", 1)[1]) == expected
        assert kwargs["plot_period"] == 0.5
        client.simulation_start.assert_called_once_with(parameter_class.return_value)
        client.shutdown.assert_called_once()
    assert simulator.config.max_time == 2


@pytest.mark.parametrize("invalid", [-1, float("nan"), float("inf")])
def test_kappa_simulator_rejects_invalid_horizon(invalid):
    simulator = KappaSimulator("unused", SimulationConfig())
    with patch("kappa_smc.simulation.kp.KappaStd") as client:
        with pytest.raises(ValueError):
            simulator.simulate("model", max_time=invalid)
        client.assert_not_called()
