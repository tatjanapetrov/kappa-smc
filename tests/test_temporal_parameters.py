"""Tests for symbolic BLTL temporal bounds and shared-trace monitoring.

Place in tests/test_temporal_parameters.py. No KaSim required.
"""

from itertools import product

import numpy as np
import pytest

from kappa_smc.bltl import (
    AP, And, BLTLMonitor, F_leq, G_leq, Not, Or, TemporalParameter,
    U_leq, bind_ap_indices, bind_temporal_parameters,
    extract_atomic_propositions, extract_temporal_parameters,
    formula_horizon, parse_formula,
)


P = AP("P>0")
Q = AP("Q>0")
H = TemporalParameter("h")
T = TemporalParameter("t")


@pytest.mark.parametrize("source, expected", [
    ('F_leq("h", AP("P>0"))', F_leq(H, P)),
    ('G_leq("h", AP("P>0"))', G_leq(H, P)),
    ('U_leq("h", AP("P>0"), AP("Q>0"))', U_leq(H, P, Q)),
    ('F_leq(0, AP("P>0"))', F_leq(0, P)),
    ('G_leq(5, F_leq("t_max", AP("P>0")))',
     G_leq(5, F_leq(TemporalParameter("t_max"), P))),
])
def test_parse_temporal_bounds(source, expected):
    assert parse_formula(source) == expected


@pytest.mark.parametrize("bound", [
    '"50"', '""', '" "', '"h+1"', '"2h"', 'h', '2.5', '2.0',
    'True', 'False', 'None', '-1',
])
@pytest.mark.parametrize("source", [
    'F_leq({}, AP("P>0"))',
    'G_leq({}, AP("P>0"))',
    'U_leq({}, AP("P>0"), AP("Q>0"))',
])
def test_parser_rejects_invalid_temporal_bounds(bound, source):
    with pytest.raises((TypeError, ValueError)):
        parse_formula(source.format(bound))


def test_extract_unique_names_in_preorder():
    phi = And(F_leq(T, G_leq(H, P)),
              Or(Not(Q), U_leq(H, Q, F_leq(T, P))))
    assert extract_atomic_propositions(phi) == ["P>0", "Q>0"]
    assert extract_temporal_parameters(phi) == ["t", "h"]


def test_extract_without_parameters():
    phi = Not(And(F_leq(2, P), G_leq(0, P)))
    assert extract_atomic_propositions(phi) == ["P>0"]
    assert extract_temporal_parameters(phi) == []


def test_binding_preserves_structure_and_original_formula():
    phi = And(F_leq(T, G_leq(H, P)),
              Or(Not(Q), U_leq(H, Q, F_leq(4, P))))
    original = And(F_leq(T, G_leq(H, P)),
                   Or(Not(Q), U_leq(H, Q, F_leq(4, P))))
    p = AP("P>0", idx=1)
    q = AP("Q>0", idx=0)
    ap_bound = bind_ap_indices(phi, ["Q>0", "P>0"])
    expected_ap_bound = And(F_leq(T, G_leq(H, p)),
                            Or(Not(q), U_leq(H, q, F_leq(4, p))))
    assert ap_bound == expected_ap_bound
    first = bind_temporal_parameters(ap_bound, {"t": 3, "h": 2})
    second = bind_temporal_parameters(ap_bound, {"t": 0, "h": 5})
    assert first == And(F_leq(3, G_leq(2, p)),
                        Or(Not(q), U_leq(2, q, F_leq(4, p))))
    assert second == And(F_leq(0, G_leq(5, p)),
                         Or(Not(q), U_leq(5, q, F_leq(4, p))))
    assert phi == original
    assert ap_bound == expected_ap_bound
    assert extract_temporal_parameters(first) == []
    assert extract_atomic_propositions(first) == ["P>0", "Q>0"]


def test_binding_order_is_independent():
    phi = U_leq(H, Not(P), F_leq(T, Q))
    names = ["P>0", "Q>0"]
    values = {"h": 2, "t": 3}
    assert bind_temporal_parameters(bind_ap_indices(phi, names), values) == (
        bind_ap_indices(bind_temporal_parameters(phi, values), names)
    )


def test_bind_missing_ap():
    with pytest.raises(ValueError, match="Q>0"):
        bind_ap_indices(And(P, F_leq(H, Q)), ["P>0"])


def test_bind_missing_temporal_parameter():
    with pytest.raises(ValueError, match="h"):
        bind_temporal_parameters(F_leq(T, G_leq(H, P)), {"t": 2})


@pytest.mark.parametrize("value, error", [
    (-1, ValueError), (2.5, TypeError), (2.0, TypeError),
    (True, TypeError), (False, TypeError), ("2", TypeError),
    (None, TypeError), (float("nan"), TypeError),
    (float("inf"), TypeError),
])
def test_invalid_parameter_values(value, error):
    with pytest.raises(error):
        bind_temporal_parameters(F_leq(H, P), {"h": value})


@pytest.mark.parametrize("phi, expected", [
    (P, 0), (Not(P), 0), (F_leq(0, P), 0),
    (F_leq(3, G_leq(2, P)), 5),
    (And(F_leq(3, P), G_leq(2, Q)), 3),
    (Or(Not(F_leq(2, P)), G_leq(4, Q)), 4),
    (U_leq(3, F_leq(2, P), G_leq(4, Q)), 7),
])
def test_concrete_formula_horizon(phi, expected):
    horizon = formula_horizon(phi)
    assert horizon == expected
    assert type(horizon) is int
    assert bind_temporal_parameters(phi, {}) == phi


@pytest.mark.parametrize("phi", [F_leq(H, P), G_leq(H, P),
    U_leq(H, P, Q), Not(And(P, G_leq(2, F_leq(H, Q))))])
def test_horizon_rejects_unbound_parameter(phi):
    with pytest.raises(TypeError, match="h"):
        formula_horizon(phi)


@pytest.mark.parametrize("value, error", [(-1, ValueError),
    (2.0, TypeError), (True, TypeError), ("2", TypeError)])
def test_invalid_direct_constructor_bound(value, error):
    phi = F_leq(value, P)
    with pytest.raises(error):
        formula_horizon(phi)
    with pytest.raises(error):
        bind_temporal_parameters(phi, {})


def test_maximum_sweep_horizon():
    phi = And(F_leq(T, G_leq(H, P)), U_leq(4, P, F_leq(H, Q)))
    formulas = [bind_temporal_parameters(phi, {"t": t, "h": h})
                for t, h in product([1, 3], [0, 2, 5])]
    assert [formula_horizon(f) for f in formulas] == [4, 6, 9, 4, 6, 9]
    assert max(map(formula_horizon, formulas)) == 9


def test_monitor_rejects_unbound_parameter():
    m = BLTLMonitor(np.arange(4), np.ones((4, 1), dtype=bool))
    phi = F_leq(H, AP("P>0", idx=0))
    with pytest.raises(TypeError, match="h"):
        m.holds(phi)


@pytest.mark.parametrize("source, values, expected", [
    ('F_leq("h", AP("P>0"))', [False, False, True, True],
     [False, False, True, True]),
    ('G_leq("h", AP("P>0"))', [True, True, False, True],
     [True, True, False, False]),
])
def test_multiple_bounds_on_shared_monitor(source, values, expected):
    template = bind_ap_indices(parse_formula(source), ["P>0"])
    times = np.arange(4)
    ap_values = np.array(values, dtype=bool)[:, None]
    shared = BLTLMonitor(times, ap_values)
    formulas = [bind_temporal_parameters(template, {"h": h}) for h in range(4)]
    assert [shared.holds(f) for f in formulas] == expected
    assert [shared.holds(f) for f in reversed(formulas)] == expected[::-1]
    for f, want in zip(formulas, expected):
        assert BLTLMonitor(times, ap_values).holds(f) is want
        horizon = formula_horizon(f)
        assert BLTLMonitor(times[:horizon + 1], ap_values[:horizon + 1]).holds(f) is want


def test_nested_two_parameter_sweep_on_shared_trace():
    template = bind_ap_indices(F_leq(T, G_leq(H, P)), ["P>0"])
    times = np.arange(7)
    values = np.array([False, False, True, True, True, False, False])[:, None]
    shared = BLTLMonitor(times, values)
    for t, h in product(range(4), range(4)):
        f = bind_temporal_parameters(template, {"t": t, "h": h})
        expected = t >= 2 and h <= 2
        assert shared.holds(f) is expected
        horizon = formula_horizon(f)
        assert BLTLMonitor(times[:horizon + 1], values[:horizon + 1]).holds(f) is expected


def test_until_parameter_sweep_on_shared_trace():
    template = bind_ap_indices(U_leq(H, P, Q), ["P>0", "Q>0"])
    values = np.array([[True, False], [True, False], [False, True], [False, False]])
    m = BLTLMonitor(np.arange(4), values)
    assert [m.holds(bind_temporal_parameters(template, {"h": h}))
            for h in range(4)] == [False, False, True, True]


def test_bound_larger_than_shared_trace_rejected():
    phi = bind_ap_indices(F_leq(H, P), ["P>0"])
    m = BLTLMonitor(np.arange(3), np.ones((3, 1), dtype=bool))
    assert m.holds(bind_temporal_parameters(phi, {"h": 2})) is True
    with pytest.raises(ValueError, match="too short"):
        m.holds(bind_temporal_parameters(phi, {"h": 3}))
