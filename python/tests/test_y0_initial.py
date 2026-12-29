"""``y0_mode="initial"``: ``y0`` sets the initial amounts, the initial assignments are still evaluated. An invented
model: ``A0``'s assignment reads an overridden species, ``C``'s a parameter, ``p1 -> p2 -> D`` is a chain of two, and
``z`` is a rate-rule variable with an assignment (a delay-chain stage). Compared with libroadrunner doing the same
operation (PhosKinTime's ``SbmlModel.start``): initial amounts of the species without an assignment, ``init(<id>)`` of
the parameters, ``resetAll``, then the other species set to ``y0``."""
import numpy as np
import pytest

import phoskintime_core
from phoskintime_core import Model

M = '<math xmlns="http://www.w3.org/1998/Math/MathML">{}</math>'


def _ci(x):
    return f"<ci>{x}</ci>"


def _cn(x):
    return f"<cn>{x}</cn>"


def _op(op, *args):
    return f"<apply><{op}/>{''.join(args)}</apply>"


def _ia(sym, math):
    return f'<initialAssignment symbol="{sym}">{M.format(math)}</initialAssignment>'


def _reaction(rid, lhs, rhs, law, mods=()):
    ref = lambda tag, s: (f'<listOf{tag}s><speciesReference species="{s}" stoichiometry="1" constant="true"/>'
                          f"</listOf{tag}s>")
    mod = "".join(f'<modifierSpeciesReference species="{m}"/>' for m in mods)
    mod = f"<listOfModifiers>{mod}</listOfModifiers>" if mods else ""
    return (f'<reaction id="{rid}" reversible="false">{ref("Reactant", lhs)}{ref("Product", rhs)}{mod}'
            f"<kineticLaw>{M.format(law)}</kineticLaw></reaction>")


def _sbml():
    species = "".join(
        f'<species id="{s}" compartment="c" initialAmount="{v}" hasOnlySubstanceUnits="true" '
        'boundaryCondition="false" constant="false"/>'
        for s, v in (("A", 1.0), ("B", 0.5), ("C", 0.25), ("D", 0.125)))
    params = "".join(f'<parameter id="{p}" value="{v}" constant="{c}"/>' for p, v, c in (
        ("k", 0.3, "true"), ("kd", 0.2, "true"), ("A0", 1.0, "true"), ("p1", 1.0, "true"), ("p2", 1.0, "true"),
        ("z", 0.0, "false")))
    ias = "".join((
        _ia("A0", _ci("A")),
        _ia("C", _op("times", _cn(2), _ci("k"))),
        _ia("p2", _op("times", _ci("p1"), _cn(3))),
        _ia("p1", _op("plus", _ci("B"), _ci("C"))),
        _ia("D", _ci("p2")),
        _ia("z", _op("plus", _ci("A"), _ci("D"))),
    ))
    rule = f'<rateRule variable="z">{M.format(_op("times", _ci("kd"), _op("minus", _ci("B"), _ci("z"))))}</rateRule>'
    reactions = "".join((
        _reaction("r1", "A", "B", _op("divide", _op("times", _ci("k"), _ci("A")), _op("plus", _cn(1), _ci("A0")))),
        _reaction("r2", "B", "C", _op("times", _ci("kd"), _ci("B"), _ci("z"))),
        _reaction("r3", "C", "D", _op("divide", _op("times", _ci("k"), _ci("C")), _ci("p2"))),
        _reaction("r4", "D", "A", _op("times", _ci("kd"), _ci("D"))),
    ))
    return ('<?xml version="1.0" encoding="UTF-8"?>'
            '<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m">'
            '<listOfCompartments><compartment id="c" size="1" spatialDimensions="3" constant="true"/>'
            f"</listOfCompartments><listOfSpecies>{species}</listOfSpecies><listOfParameters>{params}"
            f"</listOfParameters><listOfInitialAssignments>{ias}</listOfInitialAssignments><listOfRules>{rule}"
            f"</listOfRules><listOfReactions>{reactions}</listOfReactions></model></sbml>")


ORDER = ["A", "B", "C", "D", "z"]
TIMES = np.array([0.0, 0.5, 2.0, 8.0])
Y0 = np.array([2.0, 0.75, 99.0, 99.0, 99.0])  # C, D, z have assignments: their entries are not used
CONSTANTS = {"k": 0.7, "kd": 0.4}
# A, B, C = 2 k, D = p2 = 3 (B + C), z = A + D
START = np.array([2.0, 0.75, 1.4, 6.45, 8.45])


def _model():
    return Model.from_sbml(_sbml(), state_order=ORDER)


def test_initial_state():
    m = _model()
    np.testing.assert_allclose(m.initial_state(0.0, constants=CONSTANTS, y0=Y0), START, rtol=1e-15)
    with pytest.raises(phoskintime_core.CoreError):
        m.initial_state(0.0, y0=Y0[:3])


def test_simulate_modes():
    m = _model()
    kw = {"constants": CONSTANTS, "rtol": 1e-11, "atol": 1e-13}
    out = m.simulate(TIMES, y0=Y0, y0_mode="initial", **kw)
    np.testing.assert_allclose(out[0], START, rtol=1e-15)
    # the default mode is unchanged: y0 is the state, the assignments of states are not evaluated
    plain = m.simulate(TIMES, y0=Y0, **kw)
    np.testing.assert_array_equal(plain[0], Y0)
    np.testing.assert_array_equal(plain, m.simulate(TIMES, y0=Y0, y0_mode="state", **kw))
    with pytest.raises(ValueError, match="y0_mode"):
        m.simulate(TIMES, y0=Y0, y0_mode="amounts")


def test_simulate_batch():
    m = _model()
    sets = [CONSTANTS, {"k": 0.1, "kd": 0.9}, {"k": 0.5}]
    y0s = np.array([Y0, 2 * Y0, 0.5 * Y0])
    for step_control in ("shared", "per_lane"):
        values, errors = m.simulate_batch(TIMES, sets, y0s=y0s, y0_mode="initial", step_control=step_control,
                                          rtol=1e-11, atol=1e-13)
        assert errors == [None] * 3
        for k, (c, y) in enumerate(zip(sets, y0s)):
            alone = m.simulate(TIMES, constants=c, y0=y, y0_mode="initial", rtol=1e-11, atol=1e-13)
            np.testing.assert_allclose(values[k], alone, rtol=1e-8, atol=1e-10)


def _roadrunner_start(roadrunner, y0, *, parameters_first):
    """A start on libroadrunner, the start state in ``ORDER`` order, writing ``init(<parameter>)`` through the
    RoadRunner object (``rr[...]``). libroadrunner 2.12 then discards amounts written before it, so
    ``parameters_first`` is needed to keep them. PhosKinTime writes through ``rr.model[...]``, which keeps them in
    either order, so its ``start`` has the core's semantics."""
    rr = roadrunner.RoadRunner(_sbml())
    ids = list(rr.model.getFloatingSpeciesIds())
    state = np.array([y0[ORDER.index(s)] for s in ids])
    free = np.array([k for k, s in enumerate(ids) if s not in ("C", "D")], dtype=np.int32)

    def parameters():
        for key, v in CONSTANTS.items():
            rr[f"init({key})"] = v

    def amounts():
        rr.model.setFloatingSpeciesInitAmounts(free, state[free])

    for step in (parameters, amounts) if parameters_first else (amounts, parameters):
        step()
    rr.resetAll()
    for key, v in CONSTANTS.items():
        rr[key] = v
    now = dict(zip(ids, rr.model.getFloatingSpeciesAmounts()))
    for s in ("A", "B"):
        rr[s] = y0[ORDER.index(s)]
    for s in ("C", "D"):
        rr[s] = now[s]
    return rr, np.array([rr[s] for s in ORDER])


def test_against_libroadrunner():
    roadrunner = pytest.importorskip("roadrunner")
    rr, start = _roadrunner_start(roadrunner, Y0, parameters_first=True)
    m = _model()
    np.testing.assert_allclose(m.initial_state(0.0, constants=CONSTANTS, y0=Y0), start, rtol=1e-12)
    rr.integrator.relative_tolerance = 1e-12
    rr.integrator.absolute_tolerance = 1e-14
    rr.timeCourseSelections = ["time"] + ORDER
    ref = np.asarray(rr.simulate(times=[float(t) for t in TIMES]))[:, 1:]
    out = m.simulate(TIMES, constants=CONSTANTS, y0=Y0, y0_mode="initial", rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-6 * np.abs(ref).max())


def test_against_phoskintime_order_at_the_models_own_amounts():
    """With ``y0`` = the model's initial amounts, the amounts-first order through ``rr[...]`` gives the same start."""
    roadrunner = pytest.importorskip("roadrunner")
    y0 = np.array([1.0, 0.5, 0.25, 0.125, 0.0])
    _, start = _roadrunner_start(roadrunner, y0, parameters_first=False)
    np.testing.assert_allclose(_model().initial_state(0.0, constants=CONSTANTS, y0=y0), start, rtol=1e-12)


def _roadrunner_point(roadrunner, t, y):
    """libroadrunner started from ``Y0`` (``init`` written through ``rr.model[...]``, which keeps the amounts), then
    set to ``(t, y)``: its rates and assignment-derived parameters."""
    rr = roadrunner.RoadRunner(_sbml())
    ids = list(rr.model.getFloatingSpeciesIds())
    free = np.array([k for k, s in enumerate(ids) if s not in ("C", "D")], dtype=np.int32)
    rr.model.setFloatingSpeciesInitAmounts(free, np.array([Y0[ORDER.index(ids[k])] for k in free]))
    for key, v in CONSTANTS.items():
        rr.model[f"init({key})"] = v
    rr.resetAll()
    for key, v in CONSTANTS.items():
        rr[key] = v
    rr.model.setTime(t)
    for s, v in zip(ORDER, y):
        rr[s] = v
    rates = []
    for s in ORDER:
        # z is a rate-rule variable, a species' rate is its amount's (the compartment has size 1)
        rates.append(rr.model[f"{s}'"])
    return np.array(rates), np.array([rr.model[p] for p in DERIVED])


DERIVED = ["A0", "p1", "p2"]
POINT = np.array([1.3, 0.9, 1.1, 2.5, 3.0])


def test_rhs_and_values_against_libroadrunner():
    roadrunner = pytest.importorskip("roadrunner")
    m = _model()
    rates, derived = _roadrunner_point(roadrunner, 0.5, POINT)
    kw = {"constants": CONSTANTS, "y0": Y0, "y0_mode": "initial"}
    np.testing.assert_allclose(m.rhs(0.5, POINT, **kw), rates, rtol=1e-12)
    np.testing.assert_allclose(m.values(0.5, POINT, DERIVED, **kw), derived, rtol=1e-12)
    # the start state matters here: A0 = A(0), p1 = B(0) + C(0)
    np.testing.assert_allclose(derived, [2.0, 2.15, 6.45], rtol=1e-12)


def test_rhs_and_values_modes():
    m = _model()
    base = m.rhs(0.5, POINT, constants=CONSTANTS)
    np.testing.assert_array_equal(base, m.rhs(0.5, POINT, constants=CONSTANTS, y0=None, y0_mode="initial"))
    assert not np.array_equal(base, m.rhs(0.5, POINT, constants=CONSTANTS, y0=Y0, y0_mode="initial"))
    np.testing.assert_array_equal(m.rhs(0.5, POINT, y0=Y0), m.rhs(0.5, POINT, y0=Y0, y0_mode="state"))
    np.testing.assert_array_equal(m.values(0.5, POINT, DERIVED), m.values(0.5, POINT, DERIVED, y0=None))
    for bad in (lambda: m.rhs(0.0, POINT, y0=Y0, y0_mode="amounts"),
                lambda: m.rhs(0.0, POINT, y0_mode="amounts"),
                lambda: m.values(0.0, POINT, DERIVED, y0=Y0, y0_mode="amounts")):
        with pytest.raises(ValueError, match="y0_mode"):
            bad()
    with pytest.raises(phoskintime_core.CoreError):
        m.rhs(0.0, POINT, y0=Y0[:3])


def test_rhs_at_the_start_is_simulates():
    """``rhs(t0, initial_state(t0, y0=...), y0=...)`` is the first derivative of ``simulate``: a finite difference of
    its first step."""
    m = _model()
    kw = {"constants": CONSTANTS, "y0": Y0, "y0_mode": "initial"}
    start = m.initial_state(0.0, constants=CONSTANTS, y0=Y0)
    f = m.rhs(0.0, start, **kw)
    h = 1e-6
    out = m.simulate(np.array([0.0, h, 2 * h]), rtol=1e-13, atol=1e-15, **kw)
    np.testing.assert_array_equal(out[0], start)
    np.testing.assert_allclose((-3 * out[0] + 4 * out[1] - out[2]) / (2 * h), f, rtol=1e-6, atol=1e-8)


def test_rest_report_against_libroadrunner():
    roadrunner = pytest.importorskip("roadrunner")
    m = _model()
    rates, _ = _roadrunner_point(roadrunner, 0.0, POINT)
    r = m.rest_report(0.0, POINT, constants=CONSTANTS, y0=Y0, y0_mode="initial")
    np.testing.assert_allclose(r["max_abs_rate"], np.abs(rates).max(), rtol=1e-12)
    assert r["min_state"] == POINT.min()
    # without a start the constants of the assignments are those of the point itself; y0=None is unchanged
    plain = m.rest_report(0.0, POINT, constants=CONSTANTS)
    assert plain == m.rest_report(0.0, POINT, constants=CONSTANTS, y0=None, y0_mode="initial")
    assert plain["max_abs_rate"] != r["max_abs_rate"]
    with pytest.raises(ValueError, match="y0_mode"):
        m.rest_report(0.0, POINT, y0=Y0, y0_mode="amounts")


def test_exceptions_exported_from_the_package():
    from phoskintime_core import CoreError, InvalidError, UnsupportedError, _core

    assert (CoreError, InvalidError, UnsupportedError) == (_core.CoreError, _core.InvalidError, _core.UnsupportedError)
    assert issubclass(InvalidError, CoreError) and issubclass(UnsupportedError, CoreError)
    with pytest.raises(InvalidError):
        Model.from_sbml("not sbml")
