"""phoskintime-core: SBML and PEtab simulation, sensitivities and parameter fitting (see README.md).

The pure-Python part (``sbml_import``, ``export``, ``problem``) writes and reads the plain-data formats; the native
extension (``_core``) solves them.
"""
__version__ = "0.1.0"

# The compiled module and the backend (``backend``: sbmlsim's problem surface) load on first use (PEP 562), so the
# exporter modules import without the compiled module.
_BACKEND_NAMES = frozenset({"load", "load_core", "load_petab", "CoreProblem", "Settings", "fisher_information",
                            "posterior_laplace"})


def native_available() -> bool:
    """True when the compiled module ``phoskintime_core._core`` imports."""
    try:
        from . import _core  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


def __getattr__(name: str):
    # B4: ``delta_band`` (method B, the delta method) and ``percentile_band`` (method A, an ensemble's percentiles),
    # PhosKinTime's ``sim/bands.py`` reductions in the core; ``Model.sensitivities`` / ``Model.design_rows`` and
    # ``Problem.laplace_draws`` are methods of the compiled classes
    if name in ("Cancelled", "Model", "delta_band", "percentile_band"):
        from . import _core  # noqa: PLC0415

        return getattr(_core, name)
    # the exception classes of every call (InvalidError, UnsupportedError and SolveFailedError are CoreErrors)
    if name in ("CoreError", "InputError", "InvalidError", "SolveFailedError", "UnsupportedError"):
        from . import _core  # noqa: PLC0415

        return getattr(_core, name)
    if name in ("run_scenarios", "merge_changes"):
        from . import scan  # noqa: PLC0415

        return getattr(scan, name)
    if name in ("validate_sbml", "write_sbml"):
        from . import sbml  # noqa: PLC0415

        return getattr(sbml, name)
    if name in ("backend", "gsa", "report", "sbml", "scan", "_core"):
        import importlib  # noqa: PLC0415

        return importlib.import_module(f"{__name__}.{name}")
    if name in _BACKEND_NAMES:
        from . import backend  # noqa: PLC0415

        return getattr(backend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
