// The nanobind module `phoskintime_core._core` (docs/NANOBIND_PLAN.md): a thin wrapper of the C ABI in pkt_capi.h,
// with the names, signatures, errors and messages of the PyO3 module it replaces (crates/pkt-py).
#include "module.hpp"

namespace nb = nanobind;

namespace {

PyObject *exception(nb::module_ &m, const char *module, const char *name, const char *doc, PyObject *base) {
    const std::string full = std::string(module) + "." + name;
    PyObject *type = PyErr_NewExceptionWithDoc(full.c_str(), doc, base, nullptr);
    if (!type) throw nb::python_error();
    m.attr(name) = nb::borrow(type);
    return type;
}

}  // namespace

NB_MODULE(_core, m) {
    using namespace pkt;
    CoreError = exception(m, "phoskintime_core._core", "CoreError",
                          "An error of phoskintime-core; the message is the core's. Subclasses: UnsupportedError, "
                          "InvalidError, SolveFailedError, InputError.",
                          PyExc_Exception);
    UnsupportedError = exception(m, "phoskintime_core._core", "UnsupportedError",
                                 "A model or problem construct, or an option, the core does not implement (refused by name).",
                                 CoreError);
    InvalidError = exception(m, "phoskintime_core._core", "InvalidError",
                             "The model or problem document is invalid (unknown symbol, wrong format, ...).", CoreError);
    SolveFailedError = exception(m, "phoskintime_core._core", "SolveFailedError",
                                 "A simulation failed (step size underflow, Newton divergence, non-finite values).", CoreError);
    InputError = exception(m, "phoskintime_core._core", "InputError",
                           "An argument is wrong: sizes, non-finite values, unknown names.", CoreError);
    // not a `CoreError`: nothing failed, and code which handles the core's errors must not swallow a cancellation
    Cancelled = exception(m, "phoskintime_core", "Cancelled",
                          "A long call stopped because its `cancel` callable returned true; it leaves no result marked "
                          "complete.",
                          PyExc_Exception);
    register_model(m);
    register_problem(m);
    register_functions(m);
    register_report(m);
    PktValue *version = nullptr;
    if (pkt_function_call("version", nullptr, nullptr, &version) != PKT_OK) fail(PKT_PANIC);
    m.attr("__version__") = to_python(owned(version));
}
