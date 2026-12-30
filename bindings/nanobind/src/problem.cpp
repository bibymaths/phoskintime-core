// The `Problem` class (crates/pkt-capi/src/problem.rs, fit.rs, laplace.rs, profile.rs, sens.rs).
#include "methods.hpp"

namespace pkt {
namespace {

Problem load(PktStatus (*make)(const uint8_t *, uintptr_t, PktProblem **), const std::string &text) {
    PktProblem *raw = nullptr;
    PktStatus status;
    {
        nb::gil_scoped_release release;
        status = make(reinterpret_cast<const uint8_t *>(text.data()), text.size(), &raw);
    }
    if (status != PKT_OK) fail(status);
    Problem p;
    p.handle.reset(raw);
    return p;
}

Problem from_json(const std::string &text) { return load(pkt_problem_from_json, text); }

// the file system encoding of a str or os.PathLike
std::string path_bytes(nb::handle path, const char *name) {
    nb::object s = nb::steal(PyOS_FSPath(path.ptr()));
    if (!s.is_valid()) throw nb::python_error();
    if (!PyUnicode_Check(s.ptr())) raise(PyExc_TypeError, std::string("argument '") + name + "': a str path is expected");
    nb::object b = nb::steal(PyUnicode_EncodeFSDefault(s.ptr()));
    if (!b.is_valid()) throw nb::python_error();
    return std::string(PyBytes_AsString(b.ptr()), static_cast<size_t>(PyBytes_Size(b.ptr())));
}

nb::object parse_json(nb::handle text) { return nb::module_::import_("json").attr("loads")(text); }

}  // namespace

void register_problem(nb::module_ &module) {
    nb::class_<Problem> cls(module, "Problem",
                            "A loaded estimation problem (`phoskintime-core-problem/1`): the compiled model, the parameter "
                            "table, the experiments and the measurements. Immutable; safe to share between threads.");
    from_json_method<Problem, from_json>(cls, "Load a problem from its JSON text.");
    cls.def_static(
        "from_file", [](nb::handle path) { return load(pkt_problem_from_file, path_bytes(path, "path")); },
        nb::arg("path"), "Load a problem from a JSON file (a path or `os.PathLike`).");
    cls.def_static(
        "from_petab",
        [](nb::handle yaml_path) { return load(pkt_problem_from_petab, path_bytes(yaml_path, "yaml_path")); },
        nb::arg("yaml_path"), "Load a PEtab v1 problem with the native reader.");

    const Signature *none = signature("reference", "");
    cls.def_prop_ro("reference", [none](const Problem &p) -> nb::object {
        nb::object text = call(p, *none, "reference", nb::tuple(), nb::dict());
        if (text.is_none()) return text;
        return parse_json(text);
    });
    const Signature *repr = signature("repr", "");
    cls.def("__repr__", [repr](const Problem &p) {
        return call(p, *repr, "repr", nb::tuple(), nb::dict());
    });
    cls.def("__reduce__", [](nb::handle self) {
        return nb::make_tuple(self.type().attr("from_json"), nb::make_tuple(self.attr("json")));
    });

    const std::string sim = "rtol:f64?, atol:f64?, method:str?, max_steps:u64?, newton_tol:f64?";
    const std::string fit =
        "optimizer:str?, ptrf_structure:str?, ptrf_secant:u64?, ptrf_tr_solver:str?, ftol:f64?, xtol:f64?, gtol:f64?, "
        "max_nfev:u64?, max_iter:u64?, " +
        sim;
    const std::string de =
        ", de_seed:u64?, de_run:u64?, de_popsize:u64?, de_cr:f64?, de_dither:vec?, de_tol:f64?, de_atol:f64?, "
        "de_max_generations:u64?, de_polish:bool?, de_lanes:u64?, de_threads:u64?";
    const std::string callbacks = ", progress:callback?, cancel:callback?";
    const std::string only_x = "x:vec, *, " + sim;
    method(cls, "to_scale", "values:vec", "Linear values of the estimated parameters on their scales.");
    method(cls, "from_scale", "x:vec", "x on the parameter scales to linear values.");
    method(cls, "evaluate", only_x.c_str(), "The residuals and the objective terms at x.");
    method(cls, "simulate",
           ("x:vec?, *, selections:strs?, times:vec?, experiments:usizes?, " + sim).c_str(),
           "Trajectories at x, one dict per experiment.");
    method(cls, "fit",
           ("starts:rows, *, threads:u64=1, " + fit + ", loss:str?, loss_scale:f64?, max_seconds:f64?" + de + callbacks)
               .c_str(),
           "A multistart least-squares fit from every row of `starts`, as a dict. `progress(event)` gets one dict "
           "per start begun and done; a raise of it or a true `cancel()` ends the fit.");
    method(cls, "fit_start",
           ("x0:vec, *, held:usizes=[], " + fit + ", loss:str?, loss_scale:f64?, max_seconds:f64?" + de + callbacks)
               .c_str(),
           "One fit from x0 with the parameters `held` kept at their x0 values.");
    method(cls, "start_values", "n:u64, *, sampling:str='loguniform_lhs', seed:u64=0",
           "`n` starts of a fit, `(n, n_x)` on the parameter scales.");
    method(cls, "laplace", ("x:vec, *, rank_tolerance:f64=1e-12, noise:str='exact', " + sim).c_str(),
           "Fisher information and the Laplace approximation at x, as a dict.");
    const Signature *posterior = signature(
        "Problem.posterior_json",
        ("x:vec, *, opid:str='core', sid:str='laplace', rank_tolerance:f64=1e-12, covariance:rows?, noise:str='exact', " +
         sim)
            .c_str());
    cls.def(
        "posterior_json",
        [posterior](const Problem &p, nb::args args, nb::kwargs kwargs) {
            return parse_json(call(p, *posterior, "posterior_json", args, kwargs));
        },
        "The Laplace posterior at x as sbmlsim writes it (`posterior.json`), as a dict.");
    property(cls, "experiments", "");
    property(cls, "scale_row_measurements",
             "The measurements with a scale row (their noise varies with x), in the rows' order.");
    register_typed_problem(cls, only_x,
                           "xs:rows, *, value:str='nll', bounds:bool=True, threads:u64=0, lanes:u64=0, "
                           "step_control:str='shared', progress:callback?, cancel:callback?, " +
                               sim);
    method(cls, "profile",
           ("x_ref:vec, indices:usizes, *, cost_ref:f64, threshold:f64, factor:f64, abort_below:f64?, restarts:u64=8, "
            "jitter:vec=(0.5, 2.0, 6.0), initial_step:f64=0.1, min_step:f64=0.01, max_step:f64=1.0, "
            "step_factor:f64=2.0, max_cost_fraction:f64=0.2, max_points:u64=100, seed:u64=42, predictor:bool=False, "
            "agree_fraction:f64=1e-3, jump_tolerance:f64=0.5, threads:u64=0, progress:callback?, cancel:callback?, " +
            fit)
               .c_str(),
           "Profile likelihoods of the parameters `indices` from `x_ref`, as a dict.");
    method(cls, "laplace_draws",
           ("x:vec, n:u64, *, seed:u64=0, bounded:bool=True, rank_tolerance:f64=1e-12, noise:str='exact', " + sim).c_str(),
           "`n` draws from the Laplace approximation at x.");
}

}  // namespace pkt
