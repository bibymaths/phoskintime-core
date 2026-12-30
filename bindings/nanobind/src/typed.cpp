// The small, frequent calls without the value tree (crates/pkt-capi/src/typed.rs): properties, `simulate`, `rhs`,
// `log_density` and the residuals and their Jacobian. Arguments are bound and checked as the generic calls bind them;
// arrays cross as borrowed buffers and results are written into new NumPy arrays.
#include <string_view>

#include "methods.hpp"

namespace pkt {
namespace {

constexpr size_t MAX_PARAMETERS = 16;

// ---- arguments ----

PktStr str_of(nb::handle o) {
    if (!PyUnicode_Check(o.ptr())) wrong_type(o, "str");
    Py_ssize_t n = 0;
    const char *p = PyUnicode_AsUTF8AndSize(o.ptr(), &n);  // kept by the str object
    if (!p) throw nb::python_error();
    return {reinterpret_cast<const uint8_t *>(p), static_cast<size_t>(n)};
}

// an argument of type `T?` given as None, or one not given
bool absent(PyObject *o) { return !o || o == Py_None; }

// the storage of `PktSimOptions`
struct Sim {
    double rtol = 0, atol = 0, newton_tol = 0;
    uint64_t max_steps = 0;
    PktSimOptions c{};

    // `values[first..]`: rtol, atol, method, max_steps and, with `newton`, newton_tol
    void take(PyObject *const *values, size_t first, bool newton) {
        PyObject *const *v = values + first;
        if (!absent(v[0])) rtol = as_f64(v[0]), c.rtol = &rtol;
        if (!absent(v[1])) atol = as_f64(v[1]), c.atol = &atol;
        if (!absent(v[2])) c.method = str_of(v[2]);
        if (!absent(v[3])) max_steps = as_u64(v[3]), c.max_steps = &max_steps;
        if (newton && !absent(v[4])) newton_tol = as_f64(v[4]), c.newton_tol = &newton_tol;
    }
};

// the storage of `PktConstants`: a mapping of constant ids to values
struct Constants {
    std::vector<PktStr> ids;
    std::vector<double> values;
    std::vector<nb::object> keep;  // the ids' strings
    PktConstants c{};

    void take(nb::handle o) {
        nb::object items = nb::steal(PyObject_GetAttrString(o.ptr(), "items"));
        if (!items.is_valid()) {
            PyErr_Clear();
            raise(PyExc_TypeError, "a mapping of constant ids to values is expected");
        }
        for (nb::handle pair : nb::iter(items())) {
            if (!PyTuple_Check(pair.ptr())) wrong_type(pair, "tuple");
            if (PyTuple_Size(pair.ptr()) != 2) raise(PyExc_ValueError, "expected a tuple of length 2");
            nb::object id = nb::borrow(PyTuple_GetItem(pair.ptr(), 0));
            ids.push_back(str_of(id));
            keep.push_back(std::move(id));
            values.push_back(as_f64(PyTuple_GetItem(pair.ptr(), 1)));
        }
        static const PktStr none_id{};
        // an empty mapping is given too: the ids' pointer is not null
        c = {ids.empty() ? &none_id : ids.data(), values.data(), ids.size()};
    }
};

template <class F> void released(F &&call) {
    PktStatus status;
    {
        nb::gil_scoped_release release;
        status = call();
    }
    if (status != PKT_OK) fail(status);
}

// ---- the methods ----

const Signature *simulate_signature, *rhs_signature, *density_signature, *residuals_signature, *jacobian_signature,
    *both_signature;

// times, constants, changes, y0, selections, t0, rtol, atol, method, max_steps, step_control, y0_mode, outputs
nb::object simulate(const Model &m, PyObject *const *args, size_t nargs, PyObject *kwnames) {
    const Signature &sig = *simulate_signature;
    PyObject *v[MAX_PARAMETERS];
    collect(sig, args, nargs, kwnames, v);
    if ((v[11] && std::string_view(reinterpret_cast<const char *>(str_of(v[11]).ptr), str_of(v[11]).len) != "state") ||
        (v[12] && std::string_view(reinterpret_cast<const char *>(str_of(v[12]).ptr), str_of(v[12]).len) != "stop") ||
        (v[2] && !((PyTuple_CheckExact(v[2]) && PyTuple_Size(v[2]) == 0) ||
                   (PyList_CheckExact(v[2]) && PyList_Size(v[2]) == 0)))) {
        // timed changes, or another y0_mode: the generic call
        Control control;
        Value a = tree(sig, v, control);
        return to_python(invoke(control, [&](const PktControl *c, PktValue **out) {
            return pkt_model_call(m.handle.get(), "simulate", a.get(), c, out);
        }));
    }
    PktSimulate a{};
    const F64View times(absent(v[0]) ? nb::handle(Py_None) : nb::handle(v[0]), 1);
    a.times = times.data(), a.n_times = times.shape()[0];
    Constants constants;
    if (!absent(v[1])) constants.take(v[1]);
    a.constants = constants.c;
    std::unique_ptr<F64View> y0;
    static const double no_y0 = 0;
    if (!absent(v[3])) {
        y0 = std::make_unique<F64View>(v[3], 1);
        a.n_y0 = y0->shape()[0];
        a.y0 = a.n_y0 ? y0->data() : &no_y0;
    }
    std::vector<PktStr> selections;
    std::vector<nb::object> keep;
    static const PktStr no_selection{};
    if (!absent(v[4])) {
        nb::handle o(v[4]);
        if (PyUnicode_Check(o.ptr())) raise(PyExc_TypeError, "Can't extract `str` to `Vec`");
        if (!PySequence_Check(o.ptr())) wrong_type(o, "Sequence");
        for (nb::handle item : nb::iter(o)) {
            keep.push_back(nb::borrow(item));
            selections.push_back(str_of(item));
        }
        a.selections = selections.empty() ? &no_selection : selections.data();
        a.n_selections = selections.size();
    }
    if (v[5]) a.t0 = as_f64(v[5]);
    Sim sim;
    sim.take(v, 6, false);
    a.options = sim.c;
    if (v[10]) a.step_control = str_of(v[10]);
    const size_t columns = a.selections ? a.n_selections : pkt_model_len(m.handle.get(), PKT_MODEL_STATE_IDS);
    double *data = nullptr;
    nb::object out = new_f64({a.n_times, columns}, data);
    released([&] { return pkt_model_simulate(m.handle.get(), &a, data, a.n_times * columns); });
    return out;
}

// t, y, constants, y0, y0_mode
nb::object rhs(const Model &m, PyObject *const *args, size_t nargs, PyObject *kwnames) {
    PyObject *v[MAX_PARAMETERS];
    const Signature &sig = *rhs_signature;
    collect(sig, args, nargs, kwnames, v);
    if (!absent(v[3]) || (v[4] && std::string_view(reinterpret_cast<const char *>(str_of(v[4]).ptr), str_of(v[4]).len) != "state")) {
        // a start state, or another y0_mode: the generic call
        Control control;
        Value a = tree(sig, v, control);
        return to_python(invoke(control, [&](const PktControl *c, PktValue **out) {
            return pkt_model_call(m.handle.get(), "rhs", a.get(), c, out);
        }));
    }
    const double t = as_f64(v[0]);
    const F64View y(v[1], 1);
    Constants constants;
    if (!absent(v[2])) constants.take(v[2]);
    const size_t n = pkt_model_len(m.handle.get(), PKT_MODEL_STATE_IDS);
    double *data = nullptr;
    nb::object out = new_f64({n}, data);
    released([&] { return pkt_model_rhs(m.handle.get(), t, y.data(), y.shape()[0], &constants.c, data, n); });
    return out;
}

// x, rtol, atol, method, max_steps, newton_tol
nb::object residuals_or_jacobian(const Problem &p, const Signature &sig, bool want_r, bool want_j,
                                 PyObject *const *args, size_t nargs, PyObject *kwnames) {
    PyObject *v[MAX_PARAMETERS];
    collect(sig, args, nargs, kwnames, v);
    const F64View x(v[0], 1);
    Sim sim;
    sim.take(v, 1, true);
    const PktProblemSizes size = pkt_problem_sizes(p.handle.get());
    double *r = nullptr, *j = nullptr;
    nb::object residuals, jacobian;
    if (want_r) residuals = new_f64({size.n_residuals}, r);
    if (want_j) jacobian = new_f64({size.n_residuals, size.n_x}, j);
    released([&] {
        return pkt_problem_residuals(p.handle.get(), x.data(), x.shape()[0], &sim.c, r, r ? size.n_residuals : 0, j,
                                     j ? size.n_residuals * size.n_x : 0);
    });
    if (want_r && want_j) return nb::make_tuple(residuals, jacobian);
    return want_r ? residuals : jacobian;
}

nb::object residuals(const Problem &p, PyObject *const *args, size_t nargs, PyObject *kwnames) {
    return residuals_or_jacobian(p, *residuals_signature, true, false, args, nargs, kwnames);
}

nb::object jacobian(const Problem &p, PyObject *const *args, size_t nargs, PyObject *kwnames) {
    return residuals_or_jacobian(p, *jacobian_signature, false, true, args, nargs, kwnames);
}

nb::object residuals_and_jacobian(const Problem &p, PyObject *const *args, size_t nargs, PyObject *kwnames) {
    return residuals_or_jacobian(p, *both_signature, true, true, args, nargs, kwnames);
}

// xs, value, bounds, threads, lanes, step_control, progress, cancel, rtol, atol, method, max_steps, newton_tol
nb::object log_density(const Problem &p, PyObject *const *args, size_t nargs, PyObject *kwnames) {
    PyObject *v[MAX_PARAMETERS];
    collect(*density_signature, args, nargs, kwnames, v);
    const F64View xs(v[0], 2);
    PktDensity a{};
    a.bounds = true;
    if (v[1]) a.value = str_of(v[1]);
    if (v[2]) a.bounds = as_bool(v[2]);
    if (v[3]) a.threads = as_u64(v[3]);
    if (v[4]) a.lanes = as_u64(v[4]);
    if (v[5]) a.step_control = str_of(v[5]);
    Control control;
    if (v[6]) control.set("progress", v[6]);
    if (v[7]) control.set("cancel", v[7]);
    Sim sim;
    sim.take(v, 8, true);
    a.options = sim.c;
    const size_t rows = xs.shape()[0];
    double *data = nullptr;
    nb::object out = new_f64({rows}, data);
    const PktControl c = control.abi();
    PktStatus status;
    {
        nb::gil_scoped_release release;
        status = pkt_problem_log_density(p.handle.get(), xs.data(), rows, xs.shape()[1], &a,
                                         control.empty() ? nullptr : &c, data, rows);
    }
    if (status != PKT_OK) {
        if (status == PKT_CALLBACK && control.error) std::rethrow_exception(control.error);
        fail(status);
    }
    return out;
}

template <class T, nb::object (*F)(const T &, PyObject *const *, size_t, PyObject *)>
PyObject *fastcall(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    try {
        return F(*nb::inst_ptr<T>(nb::handle(self)), args, static_cast<size_t>(nargs), kwnames).release().ptr();
    } catch (nb::python_error &e) {
        e.restore();
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    }
    return nullptr;
}

template <class T, nb::object (*F)(const T &, PyObject *const *, size_t, PyObject *)>
void fast_method(nb::class_<T> &cls, const char *name, const char *doc) {
    static PyMethodDef def;
    def = {name, reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(fastcall<T, F>)),
           METH_FASTCALL | METH_KEYWORDS, doc};
    nb::object method = nb::steal(PyDescr_NewMethod(reinterpret_cast<PyTypeObject *>(cls.ptr()), &def));
    if (!method.is_valid()) throw nb::python_error();
    cls.attr(name) = method;
}

const Signature *checked(const char *name, const std::string &spec, size_t parameters) {
    const Signature *sig = signature(name, spec.c_str());
    if (sig->parameters.size() != parameters || parameters > MAX_PARAMETERS)
        raise(PyExc_SystemError, std::string(name) + ": the signature and its typed call disagree");
    return sig;
}

// ---- properties ----

nb::object text(PktStr s) {
    return nb::steal(PyUnicode_FromStringAndSize(reinterpret_cast<const char *>(s.ptr), static_cast<Py_ssize_t>(s.len)));
}

template <class Item> nb::object texts(size_t n, Item &&item) {
    nb::object out = nb::steal(PyList_New(static_cast<Py_ssize_t>(n)));
    for (size_t i = 0; i < n; ++i) PyList_SetItem(out.ptr(), static_cast<Py_ssize_t>(i), text(item(i)).release().ptr());
    return out;
}

template <PktModelList L> nb::object model_list(const Model &m) {
    const PktModel *h = m.handle.get();
    return texts(pkt_model_len(h, L), [h](size_t i) { return pkt_model_item(h, L, i); });
}

template <PktProblemList L> nb::object problem_list(const Problem &p) {
    const PktProblem *h = p.handle.get();
    return texts(pkt_problem_len(h, L), [h](size_t i) { return pkt_problem_item(h, L, i); });
}

const PktProblemSizes &sizes(const Problem &p) {
    if (!p.has_sizes) p.sizes = pkt_problem_sizes(p.handle.get()), p.has_sizes = true;
    return p.sizes;
}

// a new copy of the array: copying a kept one is cheaper than making one through `numpy.empty`
nb::object problem_array(const Problem &p, PktProblemArray which) {
    nb::object &kept = p.arrays[which];
    if (!kept.is_valid()) {
        const size_t n = sizes(p).n_x;
        double *data = nullptr;
        nb::object out = new_f64({n}, data);
        const PktStatus status = pkt_problem_array(p.handle.get(), which, data, n);
        if (status != PKT_OK) fail(status);
        kept = std::move(out);
    }
    return kept.attr("copy")();
}

template <PktProblemArray A> nb::object array(const Problem &p) { return problem_array(p, A); }

template <PktProblemArray A, PktProblemArray B> nb::object arrays(const Problem &p) {
    return nb::make_tuple(problem_array(p, A), problem_array(p, B));
}

nb::object model_json(const Model &m) { return text(pkt_model_item(m.handle.get(), PKT_MODEL_JSON, 0)); }

nb::object model_constants(const Model &m) {
    if (!m.constants.is_valid()) {
        const PktModel *h = m.handle.get();
        nb::dict out;
        const size_t n = pkt_model_len(h, PKT_MODEL_CONSTANT_IDS);
        for (size_t i = 0; i < n; ++i)
            out[text(pkt_model_item(h, PKT_MODEL_CONSTANT_IDS, i))] = nb::float_(pkt_model_constant(h, i));
        m.constants = std::move(out);
    }
    return nb::steal(PyDict_Copy(m.constants.ptr()));
}

nb::object problem_json(const Problem &p) { return text(pkt_problem_item(p.handle.get(), PKT_PROBLEM_JSON, 0)); }
nb::object n_x(const Problem &p) { return nb::steal(PyLong_FromSize_t(sizes(p).n_x)); }
nb::object n_residuals(const Problem &p) { return nb::steal(PyLong_FromSize_t(sizes(p).n_residuals)); }
nb::object n_scale_rows(const Problem &p) { return nb::steal(PyLong_FromSize_t(sizes(p).n_scale_rows)); }
nb::object n_measurements(const Problem &p) { return nb::steal(PyLong_FromSize_t(sizes(p).n_measurements)); }
nb::object t0(const Problem &p) { return nb::steal(PyFloat_FromDouble(sizes(p).t0)); }

// A property as a getset descriptor, as PyO3 makes them: cheaper to get than a nanobind property.
template <class T, nb::object (*F)(const T &)> PyObject *getter(PyObject *self, void *) {
    try {
        return F(*nb::inst_ptr<T>(nb::handle(self))).release().ptr();
    } catch (nb::python_error &e) {
        e.restore();
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    }
    return nullptr;
}

template <class T, nb::object (*F)(const T &)> void get(nb::class_<T> &cls, const char *name, const char *doc = "") {
    static PyGetSetDef def;
    def = {name, getter<T, F>, nullptr, doc, nullptr};
    nb::object descriptor = nb::steal(PyDescr_NewGetSet(reinterpret_cast<PyTypeObject *>(cls.ptr()), &def));
    if (!descriptor.is_valid()) throw nb::python_error();
    cls.attr(name) = descriptor;
}

}  // namespace

void register_typed_model(nb::class_<Model> &cls, const std::string &simulate_spec, const char *rhs_spec) {
    simulate_signature = checked("Model.simulate", simulate_spec, 13);
    rhs_signature = checked("Model.rhs", rhs_spec, 5);
    fast_method<Model, simulate>(cls, "simulate", "The selections at `times`, `(len(times), len(selections))`. `y0_mode`: `state` (`y0` is the state at `t0`) "
                                    "or `initial` (`y0` sets the initial values, the initial assignments are evaluated "
                                    "from them). `outputs`: `stop` (each output time ends a step) or `step` (the steps "
                                    "do not depend on the output times; an output inside a step comes from a side step "
                                    "from its start, so a time shared by two grids gets the same bits).");
    fast_method<Model, rhs>(cls, "rhs", "dy/dt at `(t, y)`, in state order. `y0`, `y0_mode`: the run's start, as "
                                "`simulate` takes it.");

    get<Model, model_json>(cls, "json", "The model document's JSON text.");
    get<Model, model_list<PKT_MODEL_STATE_IDS>>(cls, "state_ids", "Ids of the states, in the order of every state array.");
    get<Model, model_list<PKT_MODEL_CONSTANT_IDS>>(cls, "constant_ids", "Ids of the constants.");
    get<Model, model_list<PKT_MODEL_REACTION_IDS>>(cls, "reaction_ids", "Ids of the reactions.");
    get<Model, model_constants>(cls, "constants", "The model's constants as a new dict.");
}

void register_typed_problem(nb::class_<Problem> &cls, const std::string &only_x, const std::string &density_spec) {
    residuals_signature = checked("Problem.residuals", only_x, 6);
    jacobian_signature = checked("Problem.jacobian", only_x, 6);
    both_signature = checked("Problem.residuals_and_jacobian", only_x, 6);
    density_signature = checked("Problem.log_density", density_spec, 13);
    fast_method<Problem, residuals>(cls, "residuals", "The residuals at x.");
    fast_method<Problem, jacobian>(cls, "jacobian", "The Jacobian of the residuals at x, `(n_residuals, n_x)`.");
    fast_method<Problem, residuals_and_jacobian>(cls, "residuals_and_jacobian", "`(residuals, jacobian)` at x.");
    fast_method<Problem, log_density>(cls, "log_density", "The log density of the posterior at every row of `xs`.");

    get<Problem, problem_json>(cls, "json");
    get<Problem, n_x>(cls, "n_x");
    get<Problem, n_residuals>(cls, "n_residuals");
    get<Problem, n_scale_rows>(cls, "n_scale_rows");
    get<Problem, n_measurements>(cls, "n_measurements");
    get<Problem, t0>(cls, "t0");
    get<Problem, problem_list<PKT_PARAMETER_IDS>>(cls, "parameter_ids");
    get<Problem, problem_list<PKT_PARAMETER_SCALES>>(cls, "parameter_scales");
    get<Problem, problem_list<PKT_TABLE_IDS>>(cls, "table_ids");
    get<Problem, problem_list<PKT_OBSERVABLE_IDS>>(cls, "observable_ids");
    get<Problem, problem_list<PKT_STATE_IDS>>(cls, "state_ids");
    get<Problem, array<PKT_X_NOMINAL>>(cls, "x_nominal");
    get<Problem, array<PKT_NOMINAL_LINEAR>>(cls, "nominal_linear");
    get<Problem, arrays<PKT_LOWER, PKT_UPPER>>(cls, "bounds");
    get<Problem, arrays<PKT_LOWER_LINEAR, PKT_UPPER_LINEAR>>(cls, "bounds_linear");
}

}  // namespace pkt
