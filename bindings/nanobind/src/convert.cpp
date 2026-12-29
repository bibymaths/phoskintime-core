// Argument and result conversion. The array checks are those of crates/pkt-py/src/common.rs (`real_array`): nanobind's
// implicit ndarray conversion would accept complex values as real ones.
#include <cstring>
#include <map>

#include "common.hpp"
#include "module.hpp"

namespace pkt {

PyObject *CoreError, *UnsupportedError, *InvalidError, *SolveFailedError, *InputError, *Cancelled;

void raise(PyObject *type, const std::string &message) {
    PyErr_SetString(type, message.c_str());
    throw nb::python_error();
}

void fail(PktStatus status) {
    const std::string message = pkt_last_error();
    PyObject *type = status == PKT_UNSUPPORTED    ? UnsupportedError
                     : status == PKT_INVALID      ? InvalidError
                     : status == PKT_SOLVE_FAILED ? SolveFailedError
                     : status == PKT_INPUT        ? InputError
                     : status == PKT_TYPE_ERROR   ? PyExc_TypeError
                     : status == PKT_VALUE_ERROR  ? PyExc_ValueError
                     : status == PKT_CANCELLED    ? Cancelled
                     : status == PKT_OS_ERROR     ? PyExc_OSError
                     : status == PKT_NOT_FOUND    ? PyExc_FileNotFoundError
                     : status == PKT_PERMISSION   ? PyExc_PermissionError
                                                  : CoreError;
    raise(type, message);
}

// ---- callbacks ----

namespace {

int on_progress(void *user, size_t done, size_t total) {
    Control &c = *static_cast<Control *>(user);
    nb::gil_scoped_acquire gil;
    try {
        c.progress(done, total);
        return 0;
    } catch (...) {
        std::lock_guard<std::mutex> g(c.lock);
        if (!c.error) c.error = std::current_exception();
        return 1;
    }
}

int on_cancel(void *user) {
    Control &c = *static_cast<Control *>(user);
    nb::gil_scoped_acquire gil;
    try {
        nb::object r = c.cancel();
        const int truth = PyObject_IsTrue(r.ptr());
        if (truth < 0) throw nb::python_error();
        return truth;
    } catch (...) {
        std::lock_guard<std::mutex> g(c.lock);
        if (!c.error) c.error = std::current_exception();
        return -1;
    }
}

}  // namespace

void Control::set(const char *name, nb::handle value) {
    if (value.is_none()) return;
    if (!PyCallable_Check(value.ptr())) raise(PyExc_TypeError, std::string(name) + " is not callable");
    (std::strcmp(name, "progress") == 0 ? progress : cancel) = nb::borrow(value);
}

PktControl Control::abi() {
    PktControl c{};
    c.progress = progress.is_none() ? nullptr : on_progress;
    c.cancel = cancel.is_none() ? nullptr : on_cancel;
    c.user = this;
    return c;
}

Control::~Control() = default;

// ---- arguments ----

std::string utf8(nb::handle text) {
    Py_ssize_t n = 0;
    const char *p = PyUnicode_AsUTF8AndSize(text.ptr(), &n);
    if (!p) throw nb::python_error();
    return std::string(p, static_cast<size_t>(n));
}

namespace {

std::string py_type_name(nb::handle o) { return nb::cast<std::string>(o.type().attr("__name__")); }

[[noreturn]] void wrong_type(nb::handle o, const char *wanted) {
    raise(PyExc_TypeError, "'" + py_type_name(o) + "' object is not an instance of '" + wanted + "'");
}

Value str_value(const std::string &s) {
    return owned(pkt_value_str(reinterpret_cast<const uint8_t *>(s.data()), s.size()));
}

double as_f64(nb::handle o) {
    const double v = PyFloat_AsDouble(o.ptr());
    if (v == -1.0 && PyErr_Occurred()) throw nb::python_error();
    return v;
}

uint64_t as_u64(nb::handle o) {
    nb::object i = nb::steal(PyNumber_Index(o.ptr()));
    if (!i.is_valid()) throw nb::python_error();
    const unsigned long long v = PyLong_AsUnsignedLongLong(i.ptr());
    if (v == static_cast<unsigned long long>(-1) && PyErr_Occurred()) throw nb::python_error();
    return v;
}

bool as_bool(nb::handle o) {
    if (PyBool_Check(o.ptr())) return o.ptr() == Py_True;
    const std::string t = py_type_name(o);
    if (t == "bool" || t == "bool_") {  // numpy.bool_
        const int v = PyObject_IsTrue(o.ptr());
        if (v < 0) throw nb::python_error();
        return v != 0;
    }
    wrong_type(o, "bool");
}

std::string as_string(nb::handle o) {
    if (!PyUnicode_Check(o.ptr())) wrong_type(o, "str");
    return utf8(o);
}

// PyO3's `Vec<T>` extraction: a sequence which is not a str
template <class F> void each_of_sequence(nb::handle o, F &&f) {
    if (PyUnicode_Check(o.ptr())) raise(PyExc_TypeError, "Can't extract `str` to `Vec`");
    if (!PySequence_Check(o.ptr())) wrong_type(o, "Sequence");
    for (nb::handle item : nb::iter(o)) f(item);
}

// a list of the items of any iterable
std::vector<nb::object> items_of(nb::handle o) {
    std::vector<nb::object> out;
    for (nb::handle item : nb::iter(o)) out.push_back(nb::borrow(item));
    return out;
}

bool holds_masked(nb::handle o, nb::handle masked, int depth) {
    const int m = PyObject_IsInstance(o.ptr(), masked.ptr());
    if (m < 0) throw nb::python_error();
    if (m) return true;
    if (depth > 0 && (nb::isinstance<nb::list>(o) || nb::isinstance<nb::tuple>(o)))
        for (nb::handle v : nb::iter(o))
            if (holds_masked(v, masked, depth - 1)) return true;
    return false;
}

// `numpy.asarray(obj)` when it is an `ndim`-dimensional array of real numbers, as a float64 value
Value real_array(nb::handle obj, int ndim) {
    nb::module_ np = nb::module_::import_("numpy");
    if (holds_masked(obj, np.attr("ma").attr("MaskedArray"), ndim))
        raise(PyExc_TypeError,
              "a masked array: the core does not take masks (pass a.filled(value) or the unmasked values)");
    nb::object a = np.attr("asarray")(obj);
    nb::object dtype = a.attr("dtype");
    const std::string kind = nb::cast<std::string>(dtype.attr("kind"));
    if (kind == "c")
        raise(PyExc_TypeError,
              "complex values: the core takes real numbers (pass the real part explicitly to drop the imaginary one)");
    if (kind != "b" && kind != "i" && kind != "u" && kind != "f")
        raise(PyExc_TypeError, "an array of dtype " + nb::cast<std::string>(nb::str(dtype)) + ": the core takes real numbers");
    const int nd = nb::cast<int>(a.attr("ndim"));
    if (nd != ndim)
        raise(PyExc_TypeError, "a " + std::to_string(nd) + "-dimensional array, where a " + std::to_string(ndim) +
                                   "-dimensional one is expected");
    nb::object c = np.attr("ascontiguousarray")(a, np.attr("float64"));
    nb::object view = c.attr("__array_interface__");
    const auto address = nb::cast<size_t>(view["data"][nb::int_(0)]);
    std::vector<size_t> shape;
    for (nb::handle s : nb::iter(view["shape"])) shape.push_back(nb::cast<size_t>(s));
    return owned(pkt_value_f64(reinterpret_cast<const double *>(address), shape.size(), shape.data()));
}

void push(Value &list, Value item) { pkt_value_push(list.get(), item.release()); }

void set(Value &dict, const std::string &key, Value item) {
    pkt_value_set(dict.get(), str_value(key).release(), item.release());
}

Value strs(nb::handle o) {
    Value out = owned(pkt_value_list());
    each_of_sequence(o, [&](nb::handle s) { push(out, str_value(as_string(s))); });
    return out;
}

// a mapping of constant ids to values
Value mapping(nb::handle o) {
    nb::object items = nb::steal(PyObject_GetAttrString(o.ptr(), "items"));
    if (!items.is_valid()) {
        PyErr_Clear();
        raise(PyExc_TypeError, "a mapping of constant ids to values is expected");
    }
    Value out = owned(pkt_value_dict());
    for (nb::handle pair : nb::iter(items())) {
        if (!PyTuple_Check(pair.ptr())) wrong_type(pair, "tuple");
        if (PyTuple_Size(pair.ptr()) != 2) raise(PyExc_ValueError, "expected a tuple of length 2");
        const std::string id = as_string(PyTuple_GetItem(pair.ptr(), 0));
        set(out, id, owned(pkt_value_float(as_f64(PyTuple_GetItem(pair.ptr(), 1)))));
    }
    return out;
}

// one timed change: a pair `(time, {id: value})`
Value change(nb::handle o) {
    const std::vector<nb::object> pair = items_of(o);
    if (pair.size() != 2) raise(PyExc_TypeError, "a change is a pair (time, {constant id: value})");
    Value out = owned(pkt_value_tuple());
    push(out, owned(pkt_value_float(as_f64(pair[0]))));
    push(out, mapping(pair[1]));
    return out;
}

Value changes(nb::handle o) {
    Value out = owned(pkt_value_list());
    each_of_sequence(o, [&](nb::handle c) { push(out, change(c)); });
    return out;
}

Value sample_changes(nb::handle o) {
    Value out = owned(pkt_value_list());
    for (nb::handle item : nb::iter(o)) push(out, item.is_none() ? owned(pkt_value_list()) : changes(item));
    return out;
}

// constant sets: mappings, or rows in `const_ids` order
Value constant_sets(nb::handle o) {
    if (PyObject_HasAttrString(o.ptr(), "items"))
        raise(PyExc_TypeError, "constant_sets is a sequence of mappings or a 2-dimensional array");
    nb::iterator it = nb::iter(o);
    const bool empty = it == nb::iterator::sentinel();
    if (!empty && !PyObject_HasAttrString((*it).ptr(), "items")) return real_array(o, 2);
    Value out = owned(pkt_value_list());
    if (!empty)
        for (nb::handle set_ : nb::iter(o)) push(out, mapping(set_));
    return out;
}

Value design_rows(nb::handle o) {
    Value out = owned(pkt_value_list());
    each_of_sequence(o, [&](nb::handle r) {
        if (!PyTuple_Check(r.ptr())) wrong_type(r, "tuple");
        if (PyTuple_Size(r.ptr()) != 2) raise(PyExc_ValueError, "expected a tuple of length 2");
        Value row = owned(pkt_value_tuple());
        push(row, str_value(as_string(PyTuple_GetItem(r.ptr(), 0))));
        push(row, owned(pkt_value_float(as_f64(PyTuple_GetItem(r.ptr(), 1)))));
        push(out, std::move(row));
    });
    return out;
}

Value usizes(nb::handle o) {
    Value out = owned(pkt_value_list());
    each_of_sequence(o, [&](nb::handle i) { push(out, owned(pkt_value_uint(as_u64(i)))); });
    return out;
}

Value bools(nb::handle o) {
    Value out = owned(pkt_value_list());
    each_of_sequence(o, [&](nb::handle i) { push(out, owned(pkt_value_bool(as_bool(i)))); });
    return out;
}

// the jobs of `run_scenarios`
Value jobs(nb::handle o, std::vector<nb::object> &keep) {
    static const char *keys[] = {"model", "constants", "changes", "times", "selections", "y0", "t0"};
    Value out = owned(pkt_value_list());
    size_t k = 0;
    for (nb::handle job : nb::iter(o)) {
        const std::string at = "jobs[" + std::to_string(k++) + "]";
        if (!PyDict_Check(job.ptr())) raise(PyExc_TypeError, at + " is not a dict");
        nb::dict d = nb::borrow<nb::dict>(job);
        for (auto [key, value] : d) {
            const std::string name = as_string(key);
            bool known = false;
            for (const char *s : keys) known = known || name == s;
            if (!known)
                raise(PyExc_TypeError, at + ": unknown key '" + name +
                                           "' (one of model, constants, changes, times, selections, y0, t0)");
        }
        auto get = [&](const char *key) -> nb::object {
            PyObject *v = PyDict_GetItemString(job.ptr(), key);
            return v ? nb::borrow(v) : nb::none();
        };
        Value j = owned(pkt_value_dict());
        nb::object model = get("model");
        if (model.is_none()) raise(PyExc_TypeError, at + " has no model");
        if (!nb::isinstance<Model>(model)) raise(PyExc_TypeError, at + ": model is not a phoskintime_core.Model");
        keep.push_back(model);  // the jobs may come from a generator
        set(j, "model", owned(pkt_value_model(model_handle(model))));
        nb::object times = get("times");
        if (times.is_none()) raise(PyExc_TypeError, at + " has no times");
        set(j, "times", real_array(times, 1));
        if (nb::object v = get("constants"); !v.is_none()) set(j, "constants", mapping(v));
        if (nb::object v = get("changes"); !v.is_none()) set(j, "changes", changes(v));
        if (nb::object v = get("selections"); !v.is_none()) set(j, "selections", strs(v));
        if (nb::object v = get("y0"); !v.is_none()) set(j, "y0", real_array(v, 1));
        if (nb::object v = get("t0"); !v.is_none()) set(j, "t0", owned(pkt_value_float(as_f64(v))));
        push(out, std::move(j));
    }
    return out;
}

Value convert(const std::string &type, nb::handle o, Control &control) {
    if (type == "f64") return owned(pkt_value_float(as_f64(o)));
    if (type == "u64") return owned(pkt_value_uint(as_u64(o)));
    if (type == "bool") return owned(pkt_value_bool(as_bool(o)));
    if (type == "str") return str_value(as_string(o));
    if (type == "strs") return strs(o);
    if (type == "usizes") return usizes(o);
    if (type == "bools") return bools(o);
    if (type == "vec") return real_array(o, 1);
    if (type == "rows") return real_array(o, 2);
    if (type == "map") return mapping(o);
    if (type == "changes") return changes(o);
    if (type == "sample_changes") return sample_changes(o);
    if (type == "sets") return constant_sets(o);
    if (type == "design") return design_rows(o);
    if (type == "jobs") return jobs(o, control.keep);
    raise(PyExc_SystemError, "unknown argument type " + type);
}

// ---- results ----

nb::object build(const PktValue *v, nb::handle owner) {
    switch (pkt_value_kind(v)) {
        case PKT_NONE: return nb::none();
        case PKT_BOOL: return nb::bool_(pkt_value_get_int(v) != 0);
        case PKT_INT: return nb::steal(PyLong_FromLongLong(pkt_value_get_int(v)));
        case PKT_UINT:
            return nb::steal(PyLong_FromUnsignedLongLong(static_cast<uint64_t>(pkt_value_get_int(v))));
        case PKT_FLOAT: return nb::float_(pkt_value_get_float(v));
        case PKT_STR: {
            size_t n = 0;
            const char *p = pkt_value_get_str(v, &n);
            return nb::steal(PyUnicode_FromStringAndSize(p, static_cast<Py_ssize_t>(n)));
        }
        case PKT_LIST:
        case PKT_TUPLE: {
            nb::list out;
            for (size_t i = 0; i < pkt_value_len(v); ++i) out.append(build(pkt_value_item(v, i), owner));
            if (pkt_value_kind(v) == PKT_TUPLE) return nb::tuple(out);
            return out;
        }
        case PKT_DICT: {
            nb::dict out;
            for (size_t i = 0; i < pkt_value_len(v); ++i)
                out[build(pkt_value_key(v, i), owner)] = build(pkt_value_item(v, i), owner);
            return out;
        }
        case PKT_F64:
        case PKT_U64:
        case PKT_BOOLS: {
            uint8_t *data = nullptr;
            size_t ndim = 0;
            const size_t *shape = nullptr;
            pkt_value_array(v, &data, &ndim, &shape);
            const auto kind = pkt_value_kind(v);
            if (kind == PKT_F64)
                return nb::cast(nb::ndarray<nb::numpy, double>(data, ndim, shape, owner), nb::rv_policy::reference);
            if (kind == PKT_U64)
                return nb::cast(nb::ndarray<nb::numpy, uint64_t>(data, ndim, shape, owner), nb::rv_policy::reference);
            return nb::cast(nb::ndarray<nb::numpy, bool>(data, ndim, shape, owner), nb::rv_policy::reference);
        }
        case PKT_MODEL: break;
    }
    raise(PyExc_SystemError, "a value of the wrong kind");
}

}  // namespace

nb::object to_python(Value value) {
    PktValue *root = value.release();
    nb::capsule owner(root, [](void *p) noexcept { pkt_value_free(static_cast<PktValue *>(p)); });
    return build(root, owner);
}

// ---- signatures ----

struct Parameter {
    std::string name, type;
    bool optional = false, keyword_only = false, required = true;
    nb::object fallback;  // the Python default
};

struct Signature {
    std::string name;
    std::vector<Parameter> parameters;
    size_t positional = 0;
};

namespace {

std::string strip(const std::string &s) {
    const size_t a = s.find_first_not_of(' '), b = s.find_last_not_of(' ');
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// split at top-level commas (a default may be a tuple or a list)
std::vector<std::string> split(const std::string &s) {
    std::vector<std::string> out;
    std::string cur;
    int depth = 0;
    for (char c : s) {
        depth += (c == '(' || c == '[') - (c == ')' || c == ']');
        if (c == ',' && depth == 0) {
            out.push_back(strip(cur));
            cur.clear();
        } else {
            cur += c;
        }
    }
    if (!strip(cur).empty()) out.push_back(strip(cur));
    return out;
}

}  // namespace

const Signature *signature(const char *name, const char *spec) {
    // never freed: the defaults are Python objects, which must not be released after the interpreter
    auto *sig = new Signature{name, {}, 0};
    bool keyword_only = false;
    for (const std::string &entry : split(spec)) {
        if (entry == "*") {
            keyword_only = true;
            continue;
        }
        Parameter p;
        const size_t colon = entry.find(':'), equals = entry.find('=');
        p.name = entry.substr(0, colon);
        p.type = strip(entry.substr(colon + 1, equals == std::string::npos ? std::string::npos : equals - colon - 1));
        if (!p.type.empty() && p.type.back() == '?') {
            p.type.pop_back();
            p.optional = true;
            p.required = false;
            p.fallback = nb::none();
        }
        if (equals != std::string::npos) {
            p.required = false;
            p.fallback = nb::module_::import_("ast").attr("literal_eval")(entry.substr(equals + 1).c_str());
        }
        p.keyword_only = keyword_only;
        if (!keyword_only) ++sig->positional;
        sig->parameters.push_back(std::move(p));
    }
    return sig;
}

Value bind(const Signature &sig, const nb::tuple &args, const nb::dict &kwargs, Control &control) {
    const size_t n = sig.parameters.size(), given = args.size();
    if (given > sig.positional)
        raise(PyExc_TypeError, sig.name + "() takes " + std::to_string(sig.positional) +
                                   " positional arguments but " + std::to_string(given) + " were given");
    std::vector<nb::object> values(n);
    for (size_t i = 0; i < given; ++i) values[i] = nb::borrow(args[i]);
    for (auto [key, value] : kwargs) {
        const std::string k = utf8(key);
        size_t i = 0;
        while (i < n && sig.parameters[i].name != k) ++i;
        if (i == n) raise(PyExc_TypeError, sig.name + "() got an unexpected keyword argument '" + k + "'");
        if (values[i].is_valid()) raise(PyExc_TypeError, sig.name + "() got multiple values for argument '" + k + "'");
        values[i] = nb::borrow(value);
    }
    // as PyO3 reports them: the positional ones first, then the keyword-only ones
    for (const bool keyword_only : {false, true}) {
        std::vector<std::string> missing;
        for (size_t i = 0; i < n; ++i)
            if (!values[i].is_valid() && sig.parameters[i].required && sig.parameters[i].keyword_only == keyword_only)
                missing.push_back("'" + sig.parameters[i].name + "'");
        if (missing.empty()) continue;
        std::string names = missing[0];
        for (size_t i = 1; i < missing.size(); ++i)
            names += (i + 1 < missing.size() ? ", " : (missing.size() > 2 ? ", and " : " and ")) + missing[i];
        raise(PyExc_TypeError, sig.name + "() missing " + std::to_string(missing.size()) + " required " +
                                   (keyword_only ? "keyword" : "positional") +
                                   (missing.size() == 1 ? " argument: " : " arguments: ") + names);
    }
    for (size_t i = 0; i < n; ++i)
        if (!values[i].is_valid()) values[i] = sig.parameters[i].fallback;
    Value out = owned(pkt_value_dict());
    for (size_t i = 0; i < n; ++i) {
        const Parameter &p = sig.parameters[i];
        if (p.type == "callback") {
            control.set(p.name.c_str(), values[i]);
            continue;
        }
        if (p.optional && values[i].is_none()) continue;
        set(out, p.name, convert(p.type, values[i], control));
    }
    return out;
}

nb::object function(const Signature &sig, const nb::tuple &args, const nb::dict &kwargs) {
    Control control;
    Value a = bind(sig, args, kwargs, control);
    return to_python(invoke(control, [&](const PktControl *c, PktValue **out) {
        return pkt_function_call(sig.name.c_str(), a.get(), c, out);
    }));
}

}  // namespace pkt
