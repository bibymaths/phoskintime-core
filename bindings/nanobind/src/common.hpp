// What the parts of the module share: errors, argument conversion (the checks of pkt-py's extractors), the result
// conversion and the call through the C ABI (docs/NANOBIND_PLAN.md). The C++ side only converts types: defaults and
// checks of values are Rust's (crates/pkt-capi).
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "pkt_capi.h"

namespace pkt {

namespace nb = nanobind;

using Value = std::unique_ptr<PktValue, void (*)(PktValue *)>;

inline Value owned(PktValue *v) { return Value(v, pkt_value_free); }

struct Model;

// ---- errors ----

extern PyObject *CoreError, *UnsupportedError, *InvalidError, *SolveFailedError, *InputError, *Cancelled;

[[noreturn]] void raise(PyObject *type, const std::string &message);
// the exception of a failed call of this thread (read before another call)
[[noreturn]] void fail(PktStatus status);

// ---- the callbacks of a long call ----

struct Control {
    nb::object progress = nb::none(), cancel = nb::none();
    std::mutex lock;
    std::exception_ptr error;  // the first exception of a callable
    std::vector<nb::object> keep;  // objects whose handles the arguments borrow, alive until the call ends

    bool empty() const { return progress.is_none() && cancel.is_none(); }
    // a TypeError for a callable which is given and not callable
    void set(const char *name, nb::handle value);
    PktControl abi();
    ~Control();
};

// ---- arguments ----

struct Signature;  // parsed from a spec such as "times:vec, *, t0:f64=0.0, y0:vec?"

enum class Type { F64, U64, Bool, Str, Strs, Usizes, Bools, Vec, Rows, Map, Changes, SampleChanges, Sets, Design, Jobs, Callback };

struct Parameter {
    std::string name;
    Type type = Type::Callback;
    bool optional = false, keyword_only = false, required = true;
    nb::object fallback;  // the Python default
};

struct Signature {
    std::string name;
    std::vector<Parameter> parameters;
    size_t positional = 0;
};

// A borrowed C-contiguous float64 buffer of `ndim` dimensions: `numpy.asarray` of an array of real numbers, with the
// checks of pkt-py's extractors.
class F64View {
  public:
    F64View(nb::handle obj, int ndim);
    ~F64View() { PyBuffer_Release(&buffer); }
    F64View(const F64View &) = delete;
    const double *data() const { return static_cast<const double *>(buffer.buf); }
    const size_t *shape() const { return reinterpret_cast<const size_t *>(buffer.shape); }

  private:
    bool take(nb::handle o, int ndim);
    Py_buffer buffer{};
};

// a new float64 array, and where its values are
nb::object new_f64(std::initializer_list<size_t> shape, double *&data);

std::string py_type_name(nb::handle o);
[[noreturn]] void wrong_type(nb::handle o, const char *wanted);
double as_f64(nb::handle o);
uint64_t as_u64(nb::handle o);
bool as_bool(nb::handle o);

// the values of a fastcall's arguments, one per parameter (null: not given), with the errors of `bind`
void collect(const Signature &sig, PyObject *const *args, size_t nargs, PyObject *kwnames, PyObject **values);
// those values, defaults included, as the dict of a generic call
Value tree(const Signature &sig, PyObject *const *values, Control &control);

// A signature parsed once; `name` is the function's name in errors.
const Signature *signature(const char *name, const char *spec);

// The call's arguments as a dict value; the callbacks go into `control`.
Value bind(const Signature &sig, const nb::tuple &args, const nb::dict &kwargs, Control &control);

// ---- results ----

nb::object to_python(Value value);

// `status = call(control, out)` with the GIL released, then the result (or the exception).
template <class F> Value invoke(Control &control, F &&call) {
    PktControl c = control.abi();
    PktValue *out = nullptr;
    PktStatus status;
    {
        nb::gil_scoped_release release;
        status = call(control.empty() ? nullptr : &c, &out);
    }
    Value v = owned(out);
    if (status != PKT_OK) {
        if (status == PKT_CALLBACK && control.error) std::rethrow_exception(control.error);
        fail(status);
    }
    return v;
}

// the module function `name` of the C ABI
nb::object function(const Signature &sig, const nb::tuple &args, const nb::dict &kwargs);

// bytes of a `str` as UTF-8
std::string utf8(nb::handle text);

}  // namespace pkt
