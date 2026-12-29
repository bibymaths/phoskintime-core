// Methods of a class from a signature spec (convert.cpp): the arguments are bound as PyO3 binds them and go to the C
// ABI's call of the same name.
#pragma once

#include "module.hpp"

namespace pkt {

// `call(handle, name, args, control, out)` of the class
template <class T> struct Abi;

template <> struct Abi<Model> {
    static constexpr auto call = pkt_model_call;
};

template <> struct Abi<Problem> {
    static constexpr auto call = pkt_problem_call;
};

template <class T> nb::object call(const T &self, const Signature &sig, const char *name, const nb::tuple &args,
                                   const nb::dict &kwargs) {
    Control control;
    Value a = bind(sig, args, kwargs, control);
    return to_python(invoke(control, [&](const PktControl *c, PktValue **out) {
        return Abi<T>::call(self.handle.get(), name, a.get(), c, out);
    }));
}

template <class T> void method(nb::class_<T> &cls, const char *name, const char *spec, const char *doc) {
    const Signature *sig = signature((std::string(nb::cast<std::string>(cls.attr("__name__"))) + "." + name).c_str(), spec);
    cls.def(
        name,
        [sig, name](const T &self, nb::args args, nb::kwargs kwargs) { return call(self, *sig, name, args, kwargs); },
        doc);
}

// a property: a call without arguments
template <class T> void property(nb::class_<T> &cls, const char *name, const char *doc) {
    const Signature *sig = signature(name, "");
    cls.def_prop_ro(
        name, [sig, name](const T &self) { return call(self, *sig, name, nb::tuple(), nb::dict()); },
        doc);
}

// `T.from_json(text)` as a built-in class method: unlike nanobind's functions it pickles by reference (the
// `__reduce__` of both classes), as PyO3's static methods do.
template <class T, T (*Load)(const std::string &)> PyObject *from_json_function(PyObject *, PyObject *args, PyObject *kwargs) {
    static const char *keywords[] = {"text", nullptr};
    PyObject *text = nullptr;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O:from_json", const_cast<char **>(keywords), &text)) return nullptr;
    try {
        if (!PyUnicode_Check(text))
            raise(PyExc_TypeError, "argument 'text': '" + nb::cast<std::string>(nb::handle(text).type().attr("__name__")) +
                                       "' object is not an instance of 'str'");
        return nb::cast(Load(utf8(text)), nb::rv_policy::move).release().ptr();
    } catch (nb::python_error &e) {
        e.restore();
        return nullptr;
    }
}

template <class T, T (*Load)(const std::string &)> void from_json_method(nb::class_<T> &cls, const char *doc) {
    static PyMethodDef def = {"from_json",
                              reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(from_json_function<T, Load>)),
                              METH_VARARGS | METH_KEYWORDS | METH_CLASS, doc};
    nb::object method = nb::steal(PyDescr_NewClassMethod(reinterpret_cast<PyTypeObject *>(cls.ptr()), &def));
    if (!method.is_valid()) throw nb::python_error();
    cls.attr("from_json") = method;
}

}  // namespace pkt
