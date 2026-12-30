// The renderers of `phoskintime_core.report`: the Python dataclasses of report/document.py become the tuples of
// crates/pkt-capi/src/misc.rs (kind, fields...), with the GIL held; rendering runs without it.
#include "module.hpp"

namespace pkt {
namespace {

Value str_value(const std::string &s) {
    return owned(pkt_value_str(reinterpret_cast<const uint8_t *>(s.data()), s.size()));
}

Value text_of(nb::handle o) {
    if (!PyUnicode_Check(o.ptr()))
        raise(PyExc_TypeError, "'" + nb::cast<std::string>(o.type().attr("__name__")) + "' object is not an instance of 'str'");
    return str_value(utf8(o));
}

Value field(nb::handle o, const char *name) { return text_of(o.attr(name)); }

void push(Value &list, Value item) { pkt_value_push(list.get(), item.release()); }

template <class F> Value items(nb::handle sequence, F &&f) {
    Value out = owned(pkt_value_list());
    for (nb::handle x : nb::iter(sequence)) push(out, f(x));
    return out;
}

template <class... T> Value tuple(const char *kind, T... fields) {
    Value out = owned(pkt_value_tuple());
    push(out, str_value(kind));
    (push(out, std::move(fields)), ...);
    return out;
}

struct Classes {
    nb::object text, code, math, cite, reference, paragraph, equation, table, figure, section;

    Classes() {
        nb::module_ m = nb::module_::import_("phoskintime_core.report.document");
        text = m.attr("Text");
        code = m.attr("Code");
        math = m.attr("Math");
        cite = m.attr("Cite");
        reference = m.attr("Ref");
        paragraph = m.attr("Paragraph");
        equation = m.attr("Equation");
        table = m.attr("Table");
        figure = m.attr("Figure");
        section = m.attr("Section");
    }

    static bool is(nb::handle o, const nb::object &cls) {
        const int r = PyObject_IsInstance(o.ptr(), cls.ptr());
        if (r < 0) throw nb::python_error();
        return r != 0;
    }

    Value inline_(nb::handle s) const {
        if (is(s, text)) return tuple("text", field(s, "text"));
        if (is(s, code)) return tuple("code", field(s, "text"));
        if (is(s, math)) return tuple("math", field(s, "latex"), field(s, "typst"));
        if (is(s, cite)) return tuple("cite", items(s.attr("keys"), [](nb::handle k) { return text_of(k); }));
        if (is(s, reference)) return tuple("ref", field(s, "label"));
        raise(PyExc_TypeError, "unknown span " + nb::cast<std::string>(nb::repr(s)));
    }

    Value inlines(nb::handle block, const char *name) const {
        return items(block.attr(name), [this](nb::handle s) { return inline_(s); });
    }

    Value blocks(nb::handle b) const {
        return items(b, [this](nb::handle x) { return block(x); });
    }

    Value block(nb::handle b) const {
        if (is(b, paragraph)) return tuple("paragraph", inlines(b, "content"));
        if (is(b, equation)) return tuple("equation", field(b, "latex"), field(b, "typst"), field(b, "label"));
        if (is(b, table)) {
            auto cell = [this](nb::handle c) {
                return PyUnicode_Check(c.ptr()) ? tuple("text", str_value(utf8(c))) : inline_(c);
            };
            Value caption = inlines(b, "caption");
            Value header = items(b.attr("header"), [](nb::handle h) { return text_of(h); });
            Value rows = items(b.attr("rows"), [&](nb::handle row) { return items(row, cell); });
            return tuple("table", std::move(caption), std::move(header), std::move(rows), field(b, "label"),
                         field(b, "align"));
        }
        if (is(b, figure)) return tuple("figure", field(b, "path"), inlines(b, "caption"), field(b, "label"));
        if (is(b, section)) {
            Value title = field(b, "title");
            Value inner = blocks(b.attr("blocks"));
            nb::object level = b.attr("level");
            // signed: sbmlsim renders a negative or zero level as well (Section.level is i64 in pkt-report)
            const long long l = PyLong_AsLongLong(level.ptr());
            if (PyErr_Occurred()) throw nb::python_error();
            return tuple("section", std::move(title), std::move(inner), owned(pkt_value_int(l)), field(b, "label"));
        }
        raise(PyExc_TypeError, "unknown block " + nb::cast<std::string>(nb::repr(b)));
    }
};

void set(Value &dict, const char *key, Value item) {
    pkt_value_set(dict.get(), str_value(key).release(), item.release());
}

nb::object run(const char *name, const Value &args) {
    Control control;
    return to_python(invoke(control, [&](const PktControl *c, PktValue **out) {
        return pkt_function_call(name, args.get(), c, out);
    }));
}

// a ValueError for an unknown language, before the document is walked
void check_language(const std::string &language) {
    Value a = owned(pkt_value_dict());
    set(a, "language", str_value(language));
    run("report_language", a);
}

}  // namespace

void register_report(nb::module_ &m) {
    m.def(
        "report_render",
        [](nb::handle document, const std::string &language, bool standalone) {
            check_language(language);
            Classes classes;
            Value a = owned(pkt_value_dict());
            set(a, "language", str_value(language));
            set(a, "standalone", owned(pkt_value_bool(standalone)));
            set(a, "title", field(document, "title"));
            set(a, "blocks", classes.blocks(document.attr("blocks")));
            const int truth = PyObject_IsTrue(document.attr("references").ptr());
            if (truth < 0) throw nb::python_error();
            set(a, "bibliography", owned(pkt_value_bool(truth != 0)));
            return run("report_render", a);
        },
        nb::arg("document"), nb::arg("language"), nb::arg("standalone"),
        "The document as LaTeX (`standalone`: with preamble) or Typst.");
    m.def(
        "report_block",
        [](nb::handle block, const nb::tuple &context, const std::string &language) {
            check_language(language);
            Classes classes;
            Value a = owned(pkt_value_dict());
            set(a, "language", str_value(language));
            set(a, "block", classes.block(block));
            set(a, "context", classes.blocks(context));
            return run("report_block", a);
        },
        nb::arg("block"), nb::arg("context"), nb::arg("language"),
        "One block, its references resolved among the blocks of `context`.");
}

}  // namespace pkt
