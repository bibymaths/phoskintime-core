// The nanobind module phoskintime_core_nb (docs/NANOBIND_PLAN.md): a thin wrapper of the C ABI in pkt_capi.h.
// First slice: Model.from_json, Model.state_ids, Model.simulate.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "pkt_capi.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

struct Error : std::runtime_error {
    PktStatus status;
    Error(PktStatus s, const char *message) : std::runtime_error(message), status(s) {}
};

void check(PktStatus status) {
    if (status != PKT_OK) throw Error{status, pkt_last_error()};
}

using Times = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Matrix = nb::ndarray<nb::numpy, double, nb::ndim<2>>;

struct Model {
    std::unique_ptr<PktModel, void (*)(PktModel *)> handle{nullptr, pkt_model_free};

    static Model from_json(const std::string &text) {
        PktModel *raw = nullptr;
        PktStatus status;
        {
            nb::gil_scoped_release release;
            status = pkt_model_from_json(reinterpret_cast<const uint8_t *>(text.data()), text.size(), &raw);
        }
        check(status);  // the same thread as the call: the message is thread local
        Model m;
        m.handle.reset(raw);
        return m;
    }

    std::vector<std::string> state_ids() const {
        std::vector<std::string> ids;
        for (size_t i = 0; i < pkt_model_n_states(handle.get()); ++i)
            ids.emplace_back(pkt_model_state_id(handle.get(), i));
        return ids;
    }

    Matrix simulate(Times times, const std::optional<std::map<std::string, double>> &constants,
                    const std::optional<std::vector<std::string>> &selections, double t0, std::optional<double> rtol,
                    std::optional<double> atol, const std::optional<std::string> &method,
                    std::optional<size_t> max_steps) const {
        std::vector<const char *> ids, sel;
        std::vector<double> values;
        if (constants)
            for (const auto &[id, v] : *constants) {
                ids.push_back(id.c_str());
                values.push_back(v);
            }
        if (selections)
            for (const auto &s : *selections) sel.push_back(s.c_str());
        // an explicit empty list selects nothing; a null pointer with count 0 means the states
        const char *none = nullptr;
        const char *const *sel_ptr = !selections ? nullptr : (sel.empty() ? &none : sel.data());
        if (max_steps && *max_steps == 0) throw nb::value_error("max_steps must be > 0");
        PktSimOptions o{t0, rtol.value_or(NAN), atol.value_or(NAN), method ? method->c_str() : nullptr,
                        max_steps.value_or(0)};
        const size_t rows = times.shape(0);
        const size_t cols = selections ? sel.size() : pkt_model_n_states(handle.get());
        auto out = std::make_unique<double[]>(rows * cols);
        PktStatus status;
        {
            nb::gil_scoped_release release;
            status = pkt_model_simulate(handle.get(), times.data(), rows, ids.data(), values.data(), ids.size(),
                                        sel_ptr, sel.size(), &o, out.get(), rows * cols);
        }
        check(status);
        double *data = out.release();
        nb::capsule owner(data, [](void *p) noexcept { delete[] static_cast<double *>(p); });
        return Matrix(data, {rows, cols}, owner);
    }
};

}  // namespace

NB_MODULE(phoskintime_core_nb, m) {
    static nb::exception<Error> core(m, "CoreError");
    static nb::exception<Error> unsupported(m, "UnsupportedError", core.ptr());
    static nb::exception<Error> invalid(m, "InvalidError", core.ptr());
    static nb::exception<Error> solve(m, "SolveFailedError", core.ptr());
    static nb::exception<Error> input(m, "InputError", core.ptr());
    nb::register_exception_translator([](const std::exception_ptr &p, void *) {
        try {
            std::rethrow_exception(p);
        } catch (const Error &e) {
            PyObject *type = e.status == PKT_UNSUPPORTED    ? unsupported.ptr()
                             : e.status == PKT_INVALID      ? invalid.ptr()
                             : e.status == PKT_SOLVE_FAILED ? solve.ptr()
                             : e.status == PKT_INPUT        ? input.ptr()
                                                            : core.ptr();
            PyErr_SetString(type, e.what());
        }
    });

    nb::class_<Model>(m, "Model")
        .def_static("from_json", &Model::from_json, "text"_a)
        .def_prop_ro("state_ids", &Model::state_ids)
        .def("simulate", &Model::simulate, "times"_a, nb::kw_only(), "constants"_a = nb::none(),
             "selections"_a = nb::none(), "t0"_a = 0.0, "rtol"_a = nb::none(), "atol"_a = nb::none(),
             "method"_a = nb::none(), "max_steps"_a = nb::none());
}
