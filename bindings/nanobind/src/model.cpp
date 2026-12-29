// The `Model` class (crates/pkt-capi/src/model.rs, sens.rs, scan.rs).
#include "methods.hpp"

namespace pkt {

const PktModel *model_handle(nb::handle model) { return nb::cast<const Model &>(model).handle.get(); }

namespace {

Model from_json(const std::string &text) {
    PktModel *raw = nullptr;
    PktStatus status;
    {
        nb::gil_scoped_release release;
        status = pkt_model_from_json(reinterpret_cast<const uint8_t *>(text.data()), text.size(), &raw);
    }
    if (status != PKT_OK) fail(status);  // the same thread as the call: the message is thread local
    Model m;
    m.handle.reset(raw);
    return m;
}

const char *const SIM = "rtol:f64?, atol:f64?, method:str?, max_steps:u64?";

}  // namespace

void register_model(nb::module_ &module) {
    nb::class_<Model> cls(module, "Model",
                          "A compiled model (`phoskintime-core-model/1`). Immutable and safe to share between threads; "
                          "constants are given per call.");
    from_json_method<Model, from_json>(cls, "Compile a model from its JSON text.");

    const Signature *sbml = signature("Model.from_sbml", "text:str, *, state_order:strs?, breakpoints:vec?");
    cls.def_static(
        "from_sbml",
        [sbml](nb::args args, nb::kwargs kwargs) {
            Control control;
            Value a = bind(*sbml, args, kwargs, control);
            std::string text = utf8(args.size() ? nb::handle(args[0]) : nb::handle(kwargs["text"]));
            PktModel *raw = nullptr;
            PktStatus status;
            {
                nb::gil_scoped_release release;
                status = pkt_model_from_sbml(reinterpret_cast<const uint8_t *>(text.data()), text.size(), a.get(), &raw);
            }
            if (status != PKT_OK) fail(status);
            Model m;
            m.handle.reset(raw);
            return m;
        },
        "Compile an SBML Level 3 document's text (the native reader, no libsbml).");

    property(cls, "json", "The model document's JSON text.");
    property(cls, "state_ids", "Ids of the states, in the order of every state array.");
    property(cls, "constant_ids", "Ids of the constants.");
    property(cls, "reaction_ids", "Ids of the reactions.");
    property(cls, "constants", "The model's constants as a new dict.");

    const Signature *repr = signature("repr", "");
    cls.def("__repr__", [repr](const Model &m) {
        return call(m, *repr, "repr", nb::tuple(), nb::dict());
    });
    cls.def("__reduce__", [](nb::handle self) {
        return nb::make_tuple(self.type().attr("from_json"), nb::make_tuple(self.attr("json")));
    });

    const std::string sim = SIM;
    method(cls, "simulate",
           ("times:vec, *, constants:map?, changes:changes=[], y0:vec?, selections:strs?, t0:f64=0.0, " + sim +
            ", step_control:str='shared'")
               .c_str(),
           "The selections at `times`, `(len(times), len(selections))`.");
    method(cls, "simulate_batch",
           ("times:vec, constant_sets:sets, *, changes:changes=[], y0s:rows?, selections:strs?, t0:f64=0.0, "
            "lanes:u64=4, step_control:str='shared', threads:u64=0, " +
            sim)
               .c_str(),
           "`simulate` of many sets: `(values, errors)`.");
    method(cls, "rhs", "t:f64, y:vec, *, constants:map?", "dy/dt at `(t, y)`, in state order.");
    method(cls, "values", "t:f64, y:vec, ids:strs, *, constants:map?", "The values of `ids` at `(t, y)`.");
    method(cls, "state_jacobian", "t:f64, y:vec, *, constants:map?", "df_i/dy_j at `(t, y)`.");
    method(cls, "steady_state",
           "t0:f64, guess:vec?, *, constants:map?, tol:f64=1e-8, max_time:f64?, wall_time:f64?, cancel:callback?",
           "The rest state under the model held at `t0`, as a dict.");
    method(cls, "rest_report", "t:f64, y:vec, *, constants:map?", "How close `y` is to rest at time `t`.");
    method(cls, "initial_state", "t0:f64, *, constants:map?", "The states at `t0` before any integration.");
    method(cls, "sensitivities",
           ("times:vec, parameters:strs, *, selections:strs?, constants:map?, changes:changes=[], y0:vec?, t0:f64=0.0, "
            "log_parameters:bool=False, lanes:u64=4, " +
            sim)
               .c_str(),
           "Outputs and their derivatives with respect to `parameters`: `(values, jac)`.");
    method(cls, "design_rows",
           ("rows:design, parameters:strs, *, constants:map?, changes:changes=[], y0:vec?, t0:f64=0.0, "
            "log_parameters:bool=True, fold_change:f64?, log_values:bool=False, floor:f64=0.0, lanes:u64=4, " +
            sim)
               .c_str(),
           "Values and derivatives of design rows `(output, time)`.");
    method(cls, "scan",
           ("samples:rows, names:strs, times:vec, *, constants:map?, changes:changes=[], "
            "sample_changes:sample_changes?, selections:strs?, keep:strs?, t0:f64=0.0, lanes:u64=0, threads:u64=0, "
            "reductions:strs=[], pooled:strs=[], keep_trajectories:bool=True, quantiles:vec?, "
            "step_control:str='shared', " +
            sim + ", progress:callback?, cancel:callback?")
               .c_str(),
           "Simulate many samples of this model (see crates/pkt-capi/src/scan.rs).");
}

}  // namespace pkt
