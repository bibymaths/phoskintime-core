// The module functions (crates/pkt-capi/src/misc.rs, gsa.rs, fit.rs, sens.rs, scan.rs).
#include "module.hpp"

namespace pkt {
namespace {

void define(nb::module_ &m, const char *name, const std::string &spec, const char *doc) {
    const Signature *sig = signature(name, spec.c_str());
    m.def(name, [sig](nb::args args, nb::kwargs kwargs) { return function(*sig, args, kwargs); }, doc);
}

}  // namespace

void register_functions(nb::module_ &m) {
    define(m, "default_options", "", "The fit defaults, which every keyword argument left out takes.");
    define(m, "method_names", "", "The names of the integration methods.");
    define(m, "optimizer_names", "", "The names of the fit optimizers.");
    define(m, "jit_enabled", "", "Whether the native code of the JIT is used.");
    define(m, "jit_available", "", "Whether the JIT is built in.");
    define(m, "set_jit", "on:bool", "Switch the JIT on or off for the whole process.");
    define(m, "libm_from_scale", "x:vec, scales:strs", "`x` on the scales `scales` to linear values with libm.");
    define(m, "libm_to_scale", "values:vec, scales:strs", "Linear `values` to x on the scales `scales` with libm.");
    define(m, "start_design",
           "lower:vec, upper:vec, start:vec, log:bools, n:u64, *, sampling:str='loguniform_lhs', seed:u64=0",
           "The start design of `Problem.start_values` on given bounds and start values.");
    define(m, "delta_band", "y:vec, jac:rows, cov:rows, *, level:f64=0.9, log_state:bool=True",
           "Method B's band of one curve: `(low, y, high)`.");
    define(m, "percentile_band", "curves:rows, *, level:f64=0.9", "Method A's band: `(low, median, high)`.");
    define(m, "run_scenarios",
           "jobs:jobs, *, threads:u64=0, rtol:f64?, atol:f64?, method:str?, max_steps:u64?, progress:callback?, "
           "cancel:callback?",
           "Simulate every job of `jobs` alone: a list of dicts.");
    define(m, "gsa_morris_sample", "d:u64, trajectories:u64, levels:u64, seed:u64, groups:usizes?", "");
    define(m, "gsa_morris_select", "cube:rows, points:u64, k:u64", "");
    define(m, "gsa_saltelli", "d:u64, n:u64, seed:u64?, second_order:bool, skip:u64, groups:usizes?", "");
    define(m, "gsa_fast_sample", "d:u64, n:u64, m:u64, seed:u64, phases:vec?", "");
    define(m, "gsa_lhs", "d:u64, n:u64, seed:u64", "");
    define(m, "gsa_random", "d:u64, n:u64, seed:u64", "");
    define(m, "gsa_sobol_indices",
           "y:rows, d:u64, second_order:bool, conf_level:f64, count:u64, seed:u64, given:usizes?", "");
    define(m, "gsa_morris_effects",
           "cube:rows, y:rows, levels:u64, conf_level:f64, count:u64, seed:u64, given:usizes?, groups:usizes?", "");
    define(m, "gsa_fast_indices", "y:rows, d:u64, m:u64, conf_level:f64, count:u64, seed:u64, given:usizes?", "");
    define(m, "bif_continue", "model:str, request:str",
           "Equilibrium continuation in one parameter, events per regime (`pkt_bif::api::continue_json`).");
    define(m, "bif_hybrid", "model:str, request:str", "A hybrid cycle through events (`pkt_bif::api::hybrid_json`).");
    define(m, "petab_v1_to_v2", "v1:str, out_dir:str",
           "Convert a PEtab v1 problem (its YAML file or folder) into a PEtab v2 problem in `out_dir`, as `petab`'s "
           "`petab1to2` writes it (without its linting); returns the v2 YAML file's path.");
    define(m, "sbml_write", "model:str, *, level:u64=3, version:u64=2, rest:vec?, metadata:str?",
           "The SBML document of a core model's JSON: `{text, left_out, warnings}` (see `phoskintime_core.sbml`).");
    define(m, "sbml_validate",
           "text:str, *, identifier:bool=True, general:bool=True, sbo:bool=True, mathml:bool=True, units:bool=True, "
           "strict_units:bool=True, overdetermined:bool=True, modeling_practice:bool=True",
           "The findings of the SBML validator: a list of `{id, severity, category, package, line, column, message}`.");
    define(m, "app_write", "app:str, models:str, out_dir:str",
           "Write a pktbundle/1 folder from an app declaration and model documents (`phoskintime_core.app`).");
    define(m, "app_read", "path:str", "The checked `bundle.json` of a pktbundle/1 folder.");
    define(m, "experiment_roundtrip", "simulation:str",
           "A sbmlsim 0.84 Simulation dictionary (JSON) read and written back by the core (`pkt_sbml::experiment`).");
    define(m, "omex_read", "path:str", "A COMBINE archive's manifest, unlisted files and metadata, as JSON.");
    define(m, "omex_extract", "path:str, out_dir:str", "Write every file of a COMBINE archive into `out_dir`.");
    define(m, "omex_write", "path:str, spec:str",
           "Write a COMBINE archive from a JSON spec (`phoskintime_core.omex.write`).");
    define(m, "sedml_read", "text:str", "A SED-ML L1V3/L1V4 document as JSON (`pkt_standards::sedml`).");
    define(m, "sedml_write", "document:str, *, version:u64?", "The SED-ML text of a document's JSON.");
    define(m, "sedml_run",
           "path:str, *, method:str?, rtol:f64?, atol:f64?, max_steps:u64?, keep_going:bool=False, out_dir:str?",
           "Run an OMEX archive or a SED-ML file: `{outputs, refused}` (`phoskintime_core.sedml.run`).");
    define(m, "report_escape", "text:str, language:str", "Text escaped for LaTeX or Typst.");
}

}  // namespace pkt
