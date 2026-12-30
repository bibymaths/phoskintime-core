//! C ABI of phoskintime-core (docs/NANOBIND_PLAN.md). Models and problems are opaque handles freed by their `_free`
//! function; a call takes its keyword arguments and gives its result as a [`PktValue`] tree (`value`). A fallible
//! function returns a [`PktStatus`]; its message is [`pkt_last_error`] of the same thread. Callbacks of long calls are
//! a [`PktControl`]. No panic crosses the boundary ([`PKT_PANIC`](PktStatus::PKT_PANIC)).

#[cfg(test)]
mod api_tests;
mod common;
mod control;
mod fit;
mod gsa;
mod laplace;
mod misc;
mod model;
mod problem;
mod profile;
mod scan;
mod sens;
mod standards;
mod typed;
mod value;

pub use control::{PktControl, PktFitEvent, PktFitEventKind};
pub use typed::{PktConstants, PktDensity, PktModelList, PktProblemArray, PktProblemList, PktProblemSizes, PktSimOptions, PktSimulate, PktStr};
// the C functions of the parts, for Rust callers (tests/abi.rs)
pub use model::{PktModel, pkt_model_free, pkt_model_from_json, pkt_model_from_sbml};
pub use problem::{PktProblem, pkt_problem_free, pkt_problem_from_file, pkt_problem_from_json, pkt_problem_from_petab};
pub use value::{PktKind, PktValue, pkt_value_array, pkt_value_bool, pkt_value_dict, pkt_value_f64, pkt_value_float, pkt_value_free, pkt_value_get_float, pkt_value_get_int, pkt_value_get_str, pkt_value_int, pkt_value_item, pkt_value_key, pkt_value_kind, pkt_value_len, pkt_value_list, pkt_value_model, pkt_value_none, pkt_value_push, pkt_value_set, pkt_value_str, pkt_value_tuple, pkt_value_uint};

use pktcore::CoreError;
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use value::{Args, Value};

/// What a call did. The first five are those of the core's `CoreError`; the others are the Python exceptions the
/// PyO3 bindings raised.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PktStatus {
    PKT_OK = 0,
    PKT_UNSUPPORTED = 1,
    PKT_INVALID = 2,
    PKT_SOLVE_FAILED = 3,
    PKT_INPUT = 4,
    PKT_PANIC = 5,
    PKT_TYPE_ERROR = 6,
    PKT_VALUE_ERROR = 7,
    /// `cancel()` returned true
    PKT_CANCELLED = 8,
    /// a callback raised: the caller has the exception
    PKT_CALLBACK = 9,
    PKT_OS_ERROR = 10,
    PKT_NOT_FOUND = 11,
    PKT_PERMISSION = 12,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

/// A failed call: its status and message.
#[derive(Debug)]
pub(crate) struct Failure(pub PktStatus, pub String);

impl From<CoreError> for Failure {
    fn from(e: CoreError) -> Self {
        let status = match e {
            CoreError::Unsupported { .. } => PktStatus::PKT_UNSUPPORTED,
            CoreError::Invalid(_) => PktStatus::PKT_INVALID,
            CoreError::SolveFailed { .. } => PktStatus::PKT_SOLVE_FAILED,
            CoreError::Input(_) => PktStatus::PKT_INPUT,
        };
        Failure(status, e.to_string())
    }
}

pub(crate) fn input(msg: impl Into<String>) -> Failure {
    CoreError::Input(msg.into()).into()
}

fn guard(f: impl FnOnce() -> Result<(), Failure>) -> PktStatus {
    let Failure(status, msg) = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => return PktStatus::PKT_OK,
        Ok(Err(e)) => e,
        Err(_) => Failure(PktStatus::PKT_PANIC, "internal error: a panic in the core".into()),
    };
    let msg = CString::new(msg.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|l| *l.borrow_mut() = msg);
    status
}

/// The message of the last failed call of this thread; valid until the thread's next failed call.
#[no_mangle]
pub extern "C" fn pkt_last_error() -> *const c_char {
    LAST_ERROR.with(|l| l.borrow().as_ptr())
}

/// # Safety
/// `p` is null with `n = 0`, or points to `n` values which live as long as the slice is used.
pub(crate) unsafe fn slice<'a, T>(p: *const T, n: usize, what: &str) -> Result<&'a [T], Failure> {
    match (p.is_null(), n) {
        (_, 0) => Ok(&[]),
        (true, _) => Err(input(format!("{what} is null"))),
        (false, _) => Ok(std::slice::from_raw_parts(p, n)),
    }
}

/// # Safety
/// `p` is null or a NUL-terminated string.
unsafe fn string<'a>(p: *const c_char, what: &str) -> Result<&'a str, Failure> {
    if p.is_null() {
        return Err(input(format!("{what} is null")));
    }
    CStr::from_ptr(p).to_str().map_err(|_| input(format!("{what} is not UTF-8")))
}

/// # Safety
/// `args` is null or a live dict value; `out` is writable.
unsafe fn run(
    args: *const PktValue,
    out: *mut *mut PktValue,
    f: impl FnOnce(Args) -> Result<Value, Failure>,
) -> PktStatus {
    guard(|| {
        if out.is_null() {
            return Err(input("out is null"));
        }
        *out = std::ptr::null_mut();
        let empty = Vec::new();
        let entries = match args.as_ref() {
            None => &empty,
            Some(PktValue(Value::Dict(d))) => d,
            Some(_) => return Err(input("args is not a dict")),
        };
        let v = f(Args(entries))?;
        *out = Box::into_raw(Box::new(PktValue(v)));
        Ok(())
    })
}

/// A method of a model (the Python method's name; properties too) with its keyword arguments.
///
/// # Safety
/// `model` is a live handle, `method` a C string, `args` null or a live dict, `control` null or valid, `out`
/// writable.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_call(
    model: *const PktModel,
    method: *const c_char,
    args: *const PktValue,
    control: *const PktControl,
    out: *mut *mut PktValue,
) -> PktStatus {
    let control = control::Control::of(control);
    run(args, out, |a| {
        let m = model.as_ref().ok_or_else(|| input("model is null"))?;
        let method = string(method, "method")?;
        match method {
            "sensitivities" => sens::sensitivities(m, &a),
            "adjoint_gradient" => sens::adjoint_gradient(m, &a),
            "design_rows" => sens::design_rows(m, &a),
            "scan" => scan::scan(m, &a, &control),
            _ => model::call(m, method, &a, &control),
        }
    })
}

/// A method of a problem (the Python method's name; properties too) with its keyword arguments.
///
/// # Safety
/// As `pkt_model_call`, with a live problem handle.
#[no_mangle]
pub unsafe extern "C" fn pkt_problem_call(
    problem: *const PktProblem,
    method: *const c_char,
    args: *const PktValue,
    control: *const PktControl,
    out: *mut *mut PktValue,
) -> PktStatus {
    let control = control::Control::of(control);
    run(args, out, |a| {
        let p = problem.as_ref().ok_or_else(|| input("problem is null"))?;
        match string(method, "method")? {
            "fit" => fit::fit(p, &a, &control),
            "fit_start" => fit::fit_start(p, &a, &control),
            "start_values" => fit::start_values_of(p, &a),
            "laplace" => laplace::laplace(p, &a),
            "posterior_json" => laplace::posterior_json(p, &a),
            "log_density" => laplace::log_density(p, &a, &control),
            "profile" => profile::profile(p, &a, &control),
            "laplace_draws" => sens::laplace_draws(p, &a),
            method => problem::call(p, method, &a),
        }
    })
}

/// A function of the module (`default_options`, `run_scenarios`, the `gsa_*`, ...).
///
/// # Safety
/// As `pkt_model_call`.
#[no_mangle]
pub unsafe extern "C" fn pkt_function_call(
    name: *const c_char,
    args: *const PktValue,
    control: *const PktControl,
    out: *mut *mut PktValue,
) -> PktStatus {
    let control = control::Control::of(control);
    run(args, out, |a| {
        let name = string(name, "name")?;
        match name {
            "run_scenarios" => scan::run_scenarios(&a, &control),
            "start_design" => fit::start_design(&a),
            "delta_band" => sens::delta_band(&a),
            "percentile_band" => sens::percentile_band(&a),
            n if n.starts_with("gsa_") => gsa::call(n, &a),
            n if n.starts_with("omex_") || n.starts_with("sedml_") => standards::call(n, &a),
            n => misc::call(n, &a),
        }
    })
}
