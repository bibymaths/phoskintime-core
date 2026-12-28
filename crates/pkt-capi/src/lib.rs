//! C ABI of phoskintime-core (docs/NANOBIND_PLAN.md). Handles are opaque and freed by their `_free` function. A
//! fallible call returns a [`PktStatus`]; its message is [`pkt_last_error`] of the same thread. Output buffers are the
//! caller's. No panic crosses the boundary ([`PKT_PANIC`](PktStatus::PKT_PANIC)).

use pktcore::rk::Method;
use pktcore::{Compiled, CoreError, Model, SimOptions, StepControl};
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

/// What a call did; the error classes are those of the core's `CoreError`.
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
}

/// A compiled model (opaque). Immutable after loading: calls on one handle may run on several threads.
pub struct PktModel {
    compiled: Compiled,
    /// per position of a state array here: the state's index in `compiled`
    order: Vec<usize>,
    state_ids: Vec<CString>,
}

/// Simulation settings. A NaN tolerance, a null method and `max_steps = 0` keep the core's default.
#[repr(C)]
pub struct PktSimOptions {
    pub t0: f64,
    pub rtol: f64,
    pub atol: f64,
    pub method: *const c_char,
    pub max_steps: usize,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

struct Failure(PktStatus, String);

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

fn input(msg: impl Into<String>) -> Failure {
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
unsafe fn slice<'a, T>(p: *const T, n: usize, what: &str) -> Result<&'a [T], Failure> {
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

fn load(json: &str) -> Result<PktModel, Failure> {
    let model = Model::from_json(json)?;
    let compiled = Compiled::new(&model)?;
    let ns = compiled.n_states();
    let order: Vec<usize> = match &model.state_order {
        None => (0..ns).collect(),
        Some(names) => {
            let mut seen = vec![false; ns];
            let order: Vec<usize> = names
                .iter()
                .filter_map(|n| compiled.state_ids.iter().position(|s| s == n))
                .filter(|&i| !std::mem::replace(&mut seen[i], true))
                .collect();
            if order.len() != names.len() || order.len() != ns {
                return Err(CoreError::Invalid(format!("state_order must name each of the {ns} states once")).into());
            }
            order
        }
    };
    let state_ids =
        order.iter().map(|&i| CString::new(compiled.state_ids[i].as_str()).unwrap_or_default()).collect();
    Ok(PktModel { compiled, order, state_ids })
}

/// Compile a `phoskintime-core-model/1` document of `len` bytes (UTF-8). `*out` is the new handle, null on failure.
///
/// # Safety
/// `json` points to `len` bytes; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_from_json(json: *const u8, len: usize, out: *mut *mut PktModel) -> PktStatus {
    guard(|| {
        if out.is_null() {
            return Err(input("out is null"));
        }
        *out = std::ptr::null_mut();
        let text = std::str::from_utf8(slice(json, len, "json")?).map_err(|_| input("json is not UTF-8"))?;
        *out = Box::into_raw(Box::new(load(text)?));
        Ok(())
    })
}

/// Free a model; null is allowed.
///
/// # Safety
/// `model` is null or a handle of `pkt_model_from_json` not freed before, with no call on it running.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_free(model: *mut PktModel) {
    if !model.is_null() {
        drop(Box::from_raw(model));
    }
}

/// The number of states.
///
/// # Safety
/// `model` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_n_states(model: *const PktModel) -> usize {
    (&(*model).state_ids).len()
}

/// The id of state `i` (NUL-terminated, lives as long as the model); null when out of range.
///
/// # Safety
/// `model` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_state_id(model: *const PktModel, i: usize) -> *const c_char {
    (&(*model).state_ids).get(i).map_or(std::ptr::null(), |s| s.as_ptr())
}

/// Simulate one parameter set. `constant_ids[k] = constant_values[k]` override the model's constants;
/// `selections` null (with `n_selections = 0`) means the states in the model's order. `out` receives
/// `n_times * n_columns` values row-major, where `n_columns` is `n_selections` or the number of states; `out_len`
/// must be exactly that.
///
/// # Safety
/// `model` is a live handle; every pointer is valid for its count; `options` is null (defaults, t0 = 0) or valid.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_simulate(
    model: *const PktModel,
    times: *const f64,
    n_times: usize,
    constant_ids: *const *const c_char,
    constant_values: *const f64,
    n_constants: usize,
    selections: *const *const c_char,
    n_selections: usize,
    options: *const PktSimOptions,
    out: *mut f64,
    out_len: usize,
) -> PktStatus {
    guard(|| {
        let m = model.as_ref().ok_or_else(|| input("model is null"))?;
        let c = &m.compiled;
        let times = slice(times, n_times, "times")?;
        if let Some((i, v)) = times.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(input(format!("output time times[{i}] = {v} is not finite")));
        }

        let mut o = SimOptions { step_control: StepControl::Shared, ..SimOptions::default() };
        if let Some(s) = options.as_ref() {
            if !s.t0.is_finite() {
                return Err(input(format!("t0 = {} is not finite", s.t0)));
            }
            o.t0 = s.t0;
            if !s.rtol.is_nan() {
                o.rtol = s.rtol;
            }
            if !s.atol.is_nan() {
                o.atol = s.atol;
            }
            if !s.method.is_null() {
                let name = string(s.method, "method")?;
                o.method = Method::from_name(name).ok_or_else(|| {
                    let all: Vec<&str> = Method::ALL.iter().map(|m| m.name()).collect();
                    input(format!("unknown integration method '{name}' (one of {})", all.join(", ")))
                })?;
            }
            if s.max_steps != 0 {
                o.max_steps = s.max_steps;
            }
        }

        let selected: Vec<&str> = if selections.is_null() && n_selections == 0 {
            m.order.iter().map(|&i| c.state_ids[i].as_str()).collect()
        } else {
            slice(selections, n_selections, "selections")?
                .iter()
                .map(|&p| string(p, "selection"))
                .collect::<Result<_, _>>()?
        };
        if let Some(n) = selected.iter().find(|n| n.starts_with("__d_")) {
            return Err(input(format!("unknown selection '{n}': a simulation does not give rates (use rhs)")));
        }
        let registers = selected
            .iter()
            .map(|n| {
                c.reg_of(n)
                    .filter(|_| !(n.starts_with("__tan") || n.starts_with("__adj")))
                    .ok_or_else(|| input(format!("unknown selection '{n}' (a state, constant, assignment or reaction id)")))
            })
            .collect::<Result<Vec<u32>, _>>()?;

        let ids = slice(constant_ids, n_constants, "constant_ids")?;
        let values = slice(constant_values, n_constants, "constant_values")?;
        let consts: Option<Vec<[f64; 1]>> = if ids.is_empty() {
            None
        } else {
            let mut all: Vec<[f64; 1]> = c.const_default.iter().map(|&v| [v]).collect();
            for (&id, &v) in ids.iter().zip(values) {
                let name = string(id, "constant id")?;
                let i = c
                    .const_ids
                    .iter()
                    .position(|s| s == name)
                    .ok_or_else(|| input(format!("unknown constant '{name}'")))?;
                if !v.is_finite() {
                    return Err(input(format!("constant '{name}' = {v} is not finite")));
                }
                all[i] = [v];
            }
            Some(all)
        };

        if n_times.checked_mul(registers.len()) != Some(out_len) || (out.is_null() && out_len != 0) {
            return Err(input(format!("out has {out_len} values, expected {n_times} x {}", registers.len())));
        }
        let r = c.simulate_changes::<1>(consts.as_deref(), &Vec::new(), times, &registers, &o).map_err(|e| match e {
            CoreError::SolveFailed { reason, time, .. } => CoreError::SolveFailed { lane: None, reason, time },
            e => e,
        })?;
        for (k, v) in r.values.iter().flat_map(|row| row.iter()).enumerate().take(out_len) {
            out.add(k).write(v[0]);
        }
        Ok(())
    })
}
