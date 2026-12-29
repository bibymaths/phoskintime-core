//! Typed entries for the small, frequent calls: plain C arguments and caller-owned output buffers instead of a
//! [`PktValue`](crate::PktValue) tree. Each gives the bits of the call of the same name through `pkt_model_call` /
//! `pkt_problem_call`; calls with rarer options (`changes`) stay there.
//!
//! Input arrays are copied before they are used: the caller releases Python's GIL around these calls, so its buffers
//! may be written to meanwhile.

use crate::common::{check_x, SimArgs};
use crate::control::{Control, PktControl};
use crate::laplace::Hook;
use crate::problem::{scale_name, PktProblem};
use crate::{guard, input, slice, Failure, PktModel, PktStatus};
use pktcore::StepControl;
use pktcore::density::{log_density_with, DensityOptions, DensityValue};
use pktcore::SimOptions;

/// A string: `len` bytes of UTF-8 at `ptr`; a null `ptr` is "not given".
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PktStr {
    pub ptr: *const u8,
    pub len: usize,
}

impl PktStr {
    const NONE: PktStr = PktStr { ptr: std::ptr::null(), len: 0 };

    fn of(s: &str) -> PktStr {
        PktStr { ptr: s.as_ptr(), len: s.len() }
    }

    unsafe fn get<'a>(self) -> Result<Option<&'a str>, Failure> {
        if self.ptr.is_null() {
            return Ok(None);
        }
        let b = slice(self.ptr, self.len, "a string")?;
        std::str::from_utf8(b).map(Some).map_err(|_| input("a string is not UTF-8"))
    }
}

/// The simulation settings of a call; a null pointer keeps the default.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PktSimOptions {
    pub rtol: *const f64,
    pub atol: *const f64,
    pub newton_tol: *const f64,
    pub max_steps: *const u64,
    pub method: PktStr,
}

impl PktSimOptions {
    unsafe fn args(&self) -> Result<SimArgs, Failure> {
        Ok(SimArgs {
            rtol: self.rtol.as_ref().copied(),
            atol: self.atol.as_ref().copied(),
            method: self.method.get()?.map(str::to_string),
            max_steps: self.max_steps.as_ref().map(|&n| n as usize),
            newton_tol: self.newton_tol.as_ref().copied(),
        })
    }
}

/// Constant values by id; a null `ids` is "not given".
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PktConstants {
    pub ids: *const PktStr,
    pub values: *const f64,
    pub n: usize,
}

impl PktConstants {
    unsafe fn get(&self) -> Result<Option<Vec<(String, f64)>>, Failure> {
        if self.ids.is_null() {
            return Ok(None);
        }
        let ids = slice(self.ids, self.n, "constant ids")?;
        let values = slice(self.values, self.n, "constant values")?;
        ids.iter()
            .zip(values)
            .map(|(id, &v)| Ok((id.get()?.ok_or_else(|| input("a constant id is null"))?.to_string(), v)))
            .collect::<Result<_, Failure>>()
            .map(Some)
    }
}

/// The arguments of `simulate` without `changes`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PktSimulate {
    pub times: *const f64,
    pub n_times: usize,
    /// null: the model's initial values
    pub y0: *const f64,
    pub n_y0: usize,
    /// null: every state
    pub selections: *const PktStr,
    pub n_selections: usize,
    pub constants: PktConstants,
    pub t0: f64,
    /// not given: `shared`
    pub step_control: PktStr,
    pub options: PktSimOptions,
}

unsafe fn output<'a>(p: *mut f64, len: usize, want: usize) -> Result<&'a mut [f64], Failure> {
    if len != want {
        return Err(input(format!("the output buffer has {len} values, the result {want}")));
    }
    if want == 0 {
        return Ok(&mut []);
    }
    if p.is_null() {
        return Err(input("the output buffer is null"));
    }
    Ok(std::slice::from_raw_parts_mut(p, len))
}

/// `Model.simulate`: `out` gets `n_times * n_selections` values (row-major), `n_selections` being the number of
/// states without `selections`.
///
/// # Safety
/// `model` is a live handle, `args` valid with its arrays, `out` points to `out_len` writable values.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_simulate(
    model: *const PktModel,
    args: *const PktSimulate,
    out: *mut f64,
    out_len: usize,
) -> PktStatus {
    guard(|| {
        let m = model.as_ref().ok_or_else(|| input("model is null"))?;
        let a = args.as_ref().ok_or_else(|| input("args is null"))?;
        let step_control = crate::model::step_control_of(a.step_control.get()?.unwrap_or("shared"))?;
        let times = slice(a.times, a.n_times, "times")?.to_vec();
        let sel = if a.selections.is_null() {
            m.state_ids()
        } else {
            slice(a.selections, a.n_selections, "selections")?
                .iter()
                .map(|s| Ok(s.get()?.ok_or_else(|| input("a selection is null"))?.to_string()))
                .collect::<Result<Vec<_>, Failure>>()?
        };
        let constants = a.constants.get()?;
        let y0 = if a.y0.is_null() { None } else { Some(slice(a.y0, a.n_y0, "y0")?.to_vec()) };
        let (o, reg) = m.run_settings(&a.options.args()?, a.t0, step_control, &times, &sel)?;
        let c = m.consts(constants.as_deref())?;
        let values = m.run_one(c.as_deref(), &Default::default(), y0.as_deref(), &times, &reg, &o)?;
        output(out, out_len, values.len())?.copy_from_slice(&values);
        Ok(())
    })
}

/// `Model.rhs`: dy/dt at `(t, y)`; `out` gets one value per state.
///
/// # Safety
/// As `pkt_model_simulate`; `y` points to `n_y` values.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_rhs(
    model: *const PktModel,
    t: f64,
    y: *const f64,
    n_y: usize,
    constants: *const PktConstants,
    out: *mut f64,
    out_len: usize,
) -> PktStatus {
    guard(|| {
        let m = model.as_ref().ok_or_else(|| input("model is null"))?;
        let y = slice(y, n_y, "y")?.to_vec();
        let constants = match constants.as_ref() {
            None => None,
            Some(c) => c.get()?,
        };
        let (co, y) = m.point(t, &y, constants.as_deref())?;
        let dy = m.states_out(&m.compiled.rhs::<1>(co.as_deref(), 0.0, t, &y)?);
        output(out, out_len, dy.len())?.copy_from_slice(&dy);
        Ok(())
    })
}

/// The lists of strings of a model; `PKT_JSON` is the one string of its document.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PktModelList {
    PKT_MODEL_JSON = 0,
    PKT_MODEL_STATE_IDS = 1,
    PKT_MODEL_CONSTANT_IDS = 2,
    PKT_MODEL_REACTION_IDS = 3,
}

/// The number of items of a list.
///
/// # Safety
/// `model` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_len(model: *const PktModel, list: PktModelList) -> usize {
    let Some(m) = model.as_ref() else { return 0 };
    match list {
        PktModelList::PKT_MODEL_JSON => 1,
        PktModelList::PKT_MODEL_STATE_IDS => m.order.len(),
        PktModelList::PKT_MODEL_CONSTANT_IDS => m.compiled.const_ids.len(),
        PktModelList::PKT_MODEL_REACTION_IDS => m.compiled.reaction_ids.len(),
    }
}

/// Item `i` of a list, valid while the model lives; not given when out of range.
///
/// # Safety
/// `model` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_item(model: *const PktModel, list: PktModelList, i: usize) -> PktStr {
    let Some(m) = model.as_ref() else { return PktStr::NONE };
    let item = match list {
        PktModelList::PKT_MODEL_JSON => (i == 0).then_some(&m.source),
        PktModelList::PKT_MODEL_STATE_IDS => m.order.get(i).and_then(|&k| m.compiled.state_ids.get(k)),
        PktModelList::PKT_MODEL_CONSTANT_IDS => m.compiled.const_ids.get(i),
        PktModelList::PKT_MODEL_REACTION_IDS => m.compiled.reaction_ids.get(i),
    };
    item.map_or(PktStr::NONE, |s| PktStr::of(s))
}

/// The default value of constant `i` (NaN out of range).
///
/// # Safety
/// `model` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_constant(model: *const PktModel, i: usize) -> f64 {
    model.as_ref().and_then(|m| m.compiled.const_default.get(i).copied()).unwrap_or(f64::NAN)
}

/// The lists of strings of a problem; `PKT_PROBLEM_JSON` is the one string of its document.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PktProblemList {
    PKT_PROBLEM_JSON = 0,
    PKT_PARAMETER_IDS = 1,
    PKT_PARAMETER_SCALES = 2,
    PKT_TABLE_IDS = 3,
    PKT_OBSERVABLE_IDS = 4,
    PKT_STATE_IDS = 5,
}

/// The number of items of a list.
///
/// # Safety
/// `problem` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn pkt_problem_len(problem: *const PktProblem, list: PktProblemList) -> usize {
    let Some(h) = problem.as_ref() else { return 0 };
    let p = &h.problem;
    match list {
        PktProblemList::PKT_PROBLEM_JSON => 1,
        PktProblemList::PKT_PARAMETER_IDS | PktProblemList::PKT_PARAMETER_SCALES => p.est.len(),
        PktProblemList::PKT_TABLE_IDS => p.params.len(),
        PktProblemList::PKT_OBSERVABLE_IDS => p.observable_ids().len(),
        PktProblemList::PKT_STATE_IDS => p.compiled.state_ids.len(),
    }
}

/// Item `i` of a list, valid while the problem lives; not given when out of range.
///
/// # Safety
/// `problem` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn pkt_problem_item(problem: *const PktProblem, list: PktProblemList, i: usize) -> PktStr {
    let Some(h) = problem.as_ref() else { return PktStr::NONE };
    let p = &h.problem;
    let item: Option<&str> = match list {
        PktProblemList::PKT_PROBLEM_JSON => (i == 0).then_some(h.source.as_str()),
        PktProblemList::PKT_PARAMETER_IDS => p.est.get(i).map(|&k| p.params[k].id.as_str()),
        PktProblemList::PKT_PARAMETER_SCALES => p.est.get(i).map(|&k| scale_name(p.params[k].scale)),
        PktProblemList::PKT_TABLE_IDS => p.params.get(i).map(|q| q.id.as_str()),
        PktProblemList::PKT_OBSERVABLE_IDS => p.observable_ids().get(i).map(|s| s.as_str()),
        PktProblemList::PKT_STATE_IDS => p.compiled.state_ids.get(i).map(|s| s.as_str()),
    };
    item.map_or(PktStr::NONE, PktStr::of)
}

/// The counts of a problem.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PktProblemSizes {
    pub n_x: usize,
    pub n_residuals: usize,
    pub n_scale_rows: usize,
    pub n_measurements: usize,
    pub t0: f64,
}

/// # Safety
/// `problem` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn pkt_problem_sizes(problem: *const PktProblem) -> PktProblemSizes {
    let Some(h) = problem.as_ref() else { return PktProblemSizes::default() };
    let p = &h.problem;
    PktProblemSizes {
        n_x: p.n_x(),
        n_residuals: p.n_residuals(),
        n_scale_rows: p.n_scale_rows(),
        n_measurements: p.n_measurements(),
        t0: p.t0,
    }
}

/// The arrays of a problem, one value per estimated parameter.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PktProblemArray {
    PKT_X_NOMINAL = 0,
    PKT_LOWER = 1,
    PKT_UPPER = 2,
    PKT_LOWER_LINEAR = 3,
    PKT_UPPER_LINEAR = 4,
    PKT_NOMINAL_LINEAR = 5,
}

/// # Safety
/// `problem` is a live handle, `out` points to `out_len` writable values (`n_x` of them).
#[no_mangle]
pub unsafe extern "C" fn pkt_problem_array(
    problem: *const PktProblem,
    array: PktProblemArray,
    out: *mut f64,
    out_len: usize,
) -> PktStatus {
    guard(|| {
        let h = problem.as_ref().ok_or_else(|| input("problem is null"))?;
        let p = &h.problem;
        let linear = |k: usize| h.linear.iter().map(|v| v[k]).collect::<Vec<_>>();
        let v = match array {
            PktProblemArray::PKT_X_NOMINAL => p.x_nominal(),
            PktProblemArray::PKT_LOWER => p.bounds().0,
            PktProblemArray::PKT_UPPER => p.bounds().1,
            PktProblemArray::PKT_LOWER_LINEAR => linear(0),
            PktProblemArray::PKT_UPPER_LINEAR => linear(1),
            PktProblemArray::PKT_NOMINAL_LINEAR => linear(2),
        };
        output(out, out_len, v.len())?.copy_from_slice(&v);
        Ok(())
    })
}

/// The residuals and/or the Jacobian at x (`residuals`, `jacobian`, `residuals_and_jacobian`): a null output is not
/// wanted. `r` gets `n_residuals` values, `j` `n_residuals * n_x` (row-major).
///
/// # Safety
/// `problem` is a live handle, `x` points to `n_x` values, `options` is valid, `r` and `j` are null or point to as
/// many writable values as their lengths.
#[no_mangle]
pub unsafe extern "C" fn pkt_problem_residuals(
    problem: *const PktProblem,
    x: *const f64,
    n_x: usize,
    options: *const PktSimOptions,
    r: *mut f64,
    n_r: usize,
    j: *mut f64,
    n_j: usize,
) -> PktStatus {
    guard(|| {
        let h = problem.as_ref().ok_or_else(|| input("problem is null"))?;
        let p = &h.problem;
        let x = slice(x, n_x, "x")?.to_vec();
        let o = options.as_ref().ok_or_else(|| input("options is null"))?.args()?.options()?;
        check_x(p, &x, "x")?;
        let residuals = if j.is_null() {
            p.evaluate(&x, &o)?.residuals
        } else {
            let (e, jac) = p.jacobian_auto(&x, &o)?;
            output(j, n_j, jac.len())?.copy_from_slice(&jac);
            e.residuals
        };
        if !r.is_null() {
            output(r, n_r, residuals.len())?.copy_from_slice(&residuals);
        }
        Ok(())
    })
}

/// The arguments of `log_density` but the rows and the callbacks.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PktDensity {
    /// not given: `nll`
    pub value: PktStr,
    pub bounds: bool,
    pub threads: u64,
    pub lanes: u64,
    /// not given: `shared`
    pub step_control: PktStr,
    pub options: PktSimOptions,
}

/// `Problem.log_density` of the `n_rows` rows of `n_cols` values at `xs`; `out` gets one value per row.
///
/// # Safety
/// `problem` is a live handle, `xs` points to `n_rows * n_cols` values, `args` is valid, `control` null or valid,
/// `out` points to `out_len` writable values.
#[no_mangle]
pub unsafe extern "C" fn pkt_problem_log_density(
    problem: *const PktProblem,
    xs: *const f64,
    n_rows: usize,
    n_cols: usize,
    args: *const PktDensity,
    control: *const PktControl,
    out: *mut f64,
    out_len: usize,
) -> PktStatus {
    let control = Control::of(control);
    guard(|| {
        let h = problem.as_ref().ok_or_else(|| input("problem is null"))?;
        let a = args.as_ref().ok_or_else(|| input("args is null"))?;
        let mut sim: SimOptions = a.options.args()?.options()?;
        let step_control = a.step_control.get()?.unwrap_or("shared");
        sim.step_control = StepControl::from_name(step_control)
            .ok_or_else(|| input(format!("step_control must be 'per_lane' or 'shared', not '{step_control}'")))?;
        let value = a.value.get()?.unwrap_or("nll");
        let value =
            DensityValue::from_name(value).ok_or_else(|| input(format!("value must be 'nll' or 'cost', not '{value}'")))?;
        let o = DensityOptions { sim, lanes: a.lanes as usize, threads: a.threads as usize, value, bounds: a.bounds };
        let len = n_rows.checked_mul(n_cols).ok_or_else(|| input("xs is too large"))?;
        let flat = slice(xs, len, "xs")?;
        let xs: Vec<Vec<f64>> = (0..n_rows).map(|k| flat[k * n_cols..(k + 1) * n_cols].to_vec()).collect();
        let r = log_density_with(&h.problem, &xs, &o, &Hook(&control))?;
        control.raised()?;
        let r = r.ok_or_else(|| control.failure())?;
        output(out, out_len, r.len())?.copy_from_slice(&r);
        Ok(())
    })
}
