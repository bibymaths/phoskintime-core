//! Ensemble simulation on a GPU (SOLVER_GAPS G-18, opt-in): many parameter sets of one model integrated at once,
//! one shader invocation per set, through wgpu compute (Vulkan, Metal, DX12 or GLES; a software device such as
//! Mesa's llvmpipe works too).
//!
//! - The model's assignments (in dependency order), reaction rates and rate rules are written as WGSL
//!   ([`wgsl`]); `piecewise` becomes `select`, comparisons and logic become booleans.
//! - Each invocation integrates its set with the Dormand-Prince 5(4) pair (FSAL), per-set step-size control
//!   (`err = rms(e / (atol + rtol max(|y|, |y_new|)))`, factor `0.9 err^(-1/5)` in [0.2, 5]), stopping at every
//!   output time. Single precision: WGSL on GLES and most devices has no f64, so tolerances below ~1e-6 are not
//!   meaningful. The model's breakpoints are stops too (no output there); past one the first rate is taken just to
//!   its right, where switches of time have flipped.
//! - The start states come from the CPU compiler ([`pkt_sim::solver::Compiled::initial_state_from`]): initial
//!   values and initial assignments as the core evaluates them.
//! - Refused: events, `delay()`, algebraic rules, a steady-state start, `factorial`.
//!
//! Explicit only (no Newton on the device): a stiff model takes many small steps. No speed is claimed; nothing was
//! measured.

use pkt_model::error::CoreError;
use pkt_model::expr::{Expr, Op};
use pkt_model::model::Model;
use std::collections::HashMap;
use std::fmt::Write as _;

/// Options of [`GpuEnsemble::simulate`].
#[derive(Debug, Clone, Copy)]
pub struct GpuOptions {
    /// start time
    pub t0: f64,
    /// relative tolerance (single precision: not below ~1e-6)
    pub rtol: f64,
    /// absolute tolerance
    pub atol: f64,
    /// the first step
    pub h0: f64,
    /// accepted and rejected steps per set before it fails
    pub max_steps: u32,
}

impl Default for GpuOptions {
    fn default() -> Self {
        GpuOptions { t0: 0.0, rtol: 1e-5, atol: 1e-8, h0: 1e-4, max_steps: 100_000 }
    }
}

/// Status of one set after [`GpuEnsemble::simulate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetStatus {
    /// every output reached
    Ok,
    /// `max_steps` exceeded (outputs from there on NaN)
    TooManySteps,
    /// the step fell below its minimum or the state is not finite (outputs from there on NaN)
    StepTooSmall,
}

/// Result of [`GpuEnsemble::simulate`].
#[derive(Debug, Clone)]
pub struct GpuResult {
    /// `values[set][time][selection]`
    pub values: Vec<Vec<Vec<f64>>>,
    /// per set
    pub status: Vec<SetStatus>,
}

/// Names the shader reads: constants and discrete variables (`c<i>`), states (`x<i>`), assignments (`a<i>`).
struct Names {
    map: HashMap<String, String>,
}

impl Names {
    fn sym(&self, s: &str) -> Result<String, CoreError> {
        if s == "time" {
            return Ok("t".into());
        }
        self.map.get(s).cloned().ok_or_else(|| CoreError::Input(format!("gpu: unknown symbol '{s}'")))
    }
}

fn lit(v: f64) -> Result<String, CoreError> {
    if !v.is_finite() {
        return Err(CoreError::unsupported("a number that is not finite", "gpu"));
    }
    let f = v as f32;
    let s = format!("{f:?}");
    let s = if s.contains('.') || s.contains('e') { s } else { format!("{s}.0") };
    Ok(if f < 0.0 { format!("({s})") } else { s })
}

/// `e` as an f32 WGSL expression.
fn num(e: &Expr, n: &Names) -> Result<String, CoreError> {
    Ok(match e {
        Expr::Num(v) => lit(*v)?,
        Expr::Sym(s) => n.sym(s)?,
        Expr::Op(op, a) => {
            let arg = |i: usize| -> Result<String, CoreError> {
                a.get(i).map(|x| num(x, n)).unwrap_or_else(|| Err(CoreError::Input(format!("gpu: {op:?} needs argument {i}"))))
            };
            let all = || -> Result<Vec<String>, CoreError> { a.iter().map(|x| num(x, n)).collect() };
            match op {
                Op::Add => {
                    if a.is_empty() {
                        "0.0".into()
                    } else {
                        format!("({})", all()?.join(" + "))
                    }
                }
                Op::Mul => {
                    if a.is_empty() {
                        "1.0".into()
                    } else {
                        format!("({})", all()?.join(" * "))
                    }
                }
                Op::Sub => {
                    if a.len() == 1 {
                        format!("(-{})", arg(0)?)
                    } else {
                        format!("({} - {})", arg(0)?, arg(1)?)
                    }
                }
                Op::Div => format!("({} / {})", arg(0)?, arg(1)?),
                Op::Neg => format!("(-{})", arg(0)?),
                Op::Pow => format!("pk_pow({}, {})", arg(0)?, arg(1)?),
                Op::Exp => format!("exp({})", arg(0)?),
                Op::Ln => format!("log({})", arg(0)?),
                Op::Log10 => format!("(log({}) * 0.4342944819032518)", arg(0)?),
                Op::Sqrt => format!("sqrt({})", arg(0)?),
                Op::Abs => format!("abs({})", arg(0)?),
                Op::Floor => format!("floor({})", arg(0)?),
                Op::Ceil => format!("ceil({})", arg(0)?),
                Op::Sin => format!("sin({})", arg(0)?),
                Op::Cos => format!("cos({})", arg(0)?),
                Op::Tan => format!("tan({})", arg(0)?),
                Op::Sinh => format!("sinh({})", arg(0)?),
                Op::Cosh => format!("cosh({})", arg(0)?),
                Op::Tanh => format!("tanh({})", arg(0)?),
                Op::Asin => format!("asin({})", arg(0)?),
                Op::Acos => format!("acos({})", arg(0)?),
                Op::Atan => format!("atan({})", arg(0)?),
                Op::Min | Op::Max => {
                    let f = if *op == Op::Min { "min" } else { "max" };
                    let v = all()?;
                    let mut it = v.into_iter();
                    let first = it.next().ok_or_else(|| CoreError::Input(format!("gpu: {f} of nothing")))?;
                    it.fold(first, |acc, x| format!("{f}({acc}, {x})"))
                }
                Op::Piecewise => {
                    // value, condition, ..., [otherwise]
                    let mut acc = if a.len() % 2 == 1 { num(&a[a.len() - 1], n)? } else { "pk_nan()".into() };
                    for i in (0..a.len() / 2).rev() {
                        acc = format!("select({acc}, {}, {})", num(&a[2 * i], n)?, boolean(&a[2 * i + 1], n)?);
                    }
                    acc
                }
                Op::Lt | Op::Leq | Op::Gt | Op::Geq | Op::Eq | Op::Neq | Op::And | Op::Or | Op::Xor | Op::Not => {
                    format!("select(0.0, 1.0, {})", boolean(e, n)?)
                }
                Op::Factorial => return Err(CoreError::unsupported("factorial on the GPU", "gpu")),
                Op::Delay => return Err(CoreError::unsupported("delay() on the GPU", "gpu")),
                #[allow(unreachable_patterns)]
                other => return Err(CoreError::unsupported(format!("{other:?} on the GPU"), "gpu")),
            }
        }
    })
}

/// `e` as a WGSL boolean.
fn boolean(e: &Expr, n: &Names) -> Result<String, CoreError> {
    let Expr::Op(op, a) = e else {
        return Ok(format!("({} != 0.0)", num(e, n)?));
    };
    let cmp = |s: &str| -> Result<String, CoreError> {
        if a.len() != 2 {
            return Err(CoreError::unsupported(format!("a comparison {s} of {} arguments on the GPU", a.len()), "gpu"));
        }
        Ok(format!("({} {s} {})", num(&a[0], n)?, num(&a[1], n)?))
    };
    let all = || -> Result<Vec<String>, CoreError> { a.iter().map(|x| boolean(x, n)).collect() };
    Ok(match op {
        Op::Lt => cmp("<")?,
        Op::Leq => cmp("<=")?,
        Op::Gt => cmp(">")?,
        Op::Geq => cmp(">=")?,
        Op::Eq => cmp("==")?,
        Op::Neq => cmp("!=")?,
        Op::And => {
            if a.is_empty() {
                "true".into()
            } else {
                format!("({})", all()?.join(" && "))
            }
        }
        Op::Or => {
            if a.is_empty() {
                "false".into()
            } else {
                format!("({})", all()?.join(" || "))
            }
        }
        Op::Xor => {
            let v = all()?;
            v.into_iter().fold("false".to_string(), |acc, x| format!("({acc} != {x})"))
        }
        Op::Not => format!("(!{})", boolean(&a[0], n)?),
        _ => format!("({} != 0.0)", num(e, n)?),
    })
}

fn reads(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Sym(s) => out.push(s.clone()),
        Expr::Op(_, a) => a.iter().for_each(|x| reads(x, out)),
        Expr::Num(_) => {}
    }
}

/// The assignments in an order where each comes after those it reads.
fn assignment_order(m: &Model) -> Result<Vec<usize>, CoreError> {
    let index: HashMap<&str, usize> = m.assignments.iter().enumerate().map(|(i, a)| (a.target.as_str(), i)).collect();
    let mut state = vec![0u8; m.assignments.len()];
    let mut order = vec![];
    fn visit(i: usize, m: &Model, index: &HashMap<&str, usize>, state: &mut [u8], order: &mut Vec<usize>) -> Result<(), CoreError> {
        match state[i] {
            2 => return Ok(()),
            1 => return Err(CoreError::Invalid(format!("assignments refer to each other in a cycle ({})", m.assignments[i].target))),
            _ => {}
        }
        state[i] = 1;
        let mut r = vec![];
        reads(&m.assignments[i].math, &mut r);
        for s in r {
            if let Some(&j) = index.get(s.as_str()) {
                visit(j, m, index, state, order)?;
            }
        }
        state[i] = 2;
        order.push(i);
        Ok(())
    }
    for i in 0..m.assignments.len() {
        visit(i, m, &index, &mut state, &mut order)?;
    }
    Ok(order)
}

fn refuse(m: &Model) -> Result<(), CoreError> {
    if !m.events.is_empty() {
        return Err(CoreError::unsupported("events on the GPU", "gpu"));
    }
    if !m.algebraic_rules.is_empty() {
        return Err(CoreError::unsupported("algebraic rules on the GPU", "gpu"));
    }
    if m.steady_state.is_some() {
        return Err(CoreError::unsupported("a steady-state start on the GPU", "gpu"));
    }
    if m.states.is_empty() {
        return Err(CoreError::Input("gpu: a model without states".into()));
    }
    Ok(())
}

/// The compute shader of `model` with the outputs `selections` (states, assignments, constants or `time`): see the
/// module documentation. Constants and discrete variables come in that order per set, then the states' start.
///
/// # Errors
///
/// [`CoreError::Unsupported`] for what the GPU path refuses; [`CoreError::Input`] for an unknown selection.
pub fn wgsl(model: &Model, selections: &[&str]) -> Result<String, CoreError> {
    refuse(model)?;
    let nc = model.constants.len() + model.discrete.len();
    let ns = model.states.len();
    let no = selections.len().max(1);
    let mut map = HashMap::new();
    for (i, c) in model.constants.iter().chain(&model.discrete).enumerate() {
        map.insert(c.id.clone(), format!("c{i}"));
    }
    for (i, s) in model.states.iter().enumerate() {
        map.insert(s.id.clone(), format!("x{i}"));
    }
    for (i, a) in model.assignments.iter().enumerate() {
        map.insert(a.target.clone(), format!("a{i}"));
    }
    let names = Names { map };
    let order = assignment_order(model)?;
    let state_index: HashMap<&str, usize> = model.states.iter().enumerate().map(|(i, s)| (s.id.as_str(), i)).collect();
    // the shared prologue of rhs and out: constants, states, assignments
    let mut pro = String::new();
    for i in 0..nc {
        let _ = writeln!(pro, "    let c{i} = consts[s * NC + {i}u];");
    }
    for i in 0..ns {
        let _ = writeln!(pro, "    let x{i} = y[{i}];");
    }
    for &i in &order {
        let _ = writeln!(pro, "    let a{i} = {};", num(&model.assignments[i].math, &names)?);
    }
    let mut body = String::new();
    for (k, r) in model.reactions.iter().enumerate() {
        let _ = writeln!(body, "    let v{k} = {};", num(&r.rate, &names)?);
        for (sp, c) in &r.stoichiometry {
            let i = *state_index.get(sp.as_str()).ok_or_else(|| CoreError::Input(format!("gpu: reaction {}: '{sp}' is no state", r.id)))?;
            if *c != 0.0 {
                let _ = writeln!(body, "    d[{i}] = d[{i}] + {} * v{k};", lit(*c)?);
            }
        }
    }
    for rr in &model.rate_rules {
        let i = *state_index.get(rr.target.as_str()).ok_or_else(|| CoreError::Input(format!("gpu: rate rule of '{}', no state", rr.target)))?;
        let _ = writeln!(body, "    d[{i}] = {};", num(&rr.math, &names)?);
    }
    let mut outs = String::new();
    for (j, sel) in selections.iter().enumerate() {
        let _ = writeln!(outs, "    o[{j}] = {};", names.sym(sel).map_err(|_| CoreError::Input(format!("gpu: unknown selection '{sel}'")))?);
    }
    let mut src = String::new();
    let _ = write!(
        src,
        r#"// generated by pkt-gpu
const NC: u32 = {ncu}u;
const NS: u32 = {ns}u;
const NO: u32 = {no}u;
struct Params {{ nsets: u32, ntimes: u32, max_steps: u32, nstops: u32, t0: f32, rtol: f32, atol: f32, h0: f32 }}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> consts: array<f32>;
@group(0) @binding(2) var<storage, read> y0s: array<f32>;
@group(0) @binding(3) var<storage, read> times: array<f32>;
@group(0) @binding(6) var<storage, read> slot: array<i32>;
@group(0) @binding(7) var<storage, read> brk: array<u32>;
@group(0) @binding(4) var<storage, read_write> outs: array<f32>;
@group(0) @binding(5) var<storage, read_write> status: array<u32>;

fn pk_nan() -> f32 {{ return bitcast<f32>(0x7fc00000u); }}
fn pk_pow(x: f32, y: f32) -> f32 {{
    if (y == 0.0) {{ return 1.0; }}
    if (y == round(y)) {{
        let a = pow(abs(x), y);
        if (x < 0.0 && abs(y % 2.0) == 1.0) {{ return -a; }}
        return a;
    }}
    return pow(x, y);
}}

fn rhs(t: f32, y: array<f32, NS>, s: u32) -> array<f32, NS> {{
{pro}    var d: array<f32, NS>;
{body}    return d;
}}

fn out(t: f32, y: array<f32, NS>, s: u32) -> array<f32, NO> {{
{pro}    var o: array<f32, NO>;
{outs}    return o;
}}

fn store(s: u32, j: u32, t: f32, y: array<f32, NS>) {{
    if (slot[j] < 0) {{ return; }}
    let o = out(t, y, s);
    for (var i = 0u; i < NO; i = i + 1u) {{ outs[(s * P.ntimes + u32(slot[j])) * NO + i] = o[i]; }}
}}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let s = gid.x;
    if (s >= P.nsets) {{ return; }}
    var y: array<f32, NS>;
    for (var i = 0u; i < NS; i = i + 1u) {{ y[i] = y0s[s * NS + i]; }}
    var t = P.t0;
    var h = P.h0;
    var steps = 0u;
    var st = 0u;
    var k1 = rhs(t, y, s);
    var j = 0u;
    loop {{
        if (j >= P.nstops) {{ break; }}
        let tout = times[j];
        loop {{
            if (t >= tout) {{ break; }}
            if (steps >= P.max_steps) {{ st = 1u; break; }}
            var hh = h;
            var last = false;
            if (t + hh >= tout) {{ hh = tout - t; last = true; }}
            var yt: array<f32, NS>;
            for (var i = 0u; i < NS; i = i + 1u) {{ yt[i] = y[i] + hh * (0.2 * k1[i]); }}
            let k2 = rhs(t + 0.2 * hh, yt, s);
            for (var i = 0u; i < NS; i = i + 1u) {{ yt[i] = y[i] + hh * (0.075 * k1[i] + 0.225 * k2[i]); }}
            let k3 = rhs(t + 0.3 * hh, yt, s);
            for (var i = 0u; i < NS; i = i + 1u) {{ yt[i] = y[i] + hh * (0.9777777777777777 * k1[i] - 3.7333333333333334 * k2[i] + 3.5555555555555554 * k3[i]); }}
            let k4 = rhs(t + 0.8 * hh, yt, s);
            for (var i = 0u; i < NS; i = i + 1u) {{ yt[i] = y[i] + hh * (2.9525986892242035 * k1[i] - 11.595793324188385 * k2[i] + 9.822892851699436 * k3[i] - 0.2908093278463649 * k4[i]); }}
            let k5 = rhs(t + 0.8888888888888888 * hh, yt, s);
            for (var i = 0u; i < NS; i = i + 1u) {{ yt[i] = y[i] + hh * (2.8462752525252526 * k1[i] - 10.757575757575758 * k2[i] + 8.906422717743473 * k3[i] + 0.2784090909090909 * k4[i] - 0.2735313036020583 * k5[i]); }}
            let k6 = rhs(t + hh, yt, s);
            var yn: array<f32, NS>;
            for (var i = 0u; i < NS; i = i + 1u) {{ yn[i] = y[i] + hh * (0.09114583333333333 * k1[i] + 0.44923629829290207 * k3[i] + 0.6510416666666666 * k4[i] - 0.322376179245283 * k5[i] + 0.13095238095238096 * k6[i]); }}
            let k7 = rhs(t + hh, yn, s);
            var e2 = 0.0;
            var finite = true;
            for (var i = 0u; i < NS; i = i + 1u) {{
                let e = hh * (0.0012326388888888888 * k1[i] - 0.0042527702905061394 * k3[i] + 0.03697916666666667 * k4[i] - 0.05086379716981132 * k5[i] + 0.0419047619047619 * k6[i] - 0.025 * k7[i]);
                let sc = P.atol + P.rtol * max(abs(y[i]), abs(yn[i]));
                e2 = e2 + (e / sc) * (e / sc);
                if (!(abs(yn[i]) < 3.0e38)) {{ finite = false; }}
            }}
            let err = sqrt(e2 / f32(NS));
            steps = steps + 1u;
            if (finite && err <= 1.0) {{
                if (last) {{ t = tout; }} else {{ t = t + hh; }}
                y = yn;
                k1 = k7;
                var fac = 5.0;
                if (err > 0.0) {{ fac = clamp(0.9 * pow(err, -0.2), 0.2, 5.0); }}
                if (!(last && fac < 1.0 && h > hh)) {{ h = hh * fac; }}
            }} else {{
                var fac = 0.2;
                if (finite && err > 0.0) {{ fac = clamp(0.9 * pow(err, -0.2), 0.2, 1.0); }}
                h = hh * fac;
                if (h < 1.0e-6 * max(abs(t), 1.0) * 1.0e-1) {{ st = 2u; break; }}
            }}
        }}
        if (st != 0u) {{ break; }}
        store(s, j, t, y);
        if (brk[j] != 0u) {{
            // past a breakpoint: the rates from its right (time-switches flip there)
            k1 = rhs(t + max(abs(t), 1.0) * 9.5367431640625e-7, y, s);
        }}
        j = j + 1u;
    }}
    loop {{
        if (j >= P.nstops) {{ break; }}
        if (slot[j] >= 0) {{
            for (var i = 0u; i < NO; i = i + 1u) {{ outs[(s * P.ntimes + u32(slot[j])) * NO + i] = pk_nan(); }}
        }}
        j = j + 1u;
    }}
    status[s] = st;
}}
"#,
        ncu = nc.max(1),
    );
    Ok(src)
}

/// A model compiled for the GPU with its outputs, and the device it runs on.
pub struct GpuEnsemble {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    compiled: pkt_sim::solver::Compiled,
    nc: usize,
    nk: usize,
    ns: usize,
    no: usize,
    discrete: Vec<f64>,
    breakpoints: Vec<f64>,
    info: String,
}

impl GpuEnsemble {
    /// Compile `model` for the outputs `selections` on the first adapter wgpu finds (environment variables such as
    /// `WGPU_BACKEND` choose one; see wgpu).
    ///
    /// # Errors
    ///
    /// [`wgsl`]'s; [`CoreError::Unsupported`] when no adapter or device is available or the shader is refused.
    pub fn new(model: &Model, selections: &[&str]) -> Result<Self, CoreError> {
        let src = wgsl(model, selections)?;
        let compiled = pkt_sim::solver::Compiled::new(model)?;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .map_err(|e| CoreError::unsupported(format!("no GPU adapter ({e})"), "gpu"))?;
        let ai = adapter.get_info();
        let info = format!("{} ({:?}, {:?})", ai.name, ai.backend, ai.device_type);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("pkt-gpu"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| CoreError::unsupported(format!("no GPU device ({e})"), "gpu"))?;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("pkt-gpu"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pkt-gpu"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(CoreError::unsupported(format!("the GPU refused the shader: {e}"), "gpu"));
        }
        let nk = model.constants.len();
        Ok(GpuEnsemble {
            device,
            queue,
            pipeline,
            compiled,
            nc: nk + model.discrete.len(),
            nk,
            ns: model.states.len(),
            no: selections.len().max(1),
            discrete: model.discrete.iter().map(|d| d.value.unwrap_or(0.0)).collect(),
            breakpoints: model.breakpoints.clone(),
            info,
        })
    }

    /// The adapter: name, backend, device type.
    pub fn adapter(&self) -> &str {
        &self.info
    }

    /// Simulate the sets `sets` (each the model's constants in order) at `times` (sorted, not before `o.t0`).
    ///
    /// # Errors
    ///
    /// [`CoreError::Input`] for a set of the wrong length or unsorted times; the start states' errors; a device
    /// error.
    pub fn simulate(&self, sets: &[Vec<f64>], times: &[f64], o: &GpuOptions) -> Result<GpuResult, CoreError> {
        use wgpu::util::DeviceExt;
        let n = sets.len();
        if n == 0 {
            return Ok(GpuResult { values: vec![], status: vec![] });
        }
        if times.windows(2).any(|p| p[1] < p[0]) || times.first().is_some_and(|&t| t < o.t0) {
            return Err(CoreError::Input("output times must be sorted and not before t0".into()));
        }
        let mut consts = Vec::with_capacity(n * self.nc.max(1));
        let mut y0 = Vec::with_capacity(n * self.ns);
        for (k, set) in sets.iter().enumerate() {
            if set.len() != self.nk {
                return Err(CoreError::Input(format!("set {k} has {} constants, the model {}", set.len(), self.nk)));
            }
            let lanes: Vec<[f64; 1]> = set.iter().map(|&v| [v]).collect();
            let start = self.compiled.initial_state_from::<1>(Some(&lanes), o.t0, None)?;
            consts.extend(set.iter().chain(&self.discrete).map(|&v| v as f32));
            if self.nc == 0 {
                consts.push(0.0);
            }
            y0.extend(start.iter().map(|v| v[0] as f32));
        }
        // the stops: the output times (their slot) and the model's breakpoints between t0 and the end (slot -1)
        let tend = times.last().copied().unwrap_or(o.t0);
        let mut stops: Vec<(f64, i32)> = times.iter().enumerate().map(|(k, &t)| (t, k as i32)).collect();
        stops.extend(self.breakpoints.iter().copied().filter(|&b| b > o.t0 && b < tend && !times.contains(&b)).map(|b| (b, -1)));
        stops.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(b.1.cmp(&a.1)));
        // a breakpoint (also one at an output time): the rates are taken again from its right
        let brks: Vec<u32> = if stops.is_empty() { vec![0] } else { stops.iter().map(|s| u32::from(self.breakpoints.contains(&s.0))).collect() };
        let ts: Vec<f32> = if stops.is_empty() { vec![0.0] } else { stops.iter().map(|s| s.0 as f32).collect() };
        let slots: Vec<i32> = if stops.is_empty() { vec![-1] } else { stops.iter().map(|s| s.1).collect() };
        let params: [u32; 8] = [
            n as u32,
            times.len() as u32,
            o.max_steps,
            stops.len() as u32,
            (o.t0 as f32).to_bits(),
            (o.rtol as f32).to_bits(),
            (o.atol as f32).to_bits(),
            (o.h0 as f32).to_bits(),
        ];
        let d = &self.device;
        let storage = wgpu::BufferUsages::STORAGE;
        let init = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytes, usage })
        };
        let pb = init("params", bytemuck::cast_slice(&params), wgpu::BufferUsages::UNIFORM);
        let cb = init("consts", bytemuck::cast_slice(&consts), storage);
        let yb = init("y0", bytemuck::cast_slice(&y0), storage);
        let tb = init("times", bytemuck::cast_slice(&ts), storage);
        let slb = init("slots", bytemuck::cast_slice(&slots), storage);
        let bkb = init("breakpoints", bytemuck::cast_slice(&brks), storage);
        let out_len = (n * times.len().max(1) * self.no) as u64 * 4;
        let st_len = n as u64 * 4;
        let ob = d.create_buffer(&wgpu::BufferDescriptor { label: Some("outs"), size: out_len, usage: storage | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let sb = d.create_buffer(&wgpu::BufferDescriptor { label: Some("status"), size: st_len, usage: storage | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read"),
            size: out_len + st_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = self.pipeline.get_bind_group_layout(0);
        let entries: Vec<wgpu::BindGroupEntry> = [&pb, &cb, &yb, &tb, &ob, &sb, &slb, &bkb]
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect();
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("pkt-gpu"), layout: &layout, entries: &entries });
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pkt-gpu") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pkt-gpu"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&ob, 0, &read, 0, out_len);
        enc.copy_buffer_to_buffer(&sb, 0, &read, out_len, st_len);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        read.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        d.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| CoreError::SolveFailed { lane: None, reason: format!("GPU: {e}"), time: o.t0 })?;
        rx.recv()
            .map_err(|e| CoreError::SolveFailed { lane: None, reason: format!("GPU: {e}"), time: o.t0 })?
            .map_err(|e| CoreError::SolveFailed { lane: None, reason: format!("GPU: {e}"), time: o.t0 })?;
        let view = read.get_mapped_range(..).map_err(|e| CoreError::SolveFailed { lane: None, reason: format!("GPU: {e:?}"), time: o.t0 })?;
        let raw: &[u8] = &view;
        let outs: &[f32] = bytemuck::cast_slice(&raw[..out_len as usize]);
        let st: &[u32] = bytemuck::cast_slice(&raw[out_len as usize..]);
        let nt = times.len();
        let values = (0..n)
            .map(|s| (0..nt).map(|j| (0..self.no).map(|i| f64::from(outs[(s * nt + j) * self.no + i])).collect()).collect())
            .collect();
        let status = st
            .iter()
            .map(|&v| match v {
                0 => SetStatus::Ok,
                1 => SetStatus::TooManySteps,
                _ => SetStatus::StepTooSmall,
            })
            .collect();
        drop(view);
        read.unmap();
        Ok(GpuResult { values, status })
    }
}
