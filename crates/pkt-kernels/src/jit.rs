//! Native code for the tapes (the `jit` feature, x86-64 only; never on wasm32): the one-lane tapes compiled with
//! Cranelift ([`compile`], below), and AVX2 code for 8 and 16 lanes written directly ([`compile_wide`],
//! `jit_wide.rs`), each the same bits as its interpreter.
//!
//! One lane:
//! A tape is compiled once (per model) into one or more functions `f(r: *mut f64)` over the same register file the
//! interpreter uses (`[[f64; 1]]`, register `k` at `r + 8 k`). The code is the interpreter's, instruction by
//! instruction, so the bits are the interpreter's (`lanes::eval::<1>`, the reference; `tests/jit.rs` compares them):
//!
//! - `Copy`, `Add`, `Sub`, `Mul`, `Div`, `Neg`: the IEEE operations themselves (`movsd`, `addsd`, `subsd`, `mulsd`,
//!   `divsd`, sign flip). Cranelift forms a fused multiply-add only from its explicit `fma` instruction, which is
//!   never emitted, and the code is generated at `opt_level = none` (no mid-end rewrites).
//! - `Abs`, `Sign`, `Not`, `Min`, `Max`, the comparisons, `And`, `Or`, `Xor`, `Select`: compares and selects that
//!   give [`apply`](crate::tape::apply)'s results, NaN, infinities and signed zeros included (Min and Max as
//!   `<=` / `>=` with the canonical NaN, never x86's minsd/maxsd).
//! - the transcendental functions, `Pow`, `Floor`, `Ceil`, `Sqrt`: a call of an `extern "C"` shim that runs
//!   [`apply`](crate::tape::apply) on that operation, the function the interpreter calls (`libm`), so NaN,
//!   infinities and signed zeros come out as there.
//! - memory: every instruction stores its result into its destination register, as the interpreter does. Within
//!   a chunk, a register written (or read) by one of the last [`WINDOW`] instructions is taken from the SSA value
//!   instead of reloaded; values are not carried across a shim call (the call clobbers every vector register, so
//!   they would be spilled), and a read after a write in the same tape sees the new value (the map is updated at
//!   every write), as in the sequential interpreter.
//!
//! - operand order: x86 returns the first operand's NaN when both are NaN, and Cranelift swaps the operands of an
//!   addition or multiplication whose left operand is a load it can fold. The loads are emitted so that it never
//!   can (see `emit`), so the operands stay in the interpreter's order and even NaN payloads and signs agree with
//!   the interpreter's (`tests/jit.rs` requires the same bits; the lane kernels' contract, `lanes`, asks less: a
//!   NaN where the reference has one).
//!
//! Safety: the register indices of a tape are known when it is compiled; the code records the size of register
//! file it needs and [`Code::run`] checks the file it is given against it, so the code never reads or writes
//! outside it. The shims touch no memory. The code lives as long as any [`Code`] that points into it (an `Arc` of
//! the module), and the module is not used after its functions are finalised, so the code can be shared and
//! called from any number of threads.
//!
//! Switch: [`enabled`] (on where the feature is built, unless `PKTCORE_JIT=0` is set; [`set_enabled`] for tests).

use crate::tape::Tape;
use std::sync::atomic::{AtomicU8, Ordering};

/// The JIT is built in (the `jit` feature on x86-64).
pub const AVAILABLE: bool = cfg!(all(feature = "jit", target_arch = "x86_64"));

static SWITCH: AtomicU8 = AtomicU8::new(0); // 0 unknown, 1 off, 2 on

/// Whether tapes are compiled and their native code used: [`AVAILABLE`], and not switched off (by
/// [`set_enabled`], or by the environment variable `PKTCORE_JIT` set to `0`, `off`, `false` or `no` before the first
/// query).
#[inline(always)]
pub fn enabled() -> bool {
    if !AVAILABLE {
        return false;
    }
    // on, the common state, with one comparison; off or not yet read out of line
    let s = SWITCH.load(Ordering::Relaxed);
    if s == 2 {
        true
    } else {
        not_on(s)
    }
}

#[cold]
#[inline(never)]
fn not_on(s: u8) -> bool {
    match s {
        1 => false,
        _ => from_env(),
    }
}

/// The switch from `PKTCORE_JIT`, at the first query.
#[cold]
#[inline(never)]
fn from_env() -> bool {
    let off = std::env::var("PKTCORE_JIT")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
        .unwrap_or(false);
    // only if still unknown: a `set_enabled` that ran meanwhile wins
    match SWITCH.compare_exchange(0, if off { 1 } else { 2 }, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => !off,
        Err(now) => now == 2,
    }
}

/// Switch the JIT on or off for the whole process (models compiled while it is off get no native code; tapes with
/// code fall back to the interpreter while it is off).
pub fn set_enabled(on: bool) {
    SWITCH.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// What one [`compile`] did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Stats {
    /// tapes given with at least one instruction (each got code)
    pub tapes: usize,
    /// native functions (a long tape is split into chunks of [`CHUNK`] instructions)
    pub functions: usize,
    /// tape instructions compiled
    pub instructions: usize,
    /// bytes of machine code
    pub code_bytes: usize,
    /// wall time of the compilation, seconds
    pub secs: f64,
}

/// Instructions per native function: longer tapes are split (register allocation and compile time stay linear).
pub const CHUNK: usize = 2048;

/// A register written or read by one of the last `WINDOW` instructions of a chunk is forwarded in SSA instead of
/// reloaded (a short window keeps the live values within the vector registers).
pub const WINDOW: usize = 12;

#[cfg(all(feature = "jit", target_arch = "x86_64"))]
pub use imp::Code;
#[cfg(all(feature = "jit", target_arch = "x86_64"))]
pub use wide::WideCode;

#[cfg(all(feature = "jit", target_arch = "x86_64"))]
#[path = "jit_wide.rs"]
mod wide;

/// Machine code of one tape on 8 or 16 lanes (without the `jit` feature: never made).
#[cfg(not(all(feature = "jit", target_arch = "x86_64")))]
#[derive(Clone)]
pub struct WideCode(());

#[cfg(not(all(feature = "jit", target_arch = "x86_64")))]
impl WideCode {
    /// Never called (no code exists without the feature).
    ///
    /// # Safety
    /// None needed: it panics.
    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) unsafe fn run_unchecked<const W: usize>(&self, _r: &mut [[f64; W]]) {
        unreachable!("no JIT in this build")
    }
}

/// Lane counts [`compile_wide`] makes code for, in the order of `Tape`'s slots.
pub const WIDE_LANES: [usize; 2] = [8, 16];

/// Native code of one tape (without the `jit` feature: never made).
#[cfg(not(all(feature = "jit", target_arch = "x86_64")))]
#[derive(Clone)]
pub struct Code(());

#[cfg(not(all(feature = "jit", target_arch = "x86_64")))]
impl Code {
    /// Never called (no code exists without the feature).
    #[inline(always)]
    pub fn run(&self, _r: &mut [[f64; 1]]) {
        unreachable!("no JIT in this build")
    }
    /// Never called (no code exists without the feature).
    ///
    /// # Safety
    /// None needed: it panics.
    #[inline(always)]
    pub unsafe fn run_unchecked(&self, _r: &mut [[f64; 1]]) {
        unreachable!("no JIT in this build")
    }
}

/// Compile every non-empty tape of `tapes` into one native module and attach the code to it (replacing code it
/// had). Errors: the JIT is not built in, a register index too large for a 32-bit offset, or a Cranelift error or
/// panic; then no tape is changed.
pub fn compile(tapes: &mut [&mut Tape]) -> Result<Stats, String> {
    #[cfg(all(feature = "jit", target_arch = "x86_64"))]
    {
        let t0 = std::time::Instant::now();
        let ins: Vec<&[crate::tape::Ins]> = tapes.iter().map(|t| t.ins()).collect();
        // a Cranelift panic (e.g. a host it does not support) is an error too: the tapes stay on the interpreter
        let (codes, mut stats) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| imp::compile(&ins)))
            .map_err(|_| "jit: Cranelift panicked while compiling".to_string())??;
        for (t, c) in tapes.iter_mut().zip(codes) {
            t.jit = c;
        }
        stats.secs = t0.elapsed().as_secs_f64();
        Ok(stats)
    }
    #[cfg(not(all(feature = "jit", target_arch = "x86_64")))]
    {
        let _ = tapes;
        Err("the JIT is not built in (the `jit` feature, x86-64)".into())
    }
}

/// Compile every non-empty tape of `tapes` into AVX2 machine code for 8 and 16 lanes (`jit_wide.rs`: the AVX2
/// interpreter's instructions, written directly; the interpreter on one instruction for the rest) and attach it
/// (replacing code it had). Used by [`crate::lanes::run`] at those lane counts while the JIT is on and the AVX2
/// kernels are in use. Errors: the JIT is not built in, the CPU has no AVX2 or the portable kernels are forced, a
/// register index too large for a 32-bit offset, or a Cranelift (memory) error or panic; then no tape is changed.
pub fn compile_wide(tapes: &mut [&mut Tape]) -> Result<Stats, String> {
    #[cfg(all(feature = "jit", target_arch = "x86_64"))]
    {
        if !crate::lanes::has_avx2() {
            return Err("jit (wide): no AVX2 kernels on this CPU (or the portable kernels are forced)".into());
        }
        let t0 = std::time::Instant::now();
        let ins: Vec<(&[crate::tape::Ins], &[u32])> = tapes.iter().map(|t| (t.ins(), t.private())).collect();
        let (codes, mut stats) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| wide::compile(&ins)))
            .map_err(|_| "jit (wide): panicked while compiling".to_string())??;
        for (t, c) in tapes.iter_mut().zip(codes) {
            t.wide = c;
        }
        stats.secs = t0.elapsed().as_secs_f64();
        Ok(stats)
    }
    #[cfg(not(all(feature = "jit", target_arch = "x86_64")))]
    {
        let _ = tapes;
        Err("the JIT is not built in (the `jit` feature, x86-64)".into())
    }
}

#[cfg(all(feature = "jit", target_arch = "x86_64"))]
mod imp {
    use super::{Stats, CHUNK, WINDOW};
    use crate::tape::{apply, Ins, TOp};
    use cranelift_codegen::ir::condcodes::FloatCC;
    use cranelift_codegen::ir::immediates::Ieee64;
    use cranelift_codegen::ir::types::{F64, I64};
    use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, SigRef, Signature, Value};
    use cranelift_codegen::Context;
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
    use cranelift_jit::{JITBuilder, JITModule};
    use cranelift_module::{default_libcall_names, FuncId, Module};
    use std::sync::Arc;

    type Entry = unsafe extern "C" fn(*mut f64);

    /// The module that owns the machine code; freed when the last [`Code`] pointing into it is dropped.
    pub(super) struct Owner(pub(super) Option<JITModule>);

    // SAFETY: after `finalize_definitions` the module is never used again except to free its memory in `drop`, which
    // has exclusive access (`&mut self`, the last `Arc`). Its interior (a RefCell symbol table, raw pointers into
    // the code) is therefore never touched from two threads; the code itself is immutable and position-fixed.
    unsafe impl Send for Owner {}
    // SAFETY: as above: no `&self` method of `Owner` exists, so shared references give no access to the module.
    unsafe impl Sync for Owner {}

    impl Drop for Owner {
        fn drop(&mut self) {
            if let Some(m) = self.0.take() {
                // SAFETY: the last `Arc<Owner>` is going away, so no `Code` (each holds one) can call into the
                // module any more, and none is running (a running call borrows its `Code`); or `compile` failed
                // before any `Code` was made (the owner is then dropped as a plain value).
                unsafe { m.free_memory() };
            }
        }
    }

    /// Native code of one tape: its chunks in order, and the size of register file it reads and writes.
    #[derive(Clone)]
    pub struct Code {
        /// the first chunk, and the others (most tapes have one)
        first: Entry,
        rest: Arc<[Entry]>,
        nreg: usize,
        _owner: Arc<Owner>,
    }

    impl Code {
        /// Run the tape on the one-lane register file `r`, as `lanes::eval::<1>` would. Panics if `r` is shorter than
        /// the registers the tape uses.
        #[inline(always)]
        pub fn run(&self, r: &mut [[f64; 1]]) {
            if r.len() < self.nreg {
                short(r.len(), self.nreg);
            }
            // SAFETY: r.len() >= nreg (checked above)
            unsafe { self.run_unchecked(r) }
        }

        /// [`Code::run`] without the length check.
        ///
        /// # Safety
        /// `r.len()` must be at least the number of registers the tape uses (its `Tape::regs`).
        #[inline(always)]
        pub unsafe fn run_unchecked(&self, r: &mut [[f64; 1]]) {
            debug_assert!(r.len() >= self.nreg);
            let p = r.as_mut_ptr() as *mut f64;
            // SAFETY: the code reads and writes only registers below `nreg` (its offsets were computed from the
            // tape's indices, all below `nreg`), and `r` has at least `nreg` (the caller's precondition); `[f64; 1]`
            // is laid out as `f64`; `r` is borrowed mutably, so nothing else accesses it during the call; the module
            // is alive (`_owner`).
            unsafe { (self.first)(p) };
            for f in self.rest.iter() {
                // SAFETY: as above
                unsafe { f(p) }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn short(len: usize, nreg: usize) -> ! {
        panic!("register file of {len} for a tape that uses {nreg}")
    }

    // The shims: exactly `apply` on one operation (unused operands as `Builder::emit` fills them).
    macro_rules! shims {
        (unary: $($u:ident => $uo:ident),* ; binary: $($b:ident => $bo:ident),* ; ternary: $($t:ident => $to:ident),* ;
         native: $($n:ident),*) => {
            $(extern "C" fn $u(a: f64) -> f64 { apply(TOp::$uo, a, a, a) })*
            $(extern "C" fn $b(a: f64, b: f64) -> f64 { apply(TOp::$bo, a, b, b) })*
            $(extern "C" fn $t(a: f64, b: f64, c: f64) -> f64 { apply(TOp::$to, a, b, c) })*
            /// The shim of `op` and its number of operands (None: a native operation).
            fn shim(op: TOp) -> Option<(usize, usize)> {
                match op {
                    $(TOp::$uo => Some(($u as extern "C" fn(f64) -> f64 as usize, 1)),)*
                    $(TOp::$bo => Some(($b as extern "C" fn(f64, f64) -> f64 as usize, 2)),)*
                    $(TOp::$to => Some(($t as extern "C" fn(f64, f64, f64) -> f64 as usize, 3)),)*
                    $(TOp::$n)|* => None,
                }
            }
        };
    }
    shims! {
        unary: s_exp => Exp, s_ln => Ln, s_log10 => Log10, s_sqrt => Sqrt, s_floor => Floor, s_ceil => Ceil,
            s_sin => Sin, s_cos => Cos, s_tan => Tan, s_sinh => Sinh, s_cosh => Cosh, s_tanh => Tanh,
            s_asin => Asin, s_acos => Acos, s_atan => Atan, s_factorial => Factorial;
        binary: s_pow => Pow;
        ternary: ;
        // emitted as code by `emit` (the match there handles each of them)
        native: Copy, Add, Sub, Mul, Div, Neg, Abs, Sign, Not, Min, Max, Lt, Leq, Gt, Geq, Eq, Neq, And, Or, Xor,
            Select
    }

    /// Per register: the SSA value that holds it in the current chunk and the instruction it was made at, valid
    /// while `gen` matches (a new generation forgets every entry at once).
    struct Fwd {
        gen: Vec<u32>,
        at: Vec<u32>,
        val: Vec<Value>,
        cur: u32,
    }

    impl Fwd {
        fn get(&self, r: u32, k: usize) -> Option<Value> {
            let r = r as usize;
            (self.gen[r] == self.cur && k - self.at[r] as usize <= WINDOW).then(|| self.val[r])
        }
        fn set(&mut self, r: u32, k: usize, v: Value) {
            let r = r as usize;
            self.gen[r] = self.cur;
            self.at[r] = k as u32;
            self.val[r] = v;
        }
        fn forget(&mut self) {
            self.cur += 1;
        }
    }

    fn err<E: std::fmt::Display>(e: E) -> String {
        format!("jit: {e}")
    }

    /// Compile `tapes` (each `None` if empty).
    pub(super) fn compile(tapes: &[&[Ins]]) -> Result<(Vec<Option<super::Code>>, Stats), String> {
        let mut stats = Stats::default();
        let nreg = tapes.iter().flat_map(|t| t.iter()).map(|i| i.a.max(i.b).max(i.c).max(i.d) as usize + 1).max().unwrap_or(0);
        // offsets are 32-bit: 8 * register index must fit
        if nreg > (i32::MAX as usize) / 8 {
            return Err(format!("jit: {nreg} registers, too many for 32-bit offsets"));
        }
        let flags = [
            ("opt_level", "none"),
            ("enable_verifier", if cfg!(debug_assertions) { "true" } else { "false" }),
            ("unwind_info", "false"),
        ];
        let jb = JITBuilder::with_flags(&flags, default_libcall_names()).map_err(err)?;
        // owned from the start, so an error below frees the module's memory (`Owner::drop`)
        let mut owner = Owner(Some(JITModule::new(jb)));
        let module = owner.0.as_mut().expect("just made");
        let mut ctx: Context = module.make_context();
        let mut fctx = FunctionBuilderContext::new();
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(I64));
        let shim_sig = |n: usize| -> Signature {
            let mut s = module.make_signature();
            for _ in 0..n {
                s.params.push(AbiParam::new(F64));
            }
            s.returns.push(AbiParam::new(F64));
            s
        };
        let shim_sigs = [shim_sig(1), shim_sig(2), shim_sig(3)];
        let mut fwd = Fwd { gen: vec![0; nreg], at: vec![0; nreg], val: vec![Value::from_u32(0); nreg], cur: 1 };
        let fe = module.target_config();
        let mut ids: Vec<Vec<FuncId>> = Vec::with_capacity(tapes.len());
        for tape in tapes {
            let mut fs = vec![];
            for chunk in tape.chunks(CHUNK) {
                let id = module.declare_anonymous_function(&sig).map_err(err)?;
                ctx.func.signature = sig.clone();
                {
                    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fctx);
                    let refs: Vec<SigRef> = shim_sigs.iter().map(|s| b.import_signature(s.clone())).collect();
                    let blk = b.create_block();
                    b.append_block_params_for_function_params(blk);
                    b.switch_to_block(blk);
                    b.seal_block(blk);
                    let p = b.block_params(blk)[0];
                    fwd.forget();
                    emit(&mut b, p, chunk, &refs, &mut fwd);
                    b.ins().return_(&[]);
                    b.finalize(fe);
                }
                module.define_function(id, &mut ctx).map_err(err)?;
                stats.code_bytes += ctx.compiled_code().map_or(0, |c| c.code_buffer().len());
                module.clear_context(&mut ctx);
                fs.push(id);
                stats.functions += 1;
            }
            stats.instructions += tape.len();
            stats.tapes += usize::from(!tape.is_empty());
            ids.push(fs);
        }
        module.finalize_definitions().map_err(err)?;
        let fns: Vec<Vec<Entry>> = ids
            .iter()
            .map(|fs| {
                fs.iter()
                    .map(|&id| {
                        let p = module.get_finalized_function(id);
                        // SAFETY: `p` is the finalised code of a function with the signature `fn(i64)` in the host's
                        // default calling convention, which is `extern "C"` for a pointer argument
                        unsafe { std::mem::transmute::<*const u8, Entry>(p) }
                    })
                    .collect()
            })
            .collect();
        let owner = Arc::new(owner);
        let codes = tapes
            .iter()
            .zip(fns)
            .map(|(t, f)| {
                (!t.is_empty()).then(|| super::Code {
                    first: f[0],
                    rest: f[1..].into(),
                    nreg: t.iter().map(|i| i.a.max(i.b).max(i.c).max(i.d) as usize + 1).max().unwrap_or(0),
                    _owner: owner.clone(),
                })
            })
            .collect();
        Ok((codes, stats))
    }

    /// 1.0 where `c` holds, else 0.0.
    fn truth(b: &mut FunctionBuilder, c: Value) -> Value {
        let one = b.ins().f64const(1.0);
        let zero = b.ins().f64const(0.0);
        b.ins().select(c, one, zero)
    }

    /// The instructions of one chunk: `regs[d] = op(regs[a], regs[b], regs[c])` in order, every result stored.
    fn emit(b: &mut FunctionBuilder, p: Value, chunk: &[Ins], refs: &[SigRef], fwd: &mut Fwd) {
        // Loads are not marked `notrap`: a load is then an ordered (side-effecting) instruction for the lowering,
        // which folds a load into the instruction that uses it only when nothing ordered comes between them. That
        // keeps the operand order of `addsd` / `mulsd`: Cranelift swaps the operands of an addition or
        // multiplication whose left operand is a foldable load, which changes the NaN an x86 operation returns
        // when both operands are NaN (the first). The addresses are always valid (`Code::run`).
        let load = MemFlagsData::new().with_aligned(true);
        let store = MemFlagsData::trusted();
        let read = |b: &mut FunctionBuilder, fwd: &mut Fwd, r: u32, k: usize| -> Value {
            if let Some(v) = fwd.get(r, k) {
                return v;
            }
            let v = b.ins().load(F64, load, p, (r as i32) * 8);
            fwd.set(r, k, v);
            v
        };
        for (k, i) in chunk.iter().enumerate() {
            let v = match i.op {
                TOp::Copy => read(b, fwd, i.a, k),
                TOp::Neg => {
                    let a = read(b, fwd, i.a, k);
                    b.ins().fneg(a)
                }
                op @ (TOp::Add | TOp::Sub | TOp::Mul | TOp::Div) => {
                    let x_fresh = fwd.get(i.a, k).is_none();
                    let x = read(b, fwd, i.a, k);
                    // a freshly loaded left operand: load the right one after it too (from memory, which holds every
                    // register's current value), so the left load is never next to the operation and stays in a
                    // register (the order above); a forwarded right operand would leave it foldable
                    let y = if x_fresh && i.b != i.a {
                        let y = b.ins().load(F64, load, p, (i.b as i32) * 8);
                        fwd.set(i.b, k, y);
                        y
                    } else {
                        read(b, fwd, i.b, k)
                    };
                    match op {
                        TOp::Add => b.ins().fadd(x, y),
                        TOp::Sub => b.ins().fsub(x, y),
                        TOp::Mul => b.ins().fmul(x, y),
                        _ => b.ins().fdiv(x, y),
                    }
                }
                TOp::Abs => {
                    let a = read(b, fwd, i.a, k);
                    b.ins().fabs(a)
                }
                // SBML min/max (`apply`): the canonical NaN if an operand is NaN, else a if a <= b (a >= b), else b
                op @ (TOp::Min | TOp::Max) => {
                    let x = read(b, fwd, i.a, k);
                    let y = read(b, fwd, i.b, k);
                    let cc = if op == TOp::Min { FloatCC::LessThanOrEqual } else { FloatCC::GreaterThanOrEqual };
                    let c = b.ins().fcmp(cc, x, y);
                    let m = b.ins().select(c, x, y);
                    let u = b.ins().fcmp(FloatCC::Unordered, x, y);
                    let nan = b.ins().f64const(Ieee64::with_bits(f64::NAN.to_bits()));
                    b.ins().select(u, nan, m)
                }
                // 1 or 0 (`apply`'s `t`); the ordered predicates are false and != is true with a NaN, as in Rust
                op @ (TOp::Lt | TOp::Leq | TOp::Gt | TOp::Geq | TOp::Eq | TOp::Neq) => {
                    let x = read(b, fwd, i.a, k);
                    let y = read(b, fwd, i.b, k);
                    let cc = match op {
                        TOp::Lt => FloatCC::LessThan,
                        TOp::Leq => FloatCC::LessThanOrEqual,
                        TOp::Gt => FloatCC::GreaterThan,
                        TOp::Geq => FloatCC::GreaterThanOrEqual,
                        TOp::Eq => FloatCC::Equal,
                        _ => FloatCC::NotEqual,
                    };
                    let c = b.ins().fcmp(cc, x, y);
                    truth(b, c)
                }
                op @ (TOp::And | TOp::Or | TOp::Xor) => {
                    let x = read(b, fwd, i.a, k);
                    let y = read(b, fwd, i.b, k);
                    let z = b.ins().f64const(0.0);
                    let cx = b.ins().fcmp(FloatCC::NotEqual, x, z);
                    let cy = b.ins().fcmp(FloatCC::NotEqual, y, z);
                    let c = match op {
                        TOp::And => b.ins().band(cx, cy),
                        TOp::Or => b.ins().bor(cx, cy),
                        _ => b.ins().bxor(cx, cy),
                    };
                    truth(b, c)
                }
                TOp::Not => {
                    let x = read(b, fwd, i.a, k);
                    let z = b.ins().f64const(0.0);
                    let c = b.ins().fcmp(FloatCC::Equal, x, z);
                    truth(b, c)
                }
                // 1 if a > 0, -1 if a < 0, else 0 (a NaN too)
                TOp::Sign => {
                    let x = read(b, fwd, i.a, k);
                    let z = b.ins().f64const(0.0);
                    let gt = b.ins().fcmp(FloatCC::GreaterThan, x, z);
                    let lt = b.ins().fcmp(FloatCC::LessThan, x, z);
                    let one = b.ins().f64const(1.0);
                    let m1 = b.ins().f64const(-1.0);
                    let z2 = b.ins().f64const(0.0);
                    let neg = b.ins().select(lt, m1, z2);
                    b.ins().select(gt, one, neg)
                }
                // b if a != 0 (a NaN too), else c
                TOp::Select => {
                    let x = read(b, fwd, i.a, k);
                    let y = read(b, fwd, i.b, k);
                    let w = read(b, fwd, i.c, k);
                    let z = b.ins().f64const(0.0);
                    let c = b.ins().fcmp(FloatCC::NotEqual, x, z);
                    b.ins().select(c, y, w)
                }
                op => {
                    let (f, n) = shim(op).expect("a shim for every non-native operation");
                    let mut args = vec![read(b, fwd, i.a, k)];
                    if n >= 2 {
                        args.push(read(b, fwd, i.b, k));
                    }
                    if n >= 3 {
                        args.push(read(b, fwd, i.c, k));
                    }
                    let callee = b.ins().iconst(I64, f as i64);
                    let call = b.ins().call_indirect(refs[n - 1], callee, &args);
                    let v = b.inst_results(call)[0];
                    // the call clobbers the vector registers: reload what follows instead of spilling it
                    fwd.forget();
                    v
                }
            };
            b.ins().store(store, v, p, (i.d as i32) * 8);
            fwd.set(i.d, k, v);
        }
    }
}
