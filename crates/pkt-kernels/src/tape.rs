//! Register tapes: the formulas of a model compiled to straight-line instructions over SIMD lanes.
//!
//! A register holds one value per lane (`[f64; W]`). The register file is shared by every tape of a compiled model;
//! symbols (time, constants, discrete variables, states, assignments) and literals have fixed registers, each tape
//! writes its own temporaries. Building a tape folds constants and shares common subexpressions. Forward-mode
//! derivatives (`Builder::tangent`) are generated as further instructions, so a block Jacobian is exact.

use pkt_model::error::CoreError;
use pkt_model::expr::{Expr, Op};
use std::collections::HashMap;

/// Operation of one instruction [`Ins`]. Operands `a`, `b`, `c` are the values of its operand registers in one lane;
/// truth values are 1.0 and 0.0, and an operand counts as true when it is non-zero (NaN included).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TOp {
    /// `a`
    Copy,
    /// `a + b`
    Add,
    /// `a - b`
    Sub,
    /// `a * b`
    Mul,
    /// `a / b`
    Div,
    /// `-a`
    Neg,
    /// `a` to the power `b`, computed by [`pow`] (exponents 1, 2 and 3 are products)
    Pow,
    /// exponential of `a`
    Exp,
    /// natural logarithm of `a`
    Ln,
    /// base-10 logarithm of `a`
    Log10,
    /// square root of `a`
    Sqrt,
    /// absolute value of `a`
    Abs,
    /// 1, -1 or 0 by the sign of `a` (0 for NaN)
    Sign,
    /// `a` rounded down to an integer
    Floor,
    /// `a` rounded up to an integer
    Ceil,
    /// sine of `a` (radians)
    Sin,
    /// cosine of `a` (radians)
    Cos,
    /// tangent of `a` (radians)
    Tan,
    /// hyperbolic sine of `a`
    Sinh,
    /// hyperbolic cosine of `a`
    Cosh,
    /// hyperbolic tangent of `a`
    Tanh,
    /// inverse sine
    Asin,
    /// inverse cosine
    Acos,
    /// inverse tangent
    Atan,
    /// factorial of the integer part; NaN below 0
    Factorial,
    /// smaller of `a` and `b`; NaN if either is NaN
    Min,
    /// larger of `a` and `b`; NaN if either is NaN
    Max,
    /// `a < b`
    Lt,
    /// `a <= b`
    Leq,
    /// `a > b`
    Gt,
    /// `a >= b`
    Geq,
    /// `a == b`
    Eq,
    /// `a != b` (true if either is NaN)
    Neq,
    /// logical and of `a` and `b`
    And,
    /// logical or of `a` and `b`
    Or,
    /// logical exclusive or of `a` and `b`
    Xor,
    /// logical not of `a`: 1 where `a == 0`
    Not,
    /// d = if a != 0 { b } else { c }
    Select,
}

/// One instruction of a tape: `regs[d] = op(regs[a], regs[b], regs[c])`, lane by lane. Unary operations read `a`,
/// binary ones `a` and `b`; [`Builder::emit`] fills the unused operand fields with a used register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ins {
    /// the operation
    pub op: TOp,
    /// destination register
    pub d: u32,
    /// first operand register (the condition of [`TOp::Select`])
    pub a: u32,
    /// second operand register
    pub b: u32,
    /// third operand register (used by [`TOp::Select`] only)
    pub c: u32,
}

/// A finished tape: its instructions in execution order and, once [`crate::jit::compile`] has run on it (the `jit`
/// feature), native code compiled from exactly these instructions for one lane. The instructions cannot change
/// after that (no mutable access), so the code always matches them; a clone shares the code. Reads as a slice of
/// instructions (`Deref`); [`crate::lanes::run`] evaluates it with the code where it applies.
#[derive(Clone, Default)]
pub struct Tape {
    ins: Vec<Ins>,
    /// [`regs_used`] of `ins`
    nreg: usize,
    pub(crate) jit: Option<crate::jit::Code>,
    /// machine code on [`crate::jit::WIDE_LANES`] lanes (`jit::compile_wide`)
    pub(crate) wide: [Option<crate::jit::WideCode>; 2],
    /// the tape's private temporaries, sorted ([`Tape::with_private`]): the wide code need not store them
    private: std::sync::Arc<[u32]>,
}

/// Of `cand`, the registers `ins` writes exactly once and reads only after that write (an instruction reads its
/// operands before it writes), sorted and without duplicates.
fn private_of(ins: &[Ins], cand: impl IntoIterator<Item = u32>) -> Vec<u32> {
    let mut v: Vec<u32> = cand.into_iter().collect();
    v.sort_unstable();
    v.dedup();
    // per candidate: written (index of the write), or refused (read before its write, or written twice)
    let mut at: HashMap<u32, Option<usize>> = v.iter().map(|&r| (r, None)).collect();
    let mut bad: std::collections::HashSet<u32> = Default::default();
    for (k, i) in ins.iter().enumerate() {
        for r in [i.a, i.b, i.c] {
            if matches!(at.get(&r), Some(None)) {
                bad.insert(r);
            }
        }
        if let Some(w) = at.get_mut(&i.d) {
            if w.is_some() {
                bad.insert(i.d);
            }
            *w = Some(k);
        }
    }
    v.retain(|r| !bad.contains(r) && at[r].is_some());
    v
}

/// Registers a tape reads or writes: one more than its largest index (`d`, `a`, `b`, `c` of every instruction,
/// used or not), 0 for an empty tape.
pub fn regs_used(ins: &[Ins]) -> usize {
    ins.iter().map(|i| i.a.max(i.b).max(i.c).max(i.d) as usize + 1).max().unwrap_or(0)
}

impl Tape {
    /// The tape of `ins`, without native code.
    pub fn new(ins: Vec<Ins>) -> Tape {
        let nreg = regs_used(&ins);
        Tape { ins, nreg, jit: None, wide: [None, None], private: std::sync::Arc::from([]) }
    }
    /// The tape of `ins` with private temporaries: registers whose values nothing reads after the tape (no other
    /// tape, no code reading the register file), which the caller guarantees. Of `private`, only the registers the
    /// tape writes exactly once and reads only after that write are kept ([`Tape::private`]): inside the tape every
    /// read of one sees the value of its one write. The wide code ([`crate::jit::compile_wide`]) may then keep such a
    /// value in a vector register for its reads and not store it: after the tape the register file holds the
    /// interpreter's bits in every other register, and in a private one what it held before, or the value.
    pub fn with_private(ins: Vec<Ins>, private: impl IntoIterator<Item = u32>) -> Tape {
        let mut t = Tape::new(ins);
        t.private = private_of(&t.ins, private).into();
        t
    }
    /// The private temporaries ([`Tape::with_private`]), sorted; empty for [`Tape::new`].
    pub fn private(&self) -> &[u32] {
        &self.private
    }
    /// Keep only the private temporaries for which `keep` holds (a register another tape reads is not private).
    /// Native code already attached is dropped (it may have left out a store `keep` now refuses).
    pub fn retain_private(&mut self, mut keep: impl FnMut(u32) -> bool) {
        if self.private.iter().all(|&r| keep(r)) {
            return;
        }
        let v: Vec<u32> = self.private.iter().copied().filter(|&r| keep(r)).collect();
        self.private = v.into();
        self.wide = [None, None];
    }
    /// Registers the tape uses ([`regs_used`]): a register file for it needs at least this many.
    pub fn regs(&self) -> usize {
        self.nreg
    }
    /// The instructions.
    pub fn ins(&self) -> &[Ins] {
        &self.ins
    }
    /// Native code is attached ([`crate::jit::compile`]).
    pub fn has_jit(&self) -> bool {
        self.jit.is_some()
    }
    /// Whether the tape has machine code for `lanes` lanes ([`crate::jit::compile_wide`]; 8 or 16).
    pub fn has_wide(&self, lanes: usize) -> bool {
        crate::jit::WIDE_LANES.iter().position(|&w| w == lanes).is_some_and(|k| self.wide[k].is_some())
    }
}

impl From<Vec<Ins>> for Tape {
    fn from(ins: Vec<Ins>) -> Tape {
        Tape::new(ins)
    }
}

impl std::ops::Deref for Tape {
    type Target = [Ins];
    fn deref(&self) -> &[Ins] {
        &self.ins
    }
}

impl<'a> IntoIterator for &'a Tape {
    type Item = &'a Ins;
    type IntoIter = std::slice::Iter<'a, Ins>;
    fn into_iter(self) -> Self::IntoIter {
        self.ins.iter()
    }
}

impl std::fmt::Debug for Tape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.jit.is_some() {
            write!(f, "(jit) ")?;
        }
        f.debug_list().entries(&self.ins).finish()
    }
}

/// Scalar semantics of every operation (used for constant folding and by the lane kernel).
#[inline(always)]
pub fn apply(op: TOp, a: f64, b: f64, c: f64) -> f64 {
    use TOp::*;
    let t = |x: bool| if x { 1.0 } else { 0.0 };
    match op {
        Copy => a,
        Add => a + b,
        Sub => a - b,
        Mul => a * b,
        Div => a / b,
        Neg => -a,
        Pow => pow(a, b),
        Exp => libm::exp(a),
        Ln => libm::log(a),
        Log10 => libm::log10(a),
        Sqrt => libm::sqrt(a),
        Abs => a.abs(),
        Sign => {
            if a > 0.0 {
                1.0
            } else if a < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        Floor => libm::floor(a),
        Ceil => libm::ceil(a),
        Sin => libm::sin(a),
        Cos => libm::cos(a),
        Tan => libm::tan(a),
        Sinh => libm::sinh(a),
        Cosh => libm::cosh(a),
        Tanh => libm::tanh(a),
        Asin => libm::asin(a),
        Acos => libm::acos(a),
        Atan => libm::atan(a),
        Factorial => {
            if a >= 0.0 {
                libm::round(libm::tgamma(libm::floor(a) + 1.0))
            } else {
                f64::NAN
            }
        }
        // SBML min/max: NaN if an argument is NaN
        Min => {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else if a <= b {
                a
            } else {
                b
            }
        }
        Max => {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else if a >= b {
                a
            } else {
                b
            }
        }
        Lt => t(a < b),
        Leq => t(a <= b),
        Gt => t(a > b),
        Geq => t(a >= b),
        Eq => t(a == b),
        Neq => t(a != b),
        And => t(a != 0.0 && b != 0.0),
        Or => t(a != 0.0 || b != 0.0),
        Xor => t((a != 0.0) != (b != 0.0)),
        Not => t(a == 0.0),
        Select => {
            if a != 0.0 {
                b
            } else {
                c
            }
        }
    }
}

/// pow with the integer-exponent cases exact (x^2 = x*x), as the reference engines evaluate them.
#[inline(always)]
pub fn pow(a: f64, b: f64) -> f64 {
    if b == 2.0 {
        a * a
    } else if b == 1.0 {
        a
    } else if b == 3.0 {
        a * a * a
    } else {
        libm::pow(a, b)
    }
}

/// Evaluate a tape on a register file of `W` lanes (portable body; see `lanes::eval` for the dispatch).
#[inline(always)]
pub fn eval_body<const W: usize>(ins: &[Ins], r: &mut [[f64; W]]) {
    for i in ins {
        let a = r[i.a as usize];
        let b = r[i.b as usize];
        let c = r[i.c as usize];
        let mut o = [0.0f64; W];
        match i.op {
            TOp::Add => {
                for l in 0..W {
                    o[l] = a[l] + b[l];
                }
            }
            TOp::Sub => {
                for l in 0..W {
                    o[l] = a[l] - b[l];
                }
            }
            TOp::Mul => {
                for l in 0..W {
                    o[l] = a[l] * b[l];
                }
            }
            TOp::Div => {
                for l in 0..W {
                    o[l] = a[l] / b[l];
                }
            }
            TOp::Neg => {
                for l in 0..W {
                    o[l] = -a[l];
                }
            }
            TOp::Copy => o = a,
            TOp::Select => {
                for l in 0..W {
                    o[l] = if a[l] != 0.0 { b[l] } else { c[l] };
                }
            }
            op => {
                for l in 0..W {
                    o[l] = apply(op, a[l], b[l], c[l]);
                }
            }
        }
        r[i.d as usize] = o;
    }
}

/// Registers of a compiled model: named symbols and literals; temporaries are allocated by builders.
#[derive(Debug, Clone, Default)]
pub struct Regs {
    /// number of registers allocated (the size of the register file)
    pub n: u32,
    /// register of each named symbol
    pub names: HashMap<String, u32>,
    /// `(register, value)` of every literal, to be written into the register file before a tape runs
    pub literals: Vec<(u32, f64)>,
    lit_index: HashMap<u64, u32>,
}

impl Regs {
    /// The register of the symbol `name`, allocated on first use.
    pub fn named(&mut self, name: &str) -> u32 {
        if let Some(&r) = self.names.get(name) {
            return r;
        }
        let r = self.alloc();
        self.names.insert(name.to_string(), r);
        r
    }
    /// A new register.
    pub fn alloc(&mut self) -> u32 {
        let r = self.n;
        self.n += 1;
        r
    }
    /// The register of the literal `v`, shared between equal bit patterns and allocated on first use.
    pub fn literal(&mut self, v: f64) -> u32 {
        let key = v.to_bits();
        if let Some(&r) = self.lit_index.get(&key) {
            return r;
        }
        let r = self.alloc();
        self.literals.push((r, v));
        self.lit_index.insert(key, r);
        r
    }
    /// The value of register `r` if it holds a literal.
    pub fn literal_value(&self, r: u32) -> Option<f64> {
        // literals are few per model; a linear scan of the index keeps Regs simple
        self.lit_index.iter().find(|(_, &reg)| reg == r).map(|(&bits, _)| f64::from_bits(bits))
    }
    /// The register of the symbol `name`, if it has one.
    pub fn get(&self, name: &str) -> Option<u32> {
        self.names.get(name).copied()
    }
}

/// Builds one tape. `cache` shares subexpressions within the tape.
pub struct Builder<'a> {
    /// the register file layout that new registers and literals are allocated in
    pub regs: &'a mut Regs,
    /// the instructions emitted so far, in execution order
    pub ins: Vec<Ins>,
    cache: HashMap<(TOp, u32, u32, u32), u32>,
    lits: HashMap<u32, f64>,
    /// registers holding the negation of another (d -> operand), for a + (-b) = a - b
    neg_of: HashMap<u32, u32>,
    /// temporaries made by this builder (dead-code elimination drops the unread ones)
    temps: std::collections::HashSet<u32>,
    /// symbols that may be read (others are an error); None: any named register
    pub allowed: Option<&'a dyn Fn(&str) -> bool>,
}

impl<'a> Builder<'a> {
    /// An empty tape over `regs`; any named symbol may be read.
    pub fn new(regs: &'a mut Regs) -> Self {
        let lits = regs.literals.iter().map(|&(r, v)| (r, v)).collect();
        Builder {
            regs,
            ins: Vec::new(),
            cache: HashMap::new(),
            lits,
            neg_of: HashMap::new(),
            temps: Default::default(),
            allowed: None,
        }
    }

    /// `v` where `t != 0`, else 0: a derivative term whose tangent (adjoint) `t` is zero at run time is zero,
    /// even where its factor is not finite (`ln 0`, `1/sqrt 0`, `0^(b-1)` for b < 1). Without it a state at 0 or
    /// a constant exponent with no direction on it gives `0 * inf = NaN` in every direction. Where `t != 0` the
    /// value is `v`, bit for bit.
    pub fn zero_if_zero(&mut self, t: u32, v: u32) -> u32 {
        let zero = self.lit(0.0);
        self.emit(TOp::Select, t, v, zero)
    }

    /// The derivative of `asin` at register `a`: `1 / sqrt(1 - a^2)`.
    fn arc_slope(&mut self, a: u32) -> u32 {
        let one = self.lit(1.0);
        let a2 = self.emit(TOp::Mul, a, a, a);
        let s = self.emit(TOp::Sub, one, a2, a2);
        let r = self.emit(TOp::Sqrt, s, 0, 0);
        self.emit(TOp::Div, one, r, r)
    }

    /// The register of the literal `v` ([`Regs::literal`]), known to this builder as a constant for folding.
    pub fn lit(&mut self, v: f64) -> u32 {
        let r = self.regs.literal(v);
        self.lits.insert(r, v);
        r
    }

    fn litv(&self, r: u32) -> Option<f64> {
        self.lits.get(&r).copied()
    }

    /// Emit `op` (folding literals and trivial identities), returning the register of the result.
    pub fn emit(&mut self, op: TOp, a: u32, b: u32, c: u32) -> u32 {
        use TOp::*;
        let unary = matches!(
            op,
            Copy | Neg | Exp | Ln | Log10 | Sqrt | Abs | Sign | Floor | Ceil | Sin | Cos | Tan | Sinh | Cosh | Tanh
                | Asin | Acos | Atan | Factorial
                | Not
        );
        let (la, lb, lc) = (self.litv(a), self.litv(b), self.litv(c));
        // constant folding
        let all_lit = match op {
            Select => la.is_some() && lb.is_some() && lc.is_some(),
            _ if unary => la.is_some(),
            _ => la.is_some() && lb.is_some(),
        };
        if all_lit {
            let v = apply(op, la.unwrap(), lb.unwrap_or(0.0), lc.unwrap_or(0.0));
            return self.lit(v);
        }
        match op {
            Copy => return a,
            Add if la == Some(0.0) => return b,
            Add | Sub if lb == Some(0.0) => return a,
            Mul if la == Some(1.0) => return b,
            Mul | Div if lb == Some(1.0) => return a,
            Pow if lb == Some(1.0) => return a,
            Select if la.is_some() => return if la.unwrap() != 0.0 { b } else { c },
            Select if b == c => return b,
            _ => {}
        }
        // exact rewrites: IEEE defines a - b as a + (-b); pow(x, 2) and pow(x, 3) are x*x and x*x*x in `pow`
        if op == Neg {
            if let Some(&x) = self.neg_of.get(&a) {
                return x;
            }
        }
        if op == Add {
            if let Some(&y) = self.neg_of.get(&b) {
                return self.emit(Sub, a, y, y);
            }
            if let Some(&x) = self.neg_of.get(&a) {
                return self.emit(Sub, b, x, x);
            }
        }
        if op == Sub {
            if let Some(&y) = self.neg_of.get(&b) {
                return self.emit(Add, a, y, y);
            }
        }
        if op == Pow && lb == Some(2.0) {
            return self.emit(Mul, a, a, a);
        }
        if op == Pow && lb == Some(3.0) {
            let sq = self.emit(Mul, a, a, a);
            return self.emit(Mul, sq, a, a);
        }
        let (a, b, c) = if unary { (a, a, a) } else if op == Select { (a, b, c) } else { (a, b, b) };
        // canonical order of commutative operations for sharing
        let (a, b) = if matches!(op, Add | Mul | Min | Max | Eq | Neq | And | Or | Xor) && a > b { (b, a) } else { (a, b) };
        let c = if op == Select { c } else { b };
        if let Some(&r) = self.cache.get(&(op, a, b, c)) {
            return r;
        }
        let d = self.regs.alloc();
        self.ins.push(Ins { op, d, a, b, c });
        self.cache.insert((op, a, b, c), d);
        self.temps.insert(d);
        if op == Neg {
            self.neg_of.insert(d, a);
        }
        d
    }

    /// Store `src` into the fixed register `dst` (a symbol's register).
    pub fn store(&mut self, dst: u32, src: u32) {
        self.ins.push(Ins { op: TOp::Copy, d: dst, a: src, b: src, c: src });
        // a later read of dst must see the store: drop cached entries that read dst
        self.cache.retain(|k, _| k.1 != dst && k.2 != dst && k.3 != dst);
    }

    /// Compile the expression `e` and return the register of its value. `at` names the formula's place in error
    /// messages. Errors: a symbol without a register, or one that `allowed` refuses.
    pub fn expr(&mut self, e: &Expr, at: &str) -> Result<u32, CoreError> {
        Ok(match e {
            Expr::Num(v) => self.lit(*v),
            Expr::Sym(s) => {
                if let Some(f) = self.allowed {
                    if !f(s) {
                        return Err(CoreError::Invalid(format!("{at}: symbol '{s}' cannot be read here")));
                    }
                }
                self.regs.get(s).ok_or_else(|| CoreError::Invalid(format!("{at}: unknown symbol '{s}'")))?
            }
            Expr::Op(op, args) => {
                if *op == Op::Delay {
                    // (the engine replaces `delay` by a register fed from the run's history before building tapes)
                    return Err(CoreError::Invalid(format!("{at}: delay() cannot be read here")));
                }
                let rs = args.iter().map(|a| self.expr(a, at)).collect::<Result<Vec<_>, _>>()?;
                self.op(*op, &rs)
            }
        })
    }

    fn fold(&mut self, op: TOp, rs: &[u32]) -> u32 {
        let mut acc = rs[0];
        for &r in &rs[1..] {
            acc = self.emit(op, acc, r, r);
        }
        acc
    }

    /// Emit the model operator `op` on argument registers `rs` and return the result register. `Add`, `Mul`, `Min`,
    /// `Max`, `And`, `Or` and `Xor` take one or more arguments and fold from the left; `Piecewise` takes
    /// value / condition pairs and an optional otherwise value (NaN without it when no condition holds).
    pub fn op(&mut self, op: Op, rs: &[u32]) -> u32 {
        use Op::*;
        match op {
            Add => self.fold(TOp::Add, rs),
            Mul => self.fold(TOp::Mul, rs),
            Min => self.fold(TOp::Min, rs),
            Max => self.fold(TOp::Max, rs),
            And => self.fold(TOp::And, rs),
            Or => self.fold(TOp::Or, rs),
            Xor => self.fold(TOp::Xor, rs),
            Sub => self.emit(TOp::Sub, rs[0], rs[1], rs[1]),
            Div => self.emit(TOp::Div, rs[0], rs[1], rs[1]),
            Pow => self.emit(TOp::Pow, rs[0], rs[1], rs[1]),
            Lt => self.emit(TOp::Lt, rs[0], rs[1], rs[1]),
            Leq => self.emit(TOp::Leq, rs[0], rs[1], rs[1]),
            Gt => self.emit(TOp::Gt, rs[0], rs[1], rs[1]),
            Geq => self.emit(TOp::Geq, rs[0], rs[1], rs[1]),
            Eq => self.emit(TOp::Eq, rs[0], rs[1], rs[1]),
            Neq => self.emit(TOp::Neq, rs[0], rs[1], rs[1]),
            Neg => self.emit(TOp::Neg, rs[0], 0, 0),
            Exp => self.emit(TOp::Exp, rs[0], 0, 0),
            Ln => self.emit(TOp::Ln, rs[0], 0, 0),
            Log10 => self.emit(TOp::Log10, rs[0], 0, 0),
            Sqrt => self.emit(TOp::Sqrt, rs[0], 0, 0),
            Abs => self.emit(TOp::Abs, rs[0], 0, 0),
            Floor => self.emit(TOp::Floor, rs[0], 0, 0),
            Ceil => self.emit(TOp::Ceil, rs[0], 0, 0),
            Sin => self.emit(TOp::Sin, rs[0], 0, 0),
            Cos => self.emit(TOp::Cos, rs[0], 0, 0),
            Tan => self.emit(TOp::Tan, rs[0], 0, 0),
            Sinh => self.emit(TOp::Sinh, rs[0], 0, 0),
            Cosh => self.emit(TOp::Cosh, rs[0], 0, 0),
            Tanh => self.emit(TOp::Tanh, rs[0], 0, 0),
            Asin => self.emit(TOp::Asin, rs[0], 0, 0),
            Acos => self.emit(TOp::Acos, rs[0], 0, 0),
            Atan => self.emit(TOp::Atan, rs[0], 0, 0),
            Factorial => self.emit(TOp::Factorial, rs[0], 0, 0),
            Not => self.emit(TOp::Not, rs[0], 0, 0),
            Delay => self.lit(f64::NAN),
            Piecewise => {
                // piecewise(v1, c1, v2, c2, ..., [otherwise]); no otherwise and no condition true: NaN
                let (pairs, other) = if rs.len() % 2 == 1 {
                    (&rs[..rs.len() - 1], rs[rs.len() - 1])
                } else {
                    (rs, self.lit(f64::NAN))
                };
                let mut acc = other;
                for k in (0..pairs.len() / 2).rev() {
                    acc = self.emit(TOp::Select, pairs[2 * k + 1], pairs[2 * k], acc);
                }
                acc
            }
        }
    }

    /// Forward-mode derivative of the instructions `ins[primal]` of this builder in one
    /// direction: `seed` maps registers to their tangent registers (a state's tangent: the literal 1). Returns the
    /// tangent of every register that has one (absent: zero).
    pub fn tangent(&mut self, primal: std::ops::Range<usize>, seed: &HashMap<u32, u32>) -> HashMap<u32, u32> {
        use TOp::*;
        let mut t: HashMap<u32, u32> = seed.clone();
        let primal: Vec<Ins> = self.ins[primal].to_vec();
        let zero = self.lit(0.0);
        for i in primal {
            if i.op == Copy {
                // a store into a symbol register: the symbol's tangent is the source's
                match t.get(&i.a).copied() {
                    Some(ta) => {
                        t.insert(i.d, ta);
                    }
                    None => {
                        t.remove(&i.d);
                    }
                }
                continue;
            }
            let ta = t.get(&i.a).copied();
            let tb = t.get(&i.b).copied();
            let tc = t.get(&i.c).copied();
            let (a, b, d) = (i.a, i.b, i.d);
            let out: Option<u32> = match i.op {
                Add => match (ta, tb) {
                    (None, None) => None,
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (Some(x), Some(y)) => Some(self.emit(Add, x, y, y)),
                },
                Sub => match (ta, tb) {
                    (None, None) => None,
                    (Some(x), None) => Some(x),
                    (None, Some(y)) => Some(self.emit(Neg, y, 0, 0)),
                    (Some(x), Some(y)) => Some(self.emit(Sub, x, y, y)),
                },
                Mul => {
                    let p = ta.map(|x| self.emit(Mul, x, b, b));
                    let q = tb.map(|y| self.emit(Mul, a, y, y));
                    match (p, q) {
                        (None, None) => None,
                        (Some(x), None) | (None, Some(x)) => Some(x),
                        (Some(x), Some(y)) => Some(self.emit(Add, x, y, y)),
                    }
                }
                Div => {
                    // d = a/b: dd = (da - d*db)/b
                    let num = match (ta, tb) {
                        (None, None) => None,
                        (Some(x), None) => Some(x),
                        (None, Some(y)) => {
                            let m = self.emit(Mul, d, y, y);
                            Some(self.emit(Neg, m, 0, 0))
                        }
                        (Some(x), Some(y)) => {
                            let m = self.emit(Mul, d, y, y);
                            Some(self.emit(Sub, x, m, m))
                        }
                    };
                    num.map(|n| self.emit(Div, n, b, b))
                }
                Neg => ta.map(|x| self.emit(Neg, x, 0, 0)),
                Pow => {
                    let p = ta.map(|x| {
                        // b * a^(b-1) * da
                        let one = self.lit(1.0);
                        let bm1 = self.emit(Sub, b, one, one);
                        let pw = self.emit(Pow, a, bm1, bm1);
                        let f = self.emit(Mul, b, pw, pw);
                        let m = self.emit(Mul, f, x, x);
                        self.zero_if_zero(x, m)
                    });
                    let q = tb.map(|y| {
                        // a^b * ln(a) * db (a^b ln a = 0 where a^b = 0, as its limit at a -> 0+)
                        let l = self.emit(Ln, a, 0, 0);
                        let f = self.emit(Mul, d, l, l);
                        let f = self.zero_if_zero(d, f);
                        let m = self.emit(Mul, f, y, y);
                        self.zero_if_zero(y, m)
                    });
                    match (p, q) {
                        (None, None) => None,
                        (Some(x), None) | (None, Some(x)) => Some(x),
                        (Some(x), Some(y)) => Some(self.emit(Add, x, y, y)),
                    }
                }
                Exp => ta.map(|x| self.emit(Mul, d, x, x)),
                Ln => ta.map(|x| {
                    let q = self.emit(Div, x, a, a);
                    self.zero_if_zero(x, q)
                }),
                Log10 => ta.map(|x| {
                    let l = self.lit(core::f64::consts::LN_10);
                    let m = self.emit(Mul, a, l, l);
                    let q = self.emit(Div, x, m, m);
                    self.zero_if_zero(x, q)
                }),
                Sqrt => ta.map(|x| {
                    let two = self.lit(2.0);
                    let m = self.emit(Mul, two, d, d);
                    let q = self.emit(Div, x, m, m);
                    self.zero_if_zero(x, q)
                }),
                Abs => ta.map(|x| {
                    let s = self.emit(Sign, a, 0, 0);
                    self.emit(Mul, s, x, x)
                }),
                Sin => ta.map(|x| {
                    let cs = self.emit(Cos, a, 0, 0);
                    self.emit(Mul, cs, x, x)
                }),
                Cos => ta.map(|x| {
                    let s = self.emit(Sin, a, 0, 0);
                    let m = self.emit(Mul, s, x, x);
                    self.emit(Neg, m, 0, 0)
                }),
                Tan => ta.map(|x| {
                    let one = self.lit(1.0);
                    let d2 = self.emit(Mul, d, d, d);
                    let f = self.emit(Add, one, d2, d2);
                    self.emit(Mul, f, x, x)
                }),
                Sinh => ta.map(|x| {
                    let ch = self.emit(Cosh, a, 0, 0);
                    self.emit(Mul, ch, x, x)
                }),
                Cosh => ta.map(|x| {
                    let sh = self.emit(Sinh, a, 0, 0);
                    self.emit(Mul, sh, x, x)
                }),
                Tanh => ta.map(|x| {
                    let one = self.lit(1.0);
                    let d2 = self.emit(Mul, d, d, d);
                    let f = self.emit(Sub, one, d2, d2);
                    self.emit(Mul, f, x, x)
                }),
                Asin | Acos => ta.map(|x| {
                    let f = self.arc_slope(a);
                    let m = self.emit(Mul, f, x, x);
                    if i.op == Acos {
                        self.emit(Neg, m, 0, 0)
                    } else {
                        m
                    }
                }),
                Atan => ta.map(|x| {
                    let one = self.lit(1.0);
                    let a2 = self.emit(Mul, a, a, a);
                    let s = self.emit(Add, one, a2, a2);
                    self.emit(Div, x, s, s)
                }),
                Min | Max => {
                    if ta.is_none() && tb.is_none() {
                        None
                    } else {
                        let cond = if i.op == Min { self.emit(Leq, a, b, b) } else { self.emit(Geq, a, b, b) };
                        Some(self.emit(Select, cond, ta.unwrap_or(zero), tb.unwrap_or(zero)))
                    }
                }
                Select => {
                    // the condition's tangent is zero almost everywhere
                    let _ = ta;
                    if tb.is_none() && tc.is_none() {
                        None
                    } else {
                        Some(self.emit(Select, i.a, tb.unwrap_or(zero), tc.unwrap_or(zero)))
                    }
                }
                Sign | Floor | Ceil | Factorial | Lt | Leq | Gt | Geq | Eq | Neq | And | Or | Xor | Not => None,
                Copy => unreachable!(),
            };
            match out {
                Some(o) => {
                    t.insert(d, o);
                }
                None => {
                    t.remove(&d);
                }
            }
        }
        t
    }

    /// Reverse mode over the instructions `primal` (already emitted, straight-line, each register written once):
    /// `seeds` gives the adjoint register of some of the primal's results. For every register the primal reads
    /// but does not write, other than literals, the adjoint is accumulated into `acc(r)` (a register, read and
    /// written once: `acc(r) = acc(r) + Σ contributions`) when `acc(r)` is Some. Returns nothing; the emitted
    /// instructions do the accumulation.
    pub fn adjoint(
        &mut self,
        primal: std::ops::Range<usize>,
        seeds: &[(u32, u32)],
        acc: &dyn Fn(u32) -> Option<u32>,
    ) {
        use TOp::*;
        let prim: Vec<Ins> = self.ins[primal].to_vec();
        let defined: std::collections::HashSet<u32> = prim.iter().map(|i| i.d).collect();
        let mut adj: HashMap<u32, u32> = HashMap::new();
        let add = |b: &mut Builder, r: u32, v: u32, adj: &mut HashMap<u32, u32>| {
            if b.regs.literal_value(r).is_some() {
                return;
            }
            let n = match adj.get(&r) {
                Some(&o) => b.emit(Add, o, v, v),
                None => v,
            };
            adj.insert(r, n);
        };
        for &(r, s) in seeds {
            add(self, r, s, &mut adj);
        }
        for i in prim.iter().rev() {
            let Some(ad) = adj.remove(&i.d) else { continue };
            let (a, b, c, d) = (i.a, i.b, i.c, i.d);
            let lit_b = self.regs.literal_value(b).is_some();
            match i.op {
                Copy => add(self, a, ad, &mut adj),
                Add => {
                    add(self, a, ad, &mut adj);
                    add(self, b, ad, &mut adj);
                }
                Sub => {
                    add(self, a, ad, &mut adj);
                    if !lit_b {
                        let n = self.emit(Neg, ad, 0, 0);
                        add(self, b, n, &mut adj);
                    }
                }
                Mul => {
                    if self.regs.literal_value(a).is_none() {
                        let x = self.emit(Mul, ad, b, b);
                        add(self, a, x, &mut adj);
                    }
                    if !lit_b {
                        let y = self.emit(Mul, ad, a, a);
                        add(self, b, y, &mut adj);
                    }
                }
                Div => {
                    if self.regs.literal_value(a).is_none() {
                        let x = self.emit(Div, ad, b, b);
                        add(self, a, x, &mut adj);
                    }
                    if !lit_b {
                        // -ad d / b
                        let m = self.emit(Mul, ad, d, d);
                        let q = self.emit(Div, m, b, b);
                        let n = self.emit(Neg, q, 0, 0);
                        add(self, b, n, &mut adj);
                    }
                }
                Neg => {
                    let n = self.emit(Neg, ad, 0, 0);
                    add(self, a, n, &mut adj);
                }
                Pow => {
                    if self.regs.literal_value(a).is_none() {
                        let one = self.lit(1.0);
                        let bm1 = self.emit(Sub, b, one, one);
                        let pw = self.emit(Pow, a, bm1, bm1);
                        let f = self.emit(Mul, b, pw, pw);
                        let x = self.emit(Mul, ad, f, f);
                        let x = self.zero_if_zero(ad, x);
                        add(self, a, x, &mut adj);
                    }
                    if !lit_b {
                        let l = self.emit(Ln, a, 0, 0);
                        let f = self.emit(Mul, d, l, l);
                        let f = self.zero_if_zero(d, f);
                        let y = self.emit(Mul, ad, f, f);
                        let y = self.zero_if_zero(ad, y);
                        add(self, b, y, &mut adj);
                    }
                }
                Exp => {
                    let x = self.emit(Mul, ad, d, d);
                    add(self, a, x, &mut adj);
                }
                Ln => {
                    let x = self.emit(Div, ad, a, a);
                    let x = self.zero_if_zero(ad, x);
                    add(self, a, x, &mut adj);
                }
                Log10 => {
                    let l = self.lit(core::f64::consts::LN_10);
                    let m = self.emit(Mul, a, l, l);
                    let x = self.emit(Div, ad, m, m);
                    let x = self.zero_if_zero(ad, x);
                    add(self, a, x, &mut adj);
                }
                Sqrt => {
                    let two = self.lit(2.0);
                    let m = self.emit(Mul, two, d, d);
                    let x = self.emit(Div, ad, m, m);
                    let x = self.zero_if_zero(ad, x);
                    add(self, a, x, &mut adj);
                }
                Abs => {
                    let s = self.emit(Sign, a, 0, 0);
                    let x = self.emit(Mul, ad, s, s);
                    add(self, a, x, &mut adj);
                }
                Sin => {
                    let cs = self.emit(Cos, a, 0, 0);
                    let x = self.emit(Mul, ad, cs, cs);
                    add(self, a, x, &mut adj);
                }
                Cos => {
                    let sn = self.emit(Sin, a, 0, 0);
                    let m = self.emit(Mul, ad, sn, sn);
                    let x = self.emit(Neg, m, 0, 0);
                    add(self, a, x, &mut adj);
                }
                Tan => {
                    let one = self.lit(1.0);
                    let d2 = self.emit(Mul, d, d, d);
                    let f = self.emit(Add, one, d2, d2);
                    let x = self.emit(Mul, ad, f, f);
                    add(self, a, x, &mut adj);
                }
                Sinh => {
                    let ch = self.emit(Cosh, a, 0, 0);
                    let x = self.emit(Mul, ad, ch, ch);
                    add(self, a, x, &mut adj);
                }
                Cosh => {
                    let sh = self.emit(Sinh, a, 0, 0);
                    let x = self.emit(Mul, ad, sh, sh);
                    add(self, a, x, &mut adj);
                }
                Tanh => {
                    let one = self.lit(1.0);
                    let d2 = self.emit(Mul, d, d, d);
                    let f = self.emit(Sub, one, d2, d2);
                    let x = self.emit(Mul, ad, f, f);
                    add(self, a, x, &mut adj);
                }
                Asin | Acos => {
                    let f = self.arc_slope(a);
                    let x = self.emit(Mul, ad, f, f);
                    let x = if i.op == Acos { self.emit(Neg, x, 0, 0) } else { x };
                    add(self, a, x, &mut adj);
                }
                Atan => {
                    let one = self.lit(1.0);
                    let a2 = self.emit(Mul, a, a, a);
                    let s = self.emit(Add, one, a2, a2);
                    let x = self.emit(Div, ad, s, s);
                    add(self, a, x, &mut adj);
                }
                Min | Max => {
                    let zero = self.lit(0.0);
                    let cond = if i.op == Min { self.emit(Leq, a, b, b) } else { self.emit(Geq, a, b, b) };
                    let x = self.emit(Select, cond, ad, zero);
                    add(self, a, x, &mut adj);
                    if !lit_b {
                        let y = self.emit(Select, cond, zero, ad);
                        add(self, b, y, &mut adj);
                    }
                }
                Select => {
                    let zero = self.lit(0.0);
                    let x = self.emit(Select, a, ad, zero);
                    add(self, b, x, &mut adj);
                    if self.regs.literal_value(c).is_none() {
                        let y = self.emit(Select, a, zero, ad);
                        add(self, c, y, &mut adj);
                    }
                }
                Sign | Floor | Ceil | Factorial | Lt | Leq | Gt | Geq | Eq | Neq | And | Or | Xor | Not => {}
            }
        }
        // inputs: accumulate into their registers
        let mut inputs: Vec<(u32, u32)> = adj.into_iter().filter(|(r, _)| !defined.contains(r)).collect();
        inputs.sort_unstable();
        for (r, v) in inputs {
            if let Some(dst) = acc(r) {
                let s = self.emit(Add, dst, v, v);
                self.store(dst, s);
            }
        }
    }

    /// [`Builder::finish`] as a [`Tape`] whose private temporaries ([`Tape::with_private`]) are this builder's
    /// temporaries. Only for a tape whose temporaries nothing reads after it: no other tape (`b.ins` set from another
    /// tape's instructions brings in no temporaries of this builder; the caller must not hand them to another), and
    /// no register returned by this builder is read by the caller after the tape.
    pub fn finish_private(self) -> Tape {
        let temps: Vec<u32> = self.temps.iter().copied().collect();
        Tape::with_private(self.finish(), temps)
    }

    /// The tape, without instructions whose temporary result nothing reads (stores to symbol registers stay).
    pub fn finish(self) -> Vec<Ins> {
        let mut live: std::collections::HashSet<u32> = Default::default();
        let mut keep = vec![false; self.ins.len()];
        for (k, i) in self.ins.iter().enumerate().rev() {
            if !self.temps.contains(&i.d) || live.contains(&i.d) {
                keep[k] = true;
                live.insert(i.a);
                live.insert(i.b);
                live.insert(i.c);
            }
        }
        self.ins.into_iter().zip(keep).filter(|(_, k)| *k).map(|(i, _)| i).collect()
    }
}

/// Degree of every register in the variables `vars` over a tape: 0 constant, 1 affine, 2 anything else.
pub fn degrees(ins: &[Ins], vars: &[u32], regs: &Regs) -> HashMap<u32, u8> {
    use TOp::*;
    let mut deg: HashMap<u32, u8> = vars.iter().map(|&v| (v, 1u8)).collect();
    let g = |deg: &HashMap<u32, u8>, r: u32| deg.get(&r).copied().unwrap_or(0);
    for i in ins {
        let (da, db, dc) = (g(&deg, i.a), g(&deg, i.b), g(&deg, i.c));
        let out = match i.op {
            Copy | Neg => da,
            Add | Sub => da.max(db),
            Mul => (da + db).min(2),
            Div => {
                if db > 0 {
                    2
                } else {
                    da
                }
            }
            Pow => {
                if db > 0 {
                    2
                } else if da == 0 {
                    0
                } else {
                    match regs.literal_value(i.b) {
                        Some(e) if e == 1.0 => da,
                        Some(e) if e == 0.0 => 0,
                        _ => 2,
                    }
                }
            }
            Select => {
                if da > 0 {
                    2
                } else {
                    db.max(dc)
                }
            }
            Lt | Leq | Gt | Geq | Eq | Neq | And | Or | Xor | Min | Max => {
                if da.max(db) > 0 {
                    2
                } else {
                    0
                }
            }
            _ => {
                if da > 0 {
                    2
                } else {
                    0
                }
            }
        };
        if out > 0 {
            deg.insert(i.d, out);
        } else {
            deg.remove(&i.d);
        }
    }
    deg
}
