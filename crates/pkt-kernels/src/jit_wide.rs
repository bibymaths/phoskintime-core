//! AVX2 machine code for tapes on 8 and 16 lanes, written directly (Cranelift's x86-64 backend has 128-bit vectors
//! only). One function per tape, `extern "sysv64" fn(r: *mut f64)` over the interpreter's register file
//! (`[[f64; W]]`, register `k` at `r + 8 W k`), its bytes placed in a Cranelift JIT module (`define_function_bytes`),
//! which owns the executable memory as for the one-lane code.
//!
//! Each tape instruction becomes, per group of four lanes (`W / 4` groups), the instructions the AVX2 interpreter
//! (`lanes::avx2`, `Lanes<4> for Avx2`) executes for it, on the same operands in the same order:
//! - `Copy`: `vmovupd`; `Add`, `Sub`, `Mul`, `Div`: `vaddpd` / `vsubpd` / `vmulpd` / `vdivpd` with `a` the first
//!   source and `b` the second; `Neg`: `vxorpd` with -0.0; `Abs`: `vandpd` with the complement of -0.0 (the
//!   interpreter's `vandnpd` of -0.0: the same bits);
//! - `Lt`, `Leq`, `Gt`, `Geq`, `Eq`, `Neq`: `vcmppd` with the interpreter's predicate, then `vandpd` with 1.0;
//! - `Min`, `Max`: compare (`LE_OQ` / `GE_OQ`), `vblendvpd` of `b` and `a`, then `vblendvpd` with NaN where the
//!   operands are unordered; `Select`: `vblendvpd` of `c` and `b` under `a != 0` (`NEQ_UQ` with 0);
//! - every other operation (the transcendental functions; `And`, `Or`, `Xor`, `Not`, `Sign`): a call of the
//!   interpreter itself on that one instruction (`lanes::eval_unchecked`), so its bits are the interpreter's by
//!   construction.
//!
//! No value is kept in a register between tape instructions: every operand is loaded and every result stored, so a
//! read after a write sees the new value as in the sequential interpreter, and a destination that is also an
//! operand is read before it is written (per group of lanes, which are disjoint memory).
//!
//! Registers used: `rbx` (callee-saved: pushed and popped) holds `r`; `ymm0` to `ymm3`; `rdi`, `rsi`, `rax` for the
//! calls. The System V calling convention is used on every OS (`extern "sysv64"`), so every vector register is
//! caller-saved; `vzeroupper` before each call and before returning. Constants (-0.0, its complement, 1.0, 0.0,
//! NaN; 32 bytes each) follow the code and are read RIP-relative.

use super::imp::Owner;
use super::Stats;
use crate::tape::{Ins, TOp};
use cranelift_codegen::ir::types::I64;
use cranelift_codegen::ir::AbiParam;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, Module};
use std::arch::x86_64::{_CMP_EQ_OQ, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ, _CMP_NEQ_UQ, _CMP_UNORD_Q};
use std::sync::Arc;

type WideEntry = unsafe extern "sysv64" fn(*mut f64);

/// Machine code of one tape for `lanes` lanes.
#[derive(Clone)]
pub struct WideCode {
    f: WideEntry,
    lanes: usize,
    nreg: usize,
    _owner: Arc<Owner>,
    /// the instructions the code calls the interpreter for (it holds pointers into this)
    _calls: Arc<[Ins]>,
}

impl WideCode {
    /// Run the tape on the register file `r`.
    ///
    /// # Safety
    /// `W` must be the lane count the code was made for (`lanes`), and `r.len()` at least the number of registers
    /// the tape uses (its `Tape::regs`). The CPU must have AVX2 (the code was only made where it has).
    #[inline(always)]
    pub(crate) unsafe fn run_unchecked<const W: usize>(&self, r: &mut [[f64; W]]) {
        debug_assert!(self.lanes == W && r.len() >= self.nreg);
        // SAFETY: the code reads and writes only the registers below `nreg` of a `W`-lane file (its offsets were
        // computed from the tape's indices and `W`), which `r` has (the caller's precondition); `r` is borrowed
        // mutably for the call; the module and the called instructions are alive (`_owner`, `_calls`).
        unsafe { (self.f)(r.as_mut_ptr() as *mut f64) }
    }
}

/// The interpreter on one instruction (the operations the code does not do itself).
///
/// # Safety
/// `p` points to a `W`-lane register file with every register `i` names, and nothing else accesses it.
unsafe extern "sysv64" fn call_interpreter<const W: usize>(p: *mut [f64; W], i: *const Ins) {
    // SAFETY: `i` points into the code's `_calls`, alive while the code runs
    let i = unsafe { &*i };
    let n = i.a.max(i.b).max(i.c).max(i.d) as usize + 1;
    // SAFETY: the caller's precondition (the code is called with a file of at least the tape's registers)
    let r = unsafe { std::slice::from_raw_parts_mut(p, n) };
    // SAFETY: every index of `i` is below n = r.len()
    unsafe { crate::lanes::eval_unchecked::<W>(std::slice::from_ref(i), r) }
}

/// Whether an operation is done by the code itself (else by a call of the interpreter).
pub fn native(op: TOp) -> bool {
    matches!(
        op,
        TOp::Copy
            | TOp::Add
            | TOp::Sub
            | TOp::Mul
            | TOp::Div
            | TOp::Neg
            | TOp::Abs
            | TOp::Lt
            | TOp::Leq
            | TOp::Gt
            | TOp::Geq
            | TOp::Eq
            | TOp::Neq
            | TOp::Min
            | TOp::Max
            | TOp::Select
    )
}

// the constants after the code, 32 bytes (four lanes) each
const K_SIGN: usize = 0;
const K_ABS: usize = 1;
const K_ONE: usize = 2;
const K_ZERO: usize = 3;
const K_NAN: usize = 4;
const CONSTS: [u64; 5] = [0x8000_0000_0000_0000, 0x7fff_ffff_ffff_ffff, 0x3ff0_0000_0000_0000, 0, 0x7ff8_0000_0000_0000];

/// An operand of a VEX instruction's ModRM `r/m` field.
#[derive(Clone, Copy)]
enum Rm {
    /// a vector register
    Reg(u8),
    /// `[rbx + disp32]`: a register-file group
    File(i32),
    /// `[rip + disp32]` to a constant
    Konst(usize),
}

// VEX opcode maps and prefixes
const M0F: u8 = 1;
const M0F3A: u8 = 3;
const P66: u8 = 1;
// opcodes (map 0F, prefix 66, 256-bit)
const MOVUPD_LOAD: u8 = 0x10;
const MOVUPD_STORE: u8 = 0x11;
const ANDPD: u8 = 0x54;
const XORPD: u8 = 0x57;
const ADDPD: u8 = 0x58;
const MULPD: u8 = 0x59;
const SUBPD: u8 = 0x5c;
const DIVPD: u8 = 0x5e;
const CMPPD: u8 = 0xc2;
// map 0F3A, W0
const BLENDVPD: u8 = 0x4b;

struct Asm {
    b: Vec<u8>,
    /// RIP-relative fixups: (position of the disp32, end of the instruction, constant)
    fix: Vec<(usize, usize, usize)>,
}

impl Asm {
    /// A 256-bit VEX instruction: `op reg, vvvv, rm [, imm8]` (registers 0..7 only: no R/X/B extension).
    fn vex(&mut self, map: u8, op: u8, reg: u8, vvvv: u8, rm: Rm, imm: Option<u8>) {
        debug_assert!(reg < 8 && vvvv < 16);
        let inv_v = (!vvvv & 0xf) << 3;
        if map == M0F {
            // two-byte VEX: R̄ v̄v̄v̄v̄ L pp
            self.b.extend_from_slice(&[0xc5, 0x80 | inv_v | 0x04 | P66]);
        } else {
            // three-byte VEX: R̄ X̄ B̄ mmmmm, W v̄v̄v̄v̄ L pp (W = 0)
            self.b.extend_from_slice(&[0xc4, 0xe0 | map, inv_v | 0x04 | P66]);
        }
        self.b.push(op);
        let imm_len = usize::from(imm.is_some());
        match rm {
            Rm::Reg(x) => {
                debug_assert!(x < 8);
                self.b.push(0xc0 | (reg << 3) | x);
            }
            Rm::File(disp) => {
                // mod 10, r/m 011 (rbx): [rbx + disp32]
                self.b.push(0x80 | (reg << 3) | 3);
                self.b.extend_from_slice(&disp.to_le_bytes());
            }
            Rm::Konst(k) => {
                // mod 00, r/m 101: [rip + disp32], relative to the end of the instruction
                self.b.push((reg << 3) | 5);
                let at = self.b.len();
                self.b.extend_from_slice(&[0; 4]);
                self.fix.push((at, at + 4 + imm_len, k));
            }
        }
        if let Some(i) = imm {
            self.b.push(i);
        }
    }
    fn load(&mut self, y: u8, rm: Rm) {
        self.vex(M0F, MOVUPD_LOAD, y, 0, rm, None);
    }
    fn store(&mut self, y: u8, disp: i32) {
        self.vex(M0F, MOVUPD_STORE, y, 0, Rm::File(disp), None);
    }
    /// `y = v op rm`
    fn op(&mut self, op: u8, y: u8, v: u8, rm: Rm) {
        self.vex(M0F, op, y, v, rm, None);
    }
    /// `y = cmp(v, rm)` with predicate `pred`
    fn cmp(&mut self, y: u8, v: u8, rm: Rm, pred: i32) {
        self.vex(M0F, CMPPD, y, v, rm, Some(pred as u8));
    }
    /// `y = mask ? rm : v` per lane (the sign bit of `mask`)
    fn blend(&mut self, y: u8, v: u8, rm: Rm, mask: u8) {
        self.vex(M0F3A, BLENDVPD, y, v, rm, Some(mask << 4));
    }
    fn vzeroupper(&mut self) {
        self.b.extend_from_slice(&[0xc5, 0xf8, 0x77]);
    }
    /// `mov r64, imm64` (rdi 7, rsi 6, rax 0)
    fn mov_imm(&mut self, reg: u8, v: u64) {
        self.b.extend_from_slice(&[0x48, 0xb8 + reg]);
        self.b.extend_from_slice(&v.to_le_bytes());
    }

    /// The constants after the code (32-byte aligned), and the RIP-relative displacements.
    fn finish(mut self) -> Vec<u8> {
        while !self.b.len().is_multiple_of(32) {
            self.b.push(0xcc); // int3: never executed
        }
        let base = self.b.len();
        for &c in &CONSTS {
            for _ in 0..4 {
                self.b.extend_from_slice(&c.to_le_bytes());
            }
        }
        for &(at, end, k) in &self.fix {
            let disp = (base + 32 * k) as i64 - end as i64;
            let disp = i32::try_from(disp).expect("a function far below 2 GB");
            self.b[at..at + 4].copy_from_slice(&disp.to_le_bytes());
        }
        self.b
    }
}

/// The code of one tape at `w` lanes; `calls[k]` is where the `k`-th called instruction is kept (in order).
fn emit(ins: &[Ins], w: usize, calls: &mut dyn Iterator<Item = *const Ins>, shim: usize) -> Vec<u8> {
    let mut a = Asm { b: Vec::with_capacity(ins.len() * 24 * (w / 4) + 64), fix: vec![] };
    // push rbx; mov rbx, rdi
    a.b.extend_from_slice(&[0x53, 0x48, 0x89, 0xfb]);
    let off = |r: u32, g: usize| (r as usize * w * 8 + 32 * g) as i32;
    for i in ins {
        if !native(i.op) {
            let p = calls.next().expect("a kept copy of every called instruction");
            // mov rdi, rbx; mov rsi, &ins; mov rax, shim; vzeroupper; call rax
            a.b.extend_from_slice(&[0x48, 0x89, 0xdf]);
            a.mov_imm(6, p as u64);
            a.mov_imm(0, shim as u64);
            a.vzeroupper();
            a.b.extend_from_slice(&[0xff, 0xd0]);
            continue;
        }
        for g in 0..w / 4 {
            let (ra, rb, rc, rd) = (off(i.a, g), off(i.b, g), off(i.c, g), off(i.d, g));
            match i.op {
                TOp::Copy => a.load(0, Rm::File(ra)),
                TOp::Add | TOp::Sub | TOp::Mul | TOp::Div => {
                    let op = match i.op {
                        TOp::Add => ADDPD,
                        TOp::Sub => SUBPD,
                        TOp::Mul => MULPD,
                        _ => DIVPD,
                    };
                    a.load(0, Rm::File(ra));
                    a.op(op, 0, 0, Rm::File(rb));
                }
                TOp::Neg => {
                    a.load(0, Rm::File(ra));
                    a.op(XORPD, 0, 0, Rm::Konst(K_SIGN));
                }
                TOp::Abs => {
                    a.load(0, Rm::File(ra));
                    a.op(ANDPD, 0, 0, Rm::Konst(K_ABS));
                }
                TOp::Lt | TOp::Leq | TOp::Gt | TOp::Geq | TOp::Eq | TOp::Neq => {
                    let pred = match i.op {
                        TOp::Lt => _CMP_LT_OQ,
                        TOp::Leq => _CMP_LE_OQ,
                        TOp::Gt => _CMP_GT_OQ,
                        TOp::Geq => _CMP_GE_OQ,
                        TOp::Eq => _CMP_EQ_OQ,
                        _ => _CMP_NEQ_UQ,
                    };
                    a.load(0, Rm::File(ra));
                    a.cmp(0, 0, Rm::File(rb), pred);
                    a.op(ANDPD, 0, 0, Rm::Konst(K_ONE));
                }
                TOp::Min | TOp::Max => {
                    let pred = if i.op == TOp::Min { _CMP_LE_OQ } else { _CMP_GE_OQ };
                    a.load(1, Rm::File(ra)); // a
                    a.load(2, Rm::File(rb)); // b
                    a.cmp(3, 1, Rm::Reg(2), pred); // pick a
                    a.blend(0, 2, Rm::Reg(1), 3); // pick a ? a : b
                    a.cmp(3, 1, Rm::Reg(2), _CMP_UNORD_Q);
                    a.blend(0, 0, Rm::Konst(K_NAN), 3); // unordered ? NaN : that
                }
                TOp::Select => {
                    a.load(1, Rm::File(ra));
                    a.cmp(3, 1, Rm::Konst(K_ZERO), _CMP_NEQ_UQ); // a != 0 (NaN too)
                    a.load(2, Rm::File(rc));
                    a.blend(0, 2, Rm::File(rb), 3); // a != 0 ? b : c
                }
                _ => unreachable!("native operations only"),
            }
            a.store(0, rd);
        }
    }
    // vzeroupper; pop rbx; ret
    a.vzeroupper();
    a.b.extend_from_slice(&[0x5b, 0xc3]);
    a.finish()
}

/// Compile `tapes` (each `None` if empty) at `w` lanes into one module.
fn compile_at<const W: usize>(tapes: &[&[Ins]], stats: &mut Stats) -> Result<Vec<Option<WideCode>>, String> {
    // `stats`: tapes and instructions are counted by the caller (once for both lane counts)
    let err = |e: &dyn std::fmt::Display| format!("jit (wide): {e}");
    let nreg = tapes.iter().map(|t| crate::tape::regs_used(t)).max().unwrap_or(0);
    // offsets are 32-bit: 8 W (register index + 1) must fit
    if nreg.checked_mul(8 * W).is_none_or(|b| b > i32::MAX as usize) {
        return Err(format!("jit (wide): {nreg} registers of {W} lanes, too many for 32-bit offsets"));
    }
    let calls: Arc<[Ins]> = tapes.iter().flat_map(|t| t.iter()).filter(|i| !native(i.op)).copied().collect();
    let jb = JITBuilder::with_flags(&[("unwind_info", "false")], default_libcall_names()).map_err(|e| err(&e))?;
    // owned from the start, so an error below frees the module's memory (`Owner::drop`)
    let mut owner = Owner(Some(JITModule::new(jb)));
    let module = owner.0.as_mut().expect("just made");
    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(I64));
    let mut next = calls.iter().map(|i| i as *const Ins);
    let shim = call_interpreter::<W> as unsafe extern "sysv64" fn(*mut [f64; W], *const Ins) as usize;
    let mut ids = Vec::with_capacity(tapes.len());
    for t in tapes {
        if t.is_empty() {
            ids.push(None);
            continue;
        }
        let bytes = emit(t, W, &mut next, shim);
        let id = module.declare_anonymous_function(&sig).map_err(|e| err(&e))?;
        module.define_function_bytes(id, 32, &bytes, &[]).map_err(|e| err(&e))?;
        stats.code_bytes += bytes.len();
        stats.functions += 1;
        ids.push(Some(id));
    }
    module.finalize_definitions().map_err(|e| err(&e))?;
    let fns: Vec<Option<WideEntry>> = ids
        .iter()
        .map(|id| {
            id.map(|id| {
                let p = module.get_finalized_function(id);
                // SAFETY: `p` is the finalised code written by `emit`: a System V function taking one pointer
                unsafe { std::mem::transmute::<*const u8, WideEntry>(p) }
            })
        })
        .collect();
    let owner = Arc::new(owner);
    Ok(tapes
        .iter()
        .zip(fns)
        .map(|(t, f)| {
            f.map(|f| WideCode { f, lanes: W, nreg: crate::tape::regs_used(t), _owner: owner.clone(), _calls: calls.clone() })
        })
        .collect())
}

/// Per tape: its code at 8 lanes and at 16.
pub(super) type Codes = Vec<[Option<WideCode>; 2]>;

/// Compile `tapes` at 8 and 16 lanes: per tape `[code at 8, code at 16]`.
pub(super) fn compile(tapes: &[&[Ins]]) -> Result<(Codes, Stats), String> {
    let mut stats = Stats {
        tapes: tapes.iter().filter(|t| !t.is_empty()).count(),
        instructions: tapes.iter().map(|t| t.len()).sum(),
        ..Stats::default()
    };
    let c8 = compile_at::<8>(tapes, &mut stats)?;
    let c16 = compile_at::<16>(tapes, &mut stats)?;
    Ok((c8.into_iter().zip(c16).map(|(a, b)| [a, b]).collect(), stats))
}
