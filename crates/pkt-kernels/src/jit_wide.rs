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
//! Values are kept in `ymm4` to `ymm15` between tape instructions (a cache per group of lanes, `Cache`: what is
//! read again before the next call stays, the value read the latest is replaced): an operand the cache holds is
//! read from its register, which holds the bits of the file (or, for an unstored private temporary, the bits the
//! interpreter stores), so every operation, its order and its operands' bits are the interpreter's; only loads go.
//! Every result is stored, as by the interpreter, except a private temporary of the tape (`Tape::with_private`:
//! written once, read only after, read by nothing after the tape): it is stored only where a later read needs the
//! file (its register is replaced first, or a call reads it, or it is read after a call). A destination that is
//! also an operand is read before it is written (per group of lanes, which are disjoint memory); a write drops the
//! old value from the cache; a call stores what it needs and clears the cache (it clobbers every vector register).
//!
//! Registers used: `rbx` (callee-saved: pushed and popped) holds `r`; `ymm0` to `ymm3` scratch, `ymm4` to `ymm15`
//! the cache; `rdi`, `rsi`, `rax` for the calls. The System V calling convention is used on every OS (`extern "sysv64"`), so every vector register is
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
    /// A 256-bit VEX instruction: `op reg, vvvv, rm [, imm8]` (vector registers 0..15).
    fn vex(&mut self, map: u8, op: u8, reg: u8, vvvv: u8, rm: Rm, imm: Option<u8>) {
        debug_assert!(reg < 16 && vvvv < 16);
        let inv_v = (!vvvv & 0xf) << 3;
        // R̄: the complement of bit 3 of `reg`; B̄: of bit 3 of a register `rm`
        let inv_r = if reg < 8 { 0x80 } else { 0 };
        let inv_b = match rm {
            Rm::Reg(x) if x >= 8 => 0,
            _ => 0x20,
        };
        if map == M0F && inv_b != 0 {
            // two-byte VEX: R̄ v̄v̄v̄v̄ L pp
            self.b.extend_from_slice(&[0xc5, inv_r | inv_v | 0x04 | P66]);
        } else {
            // three-byte VEX: R̄ X̄ B̄ mmmmm, W v̄v̄v̄v̄ L pp (W = 0)
            self.b.extend_from_slice(&[0xc4, inv_r | 0x40 | inv_b | map, inv_v | 0x04 | P66]);
        }
        self.b.push(op);
        let imm_len = usize::from(imm.is_some());
        let reg = reg & 7;
        match rm {
            Rm::Reg(x) => {
                debug_assert!(x < 16);
                self.b.push(0xc0 | (reg << 3) | (x & 7));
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
    /// `y = rm` (a load, or a register move)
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

/// The first vector register of the value cache (`ymm4` to `ymm15`; `ymm0` to `ymm3` are scratch).
const CACHE0: u8 = 4;
const NCACHE: usize = 12;

/// A cache entry: the vector register `CACHE0 + slot` holds group `g` of tape register `reg`; `dirty`: not stored
/// (a private temporary, [`crate::tape::Tape::with_private`]), else the same bits as the file.
#[derive(Clone, Copy)]
struct Slot {
    reg: u32,
    g: usize,
    dirty: bool,
}

/// No use (before the next call, or at all).
const NEVER: usize = usize::MAX;

/// The uses of every register in a tape, for the cache's choices.
struct Uses {
    /// per register: the indices of the instructions that read it, ascending (each once)
    at: std::collections::HashMap<u32, Vec<usize>>,
    /// per instruction k: the index of the first call (not native) at or after k; the tape's length if none
    call_from: Vec<usize>,
}

impl Uses {
    fn new(ins: &[Ins]) -> Uses {
        let mut at: std::collections::HashMap<u32, Vec<usize>> = Default::default();
        for (k, i) in ins.iter().enumerate() {
            let used: &[u32] = match i.op {
                TOp::Copy | TOp::Neg | TOp::Abs => &[i.a],
                TOp::Select => &[i.a, i.b, i.c],
                op if native(op) => &[i.a, i.b],
                // the interpreter reads every operand field
                _ => &[i.a, i.b, i.c],
            };
            for &r in used {
                let v = at.entry(r).or_default();
                if v.last() != Some(&k) {
                    v.push(k);
                }
            }
        }
        let mut call_from = vec![ins.len(); ins.len() + 1];
        for k in (0..ins.len()).rev() {
            call_from[k] = if native(ins[k].op) { call_from[k + 1] } else { k };
        }
        Uses { at, call_from }
    }
    /// The first instruction after `k` that reads `r`, or None.
    fn next(&self, r: u32, k: usize) -> Option<usize> {
        let v = self.at.get(&r)?;
        v.get(v.partition_point(|&u| u <= k)).copied()
    }
    /// Whether an instruction at `k` or later reads `r`.
    fn read_from(&self, r: u32, k: usize) -> bool {
        self.at.get(&r).is_some_and(|v| v.last().is_some_and(|&u| u >= k))
    }
    /// The first instruction after `k` that reads `r` from the cache: before the next call (a call reads the file
    /// and clears the cache); else `NEVER`.
    fn next_cached(&self, r: u32, k: usize) -> usize {
        match self.next(r, k) {
            Some(u) if u < self.call_from[k + 1] => u,
            _ => NEVER,
        }
    }
}

/// The value cache of `emit`: recently computed or loaded values kept in `ymm4` to `ymm15` between tape
/// instructions, chosen by next use (the farthest is replaced). Every read of a cached value takes the register,
/// whose bits are the file's (written there by the same instruction), or for a dirty entry the bits the
/// interpreter would have stored; so the operations, their order and their operands' bits are unchanged.
struct Cache {
    slots: [Option<Slot>; NCACHE],
}

impl Cache {
    fn find(&self, reg: u32, g: usize) -> Option<usize> {
        self.slots.iter().position(|s| matches!(s, Some(s) if s.reg == reg && s.g == g))
    }
    /// A slot to take for a value next read at `need` (`NEVER`: never from the cache) at instruction `k`, not one
    /// of `pin`: the one whose value is next read the latest, if later than `need` (None: keep the others). A
    /// dirty value still read later (by the cache or a call) is stored first.
    fn take(&mut self, a: &mut Asm, u: &Uses, k: usize, need: usize, pin: &[usize], w: usize) -> Option<usize> {
        if need == NEVER {
            return None;
        }
        // (when it is next read from the cache, a free or dead slot latest; slot)
        let mut best: Option<(usize, u8, usize)> = None;
        for (j, s) in self.slots.iter().enumerate() {
            if pin.contains(&j) {
                continue;
            }
            let score = match s {
                None => (NEVER, 2),
                Some(s) => {
                    let nc = u.next_cached(s.reg, k);
                    if nc != NEVER {
                        (nc, 0)
                    } else if s.dirty && u.next(s.reg, k).is_some() {
                        // read after the next call: stored, now or at the call
                        (NEVER, 0)
                    } else {
                        (NEVER, 1)
                    }
                }
            };
            if best.is_none_or(|b| (score.0, score.1) > (b.0, b.1)) {
                best = Some((score.0, score.1, j));
            }
        }
        let (nc, _, j) = best?;
        if nc <= need {
            return None;
        }
        self.evict(a, u, k, j, w);
        Some(j)
    }
    /// Empty slot `j`, storing a dirty value that is read at instruction `k` or later.
    fn evict(&mut self, a: &mut Asm, u: &Uses, k: usize, j: usize, w: usize) {
        if let Some(s) = self.slots[j].take() {
            if s.dirty && u.read_from(s.reg, k) {
                a.store(CACHE0 + j as u8, off(s.reg, s.g, w));
            }
        }
    }
}

/// The offset of group `g` (four lanes) of register `r` in a `w`-lane file.
fn off(r: u32, g: usize, w: usize) -> i32 {
    (r as usize * w * 8 + 32 * g) as i32
}

/// The code of one tape at `w` lanes; `calls[k]` is where the `k`-th called instruction is kept (in order).
/// `private`: the tape's private temporaries (sorted), which are stored only where a later read needs it.
fn emit(ins: &[Ins], private: &[u32], w: usize, calls: &mut dyn Iterator<Item = *const Ins>, shim: usize) -> Vec<u8> {
    let mut a = Asm { b: Vec::with_capacity(ins.len() * 24 * (w / 4) + 64), fix: vec![] };
    // push rbx; mov rbx, rdi
    a.b.extend_from_slice(&[0x53, 0x48, 0x89, 0xfb]);
    let u = Uses::new(ins);
    let mut c = Cache { slots: [None; NCACHE] };
    let is_private = |r: u32| private.binary_search(&r).is_ok();
    for (k, i) in ins.iter().enumerate() {
        if !native(i.op) {
            // the interpreter reads the file and the call clobbers every vector register: store the dirty values
            // still read (by this call or later), then forget the cache
            for j in 0..NCACHE {
                if let Some(s) = c.slots[j].take() {
                    if s.dirty && u.read_from(s.reg, k) {
                        a.store(CACHE0 + j as u8, off(s.reg, s.g, w));
                    }
                }
            }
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
            emit_one(&mut a, &mut c, &u, k, i, g, w, is_private(i.d));
        }
    }
    // every dirty value left is a private temporary that no later instruction reads: nothing reads it after the tape
    // vzeroupper; pop rbx; ret
    a.vzeroupper();
    a.b.extend_from_slice(&[0x5b, 0xc3]);
    a.finish()
}

/// Group `g` of the native instruction `i` (the `k`-th): the interpreter's operations on its operands, read from
/// the cache where it holds them; the result into the cache or `ymm0`, stored unless `private` (then only if it is
/// read where the cache does not hold it).
#[allow(clippy::too_many_arguments)]
fn emit_one(a: &mut Asm, c: &mut Cache, u: &Uses, k: usize, i: &Ins, g: usize, w: usize, private: bool) {
    // every operand the cache holds stays there for this instruction (a slot taken for another operand or for the
    // result is none of them)
    let mut pin: Vec<usize> = Vec::with_capacity(4);
    for r in [i.a, i.b, i.c] {
        if let Some(j) = c.find(r, g) {
            pin.push(j);
        }
    }
    // an operand in a vector register: the cache's, or loaded into the cache (read again soon) or `scratch`
    let reg = |a: &mut Asm, c: &mut Cache, pin: &mut Vec<usize>, r: u32, scratch: u8| -> u8 {
        if let Some(j) = c.find(r, g) {
            pin.push(j);
            return CACHE0 + j as u8;
        }
        match c.take(a, u, k, u.next_cached(r, k), pin, w) {
            Some(j) => {
                a.load(CACHE0 + j as u8, Rm::File(off(r, g, w)));
                c.slots[j] = Some(Slot { reg: r, g, dirty: false });
                pin.push(j);
                CACHE0 + j as u8
            }
            None => {
                a.load(scratch, Rm::File(off(r, g, w)));
                scratch
            }
        }
    };
    // an operand as `r/m`: a register when cached (or worth caching), else the file
    let rm = |a: &mut Asm, c: &mut Cache, pin: &mut Vec<usize>, r: u32| -> Rm {
        if let Some(j) = c.find(r, g) {
            pin.push(j);
            return Rm::Reg(CACHE0 + j as u8);
        }
        match c.take(a, u, k, u.next_cached(r, k), pin, w) {
            Some(j) => {
                a.load(CACHE0 + j as u8, Rm::File(off(r, g, w)));
                c.slots[j] = Some(Slot { reg: r, g, dirty: false });
                pin.push(j);
                Rm::Reg(CACHE0 + j as u8)
            }
            None => Rm::File(off(r, g, w)),
        }
    };
    // the operands, in the interpreter's order, then the destination (not one of the operands' registers)
    enum Plan {
        Copy(Rm),
        Bin(u8, u8, Rm),
        Unary(u8, u8, usize),
        Cmp(u8, Rm, i32),
        MinMax(u8, u8, i32),
        Select(u8, u8, Rm),
    }
    let plan = match i.op {
        TOp::Copy => {
            let s = match c.find(i.a, g) {
                Some(j) => {
                    pin.push(j);
                    Rm::Reg(CACHE0 + j as u8)
                }
                None => Rm::File(off(i.a, g, w)),
            };
            Plan::Copy(s)
        }
        TOp::Add | TOp::Sub | TOp::Mul | TOp::Div => {
            let op = match i.op {
                TOp::Add => ADDPD,
                TOp::Sub => SUBPD,
                TOp::Mul => MULPD,
                _ => DIVPD,
            };
            let x = reg(a, c, &mut pin, i.a, 0);
            let y = rm(a, c, &mut pin, i.b);
            Plan::Bin(op, x, y)
        }
        TOp::Neg | TOp::Abs => {
            let (op, k) = if i.op == TOp::Neg { (XORPD, K_SIGN) } else { (ANDPD, K_ABS) };
            let x = reg(a, c, &mut pin, i.a, 0);
            Plan::Unary(op, x, k)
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
            let x = reg(a, c, &mut pin, i.a, 0);
            let y = rm(a, c, &mut pin, i.b);
            Plan::Cmp(x, y, pred)
        }
        TOp::Min | TOp::Max => {
            let pred = if i.op == TOp::Min { _CMP_LE_OQ } else { _CMP_GE_OQ };
            let x = reg(a, c, &mut pin, i.a, 1);
            let y = reg(a, c, &mut pin, i.b, 2);
            Plan::MinMax(x, y, pred)
        }
        TOp::Select => {
            let x = reg(a, c, &mut pin, i.a, 1);
            let z = reg(a, c, &mut pin, i.c, 2);
            let y = rm(a, c, &mut pin, i.b);
            Plan::Select(x, z, y)
        }
        _ => unreachable!("native operations only"),
    };
    // the destination: a cache slot if its value is read again soon, else ymm0
    let nd = u.next_cached(i.d, k);
    let slot = c.take(a, u, k, nd, &pin, w);
    let mut y = slot.map_or(0, |j| CACHE0 + j as u8);
    match plan {
        // a cached value copied to a register not kept in the cache: stored from its own register
        Plan::Copy(Rm::Reg(x)) if slot.is_none() => y = x,
        Plan::Copy(s) => a.load(y, s),
        Plan::Bin(op, x, s) => a.op(op, y, x, s),
        Plan::Unary(op, x, kk) => a.op(op, y, x, Rm::Konst(kk)),
        Plan::Cmp(x, s, pred) => {
            a.cmp(y, x, s, pred);
            a.op(ANDPD, y, y, Rm::Konst(K_ONE));
        }
        Plan::MinMax(x, z, pred) => {
            // y is none of x, z (a slot not pinned, or ymm0)
            a.cmp(3, x, Rm::Reg(z), pred); // pick a
            a.blend(y, z, Rm::Reg(x), 3); // pick a ? a : b
            a.cmp(3, x, Rm::Reg(z), _CMP_UNORD_Q);
            a.blend(y, y, Rm::Konst(K_NAN), 3); // unordered ? NaN : that
        }
        Plan::Select(x, z, s) => {
            a.cmp(3, x, Rm::Konst(K_ZERO), _CMP_NEQ_UQ); // a != 0 (NaN too)
            a.blend(y, z, s, 3); // a != 0 ? b : c
        }
    }
    // the old value of d (d is one of the operands, or a register written again) is gone
    if let Some(j) = c.find(i.d, g) {
        if Some(j) != slot {
            debug_assert!(!c.slots[j].is_some_and(|s| s.dirty), "a private temporary written twice");
            c.slots[j] = None;
        }
    }
    let dirty = private && slot.is_some();
    if !dirty && (!private || u.next(i.d, k).is_some()) {
        a.store(y, off(i.d, g, w));
    }
    if let Some(j) = slot {
        c.slots[j] = Some(Slot { reg: i.d, g, dirty });
    }
}

/// Compile `tapes` (each `None` if empty) at `w` lanes into one module.
fn compile_at<const W: usize>(tapes: &[(&[Ins], &[u32])], stats: &mut Stats) -> Result<Vec<Option<WideCode>>, String> {
    // `stats`: tapes and instructions are counted by the caller (once for both lane counts)
    let err = |e: &dyn std::fmt::Display| format!("jit (wide): {e}");
    let nreg = tapes.iter().map(|t| crate::tape::regs_used(t.0)).max().unwrap_or(0);
    // offsets are 32-bit: 8 W (register index + 1) must fit
    if nreg.checked_mul(8 * W).is_none_or(|b| b > i32::MAX as usize) {
        return Err(format!("jit (wide): {nreg} registers of {W} lanes, too many for 32-bit offsets"));
    }
    let calls: Arc<[Ins]> = tapes.iter().flat_map(|t| t.0.iter()).filter(|i| !native(i.op)).copied().collect();
    let jb = JITBuilder::with_flags(&[("unwind_info", "false")], default_libcall_names()).map_err(|e| err(&e))?;
    // owned from the start, so an error below frees the module's memory (`Owner::drop`)
    let mut owner = Owner(Some(JITModule::new(jb)));
    let module = owner.0.as_mut().expect("just made");
    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(I64));
    let mut next = calls.iter().map(|i| i as *const Ins);
    let shim = call_interpreter::<W> as unsafe extern "sysv64" fn(*mut [f64; W], *const Ins) as usize;
    let mut ids = Vec::with_capacity(tapes.len());
    for &(t, private) in tapes {
        if t.is_empty() {
            ids.push(None);
            continue;
        }
        let bytes = emit(t, private, W, &mut next, shim);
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
            f.map(|f| WideCode { f, lanes: W, nreg: crate::tape::regs_used(t.0), _owner: owner.clone(), _calls: calls.clone() })
        })
        .collect())
}

/// Per tape: its code at 8 lanes and at 16.
pub(super) type Codes = Vec<[Option<WideCode>; 2]>;

/// Compile `tapes` at 8 and 16 lanes: per tape `[code at 8, code at 16]`.
pub(super) fn compile(tapes: &[(&[Ins], &[u32])]) -> Result<(Codes, Stats), String> {
    let mut stats = Stats {
        tapes: tapes.iter().filter(|t| !t.0.is_empty()).count(),
        instructions: tapes.iter().map(|t| t.0.len()).sum(),
        ..Stats::default()
    };
    let c8 = compile_at::<8>(tapes, &mut stats)?;
    let c16 = compile_at::<16>(tapes, &mut stats)?;
    Ok((c8.into_iter().zip(c16).map(|(a, b)| [a, b]).collect(), stats))
}
