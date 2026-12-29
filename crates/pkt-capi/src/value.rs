//! The values that cross the C ABI: the keyword arguments of a call (a dict) and its result, as trees. The C++ side
//! builds and reads them with the `pkt_value_*` functions; inside Rust they are [`Value`], and [`Args`] reads a call's
//! arguments by name. Array data is owned by the tree, so the C++ side can hand it to NumPy without a copy.

use crate::{input, slice, Failure, PktModel, PktStatus};
use std::ffi::c_char;

/// What a [`PktValue`] holds.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PktKind {
    PKT_NONE = 0,
    PKT_BOOL = 1,
    PKT_INT = 2,
    PKT_UINT = 3,
    PKT_FLOAT = 4,
    PKT_STR = 5,
    PKT_LIST = 6,
    PKT_TUPLE = 7,
    PKT_DICT = 8,
    /// an array of float64
    PKT_F64 = 9,
    /// an array of uint64
    PKT_U64 = 10,
    /// an array of booleans (one byte each, 0 or 1)
    PKT_BOOLS = 11,
    /// a borrowed model handle (arguments only)
    PKT_MODEL = 12,
}

/// A value: an argument or a result (opaque to C).
#[derive(Debug, Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    Str(String),
    List(Vec<Value>),
    Tuple(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    /// data and shape
    F64(Vec<f64>, Vec<usize>),
    U64(Vec<u64>, Vec<usize>),
    Bools(Vec<bool>, Vec<usize>),
    Model(*const PktModel),
}

/// The opaque handle of the C header.
#[repr(transparent)]
pub struct PktValue(pub(crate) Value);

impl Value {
    pub fn vec_f64(v: Vec<f64>) -> Value {
        let n = v.len();
        Value::F64(v, vec![n])
    }

    /// A row-major matrix.
    pub fn matrix(rows: usize, cols: usize, v: Vec<f64>) -> Result<Value, Failure> {
        Value::array3_of(vec![rows, cols], v)
    }

    /// An array of any shape.
    pub fn array3_of(shape: Vec<usize>, v: Vec<f64>) -> Result<Value, Failure> {
        if shape.iter().product::<usize>() != v.len() {
            return Err(input(format!("internal: {} values of shape {shape:?}", v.len())));
        }
        Ok(Value::F64(v, shape))
    }

    pub fn bools(v: Vec<bool>) -> Value {
        let n = v.len();
        Value::Bools(v, vec![n])
    }

    pub fn u64s(v: &[usize]) -> Value {
        Value::U64(v.iter().map(|&i| i as u64).collect(), vec![v.len()])
    }

    pub fn str(s: impl Into<String>) -> Value {
        Value::Str(s.into())
    }

    pub fn opt<T>(v: Option<T>, f: impl FnOnce(T) -> Value) -> Value {
        v.map_or(Value::None, f)
    }

    pub fn float(v: f64) -> Value {
        Value::Float(v)
    }

    pub fn uint(v: usize) -> Value {
        Value::UInt(v as u64)
    }

    pub fn strs<S: AsRef<str>>(v: &[S]) -> Value {
        Value::List(v.iter().map(|s| Value::str(s.as_ref())).collect())
    }

    pub fn uints(v: &[usize]) -> Value {
        Value::List(v.iter().map(|&i| Value::uint(i)).collect())
    }
}

/// A dict with string keys, built in order.
pub struct Dict(pub Vec<(Value, Value)>);

impl Dict {
    pub fn new() -> Dict {
        Dict(Vec::new())
    }

    pub fn set(&mut self, key: &str, v: Value) {
        self.0.push((Value::str(key), v));
    }

    pub fn value(self) -> Value {
        Value::Dict(self.0)
    }
}

fn shape_error(name: &str) -> Failure {
    input(format!("internal: argument '{name}' has the wrong type"))
}

/// The arguments of a call, by name. The C++ side converts each to its type; a mismatch here is an internal error.
pub struct Args<'a>(pub &'a [(Value, Value)]);

impl<'a> Args<'a> {
    pub fn get(&self, name: &str) -> &'a Value {
        static NONE: NoneValue = NoneValue(Value::None);
        self.0
            .iter()
            .find(|(k, _)| matches!(k, Value::Str(s) if s == name))
            .map_or(&NONE.0, |(_, v)| v)
    }

    pub fn opt<T>(&self, name: &str, f: impl FnOnce(&'a Value) -> Option<T>) -> Result<Option<T>, Failure> {
        match self.get(name) {
            Value::None => Ok(None),
            v => f(v).map(Some).ok_or_else(|| shape_error(name)),
        }
    }

    pub fn need<T>(&self, name: &str, f: impl FnOnce(&'a Value) -> Option<T>) -> Result<T, Failure> {
        f(self.get(name)).ok_or_else(|| shape_error(name))
    }

    pub fn f64(&self, name: &str) -> Result<f64, Failure> {
        self.need(name, as_f64)
    }

    pub fn opt_f64(&self, name: &str) -> Result<Option<f64>, Failure> {
        self.opt(name, as_f64)
    }

    pub fn usize(&self, name: &str) -> Result<usize, Failure> {
        self.need(name, as_usize)
    }

    pub fn opt_usize(&self, name: &str) -> Result<Option<usize>, Failure> {
        self.opt(name, as_usize)
    }

    pub fn opt_bool(&self, name: &str) -> Result<Option<bool>, Failure> {
        self.opt(name, |v| match v {
            Value::Bool(b) => Some(*b),
            _ => None,
        })
    }

    pub fn u64(&self, name: &str) -> Result<u64, Failure> {
        self.need(name, as_u64)
    }

    pub fn opt_u64(&self, name: &str) -> Result<Option<u64>, Failure> {
        self.opt(name, as_u64)
    }

    pub fn bool(&self, name: &str) -> Result<bool, Failure> {
        self.need(name, |v| match v {
            Value::Bool(b) => Some(*b),
            _ => None,
        })
    }

    pub fn str(&self, name: &str) -> Result<&'a str, Failure> {
        self.need(name, as_str)
    }

    pub fn opt_str(&self, name: &str) -> Result<Option<String>, Failure> {
        self.opt(name, |v| as_str(v).map(String::from))
    }

    pub fn strs(&self, name: &str) -> Result<Vec<String>, Failure> {
        self.need(name, as_strs)
    }

    pub fn opt_strs(&self, name: &str) -> Result<Option<Vec<String>>, Failure> {
        self.opt(name, as_strs)
    }

    pub fn vec(&self, name: &str) -> Result<Vec<f64>, Failure> {
        self.need(name, as_vec)
    }

    pub fn opt_vec(&self, name: &str) -> Result<Option<Vec<f64>>, Failure> {
        self.opt(name, as_vec)
    }

    pub fn rows(&self, name: &str) -> Result<Vec<Vec<f64>>, Failure> {
        self.need(name, as_rows)
    }

    pub fn opt_rows(&self, name: &str) -> Result<Option<Vec<Vec<f64>>>, Failure> {
        self.opt(name, as_rows)
    }

    pub fn usizes(&self, name: &str) -> Result<Vec<usize>, Failure> {
        self.need(name, as_usizes)
    }

    pub fn opt_usizes(&self, name: &str) -> Result<Option<Vec<usize>>, Failure> {
        self.opt(name, as_usizes)
    }

    pub fn list(&self, name: &str) -> Result<&'a [Value], Failure> {
        self.need(name, as_list)
    }
}

struct NoneValue(Value);
// Value holds a raw model pointer in one variant; `None` holds nothing
unsafe impl Sync for NoneValue {}

pub fn as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Float(f) => Some(*f),
        _ => None,
    }
}

pub fn as_u64(v: &Value) -> Option<u64> {
    match v {
        Value::UInt(u) => Some(*u),
        _ => None,
    }
}

pub fn as_usize(v: &Value) -> Option<usize> {
    as_u64(v).and_then(|u| usize::try_from(u).ok())
}

pub fn as_str(v: &Value) -> Option<&str> {
    match v {
        Value::Str(s) => Some(s),
        _ => None,
    }
}

pub fn as_list(v: &Value) -> Option<&[Value]> {
    match v {
        Value::List(l) | Value::Tuple(l) => Some(l),
        _ => None,
    }
}

pub fn as_strs(v: &Value) -> Option<Vec<String>> {
    as_list(v)?.iter().map(|s| as_str(s).map(String::from)).collect()
}

pub fn as_usizes(v: &Value) -> Option<Vec<usize>> {
    as_list(v)?.iter().map(as_usize).collect()
}

pub fn as_vec(v: &Value) -> Option<Vec<f64>> {
    match v {
        Value::F64(d, shape) if shape.len() == 1 => Some(d.clone()),
        _ => None,
    }
}

pub fn as_rows(v: &Value) -> Option<Vec<Vec<f64>>> {
    match v {
        Value::F64(d, shape) if shape.len() == 2 => {
            let (n, k) = (shape[0], shape[1]);
            Some((0..n).map(|r| d[r * k..(r + 1) * k].to_vec()).collect())
        }
        _ => None,
    }
}

/// `(id, value)` pairs of a mapping.
pub fn as_values(v: &Value) -> Option<Vec<(String, f64)>> {
    match v {
        Value::Dict(d) => d.iter().map(|(k, v)| Some((as_str(k)?.to_string(), as_f64(v)?))).collect(),
        _ => None,
    }
}

/// Timed changes `[(time, {id: value})]`.
pub type Named = Vec<(f64, Vec<(String, f64)>)>;

pub fn as_changes(v: &Value) -> Option<Named> {
    as_list(v)?
        .iter()
        .map(|c| match as_list(c)? {
            [t, m] => Some((as_f64(t)?, as_values(m)?)),
            _ => None,
        })
        .collect()
}

// ---- the C functions ----

fn boxed(v: Value) -> *mut PktValue {
    Box::into_raw(Box::new(PktValue(v)))
}

#[no_mangle]
pub extern "C" fn pkt_value_none() -> *mut PktValue {
    boxed(Value::None)
}

#[no_mangle]
pub extern "C" fn pkt_value_bool(v: bool) -> *mut PktValue {
    boxed(Value::Bool(v))
}

#[no_mangle]
pub extern "C" fn pkt_value_int(v: i64) -> *mut PktValue {
    boxed(Value::Int(v))
}

#[no_mangle]
pub extern "C" fn pkt_value_uint(v: u64) -> *mut PktValue {
    boxed(Value::UInt(v))
}

#[no_mangle]
pub extern "C" fn pkt_value_float(v: f64) -> *mut PktValue {
    boxed(Value::Float(v))
}

/// A string of `len` bytes of UTF-8 (other bytes are replaced).
///
/// # Safety
/// `p` points to `len` bytes, or `len` is 0.
#[no_mangle]
pub unsafe extern "C" fn pkt_value_str(p: *const u8, len: usize) -> *mut PktValue {
    let bytes = slice(p, len, "str").unwrap_or(&[]);
    boxed(Value::Str(String::from_utf8_lossy(bytes).into_owned()))
}

#[no_mangle]
pub extern "C" fn pkt_value_list() -> *mut PktValue {
    boxed(Value::List(Vec::new()))
}

#[no_mangle]
pub extern "C" fn pkt_value_tuple() -> *mut PktValue {
    boxed(Value::Tuple(Vec::new()))
}

#[no_mangle]
pub extern "C" fn pkt_value_dict() -> *mut PktValue {
    boxed(Value::Dict(Vec::new()))
}

/// A float64 array of shape `shape[0..ndim]`, a copy of `data` (row-major).
///
/// # Safety
/// `shape` points to `ndim` sizes, `data` to their product of values.
#[no_mangle]
pub unsafe extern "C" fn pkt_value_f64(data: *const f64, ndim: usize, shape: *const usize) -> *mut PktValue {
    let shape = slice(shape, ndim, "shape").unwrap_or(&[]).to_vec();
    let n = shape.iter().product();
    boxed(Value::F64(slice(data, n, "data").unwrap_or(&[]).to_vec(), shape))
}

/// A model argument (borrowed: the model must outlive the call).
#[no_mangle]
pub extern "C" fn pkt_value_model(model: *const PktModel) -> *mut PktValue {
    boxed(Value::Model(model))
}

/// Append `item` to a list or tuple; `item` is consumed.
///
/// # Safety
/// `list` is a live list or tuple, `item` a live value not used after.
#[no_mangle]
pub unsafe extern "C" fn pkt_value_push(list: *mut PktValue, item: *mut PktValue) {
    let item = Box::from_raw(item).0;
    if let Value::List(l) | Value::Tuple(l) = &mut (*list).0 {
        l.push(item);
    }
}

/// Set `dict[key] = item`; `key` and `item` are consumed.
///
/// # Safety
/// `dict` is a live dict, `key` and `item` live values not used after.
#[no_mangle]
pub unsafe extern "C" fn pkt_value_set(dict: *mut PktValue, key: *mut PktValue, item: *mut PktValue) {
    let (key, item) = (Box::from_raw(key).0, Box::from_raw(item).0);
    if let Value::Dict(d) = &mut (*dict).0 {
        d.push((key, item));
    }
}

/// Free a value made by a `pkt_value_*` constructor or returned by a call; null is allowed.
///
/// # Safety
/// `v` is null or a live value not freed before.
#[no_mangle]
pub unsafe extern "C" fn pkt_value_free(v: *mut PktValue) {
    if !v.is_null() {
        drop(Box::from_raw(v));
    }
}

/// # Safety
/// `v` is a live value (all the readers below).
#[no_mangle]
pub unsafe extern "C" fn pkt_value_kind(v: *const PktValue) -> PktKind {
    match (*v).0 {
        Value::None => PktKind::PKT_NONE,
        Value::Bool(_) => PktKind::PKT_BOOL,
        Value::Int(_) => PktKind::PKT_INT,
        Value::UInt(_) => PktKind::PKT_UINT,
        Value::Float(_) => PktKind::PKT_FLOAT,
        Value::Str(_) => PktKind::PKT_STR,
        Value::List(_) => PktKind::PKT_LIST,
        Value::Tuple(_) => PktKind::PKT_TUPLE,
        Value::Dict(_) => PktKind::PKT_DICT,
        Value::F64(..) => PktKind::PKT_F64,
        Value::U64(..) => PktKind::PKT_U64,
        Value::Bools(..) => PktKind::PKT_BOOLS,
        Value::Model(_) => PktKind::PKT_MODEL,
    }
}

/// The value of a bool, int or uint (as 64 bits).
///
/// # Safety
/// `v` is a live value.
#[no_mangle]
pub unsafe extern "C" fn pkt_value_get_int(v: *const PktValue) -> i64 {
    match (*v).0 {
        Value::Bool(b) => b as i64,
        Value::Int(i) => i,
        Value::UInt(u) => u as i64,
        _ => 0,
    }
}

/// # Safety
/// `v` is a live value.
#[no_mangle]
pub unsafe extern "C" fn pkt_value_get_float(v: *const PktValue) -> f64 {
    match (*v).0 {
        Value::Float(f) => f,
        _ => f64::NAN,
    }
}

/// The bytes of a string (not NUL-terminated) and their number.
///
/// # Safety
/// `v` is a live value, `len` is writable.
#[no_mangle]
pub unsafe extern "C" fn pkt_value_get_str(v: *const PktValue, len: *mut usize) -> *const c_char {
    match &(*v).0 {
        Value::Str(s) => {
            *len = s.len();
            s.as_ptr().cast()
        }
        _ => {
            *len = 0;
            std::ptr::null()
        }
    }
}

/// The number of items of a list, tuple or dict.
///
/// # Safety
/// `v` is a live value.
#[no_mangle]
pub unsafe extern "C" fn pkt_value_len(v: *const PktValue) -> usize {
    match &(*v).0 {
        Value::List(l) | Value::Tuple(l) => l.len(),
        Value::Dict(d) => d.len(),
        _ => 0,
    }
}

/// Item `i` of a list or tuple, or the value of entry `i` of a dict; borrowed from `v`.
///
/// # Safety
/// `v` is a live value.
#[no_mangle]
pub unsafe extern "C" fn pkt_value_item(v: *const PktValue, i: usize) -> *const PktValue {
    let item: Option<&Value> = match &(*v).0 {
        Value::List(l) | Value::Tuple(l) => l.get(i),
        Value::Dict(d) => d.get(i).map(|e| &e.1),
        _ => None,
    };
    // PktValue is a transparent wrapper of Value
    item.map_or(std::ptr::null(), |x| (x as *const Value).cast())
}

/// The key of entry `i` of a dict; borrowed from `v`.
///
/// # Safety
/// `v` is a live value.
#[no_mangle]
pub unsafe extern "C" fn pkt_value_key(v: *const PktValue, i: usize) -> *const PktValue {
    match &(*v).0 {
        Value::Dict(d) => d.get(i).map_or(std::ptr::null(), |e| (&e.0 as *const Value).cast()),
        _ => std::ptr::null(),
    }
}

/// The data and shape of an array; the data is owned by `v`, writable, and not otherwise read by Rust.
///
/// # Safety
/// `v` is a live value; the out pointers are writable.
#[no_mangle]
pub unsafe extern "C" fn pkt_value_array(
    v: *const PktValue,
    data: *mut *mut u8,
    ndim: *mut usize,
    shape: *mut *const usize,
) -> PktStatus {
    let v = v as *mut PktValue;
    let (p, s): (*mut u8, &Vec<usize>) = match &mut (*v).0 {
        Value::F64(d, s) => (d.as_mut_ptr().cast(), s),
        Value::U64(d, s) => (d.as_mut_ptr().cast(), s),
        Value::Bools(d, s) => (d.as_mut_ptr().cast(), s),
        _ => return PktStatus::PKT_INPUT,
    };
    *data = p;
    *ndim = s.len();
    *shape = s.as_ptr();
    PktStatus::PKT_OK
}
