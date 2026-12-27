//! JSON values with the key order kept, written as Python's `json.dumps` writes them (default arguments:
//! `", "` / `": "` separators, `ensure_ascii`, floats by `float.__repr__`, `NaN` / `Infinity`), and an
//! order-keeping reader. The Python exporter's files and this crate's are then the same bytes.

/// A JSON value. Objects keep their keys in insertion order (Python's dict).
#[derive(Clone, Debug, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    /// A string value.
    pub fn s(x: &str) -> J {
        J::Str(x.to_string())
    }

    /// An object from key-value pairs, in that order.
    pub fn obj(kv: Vec<(&str, J)>) -> J {
        J::Obj(kv.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }

    /// The value at key `k` of an object.
    pub fn get(&self, k: &str) -> Option<&J> {
        match self {
            J::Obj(kv) => kv.iter().find(|(a, _)| a == k).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The value at key `k` of an object, mutable.
    pub fn get_mut(&mut self, k: &str) -> Option<&mut J> {
        match self {
            J::Obj(kv) => kv.iter_mut().find(|(a, _)| a == k).map(|(_, v)| v),
            _ => None,
        }
    }

    /// `obj[k] = v` as in Python: an existing key keeps its place, a new one goes last.
    pub fn set(&mut self, k: &str, v: J) {
        if let J::Obj(kv) = self {
            match kv.iter_mut().find(|(a, _)| a == k) {
                Some(e) => e.1 = v,
                None => kv.push((k.to_string(), v)),
            }
        }
    }

    /// `del obj[k]`.
    pub fn remove(&mut self, k: &str) {
        if let J::Obj(kv) = self {
            kv.retain(|(a, _)| a != k);
        }
    }

    /// The string, if this is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }

    /// The items, if this is an array.
    pub fn as_arr(&self) -> Option<&Vec<J>> {
        match self {
            J::Arr(v) => Some(v),
            _ => None,
        }
    }

    /// The items, if this is an array, mutable.
    pub fn as_arr_mut(&mut self) -> Option<&mut Vec<J>> {
        match self {
            J::Arr(v) => Some(v),
            _ => None,
        }
    }

    /// The number, if this is a float or an integer.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            J::Float(x) => Some(*x),
            J::Int(i) => Some(*i as f64),
            _ => None,
        }
    }
}

/// `json.dumps(j)`.
pub fn dumps(j: &J) -> String {
    let mut out = String::new();
    dump_into(j, &mut out);
    out
}

fn dump_into(j: &J, out: &mut String) {
    match j {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Int(i) => out.push_str(&i.to_string()),
        J::Float(x) => out.push_str(&py_repr(*x)),
        J::Str(s) => escape(s, out),
        J::Arr(v) => {
            out.push('[');
            for (k, e) in v.iter().enumerate() {
                if k > 0 {
                    out.push_str(", ");
                }
                dump_into(e, out);
            }
            out.push(']');
        }
        J::Obj(kv) => {
            out.push('{');
            for (k, (key, e)) in kv.iter().enumerate() {
                if k > 0 {
                    out.push_str(", ");
                }
                escape(key, out);
                out.push_str(": ");
                dump_into(e, out);
            }
            out.push('}');
        }
    }
}

/// A float as `json.dumps` writes it: `float.__repr__` (the shortest digits that read back to the same value;
/// positional for 1e-4 <= |x| < 1e16, else `d.ddde±XX`), `NaN`, `Infinity`, `-Infinity`.
pub fn py_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    // Rust's `{:e}` gives the shortest round-trip digits, as Python's repr (David Gay's mode 0)
    let s = format!("{x:e}");
    let (mant, exp) = s.split_once('e').expect("LowerExp has an exponent");
    let exp: i32 = exp.parse().expect("exponent");
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let decpt = exp + 1; // value = 0.d1d2... x 10^decpt
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if decpt <= -4 || decpt > 16 {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let a = exp.unsigned_abs();
        if a < 10 {
            out.push('0');
        }
        out.push_str(&a.to_string());
    } else if decpt <= 0 {
        out.push_str("0.");
        for _ in 0..(-decpt) {
            out.push('0');
        }
        out.push_str(&digits);
    } else {
        let d = decpt as usize;
        if digits.len() <= d {
            out.push_str(&digits);
            for _ in digits.len()..d {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            out.push_str(&digits[..d]);
            out.push('.');
            out.push_str(&digits[d..]);
        }
    }
    out
}

/// A string as `json.dumps` writes it with `ensure_ascii`: `\"`, `\\`, `\n`, `\r`, `\t`, `\b`, `\f`, every other
/// character outside space..tilde as `\uXXXX` (lower-case hex, surrogate pairs above the BMP).
fn escape(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{:04x}", u));
                }
            }
        }
    }
    out.push('"');
}

/// `json.loads(text)` with the key order kept: integers stay integers, other numbers are floats read with
/// correct rounding (as Python's `float`), `NaN` / `Infinity` / `-Infinity` accepted. A repeated key keeps its
/// first place and its last value (Python's dict).
pub fn parse(text: &str) -> Result<J, String> {
    let b = text.as_bytes();
    let mut p = Parser { b, i: 0 };
    p.ws();
    let v = p.value()?;
    p.ws();
    if p.i != b.len() {
        return Err(format!("JSON: extra data at byte {}", p.i));
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn err<T>(&self, what: &str) -> Result<T, String> {
        Err(format!("JSON: {what} at byte {}", self.i))
    }

    fn lit(&mut self, s: &str) -> bool {
        if self.b[self.i..].starts_with(s.as_bytes()) {
            self.i += s.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Result<J, String> {
        let Some(&c) = self.b.get(self.i) else { return self.err("unexpected end") };
        match c {
            b'{' => {
                self.i += 1;
                let mut kv: Vec<(String, J)> = vec![];
                self.ws();
                if self.lit("}") {
                    return Ok(J::Obj(kv));
                }
                loop {
                    self.ws();
                    if self.b.get(self.i) != Some(&b'"') {
                        return self.err("expected a key");
                    }
                    let k = self.string()?;
                    self.ws();
                    if !self.lit(":") {
                        return self.err("expected ':'");
                    }
                    self.ws();
                    let v = self.value()?;
                    match kv.iter_mut().find(|(a, _)| *a == k) {
                        Some(e) => e.1 = v,
                        None => kv.push((k, v)),
                    }
                    self.ws();
                    if self.lit(",") {
                        continue;
                    }
                    if self.lit("}") {
                        return Ok(J::Obj(kv));
                    }
                    return self.err("expected ',' or '}'");
                }
            }
            b'[' => {
                self.i += 1;
                let mut v = vec![];
                self.ws();
                if self.lit("]") {
                    return Ok(J::Arr(v));
                }
                loop {
                    self.ws();
                    v.push(self.value()?);
                    self.ws();
                    if self.lit(",") {
                        continue;
                    }
                    if self.lit("]") {
                        return Ok(J::Arr(v));
                    }
                    return self.err("expected ',' or ']'");
                }
            }
            b'"' => Ok(J::Str(self.string()?)),
            b't' if self.lit("true") => Ok(J::Bool(true)),
            b'f' if self.lit("false") => Ok(J::Bool(false)),
            b'n' if self.lit("null") => Ok(J::Null),
            b'N' if self.lit("NaN") => Ok(J::Float(f64::NAN)),
            b'I' if self.lit("Infinity") => Ok(J::Float(f64::INFINITY)),
            b'-' if self.lit("-Infinity") => Ok(J::Float(f64::NEG_INFINITY)),
            b'-' | b'0'..=b'9' => self.number(),
            _ => self.err("unexpected character"),
        }
    }

    fn number(&mut self) -> Result<J, String> {
        let s = self.i;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        let d0 = self.i;
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        if self.i == d0 || (self.b[d0] == b'0' && self.i - d0 > 1) {
            return self.err("bad number");
        }
        let mut float = false;
        if self.b.get(self.i) == Some(&b'.') {
            float = true;
            self.i += 1;
            let f0 = self.i;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == f0 {
                return self.err("bad number");
            }
        }
        if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
            float = true;
            self.i += 1;
            if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            let e0 = self.i;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == e0 {
                return self.err("bad number");
            }
        }
        let t = std::str::from_utf8(&self.b[s..self.i]).expect("ASCII");
        if float {
            t.parse::<f64>().map(J::Float).map_err(|e| format!("JSON number {t}: {e}"))
        } else {
            t.parse::<i128>().map(J::Int).map_err(|e| format!("JSON integer {t}: {e}"))
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let h = self.b.get(self.i..self.i + 4).ok_or("JSON: short \\u escape")?;
        let v = u32::from_str_radix(std::str::from_utf8(h).map_err(|e| e.to_string())?, 16).map_err(|e| e.to_string())?;
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, String> {
        self.i += 1; // the opening quote
        let mut out: Vec<u8> = vec![];
        loop {
            let Some(&c) = self.b.get(self.i) else { return self.err("unterminated string") };
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(out).map_err(|e| e.to_string()),
                b'\\' => {
                    let Some(&e) = self.b.get(self.i) else { return self.err("bad escape") };
                    self.i += 1;
                    let ch: char = match e {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let hi = self.hex4()?;
                            let cp = if (0xD800..0xDC00).contains(&hi) && self.b[self.i..].starts_with(b"\\u") {
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return self.err("bad surrogate pair");
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else {
                                hi
                            };
                            char::from_u32(cp).ok_or("JSON: a lone surrogate (not supported)")?
                        }
                        _ => return self.err("bad escape"),
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                c if c < 0x20 => return self.err("control character in a string"),
                c => out.push(c),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repr_as_python() {
        // values and Python 3's repr of them
        let cases: &[(f64, &str)] = &[
            (1.0, "1.0"),
            (0.1, "0.1"),
            (1e-12, "1e-12"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1234567890123456.7, "1234567890123456.8"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (-2.5e-7, "-2.5e-07"),
            (6.324555320336759, "6.324555320336759"),
            (1.5e300, "1.5e+300"),
            (5e-324, "5e-324"),
            (123456.0, "123456.0"),
            (-0.0, "-0.0"),
            (f64::NAN, "NaN"),
            (f64::NEG_INFINITY, "-Infinity"),
            (0.3333333333333333, "0.3333333333333333"),
            ("9.9999999999999998e-13".parse().unwrap(), "1e-12"),
            (0.1 + 0.2, "0.30000000000000004"),
        ];
        for &(x, s) in cases {
            assert_eq!(py_repr(x), s, "{x:e}");
        }
    }

    #[test]
    fn round_trip_keeps_order_and_ints() {
        let t = r#"{"b": 1, "a": [1.5, -2, "x\u00e9\n", null, true], "c": {"z": 1e-05, "y": NaN}}"#;
        let j = parse(t).unwrap();
        assert_eq!(dumps(&j), r#"{"b": 1, "a": [1.5, -2, "x\u00e9\n", null, true], "c": {"z": 1e-05, "y": NaN}}"#);
        assert_eq!(dumps(&J::s("\u{1F600}\u{7f}\"")), r#""\ud83d\ude00\u007f\"""#);
    }
}
