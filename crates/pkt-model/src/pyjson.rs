//! The `Infinity`, `-Infinity` and `NaN` tokens of Python's `json` module, which serde_json does not read (an
//! unbounded PEtab parameter has such bounds; SBML's non-finite numbers, as the SBML reader writes them). Only a document that serde_json rejects comes here: each token outside
//! a string is replaced by a marker string, and [`Py`] deserializes a marker as its number.

use serde::de::value::{MapDeserializer, SeqDeserializer};
use serde::de::{DeserializeOwned, Deserializer, IntoDeserializer, Visitor};
use serde_json::{Error, Value};

/// The tokens, their markers (which no JSON text holds without writing a NUL escape) and values.
const TOKENS: [(&str, &str, f64); 3] =
    [("-Infinity", "\0-Infinity", f64::NEG_INFINITY), ("Infinity", "\0Infinity", f64::INFINITY), ("NaN", "\0NaN", f64::NAN)];

/// `text` with the tokens marked; `None` if it holds none.
fn mark(text: &str) -> Option<String> {
    let b = text.as_bytes();
    let (mut out, mut copied, mut i, mut string) = (String::new(), 0, 0, false);
    while i < b.len() {
        match b[i] {
            b'"' => string = !string,
            b'\\' if string => i += 1,
            b'-' | b'I' | b'N' if !string => {
                // a value, not a key: the marker would pass as one
                let key = |t: &str| b[i + t.len()..].iter().find(|c| !c.is_ascii_whitespace()) == Some(&b':');
                if let Some((t, marker, _)) = TOKENS.iter().find(|(t, ..)| b[i..].starts_with(t.as_bytes()) && !key(t)) {
                    out.push_str(&text[copied..i]);
                    out.push_str(&format!("\"\\u0000{}\"", &marker[1..]));
                    i += t.len();
                    copied = i;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    if copied == 0 {
        return None;
    }
    out.push_str(&text[copied..]);
    Some(out)
}

/// `serde_json::from_str`, and Python's tokens where that fails.
pub fn from_str<T: DeserializeOwned>(text: &str) -> Result<T, Error> {
    serde_json::from_str(text).or_else(|e| match mark(text) {
        None => Err(e),
        Some(marked) => T::deserialize(Py(serde_json::from_str(&marked)?)),
    })
}

struct Py(Value);

impl<'de> IntoDeserializer<'de, Error> for Py {
    type Deserializer = Py;
    fn into_deserializer(self) -> Py {
        self
    }
}

impl<'de> Deserializer<'de> for Py {
    type Error = Error;

    fn deserialize_any<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
        match self.0 {
            Value::String(s) => match TOKENS.iter().find(|t| t.1 == s) {
                Some(t) => v.visit_f64(t.2),
                None => v.visit_string(s),
            },
            Value::Array(a) => SeqDeserializer::new(a.into_iter().map(Py)).deserialize_any(v),
            Value::Object(o) => MapDeserializer::new(o.into_iter().map(|(k, x)| (k, Py(x)))).deserialize_any(v),
            scalar => scalar.deserialize_any(v),
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
        match self.0 {
            Value::Null => v.visit_none(),
            _ => v.visit_some(self),
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf unit unit_struct
        newtype_struct seq tuple tuple_struct map struct enum identifier ignored_any
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_tokens() {
        let v: Vec<Option<f64>> = from_str("[Infinity, -Infinity, NaN, null, -1.5]").unwrap();
        assert_eq!(&v[..2], [Some(f64::INFINITY), Some(f64::NEG_INFINITY)]);
        assert!(v[2].unwrap().is_nan());
        assert_eq!(&v[3..], [None, Some(-1.5)]);
        let s: (String, f64) = from_str(r#"["NaN \" Infinity", Infinity]"#).unwrap();
        assert_eq!(s, ("NaN \" Infinity".to_string(), f64::INFINITY));
        for bad in ["[Infinit]", "[1NaN]", "[+Infinity]", "{NaN: 1}"] {
            assert!(from_str::<Value>(bad).is_err(), "{bad}");
        }
    }
}
