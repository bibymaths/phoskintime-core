//! Native import of SBML and PEtab (v1 and v2) into phoskintime-core's JSON formats (`phoskintime-core-model/1`,
//! `phoskintime-core-problem/1`), without Python or libsbml, and the SBML writer for a core model ([`mod@write`]):
//! it writes what SBML holds, at any level and version, and lists the fields it left out. SBML core is read at
//! Level 1 (versions 1-2), Level 2 (1-5) and Level 3 (1-2).
//!
//! The reference is the package's Python exporter (`python/phoskintime_core/sbml_import.py`, `petab_import.py`,
//! which read through libsbml): for the documents PhosKinTime writes, [`petab_json`] gives the same bytes as
//! `python -m phoskintime_core.petab_import`, so a fit that starts from either file is the same fit. What the
//! formats cannot express is refused by name ([`Error::Unsupported`]), never approximated; so is what this
//! reader does not cover yet (packages that a document requires, quoted PEtab tables, units in
//! PEtab formulas, chained comparisons). It reads the document's structure; libsbml's full validation of a
//! document is not repeated here (the Python exporter remains the path for that).
//!
//! Modules: [`json`] (Python's `json.dumps` byte for byte), [`mod@write`] (core model to SBML), `expr` (the AST and its translation), `mathml`,
//! `l3` (PEtab formulas: SBML's Level 3 infix syntax as libsbml parses it), `sbml` (Levels 2 and 3), `l2` (where Level 2
//! differs), `l1` (Level 1, read through Level 3), `infix` (Level 1's formulas), `petab` (v1; v2 in `petab::v2`,
//! whose module docs state how v2 is read and what is refused; `petab::to_v2`, the v1 to v2 converter).
//!
//! # In the workspace
//!
//! Uses `pkt-model`. Used by `pkt-bif`, `pkt-cli` and `pkt-capi`; the facade `phoskintime-core` does not re-export it.

mod dae;
pub mod convert;
pub mod experiment;
pub mod json;
pub mod validate;
pub mod write;

mod expr;
mod infix;
mod l1;
mod l2;
mod l3;
mod mathml;
mod metadata;
mod petab;
mod rates;
mod sbml;
mod steady;

use json::J;

/// The model format's name.
pub const FORMAT: &str = "phoskintime-core-model/1";
pub use petab::PROBLEM_FORMAT;
pub use steady::STEADY_NAMESPACE;

/// Why an import failed.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// A construct the formats (or this reader) cannot express, named by `feature`; `at` says where.
    Unsupported { feature: String, at: String },
    /// A document or table that cannot be read.
    Invalid(String),
    /// A document the writer made that [`validate::validate`] finds an error in; every issue of it.
    NotValid { issues: Vec<validate::Issue> },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Unsupported { feature, at } if at.is_empty() => write!(f, "unsupported by {FORMAT}: {feature}"),
            Error::Unsupported { feature, at } => write!(f, "unsupported by {FORMAT}: {feature} ({at})"),
            Error::Invalid(m) => write!(f, "{m}"),
            Error::NotValid { issues } => {
                write!(f, "SBML writer: the written document does not validate")?;
                for i in issues.iter().filter(|i| i.severity >= validate::Severity::Error) {
                    write!(f, "; {} at line {} column {}: {}", i.id, i.line, i.column, i.message)?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for Error {}

pub(crate) fn unsupported(feature: &str, at: &str) -> Error {
    Error::Unsupported { feature: feature.to_string(), at: at.to_string() }
}

/// The core model (`phoskintime-core-model/1`) of an SBML document's text, as the Python exporter's
/// `from_sbml(text)` makes it (the text as given: Python's file reading turns `\r\n` into `\n` first, see
/// [`from_sbml_file`]).
pub fn from_sbml(text: &str) -> Result<J, Error> {
    sbml::from_sbml(text).map(|r| r.model)
}

/// The core model of an SBML file, as `from_sbml(path)` makes it (universal newlines, as Python reads text).
pub fn from_sbml_file(path: &std::path::Path) -> Result<J, Error> {
    let bytes = std::fs::read(path).map_err(|e| Error::Invalid(format!("{}: {e}", path.display())))?;
    let text = String::from_utf8(bytes).map_err(|e| Error::Invalid(format!("{}: {e}", path.display())))?;
    sbml::from_sbml_at(&sbml::universal_newlines(&text), path.parent()).map(|r| r.model)
}

/// The core problem (`phoskintime-core-problem/1`) of a PEtab directory: v1 as the Python exporter's
/// `from_petab(petab_dir)` makes it, v2 (`format_version: 2.0.0`) in the same format (`petab_dir` is recorded as
/// given, as Python's `str(Path(petab_dir))`).
pub fn from_petab(petab_dir: &str) -> Result<J, Error> {
    petab::from_petab(petab_dir)
}

/// [`from_petab`] written as `json.dumps` writes it: the bytes of the Python exporter's problem file.
pub fn petab_json(petab_dir: &str) -> Result<String, Error> {
    from_petab(petab_dir).map(|j| json::dumps(&j))
}

/// Convert the PEtab v1 problem `v1` (its YAML file, or the folder holding `problem.yaml`) into a PEtab v2 problem
/// written into the folder `out_dir`, as `petab.v2.petab1to2` of the `petab` 0.11 library writes it (without its
/// linting): the YAML file (whose path is returned; it has the name of the v1 one), the tables and the model files.
/// A refused problem writes nothing.
pub fn petab_v1_to_v2(v1: &std::path::Path, out_dir: &std::path::Path) -> Result<std::path::PathBuf, Error> {
    petab::v1_to_v2(v1, out_dir)
}

/// A PEtab formula (an observable or noise formula) as the format's expression tree, as the Python exporter's
/// `_formula(text)` makes it.
pub fn formula(text: &str) -> Result<J, Error> {
    let a = l3::parse(text, "formula")?;
    expr::walk(&a, "formula", &Default::default(), &Default::default())
}

/// A MathML `<math>` element (a document of its own) as the format's expression tree, with the MathML of SBML Level 3
/// Version 2 (`max`, `min`): SED-ML's data generators, computed changes and ranges. Symbols are the `<ci>` names.
pub fn mathml_expr(xml: &str) -> Result<J, Error> {
    let options = roxmltree::ParsingOptions { allow_dtd: false, ..Default::default() };
    let doc = roxmltree::Document::parse_with_options(xml, options).map_err(|e| Error::Invalid(format!("cannot read the MathML: {e}")))?;
    let ast = mathml::read(doc.root_element(), "math", true)?;
    expr::walk(&ast, "math", &Default::default(), &Default::default())
}

/// SHA-256 of `data`, lower-case hex (FIPS 180-4).
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    let mut w = [0u32; 64];
    for chunk in msg.as_chunks::<64>().0 {
        for (t, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[t] = u32::from_be_bytes(*word);
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16].wrapping_add(s0).wrapping_add(w[t - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for t in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[t]).wrapping_add(w[t]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }
}
