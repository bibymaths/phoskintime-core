//! SBML validation: the consistency rules of the SBML specifications (every level and version), as libSBML's
//! `checkConsistency` applies them, on the document's text ([`validate`]).
//!
//! An [`Issue`] carries the rule's id (the specification's rule number, which is libSBML's error id), its severity in
//! the document's level/version, its category, the package, the line and column of the element and a message. The
//! categories are libSBML's and each is an [`Options`] field (all on by default): identifier, general, SBO, MathML,
//! units, strict units, overdetermined, modeling practice. Problems found while reading the document (XML, required
//! attributes, values) are reported whatever the options are, as libSBML's reader reports them.
//!
//! The checks run in libSBML's order, and stop where libSBML's stop: no consistency check runs on a document whose
//! reading gave an error; after the identifier, general, SBO, units, strict-units and overdetermined checks, an error
//! so far stops the rest; after the MathML checks, any issue stops the rest (the unit checks need valid math).
//!
//! Which rules are implemented, per level/version: [`implemented`]. A document with a rule this crate does not check
//! is not fully validated; the gate (`gates/x3_validator.py`) reports such documents `not run`.
//!
//! The document is read here independently of the import reader (`crate::from_sbml`), so a document that the import
//! refuses can still be validated, and the import's coverage does not limit the validation.

#[allow(dead_code)]
pub(crate) mod doc;
mod entities;
mod formula;
mod general;
mod ident;
#[allow(dead_code)]
mod math;
mod overdetermined;
mod practice;
mod read;
mod sbo;
mod mathml_read;
mod schema;
mod xmlwf;
pub use sbo::Sbo;
mod table;
pub(crate) mod units;

use std::fmt::Write as _;

/// Severity of an issue (libSBML's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Severity {
    Info,
    Warning,
    Error,
    Fatal,
}

impl Severity {
    /// libSBML's name (`info`, `warning`, `error`, `fatal`).
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Info => "info",
            Severity::Warning => "warning",
            Severity::Error => "error",
            Severity::Fatal => "fatal",
        }
    }
}

/// Category of a rule (libSBML's categories).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Category {
    Internal,
    System,
    Xml,
    Sbml,
    General,
    Identifier,
    Units,
    MathMl,
    Sbo,
    Overdetermined,
    ModelingPractice,
    InternalConsistency,
}

impl Category {
    /// libSBML's name of the category (`getCategoryAsString`).
    pub fn as_str(self) -> &'static str {
        match self {
            Category::Internal => "Internal",
            Category::System => "Operating system",
            Category::Xml => "XML content",
            Category::Sbml => "General SBML conformance",
            Category::General => "SBML component consistency",
            Category::Identifier => "SBML identifier consistency",
            Category::Units => "SBML unit consistency",
            Category::MathMl => "MathML consistency",
            Category::Sbo => "SBO term consistency",
            Category::Overdetermined => "Overdetermined model",
            Category::ModelingPractice => "Modeling practice",
            Category::InternalConsistency => "Internal consistency",
        }
    }
}

/// Which categories of consistency checks run (libSBML's `setConsistencyChecks`); all on by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub identifier: bool,
    pub general: bool,
    pub sbo: bool,
    pub mathml: bool,
    pub units: bool,
    pub strict_units: bool,
    pub overdetermined: bool,
    pub modeling_practice: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            identifier: true,
            general: true,
            sbo: true,
            mathml: true,
            units: true,
            strict_units: true,
            overdetermined: true,
            modeling_practice: true,
        }
    }
}

impl Options {
    /// The options of a libsbml-utils.js `validationOptions` JSON object (`{"LIBSBML_CAT_UNITS_CONSISTENCY": false,
    /// ...}`); a key not given keeps its default (on). An empty text is the defaults.
    pub fn from_json(text: &str) -> Result<Options, String> {
        let mut o = Options::default();
        if text.trim().is_empty() {
            return Ok(o);
        }
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("validation options: {e}"))?;
        let obj = v.as_object().ok_or("validation options: not a JSON object")?;
        for (k, v) in obj {
            let b = v.as_bool().ok_or_else(|| format!("validation option {k}: not a boolean"))?;
            let f = match k.as_str() {
                "LIBSBML_CAT_IDENTIFIER_CONSISTENCY" => &mut o.identifier,
                "LIBSBML_CAT_GENERAL_CONSISTENCY" => &mut o.general,
                "LIBSBML_CAT_SBO_CONSISTENCY" => &mut o.sbo,
                "LIBSBML_CAT_MATHML_CONSISTENCY" => &mut o.mathml,
                "LIBSBML_CAT_UNITS_CONSISTENCY" => &mut o.units,
                "LIBSBML_CAT_STRICT_UNITS_CONSISTENCY" => &mut o.strict_units,
                "LIBSBML_CAT_OVERDETERMINED_MODEL" => &mut o.overdetermined,
                "LIBSBML_CAT_MODELING_PRACTICE" => &mut o.modeling_practice,
                other => return Err(format!("unknown validation option {other}")),
            };
            *f = b;
        }
        Ok(o)
    }
}

/// One finding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Issue {
    /// The rule's id (libSBML's error id).
    pub id: u32,
    pub severity: Severity,
    pub category: Category,
    /// `core` or the package's prefix.
    pub package: String,
    /// 1-based line and column of the element (0: the document).
    pub line: u32,
    pub column: u32,
    pub message: String,
}

/// The rule's category and its severity in a level/version (`None`: the rule does not apply there).
pub fn rule_info(id: u32, level: u32, version: u32) -> Option<(Category, Severity)> {
    let (cat, code) = table_entry(id, level, version)?;
    let s = match code {
        b'I' => Severity::Info,
        b'W' => Severity::Warning,
        b'E' | b'S' => Severity::Error,
        b'F' => Severity::Fatal,
        _ => return None,
    };
    Some((cat, s))
}

/// The rule's table entry: its category and severity code in a level/version.
fn table_entry(id: u32, level: u32, version: u32) -> Option<(Category, u8)> {
    let i = table::RULES.binary_search_by_key(&id, |r| r.0).ok()?;
    let (_, cat, sev) = table::RULES[i];
    let slot = match (level, version) {
        (1, 1) => 0,
        (1, _) => 1,
        (2, v) => 1 + v.clamp(1, 5) as usize,
        (3, 1) => 7,
        _ => 8,
    };
    Some((cat, sev[slot]))
}

/// Collects issues for one document.
pub(crate) struct Log {
    pub level: u32,
    pub version: u32,
    pub issues: Vec<Issue>,
}

impl Log {
    pub fn new(level: u32, version: u32) -> Log {
        Log { level, version, issues: vec![] }
    }

    /// Logs rule `id` at `pos` (line, column) with the rule's severity of the document's level/version; a rule that
    /// does not apply there is not logged.
    /// Where libSBML's table marks the rule a schema error in this level/version (before L2V3 many rules were left
    /// to XML Schema validation), it is reported as 10103 (NotSchemaConformant), keeping the rule's category.
    pub fn add(&mut self, id: u32, pos: (u32, u32), message: impl Into<String>) {
        if let Some((category, severity)) = rule_info(id, self.level, self.version) {
            let schema = table_entry(id, self.level, self.version).is_some_and(|e| e.1 == b'S');
            self.push(if schema { 10103 } else { id }, severity, category, pos, message);
        }
    }

    /// Logs rule `id` with a given severity (libSBML overrides the table's for a few checks).
    pub fn add_as(&mut self, id: u32, severity: Severity, pos: (u32, u32), message: impl Into<String>) {
        let category = rule_info(id, self.level, self.version).map(|r| r.0).unwrap_or(Category::Internal);
        self.push(id, severity, category, pos, message);
    }

    fn push(&mut self, id: u32, severity: Severity, category: Category, pos: (u32, u32), message: impl Into<String>) {
        self.issues.push(Issue {
            id,
            severity,
            category,
            package: "core".into(),
            line: pos.0,
            column: pos.1,
            message: message.into(),
        });
    }

    pub fn errors(&self) -> usize {
        self.issues.iter().filter(|i| i.severity >= Severity::Error).count()
    }
}

/// Validates an SBML document's text: the reading problems, then the consistency checks of the categories that
/// `options` turns on (see the module docs for the order and where it stops).
pub fn validate(text: &str, options: &Options) -> Vec<Issue> {
    validate_with(text, options, sbo::Sbo::release())
}

/// [`validate`] against a given SBO hierarchy (a newer SBO release, read by [`Sbo::parse`]).
pub fn validate_with(text: &str, options: &Options, sbo: &Sbo) -> Vec<Issue> {
    // libSBML's readSBMLFromString: a text that does not begin with `<?xml version=` is read with an XML
    // declaration line put before it (so its lines count from 2, and a declaration of its own is misplaced)
    let prefixed;
    let text = if text.starts_with("<?xml version=") {
        text
    } else {
        prefixed = format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n{text}");
        prefixed.as_str()
    };
    let mut buf = None;
    let parsed = match read::parse(text, &mut buf) {
        Ok(p) => p,
        Err(issues) => return issues,
    };
    // The checks recurse over the math (as libSBML's do), so a deeply nested or very wide expression needs a deep
    // stack: such a document is checked on a thread whose stack fits its depth (sbmlteam/libsbml#522: libSBML
    // overflows its stack and kills the process there). Beyond MAX_DEPTH it is refused with 1008, an id libSBML
    // (with expat) never logs.
    let depth = read::depth(&parsed.xml);
    if depth > MAX_DEPTH {
        return vec![Issue {
            id: 1008,
            severity: Severity::Error,
            category: Category::Xml,
            package: "core".into(),
            line: 1,
            column: 1,
            message: format!("the document nests {depth} levels deep (math arguments included); at most {MAX_DEPTH} are read"),
        }];
    }
    if depth <= INLINE_DEPTH || cfg!(target_arch = "wasm32") {
        return checks(parsed, options, sbo);
    }
    let source = doc::take_source();
    std::thread::scope(|s| {
        std::thread::Builder::new()
            .stack_size(STACK_BASE + depth * STACK_PER_LEVEL)
            .spawn_scoped(s, || {
                doc::put_source(source);
                checks(parsed, options, sbo)
            })
            .expect("validation thread")
            .join()
            .expect("validation thread")
    })
}

/// Runs `f` on the checks' model of an SBML text (built as [`validate`] reads it: with readSBMLFromString's XML
/// declaration line before a text without one); `None` if the text cannot be read (an XML or reading error that
/// stops the build). For code of this crate that works on the same model (the converters).
#[allow(dead_code)] // for the converters
pub(crate) fn with_doc<R>(text: &str, f: impl FnOnce(&doc::Doc) -> R) -> Option<R> {
    let prefixed;
    let text = if text.starts_with("<?xml version=") {
        text
    } else {
        prefixed = format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n{text}");
        prefixed.as_str()
    };
    let mut buf = None;
    let mut parsed = read::parse(text, &mut buf).ok()?;
    doc::reset_positions();
    let d = doc::Doc::build(&parsed.xml, &mut parsed.log)?;
    Some(f(&d))
}

/// Nesting checked on the caller's stack.
const INLINE_DEPTH: usize = 128;
/// The deepest document read (the stack it needs is reserved, not used, until the checks go that deep).
#[cfg(not(target_arch = "wasm32"))]
const MAX_DEPTH: usize = 1_000_000;
/// On wasm the checks run on the caller's stack (no threads), whose size the host sets.
#[cfg(target_arch = "wasm32")]
const MAX_DEPTH: usize = 2_000;
const STACK_BASE: usize = 4 << 20;
const STACK_PER_LEVEL: usize = 4 << 10;

fn checks(mut parsed: read::Parsed, options: &Options, sbo: &Sbo) -> Vec<Issue> {
    doc::reset_positions();
    schema::check(&parsed.xml, &mut parsed.log);
    let Some(d) = doc::Doc::build(&parsed.xml, &mut parsed.log) else {
        return parsed.log.issues;
    };
    core_checks(&d, &mut parsed.log, options, sbo);
    // libSBML's document plugins (the l3v2extendedmath package) validate after the core checks, whatever these found
    if options.mathml {
        math::check_packages(&d, &mut parsed.log);
    }
    parsed.log.issues
}

/// The core checks, in libSBML's order, stopping where libSBML's internal validator stops.
fn core_checks(d: &doc::Doc, log: &mut Log, options: &Options, sbo: &Sbo) {
    sbo::document(d, log, sbo);
    read::check(d, log);
    if log.errors() > 0 {
        return;
    }
    let stop = |log: &Log| log.errors() > 0;
    if options.identifier {
        ident::check(d, log);
        if stop(log) {
            return;
        }
    }
    if options.general {
        general::check(d, log);
        if stop(log) {
            return;
        }
    }
    if options.sbo {
        sbo::check_with(d, log, sbo);
        if stop(log) {
            return;
        }
    }
    if options.mathml {
        let before = log.issues.len();
        math::check(d, log);
        if log.issues.len() > before {
            return;
        }
    }
    let mut ctx = None;
    if options.units {
        let c = units::Units::new(d);
        c.check(d, log);
        ctx = Some(c);
        if stop(log) {
            return;
        }
    }
    if options.strict_units {
        let c = ctx.get_or_insert_with(|| units::Units::new(d));
        c.check_strict(d, log);
        if stop(log) {
            return;
        }
    }
    if options.overdetermined {
        overdetermined::check(d, log);
        if stop(log) {
            return;
        }
    }
    if options.modeling_practice {
        practice::check(d, log, options.units);
    }
}

/// Every rule id that applies to a level/version (libSBML's error table), sorted.
pub fn applicable(level: u32, version: u32) -> Vec<u32> {
    table::RULES.iter().map(|r| r.0).filter(|&id| rule_info(id, level, version).is_some()).collect()
}

/// The SBML Level 3 packages a document declares (their namespace URIs); this crate validates core only, so a
/// document with a package is not fully validated.
pub fn packages(text: &str) -> Vec<String> {
    let Ok(xml) = roxmltree::Document::parse_with_options(text, roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() })
    else {
        return vec![];
    };
    let mut out: Vec<String> = xml
        .root_element()
        .namespaces()
        .map(|n| n.uri())
        .filter(|u| u.starts_with("http://www.sbml.org/sbml/level3/") && !u.ends_with("/core"))
        .map(String::from)
        .collect();
    out.sort();
    out.dedup();
    out
}

/// The rule ids this crate checks for a level/version (read-time rules included), sorted; with 0, which is not a
/// rule of the table: libSBML's fatal id for a parser error it has no code for (expat's amplification limit).
pub fn implemented(level: u32, version: u32) -> Vec<u32> {
    let mut v: Vec<u32> = [
        read::RULES,
        schema::RULES,
        xmlwf::RULES,
        mathml_read::RULES,
        ident::RULES,
        general::RULES,
        sbo::RULES,
        math::RULES,
        units::RULES,
        overdetermined::RULES,
        practice::RULES,
    ]
        .concat()
        .into_iter()
        .filter(|&id| id == 0 || rule_info(id, level, version).is_some())
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// The check the writer's output passes before it is returned: `Ok(warnings)` if the document has no error (the
/// warnings and infos it has), else `Err(issues)` with every issue.
pub fn check_written(text: &str) -> Result<Vec<Issue>, Vec<Issue>> {
    let issues = validate(text, &Options::default());
    if issues.iter().any(|i| i.severity >= Severity::Error) {
        Err(issues)
    } else {
        Ok(issues)
    }
}

fn json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push(' '),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// The issues as libsbml-utils.js's `validateSBMLString` gives them: a JSON array of objects with `line`, `column`,
/// `message`, `severity`, `category`, `errorId`, `package`.
pub fn issues_json(issues: &[Issue]) -> String {
    let mut out = String::from("[\n");
    for (k, i) in issues.iter().enumerate() {
        let _ = write!(out, "  {{ \"line\": {}, \"column\": {}, \"message\": ", i.line, i.column);
        json_str(&mut out, &i.message);
        out.push_str(", \"severity\": ");
        json_str(&mut out, i.severity.as_str());
        out.push_str(", \"category\": ");
        json_str(&mut out, i.category.as_str());
        let _ = write!(out, ", \"errorId\": {}, \"package\": ", i.id);
        json_str(&mut out, &i.package);
        out.push('}');
        if k + 1 < issues.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("]\n");
    out
}
