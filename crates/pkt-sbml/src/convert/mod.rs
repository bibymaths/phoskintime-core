//! SBML converters: [`convert`]`(text, converter, options)` with libSBML's converters, keys and options (the set
//! libsbml-utils.js lists with `getAllConvertersOptions`, [`converters_json`]).
//!
//! A converter is named by its main option key (`expandFunctionDefinitions`, `sortRules`, ...) or by libSBML's
//! converter name (`SBML Function Definition Converter`). `options` is the JSON libsbml-utils.js's
//! `convertSBMLString` takes: an object whose keys are option keys with string values (JSON booleans and numbers are
//! taken as their text), plus optionally `"options": [{"key": ..., "value": ...}]` and `"targetNamespaces":
//! {"level": l, "version": v}`. An empty text is no options. Options a converter does not have are ignored, as
//! libSBML ignores them.
//!
//! Each converter acts on the document as libSBML's does (the converter sources of libSBML 5.22 are the
//! reference for what changes; where libSBML has a confirmed bug the specification is followed, see the converter's
//! docs). Where libSBML first checks the document's consistency (all categories) and refuses an invalid one, so
//! does this crate, with its own validator ([`crate::validate::validate`]). Every converted document is validated
//! before it is returned: one with an error is refused ([`Refusal::InvalidOutput`]), never returned; the warnings
//! come with the document.
//!
//! The document-level converters (packages: strip, comp flattening, distrib, fbc, layout) act on the XML tree of
//! the document ([`xml`]), which carries every package's content through unchanged unless the converter changes it.

pub mod doc;
pub mod math;
pub mod xml;

mod cobra;
mod comp;
mod layout;
mod level;
mod level1;
mod model;
mod packages;
mod units;

use std::collections::BTreeMap;

use crate::validate::{self, Issue, Severity};
use doc::Sbml;

/// Why a conversion was refused: libSBML's return code of the same case, or a refusal of this crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// `LIBSBML_CONV_INVALID_SRC_DOCUMENT`: the document has validation errors (the converter checks first).
    InvalidSource,
    /// `LIBSBML_OPERATION_FAILED`: the conversion could not be completed.
    Failed,
    /// `LIBSBML_CONV_CONVERSION_NOT_AVAILABLE`: no converter for these options.
    NotAvailable,
    /// `LIBSBML_INVALID_ATTRIBUTE_VALUE`: an option value is invalid (e.g. a new id that is no SId).
    InvalidAttributeValue,
    /// `LIBSBML_UNEXPECTED_ATTRIBUTE`: options that do not fit together (e.g. id lists of different lengths).
    UnexpectedAttribute,
    /// `LIBSBML_CONV_INVALID_TARGET_NAMESPACE`: the target level/version or package version is not one.
    InvalidTarget,
    /// `LIBSBML_CONV_PKG_CONVERSION_NOT_AVAILABLE`: the document's package cannot be converted so.
    PackageNotAvailable,
    /// `LIBSBML_INVALID_OBJECT`: no document or no model.
    InvalidObject,
    /// This crate: a construct the converter does not handle yet, named in the message (libSBML may convert it).
    Unsupported,
    /// This crate: the converted document has validation errors, so it is not returned.
    InvalidOutput,
}

impl Refusal {
    /// libSBML's name of the return code (this crate's own refusals: `unsupported`, `invalid output`).
    pub fn as_str(self) -> &'static str {
        match self {
            Refusal::InvalidSource => "LIBSBML_CONV_INVALID_SRC_DOCUMENT",
            Refusal::Failed => "LIBSBML_OPERATION_FAILED",
            Refusal::NotAvailable => "LIBSBML_CONV_CONVERSION_NOT_AVAILABLE",
            Refusal::InvalidAttributeValue => "LIBSBML_INVALID_ATTRIBUTE_VALUE",
            Refusal::UnexpectedAttribute => "LIBSBML_UNEXPECTED_ATTRIBUTE",
            Refusal::InvalidTarget => "LIBSBML_CONV_INVALID_TARGET_NAMESPACE",
            Refusal::PackageNotAvailable => "LIBSBML_CONV_PKG_CONVERSION_NOT_AVAILABLE",
            Refusal::InvalidObject => "LIBSBML_INVALID_OBJECT",
            Refusal::Unsupported => "unsupported",
            Refusal::InvalidOutput => "invalid output",
        }
    }

    /// libSBML's integer return code (0 for this crate's own refusals).
    pub fn code(self) -> i32 {
        match self {
            Refusal::InvalidSource => -32,
            Refusal::Failed => -3,
            Refusal::NotAvailable => -33,
            Refusal::InvalidAttributeValue => -4,
            Refusal::UnexpectedAttribute => -2,
            Refusal::InvalidTarget => -30,
            Refusal::PackageNotAvailable => -31,
            Refusal::InvalidObject => -5,
            Refusal::Unsupported | Refusal::InvalidOutput => 0,
        }
    }
}

/// A refused conversion.
#[derive(Clone, Debug, PartialEq)]
pub struct Refused {
    pub refusal: Refusal,
    pub message: String,
    /// The validation issues behind an [`Refusal::InvalidSource`] or [`Refusal::InvalidOutput`].
    pub issues: Vec<Issue>,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.refusal.as_str(), self.message)
    }
}

impl std::error::Error for Refused {}

pub(crate) fn refuse(refusal: Refusal, message: impl Into<String>) -> Refused {
    Refused { refusal, message: message.into(), issues: vec![] }
}

/// A converted document.
#[derive(Clone, Debug, PartialEq)]
pub struct Converted {
    pub text: String,
    /// The warnings and infos of the converted document's validation.
    pub issues: Vec<Issue>,
    /// What the conversion dropped, one entry each (only `convert fbc to cobra` drops content).
    pub dropped: Vec<String>,
}

/// The options of a conversion (libSBML's `ConversionProperties`): key -> value as text, and a target.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Properties {
    pub options: BTreeMap<String, String>,
    pub target: Option<(u32, u32)>,
}

impl Properties {
    /// The properties of a libsbml-utils.js options JSON (see the module docs).
    pub fn from_json(text: &str) -> Result<Properties, Refused> {
        let mut p = Properties::default();
        if text.trim().is_empty() {
            return Ok(p);
        }
        let bad = |m: String| refuse(Refusal::InvalidAttributeValue, format!("Invalid conversion options: {m}"));
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| bad(e.to_string()))?;
        let obj = v.as_object().ok_or_else(|| bad("not a JSON object".into()))?;
        let text_of = |v: &serde_json::Value| -> Result<String, Refused> {
            match v {
                serde_json::Value::String(s) => Ok(s.clone()),
                serde_json::Value::Bool(b) => Ok(b.to_string()),
                serde_json::Value::Number(n) => Ok(n.to_string()),
                other => Err(bad(format!("option value {other} is not a string"))),
            }
        };
        for (k, v) in obj {
            match k.as_str() {
                "options" => {
                    for o in v.as_array().ok_or_else(|| bad("\"options\" is not an array".into()))? {
                        let key = o.get("key").and_then(|k| k.as_str()).ok_or_else(|| bad("an option without key".into()))?;
                        let value = o.get("value").map(text_of).transpose()?.unwrap_or_default();
                        p.options.insert(key.to_string(), value);
                    }
                }
                "targetNamespaces" => {
                    let n = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as u32);
                    match (n("level"), n("version")) {
                        (Some(l), Some(ver)) => p.target = Some((l, ver)),
                        _ => return Err(bad("targetNamespaces needs level and version".into())),
                    }
                }
                _ => {
                    p.options.insert(k.clone(), text_of(v)?);
                }
            }
        }
        Ok(p)
    }

    pub fn has(&self, k: &str) -> bool {
        self.options.contains_key(k)
    }

    /// An option's text (`""` if not given).
    pub fn get(&self, k: &str) -> &str {
        self.options.get(k).map(String::as_str).unwrap_or("")
    }

    /// An option as libSBML's `getBoolValue` reads it (`true`/`false` in any case, else `0`/`1`); `default` if not
    /// given.
    pub fn flag(&self, k: &str, default: bool) -> bool {
        match self.options.get(k) {
            None => default,
            Some(v) => match v.trim().to_ascii_lowercase().as_str() {
                "true" => true,
                "false" => false,
                other => other.parse::<i64>().map(|x| x != 0).unwrap_or(false),
            },
        }
    }
}

/// One option of a converter (as libsbml-utils.js's `optionToObject`).
pub struct OptionSpec {
    pub key: &'static str,
    pub value: &'static str,
    pub description: &'static str,
    /// `boolean` or `string`.
    pub kind: &'static str,
}

/// A converter: libSBML's name, its main option and its other options, and its default target.
pub struct ConverterSpec {
    pub name: &'static str,
    pub main: &'static str,
    pub options: &'static [OptionSpec],
    pub target: Option<(u32, u32)>,
    /// Implemented by this crate (else [`Refusal::Unsupported`]).
    pub implemented: bool,
}

const fn opt(key: &'static str, value: &'static str, kind: &'static str, description: &'static str) -> OptionSpec {
    OptionSpec { key, value, description, kind }
}

const B: &str = "boolean";
const S: &str = "string";

/// libSBML 5.22's registered converters (their default properties), in libsbml-utils.js's order (by name).
pub const CONVERTERS: &[ConverterSpec] = &[
    ConverterSpec {
        name: "Layout Converter L2 <=> L3",
        main: "convert layout",
        options: &[],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML COBRA to FBC Converter",
        main: "convert cobra",
        options: &[
            opt("checkCompatibility", "false", B, "checks level/version compatibility"),
            opt("removeUnits", "false", B, "removes unit definitions"),
        ],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML Comp Flattening Converter",
        main: "flatten comp",
        options: &[
            opt("abortIfUnflattenable", "requiredOnly", S, "specify whether to abort if any unflattenable packages are encountered"),
            opt("basePath", ".", S, "the base directory in which to search for external references"),
            opt("ignorePackages", "true", B, "any packages that cannot be flattened should be stripped (note: this option replaced by 'stripUnflattenablePackages')."),
            opt("leavePorts", "false", B, "unused ports should be listed in the flattened model"),
            opt("listModelDefinitions", "false", B, "all model definitions and external model definitions should remain in the SBMLDocument"),
            opt("performValidation", "true", B, "perform validation before and after trying to flatten"),
            opt("stripPackages", "", S, "comma separated list of packages to be stripped before flattening is attempted"),
            opt("stripUnflattenablePackages", "true", B, "specify whether to strip any unflattenable packages ignored by 'abortIfUnflattenable'"),
        ],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML Distributions Annotations Converter",
        main: "convert distrib to annotations",
        options: &[
            opt("useUncertMLNamespaces", "false", B, "Use the UncertML namespace for the annotation instead of Wikipedia ones"),
            opt("writeMeans", "false", B, "Created functions return means of distributions instead of NaN"),
        ],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML FBC to COBRA Converter",
        main: "convert fbc to cobra",
        options: &[opt("overwriteReactionNotes", "false", B, "write gene association into reaction notes, even if the reaction has notes already")],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML FBC v1 to FBC v2 Converter",
        main: "convert fbc v1 to fbc v2",
        options: &[opt("strict", "true", B, "should the model be a strict one (i.e.: all non-specified bounds will be filled)")],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML FBC v2 to FBC v1 Converter",
        main: "convert fbc v2 to fbc v1",
        options: &[],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML Function Definition Converter",
        main: "expandFunctionDefinitions",
        options: &[opt("skipIds", "", S, "Comma separated list of ids to skip during expansion")],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML Id Converter",
        main: "renameSIds",
        options: &[
            opt("currentIds", "", S, "Comma separated list of ids to rename"),
            opt("newIds", "", S, "Comma separated list of the new ids"),
        ],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML Infer Units Converter",
        main: "inferUnits",
        options: &[],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML Initial Assignment Converter",
        main: "expandInitialAssignments",
        options: &[],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML Level 1 Version 1 Converter",
        main: "convertToL1V1",
        options: &[
            opt("changePow", "false", B, "change pow expressions to the (^) hat notation"),
            opt("inlineCompartmentSizes", "false", B, "if true, occurrances of compartment ids in expressions will be replaced with their initial size"),
        ],
        target: Some((1, 1)),
        implemented: false,
    },
    ConverterSpec {
        name: "SBML Level Version Converter",
        main: "setLevelAndVersion",
        options: &[
            opt("addDefaultUnits", "true", B, "Whether default units should be added when converting to L3"),
            opt("strict", "true", B, "Whether validity should be strictly preserved"),
        ],
        target: Some((3, 2)),
        implemented: true,
    },
    ConverterSpec {
        name: "SBML Local Parameter Converter",
        main: "promoteLocalParameters",
        options: &[],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML Rate Of Converter",
        main: "replaceRateOf",
        options: &[opt("toFunction", "true", B, "create FunctionDefinition")],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML RateRule Converter",
        main: "inferReactions",
        options: &[
            opt("performSanityCheck", "true", B, "Whether the model should be checked for suitability first"),
            opt("useStoichiometryFromMath", "true", B, "If a number appears in the math use it as the stoichiometry"),
        ],
        target: None,
        implemented: false,
    },
    ConverterSpec {
        name: "SBML Reaction Converter",
        main: "replaceReactions",
        options: &[opt("rateRuleVariablesShouldBeParameters", "false", B, "make any species into parameters")],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML Rule Converter",
        main: "sortRules",
        options: &[],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML Strip Package Converter",
        main: "stripPackage",
        options: &[
            opt("package", "", S, "Name of the SBML Level 3 package to be stripped"),
            opt("stripAllUnrecognized", "false", B, "If set, all unsupported packages will be removed."),
        ],
        target: None,
        implemented: true,
    },
    ConverterSpec {
        name: "SBML Units Converter",
        main: "units",
        options: &[opt("removeUnusedUnits", "true", B, "Whether unused UnitDefinition objects should be removed")],
        target: None,
        implemented: true,
    },
];

/// The description of a main option (libSBML's).
fn main_description(main: &str) -> &'static str {
    match main {
        "convert layout" => "convert the layout to the given namespaces",
        "convert cobra" => "convert cobra sbml to fbc",
        "flatten comp" => "flatten comp",
        "convert distrib to annotations" => "convert distrib to annotations",
        "convert fbc to cobra" => "convert FBC L3V1 to SBML L2V4 with COBRA annotation",
        "convert fbc v1 to fbc v2" => "convert fbc v1 to fbc v2",
        "convert fbc v2 to fbc v1" => "convert fbc v2 to fbc v1",
        "expandFunctionDefinitions" => "Expand all function definitions in the model",
        "renameSIds" => "Rename all SIds specified in the 'currentIds' option to the ones specified in 'newIds'",
        "inferUnits" => "Infer the units of Parameters",
        "expandInitialAssignments" => "Expand initial assignments in the model",
        "convertToL1V1" => "convert the document to SBML Level 1 Version 1",
        "setLevelAndVersion" => "Convert the model to a given Level and Version of SBML",
        "promoteLocalParameters" => "Promotes all Local Parameters to Global ones",
        "replaceRateOf" => "Replace rateOf with functionDefinition",
        "inferReactions" => "Infer reactions from rateRules in the model",
        "replaceReactions" => "Replace reactions with rateRules",
        "sortRules" => "Sort AssignmentRules and InitialAssignments in the model",
        "stripPackage" => "Strip SBML Level 3 package constructs from the model",
        "units" => "Convert units in the model to SI units",
        _ => "",
    }
}

fn json_string(s: &str) -> String {
    serde_json::Value::String(s.to_string()).to_string()
}

fn option_json(key: &str, value: &str, description: &str, kind: &str) -> String {
    format!(
        "{{\"description\":{},\"key\":{},\"type\":{},\"value\":{}}}",
        json_string(description),
        json_string(key),
        json_string(kind),
        json_string(value)
    )
}

/// The options of one converter as libsbml-utils.js's `getConverterOptions` gives them (`{}` for an unknown name).
pub fn converter_json(name: &str) -> String {
    let Some(c) = CONVERTERS.iter().find(|c| c.name == name) else { return "null".into() };
    let mut parts = vec![format!("\"main\":{}", option_json(c.main, "true", main_description(c.main), B))];
    let opts: Vec<String> = c.options.iter().map(|o| option_json(o.key, o.value, o.description, o.kind)).collect();
    parts.push(format!("\"options\":[{}]", opts.join(",")));
    if let Some((l, v)) = c.target {
        parts.push(format!("\"targetNamespaces\":{{\"level\":{l},\"version\":{v}}}"));
    }
    format!("{{{}}}", parts.join(","))
}

/// Every converter's options, as libsbml-utils.js's `getAllConvertersOptions` (an object by converter name).
pub fn converters_json() -> String {
    let parts: Vec<String> = CONVERTERS.iter().map(|c| format!("{}:{}", json_string(c.name), converter_json(c.name))).collect();
    format!("{{{}}}", parts.join(","))
}

/// The names of the converters (libsbml-utils.js's `getAvailableConverters`).
pub fn available() -> Vec<&'static str> {
    CONVERTERS.iter().map(|c| c.name).collect()
}

/// Converts an SBML document's text with the converter `converter` (its main option key or its libSBML name) and
/// `options` (libsbml-utils.js's JSON, see the module docs).
pub fn convert(text: &str, converter: &str, options: &str) -> Result<Converted, Refused> {
    let mut props = Properties::from_json(options)?;
    let spec = CONVERTERS
        .iter()
        .find(|c| c.main == converter || c.name == converter)
        .or_else(|| CONVERTERS.iter().find(|c| props.has(c.main)))
        .ok_or_else(|| refuse(Refusal::NotAvailable, format!("no converter '{converter}'")))?;
    props.options.entry(spec.main.to_string()).or_insert_with(|| "true".into());
    if props.target.is_none() {
        props.target = spec.target;
    }
    if !spec.implemented {
        return Err(refuse(Refusal::Unsupported, format!("the converter '{}' is not implemented", spec.name)));
    }
    if spec.main == "setLevelAndVersion" {
        return level_version(text, &props);
    }
    let mut sbml = Sbml::read(text).map_err(|m| refuse(Refusal::InvalidObject, m))?;
    let mut dropped = vec![];
    let changed = match spec.main {
        "expandFunctionDefinitions" => model::expand_function_definitions(&mut sbml, text, &props)?,
        "expandInitialAssignments" => model::expand_initial_assignments(&mut sbml, text)?,
        "promoteLocalParameters" => model::promote_local_parameters(&mut sbml)?,
        "sortRules" => model::sort_rules(&mut sbml, text)?,
        "replaceReactions" => model::replace_reactions(&mut sbml, text, &props)?,
        "replaceRateOf" => model::replace_rate_of(&mut sbml, text, &props)?,
        "renameSIds" => model::rename_sids(&mut sbml, &props)?,
        "stripPackage" => packages::strip_package(&mut sbml, &props)?,
        "flatten comp" => comp::flatten(&mut sbml, text, &props)?,
        "convert distrib to annotations" => packages::distrib_to_annotations(&mut sbml, &props)?,
        "convert fbc v1 to fbc v2" => packages::fbc_v1_to_v2(&mut sbml, &props)?,
        "convert fbc v2 to fbc v1" => packages::fbc_v2_to_v1(&mut sbml, &props)?,
        "convert cobra" => cobra::cobra_to_fbc(&mut sbml, &props)?,
        "convert fbc to cobra" => cobra::fbc_to_cobra(&mut sbml, text, &props, &mut dropped)?,
        "convert layout" => layout::layout(&mut sbml, &props)?,
        "units" => units::units(&mut sbml, text, &props)?,
        "inferUnits" => units::infer_units(&mut sbml, text)?,
        other => return Err(refuse(Refusal::NotAvailable, format!("no converter '{other}'"))),
    };
    // a document the converter did not change is returned as it was given
    if !changed {
        let issues = validate::validate(text, &validate::Options::default());
        return Ok(Converted { text: text.to_string(), issues, dropped });
    }
    checked(sbml.write(), Some(text)).map(|c| Converted { dropped, ..c })
}

/// The flat document of a comp document, external model definitions read relative to `base`: libSBML's flattening
/// without its validation (what is read afterwards is checked as any document is). None without the package.
pub(crate) fn flatten_comp(text: &str, base: &str) -> Result<Option<String>, Refused> {
    let mut props = Properties::default();
    props.options.insert("performValidation".into(), "false".into());
    props.options.insert("basePath".into(), base.into());
    let mut sbml = Sbml::read(text).map_err(|m| refuse(Refusal::InvalidObject, m))?;
    Ok(comp::flatten(&mut sbml, text, &props)?.then(|| sbml.write()))
}

/// The written document if the conversion added no validation error (every error of the output is one the source
/// already had, counted by rule id), else refused with its issues. Without a source (setLevelAndVersion, where the
/// writer reports its own refusals), any error refuses.
fn checked(text: String, source: Option<&str>) -> Result<Converted, Refused> {
    let issues = validate::validate(&text, &validate::Options::default());
    let mut had: BTreeMap<String, usize> = BTreeMap::new();
    if let Some(src) = source {
        for i in validate::validate(src, &validate::Options::default()) {
            if i.severity >= Severity::Error {
                *had.entry(i.id.to_string()).or_default() += 1;
            }
        }
    }
    let mut added = None;
    for i in issues.iter().filter(|i| i.severity >= Severity::Error) {
        match had.get_mut(&i.id.to_string()) {
            Some(n) if *n > 0 => *n -= 1,
            _ => {
                added = Some(format!("{} ({})", i.id, i.message));
                break;
            }
        }
    }
    match added {
        None => Ok(Converted { text, issues, dropped: vec![] }),
        Some(first) => Err(Refused { refusal: Refusal::InvalidOutput, message: format!("the converted document is invalid: {first}"), issues }),
    }
}

/// libSBML's check of the source document before a conversion (`checkConsistency`, every category): refused with
/// [`Refusal::InvalidSource`] on any error.
pub(crate) fn check_source(text: &str) -> Result<(), Refused> {
    let issues = validate::validate(text, &validate::Options::default());
    if issues.iter().any(|i| i.severity >= Severity::Error) {
        let first = issues.iter().find(|i| i.severity >= Severity::Error).map(|i| format!("{} ({})", i.id, i.message)).unwrap_or_default();
        return Err(Refused { refusal: Refusal::InvalidSource, message: format!("the document is invalid: {first}"), issues });
    }
    Ok(())
}

/// setLevelAndVersion: the all-levels writer ([`crate::write::to_sbml_level`]) on the core model of the document.
fn level_version(text: &str, props: &Properties) -> Result<Converted, Refused> {
    let (level, version) = props.target.ok_or_else(|| refuse(Refusal::InvalidTarget, "no target level and version"))?;
    if doc::core_ns(level, version).is_none() {
        return Err(refuse(Refusal::InvalidTarget, format!("SBML Level {level} Version {version} does not exist")));
    }
    // a steady-state start keeps the rest state the source document stores; nothing is computed here
    let read = crate::sbml::from_sbml(text).map_err(|e| refuse(Refusal::Unsupported, e.to_string()))?;
    let w = crate::write::level_at(&read.model, level as u8, version as u8, read.rest.as_deref()).map_err(|e| match e {
        crate::Error::Unsupported { .. } => refuse(Refusal::Failed, e.to_string()),
        other => refuse(Refusal::Unsupported, other.to_string()),
    })?;
    checked(w.text, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_json_shapes() {
        let p = Properties::from_json(r#"{"expandFunctionDefinitions": "true", "options": [{"key": "skipIds", "value": "f,g"}], "targetNamespaces": {"level": 2, "version": 4}}"#)
            .expect("options");
        assert!(p.flag("expandFunctionDefinitions", false));
        assert_eq!(p.get("skipIds"), "f,g");
        assert_eq!(p.target, Some((2, 4)));
        assert!(Properties::from_json("").expect("empty").options.is_empty());
        assert_eq!(Properties::from_json("[1]").expect_err("not an object").refusal, Refusal::InvalidAttributeValue);
    }

    #[test]
    fn registry_lists_libsbml_converters() {
        let all = converters_json();
        let v: serde_json::Value = serde_json::from_str(&all).expect("json");
        assert_eq!(v.as_object().expect("object").len(), 20);
        assert_eq!(v["SBML Function Definition Converter"]["main"]["key"], "expandFunctionDefinitions");
        assert_eq!(v["SBML Level Version Converter"]["targetNamespaces"]["level"], 3);
        assert_eq!(v["SBML Units Converter"]["options"][0]["key"], "removeUnusedUnits");
    }

    #[test]
    fn unknown_converter_is_not_available() {
        assert_eq!(convert("<sbml/>", "nonsense", "").expect_err("refused").refusal, Refusal::NotAvailable);
    }
}
