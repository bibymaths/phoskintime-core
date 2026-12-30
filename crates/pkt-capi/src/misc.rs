//! The module functions which belong to no class: options, names, the JIT, libm's scales, bifurcations, reports.

use crate::common::{method_names, optimizer_names, unknown};
use crate::model::sbml_error;
use crate::fit::options_dict;
use crate::value::{as_list, as_str, Args, Dict, Value};
use crate::{input, Failure, PktStatus};
use pkt_report::{Block, Document, Inline, ReportError, Table};
use pkt_sbml::json::J;
use pkt_sbml::validate::{validate, Issue, Options};
use pkt_sbml::write::{to_sbml_at_rest, to_sbml_level, to_sbml_with, Metadata};
use pktcore::fit::FitOptions;
use std::path::Path;
use pktcore::CoreError;

/// `values` mapped one by one with libm for the scales `scales` (`lin`, `log`, `log10`): the values sbmlsim-core
/// 0.99 checks its priors' supports with (see `libm_from_scale`).
fn libm_map(a: &Args, values: &str, f: fn(f64, &str) -> Option<f64>) -> Result<Value, Failure> {
    let (values, scales) = (a.vec(values)?, a.strs("scales")?);
    if scales.len() != values.len() {
        return Err(input(format!("{} scales for {} values", scales.len(), values.len())));
    }
    let mut out = Vec::with_capacity(values.len());
    for (&v, s) in values.iter().zip(&scales) {
        match f(v, s) {
            Some(y) => out.push(y),
            None => return Err(input(format!("scale '{s}' is lin, log or log10"))),
        }
    }
    Ok(Value::vec_f64(out))
}

fn value_error(msg: String) -> Failure {
    Failure(PktStatus::PKT_VALUE_ERROR, msg)
}

fn latex(language: &str) -> Result<bool, Failure> {
    match language {
        "latex" => Ok(true),
        "typst" => Ok(false),
        other => Err(value_error(format!("unknown language '{other}' (latex, typst)"))),
    }
}

fn invalid(e: ReportError) -> Failure {
    value_error(e.to_string())
}

// ---- report documents as trees: inline spans and blocks are tuples (kind, fields...) made by the C++ side ----

fn bad() -> Failure {
    input("internal: a report document of the wrong shape")
}

fn text(v: &Value) -> Result<String, Failure> {
    as_str(v).map(String::from).ok_or_else(bad)
}

fn items<T>(v: &Value, f: impl FnMut(&Value) -> Result<T, Failure>) -> Result<Vec<T>, Failure> {
    as_list(v).ok_or_else(bad)?.iter().map(f).collect()
}

fn inline(v: &Value) -> Result<Inline, Failure> {
    Ok(match as_list(v).ok_or_else(bad)? {
        [k, t] if as_str(k) == Some("text") => Inline::Text(text(t)?),
        [k, t] if as_str(k) == Some("code") => Inline::Code(text(t)?),
        [k, l, t] if as_str(k) == Some("math") => Inline::Math { latex: text(l)?, typst: text(t)? },
        [k, keys] if as_str(k) == Some("cite") => Inline::Cite(items(keys, text)?),
        [k, l] if as_str(k) == Some("ref") => Inline::Ref(text(l)?),
        _ => return Err(bad()),
    })
}

fn block(v: &Value) -> Result<Block, Failure> {
    Ok(match as_list(v).ok_or_else(bad)? {
        [k, content] if as_str(k) == Some("paragraph") => Block::Paragraph(items(content, inline)?),
        [k, l, t, label] if as_str(k) == Some("equation") => {
            Block::Equation { latex: text(l)?, typst: text(t)?, label: text(label)? }
        }
        [k, caption, header, rows, label, align] if as_str(k) == Some("table") => Block::Table(Table {
            caption: items(caption, inline)?,
            header: items(header, text)?,
            rows: items(rows, |row| items(row, inline))?,
            label: text(label)?,
            align: text(align)?,
        }),
        [k, path, caption, label] if as_str(k) == Some("figure") => {
            Block::Figure { path: text(path)?, caption: items(caption, inline)?, label: text(label)? }
        }
        [k, title, blocks, level, label] if as_str(k) == Some("section") => Block::Section {
            title: text(title)?,
            blocks: items(blocks, block)?,
            level: match level {
                Value::Int(i) => *i,
                Value::UInt(u) => (*u).try_into().map_err(|_| bad())?,
                _ => return Err(bad()),
            },
            label: text(label)?,
        },
        _ => return Err(bad()),
    })
}

/// A validator finding as a dict (`errorId` is libSBML's error id).
fn issue(i: &Issue) -> Value {
    let mut d = Dict::new();
    d.set("id", Value::UInt(i.id.into()));
    d.set("severity", Value::str(i.severity.as_str()));
    d.set("category", Value::str(i.category.as_str()));
    d.set("package", Value::str(i.package.as_str()));
    d.set("line", Value::UInt(i.line.into()));
    d.set("column", Value::UInt(i.column.into()));
    d.set("message", Value::str(i.message.as_str()));
    d.value()
}

/// Integers as floats: the format has one kind of number, and the writer compares its document with the reader's
/// (floats) to the letter.
fn floats(j: &mut J) {
    match j {
        J::Int(_) => *j = J::Float(j.as_f64().expect("a number")),
        J::Arr(v) => v.iter_mut().for_each(floats),
        J::Obj(kv) => kv.iter_mut().for_each(|(_, v)| floats(v)),
        _ => {}
    }
}

/// The SBML document of a core model (`pkt_sbml::write`).
fn sbml_write(a: &Args) -> Result<Value, Failure> {
    let mut doc = pkt_sbml::json::parse(a.str("model")?).map_err(|e| Failure::from(CoreError::Invalid(e)))?;
    floats(&mut doc);
    let level = |name| -> Result<u8, Failure> {
        let v = a.u64(name)?;
        u8::try_from(v).map_err(|_| input(format!("{name} = {v} is no SBML {name}")))
    };
    let (level, version) = (level("level")?, level("version")?);
    let rest = a.opt_vec("rest")?;
    let meta = a.opt_str("metadata")?.map(|m| Metadata::from_json(&m)).transpose().map_err(sbml_error)?;
    let written = match (&meta, &rest) {
        (Some(m), _) => to_sbml_with(&doc, level, version, rest.as_deref(), m),
        (None, Some(r)) => to_sbml_at_rest(&doc, level, version, r),
        (None, None) => to_sbml_level(&doc, level, version),
    }
    .map_err(sbml_error)?;
    let mut d = Dict::new();
    d.set("text", Value::Str(written.text));
    d.set("left_out", Value::List(written.left_out.into_iter().map(Value::Str).collect()));
    d.set("warnings", Value::List(written.warnings.iter().map(issue).collect()));
    Ok(d.value())
}

/// The findings of the SBML validator (`pkt_sbml::validate`), every category on unless turned off.
fn sbml_validate(a: &Args) -> Result<Value, Failure> {
    let options = Options {
        identifier: a.bool("identifier")?,
        general: a.bool("general")?,
        sbo: a.bool("sbo")?,
        mathml: a.bool("mathml")?,
        units: a.bool("units")?,
        strict_units: a.bool("strict_units")?,
        overdetermined: a.bool("overdetermined")?,
        modeling_practice: a.bool("modeling_practice")?,
    };
    Ok(Value::List(validate(a.str("text")?, &options).iter().map(issue).collect()))
}

/// `phoskintime_core.app.write_bundle`: the declaration and `{name: model document}` as JSON; the written
/// `bundle.json` text.
fn app_write(a: &Args) -> Result<Value, Failure> {
    let app: pkt_app::App =
        serde_json::from_str(a.str("app")?).map_err(|e| Failure::from(CoreError::Invalid(format!("app: {e}"))))?;
    let models = serde_json::from_str(a.str("models")?)
        .map_err(|e| Failure::from(CoreError::Invalid(format!("models: {e}"))))?;
    let bundle = pkt_app::write(&app, &models, Path::new(a.str("out_dir")?)).map_err(app_error)?;
    manifest_text(&bundle)
}

/// `phoskintime_core.app.read_bundle`: the checked `bundle.json` text.
fn app_read(a: &Args) -> Result<Value, Failure> {
    manifest_text(&pkt_app::read(Path::new(a.str("path")?)).map_err(app_error)?)
}

fn manifest_text(bundle: &pkt_app::Bundle) -> Result<Value, Failure> {
    serde_json::to_string(&bundle.manifest).map(Value::Str).map_err(|e| input(e.to_string()))
}

fn app_error(e: pkt_app::Error) -> Failure {
    let status = match e {
        pkt_app::Error::Invalid(_) => PktStatus::PKT_INVALID,
        pkt_app::Error::Io(_) => PktStatus::PKT_OS_ERROR,
    };
    Failure(status, e.to_string())
}

pub(crate) fn call(name: &str, a: &Args) -> Result<Value, Failure> {
    Ok(match name {
        "version" => Value::str(pktcore::VERSION),
        "sbml_write" => sbml_write(a)?,
        "sbml_validate" => sbml_validate(a)?,
        "app_write" => app_write(a)?,
        "app_read" => app_read(a)?,
        "default_options" => options_dict(&FitOptions::default()),
        "method_names" => Value::strs(&method_names()),
        "optimizer_names" => Value::strs(&optimizer_names()),
        "jit_enabled" => Value::Bool(pktcore::jit::enabled()),
        "jit_available" => Value::Bool(pktcore::jit::AVAILABLE),
        "set_jit" => {
            pktcore::jit::set_enabled(a.bool("on")?);
            Value::None
        }
        "libm_from_scale" => libm_map(a, "x", |v, s| match s {
            "lin" => Some(v),
            "log" => Some(libm::exp(v)),
            "log10" => Some(libm::pow(10.0, v)),
            _ => None,
        })?,
        "libm_to_scale" => libm_map(a, "values", |v, s| match s {
            "lin" => Some(v),
            "log" => Some(libm::log(v)),
            "log10" => Some(libm::log10(v)),
            _ => None,
        })?,
        // PEtab v1 -> v2 on disk (`pkt_sbml::petab_v1_to_v2`): the written problem file's path
        "petab_v1_to_v2" => {
            let (v1, out_dir) = (Path::new(a.str("v1")?), Path::new(a.str("out_dir")?));
            let path = pkt_sbml::petab_v1_to_v2(v1, out_dir).map_err(|e| {
                let status = match e {
                    pkt_sbml::Error::Unsupported { .. } => PktStatus::PKT_UNSUPPORTED,
                    pkt_sbml::Error::Invalid(_) | pkt_sbml::Error::NotValid { .. } => PktStatus::PKT_INVALID,
                };
                Failure(status, e.to_string())
            })?;
            Value::str(path.to_str().ok_or_else(|| input("the path is not valid UTF-8"))?)
        }
        // pkt-bif's messages as they are (no "input: " prefix)
        "bif_continue" => Value::Str(
            pkt_bif::api::continue_json(a.str("model")?, a.str("request")?)
                .map_err(|e| Failure(PktStatus::PKT_INPUT, e))?,
        ),
        // sbmlsim 0.84's Simulation as JSON in and out (pkt_sbml::experiment); the message as it is
        "experiment_roundtrip" => Value::Str(
            pkt_sbml::experiment::roundtrip(a.str("simulation")?).map_err(|e| Failure(PktStatus::PKT_INPUT, e))?,
        ),
        "bif_hybrid" => Value::Str(
            pkt_bif::api::hybrid_json(a.str("model")?, a.str("request")?)
                .map_err(|e| Failure(PktStatus::PKT_INPUT, e))?,
        ),
        "report_language" => Value::Bool(latex(a.str("language")?)?),
        "report_render" => {
            let is_latex = latex(a.str("language")?)?;
            let document = Document {
                title: a.str("title")?.to_string(),
                blocks: items(a.get("blocks"), block)?,
                bibliography: a.bool("bibliography")?,
            };
            let r = match (is_latex, a.bool("standalone")?) {
                (true, true) => pkt_report::render_latex_standalone(&document),
                (true, false) => pkt_report::render_latex(&document),
                (false, _) => pkt_report::render_typst(&document),
            };
            Value::Str(r.map_err(invalid)?)
        }
        "report_block" => {
            let is_latex = latex(a.str("language")?)?;
            let one = block(a.get("block"))?;
            let context = items(a.get("context"), block)?;
            let render = if is_latex { pkt_report::render_latex_block } else { pkt_report::render_typst_block };
            Value::Str(render(&one, &context).map_err(invalid)?)
        }
        "report_escape" => {
            let (t, l) = (a.str("text")?, a.str("language")?);
            Value::Str(if latex(l)? { pkt_report::escape_latex(t) } else { pkt_report::escape_typst(t) })
        }
        n => return Err(unknown(n)),
    })
}
