//! SED-ML and COMBINE/OMEX calls (`pkt-standards`; `phoskintime_core.sedml` and `phoskintime_core.omex`).

use std::path::Path;

use pkt_standards::omex::{Archive, Content, Metadata};
use pkt_standards::run::{self, Options, Run};
use pkt_standards::{sedml, Error};
use pktcore::rk::Method;
use serde_json::json;

use crate::common::{method_names, unknown};
use crate::value::{Args, Dict, Value};
use crate::{input, Failure, PktStatus};

fn failed(e: Error) -> Failure {
    let status = match e {
        Error::Unsupported { .. } => PktStatus::PKT_UNSUPPORTED,
        Error::Invalid(_) => PktStatus::PKT_INVALID,
        Error::Solve(_) => PktStatus::PKT_SOLVE_FAILED,
    };
    Failure(status, e.to_string())
}

fn read_file(path: &str) -> Result<Vec<u8>, Failure> {
    std::fs::read(path).map_err(|e| Failure(PktStatus::PKT_OS_ERROR, format!("{path}: {e}")))
}

fn write_file(path: &Path, data: &[u8]) -> Result<(), Failure> {
    let os = |e: std::io::Error| Failure(PktStatus::PKT_OS_ERROR, format!("{}: {e}", path.display()));
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(os)?;
    }
    std::fs::write(path, data).map_err(os)
}

fn json_text(v: &impl serde::Serialize) -> Result<Value, Failure> {
    serde_json::to_string(v).map(Value::Str).map_err(|e| input(e.to_string()))
}

fn archive(a: &Args) -> Result<Archive, Failure> {
    Archive::read(&read_file(a.str("path")?)?).map_err(failed)
}

/// An archive to write: entries with their data in a file or as text, and the metadata to generate.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    entries: Vec<Entry>,
    #[serde(default)]
    metadata: Option<Vec<Metadata>>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    location: String,
    format: String,
    #[serde(default)]
    master: bool,
    file: Option<String>,
    text: Option<String>,
}

fn omex_write(a: &Args) -> Result<Value, Failure> {
    let spec: Spec = serde_json::from_str(a.str("spec")?).map_err(|e| input(format!("spec: {e}")))?;
    let mut archive = Archive::default();
    archive.contents.push(Content {
        location: ".".into(),
        format: "http://identifiers.org/combine.specifications/omex".into(),
        master: false,
    });
    for e in spec.entries {
        let data = match (e.file, e.text) {
            (Some(path), None) => read_file(&path)?,
            (None, Some(text)) => text.into_bytes(),
            _ => return Err(input(format!("entry '{}' needs one of 'file' and 'text'", e.location))),
        };
        archive.add(&e.location, &e.format, e.master, data).map_err(failed)?;
    }
    if let Some(metadata) = spec.metadata {
        let text = pkt_standards::omex::write_metadata(&metadata);
        let format = "http://identifiers.org/combine.specifications/omex-metadata";
        archive.add("metadata.rdf", format, false, text.into_bytes()).map_err(failed)?;
    }
    write_file(Path::new(a.str("path")?), &archive.write().map_err(failed)?)?;
    Ok(Value::None)
}

fn run_value(r: Run) -> Value {
    let outputs = r
        .outputs
        .into_iter()
        .map(|t| {
            let mut d = Dict::new();
            d.set("sedml", Value::Str(t.sedml));
            d.set("id", Value::Str(t.id));
            d.set("name", Value::opt(t.name, Value::Str));
            d.set("kind", Value::str(t.kind));
            let columns = t.columns.into_iter().map(|c| {
                let mut d = Dict::new();
                d.set("id", Value::Str(c.id));
                d.set("label", Value::Str(c.label));
                d.set("values", Value::vec_f64(c.values));
                d.value()
            });
            d.set("columns", Value::List(columns.collect()));
            let curves = t.curves.into_iter().map(|c| {
                let mut d = Dict::new();
                d.set("id", Value::Str(c.id));
                d.set("x", Value::Str(c.x));
                d.set("y", Value::Str(c.y));
                d.set("z", Value::opt(c.z, Value::Str));
                d.value()
            });
            d.set("curves", Value::List(curves.collect()));
            d.set("shape", Value::List(t.shape.into_iter().map(Value::uint).collect()));
            d.value()
        })
        .collect();
    let refused = r
        .refused
        .into_iter()
        .map(|x| {
            let mut d = Dict::new();
            d.set("sedml", Value::Str(x.sedml));
            d.set("id", Value::Str(x.id));
            d.set("reason", Value::Str(x.reason));
            d.value()
        })
        .collect();
    let mut d = Dict::new();
    d.set("outputs", Value::List(outputs));
    d.set("refused", Value::List(refused));
    d.value()
}

fn sedml_run(a: &Args) -> Result<Value, Failure> {
    let method = a
        .opt_str("method")?
        .map(|m| {
            Method::from_name(&m).ok_or_else(|| {
                input(format!("unknown integration method '{m}' (one of {})", method_names().join(", ")))
            })
        })
        .transpose()?;
    let options = Options {
        method,
        rtol: a.opt_f64("rtol")?,
        atol: a.opt_f64("atol")?,
        max_steps: a.opt_usize("max_steps")?,
        keep_going: a.bool("keep_going")?,
    };
    let result = run::run_path(Path::new(a.str("path")?), &options).map_err(failed)?;
    if let Some(dir) = a.opt_str("out_dir")? {
        run::write_csv(&result, Path::new(&dir)).map_err(failed)?;
    }
    Ok(run_value(result))
}

pub(crate) fn call(name: &str, a: &Args) -> Result<Value, Failure> {
    Ok(match name {
        "omex_read" => {
            let archive = archive(a)?;
            let metadata = archive.metadata().map_err(failed)?;
            json_text(&json!({"contents": archive.contents, "unlisted": archive.unlisted(), "metadata": metadata}))?
        }
        "omex_extract" => {
            let archive = archive(a)?;
            let dir = Path::new(a.str("out_dir")?);
            let manifest = pkt_standards::omex::write_manifest(&archive.contents);
            write_file(&dir.join("manifest.xml"), manifest.as_bytes())?;
            for (name, data) in &archive.files {
                write_file(&dir.join(name), data)?;
            }
            Value::None
        }
        "omex_write" => omex_write(a)?,
        "sedml_read" => json_text(&sedml::read(a.str("text")?).map_err(failed)?)?,
        "sedml_write" => {
            let doc: sedml::Document = serde_json::from_str(a.str("document")?).map_err(|e| input(format!("document: {e}")))?;
            let version = match a.opt_usize("version")? {
                Some(v) => u8::try_from(v).map_err(|_| input(format!("version {v}")))?,
                None => doc.version,
            };
            Value::Str(sedml::write(&doc, version).map_err(failed)?)
        }
        "sedml_run" => sedml_run(a)?,
        n => return Err(unknown(n)),
    })
}
