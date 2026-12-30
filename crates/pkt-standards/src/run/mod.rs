//! Running SED-ML on the core: a SED-ML file with its models in a folder ([`run_path`]) or the SED-ML files of an
//! OMEX archive ([`run_archive`]), giving its reports and plots as tables.
//!
//! - A model is an SBML document with the model's changes applied to its XML, read by `pkt-sbml` and compiled.
//! - A variable's XPath target selects a species, global parameter, compartment or reaction; its value is the
//!   model's symbol (a species in concentration unless `hasOnlySubstanceUnits`, a reaction's rate).
//! - A uniform time course starts at `initialTime`; `oneStep` continues from the model time and gives its two end
//!   points (as libroadrunner's `simulate(t, t + step, 2)`, which the SED-ML examples' tables show).
//! - A steady state is a point where every rate is within the tolerance (no stability asked, as KINSOL) and the
//!   conserved totals are those of the start.
//! - A repeated task applies its `setValue` changes to the model for each value of the range and runs the subtasks.
//!   With `resetModel="false"` the states carry over (not in models with events or initial assignments to
//!   parameters, which are refused). Its data are those of the runs one after the other; `shape` says how they split.
//! - A KiSAO id picks the core's method (see [`algorithm`]); one the core does not have is refused, never replaced,
//!   unless the caller names a `method`.

mod algorithm;
mod edit;
mod math;
mod steady;
mod table;
mod task;

use std::path::{Path, PathBuf};

use pktcore::rk::Method;
use serde::Serialize;

use crate::omex::{self, Archive};
use crate::sedml::{self, Document, Output};
use crate::{invalid, unsupported, Error};

pub use table::to_csv;

/// What a run may override.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Run every time course with this method, instead of the file's algorithm and its parameters.
    pub method: Option<Method>,
    pub rtol: Option<f64>,
    pub atol: Option<f64>,
    pub max_steps: Option<usize>,
    /// Give the outputs that can run and list the others in [`Run::refused`], instead of failing at the first.
    pub keep_going: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Column {
    /// The data set's id (a report) or the data generator's (a plot).
    pub id: String,
    pub label: String,
    pub values: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Curve {
    pub id: String,
    /// Column ids.
    pub x: String,
    pub y: String,
    /// A second curve column: the z of a surface, the upper bound of a shaded area.
    pub z: Option<String>,
}

/// One report or plot.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Table {
    /// The SED-ML file.
    pub sedml: String,
    pub id: String,
    pub name: Option<String>,
    /// `report`, `plot2D` or `plot3D`.
    pub kind: &'static str,
    pub columns: Vec<Column>,
    /// Of a plot: its curves or surfaces.
    pub curves: Vec<Curve>,
    /// `[points]`, or `[iterations, points]` of a repeated task whose runs have the same length.
    pub shape: Vec<usize>,
}

/// An output that was not produced.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Refusal {
    pub sedml: String,
    pub id: String,
    pub reason: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Run {
    pub outputs: Vec<Table>,
    pub refused: Vec<Refusal>,
}

/// Where the models a SED-ML file names are read from.
pub(crate) enum Source<'a> {
    Folder(PathBuf),
    /// The archive and the folder of the SED-ML file in it.
    Archive(&'a Archive, String),
}

impl Source<'_> {
    pub(crate) fn read(&self, name: &str) -> Result<String, Error> {
        let bytes = match self {
            Source::Folder(dir) => std::fs::read(dir.join(name)).map_err(|e| invalid(format!("model source '{name}': {e}")))?,
            Source::Archive(archive, folder) => {
                let joined = resolve(folder, name)?;
                archive.files.get(&joined).cloned().ok_or_else(|| invalid(format!("model source '{name}': not in the archive")))?
            }
        };
        let text = String::from_utf8(bytes).map_err(|_| invalid(format!("model source '{name}' is not UTF-8")))?;
        Ok(if text.contains('\r') { text.replace("\r\n", "\n").replace('\r', "\n") } else { text })
    }
}

/// `name` relative to the archive folder `folder`; `..` may go up, not out of the archive.
fn resolve(folder: &str, name: &str) -> Result<String, Error> {
    let mut parts: Vec<&str> = folder.split('/').filter(|p| !p.is_empty()).collect();
    for p in name.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop().ok_or_else(|| unsupported(format!("model source '{name}' (leaves the archive)"), ""))?;
            }
            p => parts.push(p),
        }
    }
    omex::normalize(&parts.join("/"))
}

fn run_document(doc: &Document, location: &str, source: Source, options: &Options, out: &mut Run) -> Result<(), Error> {
    let mut engine = task::Engine::new(doc, source, options)?;
    for output in &doc.outputs {
        match engine.table(output, location) {
            Ok(t) => out.outputs.push(t),
            Err(e) if options.keep_going => out.refused.push(Refusal {
                sedml: location.into(),
                id: output.base().id.clone().unwrap_or_default(),
                reason: e.to_string(),
            }),
            Err(e) => return Err(e),
        }
    }
    if doc.outputs.iter().all(|o| matches!(o, Output::Report { datasets, .. } if datasets.is_empty())) {
        return Err(invalid(format!("{location}: no output to produce")));
    }
    Ok(())
}

/// Run the SED-ML document `text`, its model sources relative to `folder`.
pub fn run_text(text: &str, folder: &Path, location: &str, options: &Options) -> Result<Run, Error> {
    let doc = sedml::read(text)?;
    let mut out = Run::default();
    run_document(&doc, location, Source::Folder(folder.to_path_buf()), options, &mut out)?;
    Ok(out)
}

/// Run the SED-ML files of an archive: its master files, or without one every SED-ML file.
pub fn run_archive(archive: &Archive, options: &Options) -> Result<Run, Error> {
    let sedml_files: Vec<_> = archive.contents.iter().filter(|c| omex::is_format(&c.format, "sed-ml")).collect();
    let masters: Vec<_> = sedml_files.iter().filter(|c| c.master).copied().collect();
    let chosen = if masters.is_empty() { sedml_files } else { masters };
    if chosen.is_empty() {
        return Err(invalid("the archive lists no SED-ML file"));
    }
    let mut out = Run::default();
    for content in chosen {
        let location = &content.location;
        let data = archive.files.get(location).ok_or_else(|| invalid(format!("'{location}' is not in the archive")))?;
        let text = std::str::from_utf8(data).map_err(|_| invalid(format!("'{location}' is not UTF-8")))?;
        let folder = location.rsplit_once('/').map_or("", |(f, _)| f);
        let doc = sedml::read(text);
        let result = doc.and_then(|d| run_document(&d, location, Source::Archive(archive, folder.into()), options, &mut out));
        match result {
            Ok(()) => {}
            Err(e) if options.keep_going => {
                out.refused.push(Refusal { sedml: location.clone(), id: String::new(), reason: e.to_string() });
            }
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

/// Run an OMEX archive or a SED-ML file, told apart by the zip signature.
pub fn run_path(path: &Path, options: &Options) -> Result<Run, Error> {
    let bytes = std::fs::read(path).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
    if bytes.starts_with(b"PK") {
        return run_archive(&Archive::read(&bytes)?, options);
    }
    let text = String::from_utf8(bytes).map_err(|_| invalid(format!("{} is not UTF-8", path.display())))?;
    let name = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let folder = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    run_text(&text, folder, &name, options)
}

/// Write every table of `run` as CSV under `folder` (`<sedml>/<id>.csv`); gives the files written.
pub fn write_csv(run: &Run, folder: &Path) -> Result<Vec<PathBuf>, Error> {
    let mut written = Vec::new();
    for t in &run.outputs {
        let dir = folder.join(omex::normalize(&t.sedml)?);
        if t.id.is_empty() || !t.id.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-') {
            return Err(invalid(format!("output id '{}' cannot name a file", t.id)));
        }
        std::fs::create_dir_all(&dir).map_err(|e| invalid(format!("{}: {e}", dir.display())))?;
        let path = dir.join(format!("{}.csv", t.id));
        std::fs::write(&path, to_csv(t)).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
        written.push(path);
    }
    Ok(written)
}
