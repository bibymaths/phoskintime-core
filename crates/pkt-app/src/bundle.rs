//! `pktbundle/1`: a folder with `bundle.json` and `models/<key>.json`.

use crate::types::{limits, App, Panel};
use crate::validate::{self, ident};
use crate::{invalid, Error};
use pkt_model::expr::Expr;
use pkt_model::model::{Assign, Valued};
use pkt_model::Model;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// The contract of the bundles this version writes and reads.
pub const CONTRACT: &str = "pktbundle/1";

/// `bundle.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// [`CONTRACT`].
    pub contract: String,
    /// Who wrote it, `phoskintime-core <version>`.
    pub generator: String,
    /// The model documents.
    pub models: BTreeMap<String, ModelFile>,
    /// `{panel: {variant: model key}}`.
    pub runs: BTreeMap<String, BTreeMap<String, String>>,
    /// The declaration.
    pub app: App,
}

/// One model document of a bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelFile {
    /// `models/<key>.json`.
    pub file: String,
    /// `{constant: name}`: where a derived constant's own value is in this document. A scenario or a parameter set
    /// that sets the constant sets that name instead.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rename: BTreeMap<String, String>,
}

/// A bundle in memory: the manifest and the text of every model document, by key.
#[derive(Debug, Clone)]
pub struct Bundle {
    /// `bundle.json`.
    pub manifest: Manifest,
    /// Model documents by key.
    pub documents: BTreeMap<String, String>,
}

/// Check the declaration against the model documents (`{name: phoskintime-core-model/1 JSON}`) and apply the
/// derived targets of its panels.
///
/// # Errors
///
/// [`Error::Invalid`] naming the first thing that is wrong.
pub fn build(app: &App, models: &BTreeMap<String, String>) -> Result<Bundle, Error> {
    validate::declaration(app)?;
    let mut documents = BTreeMap::new();
    let mut files = BTreeMap::new();
    let mut runs: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    // (base model, the panel's changes) -> model key, so that panels with the same changes share a document
    let mut seen: BTreeMap<(String, String), String> = BTreeMap::new();
    for variant in &app.variants {
        let Some(text) = models.get(&variant.model) else {
            return invalid(format!("variant {:?}: no model named {:?}", variant.id, variant.model));
        };
        ident("model name", &variant.model)?;
        let base = Model::from_json(text).map_err(|e| Error::Invalid(format!("model {:?}: {e}", variant.model)))?;
        for panel in &app.panels {
            let constants: BTreeSet<&str> = base.constants.iter().map(|c| c.id.as_str()).collect();
            let own: Vec<(&str, f64)> = panel
                .knobs
                .iter()
                .filter(|k| !constants.contains(k.id.as_str()))
                .map(|k| (k.id.as_str(), k.default))
                .collect();
            let change = if own.is_empty() && panel.simulation.derived.is_empty() {
                String::new()
            } else {
                let derived: BTreeMap<&str, serde_json::Value> =
                    panel.simulation.derived.iter().map(|(t, e)| (t.as_str(), e.to_value())).collect();
                serde_json::to_string(&(&own, derived)).unwrap_or_default()
            };
            let key = match seen.get(&(variant.model.clone(), change.clone())) {
                Some(k) => k.clone(),
                None => {
                    let (key, document, rename) = if change.is_empty() {
                        (variant.model.clone(), text.clone(), BTreeMap::new())
                    } else {
                        let key = format!("{}.{}", variant.model, seen.len());
                        let (document, rename) = derive(text, base.clone(), panel, &own)?;
                        (key, document, rename)
                    };
                    if documents.insert(key.clone(), document).is_some() {
                        return invalid(format!("model name {key:?} is used twice"));
                    }
                    files.insert(key.clone(), ModelFile { file: format!("models/{key}.json"), rename });
                    seen.insert((variant.model.clone(), change), key.clone());
                    key
                }
            };
            runs.entry(panel.id.clone()).or_default().insert(variant.id.clone(), key);
        }
    }
    let manifest = Manifest {
        contract: CONTRACT.into(),
        generator: format!("phoskintime-core {}", env!("CARGO_PKG_VERSION")),
        models: files,
        runs,
        app: app.clone(),
    };
    let bundle = Bundle { manifest, documents };
    validate::bundle(&bundle)?;
    Ok(bundle)
}

/// `base` with the panel's own knobs as constants and its derived constants as assignments.
fn derive(
    text: &str,
    mut m: Model,
    panel: &Panel,
    own: &[(&str, f64)],
) -> Result<(String, BTreeMap<String, String>), Error> {
    let at = format!("panel {:?}", panel.id);
    // serde_json writes a non-finite number as null: refuse rather than change the model
    if serde_json::from_str::<serde_json::Value>(text).is_err() {
        return invalid(format!("{at}: a model with non-finite numbers cannot take derived targets or knob inputs"));
    }
    let mut used: BTreeSet<String> = m.constants.iter().chain(&m.discrete).map(|v| v.id.clone()).collect();
    used.extend(m.states.iter().map(|s| s.id.clone()));
    used.extend(m.assignments.iter().map(|a| a.target.clone()));
    used.extend(m.reactions.iter().map(|r| r.id.clone()));
    let mut read = Vec::new();
    panel.simulation.derived.values().for_each(|e| e.symbols(&mut read));
    for &(id, default) in own {
        if !read.contains(&id) {
            return invalid(format!("{at}: knob {id:?} is no constant of the model and no derived formula reads it"));
        }
        if !used.insert(id.to_string()) {
            return invalid(format!("{at}: knob {id:?} is another variable of the model"));
        }
        m.constants.push(Valued { id: id.into(), value: Some(default) });
    }
    let mut rename = BTreeMap::new();
    for (target, formula) in &panel.simulation.derived {
        let set_elsewhere = m.initial_assignments.iter().any(|a| &a.target == target)
            || m.events.iter().any(|e| e.assignments.iter().any(|a| &a.target == target));
        let Some(c) = m.constants.iter_mut().find(|c| &c.id == target) else {
            return invalid(format!("{at}: derived target {target:?} is no constant of the model"));
        };
        if set_elsewhere {
            return invalid(format!("{at}: derived target {target:?} is set by an initial assignment or an event"));
        }
        let base = format!("{target}__base");
        if !used.insert(base.clone()) {
            return invalid(format!("{at}: the model already has a variable {base:?}"));
        }
        c.id = base.clone();
        m.assignments.push(Assign { target: target.clone(), math: replace(formula, target, &base) });
        rename.insert(target.clone(), base);
    }
    let mut document = serde_json::to_value(&m).map_err(|e| Error::Invalid(format!("{at}: {e}")))?;
    // the optional keys of the format are left out when unset (its schema does not take null)
    if let Some(o) = document.as_object_mut() {
        o.retain(|_, v| !v.is_null());
    }
    let document = document.to_string();
    Ok((document, rename))
}

fn replace(e: &Expr, from: &str, to: &str) -> Expr {
    match e {
        Expr::Sym(s) if s == from => Expr::sym(to),
        Expr::Op(op, args) => Expr::Op(*op, args.iter().map(|a| replace(a, from, to)).collect()),
        other => other.clone(),
    }
}

/// [`build`] and write the folder `out`, which must be new or empty.
///
/// # Errors
///
/// As [`build`]; [`Error::Io`] when the folder cannot be written or is not empty.
pub fn write(app: &App, models: &BTreeMap<String, String>, out: &Path) -> Result<Bundle, Error> {
    let bundle = build(app, models)?;
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", out.display()));
    if out.exists() && std::fs::read_dir(out).map_err(io)?.next().is_some() {
        return Err(Error::Io(format!("{} is not empty", out.display())));
    }
    std::fs::create_dir_all(out.join("models")).map_err(io)?;
    for (key, file) in &bundle.manifest.models {
        std::fs::write(out.join(&file.file), &bundle.documents[key]).map_err(io)?;
    }
    let manifest = serde_json::to_string(&bundle.manifest).map_err(|e| Error::Invalid(e.to_string()))?;
    // last, so that a folder with a bundle.json is complete
    std::fs::write(out.join("bundle.json"), manifest).map_err(io)?;
    Ok(bundle)
}

fn text_of(path: &Path) -> Result<String, Error> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let size = std::fs::metadata(path).map_err(io)?.len();
    if size > limits::MAX_FILE_BYTES {
        return invalid(format!("{}: {size} bytes are more than {}", path.display(), limits::MAX_FILE_BYTES));
    }
    std::fs::read_to_string(path).map_err(io)
}

/// Read the bundle folder `dir` and check it.
///
/// # Errors
///
/// [`Error::Io`] for a file that cannot be read, [`Error::Invalid`] for another contract or a broken bundle.
pub fn read(dir: &Path) -> Result<Bundle, Error> {
    let text = text_of(&dir.join("bundle.json"))?;
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| Error::Invalid(format!("bundle.json: {e}")))?;
    if value["contract"] != CONTRACT {
        return invalid(format!("bundle.json: contract {}, expected {CONTRACT:?}", value["contract"]));
    }
    let manifest: Manifest =
        serde_json::from_value(value).map_err(|e| Error::Invalid(format!("bundle.json: {e}")))?;
    let mut documents = BTreeMap::new();
    for (key, file) in &manifest.models {
        ident("model key", key)?;
        // no other path: a bundle reads nothing outside its folder
        if file.file != format!("models/{key}.json") {
            return invalid(format!("model {key:?}: file {:?} is not \"models/{key}.json\"", file.file));
        }
        documents.insert(key.clone(), text_of(&dir.join(&file.file))?);
    }
    let bundle = Bundle { manifest, documents };
    validate::declaration(&bundle.manifest.app)?;
    validate::bundle(&bundle)?;
    Ok(bundle)
}
