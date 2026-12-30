//! `write_bundle <app.json> <out-dir> name=<model.json> ...`: the writer from the command line (web/test/app.mjs).
use std::collections::BTreeMap;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [app, out, models @ ..] = args.as_slice() else {
        return Err("usage: write_bundle <app.json> <out-dir> name=<model.json> ...".into());
    };
    let app: pkt_app::App = serde_json::from_str(&std::fs::read_to_string(app)?)?;
    let mut documents = BTreeMap::new();
    for m in models {
        let (name, path) = m.split_once('=').ok_or("a model is name=<path>")?;
        documents.insert(name.to_string(), std::fs::read_to_string(path)?);
    }
    pkt_app::write(&app, &documents, Path::new(out))?;
    Ok(())
}
