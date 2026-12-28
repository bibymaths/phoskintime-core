//! For `gates/sbml_writer_levels.py`: reads each SBML file of a list and writes its core model to every level and
//! version. `<n>.core.json`, `<n>.<level><version>.xml`, and `manifest.jsonl` with the outcome per target.
//!
//!     cargo run --release -p pkt-sbml --example levels_dump -- <list> <folder>

use std::path::Path;

use pkt_sbml::from_sbml;
use pkt_sbml::json::{dumps, J};
use pkt_sbml::write::{to_sbml_level, TARGETS};

/// A refusal as the manifest records it.
fn refusal(e: pkt_sbml::Error) -> J {
    match e {
        pkt_sbml::Error::Unsupported { feature, .. } => J::obj(vec![("feature", J::s(&feature))]),
        other => J::obj(vec![("invalid", J::s(&other.to_string()))]),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out).expect("folder");
    let mut manifest = String::new();
    for (n, file) in std::fs::read_to_string(&args[1]).expect("list").lines().enumerate() {
        let mut record = J::obj(vec![("n", J::Int(n as i128)), ("file", J::s(file))]);
        match std::fs::read_to_string(file).map(|t| from_sbml(&t)) {
            Err(e) => record.set("read", J::obj(vec![("invalid", J::s(&e.to_string()))])),
            Ok(Err(e)) => record.set("read", refusal(e)),
            Ok(Ok(core)) => {
                std::fs::write(out.join(format!("{n}.core.json")), dumps(&core)).expect("write");
                for (level, version) in TARGETS {
                    let key = format!("l{level}v{version}");
                    let value = match to_sbml_level(&core, level, version) {
                        Ok(w) => {
                            std::fs::write(out.join(format!("{n}.{key}.xml")), w.text).expect("write");
                            J::Bool(true)
                        }
                        Err(e) => refusal(e),
                    };
                    record.set(&key, value);
                }
            }
        }
        manifest.push_str(&dumps(&record));
        manifest.push('\n');
    }
    std::fs::write(out.join("manifest.jsonl"), manifest).expect("manifest");
}
