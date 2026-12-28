//! For `gates/l2_reader.py`: every SBML file of a list (one path per line) read into its core model, `<n>.core.json`,
//! and written back as SBML, `<n>.written.xml`, in a folder; `manifest.jsonl` there has one line per file with the
//! refusal (`feature`, `at`) or the writer's error.
//!
//!     cargo run --release -p pkt-sbml --example l2_dump -- <list> <folder>

use pkt_sbml::json::{dumps, J};
use pkt_sbml::{from_sbml_file, write::to_sbml_document, Error};

fn main() {
    let mut args = std::env::args().skip(1);
    let (list, out) = (args.next().expect("list"), std::path::PathBuf::from(args.next().expect("folder")));
    std::fs::create_dir_all(&out).expect("folder");
    let mut manifest = String::new();
    for (n, file) in std::fs::read_to_string(list).expect("list").lines().enumerate() {
        let mut line = J::obj(vec![("n", J::Int(n as i128)), ("file", J::s(file))]);
        match from_sbml_file(std::path::Path::new(file)) {
            Ok(model) => {
                std::fs::write(out.join(format!("{n}.core.json")), dumps(&model)).expect("core model");
                match to_sbml_document(&model) {
                    Ok(w) => std::fs::write(out.join(format!("{n}.written.xml")), w.text).expect("written"),
                    Err(e) => line.set("write_error", J::s(&e.to_string())),
                }
            }
            Err(Error::Unsupported { feature, at }) => {
                line.set("feature", J::s(&feature));
                line.set("at", J::s(&at));
            }
            Err(Error::Invalid(m)) => line.set("invalid", J::s(&m)),
            Err(e @ Error::NotValid { .. }) => line.set("invalid", J::s(&e.to_string())),
        }
        manifest.push_str(&dumps(&line));
        manifest.push('\n');
    }
    std::fs::write(out.join("manifest.jsonl"), manifest).expect("manifest");
}
