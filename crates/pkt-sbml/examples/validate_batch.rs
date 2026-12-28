//! Validates documents for the gate (`gates/x3_validator.py`): reads `id<TAB>path[<TAB>options file]` lines on stdin
//! (the options file holds libSBML's category keys, as `Options::from_json`), writes one JSON
//! line per document (`{"doc", "level", "version", "issues": [[id, severity, category, line, column, package]]}`),
//! then a line `{"doc": "__implemented__", "rules": {"l3v2": [...], ...}}`.

use std::io::{BufRead, Write};

use pkt_sbml::validate::{applicable, implemented, packages, validate, Options};

fn esc(s: &str) -> String {
    serde_json::to_string(s).expect("string")
}

fn main() {
    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for line in stdin.lock().lines() {
        let line = line.expect("stdin");
        let mut f = line.split('\t');
        let (Some(id), Some(path)) = (f.next(), f.next()) else { continue };
        let opts = match f.next().filter(|o| !o.is_empty()) {
            Some(o) => Options::from_json(&std::fs::read_to_string(o).expect("options")).expect("options"),
            None => Options::default(),
        };
        let bytes = std::fs::read(path).expect("read");
        let text = String::from_utf8_lossy(&bytes);
        let issues = validate(&text, &opts);
        let lv = |k: &str| {
            let t = text.as_ref();
            t.find("<sbml").and_then(|i| {
                let rest = &t[i..t[i..].find('>').map(|j| i + j).unwrap_or(t.len())];
                let a = rest.find(&format!("{k}=\""))? + k.len() + 2;
                rest[a..].split('"').next()?.trim().parse::<u32>().ok()
            })
        };
        let items: Vec<String> = issues
            .iter()
            .map(|i| format!("[{},{},{},{},{},{}]", i.id, esc(i.severity.as_str()), esc(i.category.as_str()), i.line, i.column, esc(&i.package)))
            .collect();
        let pk: Vec<String> = packages(&text).iter().map(|p| esc(p)).collect();
        writeln!(
            out,
            "{{\"doc\":{},\"level\":{},\"version\":{},\"packages\":[{}],\"issues\":[{}]}}",
            esc(id),
            lv("level").unwrap_or(0),
            lv("version").unwrap_or(0),
            pk.join(","),
            items.join(",")
        )
        .expect("write");
    }
    let mut rules = vec![];
    let mut appl = vec![];
    let list = |v: Vec<u32>| v.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",");
    for (l, v) in [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (3, 1), (3, 2)] {
        rules.push(format!("\"l{l}v{v}\":[{}]", list(implemented(l, v))));
        appl.push(format!("\"l{l}v{v}\":[{}]", list(applicable(l, v))));
    }
    writeln!(out, "{{\"doc\":\"__implemented__\",\"rules\":{{{}}},\"applicable\":{{{}}}}}", rules.join(","), appl.join(",")).expect("write");
}
