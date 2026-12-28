//! For `gates/x3_converters.py`: reads jobs on stdin, one per line, tab-separated, and writes one JSON line per job:
//!
//! - `convert <id> <path> <converter> <options JSON> <out path>`: `pkt_sbml::convert::convert`; the converted text is
//!   written to `<out path>`; `{"id", "ok", "refusal", "message", "issues": [[id, severity]], "changed", "dropped"}`;
//! - `model <id> <path> <out path>`: the core model of a document (`from_sbml`), written as JSON to `<out path>`;
//!   `{"id", "ok", "message"}`.
//!
//!     cargo run --release -p pkt-sbml --example convert_batch < jobs.tsv

use std::io::{BufRead, Write};

use pkt_sbml::convert::convert;
use pkt_sbml::json::{dumps, J};

fn esc(s: &str) -> String {
    serde_json::to_string(s).expect("string")
}

fn main() {
    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for line in stdin.lock().lines() {
        let line = line.expect("stdin");
        let f: Vec<&str> = line.split('\t').collect();
        let read = |p: &str| std::fs::read(p).map(|b| String::from_utf8_lossy(&b).into_owned());
        let record = match f.as_slice() {
            ["convert", id, path, converter, options, dest] => match read(path) {
                Err(e) => format!("{{\"id\":{},\"ok\":false,\"refusal\":\"io\",\"message\":{}}}", esc(id), esc(&e.to_string())),
                Ok(text) => match std::panic::catch_unwind(|| convert(&text, converter, options)) {
                    Err(_) => format!("{{\"id\":{},\"ok\":false,\"refusal\":\"panic\",\"code\":0,\"message\":\"panic\",\"issues\":[]}}", esc(id)),
                    Ok(Ok(c)) => {
                        std::fs::write(dest, &c.text).expect("write");
                        let issues: Vec<String> = c.issues.iter().map(|i| format!("[{},{}]", i.id, esc(i.severity.as_str()))).collect();
                        format!(
                            "{{\"id\":{},\"ok\":true,\"changed\":{},\"issues\":[{}],\"dropped\":{}}}",
                            esc(id),
                            c.text != text,
                            issues.join(","),
                            serde_json::to_string(&c.dropped).expect("strings")
                        )
                    }
                    Ok(Err(e)) => {
                        let issues: Vec<String> = e.issues.iter().map(|i| format!("[{},{}]", i.id, esc(i.severity.as_str()))).collect();
                        format!(
                            "{{\"id\":{},\"ok\":false,\"refusal\":{},\"code\":{},\"message\":{},\"issues\":[{}]}}",
                            esc(id),
                            esc(e.refusal.as_str()),
                            e.refusal.code(),
                            esc(&e.message),
                            issues.join(",")
                        )
                    }
                },
            },
            ["model", id, path, dest] => match read(path).map(|t| std::panic::catch_unwind(|| pkt_sbml::from_sbml(&t)).unwrap_or_else(|_| Err(pkt_sbml::Error::Invalid("panic".into())))) {
                Err(e) => format!("{{\"id\":{},\"ok\":false,\"message\":{}}}", esc(id), esc(&e.to_string())),
                Ok(Err(e)) => format!("{{\"id\":{},\"ok\":false,\"message\":{}}}", esc(id), esc(&e.to_string())),
                Ok(Ok(mut m)) => {
                    m.set("source", J::Null);
                    std::fs::write(dest, dumps(&m)).expect("write");
                    format!("{{\"id\":{},\"ok\":true}}", esc(id))
                }
            },
            _ => format!("{{\"id\":null,\"ok\":false,\"message\":{}}}", esc(&format!("bad job line: {line}"))),
        };
        writeln!(out, "{record}").expect("stdout");
        out.flush().expect("flush");
    }
}
