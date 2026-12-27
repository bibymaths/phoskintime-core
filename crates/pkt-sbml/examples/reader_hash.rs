//! The reader's output hash on every input of a list: lines `sbml <file>`, `petab <directory>`, `formula <text>`;
//! prints `<SHA-256 of the output, or the error> <line>` per input. For before / after comparisons.
//!
//!     cargo run --release -p pkt-sbml --example reader_hash -- <list>

use pkt_sbml::{formula, from_petab, from_sbml_file, json::dumps, sha256_hex};

fn main() {
    let list = std::env::args().nth(1).expect("usage: reader_hash <list>");
    for line in std::fs::read_to_string(list).expect("list").lines() {
        let (kind, x) = line.split_once(' ').expect("<kind> <input>");
        let out = match kind {
            "sbml" => from_sbml_file(std::path::Path::new(x)),
            "petab" => from_petab(x),
            "formula" => formula(x),
            _ => panic!("kind {kind}"),
        };
        match out {
            Ok(j) => println!("{} {line}", sha256_hex(dumps(&j).as_bytes())),
            Err(e) => println!("ERR[{e}] {line}"),
        }
    }
}
