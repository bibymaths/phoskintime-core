//! `pktcore sedml run` and `pktcore omex`: SED-ML and COMBINE archives (pkt-standards).
//!
//! - `pktcore sedml run <file.omex|file.sedml> [-o dir] [--method m] [--rtol x] [--atol x] [--max-steps n]
//!   [--keep-going]`: writes every report and plot as `<dir>/<sedml>/<id>.csv` (default dir `.`); refused outputs
//!   are listed on stderr and the exit code is 1.
//! - `pktcore sedml convert <in.sedml> <3|4> [-o out.sedml]`: read and write at that version of Level 1.
//! - `pktcore omex list <file.omex>`: the manifest and the metadata as JSON.
//! - `pktcore omex extract <file.omex> <dir>`: every file, the manifest included.
//! - `pktcore omex pack <dir> <out.omex>`: the folder `dir` with its `manifest.xml`, formats checked.

use std::path::{Path, PathBuf};

use pkt_standards::omex::{self, Archive};
use pkt_standards::{run, sedml};

const USAGE: &str = "usage: pktcore sedml run|convert ... | pktcore omex list|extract|pack ...";

/// The value following the option `name`.
fn option(args: &mut Vec<String>, name: &str) -> Result<Option<String>, String> {
    let Some(i) = args.iter().position(|a| a == name) else { return Ok(None) };
    if i + 1 >= args.len() {
        return Err(format!("{name} needs a value"));
    }
    let v = args.remove(i + 1);
    args.remove(i);
    Ok(Some(v))
}

fn parsed<T: std::str::FromStr>(args: &mut Vec<String>, name: &str) -> Result<Option<T>, String> {
    option(args, name)?.map(|v| v.parse().map_err(|_| format!("{name}: '{v}'"))).transpose()
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn save(path: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    std::fs::write(path, data).map_err(|e| format!("{}: {e}", path.display()))
}

fn sedml_command(mut args: Vec<String>) -> Result<bool, String> {
    let out = option(&mut args, "-o")?;
    match args.first().map(String::as_str) {
        Some("run") => {
            let method = option(&mut args, "--method")?
                .map(|m| pktcore::rk::Method::from_name(&m).ok_or_else(|| format!("unknown method '{m}'")))
                .transpose()?;
            let keep_going = args.iter().position(|a| a == "--keep-going").map(|i| args.remove(i)).is_some();
            let options = run::Options {
                method,
                rtol: parsed(&mut args, "--rtol")?,
                atol: parsed(&mut args, "--atol")?,
                max_steps: parsed(&mut args, "--max-steps")?,
                keep_going,
            };
            let [_, input] = args.as_slice() else { return Err(USAGE.into()) };
            let result = run::run_path(Path::new(input), &options).map_err(|e| e.to_string())?;
            for path in run::write_csv(&result, Path::new(out.as_deref().unwrap_or("."))).map_err(|e| e.to_string())? {
                println!("{}", path.display());
            }
            for r in &result.refused {
                eprintln!("refused: {} {}: {}", r.sedml, r.id, r.reason);
            }
            Ok(result.refused.is_empty())
        }
        Some("convert") => {
            let [_, input, version] = args.as_slice() else { return Err(USAGE.into()) };
            let text = String::from_utf8(read(Path::new(input))?).map_err(|e| e.to_string())?;
            let version = version.parse().map_err(|_| format!("version '{version}'"))?;
            let text = sedml::read(&text).and_then(|d| sedml::write(&d, version)).map_err(|e| e.to_string())?;
            match out {
                Some(p) => save(Path::new(&p), text.as_bytes())?,
                None => print!("{text}"),
            }
            Ok(true)
        }
        _ => Err(USAGE.into()),
    }
}

/// The files under `dir`, as archive locations.
fn files(dir: &Path, under: &str, out: &mut Vec<(String, PathBuf)>) -> Result<(), String> {
    for entry in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name().into_string().map_err(|_| "a file name that is not UTF-8".to_string())?;
        let location = if under.is_empty() { name } else { format!("{under}/{name}") };
        let kind = entry.file_type().map_err(|e| e.to_string())?;
        if kind.is_dir() {
            files(&entry.path(), &location, out)?;
        } else if kind.is_file() {
            out.push((location, entry.path()));
        } else {
            return Err(format!("{location}: not a file or folder (links are not followed)"));
        }
    }
    Ok(())
}

fn omex_command(args: &[String]) -> Result<bool, String> {
    let open = |p: &str| Archive::read(&read(Path::new(p))?).map_err(|e| e.to_string());
    match args {
        [c, input] if c == "list" => {
            let a = open(input)?;
            let value = serde_json::json!({
                "contents": a.contents,
                "unlisted": a.unlisted(),
                "metadata": a.metadata().map_err(|e| e.to_string())?,
            });
            println!("{}", serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?);
        }
        [c, input, dir] if c == "extract" => {
            let a = open(input)?;
            let dir = Path::new(dir);
            save(&dir.join("manifest.xml"), omex::write_manifest(&a.contents).as_bytes())?;
            for (name, data) in &a.files {
                save(&dir.join(name), data)?;
            }
        }
        [c, dir, output] if c == "pack" => {
            let mut found = Vec::new();
            files(Path::new(dir), "", &mut found)?;
            found.sort();
            let manifest = String::from_utf8(read(&Path::new(dir).join("manifest.xml"))?).map_err(|e| e.to_string())?;
            let mut a = Archive { contents: omex::parse_manifest(&manifest).map_err(|e| e.to_string())?, ..Default::default() };
            for (location, path) in found {
                if location != "manifest.xml" {
                    if !a.contents.iter().any(|c| c.location == location) {
                        return Err(format!("manifest.xml does not list '{location}'"));
                    }
                    a.files.insert(location, read(&path)?);
                }
            }
            save(Path::new(output), &a.write().map_err(|e| e.to_string())?)?;
        }
        _ => return Err(USAGE.into()),
    }
    Ok(true)
}

/// `args[0]` the command (`sedml` or `omex`), then its arguments.
pub fn main(mut args: Vec<String>) {
    let command = args.remove(0);
    let result = if command == "omex" { omex_command(&args) } else { sedml_command(args) };
    match result {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    }
}
