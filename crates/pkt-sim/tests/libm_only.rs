//! Lint (owner decision 2026-12-27, ACCEPTANCE.md, platform-independent bits): the sources of the crates below call
//! no `f64` / `f32` math function of the platform, only the `libm` crate's. `powi` and `sqrt` stay (the same
//! multiplications on every target; exact). `#[cfg(test)]` items, `tests/` and `benches/` are not checked.
use std::path::{Path, PathBuf};

const CRATES: [&str; 6] = ["pkt-sim", "pkt-fit", "pkt-trf", "pkt-problem", "pkt-linalg", "pkt-kernels"];

/// `hypot` is not transcendental, but it is not exactly rounded either: its last bit depends on the platform.
const BANNED: [&str; 25] = [
    "powf", "exp", "exp2", "ln", "log", "log2", "log10", "exp_m1", "ln_1p", "cbrt", "hypot", "sin", "cos", "tan",
    "sin_cos", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
];

/// The source with comments and the contents of string and character literals blanked (newlines kept).
fn blank(src: &str) -> Vec<u8> {
    let b = src.as_bytes();
    let mut out = b.to_vec();
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let wipe = |out: &mut Vec<u8>, from: usize, to: usize| {
        for c in &mut out[from..to] {
            if *c != b'\n' {
                *c = b' ';
            }
        }
    };
    let mut i = 0;
    while i < b.len() {
        let rest = &b[i..];
        let start = i;
        if rest.starts_with(b"//") {
            i += rest.iter().position(|&c| c == b'\n').unwrap_or(rest.len());
        } else if rest.starts_with(b"/*") {
            let mut depth = 0;
            while i < b.len() {
                if b[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if b[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
        } else if b[i] == b'r'
            && (i == 0 || !ident(b[i - 1]) || b[i - 1] == b'b')
            && rest[1..].iter().find(|&&c| c != b'#') == Some(&b'"')
        {
            let hashes = rest[1..].iter().take_while(|&&c| c == b'#').count();
            let close = format!("\"{}", "#".repeat(hashes));
            let body = i + 2 + hashes;
            i = body + src[body..].find(&close).map_or(b.len() - body, |p| p + close.len());
        } else if b[i] == b'"' {
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            i = (i + 1).min(b.len());
        } else if b[i] == b'\'' {
            // a character literal ('x', '\n', '"'), else a lifetime
            let body = &src[i + 1..];
            let len = if body.starts_with('\\') {
                body[2..].find('\'').map(|p| p + 4)
            } else {
                body.chars().next().filter(|c| body[c.len_utf8()..].starts_with('\'')).map(|c| c.len_utf8() + 2)
            };
            match len {
                Some(n) => i += n,
                None => {
                    i += 1;
                    continue;
                }
            }
        } else {
            i += 1;
            continue;
        }
        wipe(&mut out, start, i.min(b.len()));
    }
    out
}

/// Blanks every `#[cfg(test)]` item: up to its `;`, or to the brace that closes its first one.
fn drop_test_items(code: &mut [u8]) {
    const MARK: &[u8] = b"#[cfg(test)]";
    let mut i = 0;
    while i + MARK.len() <= code.len() {
        if !code[i..].starts_with(MARK) {
            i += 1;
            continue;
        }
        let (mut j, mut depth, mut brackets) = (i + MARK.len(), 0usize, 0usize);
        while j < code.len() {
            match code[j] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                b'(' | b'[' => brackets += 1,
                b')' | b']' => brackets -= 1,
                b';' if depth == 0 && brackets == 0 => break,
                _ => {}
            }
            j += 1;
        }
        let end = (j + 1).min(code.len());
        for c in &mut code[i..end] {
            if *c != b'\n' {
                *c = b' ';
            }
        }
        i = end;
    }
}

/// (line, name) of every banned call: `x.name(..)` (also `x.name::<..>`), or the path `f64::name` / `f32::name`.
fn calls(src: &str) -> Vec<(usize, String)> {
    let mut code = blank(src);
    drop_test_items(&mut code);
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let before = |mut i: usize| {
        while i > 0 && code[i - 1].is_ascii_whitespace() {
            i -= 1;
        }
        i
    };
    let mut found = Vec::new();
    let mut i = 0;
    while i < code.len() {
        if !ident(code[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < code.len() && ident(code[i]) {
            i += 1;
        }
        let name = std::str::from_utf8(&code[start..i]).unwrap();
        if !BANNED.contains(&name) {
            continue;
        }
        let p = before(start);
        let next = code[i..].iter().find(|c| !c.is_ascii_whitespace());
        let method = p > 0 && code[p - 1] == b'.' && (p < 2 || code[p - 2] != b'.') && matches!(next, Some(b'(' | b':'));
        let path = p > 1 && &code[p - 2..p] == b"::" && {
            let mut q = before(p - 2);
            if q > 0 && code[q - 1] == b'>' {
                q = before(q - 1); // <f64>::name
            }
            code[..q].ends_with(b"f64") || code[..q].ends_with(b"f32")
        };
        if method || path {
            found.push((1 + code[..start].iter().filter(|&&c| c == b'\n').count(), name.to_string()));
        }
    }
    found
}

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let p = e.unwrap().path();
        if p.is_dir() {
            sources(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn no_platform_math_outside_libm() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut bad = Vec::new();
    for name in CRATES {
        let mut files = Vec::new();
        sources(&crates.join(name).join("src"), &mut files);
        assert!(!files.is_empty(), "{name}: no sources");
        files.sort();
        for f in files {
            let shown = f.strip_prefix(&crates).unwrap().display().to_string();
            let src = std::fs::read_to_string(&f).unwrap();
            bad.extend(calls(&src).into_iter().map(|(line, call)| format!("{shown}:{line}: {call}")));
        }
    }
    assert!(bad.is_empty(), "{} platform math calls, use the libm crate:\n{}", bad.len(), bad.join("\n"));
}

#[test]
fn the_scanner_sees_calls_and_only_calls() {
    let src = r##"
        // x.exp() in a comment, /* y.ln() */
        /* nested /* z.sin() */ a.cos() */
        fn f<'a>(x: f64, s: &'a str) -> f64 {
            let _ = ("x.ln()", '"', '\'', r#"x.exp() " y"#, b"x.tan()");
            let a = x.exp() + x
                .powf(2.0);
            let b = [x].map(f64::ln)[0] + <f64>::log10(x) + std::f64::atan2(x, x);
            let c = libm::exp(x) + libm::pow(x, 2.0) + x.powi(2) + x.sqrt() + self.log + Op::exp(x);
            for _ in 0..log(3) {}
            a + b + c
        }
        #[cfg(test)]
        mod tests {
            fn g(x: f64) -> f64 { x.exp() }
        }
        #[cfg(test)]
        use std::f64::consts;
        fn h(x: f64) -> f64 { x.cbrt() }
    "##;
    let got: Vec<String> = calls(src).into_iter().map(|(l, n)| format!("{l}:{n}")).collect();
    assert_eq!(got, ["6:exp", "7:powf", "8:ln", "8:log10", "8:atan2", "19:cbrt"]);
}
