//! A table as CSV: one column per data set (the labels in the first row), one row per point.

use super::Table;

fn quoted(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// The CSV text of `t`; numbers in Rust's shortest form that reads back to the same bits, `NaN`, `inf`, `-inf`.
pub fn to_csv(t: &Table) -> String {
    let mut out = t.columns.iter().map(|c| quoted(&c.label)).collect::<Vec<_>>().join(",");
    out.push('\n');
    let rows = t.columns.iter().map(|c| c.values.len()).max().unwrap_or(0);
    for i in 0..rows {
        let row: Vec<String> = t.columns.iter().map(|c| c.values.get(i).map_or_else(String::new, |v| format!("{v:?}"))).collect();
        out.push_str(&row.join(","));
        out.push('\n');
    }
    out
}
