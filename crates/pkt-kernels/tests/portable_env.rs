//! `PKTCORE_PORTABLE` (the scalar native build of G5): read once, at the first query; set to 1 the portable kernels
//! run (`has_avx2` false, the portable kernel's name) and `force_portable` still overrides it. In its own test
//! binary, and each case in a child process of it: the switch is process-wide and read only once.
use pkt_kernels::lanes;
use std::process::Command;

/// The child: report the switch as this process sees it (run only by `env_switch`, through the environment).
#[test]
fn probe() {
    if std::env::var_os("PKTCORE_PORTABLE_PROBE").is_none() {
        return;
    }
    let first = (lanes::portable_forced(), lanes::has_avx2(), lanes::isa_name(4));
    lanes::force_portable(false);
    let off = lanes::portable_forced();
    lanes::force_portable(true);
    let on = (lanes::portable_forced(), lanes::has_avx2(), lanes::isa_name(4));
    println!("PROBE forced={} avx2={} isa={} | off={} | on: forced={} avx2={} isa={}", first.0, first.1, first.2, off, on.0, on.1, on.2);
}

fn child(value: Option<&str>) -> String {
    let mut c = Command::new(std::env::current_exe().unwrap());
    c.args(["--exact", "probe", "--nocapture", "--test-threads", "1"]).env("PKTCORE_PORTABLE_PROBE", "1");
    match value {
        Some(v) => c.env("PKTCORE_PORTABLE", v),
        None => c.env_remove("PKTCORE_PORTABLE"),
    };
    let out = c.output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    // the harness may print "test probe ... " on the same line
    let line = text.lines().find_map(|l| l.find("PROBE ").map(|i| &l[i..])).unwrap_or_else(|| panic!("no probe line in {text}"));
    line.to_string()
}

#[test]
fn env_switch() {
    // the CPU's own answer, without the variable
    let free = child(None);
    let avx2 = free.contains("avx2=true");
    assert!(free.starts_with("PROBE forced=false "), "{free}");
    for v in ["0", "", "off", "no"] {
        assert_eq!(child(Some(v)), free, "PKTCORE_PORTABLE={v:?}");
    }
    for v in ["1", "on", "true", " YES "] {
        let line = child(Some(v));
        // forced: no AVX2 kernels, the portable kernel's name at 4 lanes; force_portable(false) gives the CPU's
        // kernels back, force_portable(true) forces again
        assert!(line.starts_with("PROBE forced=true avx2=false isa=portable | off=false |"), "PKTCORE_PORTABLE={v:?}: {line}");
        assert!(line.ends_with("on: forced=true avx2=false isa=portable"), "{line}");
    }
    eprintln!("without PKTCORE_PORTABLE: {free} (AVX2 {avx2})");
}
