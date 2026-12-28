//! `pktcore bif continue|hybrid <model.json|model.xml> <request.json> [-o out.json]`: bifurcation analysis with
//! pkt-bif (request keys and the `pkt-bif/1` result: `pkt_bif::api`). The model is core JSON or SBML (by its first
//! character); the result goes to `-o` or stdout.

fn usage() -> ! {
    eprintln!("usage: pktcore bif continue|hybrid <model.json|model.xml> <request.json> [-o out.json]");
    std::process::exit(2)
}

pub fn main(args: Vec<String>) {
    // args: [pktcore-bif, cmd, model, request, (-o out)]
    if args.len() < 4 {
        usage();
    }
    let read = |p: &str| std::fs::read_to_string(p).unwrap_or_else(|e| {
        eprintln!("cannot read {p}: {e}");
        std::process::exit(2)
    });
    let (model, request) = (read(&args[2]), read(&args[3]));
    let out = match args[1].as_str() {
        "continue" => pkt_bif::api::continue_json(&model, &request),
        "hybrid" => pkt_bif::api::hybrid_json(&model, &request),
        _ => usage(),
    };
    let text = match out {
        Ok(t) => t,
        Err(e) => {
            eprintln!("pktcore bif: {e}");
            std::process::exit(1)
        }
    };
    match args.iter().position(|a| a == "-o").and_then(|i| args.get(i + 1)) {
        Some(path) => std::fs::write(path, text + "\n").unwrap_or_else(|e| {
            eprintln!("cannot write {path}: {e}");
            std::process::exit(2)
        }),
        None => println!("{text}"),
    }
}
