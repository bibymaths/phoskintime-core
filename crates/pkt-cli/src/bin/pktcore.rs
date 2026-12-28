//! `pktcore <command> ...`: `run <job.json>` (as `pktcore-run`), `bif ...` (bifurcation analysis, `bif_cmd`), or `eval | fit | jaccheck | ...` (as `pktcore-fit`).

fn main() {
    let mut args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("run") => {
            args.remove(1);
            args[0] = "pktcore-run".into();
            pkt_cli::run_cmd::main(args)
        }
        Some("bif") => {
            args.remove(1);
            args[0] = "pktcore-bif".into();
            pkt_cli::bif_cmd::main(args)
        }
        Some("-h" | "--help") | None => {
            eprintln!("usage: pktcore run [job.json] | pktcore bif continue|hybrid <model> <request.json> [-o out.json] | pktcore <eval|fit|jaccheck|...> <problem.json> [options]");
            std::process::exit(2)
        }
        Some(_) => {
            args[0] = "pktcore-fit".into();
            pkt_cli::fit_cmd::main(args)
        }
    }
}
