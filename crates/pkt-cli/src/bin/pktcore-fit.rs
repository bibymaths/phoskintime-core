//! `pktcore-fit <mode> <problem.json> [options]`: the problem commands of `pktcore` ([`pkt_cli::fit_cmd`]).

fn main() {
    pkt_cli::fit_cmd::main(std::env::args().collect())
}
