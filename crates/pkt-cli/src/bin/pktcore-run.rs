//! `pktcore-run [job.json]`: simulation jobs, as `pktcore run` ([`pkt_cli::run_cmd`]).

fn main() {
    pkt_cli::run_cmd::main(std::env::args().collect())
}
