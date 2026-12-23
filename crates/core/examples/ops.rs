use pktcore::Compiled;
fn main() {
    for path in std::env::args().skip(1) {
        let c = Compiled::from_json(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let h = c.op_histogram();
        println!("{}: (op, in time tape, in block tapes) {:?}", path.split('/').rev().nth(2).unwrap(), h);
    }
}
