use pktcore::Compiled;
fn main() {
    for path in std::env::args().skip(1) {
        let c = Compiled::from_json(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let mut s: Vec<_> = c.tape_sizes().into_iter().collect();
        s.sort();
        println!("{path}\n  {s:?}");
        let mut jac: Vec<(usize, usize, usize, bool, bool)> = c.blocks.iter().map(|b| (b.states.len(), b.jac_len(), b.val_len(), b.linear, b.jac_const)).collect();
        jac.sort_by(|a, b| b.1.cmp(&a.1));
        println!("  largest blocks (n, jac+val tape, val tape, linear, jac_const): {:?}", &jac[..jac.len().min(5)]);
    }
}
