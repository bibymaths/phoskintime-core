//! Structure of a model from its formulas: which states each state's rate reads (through the assignments), the
//! strongly connected components of that graph (the blocks) and their topological order.

/// Strongly connected components of a directed graph (`adj[i]`: the nodes `i` depends on), in an order where
/// every component comes after the components it depends on. One iterative, stack-based depth-first pass.
pub fn sccs(adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = adj.len();
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut on = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut next = 0usize;
    for root in 0..n {
        if index[root] != usize::MAX {
            continue;
        }
        // (node, next child position)
        let mut call: Vec<(usize, usize)> = vec![(root, 0)];
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root);
        on[root] = true;
        while let Some(&mut (v, ref mut pos)) = call.last_mut() {
            if *pos < adj[v].len() {
                let w = adj[v][*pos];
                *pos += 1;
                if index[w] == usize::MAX {
                    index[w] = next;
                    low[w] = next;
                    next += 1;
                    stack.push(w);
                    on[w] = true;
                    call.push((w, 0));
                } else if on[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                call.pop();
                if let Some(&(u, _)) = call.last() {
                    low[u] = low[u].min(low[v]);
                }
                if low[v] == index[v] {
                    let mut comp = Vec::new();
                    loop {
                        let w = stack.pop().unwrap();
                        on[w] = false;
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    comp.sort_unstable();
                    out.push(comp);
                }
            }
        }
    }
    // the pass emits a component only after every component it reaches (depends on): already dependency-first
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cascade_and_cycle() {
        // 0 <- 1 <-> 2 <- 3 ; 4 alone
        let adj = vec![vec![], vec![0, 2], vec![1], vec![2], vec![]];
        let c = sccs(&adj);
        let pos = |x: usize| c.iter().position(|comp| comp.contains(&x)).unwrap();
        assert_eq!(c.len(), 4);
        assert!(pos(0) < pos(1));
        assert_eq!(pos(1), pos(2));
        assert!(pos(2) < pos(3));
    }
}
