//! Hard-decision constraint checks.

use super::CheckNode;
use crate::{Llr, MessageGraph};

pub(crate) fn count_satisfied<L: Llr, C: CheckNode<L>>(
    graph: &MessageGraph,
    check: &C,
    hard: &[u8],
) -> u32 {
    let mut satisfied = 0u32;
    for check_index in 0..graph.check_count() {
        let variables = graph
            .check_neighbors(check_index)
            .expect("validated check index");
        let mut bits = variables.iter().map(|&variable| {
            hard[usize::try_from(variable).expect("validated variable count")] != 0
        });
        if check.satisfied(&mut bits) {
            satisfied += 1;
        }
    }
    satisfied
}
