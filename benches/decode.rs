//! Decode benchmarks.
//!
//! Placeholder harness. Real groups (`variable_update`, `check_update`,
//! `schedule`, `kernels`) land with the algorithms they measure, per
//! `.plans/05-conventions.md`. Every case warms its scratch first so the
//! numbers describe the allocation-free steady state.

use criterion::{Criterion, criterion_group, criterion_main};

fn placeholder(c: &mut Criterion) {
    c.bench_function("noop", |b| b.iter(|| 1_u32 + 1));
}

criterion_group!(benches, placeholder);
criterion_main!(benches);
