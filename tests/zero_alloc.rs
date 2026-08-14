use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use bp_engine::{GraphBuildScratch, MessageGraph};
use sgraph::{Constant, Uniform};

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn alloc_count() -> usize {
    ALLOCATIONS.with(Cell::get)
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[test]
fn graph_build_allocates_only_final_arrays_after_warm_up() {
    let generator = Uniform::new(
        64,
        Constant::new(6).unwrap(),
        0x4250_4752_4150_4802,
    )
    .unwrap();
    let mut scratch = GraphBuildScratch::new(6);

    // Warm generator-owned and row scratch without retaining a graph.
    drop(
        MessageGraph::from_generator_with_scratch(
            &generator,
            64,
            96,
            &mut scratch,
        )
        .unwrap(),
    );

    let start = alloc_count();
    let graph = MessageGraph::from_generator_with_scratch(
        &generator,
        64,
        96,
        &mut scratch,
    )
    .unwrap();
    black_box(&graph);
    let allocations = alloc_count() - start;

    assert_eq!(allocations, 4, "the two CSRs require exactly four arrays");
}
