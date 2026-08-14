use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use bp_engine::{
    Decoder, GraphBuildScratch, MessageGraph, NonBinaryAlgorithm, NonBinaryDecoder, QaryMessage,
    Schedule, SingleParity, WeightedMessageGraph,
};
use fgf::{Gf8, gf8};
use sgraph::{
    CheckId, Constant, ExplicitMatrix, GraphError, NeighborBuf, NeighborGen, Uniform, VarId,
    Weighted,
};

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
#[derive(Debug)]
struct WeightedRepetition;

impl NeighborGen for WeightedRepetition {
    type Weight = Weighted<Gf8>;

    fn neighbors(
        &self,
        check: CheckId,
        out: &mut NeighborBuf<Self::Weight>,
    ) -> Result<(), GraphError> {
        out.clear();
        let one = Weighted::new(gf8::Elem::ONE).unwrap();
        match check.get() {
            0 => {
                out.push(VarId::new(0), one);
                out.push(VarId::new(1), one);
            }
            1 => {
                out.push(VarId::new(1), one);
                out.push(VarId::new(2), one);
            }
            value => {
                return Err(GraphError::CheckOutOfRange {
                    check: value,
                    rows: 2,
                });
            }
        }
        Ok(())
    }

    fn max_degree(&self) -> u32 {
        2
    }
}

fn qary_channel(best: u8, second: u8) -> QaryMessage<Gf8> {
    let mut values = vec![-10.0f32; 256];
    values[usize::from(best)] = 0.0;
    values[usize::from(second)] = -1.0;
    QaryMessage::from_log_likelihoods(&values).unwrap()
}

#[test]
fn graph_build_allocates_only_final_arrays_after_warm_up() {
    let generator = Uniform::new(64, Constant::new(6).unwrap(), 0x4250_4752_4150_4802).unwrap();
    let mut scratch = GraphBuildScratch::new(6);

    // Warm generator-owned and row scratch without retaining a graph.
    drop(MessageGraph::from_generator_with_scratch(&generator, 64, 96, &mut scratch).unwrap());

    let start = alloc_count();
    let graph =
        MessageGraph::from_generator_with_scratch(&generator, 64, 96, &mut scratch).unwrap();
    black_box(&graph);
    let allocations = alloc_count() - start;

    assert_eq!(allocations, 4, "the two CSRs require exactly four arrays");
}

#[test]
fn every_schedule_allocates_nothing_after_construction() {
    let matrix = ExplicitMatrix::new(vec![0, 3, 6, 9], vec![0, 1, 2, 2, 3, 4, 0, 4, 5], 6).unwrap();
    let graph = MessageGraph::from_explicit(&matrix).unwrap();
    let channel = [1.5, -0.2, 0.7, 2.1, -0.8, 1.2];
    for schedule in [
        Schedule::Flooding,
        Schedule::Layered,
        Schedule::Shuffled,
        Schedule::LayeredWindow { span: 2 },
    ] {
        let mut decoder = Decoder::new(
            graph.clone(),
            SingleParity::offset_min_sum(0.25),
            schedule,
            12,
        )
        .unwrap();
        decoder.decode(&channel).unwrap();

        let start = alloc_count();
        black_box(decoder.decode(black_box(&channel)).unwrap());
        assert_eq!(
            alloc_count() - start,
            0,
            "steady-state {schedule:?} decode allocated",
        );
    }
}

#[test]
fn nonbinary_schedules_allocate_nothing_after_construction() {
    let graph = WeightedMessageGraph::from_generator(&WeightedRepetition, 3, 2).unwrap();
    let channels = [
        qary_channel(0x53, 1),
        qary_channel(0x27, 0x53),
        qary_channel(0x53, 2),
    ];
    for algorithm in [
        NonBinaryAlgorithm::SumProduct,
        NonBinaryAlgorithm::ExtendedMinSum { retained: 32 },
    ] {
        for schedule in [
            Schedule::Flooding,
            Schedule::Layered,
            Schedule::Shuffled,
            Schedule::LayeredWindow { span: 1 },
        ] {
            let mut decoder = NonBinaryDecoder::new(graph.clone(), algorithm, schedule, 6).unwrap();
            decoder.decode(&channels).unwrap();

            let start = alloc_count();
            black_box(decoder.decode(black_box(&channels)).unwrap());
            assert_eq!(
                alloc_count() - start,
                0,
                "steady-state {algorithm:?} {schedule:?} decode allocated",
            );
        }
    }
}
