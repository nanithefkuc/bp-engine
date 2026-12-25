use bp_engine::binary::{
    Decoder, OMS_BETA_F32, OMS_BETA_I8, OMS_BETA_I16, SingleParity, decode_batch_into,
};
#[cfg(feature = "continuous")]
use bp_engine::continuous::{
    Decoder as ContinuousDecoder, LinearPeriodicCheck, decode_batch_into as continuous_batch_into,
};
use bp_engine::nonbinary::{Algorithm, CheckPlan, CheckScratch, Decoder as NonBinaryDecoder};
use bp_engine::{DecodeReport, Schedule};
use fgf::binary::Polynomial;
use fgf::{Elem, FieldElem, FiniteField};
use fgraph::generate::{ExplicitMatrix, NeighborBuf, NeighborGen};
use fgraph::topology::{TannerGraph, WeightedTannerGraph};
use fgraph::weight::Weighted;
use fgraph::{CheckId, GraphError, VarId};
use softmetric::llr::Llr;
use softmetric::qary::QarySlab;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

type Gf256 = FiniteField<2, 8, Polynomial<0x11B>>;

struct CountingAllocator;

thread_local! {
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn alloc_count() -> usize {
    THREAD_ALLOCS.with(Cell::get)
}

struct WeightedRepetition;

impl NeighborGen for WeightedRepetition {
    type Weight = Weighted<Gf256>;

    fn neighbors(
        &self,
        check: CheckId,
        out: &mut NeighborBuf<Self::Weight>,
    ) -> Result<(), GraphError> {
        out.clear();
        match check.get() {
            0 => {
                out.push(
                    VarId::new(0),
                    Weighted::new(Elem::<Gf256>::from_index(3).unwrap()).unwrap(),
                );
                out.push(
                    VarId::new(1),
                    Weighted::new(Elem::<Gf256>::from_index(5).unwrap()).unwrap(),
                );
            }
            1 => {
                out.push(VarId::new(1), Weighted::new(Elem::<Gf256>::ONE).unwrap());
                out.push(
                    VarId::new(2),
                    Weighted::new(Elem::<Gf256>::from_index(3).unwrap()).unwrap(),
                );
            }
            other => {
                return Err(GraphError::CheckOutOfRange {
                    check: other,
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

fn binary_test_for_type<L: Llr>(channel: &[L], beta: f32) {
    let matrix = ExplicitMatrix::new(vec![0, 3, 6, 9], vec![0, 1, 2, 2, 3, 4, 0, 4, 5], 6).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    for check in [
        SingleParity::offset_min_sum(beta),
        SingleParity::sum_product(),
    ] {
        for schedule in [
            Schedule::Flooding,
            Schedule::Layered,
            Schedule::Shuffled,
            Schedule::LayeredWindow { span: 2 },
        ] {
            let mut decoder = Decoder::new(&graph, check, schedule, 10).unwrap();
            decoder.set_early_termination(false);
            let mut ws = decoder.workspace::<L>().unwrap();
            let mut out = [0u8; 6];
            decoder.decode_into(channel, &mut ws, &mut out).unwrap();

            let start = alloc_count();
            black_box(
                decoder
                    .decode_into(black_box(channel), &mut ws, &mut out)
                    .unwrap(),
            );
            assert_eq!(
                alloc_count() - start,
                0,
                "binary {check:?} {schedule:?} allocated"
            );
        }
    }
}

#[test]
fn binary_schedules_and_batch_allocate_nothing_on_calling_thread() {
    binary_test_for_type::<f32>(&[1.5, -0.2, 0.7, 2.1, -0.8, 1.2], OMS_BETA_F32);
    binary_test_for_type::<i16>(&[300, -50, 180, 400, -210, 290], OMS_BETA_I16);
    binary_test_for_type::<i8>(&[12, -3, 7, 16, -6, 10], OMS_BETA_I8);

    // Serial flat batch decoding also performs zero steady-state allocations.
    let matrix = ExplicitMatrix::new(vec![0, 3, 6, 9], vec![0, 1, 2, 2, 3, 4, 0, 4, 5], 6).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    let dec = Decoder::new(
        &graph,
        SingleParity::offset_min_sum(OMS_BETA_I8),
        Schedule::Layered,
        8,
    )
    .unwrap();
    let channels = [12i8, -3, 7, 16, -6, 10, 9, 4, -8, 11, -3, 5];
    let mut workspaces = [
        dec.workspace::<i8>().unwrap(),
        dec.workspace::<i8>().unwrap(),
    ];
    let mut out = [0u8; 12];
    let mut reports = [DecodeReport {
        iterations: 0,
        satisfied_checks: 0,
        converged: false,
    }; 2];
    decode_batch_into(&dec, &channels, &mut workspaces, &mut out, &mut reports).unwrap();

    let start = alloc_count();
    decode_batch_into(
        &dec,
        black_box(&channels),
        &mut workspaces,
        &mut out,
        &mut reports,
    )
    .unwrap();
    assert_eq!(alloc_count() - start, 0, "serial batch decode allocated");
}

#[test]
fn nonbinary_schedules_and_check_plan_allocate_nothing_after_construction() {
    let graph = WeightedTannerGraph::<Gf256>::from_generator(&WeightedRepetition, 3, 2).unwrap();
    let mut ch = QarySlab::<Gf256>::uniform(3).unwrap();
    {
        let mut vm = ch.as_view_mut();
        let mut logs = vec![-3.0f32; 256];
        logs[0] = 0.0;
        for row in 0..3 {
            vm.set_row_log_likelihoods(row, &logs).unwrap();
        }
    }
    let mut out = [Elem::<Gf256>::ZERO; 3];

    for algorithm in [
        Algorithm::SumProduct,
        Algorithm::ExtendedMinSum { retained: 16 },
    ] {
        for schedule in [
            Schedule::Flooding,
            Schedule::Layered,
            Schedule::Shuffled,
            Schedule::LayeredWindow { span: 1 },
        ] {
            let mut decoder = NonBinaryDecoder::new(&graph, algorithm, schedule, 6).unwrap();
            decoder.set_early_termination(false);
            let mut ws = decoder.workspace().unwrap();
            decoder
                .decode_into(ch.as_view(), &mut ws, &mut out)
                .unwrap();

            let start = alloc_count();
            black_box(
                decoder
                    .decode_into(black_box(ch.as_view()), &mut ws, &mut out)
                    .unwrap(),
            );
            assert_eq!(
                alloc_count() - start,
                0,
                "nonbinary {algorithm:?} {schedule:?} allocated"
            );
        }

        // Prepared CheckPlan::update_into also allocates zero heap bytes.
        let coeffs = [Elem::<Gf256>::ONE, Elem::<Gf256>::from_index(7).unwrap()];
        let plan = CheckPlan::new(&coeffs, algorithm).unwrap();
        let mut scratch = CheckScratch::for_algorithm::<Gf256>(algorithm, 2).unwrap();
        let in_slab = QarySlab::<Gf256>::uniform(2).unwrap();
        let mut out_slab = QarySlab::<Gf256>::uniform(2).unwrap();
        plan.update_into(in_slab.as_view(), out_slab.as_view_mut(), &mut scratch)
            .unwrap();

        let start = alloc_count();
        plan.update_into(in_slab.as_view(), out_slab.as_view_mut(), &mut scratch)
            .unwrap();
        assert_eq!(
            alloc_count() - start,
            0,
            "CheckPlan {algorithm:?} allocated"
        );
    }
}

#[cfg(feature = "continuous")]
#[test]
fn continuous_schedules_and_batch_allocate_nothing_on_calling_thread() {
    let matrix = ExplicitMatrix::new(vec![0, 3, 6, 9], vec![0, 1, 2, 2, 3, 4, 0, 4, 5], 6).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    let weights: Box<[f64]> =
        vec![1.0, -0.5, 0.4, 0.5, 1.0, -0.4, -0.4, 0.5, 1.0].into_boxed_slice();
    let check = LinearPeriodicCheck::new(&graph, weights).unwrap();
    let obs = [0.1, -0.9, 1.05, 0.05, -0.95, 0.88];
    let mut out = [0.0_f64; 6];

    for schedule in [
        Schedule::Flooding,
        Schedule::Layered,
        Schedule::Shuffled,
        Schedule::LayeredWindow { span: 2 },
    ] {
        let mut decoder = ContinuousDecoder::new(&graph, check.clone(), schedule, 6).unwrap();
        decoder.set_early_termination(false);
        let mut ws = decoder.workspace().unwrap();
        decoder.decode_into(&obs, 0.04, &mut ws, &mut out).unwrap();

        let start = alloc_count();
        black_box(
            decoder
                .decode_into(black_box(&obs), 0.04, &mut ws, &mut out)
                .unwrap(),
        );
        assert_eq!(
            alloc_count() - start,
            0,
            "continuous {schedule:?} allocated"
        );
    }

    let dec = ContinuousDecoder::new(&graph, check, Schedule::Layered, 6).unwrap();
    let batch_obs = [
        0.1, -0.9, 1.05, 0.05, -0.95, 0.88, -0.1, 0.9, -1.05, -0.05, 0.95, -0.88,
    ];
    let vars = [0.04_f64, 0.04_f64];
    let mut wss = [dec.workspace().unwrap(), dec.workspace().unwrap()];
    let mut batch_out = [0.0_f64; 12];
    let mut reports = [DecodeReport {
        iterations: 0,
        satisfied_checks: 0,
        converged: false,
    }; 2];
    continuous_batch_into(
        &dec,
        &batch_obs,
        &vars,
        &mut wss,
        &mut batch_out,
        &mut reports,
    )
    .unwrap();

    let start = alloc_count();
    continuous_batch_into(
        &dec,
        black_box(&batch_obs),
        &vars,
        &mut wss,
        &mut batch_out,
        &mut reports,
    )
    .unwrap();
    assert_eq!(
        alloc_count() - start,
        0,
        "continuous batch decode allocated"
    );
}

#[test]
fn set_schedule_shuffled_reuse_allocates_nothing() {
    // Binary
    let matrix = ExplicitMatrix::new(vec![0, 3, 6, 9], vec![0, 1, 2, 2, 3, 4, 0, 4, 5], 6).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    let mut bdec = Decoder::new(
        &graph,
        SingleParity::offset_min_sum(OMS_BETA_I8),
        Schedule::Flooding,
        6,
    )
    .unwrap();
    bdec.set_early_termination(false);
    let mut bws = bdec.workspace::<i8>().unwrap();
    let mut bout = [0u8; 6];
    let bch = [12i8, -3, 7, 16, -6, 10];
    bdec.set_schedule(Schedule::Shuffled).unwrap();
    bdec.set_schedule(Schedule::Flooding).unwrap();
    let start = alloc_count();
    bdec.set_schedule(Schedule::Shuffled).unwrap();
    black_box(
        bdec.decode_into(black_box(&bch), &mut bws, &mut bout)
            .unwrap(),
    );
    assert_eq!(alloc_count() - start, 0, "binary Shuffled reuse allocated");

    // Non-binary
    let nb_graph = WeightedTannerGraph::<Gf256>::from_generator(&WeightedRepetition, 3, 2).unwrap();
    let mut nb_ch = QarySlab::<Gf256>::uniform(3).unwrap();
    {
        let mut vm = nb_ch.as_view_mut();
        let mut logs = vec![-3.0f32; 256];
        logs[0] = 0.0;
        for row in 0..3 {
            vm.set_row_log_likelihoods(row, &logs).unwrap();
        }
    }
    let mut ndec =
        NonBinaryDecoder::new(&nb_graph, Algorithm::SumProduct, Schedule::Flooding, 4).unwrap();
    ndec.set_early_termination(false);
    let mut nws = ndec.workspace().unwrap();
    let mut nout = [Elem::<Gf256>::ZERO; 3];
    ndec.set_schedule(Schedule::Shuffled).unwrap();
    ndec.set_schedule(Schedule::Flooding).unwrap();
    let start = alloc_count();
    ndec.set_schedule(Schedule::Shuffled).unwrap();
    black_box(
        ndec.decode_into(black_box(nb_ch.as_view()), &mut nws, &mut nout)
            .unwrap(),
    );
    assert_eq!(
        alloc_count() - start,
        0,
        "nonbinary Shuffled reuse allocated"
    );

    // Continuous
    #[cfg(feature = "continuous")]
    {
        let weights: Box<[f64]> =
            vec![1.0, -0.5, 0.4, 0.5, 1.0, -0.4, -0.4, 0.5, 1.0].into_boxed_slice();
        let check = LinearPeriodicCheck::new(&graph, weights).unwrap();
        let mut cdec = ContinuousDecoder::new(&graph, check, Schedule::Flooding, 4).unwrap();
        cdec.set_early_termination(false);
        let mut cws = cdec.workspace().unwrap();
        let obs = [0.1, -0.9, 1.05, 0.05, -0.95, 0.88];
        let mut cout = [0.0_f64; 6];
        cdec.set_schedule(Schedule::Shuffled).unwrap();
        cdec.set_schedule(Schedule::Flooding).unwrap();
        let start = alloc_count();
        cdec.set_schedule(Schedule::Shuffled).unwrap();
        black_box(
            cdec.decode_into(black_box(&obs), 0.04, &mut cws, &mut cout)
                .unwrap(),
        );
        assert_eq!(
            alloc_count() - start,
            0,
            "continuous Shuffled reuse allocated"
        );
    }
}
