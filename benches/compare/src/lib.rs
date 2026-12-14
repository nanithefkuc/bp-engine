//! Standalone permissive-competitor comparison harness for `bp-engine`.

use core::ffi::c_void;
use core::num::NonZeroU32;
use std::marker::PhantomData;

use bp_engine::binary::{Decoder, SingleParity};
use bp_engine::nonbinary::{Algorithm, Decoder as NonBinaryDecoder};
use bp_engine::{DecodeReport, Schedule};
use fgf::binary::{BinaryField, Polynomial, RS};
use fgf::{Elem, FieldElem, FiniteField, HasGenerator};
use fgraph::generate::{ExplicitMatrix, NeighborBuf, NeighborGen};
use fgraph::topology::{TannerGraph, WeightedTannerGraph};
use fgraph::weight::Weighted;
use fgraph::{CheckId, GraphError, VarId};
use ldpc_toolbox::decoder::arithmetic::Tanhf32;
use ldpc_toolbox::decoder::{flooding, horizontal_layered};
use ldpc_toolbox::sparse::SparseMatrix;
use softmetric::qary::QarySlab;
use softmetric::quantize::UniformQuantizer;
use syndrome::qc_ldpc::QcLdpcDecoder;
use syndrome::quantize::{QuantParams, quantize_llr_i16};

pub const BP_ENGINE_VERSION: &str = env!("BP_ENGINE_VERSION");
pub const AFF3CT_REVISION: &str = env!("AFF3CT_REVISION");

pub type Gf256Rs = FiniteField<2, 8, Polynomial<RS>>;

pub const WIFI_Z: usize = 27;
pub const WIFI_VARS: usize = 24 * WIFI_Z;
pub const WIFI_CHECKS: usize = 12 * WIFI_Z;
pub const WIFI_MAX_ITE: usize = 15;
pub const WIFI_OMS_BETA: f32 = 0.25;
pub const WIFI_I8_SCALE: f32 = 4.0;

const WIFI_RATE_HALF_BASE: [[i16; 24]; 12] = [
    [
        0, -1, -1, -1, 0, 0, -1, -1, 0, -1, -1, 0, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        22, 0, -1, -1, 17, -1, 0, 0, 12, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        6, -1, 0, -1, 10, -1, -1, -1, 24, -1, 0, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        2, -1, -1, 0, 20, -1, -1, -1, 25, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        23, -1, -1, -1, 3, -1, -1, -1, 0, -1, 9, 11, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1,
    ],
    [
        24, -1, 23, 1, 17, -1, 3, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1,
    ],
    [
        25, -1, -1, -1, 8, -1, -1, -1, 7, 18, -1, -1, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1,
    ],
    [
        13, 24, -1, -1, 0, -1, 8, -1, 6, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1,
    ],
    [
        7, 20, -1, 16, 22, 10, -1, -1, 23, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1,
    ],
    [
        11, -1, -1, -1, 19, -1, -1, -1, 13, -1, -1, 3, 17, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1,
    ],
    [
        25, -1, 8, -1, 23, 18, -1, 14, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0,
    ],
    [
        3, -1, -1, -1, 16, -1, -1, 2, 25, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,
    ],
];

const LAB_STICC_ROWS: [[(u64, u8); 4]; 8] = [
    [(3, 0), (6, 8), (9, 172), (15, 183)],
    [(3, 8), (4, 0), (8, 172), (14, 183)],
    [(1, 8), (5, 172), (6, 0), (13, 183)],
    [(0, 8), (7, 172), (10, 183), (15, 0)],
    [(2, 183), (8, 0), (10, 8), (13, 172)],
    [(0, 0), (5, 8), (11, 183), (14, 172)],
    [(1, 0), (4, 172), (7, 8), (12, 183)],
    [(2, 0), (9, 183), (11, 8), (12, 172)],
];

struct LabSticcK64<F>(PhantomData<fn() -> F>);

impl<F: BinaryField + HasGenerator> NeighborGen for LabSticcK64<F> {
    type Weight = Weighted<F>;

    fn neighbors(
        &self,
        check: CheckId,
        out: &mut NeighborBuf<Self::Weight>,
    ) -> Result<(), GraphError> {
        out.clear();
        let row = LAB_STICC_ROWS
            .get(usize::try_from(check.get()).unwrap_or(usize::MAX))
            .ok_or(GraphError::CheckOutOfRange {
                check: check.get(),
                rows: LAB_STICC_ROWS.len() as u64,
            })?;
        for &(variable, exponent) in row {
            let coefficient = Elem::<F>::GENERATOR.pow(u128::from(exponent));
            out.push(VarId::new(variable), Weighted::new(coefficient).unwrap());
        }
        Ok(())
    }

    fn max_degree(&self) -> u32 {
        4
    }
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn uniform(&mut self) -> f32 {
        let value = (self.next() >> 40) as u32;
        (value as f32 + 0.5) / 16_777_216.0
    }

    fn gaussian(&mut self) -> f32 {
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        let angle = 2.0 * core::f32::consts::PI * self.uniform();
        radius * angle.cos()
    }
}

unsafe extern "C" {
    fn bp_aff3ct_ctx_new(
        n_vars: usize,
        n_checks: usize,
        n_edges: usize,
        chk_offsets: *const u32,
        chk_vars: *const u32,
        var_offsets: *const u32,
        var_edges: *const u32,
        max_deg: u32,
    ) -> *mut c_void;
    fn bp_aff3ct_ctx_free(ctx: *mut c_void);
    fn bp_aff3ct_layered_oms_i8(
        ctx: *mut c_void,
        ch_llr: *const i8,
        max_ite: u32,
        offset: i8,
        early_exit: bool,
        out_hard: *mut u8,
    ) -> u32;
    fn bp_aff3ct_layered_oms_f32(
        ctx: *mut c_void,
        ch_llr: *const f32,
        max_ite: u32,
        offset: f32,
        early_exit: bool,
        out_hard: *mut u8,
    ) -> u32;
    fn bp_aff3ct_layered_spa_f32(
        ctx: *mut c_void,
        ch_llr: *const f32,
        max_ite: u32,
        early_exit: bool,
        out_hard: *mut u8,
    ) -> u32;
    fn bp_aff3ct_flooding_spa_f32(
        ctx: *mut c_void,
        ch_llr: *const f32,
        max_ite: u32,
        early_exit: bool,
        out_hard: *mut u8,
    ) -> u32;
}

pub struct Aff3ctBridge {
    ptr: *mut c_void,
}

impl Aff3ctBridge {
    pub fn new(graph: &TannerGraph) -> Self {
        let checks = graph.check_count() as usize;
        let vars = graph.variable_count() as usize;
        let edges = graph.edge_count() as usize;
        let mut chk_offsets = Vec::with_capacity(checks + 1);
        let mut chk_vars = Vec::with_capacity(edges);
        chk_offsets.push(0);
        for c in 0..graph.check_count() {
            chk_vars.extend_from_slice(graph.check_neighbors(c).unwrap());
            chk_offsets.push(chk_vars.len() as u32);
        }
        let mut var_offsets = Vec::with_capacity(vars + 1);
        let mut var_edges = Vec::with_capacity(edges);
        var_offsets.push(0);
        for v in 0..graph.variable_count() {
            for &eid in graph.variable_edges(v).unwrap() {
                var_edges.push(eid.get());
            }
            var_offsets.push(var_edges.len() as u32);
        }
        let ptr = unsafe {
            bp_aff3ct_ctx_new(
                vars,
                checks,
                edges,
                chk_offsets.as_ptr(),
                chk_vars.as_ptr(),
                var_offsets.as_ptr(),
                var_edges.as_ptr(),
                graph.max_check_degree(),
            )
        };
        assert!(!ptr.is_null());
        Self { ptr }
    }

    #[inline]
    pub fn layered_oms_i8(
        &mut self,
        channel: &[i8],
        max_ite: u32,
        offset: i8,
        early_exit: bool,
        out_hard: &mut [u8],
    ) -> u32 {
        unsafe {
            bp_aff3ct_layered_oms_i8(
                self.ptr,
                channel.as_ptr(),
                max_ite,
                offset,
                early_exit,
                out_hard.as_mut_ptr(),
            )
        }
    }

    #[inline]
    pub fn layered_oms_f32(
        &mut self,
        channel: &[f32],
        max_ite: u32,
        offset: f32,
        early_exit: bool,
        out_hard: &mut [u8],
    ) -> u32 {
        unsafe {
            bp_aff3ct_layered_oms_f32(
                self.ptr,
                channel.as_ptr(),
                max_ite,
                offset,
                early_exit,
                out_hard.as_mut_ptr(),
            )
        }
    }

    #[inline]
    pub fn layered_spa_f32(
        &mut self,
        channel: &[f32],
        max_ite: u32,
        early_exit: bool,
        out_hard: &mut [u8],
    ) -> u32 {
        unsafe {
            bp_aff3ct_layered_spa_f32(
                self.ptr,
                channel.as_ptr(),
                max_ite,
                early_exit,
                out_hard.as_mut_ptr(),
            )
        }
    }

    #[inline]
    pub fn flooding_spa_f32(
        &mut self,
        channel: &[f32],
        max_ite: u32,
        early_exit: bool,
        out_hard: &mut [u8],
    ) -> u32 {
        unsafe {
            bp_aff3ct_flooding_spa_f32(
                self.ptr,
                channel.as_ptr(),
                max_ite,
                early_exit,
                out_hard.as_mut_ptr(),
            )
        }
    }
}

impl Drop for Aff3ctBridge {
    fn drop(&mut self) {
        unsafe {
            bp_aff3ct_ctx_free(self.ptr);
        }
    }
}

pub fn build_wifi_graph() -> TannerGraph {
    let mut offsets = Vec::with_capacity(WIFI_CHECKS + 1);
    let mut columns = Vec::new();
    offsets.push(0);
    for base_row in WIFI_RATE_HALF_BASE {
        for lift_row in 0..WIFI_Z {
            for (base_col, shift) in base_row.iter().copied().enumerate() {
                if shift >= 0 {
                    columns.push((base_col * WIFI_Z + (lift_row + shift as usize) % WIFI_Z) as u64);
                }
            }
            offsets.push(columns.len());
        }
    }
    let matrix = ExplicitMatrix::new(offsets, columns, WIFI_VARS as u64).unwrap();
    TannerGraph::from_explicit(&matrix).unwrap()
}

pub fn build_wifi_raw_edges() -> Vec<(u8, u8, i16)> {
    let mut entries = Vec::new();
    for (r, row) in WIFI_RATE_HALF_BASE.iter().enumerate() {
        for (c, &shift) in row.iter().enumerate() {
            if shift >= 0 {
                entries.push((r as u8, c as u8, shift));
            }
        }
    }
    entries
}

pub fn build_ldpc_toolbox_matrix() -> SparseMatrix {
    let mut h = SparseMatrix::new(WIFI_CHECKS, WIFI_VARS);
    for (base_row, row) in WIFI_RATE_HALF_BASE.iter().enumerate() {
        for (base_col, &shift) in row.iter().enumerate() {
            if shift >= 0 {
                for lift_row in 0..WIFI_Z {
                    let r = base_row * WIFI_Z + lift_row;
                    let c = base_col * WIFI_Z + (lift_row + shift as usize) % WIFI_Z;
                    h.insert(r, c);
                }
            }
        }
    }
    h
}

pub fn build_labsticc_graph() -> WeightedTannerGraph<Gf256Rs> {
    WeightedTannerGraph::<Gf256Rs>::from_generator(&LabSticcK64(PhantomData), 16, 8).unwrap()
}

pub struct WifiFrameSet {
    pub f32_frames: Vec<Vec<f32>>,
    pub f64_frames: Vec<Vec<f64>>,
    pub bp_i8_frames: Vec<Vec<i8>>,
    pub syn_i16_frames: Vec<Vec<i16>>,
    pub aff_i8_frames: Vec<Vec<i8>>,
}

pub fn make_wifi_frames(count: usize, seed_base: u64, sigma: f32) -> WifiFrameSet {
    let variance = sigma * sigma;
    let q8 = UniformQuantizer::<i8>::new(WIFI_I8_SCALE);
    let mut f32_frames = Vec::with_capacity(count);
    let mut f64_frames = Vec::with_capacity(count);
    let mut bp_i8_frames = Vec::with_capacity(count);
    let mut syn_i16_frames = Vec::with_capacity(count);
    let mut aff_i8_frames = Vec::with_capacity(count);

    for idx in 0..count {
        let mut rng = SplitMix64(seed_base ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut f32_buf = Vec::with_capacity(WIFI_VARS);
        let mut f64_buf = Vec::with_capacity(WIFI_VARS);
        let mut init_errors = 0usize;
        for _ in 0..WIFI_VARS {
            let received = 1.0 + sigma * rng.gaussian();
            let llr = 2.0 * received / variance;
            if llr <= 0.0 {
                init_errors += 1;
            }
            f32_buf.push(llr);
            f64_buf.push(f64::from(llr));
        }
        assert!(init_errors >= 4, "frame {idx} must need real BP iterations");

        let mut bp_i8 = vec![0i8; WIFI_VARS];
        q8.quantize_into(&f32_buf, &mut bp_i8);

        let mut syn_i16 = vec![0i16; WIFI_VARS];
        quantize_llr_i16(&f32_buf, &mut syn_i16, WIFI_I8_SCALE);

        let mut aff_i8 = vec![0i8; WIFI_VARS];
        syndrome::quantize::quantize_llr(&f32_buf, &mut aff_i8, WIFI_I8_SCALE);

        f32_frames.push(f32_buf);
        f64_frames.push(f64_buf);
        bp_i8_frames.push(bp_i8);
        syn_i16_frames.push(syn_i16);
        aff_i8_frames.push(aff_i8);
    }

    WifiFrameSet {
        f32_frames,
        f64_frames,
        bp_i8_frames,
        syn_i16_frames,
        aff_i8_frames,
    }
}

pub fn make_labsticc_frame(sigma: f32) -> QarySlab<Gf256Rs> {
    let mut rng = SplitMix64(0x4E42_4C44_5043_4B11);
    let variance = sigma * sigma;
    let mut slab = QarySlab::<Gf256Rs>::uniform(16).unwrap();
    let mut log_likelihoods = vec![0.0f32; 256];
    let mut view = slab.as_view_mut();
    for var in 0..16 {
        let mut bit_llrs = [0.0f32; 8];
        for llr in &mut bit_llrs {
            let received = 1.0 + sigma * rng.gaussian();
            *llr = 2.0 * received / variance;
        }
        for (sym, slot) in log_likelihoods.iter_mut().enumerate() {
            *slot = bit_llrs
                .iter()
                .enumerate()
                .filter(|&(bit, _)| sym & (1 << bit) != 0)
                .map(|(_, llr)| -*llr)
                .sum();
        }
        view.set_row_log_likelihoods(var, &log_likelihoods).unwrap();
    }
    slab
}

#[derive(Debug)]
pub struct VerificationReport {
    pub frames: usize,
    pub oms_i8_iters: (Vec<u32>, Vec<usize>, Vec<u32>),
    pub oms_f32_iters: (Vec<u32>, Vec<usize>, Vec<u32>),
    pub spa_flood_iters: (Vec<u32>, Vec<usize>, Vec<u32>),
    pub spa_layer_iters: (Vec<u32>, Vec<usize>, Vec<u32>),
    pub labsticc_sp_report: DecodeReport,
    pub labsticc_ems_report: DecodeReport,
}

pub fn verify_all() -> VerificationReport {
    let graph = build_wifi_graph();
    let frames = make_wifi_frames(4, 0x5749_4649_3634_3801, 0.72);
    let expected = vec![0u8; WIFI_VARS];
    let max_ite_u32 = WIFI_MAX_ITE as u32;
    let cadence1 = NonZeroU32::new(1).unwrap();

    // 1. Layered OMS i8
    let mut dec_bp_i8 = Decoder::new(
        &graph,
        SingleParity::offset_min_sum(1.0),
        Schedule::Layered,
        max_ite_u32,
    )
    .unwrap();
    dec_bp_i8.set_early_termination(true);
    dec_bp_i8.set_syndrome_cadence(cadence1);
    let mut ws_bp_i8 = dec_bp_i8.workspace::<i8>().unwrap();

    let raw_edges = build_wifi_raw_edges();
    let dec_syn = QcLdpcDecoder::from_raw_edges(&raw_edges, 12, 24, WIFI_Z, WIFI_OMS_BETA).unwrap();
    let quant = QuantParams {
        scale: WIFI_I8_SCALE,
        ..QuantParams::default()
    };
    let mut syn_app = vec![0i16; WIFI_VARS];
    let mut syn_edge_i8 = vec![0i8; dec_syn.required_edge_buffer()];
    let mut syn_scratch_i8 = vec![0i8; dec_syn.required_layer_buffer()];
    let mut aff_ctx = Aff3ctBridge::new(&graph);

    let mut out_bp = vec![0u8; WIFI_VARS];
    let mut out_syn = vec![0u8; WIFI_VARS];
    let mut out_aff = vec![0u8; WIFI_VARS];

    let mut oms_i8_bp = Vec::new();
    let mut oms_i8_syn = Vec::new();
    let mut oms_i8_aff = Vec::new();
    for f in 0..4 {
        let rep = dec_bp_i8
            .decode_into(&frames.bp_i8_frames[f], &mut ws_bp_i8, &mut out_bp)
            .unwrap();
        assert!(
            rep.converged && out_bp == expected,
            "bp-engine OMS i8 failed frame {f}"
        );
        oms_i8_bp.push(rep.iterations);

        syn_app.copy_from_slice(&frames.syn_i16_frames[f]);
        let it_syn = dec_syn
            .decode_layered_offset_min_sum_i8(
                &mut syn_app,
                &mut syn_edge_i8,
                &mut syn_scratch_i8,
                &mut out_syn,
                WIFI_MAX_ITE,
                quant,
            )
            .unwrap();
        assert_eq!(out_syn, expected, "syndrome OMS i8 mismatch frame {f}");
        oms_i8_syn.push(it_syn);

        let it_aff =
            aff_ctx.layered_oms_i8(&frames.aff_i8_frames[f], max_ite_u32, 1, true, &mut out_aff);
        assert_eq!(out_aff, expected, "aff3ct OMS i8 mismatch frame {f}");
        oms_i8_aff.push(it_aff);
    }

    // 2. Layered OMS f32
    let mut dec_bp_f32 = Decoder::new(
        &graph,
        SingleParity::offset_min_sum(WIFI_OMS_BETA),
        Schedule::Layered,
        max_ite_u32,
    )
    .unwrap();
    dec_bp_f32.set_early_termination(true);
    dec_bp_f32.set_syndrome_cadence(cadence1);
    let mut ws_bp_f32 = dec_bp_f32.workspace::<f32>().unwrap();
    let mut syn_llr = vec![0.0f32; WIFI_VARS];
    let mut syn_edge_f32 = vec![0.0f32; dec_syn.required_edge_buffer()];
    let mut syn_scratch_f32 = vec![0.0f32; dec_syn.required_layer_buffer()];

    let mut oms_f32_bp = Vec::new();
    let mut oms_f32_syn = Vec::new();
    let mut oms_f32_aff = Vec::new();
    for f in 0..4 {
        let rep = dec_bp_f32
            .decode_into(&frames.f32_frames[f], &mut ws_bp_f32, &mut out_bp)
            .unwrap();
        assert!(
            rep.converged && out_bp == expected,
            "bp-engine OMS f32 failed frame {f}"
        );
        oms_f32_bp.push(rep.iterations);

        syn_llr.copy_from_slice(&frames.f32_frames[f]);
        let it_syn = dec_syn
            .decode_layered_offset_min_sum(
                &mut syn_llr,
                &mut syn_edge_f32,
                &mut syn_scratch_f32,
                &mut out_syn,
                WIFI_MAX_ITE,
            )
            .unwrap();
        assert_eq!(out_syn, expected, "syndrome OMS f32 mismatch frame {f}");
        oms_f32_syn.push(it_syn);

        let it_aff = aff_ctx.layered_oms_f32(
            &frames.f32_frames[f],
            max_ite_u32,
            WIFI_OMS_BETA,
            true,
            &mut out_aff,
        );
        assert_eq!(out_aff, expected, "aff3ct OMS f32 mismatch frame {f}");
        oms_f32_aff.push(it_aff);
    }

    // 3. Flooding SPA f32
    let mut dec_bp_spa_flood = Decoder::new(
        &graph,
        SingleParity::sum_product(),
        Schedule::Flooding,
        max_ite_u32,
    )
    .unwrap();
    dec_bp_spa_flood.set_early_termination(true);
    dec_bp_spa_flood.set_syndrome_cadence(cadence1);
    let mut ws_bp_spa = dec_bp_spa_flood.workspace::<f32>().unwrap();

    let mut ltb_flood = flooding::Decoder::new(build_ldpc_toolbox_matrix(), Tanhf32::new());
    let mut spa_flood_bp = Vec::new();
    let mut spa_flood_ltb = Vec::new();
    let mut spa_flood_aff = Vec::new();
    for f in 0..4 {
        let rep = dec_bp_spa_flood
            .decode_into(&frames.f32_frames[f], &mut ws_bp_spa, &mut out_bp)
            .unwrap();
        assert!(
            rep.converged && out_bp == expected,
            "bp-engine Flooding SPA failed frame {f}"
        );
        spa_flood_bp.push(rep.iterations);

        let ltb_out = ltb_flood
            .decode(&frames.f64_frames[f], WIFI_MAX_ITE)
            .unwrap();
        assert_eq!(
            ltb_out.codeword, expected,
            "ldpc-toolbox Flooding SPA mismatch frame {f}"
        );
        spa_flood_ltb.push(ltb_out.iterations);

        let it_aff =
            aff_ctx.flooding_spa_f32(&frames.f32_frames[f], max_ite_u32, true, &mut out_aff);
        assert_eq!(out_aff, expected, "aff3ct Flooding SPA mismatch frame {f}");
        spa_flood_aff.push(it_aff);
    }

    // 4. Layered SPA f32
    let mut dec_bp_spa_layer = Decoder::new(
        &graph,
        SingleParity::sum_product(),
        Schedule::Layered,
        max_ite_u32,
    )
    .unwrap();
    dec_bp_spa_layer.set_early_termination(true);
    dec_bp_spa_layer.set_syndrome_cadence(cadence1);

    let mut ltb_layer =
        horizontal_layered::Decoder::new(build_ldpc_toolbox_matrix(), Tanhf32::new());
    let mut spa_layer_bp = Vec::new();
    let mut spa_layer_ltb = Vec::new();
    let mut spa_layer_aff = Vec::new();
    for f in 0..4 {
        let rep = dec_bp_spa_layer
            .decode_into(&frames.f32_frames[f], &mut ws_bp_spa, &mut out_bp)
            .unwrap();
        assert!(
            rep.converged && out_bp == expected,
            "bp-engine Layered SPA failed frame {f}"
        );
        spa_layer_bp.push(rep.iterations);

        let ltb_out = ltb_layer
            .decode(&frames.f64_frames[f], WIFI_MAX_ITE)
            .unwrap();
        assert_eq!(
            ltb_out.codeword, expected,
            "ldpc-toolbox Layered SPA mismatch frame {f}"
        );
        spa_layer_ltb.push(ltb_out.iterations);

        let it_aff =
            aff_ctx.layered_spa_f32(&frames.f32_frames[f], max_ite_u32, true, &mut out_aff);
        assert_eq!(out_aff, expected, "aff3ct Layered SPA mismatch frame {f}");
        spa_layer_aff.push(it_aff);
    }

    // 5. Non-binary GF(256) Lab-STICC self-baseline check
    let nb_graph = build_labsticc_graph();
    let nb_frame = make_labsticc_frame(0.55);
    let mut nb_sp =
        NonBinaryDecoder::new(&nb_graph, Algorithm::SumProduct, Schedule::Layered, 10).unwrap();
    let mut nb_sp_ws = nb_sp.workspace().unwrap();
    let mut nb_hard = [Elem::<Gf256Rs>::ZERO; 16];
    let labsticc_sp_report = nb_sp
        .decode_into(nb_frame.as_view(), &mut nb_sp_ws, &mut nb_hard)
        .unwrap();
    assert!(labsticc_sp_report.converged && nb_hard.iter().all(|s| s.is_zero()));
    let _ = nb_sp.set_schedule(Schedule::Flooding);

    let nb_ems = NonBinaryDecoder::new(
        &nb_graph,
        Algorithm::ExtendedMinSum { retained: 16 },
        Schedule::Layered,
        10,
    )
    .unwrap();
    let mut nb_ems_ws = nb_ems.workspace().unwrap();
    let labsticc_ems_report = nb_ems
        .decode_into(nb_frame.as_view(), &mut nb_ems_ws, &mut nb_hard)
        .unwrap();
    assert!(labsticc_ems_report.converged && nb_hard.iter().all(|s| s.is_zero()));

    VerificationReport {
        frames: 4,
        oms_i8_iters: (oms_i8_bp, oms_i8_syn, oms_i8_aff),
        oms_f32_iters: (oms_f32_bp, oms_f32_syn, oms_f32_aff),
        spa_flood_iters: (spa_flood_bp, spa_flood_ltb, spa_flood_aff),
        spa_layer_iters: (spa_layer_bp, spa_layer_ltb, spa_layer_aff),
        labsticc_sp_report,
        labsticc_ems_report,
    }
}
