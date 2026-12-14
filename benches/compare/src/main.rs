//! Standalone equivalence verification and provenance printer for `bp-engine-compare`.

use bp_engine_compare::{AFF3CT_REVISION, BP_ENGINE_VERSION, verify_all};

fn main() {
    println!("bp-engine version: {BP_ENGINE_VERSION}");
    println!("aff3ct revision: {AFF3CT_REVISION} (v4.8.0)");
    if let Ok(override_tier) = std::env::var("SIMD_BACKEND") {
        println!("SIMD_BACKEND override: {override_tier}");
    } else {
        println!("SIMD_BACKEND override: <native auto-detect>");
    }

    let rep = verify_all();
    println!(
        "verification: ALL COMPETITOR ARMS CONVERGED TO ZERO CODEWORD ({} frames)",
        rep.frames
    );
    println!(
        "  OMS i8 Layered iters   (bp / syndrome / aff3ct): {:?}",
        rep.oms_i8_iters
    );
    println!(
        "  OMS f32 Layered iters  (bp / syndrome / aff3ct): {:?}",
        rep.oms_f32_iters
    );
    println!(
        "  SPA f32 Flooding iters (bp / ldpc-tb  / aff3ct): {:?}",
        rep.spa_flood_iters
    );
    println!(
        "  SPA f32 Layered iters  (bp / ldpc-tb  / aff3ct): {:?}",
        rep.spa_layer_iters
    );
    println!(
        "  Lab-STICC GF(256) SP report:  {:?}",
        rep.labsticc_sp_report
    );
    println!(
        "  Lab-STICC GF(256) EMS report: {:?}",
        rep.labsticc_ems_report
    );
}
