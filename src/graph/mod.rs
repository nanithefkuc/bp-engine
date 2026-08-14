//! Resident message-graph storage and construction.

mod build;
mod csr;

pub use build::GraphBuildScratch;
pub use csr::MessageGraph;
