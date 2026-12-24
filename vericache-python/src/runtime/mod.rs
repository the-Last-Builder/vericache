#![forbid(unsafe_code)]

//! Location-transparent cache runtime over the verified core.
//!
//! The runtime attaches storage and peer resources and coordinates cache
//! operations using the hints supplied by [`crate::policy`].

pub mod cache;
#[cfg(feature = "cuda")]
mod cuda_runtime;
pub mod device;
pub mod lease;
pub mod resources;
pub mod target;
pub mod transport;

use std::fmt;
use vericache_core::spec::{CoreError, Ticket, VersionId};

use crate::policy::HitLocation;

pub use cache::{BatchReadSource, PushMode, VeriCache};
#[cfg(feature = "cuda")]
pub use cuda_runtime::{CudaRuntime, GpuSlot, GpuStream};
pub use device::{CpuOnlyRuntime, DeviceRuntime, NoDeviceSlot, NoDeviceStream, PinnedHostRegistration};
pub use lease::{DeviceLeaseGuard, GpuLeaseGuard, HostLeaseGuard};
pub use resources::{
    AttachedStorage, GpuConfig, NodeStorage, NvmeConfig, PeerLink, RdmaConfig, StorageConfig,
};
pub use target::{DeviceDst, DeviceSrc, GpuDst, GpuSrc, ReadTarget, WriteSource};
pub use transport::{NoTransport, TcpTransport};
pub use vericache_core::spec::{FrameId, ObjectKey, TierKind};

/// Runtime used by the cache's default constructors and compatibility types.
#[cfg(feature = "cuda")]
pub type DefaultDeviceRuntime = CudaRuntime;
/// Runtime used by the cache's default constructors and compatibility types.
#[cfg(not(feature = "cuda"))]
pub type DefaultDeviceRuntime = CpuOnlyRuntime;

/// Unified error type returned by the cache facade.
#[derive(Debug)]
pub enum CacheError {
    Core(CoreError),
    Init(String),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CacheError::Core(e) => write!(f, "vericache core error: {e:?}"),
            CacheError::Init(msg) => write!(f, "vericache init error: {msg}"),
        }
    }
}

impl std::error::Error for CacheError {}

impl From<CoreError> for CacheError {
    fn from(e: CoreError) -> Self {
        CacheError::Core(e)
    }
}

/// Metadata returned on a synchronous Host read hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadHit {
    pub version: VersionId,
    pub location: HitLocation,
}

/// Metadata returned on an asynchronous GPU stream read hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuReadHit {
    pub version: VersionId,
    pub location: HitLocation,
    pub ticket: Ticket,
}

/// Summary of work performed during a cache poll.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PollSummary {
    pub nvme_spills_retired: usize,
    pub peer_cq_processed: usize,
    pub peer_grants_completed: usize,
    pub peer_windows_replenished: usize,
    pub reclaimed_frames: usize,
}

/// Observable per-cache counters (including verified enforcement rejections of buggy policies).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub puts: u64,
    pub gpu_hits: u64,
    pub dram_hits: u64,
    pub nvme_hits: u64,
    pub remote_hits: u64,
    pub misses: u64,
    pub policy_victims_rejected: u64,
    pub policy_victims_pinned: u64,
    pub remote_nvme_warm_hits: u64,
    pub donor_nvme_warms: u64,
    pub put_attempts: u64,
    pub nvme_spills: u64,
    pub nvme_evictions: u64,
    pub dram_evictions: u64,
    pub dram_reclaims: u64,
    pub mw_coop_revokes: u64,
    pub mw_unilateral_revokes: u64,
    pub rdma_writes: u64,
    pub rdma_write_grants: u64,
    pub rdma_write_revokes_coop: u64,
    pub rdma_write_revokes_unilateral: u64,
    pub host_pinned: u8,
    pub hbm_frames: u32,
    pub dram_frames: u32,
    pub nvme_frames: u32,
    pub gdr_enabled: u8,
}
