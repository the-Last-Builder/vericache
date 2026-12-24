//! Location-transparent [`VeriCache`] facade combining:
//! - Unified polymorphic `get(key, target)` / `put(key, source)` + explicit
//!   `get_into_host`, `get_into_gpu`, `put_host`, `put_gpu`, `lease_host`, `lease_gpu`;
//! - Unverified, pluggable [`EvictionPolicy`], [`TieringPolicy`], and [`PeerRoutingPolicy`];
//! - Verified enforcement via [`DistributedEngine`] (`CacheCore` lifecycle, active lease
//!   protection, cooperative-first + Option-A fenced RDMA MW revocation, `VersionBinding`).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg_attr(not(verus_only), allow(unused_imports))]
use transfer::context::{EventSourceToken, ReadPerm, ShareCap, SlotToken};
use transfer::rdma::ProtectionDomain;
use transfer::rdma::{RdmaError, alloc_window, modify_queue_pair_error, reconnect_rc, reset_queue_pair};
use transfer::transport::{ByteTransport, EndpointOrFrame, ReceivedFrame};
use vericache_core::backends::DeviceBackend;
use vericache_core::backends::rdma::peer::{FetchOutcome, PeerProgress};
use vericache_core::backends::rdma::protocol::{
    ControlPayload, decode_control_payload, decode_write_grant_meta,
};
use vericache_core::backends::rdma::pull::PullTarget;
use vericache_core::backends::rdma::rdma_error;
use vericache_core::engine::{DeviceWriteReservation, DistributedEngine, PendingReadGrant, WriteTarget};
use vericache_core::frame::{STATE_EMPTY, STATE_PUBLISHED};
use vericache_core::kernel::ReadLeaseHandle;
#[cfg_attr(not(verus_only), allow(unused_imports))]
use vericache_core::provenance::ValueCertificate;
use vericache_core::spec::{
    BACKEND_RDMA, CoreError, FrameId, ObjectKey, Ticket, TierId, TierKind, VersionId,
};
#[cfg_attr(not(verus_only), allow(unused_imports))]
use vstd::prelude::{Ghost, Tracked, verus};

use super::device::DeviceRuntime;
use super::lease::{DeviceLeaseGuard, HostLeaseGuard};
use super::resources::{
    NodeStorage, PeerLink, PendingInboundWriteGrant, ShardCaps, StorageConfig, WritePeer,
};
use super::target::{ReadTarget, WriteSource};
use super::transport::PeerPathTelemetry;
use super::{CacheError, CacheStats, DefaultDeviceRuntime, GpuReadHit, PollSummary, ReadHit};
use crate::policy::{
    DataDomain, EvictionPolicy, HitLocation, NvmePromoFilter, PeerMeta, PeerRoutingPolicy,
    PolicySet, TieringPolicy,
};

struct PendingSpill {
    key: ObjectKey,
    dram_frame: FrameId,
    nvme_frame: FrameId,
    ticket: Ticket,
}

struct PendingPeerNvmeFetch {
    peer_idx: usize,
    req_id: u64,
    key: ObjectKey,
    nvme_frame: FrameId,
    dram_frame: FrameId,
    ticket: Ticket,
}

const PUSH_MODE_SHIFT: u32 = 62;
const PUSH_SEQUENCE_MASK: u64 = (1 << PUSH_MODE_SHIFT) - 1;
// The reserved mode tag distinguishes a publication acknowledgement from
// a denial, using the existing write-channel notice format.
const PUSH_PUBLISHED: u64 = 3 << PUSH_MODE_SHIFT;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushMode {
    Dram = 0,
    Gdr = 1,
    Auto = 2,
}

impl TryFrom<u32> for PushMode {
    type Error = CoreError;

    fn try_from(mode: u32) -> Result<Self, Self::Error> {
        match mode {
            0 => Ok(Self::Dram),
            1 => Ok(Self::Gdr),
            2 => Ok(Self::Auto),
            _ => Err(CoreError::InvalidArgument),
        }
    }
}

impl PushMode {
    fn request_id(self, sequence: u64) -> Result<u64, CoreError> {
        if sequence > PUSH_SEQUENCE_MASK {
            return Err(CoreError::SequenceExhausted);
        }
        Ok(sequence | (self as u64) << PUSH_MODE_SHIFT)
    }

    fn targets(self) -> &'static [(WriteTarget, TierKind)] {
        const HOST: (WriteTarget, TierKind) = (WriteTarget::Host, TierKind::HostDram);
        const GPU: (WriteTarget, TierKind) = (WriteTarget::GpuGdr, TierKind::GpuVram);
        match self {
            Self::Dram => &[HOST],
            Self::Gdr => &[GPU],
            Self::Auto => &[GPU, HOST],
        }
    }
}

/// Atomically find and `swap_remove` the first element matching `pred` without
/// ever exposing a raw `Vec` index that could go stale across re-entrant mutations.
#[inline]
fn pop_matching<T, F>(items: &mut Vec<T>, pred: F) -> Option<T>
where
    F: Fn(&T) -> bool,
{
    let pos = items.iter().position(pred)?;
    Some(items.swap_remove(pos))
}

/// Reserve one bind from the peer's current window and CQ headroom.
#[inline]
fn admit_within_bind_budget(bind_budget: &mut usize) -> bool {
    if *bind_budget > 0 {
        *bind_budget -= 1;
        true
    } else {
        false
    }
}

/// Compute requester-side per-peer pipelined fetch concurrency with `LOCAL_INV` turnaround
/// headroom (`3/4` of peer Type-2B MW pool, at least 1, capped at `rd_cap`, `tier_cap`, `64`).
#[inline]
fn requester_peer_pipeline_cap(win_cap: usize, rd_cap: usize, tier_cap: usize) -> usize {
    if win_cap == 0 || rd_cap == 0 {
        return 0;
    }
    let headroom_cap = (win_cap * 3 / 4).max(1);
    headroom_cap.min(rd_cap).min(tier_cap).min(64)
}

const PEER_NVME_WARM_CAP: usize = 64;
const DEFERRED_PEER_NVME_CAP: usize = 1024;

struct ActiveReadChunk {
    slot: usize,
    held: Vec<(ReadLeaseHandle, Tracked<ShareCap>)>,
    transient_nvme: Vec<(ObjectKey, FrameId)>,
    transient_remote: Vec<(ObjectKey, TierKind, FrameId)>,
    remote_nvme_warm_hits: u64,
}

#[derive(Clone, Copy)]
struct RemoteBatchHit {
    node_id: u64,
    gdr: bool,
    donor_nvme_warmed: bool,
    frame: FrameId,
    dst_kind: TierKind,
}

/// Source memory address of a verified leased frame yielded by [`VeriCache::with_gpu_read_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchReadSource {
    /// Frame resides in local GPU HBM (`device_addr`), ready for 1-hop D2D DMA.
    GpuDevice(usize),
    /// Frame resides in pinned local Host DRAM (`host_addr`), ready for 1-hop H2D DMA.
    PinnedHost(usize),
    /// CPU-accessible address. Consumers must stage it before async CUDA DMA.
    PageableHost(usize),
}

verus! {

#[cfg_attr(not(verus_only), allow(unused_variables))]
fn put_device_sync<'a, T: ByteTransport, RT: DeviceRuntime>(
    engine: &mut DistributedEngine<'a, T, RT::Backend<'a>>,
    caps: &ShardCaps,
    stream: &mut RT::Stream,
    key: ObjectKey,
    slot: &mut RT::Slot,
) -> Result<(VersionId, FrameId), CacheError> {
    let (stream, timeline) = RT::stream_parts(stream)?;
    let slot = RT::slot_parts(slot)?;
    let cert = slot.certificate.ok_or_else(|| {
        CacheError::Init(
            "GpuSlot has no provenance; populate it via write_gpu_slot before put_gpu".into(),
        )
    })?;
    let tracked mut tmp_tok = SlotToken::empty(caps.instance.borrow().id());
    proof {
        vstd::modes::tracked_swap(slot.token.borrow_mut(), &mut tmp_tok);
    }
    let tracked mut perm = ReadPerm::Owned(tmp_tok);
    let res = engine.put_gpu_sync(
        Tracked(caps.instance.borrow()),
        stream,
        timeline,
        key,
        &slot.slice,
        Tracked(&mut perm),
        cert,
    );
    proof {
        *slot.token.borrow_mut() = perm.into_owned();
    }
    res.map_err(CacheError::Core)
}

#[cfg_attr(not(verus_only), allow(unused_variables))]
fn get_into_device_frame<'a, T: ByteTransport, RT: DeviceRuntime>(
    engine: &mut DistributedEngine<'a, T, RT::Backend<'a>>,
    caps: &mut ShardCaps,
    frame: FrameId,
    stream: &mut RT::Stream,
    slot: &mut RT::Slot,
) -> Result<(VersionId, Ticket), CacheError> {
    let (stream, timeline) = RT::stream_parts(stream)?;
    let slot = RT::slot_parts(slot)?;
    let (ver, ticket, _ev) = engine
        .get_into_gpu_frame(
            Tracked(caps.instance.borrow()),
            Tracked(caps.shares.borrow_mut()),
            frame,
            stream,
            timeline,
            &slot.slice,
            Tracked(slot.token.borrow_mut()),
        )
        .map_err(CacheError::Core)?;
    Ok((ver, ticket))
}

} // verus!

verus! {

/// Location-transparent distributed KV cache facade spanning GPU HBM, Pinned Host DRAM,
/// Local NVMe (`io_uring`), and `0..N` RDMA / GPUDirect RDMA peers.
pub struct VeriCache<'a, T, E, P, R, RT: DeviceRuntime = DefaultDeviceRuntime>
where
    T: ByteTransport,
    E: EvictionPolicy,
    P: TieringPolicy,
    R: PeerRoutingPolicy,
{
    node_id: u64,
    frame_size: usize,
    engine: Box<DistributedEngine<'a, T, RT::Backend<'a>>>,
    caps: ShardCaps,
    pd: Option<&'a ProtectionDomain<'a>>,
    peer_metas: Vec<PeerMeta>,
    peer_path_telemetry: Vec<Option<Arc<Mutex<PeerPathTelemetry>>>>,
    write_peers: Vec<Option<WritePeer<'a, T>>>,
    policy: PolicySet<E, P, R>,
    internal_device_stream: Option<RT::Stream>,
    device_staging: Option<RT::Staging>,
    rdma_replenish_tokens: Vec<Tracked<EventSourceToken>>,
    pending_spills: Vec<PendingSpill>,
    pending_peer_nvme_fetches: Vec<PendingPeerNvmeFetch>,
    deferred_peer_fetches: Vec<(usize, u64, ObjectKey)>,
    deferred_peer_nvme_fetches: Vec<(usize, u64, ObjectKey)>,
    transient_remote_frames: HashSet<FrameId>,
    deferred_transient_remote: Vec<(ObjectKey, TierKind, FrameId)>,
    transient_donor_nvme: HashMap<FrameId, ObjectKey>,
    local_index: HashMap<ObjectKey, [Option<FrameId>; 3]>,
    hbm_null: Option<DeviceWriteReservation>,
    hbm_writes: HashMap<u32, DeviceWriteReservation>,
    hbm_reads: HashMap<u32, Vec<(ReadLeaseHandle, Tracked<ShareCap>)>>,
    nvme_promo_filter: NvmePromoFilter,
    probe_buf: Vec<usize>,
    cooperative_revoke_spin_budget: u32,
    in_peer_nvme_warm: bool,
    stats: CacheStats,
}

impl<'a, T, E, P, R, RT: DeviceRuntime> VeriCache<'a, T, E, P, R, RT>
where
    T: ByteTransport,
    E: EvictionPolicy,
    P: TieringPolicy,
    R: PeerRoutingPolicy,
{
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_parts(
        node_id: u64,
        frame_size: usize,
        host_registered: bool,
        nvme_frames: u32,
        engine: Box<DistributedEngine<'a, T, RT::Backend<'a>>>,
        caps: ShardCaps,
        pd: Option<&'a ProtectionDomain<'a>>,
        peer_metas: Vec<PeerMeta>,
        peer_path_telemetry: Vec<Option<Arc<Mutex<PeerPathTelemetry>>>>,
        write_peers: Vec<Option<WritePeer<'a, T>>>,
        policy: PolicySet<E, P, R>,
        internal_device_stream: Option<RT::Stream>,
        device_staging: Option<RT::Staging>,
    ) -> Self {
        let stats = CacheStats {
            host_pinned: u8::from(host_registered
                || engine.device().is_some_and(DeviceBackend::has_pinned_host)),
            hbm_frames: engine.device().map_or(0, DeviceBackend::device_num_frames),
            dram_frames: engine.host().num_frames(),
            nvme_frames,
            gdr_enabled: u8::from(peer_metas.iter().any(|p| p.supports_gdr)),
            ..CacheStats::default()
        };
        Self {
            node_id,
            frame_size,
            engine,
            caps,
            pd,
            peer_metas,
            peer_path_telemetry,
            write_peers,
            policy,
            internal_device_stream,
            device_staging,
            rdma_replenish_tokens: Vec::new(),
            pending_spills: Vec::new(),
            pending_peer_nvme_fetches: Vec::new(),
            deferred_peer_fetches: Vec::new(),
            deferred_peer_nvme_fetches: Vec::new(),
            transient_remote_frames: HashSet::new(),
            deferred_transient_remote: Vec::new(),
            transient_donor_nvme: HashMap::new(),
            local_index: HashMap::new(),
            hbm_null: None,
            hbm_writes: HashMap::new(),
            hbm_reads: HashMap::new(),
            nvme_promo_filter: NvmePromoFilter::new(),
            probe_buf: Vec::new(),
            cooperative_revoke_spin_budget: 256,
            in_peer_nvme_warm: false,
            stats,
        }
    }

    /// Open a cache with the selected runtime for the duration of `f`.
    pub fn with_runtime_session<F, Out>(
        config: StorageConfig,
        peers: Vec<PeerLink<T>>,
        policy: PolicySet<E, P, R>,
        f: F,
    ) -> Result<Out, CacheError>
    where
        T: 'static,
        F: FnOnce(&mut VeriCache<'_, T, E, P, R, RT>) -> Result<Out, CacheError>,
    {
        let mut storage = NodeStorage::<RT>::new_with_runtime(config)?;
        let mut attached = storage.attach_tiers()?;
        let mut cache = attached.open_cache(peers, policy)?;
        let out = f(&mut cache);
        let shutdown = cache.shutdown();
        out.and_then(|value| shutdown.map(|()| value))
    }

    pub fn node_id(&self) -> u64 {
        self.node_id
    }

    pub fn frame_size(&self) -> usize {
        self.frame_size
    }

    pub fn device_slab_info(&self) -> Option<(usize, usize, u32, FrameId)> {
        self.engine.device_slab_info()
    }

    pub fn reserve_hbm_null_frame(&mut self) -> Result<bool, CacheError> {
        if self.hbm_null.is_some() {
            return Ok(false);
        }
        let (_, _, _, first) = self.device_slab_info().ok_or(CoreError::UnsupportedTier)?;
        if self.engine.core().frame_state(first) != Some(STATE_EMPTY) {
            return Err(CoreError::WouldConflict.into());
        }
        // The frozen ready queue pops the last frame first. Hold the other
        // reservations until frame 0 is reached, then restore their queue order.
        let mut bypassed = Vec::new();
        let null = loop {
            match self.engine.begin_device_write(ObjectKey([0; 4])) {
                Ok(reservation) if reservation.frame() == first => break Ok(reservation),
                Ok(reservation) => bypassed.push(reservation),
                Err(error) => break Err(error),
            }
        };
        for reservation in bypassed.into_iter().rev() {
            self.engine.abort_device_write(reservation);
        }
        self.hbm_null = Some(null?);
        Ok(true)
    }

    fn hbm_frame(&self, block: u32) -> Option<FrameId> {
        let (_, _, count, first) = self.device_slab_info()?;
        (block != 0 && block < count).then(|| FrameId(first.0 + block))
    }

    pub fn hbm_acquire_batch(&mut self, count: usize) -> Result<Vec<u32>, CacheError> {
        let (_, _, frames, first) = self.device_slab_info().ok_or(CoreError::UnsupportedTier)?;
        if self.hbm_null.is_none() {
            return Err(CoreError::WouldConflict.into());
        }
        let mut blocks = Vec::with_capacity(count.min(frames as usize - 1));
        for _ in 0..count {
            let reservation = match self.ensure_tier_space(TierKind::GpuVram).and_then(|()| {
                self.engine.begin_device_write(ObjectKey([0; 4])).map_err(CacheError::Core)
            }) {
                Ok(reservation) => reservation,
                Err(CacheError::Core(CoreError::CapacityExhausted)) => break,
                Err(error) => {
                    self.hbm_release_batch(&blocks)?;
                    return Err(error);
                }
            };
            let block = reservation.frame().0 - first.0;
            debug_assert_ne!(block, 0);
            self.hbm_writes.insert(block, reservation);
            blocks.push(block);
        }
        Ok(blocks)
    }

    pub fn hbm_commit_batch(
        &mut self,
        blocks: &[u32],
        keys: &[ObjectKey],
        keep_pinned: bool,
    ) -> Result<usize, CacheError> {
        let mut unique = HashSet::new();
        if blocks.len() != keys.len()
            || blocks.iter().any(|block| !unique.insert(*block) || !self.hbm_writes.contains_key(block))
        {
            return Err(CoreError::InvalidArgument.into());
        }
        if keep_pinned && self.engine.core().free_lease_count() < blocks.len() {
            return Err(CoreError::CapacityExhausted.into());
        }
        let mut committed = 0;
        for (&block, &key) in blocks.iter().zip(keys) {
            let reservation = self.hbm_writes.remove(&block).unwrap();
            let result = self.engine.commit_device_write(
                Tracked(self.caps.instance.borrow()), reservation, key,
            );
            let (_, frame) = match result {
                Ok(value) => value,
                Err(error) if committed == 0 => return Err(error.into()),
                Err(_) => break,
            };
            if keep_pinned && !self.pin_hbm_frame(block, frame)? {
                return Err(CoreError::WouldConflict.into());
            }
            self.publish_hbm_frame(key, frame);
            self.stats.put_attempts += 1;
            self.stats.puts += 1;
            committed += 1;
        }
        Ok(committed)
    }

    fn publish_hbm_frame(&mut self, key: ObjectKey, frame: FrameId) {
        let old = self.local_index.get(&key).and_then(|entry| entry[0]);
        self.index_insert(TierKind::GpuVram, key, frame);
        self.policy.eviction.on_insert(TierKind::GpuVram, key, frame);
        if let Some(old) = old.filter(|&old| old != frame) {
            self.reclaim_superseded_hbm_frame(key, old);
        }
    }

    fn reclaim_superseded_hbm_frame(&mut self, key: ObjectKey, frame: FrameId) {
        if let Some(tier) = self.engine.device_tier()
            && self.frame_matches_key_tier(key, frame, tier)
            && self.local_index.get(&key).and_then(|entry| entry[0]) != Some(frame)
            && !self.frame_has_active_leases(frame)
        {
            let _ = self.drain_victim(frame);
            let _ = self.reclaim_draining(tier, 16);
        }
    }

    fn pin_hbm_frame(&mut self, block: u32, frame: FrameId) -> Result<bool, CacheError> {
        let lease = self.engine.get_lease_gpu_by_frame(
            Tracked(self.caps.instance.borrow()),
            Tracked(self.caps.shares.borrow_mut()),
            frame,
        )?;
        if let Some(lease) = lease {
            self.hbm_reads.entry(block).or_default().push((lease.handle, lease.cap));
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn hbm_pin_batch(&mut self, blocks: &[u32]) -> Result<usize, CacheError> {
        let mut pinned = 0;
        for &block in blocks {
            let Some(frame) = self.hbm_frame(block) else { break };
            if self.engine.core().free_lease_count() == 0 {
                break;
            }
            match self.pin_hbm_frame(block, frame) {
                Ok(true) => pinned += 1,
                Ok(false) => break,
                Err(error) => {
                    self.hbm_release_batch(&blocks[..pinned])?;
                    return Err(error);
                }
            }
        }
        Ok(pinned)
    }

    pub fn hbm_release_batch(&mut self, blocks: &[u32]) -> Result<(), CacheError> {
        if blocks.iter().any(|&block| self.hbm_frame(block).is_none()) {
            return Err(CoreError::InvalidArgument.into());
        }
        for &block in blocks {
            if let Some(reads) = self.hbm_reads.get_mut(&block) {
                let (handle, cap) = reads.pop().unwrap();
                if reads.is_empty() {
                    self.hbm_reads.remove(&block);
                }
                self.release_local_lease_raw(handle, cap, Ticket::NONE)?;
                let frame = self.hbm_frame(block).unwrap();
                if let Some(key) = self.engine.core().frame_bound_key(frame) {
                    self.reclaim_superseded_hbm_frame(key, frame);
                }
            } else if let Some(reservation) = self.hbm_writes.remove(&block) {
                self.engine.abort_device_write(reservation);
            }
        }
        Ok(())
    }

    pub fn hbm_lookup_blocks(&mut self, keys: &[ObjectKey]) -> Result<Vec<u32>, CacheError> {
        let (_, _, _, first) = self.device_slab_info().ok_or(CoreError::UnsupportedTier)?;
        let tier = self.engine.device_tier().unwrap();
        let mut blocks = Vec::with_capacity(keys.len());
        for &key in keys {
            let mut block = 0;
            if self.engine.core().free_lease_count() != 0
                && let Some(frame) = self.lookup_tier_fast(key, TierKind::GpuVram, tier)
                && frame != first
            {
                let candidate = frame.0 - first.0;
                match self.pin_hbm_frame(candidate, frame) {
                    Ok(false) => {}
                    Ok(true) => {
                        block = candidate;
                        self.policy.eviction.on_access(TierKind::GpuVram, key, frame);
                    }
                    Err(error) => {
                        blocks.retain(|&block| block != 0);
                        self.hbm_release_batch(&blocks)?;
                        return Err(error);
                    }
                }
            }
            blocks.push(block);
        }
        Ok(blocks)
    }

    pub fn hbm_free_count(&self) -> Result<usize, CacheError> {
        let (_, _, count, first) = self.device_slab_info().ok_or(CoreError::UnsupportedTier)?;
        let tier = self.engine.device_tier().unwrap();
        let ready = self.engine.core().tier_ready_count(tier).unwrap();
        let first_is_ready = self.engine.core().frame_state(first) == Some(STATE_EMPTY);
        let evictable = (1..count)
            .map(|block| FrameId(first.0 + block))
            .filter(|&frame| self.engine.core().frame_state(frame) == Some(STATE_PUBLISHED)
                && !self.frame_has_active_leases(frame))
            .count();
        Ok(ready.saturating_sub(usize::from(first_is_ready)) + evictable)
    }

    /// Invalidate published HBM contents when vLLM resets its prefix cache.
    pub fn reset_hbm_prefix_cache(&mut self) -> Result<(), CacheError> {
        let (_, _, count, first) = self.device_slab_info().ok_or(CoreError::UnsupportedTier)?;
        if self.hbm_null.is_none() || self.hbm_free_count()? != count as usize - 1 {
            return Err(CoreError::WouldConflict.into());
        }
        let tier = self.engine.device_tier().unwrap();
        for block in 1..count {
            let frame = FrameId(first.0 + block);
            if self.engine.core().frame_state(frame) != Some(STATE_PUBLISHED) {
                continue;
            }
            let key = self.engine.core().frame_bound_key(frame).ok_or(CoreError::InvalidArgument)?;
            self.drain_victim(frame)?;
            if self.local_index.get(&key).and_then(|entry| entry[0]) == Some(frame) {
                self.remove_evicted_frame(key, TierKind::GpuVram, frame);
            }
        }
        self.reclaim_draining(tier, count as usize);
        Ok(())
    }

    /// Returns `true` when the `HostBackend` DRAM slab is pinned for device DMA.
    pub fn is_host_pinned(&self) -> bool {
        self.stats.host_pinned != 0
    }

    fn batch_host_source(&self, addr: usize) -> BatchReadSource {
        if self.is_host_pinned() {
            BatchReadSource::PinnedHost(addr)
        } else {
            BatchReadSource::PageableHost(addr)
        }
    }

    pub fn stats(&self) -> &CacheStats {
        &self.stats
    }

    pub fn policy(&self) -> &PolicySet<E, P, R> {
        &self.policy
    }

    pub fn policy_mut(&mut self) -> &mut PolicySet<E, P, R> {
        &mut self.policy
    }

    pub fn peer_metas(&self) -> &[PeerMeta] {
        &self.peer_metas
    }

    /// Effective outgoing RDMA READ depth negotiated with each peer.
    pub fn peer_effective_max_rd_atomic(&self) -> Vec<(u64, u8)> {
        self.peer_metas
            .iter()
            .filter_map(|meta| Some((meta.node_id, self.engine.peer_max_rd_atomic(meta.index)?)))
            .collect()
    }

    /// Peer requests or completions that still need progress from the worker.
    pub fn has_pending_peer_work(&self) -> bool {
        if !self.pending_peer_nvme_fetches.is_empty() || !self.deferred_peer_nvme_fetches.is_empty() {
            return true;
        }
        self.write_peers.iter().flatten().any(|peer| {
            !peer.failed && (peer.reconnecting || !peer.active_write_grants.is_empty())
        }) || !self.deferred_peer_fetches.is_empty()
            || self.peer_metas.iter().any(|peer| {
                self.engine.peer_pending_grant_count(peer.index).unwrap_or(0) > 0
                    || self.engine.peer_active_lease_count(peer.index).unwrap_or(0) > 0
            })
    }

    pub fn set_cooperative_revoke_spin_budget(&mut self, budget: u32) {
        self.cooperative_revoke_spin_budget = budget;
    }

    /// Allocate a caller-owned slot matching this cache's device and frame size.
    pub fn alloc_gpu_slot(&mut self) -> Result<RT::Slot, CacheError> {
        let dev = self
            .engine
            .device()
            .ok_or(CoreError::UnsupportedTier)?
            .device();
        RT::alloc_slot(&mut self.caps, dev, self.frame_size)
    }

    /// Create a caller-owned stream registered as a timeline on `CacheCore`.
    pub fn create_gpu_stream(&mut self) -> Result<RT::Stream, CacheError> {
        RT::new_stream(&mut self.engine, &mut self.caps)
    }

    /// Synchronize a caller stream and mark `ticket` complete on `CacheCore`.
    pub fn synchronize_stream(
        &mut self,
        stream: &mut RT::Stream,
        ticket: Ticket,
    ) -> Result<(), CacheError> {
        let (stream, timeline) = RT::stream_parts(stream)?;
        self.engine.synchronize_caller_stream(
            stream,
            timeline,
            ticket,
            Tracked(self.caps.instance.borrow()),
        ).map_err(CacheError::Core)
    }

    /// Upload host bytes into a caller slot via pinned staging DMA (minting
    /// verified provenance so the slot can subsequently be published with `put`).
    pub fn write_gpu_slot(
        &mut self,
        slot: &mut RT::Slot,
        stream: &mut RT::Stream,
        data: &[u8],
    ) -> Result<(), CacheError> {
        let staging = self
            .device_staging
            .as_mut()
            .ok_or(CacheError::Core(CoreError::UnsupportedTier))?;
        RT::upload_slot(
            &mut self.engine,
            &mut self.caps,
            staging,
            stream,
            slot,
            data,
        )
    }

    /// Download a caller slot into host bytes via pinned staging DMA.
    pub fn read_gpu_slot(
        &mut self,
        slot: &mut RT::Slot,
        stream: &mut RT::Stream,
        dst: &mut [u8],
    ) -> Result<(), CacheError> {
        let staging = self
            .device_staging
            .as_mut()
            .ok_or(CacheError::Core(CoreError::UnsupportedTier))?;
        RT::download_slot(
            &mut self.engine,
            &mut self.caps,
            staging,
            stream,
            slot,
            dst,
        )
    }

    // =========================================================================
    // Unified Polymorphic Facade API (Style C)
    // =========================================================================

    /// Location-transparent read into any [`ReadTarget`] (`&mut [u8]`, `&mut Vec<u8>`,
    /// or [`super::GpuDst`]). Automatically resolves across Local GPU HBM, Local Pinned
    /// Host DRAM, Local NVMe, and all connected RDMA / GPUDirect RDMA peers.
    pub fn get<Dst: ReadTarget<RT>>(
        &mut self,
        key: ObjectKey,
        dst: Dst,
    ) -> Result<Option<Dst::Output>, CacheError> {
        dst.load(self, key)
    }

    /// Location-transparent write from any [`WriteSource`] (`&[u8]` or [`super::GpuSrc`]).
    /// Capacity reclamation, cascading demotion, and RDMA lease fencing are enforced
    /// automatically by the verified core.
    pub fn put<Src: WriteSource<RT>>(
        &mut self,
        key: ObjectKey,
        src: Src,
    ) -> Result<Src::Output, CacheError> {
        src.store(self, key)
    }

    // =========================================================================
    // Explicit Domain Methods (Style A) + Zero-Copy RAII Leases
    // =========================================================================

    /// Publish host bytes into Host DRAM (evicting/cascading via policy if full).
    pub fn put_host(&mut self, key: ObjectKey, data: &[u8]) -> Result<VersionId, CacheError> {
        if data.len() != self.frame_size {
            return Err(CacheError::Core(CoreError::InvalidArgument));
        }
        self.stats.put_attempts += 1;
        self.reap_completed_spills();
        self.wait_pending_spill_for_key(key)?;
        self.ensure_tier_space(TierKind::HostDram)?;
        let (ver, frame) = self
            .engine
            .put_host(Tracked(self.caps.instance.borrow()), key, data)
            .map_err(CacheError::Core)?;
        self.index_insert(TierKind::HostDram, key, frame);
        self.policy.eviction.on_insert(TierKind::HostDram, key, frame);
        self.stats.puts += 1;
        self.kick_async_spills()?;
        Ok(ver)
    }

    /// Publish a caller slot into GPU HBM, evicting via policy if the tier is full.
    pub fn put_gpu(
        &mut self,
        key: ObjectKey,
        stream: &mut RT::Stream,
        slot: &mut RT::Slot,
    ) -> Result<VersionId, CacheError> {
        if self.engine.device_tier().is_none() {
            return Err(CacheError::Core(CoreError::UnsupportedTier));
        }
        if RT::slot_len(slot) != self.frame_size {
            return Err(CacheError::Core(CoreError::InvalidArgument));
        }
        self.stats.put_attempts += 1;
        self.reap_completed_spills();
        self.ensure_tier_space(TierKind::GpuVram)?;
        let (ver, frame) = put_device_sync::<T, RT>(&mut self.engine, &self.caps, stream, key, slot)?;
        self.index_insert(TierKind::GpuVram, key, frame);
        self.policy.eviction.on_insert(TierKind::GpuVram, key, frame);
        self.stats.puts += 1;
        Ok(ver)
    }

    /// Location-transparent synchronous read into a host buffer `dst`:
    /// `Local DRAM -> Local GPU HBM (1-hop D2H) -> Local NVMe (io_uring) -> Remote Peers (RDMA)`.
    pub fn get_into_host(
        &mut self,
        key: ObjectKey,
        dst: &mut [u8],
    ) -> Result<Option<ReadHit>, CacheError> {
        if dst.len() != self.frame_size {
            return Err(CacheError::Core(CoreError::InvalidArgument));
        }
        self.reap_completed_spills();
        let _ = self.poll_peers_nonblocking();

        let host_tier = self.engine.host_tier();

        // 1. Local Host DRAM (1-hop direct read)
        if let Some(frame) = self.lookup_tier_fast(key, TierKind::HostDram, host_tier) {
            let ver = self.read_host_frame_raw(frame, dst)?;
            self.promote_donor_nvme_frame(key, frame);
            self.policy
                .eviction
                .on_access(TierKind::HostDram, key, frame);
            self.stats.dram_hits += 1;
            return Ok(Some(ReadHit {
                version: ver,
                location: HitLocation::LocalDram,
            }));
        }

        // 2. Local GPU HBM (verified D2H copy -> Host DRAM -> dst)
        if let Some(gpu_tier) = self.engine.device_tier() {
            if let Some(gpu_frame) = self.lookup_tier_fast(key, TierKind::GpuVram, gpu_tier) {
                self.ensure_tier_space(TierKind::HostDram)?;
                let (_ver, dram_frame) = self.copy_hop_internal(gpu_frame, host_tier)?;
                self.index_insert(TierKind::HostDram, key, dram_frame);
                self.policy
                    .eviction
                    .on_access(TierKind::GpuVram, key, gpu_frame);
                self.policy
                    .eviction
                    .on_insert(TierKind::HostDram, key, dram_frame);
                let ver = self.read_host_frame_raw(dram_frame, dst)?;
                self.stats.gpu_hits += 1;
                return Ok(Some(ReadHit {
                    version: ver,
                    location: HitLocation::LocalGpu,
                }));
            }
        }

        // 3. Local NVMe (io_uring O_DIRECT warm -> Host DRAM -> dst)
        if let Some(dram_frame) = self.warm_host_from_nvme(key)? {
            let ver = self.read_host_frame_raw(dram_frame, dst)?;
            self.stats.nvme_hits += 1;
            return Ok(Some(ReadHit {
                version: ver,
                location: HitLocation::LocalNvme,
            }));
        }

        // 4. Remote Peers (full-duplex RDMA pull into Host DRAM -> dst)
        if let Some((dram_frame, node_id)) = self.fetch_from_peers(key)? {
            let read = self.read_host_frame_raw(dram_frame, dst);
            self.reclaim_transient_remote_frames([(key, TierKind::HostDram, dram_frame)]);
            let ver = read?;
            self.stats.remote_hits += 1;
            return Ok(Some(ReadHit {
                version: ver,
                location: HitLocation::RemotePeer {
                    node_id,
                    gdr: false,
                },
            }));
        }

        self.stats.misses += 1;
        Ok(None)
    }

    /// Location-transparent asynchronous GPU read into `slot` on `stream`:
    /// `Local GPU HBM (1-hop D2D) -> Local Pinned DRAM (1-hop H2D / promote) ->
    /// Local NVMe (io_uring warm -> H2D) -> Remote Peers (GPUDirect RDMA or Host RDMA)`.
    pub fn get_into_gpu(
        &mut self,
        key: ObjectKey,
        stream: &mut RT::Stream,
        slot: &mut RT::Slot,
    ) -> Result<Option<GpuReadHit>, CacheError> {
        let gpu_tier = self
            .engine
            .device_tier()
            .ok_or(CacheError::Core(CoreError::UnsupportedTier))?;
        if RT::slot_len(slot) != self.frame_size {
            return Err(CacheError::Core(CoreError::InvalidArgument));
        }
        self.reap_completed_spills();
        let _ = self.poll_peers_nonblocking();

        let host_tier = self.engine.host_tier();

        // 1. Local GPU HBM (1-hop D2D Ordered Handoff)
        if let Some(gpu_frame) = self.lookup_tier_fast(key, TierKind::GpuVram, gpu_tier) {
            let (ver, ticket) =
                get_into_device_frame::<T, RT>(&mut self.engine, &mut self.caps, gpu_frame, stream, slot)?;
            self.policy
                .eviction
                .on_access(TierKind::GpuVram, key, gpu_frame);
            self.stats.gpu_hits += 1;
            return Ok(Some(GpuReadHit {
                version: ver,
                location: HitLocation::LocalGpu,
                ticket,
            }));
        }

        // 2. Local Pinned Host DRAM (optional promote to HBM or direct 1-hop H2D)
        if let Some(dram_frame) = self.lookup_tier_fast(key, TierKind::HostDram, host_tier) {
            self.promote_donor_nvme_frame(key, dram_frame);
            self.policy
                .eviction
                .on_access(TierKind::HostDram, key, dram_frame);
            let read_frame = if self
                .policy
                .tiering
                .promote_on_hit(HitLocation::LocalDram, DataDomain::Gpu)
                == Some(TierKind::GpuVram)
            {
                match self.try_promote_dram_to_gpu(key, dram_frame) {
                    Ok(gf) => gf,
                    Err(_) => dram_frame,
                }
            } else {
                dram_frame
            };
            let (ver, ticket) =
                get_into_device_frame::<T, RT>(&mut self.engine, &mut self.caps, read_frame, stream, slot)?;
            self.stats.dram_hits += 1;
            return Ok(Some(GpuReadHit {
                version: ver,
                location: HitLocation::LocalDram,
                ticket,
            }));
        }

        // 3. Local NVMe (io_uring warm -> Pinned DRAM -> optional promote -> GPU stream)
        if let Some(dram_frame) = self.warm_host_from_nvme(key)? {
            let read_frame = if self
                .policy
                .tiering
                .promote_on_hit(HitLocation::LocalNvme, DataDomain::Gpu)
                == Some(TierKind::GpuVram)
            {
                match self.try_promote_dram_to_gpu(key, dram_frame) {
                    Ok(gf) => gf,
                    Err(_) => dram_frame,
                }
            } else {
                dram_frame
            };
            let (ver, ticket) = get_into_device_frame::<T, RT>(
                &mut self.engine,
                &mut self.caps,
                read_frame,
                stream,
                slot,
            )?;
            self.stats.nvme_hits += 1;
            return Ok(Some(GpuReadHit {
                version: ver,
                location: HitLocation::LocalNvme,
                ticket,
            }));
        }

        // 4. Remote Peers (GPUDirect RDMA direct into HBM or Host RDMA -> H2D)
        if let Some((frame, node_id, used_gdr)) = self.fetch_from_peers_for_gpu(key)? {
            let kind = if used_gdr { TierKind::GpuVram } else { TierKind::HostDram };
            let read = get_into_device_frame::<T, RT>(&mut self.engine, &mut self.caps, frame, stream, slot);
            self.reclaim_transient_remote_frames([(key, kind, frame)]);
            let (ver, ticket) = read?;
            self.stats.remote_hits += 1;
            return Ok(Some(GpuReadHit {
                version: ver,
                location: HitLocation::RemotePeer {
                    node_id,
                    gdr: used_gdr,
                },
                ticket,
            }));
        }

        self.stats.misses += 1;
        Ok(None)
    }

    /// Location-transparent zero-copy RAII lease on a Host DRAM frame.
    /// Automatically warms from Local GPU / Local NVMe / Remote Peers if not yet in DRAM.
    pub fn lease_host(
        &mut self,
        key: ObjectKey,
    ) -> Result<Option<HostLeaseGuard<'_, 'a, T, E, P, R, RT>>, CacheError> {
        self.reap_completed_spills();
        let _ = self.poll_peers_nonblocking();

        let host_tier = self.engine.host_tier();
        let mut remote_frame = None;
        let location = if let Some(frame) = self.lookup_tier_fast(key, TierKind::HostDram, host_tier)
        {
            self.promote_donor_nvme_frame(key, frame);
            self.policy
                .eviction
                .on_access(TierKind::HostDram, key, frame);
            self.stats.dram_hits += 1;
            HitLocation::LocalDram
        } else if let Some(gpu_frame) = self
            .engine
            .device_tier()
            .and_then(|gt| self.lookup_tier_fast(key, TierKind::GpuVram, gt))
        {
            self.ensure_tier_space(TierKind::HostDram)?;
            let (_ver, dram_frame) = self.copy_hop_internal(gpu_frame, host_tier)?;
            self.index_insert(TierKind::HostDram, key, dram_frame);
            self.policy
                .eviction
                .on_access(TierKind::GpuVram, key, gpu_frame);
            self.policy
                .eviction
                .on_insert(TierKind::HostDram, key, dram_frame);
            self.stats.gpu_hits += 1;
            HitLocation::LocalGpu
        } else {
            if self.warm_host_from_nvme(key)?.is_some() {
                self.stats.nvme_hits += 1;
                HitLocation::LocalNvme
            } else if let Some((frame, node_id)) = self.fetch_from_peers(key)? {
                remote_frame = Some((key, TierKind::HostDram, frame));
                self.stats.remote_hits += 1;
                HitLocation::RemotePeer {
                    node_id,
                    gdr: false,
                }
            } else {
                self.stats.misses += 1;
                return Ok(None);
            }
        };

        let lease = self.engine.get_lease_host(
            Tracked(self.caps.instance.borrow()),
            Tracked(self.caps.shares.borrow_mut()),
            key,
        );
        self.reclaim_transient_remote_frames(remote_frame);
        let lease = lease.map_err(CacheError::Core)?;
        Ok(lease.map(|l| HostLeaseGuard::new(self, l, location)))
    }

    /// Location-transparent zero-copy RAII lease on a GPU HBM frame.
    /// Automatically promotes from Pinned DRAM / Local NVMe or pulls via GPUDirect RDMA
    /// from Remote Peers, avoiding any extra D2D copy when the caller can consume the
    /// cached HBM frame directly.
    pub fn lease_gpu(
        &mut self,
        key: ObjectKey,
    ) -> Result<Option<DeviceLeaseGuard<'_, 'a, T, E, P, R, RT>>, CacheError> {
        let gpu_tier = self
            .engine
            .device_tier()
            .ok_or(CacheError::Core(CoreError::UnsupportedTier))?;
        self.reap_completed_spills();
        let _ = self.poll_peers_nonblocking();

        let host_tier = self.engine.host_tier();
        let mut remote_frame = None;
        let location = if let Some(gpu_frame) =
            self.lookup_tier_fast(key, TierKind::GpuVram, gpu_tier)
        {
            self.policy
                .eviction
                .on_access(TierKind::GpuVram, key, gpu_frame);
            self.stats.gpu_hits += 1;
            HitLocation::LocalGpu
        } else if let Some(dram_frame) = self.lookup_tier_fast(key, TierKind::HostDram, host_tier) {
            self.promote_donor_nvme_frame(key, dram_frame);
            self.policy
                .eviction
                .on_access(TierKind::HostDram, key, dram_frame);
            let _ = self.try_promote_dram_to_gpu(key, dram_frame)?;
            self.stats.dram_hits += 1;
            HitLocation::LocalDram
        } else {
            if let Some(dram_frame) = self.warm_host_from_nvme(key)? {
                let _ = self.try_promote_dram_to_gpu(key, dram_frame)?;
                self.stats.nvme_hits += 1;
                HitLocation::LocalNvme
            } else if let Some((frame, node_id, used_gdr)) = self.fetch_from_peers_for_gpu(key)? {
                let gpu_frame = if used_gdr {
                    frame
                } else {
                    let promoted = self.try_promote_dram_to_gpu(key, frame);
                    self.reclaim_transient_remote_frames([(key, TierKind::HostDram, frame)]);
                    promoted?
                };
                remote_frame = Some((key, TierKind::GpuVram, gpu_frame));
                self.stats.remote_hits += 1;
                HitLocation::RemotePeer {
                    node_id,
                    gdr: used_gdr,
                }
            } else {
                self.stats.misses += 1;
                return Ok(None);
            }
        };

        let lease = self.engine.get_lease_gpu(
            Tracked(self.caps.instance.borrow()),
            Tracked(self.caps.shares.borrow_mut()),
            key,
        );
        self.reclaim_transient_remote_frames(remote_frame);
        let lease = lease.map_err(CacheError::Core)?;
        Ok(lease.map(|l| DeviceLeaseGuard::new(self, l, location)))
    }

    /// High-throughput zero-bounce batched read for GPU consumers (e.g., vLLM KVConnector).
    ///
    /// Processes `keys` in chunks bounded by active lease headroom (up to 128 per chunk):
    /// - Prefetches all NVMe-resident keys in the chunk concurrently via async `io_uring`
    ///   (`warm_host_from_nvme`, up to 64 in-flight) instead of serial QD=1 reads.
    /// - Pipelines remote RDMA / GPUDirect RDMA pulls concurrently across the chunk
    ///   (up to `min(window headroom, max_rd_atomic, tier capacity, 64)` in-flight per peer) while
    ///   serving inbound peer fetches full-duplex (including on-demand peer NVMe warming).
    /// - Acquires verified local leases (`DeviceLease` for HBM/GDR hits, `HostLease` for
    ///   CUDA-pinned DRAM/NVMe/Host-RDMA hits — zero HBM promotion/eviction write amplification!).
    /// - Invokes `on_hit(index, source)` for each hit so the caller can enqueue async
    ///   D2D / H2D copies onto a CUDA stream, then calls `on_flush()` ONCE per chunk
    ///   (single `cudaStreamSynchronize` / blocking event sync) before releasing all held
    ///   leases back to `CacheCore`.
    pub fn with_gpu_read_batch<FHit, FFlush>(
        &mut self,
        keys: &[ObjectKey],
        mut on_hit: FHit,
        mut on_flush: FFlush,
    ) -> Result<Vec<Option<ReadHit>>, CacheError>
    where
        FHit: FnMut(usize, BatchReadSource) -> Result<(), CacheError>,
        FFlush: FnMut() -> Result<(), CacheError>,
    {
        const CHUNK_SIZE: usize = 128;
        const NVME_PREFETCH_QD: usize = 64;

        let mut results: Vec<Option<ReadHit>> = vec![None; keys.len()];
        let gpu_tier = self.engine.device_tier();
        let gpu_cap = self.engine.device().map(|c| c.device_num_frames() as usize);
        let host_tier = self.engine.host_tier();
        let nvme_tier = self.engine.nvme_tier();
        let dram_cap = (self.engine.host().num_frames() as usize).max(1);

        let mut chunk_start = 0usize;
        while chunk_start < keys.len() {
            self.reap_completed_spills();
            let _ = self.poll_peers_nonblocking();

            // Dynamically respect CacheCore lease headroom and DRAM frame count.
            let free_leases = self.engine.core().free_lease_count();
            let lease_budget = if free_leases > 16 {
                free_leases - 8
            } else {
                free_leases.max(1)
            };
            let effective_chunk = CHUNK_SIZE.min(lease_budget).min(dram_cap);
            let mut chunk_end = (chunk_start + effective_chunk).min(keys.len());
            let mut chunk_keys = &keys[chunk_start..chunk_end];
            let mut chunk_len = chunk_keys.len();

            // Promote already-resident keys in this chunk to MRU before Phase 1/1.5 warms
            // so prefetching NVMe or remote keys never evicts DRAM/GPU hits in the same chunk.
            for &k in chunk_keys {
                if let Some(gt) = gpu_tier {
                    if let Some(gf) = self.lookup_tier_fast(k, TierKind::GpuVram, gt) {
                        self.policy.eviction.on_access(TierKind::GpuVram, k, gf);
                    }
                }
                if let Some(df) = self.lookup_tier_fast(k, TierKind::HostDram, host_tier) {
                    self.policy.eviction.on_access(TierKind::HostDram, k, df);
                }
            }

            // Phase 1: Parallel batched async io_uring NVMe prefetch for NVMe-only keys in this chunk
            // (deduplicated by ObjectKey + 2-hit promotion gate so 1st-hit NVMe reads reclaim DRAM
            // immediately after sync with zero write amplification).
            let mut from_nvme = vec![false; chunk_len];
            let mut transient_nvme = Vec::new();
            let mut promoted_nvme = false;
            if let Some(nt) = nvme_tier {
                let mut nvme_seen: HashSet<ObjectKey> = HashSet::new();
                let mut nvme_candidates: Vec<(usize, ObjectKey, FrameId)> = Vec::new();
                for (li, &k) in chunk_keys.iter().enumerate() {
                    if gpu_tier.is_some_and(|gt| {
                        self.lookup_tier_fast(k, TierKind::GpuVram, gt).is_some()
                    }) {
                        continue;
                    }
                    if self.lookup_tier_fast(k, TierKind::HostDram, host_tier).is_some() {
                        continue;
                    }
                    let _ = self.wait_pending_spill_for_key(k);
                    if self.lookup_tier_fast(k, TierKind::HostDram, host_tier).is_some() {
                        continue;
                    }
                    if let Some(nf) = self.lookup_tier_fast(k, TierKind::LocalNvme, nt) {
                        if nvme_seen.insert(k) {
                            nvme_candidates.push((li, k, nf));
                        }
                    }
                }

                if !nvme_candidates.is_empty() {
                    let (warmed, transient) =
                        self.warm_nvme_keys_parallel(&nvme_candidates, NVME_PREFETCH_QD);
                    if !warmed.is_empty() {
                        if warmed.len() > transient.len() {
                            promoted_nvme = true;
                        }
                        transient_nvme = transient;
                        let mut warmed_keys: HashSet<ObjectKey> =
                            HashSet::with_capacity(warmed.len());
                        for li in warmed {
                            warmed_keys.insert(chunk_keys[li]);
                        }
                        for (li, &k) in chunk_keys.iter().enumerate() {
                            if warmed_keys.contains(&k) {
                                from_nvme[li] = true;
                            }
                        }
                    }
                }
            }

            // Phase 1.5: Pipelined multi-window remote RDMA / GDR prefetch for chunk misses.
            let mut remote_hits: HashMap<ObjectKey, RemoteBatchHit> = HashMap::new();
            if !self.peer_metas.is_empty() {
                let mut remote_candidates: Vec<(usize, ObjectKey)> = Vec::new();
                for (li, &k) in chunk_keys.iter().enumerate() {
                    if gpu_tier.is_some_and(|gt| {
                        self.lookup_tier_fast(k, TierKind::GpuVram, gt).is_some()
                    }) {
                        continue;
                    }
                    if self.lookup_tier_fast(k, TierKind::HostDram, host_tier).is_some() {
                        continue;
                    }
                    remote_candidates.push((li, k));
                }
                if !remote_candidates.is_empty() {
                    let has_gdr_peer = gpu_tier.is_some()
                        && self.peer_metas.iter().any(|m| {
                            m.supports_gdr && self.policy.routing.prefer_gdr(DataDomain::Gpu, m)
                        });
                    if has_gdr_peer {
                        let gdr_cap = gpu_cap.unwrap_or(1).max(1);
                        let mut uniq_remote: HashSet<ObjectKey> = HashSet::new();
                        let mut limit_len = chunk_len;
                        for &(li, k) in &remote_candidates {
                            if !uniq_remote.contains(&k) {
                                if uniq_remote.len() >= gdr_cap {
                                    limit_len = li.max(1);
                                    break;
                                }
                                uniq_remote.insert(k);
                            }
                        }
                        if limit_len < chunk_len {
                            chunk_end = chunk_start + limit_len;
                            chunk_keys = &keys[chunk_start..chunk_end];
                            chunk_len = limit_len;
                            from_nvme.truncate(limit_len);
                            remote_candidates.retain(|&(li, _)| li < limit_len);
                        }
                    }
                    remote_hits = self.prefetch_remote_batch_for_gpu(&remote_candidates);
                }
            }

            let retain_remote = self.policy.tiering.retain_remote_fetches();
            let transient_remote = if retain_remote {
                Vec::new()
            } else {
                remote_hits
                    .iter()
                    .map(|(&key, hit)| (key, hit.dst_kind, hit.frame))
                    .collect()
            };

            // Phase 2: Acquire verified leases across chunk and enqueue async copies.
            let mut held: Vec<(ReadLeaseHandle, Tracked<ShareCap>)> =
                Vec::with_capacity(chunk_len);
            let mut callback_err: Option<CacheError> = None;
            let mut remote_nvme_warm_hits = 0;

            for (li, &k) in chunk_keys.iter().enumerate() {
                let gi = chunk_start + li;
                if li > 0 && li % 16 == 0 {
                    let _ = self.poll_peers_nonblocking_inner(false);
                }

                let remote_meta = remote_hits.get(&k).copied();

                // 2a. Local GPU HBM hit (or freshly pulled GDR hit) -> 1-hop D2D
                if let Some(gt) = gpu_tier {
                    if let Some(gf) = self.lookup_tier_fast(k, TierKind::GpuVram, gt) {
                        if let Ok(Some(lease)) = self.engine.get_lease_gpu(
                            Tracked(self.caps.instance.borrow()),
                            Tracked(self.caps.shares.borrow_mut()),
                            k,
                        ) {
                            let ver = lease.version;
                            let addr_opt = RT::device_frame_addr(&self.engine, lease.frame);
                            held.push((lease.handle, lease.cap));
                            if let Some(addr) = addr_opt {
                                let loc = match remote_meta {
                                    Some(RemoteBatchHit { node_id, gdr: true, donor_nvme_warmed, .. }) => {
                                        remote_nvme_warm_hits += u64::from(donor_nvme_warmed);
                                        self.stats.remote_hits += 1;
                                        HitLocation::RemotePeer { node_id, gdr: true }
                                    }
                                    _ => {
                                        self.policy.eviction.on_access(TierKind::GpuVram, k, gf);
                                        self.stats.gpu_hits += 1;
                                        HitLocation::LocalGpu
                                    }
                                };
                                if let Err(e) = on_hit(gi, BatchReadSource::GpuDevice(addr)) {
                                    callback_err = Some(e);
                                    break;
                                }
                                results[gi] = Some(ReadHit {
                                    version: ver,
                                    location: loc,
                                });
                                continue;
                            }
                        }
                    }
                }

                // 2b. Local Pinned Host DRAM hit (or freshly warmed NVMe / Host-RDMA hit) -> 1-hop H2D
                if let Some(df) = self.lookup_tier_fast(k, TierKind::HostDram, host_tier) {
                    if let Ok(Some(lease)) = self.engine.get_lease_host(
                        Tracked(self.caps.instance.borrow()),
                        Tracked(self.caps.shares.borrow_mut()),
                        k,
                    ) {
                        let ver = lease.version;
                        let addr = lease.slice.addr();
                        held.push((lease.handle, lease.cap));
                        self.promote_donor_nvme_frame(k, lease.handle.frame());
                        let loc = match remote_meta {
                            Some(RemoteBatchHit { node_id, gdr, donor_nvme_warmed, .. }) => {
                                remote_nvme_warm_hits += u64::from(donor_nvme_warmed);
                                self.stats.remote_hits += 1;
                                HitLocation::RemotePeer { node_id, gdr }
                            }
                            _ if from_nvme[li] => {
                                self.stats.nvme_hits += 1;
                                HitLocation::LocalNvme
                            }
                            _ => {
                                self.policy.eviction.on_access(TierKind::HostDram, k, df);
                                self.stats.dram_hits += 1;
                                HitLocation::LocalDram
                            }
                        };
                        if let Err(e) = on_hit(gi, self.batch_host_source(addr)) {
                            callback_err = Some(e);
                            break;
                        }
                        results[gi] = Some(ReadHit {
                            version: ver,
                            location: loc,
                        });
                        continue;
                    }
                }

                self.stats.misses += 1;
            }

            // Phase 3: Single stream synchronize while all leases are held, then release all
            // and reclaim 1st-hit transient NVMe DRAM frames (0 NVMe write amplification).
            let flush_res = if !held.is_empty() {
                on_flush()
            } else {
                Ok(())
            };
            self.finish_gpu_read_chunk(held, transient_nvme, transient_remote);
            if let Some(e) = callback_err {
                return Err(e);
            }
            flush_res?;
            self.stats.remote_nvme_warm_hits += remote_nvme_warm_hits;

            if promoted_nvme || (retain_remote && !remote_hits.is_empty()) {
                let _ = self.kick_async_spills();
            }
            let _ = self.poll_peers_nonblocking();
            chunk_start = chunk_end;
        }

        Ok(results)
    }

    /// Double-buffered pipelined zero-bounce batched read for GPU consumers (e.g., vLLM KVConnector).
    ///
    /// Keeps up to **2 chunks** leased concurrently (`slot = 0 | 1`) so chunk `k`'s NVMe `io_uring`
    /// prefetch, remote RDMA pulls, lease acquisition, and DMA descriptor assembly overlap
    /// completely with chunk `k-1`'s asynchronous GPU Copy Engine H2D/D2D DMA:
    /// - Calls `on_chunk_emit(slot, &entries)` to enqueue chunk `k`'s DMA batch on `slot` (0 or 1)
    ///   and record a non-blocking GPU event.
    /// - Calls `on_chunk_sync(prev_slot)` to wait for the previously emitted slot's GPU event,
    ///   immediately releasing `prev_slot`'s verified leases and reclaiming 1st-hit transient NVMe
    ///   DRAM frames before `prev_slot` can ever be reused.
    /// - Calls `on_chunk_sync(slot)` after an emit error so the caller can drain partially queued DMA.
    /// - Guarantees zero leaked leases on every error or early-exit path.
    pub fn with_gpu_read_batch_pipelined<FEmit, FWait>(
        &mut self,
        keys: &[ObjectKey],
        mut on_chunk_emit: FEmit,
        mut on_chunk_sync: FWait,
    ) -> Result<Vec<Option<ReadHit>>, CacheError>
    where
        FEmit: FnMut(usize, &[(usize, BatchReadSource)]) -> Result<(), CacheError>,
        FWait: FnMut(usize) -> Result<(), CacheError>,
    {
        const PIPELINED_CHUNK_MAX: usize = 96;
        const NVME_PREFETCH_QD: usize = 64;

        let mut results: Vec<Option<ReadHit>> = vec![None; keys.len()];
        if keys.is_empty() {
            return Ok(results);
        }

        let gpu_tier = self.engine.device_tier();
        let gpu_cap = self.engine.device().map(|c| c.device_num_frames() as usize);
        let host_tier = self.engine.host_tier();
        let nvme_tier = self.engine.nvme_tier();
        let dram_cap = (self.engine.host().num_frames() as usize).max(1);
        let half_dram = (dram_cap / 2).max(1);

        let mut active_prev: Option<ActiveReadChunk> = None;
        let mut next_slot: usize = 0;
        let mut chunk_start = 0usize;

        while chunk_start < keys.len() {
            // If DRAM or lease headroom is too tight for 2 simultaneous chunks, drain prev first.
            if active_prev.is_some()
                && (dram_cap < 2 || self.engine.core().free_lease_count() < 4)
            {
                if let Some(prev) = active_prev.take() {
                    let sync_res = on_chunk_sync(prev.slot);
                    if sync_res.is_ok() {
                        self.stats.remote_nvme_warm_hits += prev.remote_nvme_warm_hits;
                    }
                    self.finish_gpu_read_chunk(prev.held, prev.transient_nvme, prev.transient_remote);
                    sync_res?;
                }
            }

            self.reap_completed_spills();
            let _ = self.poll_peers_nonblocking();

            // Size chunk so 2 concurrent chunks fit cleanly inside CacheCore lease & DRAM budgets.
            let free_leases = self.engine.core().free_lease_count();
            let lease_budget = if active_prev.is_none() {
                let usable = if free_leases > 16 {
                    free_leases - 8
                } else {
                    free_leases.max(1)
                };
                (usable / 2).max(1)
            } else if free_leases > 12 {
                free_leases - 8
            } else {
                free_leases.max(1)
            };
            let effective_chunk = PIPELINED_CHUNK_MAX
                .min(lease_budget)
                .min(half_dram)
                .max(1);
            let mut chunk_end = (chunk_start + effective_chunk).min(keys.len());
            let mut chunk_keys = &keys[chunk_start..chunk_end];
            let mut chunk_len = chunk_keys.len();

            // Promote already-resident keys in this chunk to MRU before warming.
            for &k in chunk_keys {
                if let Some(gt) = gpu_tier {
                    if let Some(gf) = self.lookup_tier_fast(k, TierKind::GpuVram, gt) {
                        self.policy.eviction.on_access(TierKind::GpuVram, k, gf);
                    }
                }
                if let Some(df) = self.lookup_tier_fast(k, TierKind::HostDram, host_tier) {
                    self.policy.eviction.on_access(TierKind::HostDram, k, df);
                }
            }

            // Phase 1: Parallel batched async io_uring NVMe prefetch (overlapping with prev DMA!).
            let mut from_nvme = vec![false; chunk_len];
            let mut transient_nvme = Vec::new();
            let mut promoted_nvme = false;
            if let Some(nt) = nvme_tier {
                let mut nvme_seen: HashSet<ObjectKey> = HashSet::new();
                let mut nvme_candidates: Vec<(usize, ObjectKey, FrameId)> = Vec::new();
                for (li, &k) in chunk_keys.iter().enumerate() {
                    if gpu_tier.is_some_and(|gt| {
                        self.lookup_tier_fast(k, TierKind::GpuVram, gt).is_some()
                    }) {
                        continue;
                    }
                    if self.lookup_tier_fast(k, TierKind::HostDram, host_tier).is_some() {
                        continue;
                    }
                    let _ = self.wait_pending_spill_for_key(k);
                    if self.lookup_tier_fast(k, TierKind::HostDram, host_tier).is_some() {
                        continue;
                    }
                    if let Some(nf) = self.lookup_tier_fast(k, TierKind::LocalNvme, nt) {
                        if nvme_seen.insert(k) {
                            nvme_candidates.push((li, k, nf));
                        }
                    }
                }

                if !nvme_candidates.is_empty() {
                    let (warmed, transient) =
                        self.warm_nvme_keys_parallel(&nvme_candidates, NVME_PREFETCH_QD);
                    if !warmed.is_empty() {
                        if warmed.len() > transient.len() {
                            promoted_nvme = true;
                        }
                        transient_nvme = transient;
                        let mut warmed_keys: HashSet<ObjectKey> =
                            HashSet::with_capacity(warmed.len());
                        for li in warmed {
                            warmed_keys.insert(chunk_keys[li]);
                        }
                        for (li, &k) in chunk_keys.iter().enumerate() {
                            if warmed_keys.contains(&k) {
                                from_nvme[li] = true;
                            }
                        }
                    }
                }
            }

            // Phase 1.5: Pipelined remote RDMA / GDR prefetch (overlapping with prev DMA!).
            let mut remote_hits: HashMap<ObjectKey, RemoteBatchHit> = HashMap::new();
            if !self.peer_metas.is_empty() {
                let mut remote_candidates: Vec<(usize, ObjectKey)> = Vec::new();
                for (li, &k) in chunk_keys.iter().enumerate() {
                    if gpu_tier.is_some_and(|gt| {
                        self.lookup_tier_fast(k, TierKind::GpuVram, gt).is_some()
                    }) {
                        continue;
                    }
                    if self.lookup_tier_fast(k, TierKind::HostDram, host_tier).is_some() {
                        continue;
                    }
                    remote_candidates.push((li, k));
                }
                if !remote_candidates.is_empty() {
                    let has_gdr_peer = gpu_tier.is_some()
                        && self.peer_metas.iter().any(|m| {
                            m.supports_gdr && self.policy.routing.prefer_gdr(DataDomain::Gpu, m)
                        });
                    if has_gdr_peer {
                        let gdr_cap = (gpu_cap.unwrap_or(1) / 2).max(1);
                        let mut uniq_remote: HashSet<ObjectKey> = HashSet::new();
                        let mut limit_len = chunk_len;
                        for &(li, k) in &remote_candidates {
                            if !uniq_remote.contains(&k) {
                                if uniq_remote.len() >= gdr_cap {
                                    limit_len = li.max(1);
                                    break;
                                }
                                uniq_remote.insert(k);
                            }
                        }
                        if limit_len < chunk_len {
                            chunk_end = chunk_start + limit_len;
                            chunk_keys = &keys[chunk_start..chunk_end];
                            chunk_len = limit_len;
                            from_nvme.truncate(limit_len);
                            remote_candidates.retain(|&(li, _)| li < limit_len);
                        }
                    }
                    remote_hits = self.prefetch_remote_batch_for_gpu(&remote_candidates);
                }
            }

            let retain_remote = self.policy.tiering.retain_remote_fetches();
            let transient_remote = if retain_remote {
                Vec::new()
            } else {
                remote_hits
                    .iter()
                    .map(|(&key, hit)| (key, hit.dst_kind, hit.frame))
                    .collect()
            };

            // Phase 2: Acquire verified leases for chunk `k` and build `(key_idx, BatchReadSource)` slice.
            let mut held: Vec<(ReadLeaseHandle, Tracked<ShareCap>)> =
                Vec::with_capacity(chunk_len);
            let mut chunk_entries: Vec<(usize, BatchReadSource)> = Vec::with_capacity(chunk_len);
            let mut remote_nvme_warm_hits = 0;

            for (li, &k) in chunk_keys.iter().enumerate() {
                let gi = chunk_start + li;
                if li > 0 && li % 16 == 0 {
                    let _ = self.poll_peers_nonblocking_inner(false);
                }

                let remote_meta = remote_hits.get(&k).copied();

                // 2a. Local GPU HBM hit (or freshly pulled GDR hit) -> 1-hop D2D
                if let Some(gt) = gpu_tier {
                    if let Some(gf) = self.lookup_tier_fast(k, TierKind::GpuVram, gt) {
                        if let Ok(Some(lease)) = self.engine.get_lease_gpu(
                            Tracked(self.caps.instance.borrow()),
                            Tracked(self.caps.shares.borrow_mut()),
                            k,
                        ) {
                            let ver = lease.version;
                            let addr_opt = RT::device_frame_addr(&self.engine, lease.frame);
                            held.push((lease.handle, lease.cap));
                            if let Some(addr) = addr_opt {
                                let loc = match remote_meta {
                                    Some(RemoteBatchHit { node_id, gdr: true, donor_nvme_warmed, .. }) => {
                                        remote_nvme_warm_hits += u64::from(donor_nvme_warmed);
                                        self.stats.remote_hits += 1;
                                        HitLocation::RemotePeer { node_id, gdr: true }
                                    }
                                    _ => {
                                        self.policy.eviction.on_access(TierKind::GpuVram, k, gf);
                                        self.stats.gpu_hits += 1;
                                        HitLocation::LocalGpu
                                    }
                                };
                                chunk_entries.push((gi, BatchReadSource::GpuDevice(addr)));
                                results[gi] = Some(ReadHit {
                                    version: ver,
                                    location: loc,
                                });
                                continue;
                            }
                        }
                    }
                }

                // 2b. Local Pinned Host DRAM hit (or freshly warmed NVMe / Host-RDMA hit) -> 1-hop H2D
                if let Some(df) = self.lookup_tier_fast(k, TierKind::HostDram, host_tier) {
                    if let Ok(Some(lease)) = self.engine.get_lease_host(
                        Tracked(self.caps.instance.borrow()),
                        Tracked(self.caps.shares.borrow_mut()),
                        k,
                    ) {
                        let ver = lease.version;
                        let addr = lease.slice.addr();
                        held.push((lease.handle, lease.cap));
                        self.promote_donor_nvme_frame(k, lease.handle.frame());
                        let loc = match remote_meta {
                            Some(RemoteBatchHit { node_id, gdr, donor_nvme_warmed, .. }) => {
                                remote_nvme_warm_hits += u64::from(donor_nvme_warmed);
                                self.stats.remote_hits += 1;
                                HitLocation::RemotePeer { node_id, gdr }
                            }
                            _ if from_nvme[li] => {
                                self.stats.nvme_hits += 1;
                                HitLocation::LocalNvme
                            }
                            _ => {
                                self.policy.eviction.on_access(TierKind::HostDram, k, df);
                                self.stats.dram_hits += 1;
                                HitLocation::LocalDram
                            }
                        };
                        chunk_entries.push((gi, self.batch_host_source(addr)));
                        results[gi] = Some(ReadHit {
                            version: ver,
                            location: loc,
                        });
                        continue;
                    }
                }

                self.stats.misses += 1;
            }

            // Phase 3: Double-buffered emit-then-sync-prev so GPU Copy Engine runs back-to-back
            // with zero inter-chunk bubble, and `prev.slot` is always synced before reuse.
            if !chunk_entries.is_empty() {
                let slot = next_slot;
                if let Err(e) = on_chunk_emit(slot, &chunk_entries) {
                    let _ = on_chunk_sync(slot);
                    if let Some(prev) = active_prev.take() {
                        if on_chunk_sync(prev.slot).is_ok() {
                            self.stats.remote_nvme_warm_hits += prev.remote_nvme_warm_hits;
                        }
                        self.finish_gpu_read_chunk(prev.held, prev.transient_nvme, prev.transient_remote);
                    }
                    self.finish_gpu_read_chunk(held, transient_nvme, transient_remote);
                    return Err(e);
                }

                if let Some(prev) = active_prev.take() {
                    let sync_res = on_chunk_sync(prev.slot);
                    if sync_res.is_ok() {
                        self.stats.remote_nvme_warm_hits += prev.remote_nvme_warm_hits;
                    }
                    self.finish_gpu_read_chunk(prev.held, prev.transient_nvme, prev.transient_remote);
                    if let Err(e) = sync_res {
                        let _ = on_chunk_sync(slot);
                        self.finish_gpu_read_chunk(held, transient_nvme, transient_remote);
                        return Err(e);
                    }
                }

                active_prev = Some(ActiveReadChunk {
                    slot,
                    held,
                    transient_nvme,
                    transient_remote,
                    remote_nvme_warm_hits,
                });
                next_slot ^= 1;
            } else {
                // Chunk had 0 hits: release any defensive handles/transient frames without touching active_prev.
                self.finish_gpu_read_chunk(held, transient_nvme, transient_remote);
            }

            if promoted_nvme || (retain_remote && !remote_hits.is_empty()) {
                let _ = self.kick_async_spills();
            }
            let _ = self.poll_peers_nonblocking();
            chunk_start = chunk_end;
        }

        // Drain the final in-flight slot before returning.
        if let Some(last) = active_prev.take() {
            let sync_res = on_chunk_sync(last.slot);
            self.finish_gpu_read_chunk(last.held, last.transient_nvme, last.transient_remote);
            sync_res?;
            self.stats.remote_nvme_warm_hits += last.remote_nvme_warm_hits;
        }
        let _ = self.poll_peers_nonblocking();

        Ok(results)
    }

    /// Write directly into reserved Host DRAM frames, which can be pinned for DMA.
    ///
    /// `on_frame` receives the key index and the address of a frame to fill completely.
    /// `on_flush` runs once per chunk with reservations and must drain all writes before
    /// returning, including on error. Destinations are valid through that flush. Existing
    /// local replicas and duplicate keys are skipped. Returns the contiguous resident prefix.
    pub fn with_host_write_batch<FFrame, FFlush>(
        &mut self,
        keys: &[ObjectKey],
        mut on_frame: FFrame,
        mut on_flush: FFlush,
    ) -> Result<usize, CacheError>
    where
        FFrame: FnMut(usize, usize) -> Result<(), CacheError>,
        FFlush: FnMut() -> Result<(), CacheError>,
    {
        const WRITE_CHUNK_SIZE: usize = 64;

        let host_tier = self.engine.host_tier();
        let chunk_size = WRITE_CHUNK_SIZE.min(self.engine.host().num_frames() as usize).max(1);
        let mut verified = 0;
        while verified < keys.len() {
            let end = verified.saturating_add(chunk_size).min(keys.len());
            self.reap_completed_spills();
            let _ = self.kick_async_spills();
            let _ = self.poll_peers_nonblocking();

            let mut reserved = Vec::with_capacity(end - verified);
            let mut seen = HashSet::with_capacity(end - verified);
            let prepared = (|| {
                for (relative, &key) in keys[verified..end].iter().enumerate() {
                    if !seen.insert(key) {
                        continue;
                    }
                    if self.contains_local(key).is_some() {
                        if let Some(frame) = self.lookup_tier_fast(key, TierKind::HostDram, host_tier) {
                            self.policy.eviction.on_access(TierKind::HostDram, key, frame);
                        }
                        continue;
                    }
                    self.wait_pending_spill_for_key(key)?;
                    if self.contains_local(key).is_some() {
                        continue;
                    }
                    self.stats.put_attempts += 1;
                    self.ensure_tier_space(TierKind::HostDram)?;
                    let reservation = self.engine.begin_host_write(key).map_err(CacheError::Core)?;
                    let addr = reservation.host_addr();
                    reserved.push((key, reservation));
                    on_frame(verified + relative, addr)?;
                }
                Ok::<(), CacheError>(())
            })();
            let flushed = if reserved.is_empty() {
                Ok(())
            } else {
                on_flush()
            };
            if let Err(err) = prepared.and(flushed) {
                for (_, reservation) in reserved {
                    self.engine.abort_host_write(reservation);
                }
                return Err(err);
            }

            let mut reserved = reserved.into_iter();
            while let Some((key, reservation)) = reserved.next() {
                let frame = match self.engine.commit_host_write(
                    Tracked(self.caps.instance.borrow()),
                    reservation,
                ) {
                    Ok((_, frame)) => frame,
                    Err(err) => {
                        for (_, remaining) in reserved {
                            self.engine.abort_host_write(remaining);
                        }
                        return Err(CacheError::Core(err));
                    }
                };
                self.index_insert(TierKind::HostDram, key, frame);
                self.policy.eviction.on_insert(TierKind::HostDram, key, frame);
                self.stats.puts += 1;
            }
            self.kick_async_spills()?;
            while verified < end && self.contains_local(keys[verified]).is_some() {
                verified += 1;
            }
            if verified < end {
                break;
            }
        }
        Ok(verified)
    }

    /// Explicitly evict `key` from a specific local tier (with optional cascade demotion
    /// disabled — purely removes that tier's replica through verified peer/lease fencing).
    pub fn evict_from_tier(&mut self, key: ObjectKey, tier: TierKind) -> Result<bool, CacheError> {
        let Some(tid) = self.tier_id_for(tier) else {
            return Ok(false);
        };
        let Some(frame) = self.lookup_tier_fast(key, tier, tid) else {
            return Ok(false);
        };
        if tier == TierKind::GpuVram && self.hbm_null.is_some() && self.frame_has_active_leases(frame) {
            return Ok(false);
        }
        if tier == TierKind::LocalNvme {
            if let Some(df) = self.lookup_tier_fast(key, TierKind::HostDram, self.engine.host_tier()) {
                self.promote_donor_nvme_frame(key, df);
            }
        }
        let _ = self.drain_victim(frame);
        let _ = self.reclaim_draining(tid, 16);
        self.remove_evicted_frame(key, tier, frame);
        Ok(true)
    }

    /// Manually spill a DRAM key to NVMe and evict its DRAM replica (useful for
    /// deterministic tier placement or testing).
    pub fn spill_key_to_nvme(&mut self, key: ObjectKey) -> Result<bool, CacheError> {
        let Some(_nvme_tier) = self.engine.nvme_tier() else {
            return Err(CacheError::Core(CoreError::UnsupportedTier));
        };
        let host_tier = self.engine.host_tier();
        let Some(dram_frame) = self.lookup_tier_fast(key, TierKind::HostDram, host_tier) else {
            return Ok(false);
        };
        if self.transient_remote_frames.contains(&dram_frame) {
            return Ok(false);
        }
        if self.donor_frame_is_serving(key, dram_frame) {
            return Ok(false);
        }
        if self.try_drop_transient_victim(key, TierKind::HostDram, host_tier, dram_frame)? {
            return Ok(true);
        }
        self.ensure_tier_space(TierKind::LocalNvme)?;
        let _ = self.submit_staged_nvme();
        let nvme_frame = self
            .engine
            .spill_host_to_nvme_sync(
                Tracked(self.caps.instance.borrow()),
                Tracked(self.caps.shares.borrow_mut()),
                key,
            )
            .map_err(CacheError::Core)?;
        self.stats.nvme_spills += 1;
        self.index_insert(TierKind::LocalNvme, key, nvme_frame);
        self.policy
            .eviction
            .on_insert(TierKind::LocalNvme, key, nvme_frame);
        let _ = self.drain_victim(dram_frame);
        let _ = self.reclaim_draining(host_tier, 16);
        self.remove_evicted_frame(key, TierKind::HostDram, dram_frame);
        Ok(true)
    }

    /// Non-blocking progress sweep across peer RDMA requests, async NVMe spills,
    /// and draining-frame reclamation.
    pub fn poll(&mut self) -> Result<PollSummary, CacheError> {
        let mut summary = PollSummary::default();
        summary.nvme_spills_retired = self.reap_completed_spills();
        let peer_progress = self.poll_peers_nonblocking();
        if self.peer_metas.is_empty() {
            self.reclaim_completed_donor_nvme_frames();
        }
        self.reclaim_transient_remote_frames([]);
        let p = peer_progress?;
        summary.peer_cq_processed = p.cq_processed;
        summary.peer_grants_completed = p.grants_completed;
        summary.peer_windows_replenished = p.windows_replenished;
        let host = self.engine.host_tier();
        let free_before = self.engine.core().tier_ready_count(host).unwrap_or(0);
        summary.reclaimed_frames = self.engine.reclaim_all_draining();
        self.stats.dram_reclaims +=
            self.engine.core().tier_ready_count(host).unwrap_or(0).saturating_sub(free_before) as u64;
        Ok(summary)
    }

    /// Wait for submitted background I/O to retire, keeping peer sessions open.
    pub fn drain_background_io(&mut self) {
        let _ = self.submit_staged_nvme();
        while !self.pending_spills.is_empty() || !self.pending_peer_nvme_fetches.is_empty() {
            let _ = self.poll_peers_nonblocking_inner(false);
            let reaped_spills = self.reap_completed_spills();
            let reaped_peer = self.reap_completed_peer_nvme_fetches();
            if reaped_spills == 0 && reaped_peer == 0 {
                let _ = self.submit_staged_nvme();
                let _ = self
                    .engine
                    .wait_nvme_completion(Tracked(self.caps.instance.borrow()));
                let _ = self.reap_completed_spills();
                let _ = self.reap_completed_peer_nvme_fetches();
            }
        }
    }


    /// Retire background I/O and cleanly shut down all RDMA peer sessions.
    pub fn shutdown(&mut self) -> Result<(), CacheError> {
        self.deferred_peer_fetches.clear();
        self.deferred_peer_nvme_fetches.clear();
        self.drain_background_io();
        for peer_idx in 0..self.write_peers.len() {
            if self.write_peers[peer_idx].as_ref().is_some_and(|peer| !peer.active_write_grants.is_empty()) {
                let _ = self.revoke_active_write_grants(peer_idx, true);
            }
        }
        if !self.peer_metas.is_empty() {
            self.engine
                .shutdown_all_peers(Tracked(self.caps.instance.borrow()))
                .map_err(CacheError::Core)?;
        }
        Ok(())
    }

    fn push_source(
        &mut self, key: ObjectKey, mode: PushMode, has_gpu_mr: bool,
    ) -> Result<Option<(WriteTarget, TierId)>, CacheError> {
        let host = self.engine.host_tier();
        let dram = self.engine.lookup_tier(key, host);
        let gpu = self.engine.device_tier();
        let hbm = gpu.and_then(|tier| self.engine.lookup_tier(key, tier));
        if mode != PushMode::Dram && has_gpu_mr && let Some(tier) = gpu {
            if hbm.is_some() {
                return Ok(Some((WriteTarget::GpuGdr, tier)));
            }
            if mode == PushMode::Gdr && let Some((frame, _)) = dram {
                self.try_promote_dram_to_gpu(key, frame)?;
                return Ok(Some((WriteTarget::GpuGdr, tier)));
            }
        }
        if mode == PushMode::Gdr {
            return Ok(None);
        }
        if dram.is_none() {
            let Some((frame, _)) = hbm else { return Ok(None) };
            self.ensure_tier_space(TierKind::HostDram)?;
            let (_, host_frame) = self.copy_hop_internal(frame, host)?;
            self.index_insert(TierKind::HostDram, key, host_frame);
            self.policy.eviction.on_insert(TierKind::HostDram, key, host_frame);
        }
        Ok(Some((WriteTarget::Host, host)))
    }

    /// Push a resident frame and wait for Decode publication after LOCAL_INV.
    pub fn push_to_peer(
        &mut self, peer_idx: usize, key: ObjectKey, mode: PushMode,
    ) -> Result<bool, CacheError> {
        self.push_one(peer_idx, key, mode, true)
    }

    fn push_one(
        &mut self, peer_idx: usize, key: ObjectKey, mode: PushMode, wait_published: bool,
    ) -> Result<bool, CacheError> {
        let Some(peer) = self.write_peers.get(peer_idx).and_then(Option::as_ref) else {
            return Err(CoreError::InvalidArgument.into());
        };
        if peer.failed {
            return Err(CoreError::WouldConflict.into());
        }
        let has_gpu_mr = self.peer_metas[peer_idx].supports_gdr;
        let Some((source, tier)) = self.push_source(key, mode, has_gpu_mr)? else {
            return Ok(false);
        };
        let Some((_, version)) = self.engine.lookup_tier(key, tier) else {
            return Ok(false);
        };
        let peer = self.write_peers[peer_idx].as_mut().unwrap();
        let request_id = mode.request_id(peer.next_request_id)?;
        peer.next_request_id += 1;
        let published_id = PUSH_PUBLISHED | (request_id & PUSH_SEQUENCE_MASK);
        self.engine.send_write_control_to(
            peer_idx,
            &mut peer.channel,
            ControlPayload::PushRequest {
                request_id,
                key,
                version,
            },
            Tracked(self.caps.instance.borrow()),
        )?;
        peer.waiting_request = Some(request_id);
        let result = (|| {
            let deadline = Instant::now() + Duration::from_secs(2);
            let mut written = false;
            loop {
                self.poll_peers_nonblocking()?;
                let peer = self.write_peers[peer_idx].as_mut().unwrap();
                if peer.failed {
                    return Err(CoreError::WouldConflict.into());
                }
                if let Some(pending) =
                    pop_matching(&mut peer.pending_inbound_write_grants, |pending| {
                        pending.meta.request_id == request_id
                    })
                {
                    let frame = self.engine.lookup_tier(key, tier)
                        .filter(|(_, current)| *current == version)
                        .map(|(frame, _)| frame);
                    if let Some(frame) = frame.filter(|_| {
                        pending.meta.key == key
                            && pending.meta.version == version
                            && pending.meta.frame_size == self.frame_size as u64
                            && !peer.reconnecting
                            && peer.qp.is_ready_to_send()
                            && peer.qp.effective_max_rd_atomic_exec() != 0
                    }) {
                        let result = match source {
                            WriteTarget::Host => self.engine.push_host_frame_to_peer(
                                peer_idx,
                                &mut peer.channel,
                                &mut peer.qp,
                                &mut peer.cq,
                                &peer.slab,
                                frame,
                                pending.grant,
                                &peer.flush_mr.as_slice(),
                                None,
                                Tracked(peer.flush_token.borrow_mut()),
                                Tracked(self.caps.shares.borrow_mut()),
                                Tracked(self.caps.instance.borrow()),
                            ),
                            WriteTarget::GpuGdr => self.engine.push_frame_to_peer(
                                peer_idx,
                                source,
                                &mut peer.channel,
                                &mut peer.qp,
                                &mut peer.cq,
                                frame,
                                pending.grant,
                                &peer.flush_mr.as_slice(),
                                None,
                                Tracked(peer.flush_token.borrow_mut()),
                                Tracked(self.caps.shares.borrow_mut()),
                                Tracked(self.caps.instance.borrow()),
                            ),
                        };
                        if let Err(error) = result {
                            if peer.cq.in_flight_count() != 0 || peer.channel.is_closed() {
                                peer.failed = true;
                            } else if matches!(
                                error,
                                CoreError::Backend {
                                    kind: BACKEND_RDMA,
                                    ..
                                }
                            ) {
                                self.start_write_reconnect(peer_idx, false)?;
                            }
                            return Err(error.into());
                        }
                        self.stats.rdma_writes += 1;
                        if !wait_published {
                            return Ok(true);
                        }
                        written = true;
                        continue;
                    }
                    self.engine.abort_inbound_write_grant_on_peer(
                        peer_idx,
                        &mut peer.channel,
                        pending.grant,
                    )?;
                    return Ok(false);
                }
                if written && pop_matching(&mut peer.pending_push_notices, |id| *id == published_id).is_some() {
                    return Ok(true);
                }
                if pop_matching(&mut peer.pending_push_notices, |id| *id == request_id).is_some() {
                    return Ok(false);
                }
                if Instant::now() >= deadline {
                    return Ok(false);
                }
                std::thread::yield_now();
            }
        })();
        let peer = self.write_peers[peer_idx].as_mut().unwrap();
        peer.waiting_request = None;
        peer.pending_push_notices.retain(|id| *id != request_id && *id != published_id);
        if let Some(pending) = pop_matching(&mut peer.pending_inbound_write_grants, |grant| {
            grant.meta.request_id == request_id
        }) {
            self.engine.abort_inbound_write_grant_on_peer(
                peer_idx,
                &mut peer.channel,
                pending.grant,
            )?;
        }
        result
    }

    /// Count frames successfully delivered over the selected peer's write QP.
    pub fn push_batch_to_peer(
        &mut self,
        peer_idx: usize,
        keys: &[ObjectKey],
        mode: PushMode,
    ) -> Result<usize, CacheError> {
        let mut pushed = 0;
        for &key in keys {
            pushed += usize::from(self.push_to_peer(peer_idx, key, mode)?);
        }
        Ok(pushed)
    }

    pub(crate) fn push_dram_batch_legacy(
        &mut self,
        peer_idx: usize,
        keys: &[ObjectKey],
    ) -> Result<usize, CacheError> {
        let mut pushed = 0;
        for &key in keys {
            pushed += usize::from(self.push_one(peer_idx, key, PushMode::Dram, false)?);
        }
        Ok(pushed)
    }

    pub fn revoke_active_write_grants(
        &mut self,
        peer_idx: usize,
        unilateral_only: bool,
    ) -> Result<(usize, usize), CacheError> {
        let Some(peer) = self.write_peers.get_mut(peer_idx).and_then(Option::as_mut) else {
            return Err(CoreError::InvalidArgument.into());
        };
        let Some(grant_tag) = peer
            .active_write_grants
            .first()
            .map(|grant| grant.grant_tag)
        else {
            return Ok((0, 0));
        };
        peer.revoking = true;
        let result = (|| {
            if !unilateral_only {
                let peer = self.write_peers[peer_idx].as_mut().unwrap();
                let sent = self.engine.send_write_control_to(
                    peer_idx,
                    &mut peer.channel,
                    ControlPayload::WriteRevokeNotice { grant_tag },
                    Tracked(self.caps.instance.borrow()),
                );
                if sent.is_ok() {
                    for _ in 0..self.cooperative_revoke_spin_budget {
                        let progress = self.poll_write_peers();
                        let peer = self.write_peers[peer_idx].as_ref().unwrap();
                        if peer.active_write_grants.is_empty() {
                            if peer.last_quarantined_tag == Some(grant_tag) {
                                return Ok((0, 1));
                            }
                            self.stats.rdma_write_revokes_coop += 1;
                            return Ok((1, 0));
                        }
                        if progress.is_err() || peer.failed {
                            break;
                        }
                        std::thread::sleep(Duration::from_micros(10));
                    }
                }
            }
            self.quarantine_active_write_grant(peer_idx)?;
            // The rkey is gone even if the peer can no longer reply.
            let _ = self.start_write_reconnect(peer_idx, true);
            Ok((0, 1))
        })();
        self.write_peers[peer_idx].as_mut().unwrap().revoking = false;
        result
    }

    fn quarantine_active_write_grant(&mut self, peer_idx: usize) -> Result<(), CacheError> {
        let peer = self.write_peers[peer_idx].as_mut().unwrap();
        if peer.cq.in_flight_count() != 0 {
            return Err(CoreError::WouldConflict.into());
        }
        let grant = peer
            .active_write_grants
            .first_mut()
            .ok_or(CoreError::InvalidArgument)?;
        self.engine.quarantine_write_grant_on_peer(
            peer_idx,
            grant,
            &mut peer.window,
            &mut peer.qp,
            &peer.cq,
        )?;
        peer.last_quarantined_tag = Some(grant.grant_tag);
        peer.active_write_grants.clear();
        self.stats.rdma_write_revokes_unilateral += 1;
        Ok(())
    }

    fn start_write_reconnect(
        &mut self,
        peer_idx: usize,
        mut reset: bool,
    ) -> Result<(), CacheError> {
        let peer = self.write_peers[peer_idx].as_ref().unwrap();
        if peer.reconnecting {
            return Ok(());
        }
        if !peer.active_write_grants.is_empty() {
            self.quarantine_active_write_grant(peer_idx)?;
            reset = true;
        }
        let peer = self.write_peers[peer_idx].as_mut().unwrap();
        let result = (|| {
            if peer.cq.in_flight_count() != 0 {
                return Err(CoreError::WouldConflict);
            }
            if !reset {
                modify_queue_pair_error(&mut peer.qp).map_err(rdma_error)?;
                reset_queue_pair(&mut peer.qp, &peer.cq).map_err(rdma_error)?;
            }
            peer.reconnect_psn = peer.reconnect_psn.wrapping_add(1) & 0xffffff;
            self.engine.send_write_control_to(
                peer_idx,
                &mut peer.channel,
                ControlPayload::ReconnectBarrier {
                    epoch: peer.reconnect_psn as u64,
                },
                Tracked(self.caps.instance.borrow()),
            )?;
            peer.channel
                .send_endpoint(&peer.qp.reset_endpoint(peer.reconnect_psn))
                .map_err(|_| rdma_error(RdmaError(-1)))?;
            Ok(())
        })();
        peer.reconnecting = result.is_ok();
        peer.failed = result.is_err();
        result.map_err(CacheError::Core)
    }

    /// Borrow the underlying distributed engine.
    pub fn engine(&self) -> &DistributedEngine<'a, T, RT::Backend<'a>> {
        &self.engine
    }

    /// O(1) metadata-only lookup across local tiers (`LocalGpu -> LocalDram -> LocalNvme`)
    /// without triggering any data movement (designed for vLLM Scheduler prefix matching).
    pub fn contains_local(&self, key: ObjectKey) -> Option<HitLocation> {
        if let Some(gpu_tier) = self.engine.device_tier() {
            if self.lookup_tier_fast(key, TierKind::GpuVram, gpu_tier).is_some() {
                return Some(HitLocation::LocalGpu);
            }
        }
        if self
            .lookup_tier_fast(key, TierKind::HostDram, self.engine.host_tier())
            .is_some()
        {
            return Some(HitLocation::LocalDram);
        }
        if let Some(nvme_tier) = self.engine.nvme_tier() {
            if self
                .lookup_tier_fast(key, TierKind::LocalNvme, nvme_tier)
                .is_some()
            {
                return Some(HitLocation::LocalNvme);
            }
        }
        None
    }

    /// Batch metadata-only lookup across local tiers for a slice of keys.
    pub fn contains_batch_local(&self, keys: &[ObjectKey]) -> Vec<Option<HitLocation>> {
        let mut out = Vec::with_capacity(keys.len());
        for &k in keys {
            out.push(self.contains_local(k));
        }
        out
    }

    /// Publish a slot after an external device producer has completed its write.
    pub fn put_gpu_external(
        &mut self,
        key: ObjectKey,
        stream: &mut RT::Stream,
        slot: &mut RT::Slot,
    ) -> Result<VersionId, CacheError> {
        RT::mark_external_write(slot)?;
        self.put_gpu(key, stream, slot)
    }

    // =========================================================================
    // Internal Helpers (Verified Enforcement + Multi-Tier Routing)
    // =========================================================================

    pub(super) fn read_host_frame_raw(
        &mut self,
        frame: FrameId,
        dst: &mut [u8],
    ) -> Result<VersionId, CacheError> {
        self.engine
            .read_host_frame(
                Tracked(self.caps.instance.borrow()),
                Tracked(self.caps.shares.borrow_mut()),
                frame,
                dst,
            )
            .map_err(CacheError::Core)
    }

    pub(super) fn release_local_lease_raw(
        &mut self,
        handle: ReadLeaseHandle,
        cap: Tracked<ShareCap>,
        ticket: Ticket,
    ) -> Result<(), CacheError> {
        self.engine
            .release_lease(Tracked(self.caps.instance.borrow()), handle, cap, ticket)
            .map_err(CacheError::Core)
    }

    fn tier_id_for(&self, kind: TierKind) -> Option<TierId> {
        match kind {
            TierKind::GpuVram => self.engine.device_tier(),
            TierKind::HostDram => Some(self.engine.host_tier()),
            TierKind::LocalNvme => self.engine.nvme_tier(),
            _ => None,
        }
    }

    #[inline]
    fn tier_slot(kind: TierKind) -> Option<usize> {
        match kind {
            TierKind::GpuVram => Some(0),
            TierKind::HostDram => Some(1),
            TierKind::LocalNvme => Some(2),
            _ => None,
        }
    }

    #[inline]
    fn index_insert(&mut self, kind: TierKind, key: ObjectKey, frame: FrameId) {
        // A recycled frame ID must not inherit the previous occupant's lifetime.
        self.forget_transient_remote_frame(frame);
        self.transient_donor_nvme.remove(&frame);
        if let Some(slot) = Self::tier_slot(kind) {
            self.local_index.entry(key).or_insert([None; 3])[slot] = Some(frame);
        }
    }

    #[inline]
    fn index_remove(&mut self, kind: TierKind, key: ObjectKey, frame: FrameId) {
        if let Some(slot) = Self::tier_slot(kind) {
            if let Some(entry) = self.local_index.get_mut(&key) {
                if entry[slot] == Some(frame) {
                    entry[slot] = None;
                    if entry.iter().all(Option::is_none) {
                        self.local_index.remove(&key);
                    }
                }
            }
        }
    }

    #[inline]
    fn frame_matches_key_tier(&self, key: ObjectKey, frame: FrameId, tier: TierId) -> bool {
        self.engine.core().frame_state(frame) == Some(STATE_PUBLISHED)
            && self.engine.core().frame_tier(frame) == Some(tier)
            && self.engine.core().frame_bound_key(frame) == Some(key)
    }

    /// O(1) shadow catalog lookup validated against `CacheCore::frames` ground truth.
    #[inline]
    fn lookup_tier_fast(&self, key: ObjectKey, kind: TierKind, tier: TierId) -> Option<FrameId> {
        let slot = Self::tier_slot(kind)?;
        let frame = self.local_index.get(&key)?[slot]?;
        if self.frame_matches_key_tier(key, frame, tier) {
            Some(frame)
        } else {
            None
        }
    }

    fn warm_host_from_nvme(&mut self, key: ObjectKey) -> Result<Option<FrameId>, CacheError> {
        self.wait_pending_spill_for_key(key)?;
        let Some(nvme_frame) = self.engine
            .nvme_tier()
            .and_then(|tier| self.lookup_tier_fast(key, TierKind::LocalNvme, tier))
        else {
            return Ok(None);
        };
        self.ensure_tier_space(TierKind::HostDram)?;
        let _ = self.submit_staged_nvme();
        let dram_frame = self.engine.warm_host_from_nvme_sync(
            Tracked(self.caps.instance.borrow()),
            Tracked(self.caps.shares.borrow_mut()),
            key,
        )?;
        self.index_insert(TierKind::HostDram, key, dram_frame);
        self.policy.eviction.on_access(TierKind::LocalNvme, key, nvme_frame);
        self.policy.eviction.on_insert(TierKind::HostDram, key, dram_frame);
        Ok(Some(dram_frame))
    }


    /// Stage one NVMe -> DRAM copy hop for the next submission.
    fn stage_nvme_to_dram_one(&mut self, nvme_frame: FrameId) -> Result<(FrameId, Ticket), CoreError> {
        self.engine.stage_nvme_to_dram(
            Tracked(self.caps.instance.borrow()),
            Tracked(self.caps.shares.borrow_mut()),
            nvme_frame,
        )
    }

    /// Stage one DRAM -> NVMe copy hop for the next submission.
    fn stage_dram_to_nvme_one(&mut self, dram_frame: FrameId) -> Result<(FrameId, Ticket), CoreError> {
        self.engine.stage_dram_to_nvme(
            Tracked(self.caps.instance.borrow()),
            Tracked(self.caps.shares.borrow_mut()),
            dram_frame,
        )
    }

    fn submit_staged_nvme(&mut self) -> Result<usize, CoreError> {
        let mut total = 0;
        while self.engine.nvme().is_some_and(|nvme| nvme.staged_len() > 0) {
            let n = self.engine.submit_staged_nvme()?;
            if n == 0 {
                break;
            }
            total += n;
        }
        Ok(total)
    }

    fn reclaim_draining(&mut self, tier: TierId, budget: usize) -> usize {
        let reclaimed = self.engine.reclaim_draining(tier, budget).unwrap_or(0);
        if tier == self.engine.host_tier() {
            self.stats.dram_reclaims += reclaimed as u64;
        }
        reclaimed
    }

    fn drain_victim(&mut self, frame: FrameId) -> Result<usize, CoreError> {
        let tier = self.engine.core().frame_tier(frame);
        let published = self.engine.core().frame_state(frame) == Some(STATE_PUBLISHED);
        for telemetry in self.peer_path_telemetry.iter().flatten() {
            telemetry.lock().unwrap().begin_revoke_count();
        }
        let drained = self.engine.drain_and_evict_frame_across_peers(
            frame,
            self.cooperative_revoke_spin_budget,
            Tracked(self.caps.instance.borrow()),
        );
        let unilateral: usize = self.peer_path_telemetry
            .iter()
            .flatten()
            .map(|telemetry| telemetry.lock().unwrap().finish_revoke_count())
            .sum();
        self.stats.mw_unilateral_revokes += unilateral as u64;
        if let Ok(total) = drained
            && self.peer_path_telemetry.iter().all(Option::is_some)
        {
            self.stats.mw_coop_revokes += total.saturating_sub(unilateral) as u64;
        }
        if published && self.engine.core().frame_state(frame) != Some(STATE_PUBLISHED) {
            if tier == Some(self.engine.host_tier()) {
                self.stats.dram_evictions += 1;
            } else if tier == self.engine.nvme_tier() {
                self.stats.nvme_evictions += 1;
            }
        }
        drained
    }

    /// Reclaim 1st-hit transient NVMe DRAM frames immediately after DMA sync & lease release
    /// (zero NVMe write amplification because the NVMe replica already exists).
    fn reclaim_transient_nvme_frames(&mut self, frames: Vec<(ObjectKey, FrameId)>) {
        if frames.is_empty() {
            return;
        }
        let host_tier = self.engine.host_tier();
        let Some(nvme_tier) = self.engine.nvme_tier() else {
            return;
        };
        let mut evicted_any = false;
        for (key, df) in frames {
            if !self.frame_matches_key_tier(key, df, host_tier) {
                continue;
            }
            if self.lookup_tier_fast(key, TierKind::LocalNvme, nvme_tier).is_none() {
                continue;
            }
            let meta = &self.engine.core().frame_meta(df).unwrap();
            if meta.active_local_reads > 0 || meta.active_fenced_leases > 0 {
                // Frame is actively leased by an overlapping pipelined chunk or remote peer;
                // leave it untouched at the cold tail of DRAM LRU.
                continue;
            }
            let _ = self.drain_victim(df);
            self.index_remove(TierKind::HostDram, key, df);
            self.policy.eviction.on_remove(TierKind::HostDram, key, df);
            evicted_any = true;
        }
        if evicted_any {
            let _ = self.reclaim_draining(host_tier, 128);
        }
    }


    fn index_remote_fetch(&mut self, key: ObjectKey, kind: TierKind, frame: FrameId) {
        self.index_insert(kind, key, frame);
        if self.policy.tiering.retain_remote_fetches() {
            self.policy.eviction.on_insert(kind, key, frame);
        } else {
            self.transient_remote_frames.insert(frame);
            self.policy.eviction.on_insert_transient(kind, key, frame);
        }
    }

    fn remove_evicted_frame(&mut self, key: ObjectKey, kind: TierKind, frame: FrameId) {
        self.index_remove(kind, key, frame);
        let remote = self.forget_transient_remote_frame(frame);
        if self.transient_donor_nvme.remove(&frame).is_some() || remote {
            self.policy.eviction.on_remove_transient(kind, key, frame);
        } else {
            self.policy.eviction.on_remove(kind, key, frame);
        }
    }

    fn forget_transient_remote_frame(&mut self, frame: FrameId) -> bool {
        if self.transient_remote_frames.remove(&frame) {
            self.deferred_transient_remote
                .retain(|&(_, _, pending)| pending != frame);
            true
        } else {
            false
        }
    }

    fn frame_has_active_leases(&self, frame: FrameId) -> bool {
        self.engine.core().frame_meta(frame)
            .is_some_and(|meta| meta.active_local_reads > 0 || meta.active_fenced_leases > 0)
    }

    fn finish_gpu_read_chunk(
        &mut self,
        held: Vec<(ReadLeaseHandle, Tracked<ShareCap>)>,
        transient_nvme: Vec<(ObjectKey, FrameId)>,
        transient_remote: Vec<(ObjectKey, TierKind, FrameId)>,
    ) {
        for (handle, cap) in held {
            let _ = self.release_local_lease_raw(handle, cap, Ticket::NONE);
        }
        self.reclaim_transient_nvme_frames(transient_nvme);
        self.reclaim_transient_remote_frames(transient_remote);
    }

    pub(super) fn reclaim_transient_remote_frames(
        &mut self,
        frames: impl IntoIterator<Item = (ObjectKey, TierKind, FrameId)>,
    ) {
        let mut deferred = core::mem::take(&mut self.deferred_transient_remote);
        deferred.extend(frames);
        let mut reclaim_host = false;
        let mut reclaim_gpu = false;
        deferred.retain(|&(key, kind, frame)| {
            if !self.transient_remote_frames.contains(&frame) {
                return false;
            }
            let Some(tier) = self.tier_id_for(kind) else {
                return false;
            };
            if !self.frame_matches_key_tier(key, frame, tier) {
                // An earlier pull can have been evicted and its frame reused by
                // another pull before this chunk collected its results.
                if self.engine.core().frame_state(frame) != Some(STATE_PUBLISHED) {
                    self.transient_remote_frames.remove(&frame);
                }
                return false;
            }
            if self.frame_has_active_leases(frame) || self.drain_victim(frame).is_err() {
                return true;
            }
            self.remove_evicted_frame(key, kind, frame);
            reclaim_host |= kind == TierKind::HostDram;
            reclaim_gpu |= kind == TierKind::GpuVram;
            false
        });
        self.deferred_transient_remote = deferred;
        if reclaim_host {
            self.reclaim_draining(self.engine.host_tier(), 128);
        }
        if reclaim_gpu {
            if let Some(tier) = self.engine.gpu_tier() {
                self.reclaim_draining(tier, 128);
            }
        }
    }

    fn promote_donor_nvme_frame(&mut self, key: ObjectKey, frame: FrameId) {
        if self.transient_donor_nvme.remove(&frame).is_some() {
            self.policy.eviction.on_insert(TierKind::HostDram, key, frame);
        }
    }

    fn has_matching_nvme_replica(&self, key: ObjectKey, frame: FrameId) -> bool {
        self.engine
            .nvme_tier()
            .and_then(|tier| self.lookup_tier_fast(key, TierKind::LocalNvme, tier))
            .is_some_and(|nf| {
                let core = self.engine.core();
                core.frame_meta(nf).zip(core.frame_meta(frame))
                    .is_some_and(|(nvme, dram)| nvme.version_packed == dram.version_packed)
            })
    }

    fn pending_donor_keys(&self) -> impl Iterator<Item = ObjectKey> + '_ {
        let ready = self.deferred_peer_fetches.iter().map(|&(_, _, key)| key);
        let ready = ready
            .chain(self.pending_peer_nvme_fetches.iter().map(|f| f.key))
            .chain(self.deferred_peer_nvme_fetches.iter().map(|&(_, _, key)| key));
        ready
    }

    fn reclaim_completed_donor_nvme_frames(&mut self) {
        if self.transient_donor_nvme.is_empty() {
            return;
        }
        let host_tier = self.engine.host_tier();
        let pending_keys: HashSet<_> = self.pending_donor_keys().collect();
        let mut reclaim = Vec::new();
        self.transient_donor_nvme.retain(|&frame, key| {
            let core = self.engine.core();
            let Some(meta) = core.frame_meta(frame) else { return false };
            if meta.state != STATE_PUBLISHED
                || core.frame_binding(frame) != Some((*key, host_tier))
            {
                return false;
            }
            if meta.active_local_reads == 0
                && meta.active_fenced_leases == 0
                && !pending_keys.contains(key)
            {
                reclaim.push((*key, frame));
            }
            true
        });
        let mut reclaimed = false;
        for (key, frame) in reclaim {
            // After grant admission, a warm with no queued request can also be reclaimed
            // if it never acquired a lease (e.g. serving the request from HBM).
            if !self.has_matching_nvme_replica(key, frame) {
                self.promote_donor_nvme_frame(key, frame);
            } else if self.drain_victim(frame).is_ok() {
                self.remove_evicted_frame(key, TierKind::HostDram, frame);
                reclaimed = true;
            }
        }
        if reclaimed {
            self.reclaim_draining(host_tier, 128);
        }
    }

    fn select_evictable_victim(&mut self, kind: TierKind) -> Option<(ObjectKey, FrameId)> {
        if kind == TierKind::GpuVram {
            let mut pinned = Vec::new();
            let mut seen = HashSet::new();
            let victim = loop {
                let Some((key, frame)) = self.policy.eviction.select_victim(kind) else {
                    break None;
                };
                if self.frame_has_active_leases(frame) {
                    if !seen.insert(frame) {
                        break None;
                    }
                    pinned.push((key, frame));
                } else {
                    break Some((key, frame));
                }
            };
            for (key, frame) in pinned {
                self.policy.eviction.on_access(kind, key, frame);
            }
            return victim;
        }
        if kind != TierKind::HostDram || self.transient_donor_nvme.is_empty() {
            return self.policy.eviction.select_victim(kind);
        }
        let mut serving_donors = Vec::new();
        let victim = loop {
            let Some((key, frame)) = self.policy.eviction.select_victim(kind) else {
                break None;
            };
            if self.donor_frame_is_serving(key, frame) {
                if serving_donors.contains(&(key, frame)) {
                    break None;
                }
                serving_donors.push((key, frame));
            } else {
                break Some((key, frame));
            }
        };
        for (key, frame) in serving_donors {
            self.policy.eviction.on_insert_transient(kind, key, frame);
        }
        victim
    }

    fn donor_frame_is_serving(&self, key: ObjectKey, frame: FrameId) -> bool {
        self.transient_donor_nvme
            .get(&frame)
            .is_some_and(|&tracked| tracked == key)
            && (self.frame_has_active_leases(frame) || self.pending_donor_keys().any(|k| k == key))
    }

    /// Drop temporary victims directly. A donor warm without NVMe backing
    /// goes through the regular demotion path.
    fn try_drop_transient_victim(
        &mut self,
        key: ObjectKey,
        kind: TierKind,
        tier: TierId,
        frame: FrameId,
    ) -> Result<bool, CacheError> {
        let donor_replica = self.transient_donor_nvme.contains_key(&frame)
            && self.has_matching_nvme_replica(key, frame);
        if !self.transient_remote_frames.contains(&frame) && !donor_replica {
            return Ok(false);
        }
        if let Err(e) = self.drain_victim(frame) {
            self.policy.eviction.on_insert_transient(kind, key, frame);
            return Err(CacheError::Core(e));
        }
        self.remove_evicted_frame(key, kind, frame);
        self.reclaim_draining(tier, 128);
        Ok(true)
    }

    fn serve_tier_pair(&self) -> (TierId, Option<TierId>) {
        let host_tier = self.engine.host_tier();
        match self.engine.device_tier() {
            Some(gpu_tier) => (gpu_tier, Some(host_tier)),
            None => (host_tier, None),
        }
    }

    fn ensure_replenish_tokens(&mut self, min_count: usize) {
        while self.rdma_replenish_tokens.len() < min_count {
            self.rdma_replenish_tokens.push(self.caps.mint_rdma());
        }
    }

    /// Batched `io_uring` NVMe -> DRAM warm for a chunk's NVMe candidates.
    ///
    /// Stages up to `qd` reads via `stage_nvme_to_dram_one` and calls `submit_staged_nvme`
    /// ONCE per wave, polling peers non-blockingly while waiting for completions.
    /// Returns `(warmed_tags, transient_frames)` where `transient_frames` are 1st-hit NVMe
    /// keys that did not pass the 2-hit promotion gate and should be reclaimed immediately
    /// after chunk DMA sync.
    fn warm_nvme_keys_parallel(
        &mut self,
        candidates: &[(usize, ObjectKey, FrameId)],
        max_qd: usize,
    ) -> (Vec<usize>, Vec<(ObjectKey, FrameId)>) {
        let mut warmed = Vec::with_capacity(candidates.len());
        let mut transient_frames: Vec<(ObjectKey, FrameId)> = Vec::new();
        if candidates.is_empty() {
            return (warmed, transient_frames);
        }
        let host_tier = self.engine.host_tier();
        let dram_cap = (self.engine.host().num_frames() as usize).max(1);
        let mut cidx = 0usize;
        while cidx < candidates.len() {
            let free_leases = self.engine.core().free_lease_count();
            let lease_budget = if free_leases > 8 {
                free_leases - 4
            } else {
                free_leases.max(1)
            };
            let qd = max_qd.min(lease_budget).min(dram_cap).max(1);
            let mut in_flight: Vec<(usize, ObjectKey, FrameId, FrameId, Ticket)> =
                Vec::with_capacity(qd.min(candidates.len() - cidx));
            let mut submitted_end = cidx;

            while submitted_end < candidates.len() && in_flight.len() < qd {
                let (tag, k, nf) = candidates[submitted_end];
                if self.lookup_tier_fast(k, TierKind::HostDram, host_tier).is_some() {
                    warmed.push(tag);
                    submitted_end += 1;
                    continue;
                }
                if self.ensure_tier_space(TierKind::HostDram).is_err() {
                    break;
                }
                match self.stage_nvme_to_dram_one(nf) {
                    Ok((df, ticket)) => {
                        in_flight.push((tag, k, nf, df, ticket));
                        submitted_end += 1;
                    }
                    Err(_) => {
                        if !in_flight.is_empty() {
                            // Ring or lease window is currently saturated: submit & reap
                            // this wave first and retry this candidate on the next wave.
                            break;
                        }
                        let _ = self.submit_staged_nvme();
                        if let Ok(df) = self.engine.warm_host_from_nvme_sync(
                            Tracked(self.caps.instance.borrow()),
                            Tracked(self.caps.shares.borrow_mut()),
                            k,
                        ) {
                            if self.transient_donor_nvme.contains_key(&df) {
                                warmed.push(tag);
                                submitted_end += 1;
                                continue;
                            }
                            self.index_insert(TierKind::HostDram, k, df);
                            self.policy.eviction.on_access(TierKind::LocalNvme, k, nf);
                            let promote = self.nvme_promo_filter.record_hit_and_should_promote(k);
                            self.policy.eviction.on_insert(TierKind::HostDram, k, df);
                            if !promote {
                                transient_frames.push((k, df));
                            }
                            warmed.push(tag);
                        }
                        submitted_end += 1;
                    }
                }
            }

            // Single batched io_uring_enter for the entire wave.
            let _ = self.submit_staged_nvme();

            for (tag, k, nf, df, ticket) in in_flight {
                while !self.engine.core().is_ticket_retired(ticket) {
                    let _ = self.poll_peers_nonblocking_inner(false);
                    let _ = self
                        .engine
                        .poll_nvme_completions(Tracked(self.caps.instance.borrow()), 64);
                    if self.engine.core().is_ticket_retired(ticket) {
                        break;
                    }
                    let _ = self.submit_staged_nvme();
                    let _ = self
                        .engine
                        .wait_nvme_completion(Tracked(self.caps.instance.borrow()));
                }
                if self.frame_matches_key_tier(k, df, host_tier) {
                    self.index_insert(TierKind::HostDram, k, df);
                    self.policy.eviction.on_access(TierKind::LocalNvme, k, nf);
                    let promote = self.nvme_promo_filter.record_hit_and_should_promote(k);
                    // Insert at MRU during Phase 1 so subsequent waves of the same chunk
                    // cannot self-evict wave 1; transient frames are immediately reclaimed
                    // after Phase 3 sync & lease release.
                    self.policy.eviction.on_insert(TierKind::HostDram, k, df);
                    if !promote {
                        transient_frames.push((k, df));
                    }
                    warmed.push(tag);
                } else if let Some((actual_df, _)) = self.engine.lookup_tier(k, host_tier) {
                    if self.transient_donor_nvme.contains_key(&actual_df) {
                        warmed.push(tag);
                        continue;
                    }
                    self.index_insert(TierKind::HostDram, k, actual_df);
                    self.policy.eviction.on_access(TierKind::LocalNvme, k, nf);
                    let promote = self.nvme_promo_filter.record_hit_and_should_promote(k);
                    self.policy.eviction.on_insert(TierKind::HostDram, k, actual_df);
                    if !promote {
                        transient_frames.push((k, actual_df));
                    }
                    warmed.push(tag);
                }
            }

            if submitted_end == cidx {
                break;
            }
            cidx = submitted_end;
        }
        (warmed, transient_frames)
    }

    /// Reap completed donor NVMe warms and return their requests to admission.
    fn reap_completed_peer_nvme_fetches(&mut self) -> usize {
        if self.pending_peer_nvme_fetches.is_empty() {
            return 0;
        }
        let _ = self
            .engine
            .poll_nvme_completions(Tracked(self.caps.instance.borrow()), 64);
        let host_tier = self.engine.host_tier();
        let mut reaped = 0usize;
        let mut counted_warms = HashSet::new();
        let mut idx = 0usize;
        while idx < self.pending_peer_nvme_fetches.len() {
            if self
                .engine.core()
                .is_ticket_retired(self.pending_peer_nvme_fetches[idx].ticket)
            {
                let f = self.pending_peer_nvme_fetches.swap_remove(idx);
                if self.frame_matches_key_tier(f.key, f.dram_frame, host_tier) {
                    if counted_warms.insert(f.ticket.0) {
                        self.stats.donor_nvme_warms += 1;
                    }
                    if self.lookup_tier_fast(f.key, TierKind::HostDram, host_tier) != Some(f.dram_frame) {
                        self.index_insert(TierKind::HostDram, f.key, f.dram_frame);
                        self.policy.eviction.on_access(TierKind::LocalNvme, f.key, f.nvme_frame);
                        // Keep the warm at MRU until Phase 2 can bind the grant.
                        self.policy.eviction.on_insert_transient(TierKind::HostDram, f.key, f.dram_frame);
                        self.transient_donor_nvme.insert(f.dram_frame, f.key);
                    }
                }
                if f.peer_idx < self.engine.peer_count() {
                    self.deferred_peer_fetches.push((f.peer_idx, f.req_id, f.key));
                }
                reaped += 1;
            } else {
                idx += 1;
            }
        }
        reaped
    }

    fn lookup_peer_serve_frame(&self, key: ObjectKey) -> Option<FrameId> {
        let (primary, fallback) = self.serve_tier_pair();
        self.engine
            .lookup_tier(key, primary)
            .or_else(|| fallback.and_then(|tier| self.engine.lookup_tier(key, tier)))
            .map(|(frame, _)| frame)
    }

    /// Admit ready GPU/DRAM hits within each peer's bind budget. Hold NVMe-only
    /// hits for their warm and reject requests with no local replica.
    fn admit_inbound_peer_fetches(
        &mut self,
        can_stage_nvme: bool,
        warming: &HashMap<ObjectKey, (FrameId, FrameId, Ticket)>,
        nvme_to_stage: &mut Vec<(usize, u64, ObjectKey)>,
    ) -> Result<bool, CoreError> {
        let num_peers = self.engine.peer_count();
        let nvme_tier = self.engine.nvme_tier();
        let mut posted = false;
        let mut first_error = None;

        // Retry deferred requests before considering new arrivals.
        let mut per_peer = vec![Vec::new(); num_peers];
        for (peer_idx, req_id, key) in core::mem::take(&mut self.deferred_peer_fetches) {
            if let Some(inbound) = per_peer.get_mut(peer_idx) {
                inbound.push((req_id, key));
            }
        }
        if can_stage_nvme {
            for (peer_idx, req_id, key) in core::mem::take(&mut self.deferred_peer_nvme_fetches) {
                if let Some(inbound) = per_peer.get_mut(peer_idx) {
                    inbound.push((req_id, key));
                }
            }
        }

        for (peer_idx, mut inbound) in per_peer.into_iter().enumerate() {
            inbound.extend(self.engine.take_inbound_fetches(peer_idx)?);
            if inbound.is_empty() {
                continue;
            }
            let mut bind_budget = self.engine.peer_bind_budget(peer_idx)?;
            for (req_id, key) in inbound {
                let request = (peer_idx, req_id, key);
                if let Some(frame) = self.lookup_peer_serve_frame(key) {
                    if admit_within_bind_budget(&mut bind_budget) {
                        match self.engine.grant_fetch_from_frame(
                            peer_idx,
                            req_id,
                            key,
                            frame,
                            Tracked(self.caps.shares.borrow_mut()),
                            Tracked(self.caps.instance.borrow()),
                        ) {
                            Ok(()) => {
                                if self.transient_donor_nvme.contains_key(&frame)
                                    && let Some(Some(telemetry)) = self.peer_path_telemetry.get(peer_idx)
                                    && let Some(meta) = self.engine.core().frame_meta(frame)
                                {
                                    let address = self.engine.host().frame_slice(frame).addr() as u64;
                                    telemetry.lock().unwrap().mark_donor_warm(req_id, address, meta.version_packed);
                                }
                                posted = true;
                                continue;
                            }
                            Err(CoreError::CapacityExhausted | CoreError::StaleReplica | CoreError::WouldConflict) => {}
                            Err(e) => {
                                first_error.get_or_insert(e);
                            }
                        }
                    }
                    self.deferred_peer_fetches.push(request);
                    continue;
                }
                if let Some(&(nvme_frame, dram_frame, ticket)) = warming.get(&key) {
                    self.pending_peer_nvme_fetches.push(PendingPeerNvmeFetch {
                        peer_idx,
                        req_id,
                        key,
                        nvme_frame,
                        dram_frame,
                        ticket,
                    });
                    continue;
                }
                if nvme_tier.is_some_and(|tier| {
                    self.lookup_tier_fast(key, TierKind::LocalNvme, tier).is_some()
                }) {
                    if can_stage_nvme {
                        nvme_to_stage.push(request);
                        continue;
                    }
                    if self.deferred_peer_nvme_fetches.len() < DEFERRED_PEER_NVME_CAP {
                        self.deferred_peer_nvme_fetches.push(request);
                        continue;
                    }
                }
                if let Err(e) = self.engine.reject_fetch_request(
                    peer_idx,
                    req_id,
                    Tracked(self.caps.instance.borrow()),
                ) {
                    first_error.get_or_insert(e);
                }
            }
        }

        first_error.map_or(Ok(posted), Err)
    }

    /// Stage NVMe reads after ready grants have had a chance to complete.
    fn stage_inbound_peer_nvme_fetches(
        &mut self,
        nvme_tier: TierId,
        nvme_to_stage: Vec<(usize, u64, ObjectKey)>,
        mut warming: HashMap<ObjectKey, (FrameId, FrameId, Ticket)>,
    ) {
        let mut staged_any = false;
        for request @ (peer_idx, req_id, key) in nvme_to_stage {
            if self.lookup_peer_serve_frame(key).is_some() {
                self.deferred_peer_fetches.push(request);
                continue;
            }
            if let Some(&(nvme_frame, dram_frame, ticket)) = warming.get(&key) {
                self.pending_peer_nvme_fetches.push(PendingPeerNvmeFetch {
                    peer_idx,
                    req_id,
                    key,
                    nvme_frame,
                    dram_frame,
                    ticket,
                });
                continue;
            }
            if self.lookup_tier_fast(key, TierKind::LocalNvme, nvme_tier).is_some() {
                if self.pending_peer_nvme_fetches.len() < PEER_NVME_WARM_CAP
                    && self.engine.core().free_lease_count() >= 8
                    && self.ensure_tier_space(TierKind::HostDram).is_ok()
                    && let Some(nvme_frame) = self.lookup_tier_fast(key, TierKind::LocalNvme, nvme_tier)
                    && let Ok((dram_frame, ticket)) = self.stage_nvme_to_dram_one(nvme_frame)
                {
                    warming.insert(key, (nvme_frame, dram_frame, ticket));
                    self.pending_peer_nvme_fetches.push(PendingPeerNvmeFetch {
                        peer_idx,
                        req_id,
                        key,
                        nvme_frame,
                        dram_frame,
                        ticket,
                    });
                    staged_any = true;
                    continue;
                }
                if self.deferred_peer_nvme_fetches.len() < DEFERRED_PEER_NVME_CAP {
                    self.deferred_peer_nvme_fetches.push(request);
                    continue;
                }
            }
            self.deferred_peer_fetches.push(request);
        }

        if staged_any {
            let _ = self.submit_staged_nvme();
        }
    }

    fn pump_peers(&mut self) -> Result<PeerProgress, CacheError> {
        self.engine
            .pump_all_peers_nonblocking(
                self.pd,
                &mut self.rdma_replenish_tokens,
                Tracked(self.caps.instance.borrow()),
            )
            .map_err(CacheError::Core)
    }

    fn poll_peers_nonblocking(&mut self) -> Result<PeerProgress, CacheError> {
        self.poll_peers_nonblocking_inner(true)
    }

    fn poll_peers_nonblocking_inner(
        &mut self,
        _allow_nvme_warm: bool,
    ) -> Result<PeerProgress, CacheError> {
        if self.peer_metas.is_empty() {
            return Ok(PeerProgress::empty());
        }

        // Reap completed warms and bring the CQ and incoming requests up to date.
        self.reap_completed_peer_nvme_fetches();
        self.ensure_replenish_tokens(16);
        let mut progress = self.pump_peers()?;

        // Admit ready requests. A follow-up pump can finish their binds and
        // buffers any new arrivals for the next admission pass.
        let nvme_tier = self
            .engine
            .nvme_tier()
            .filter(|_| _allow_nvme_warm && !self.in_peer_nvme_warm);
        let warming = self
            .pending_peer_nvme_fetches
            .iter()
            .map(|f| (f.key, (f.nvme_frame, f.dram_frame, f.ticket)))
            .collect();
        let mut nvme_to_stage = Vec::new();
        let admission = self.admit_inbound_peer_fetches(
            nvme_tier.is_some(),
            &warming,
            &mut nvme_to_stage,
        );
        let admission = admission
            .map_err(CacheError::Core)
            .and_then(|posted| {
                if posted {
                    progress.accumulate(self.pump_peers()?);
                }
                Ok(())
            });
        if let Err(e) = admission {
            self.deferred_peer_fetches.extend(nvme_to_stage);
            return Err(e);
        }

        // The follow-up pump can receive new fetches. Keep them visible to
        // donor reclamation until admission runs again. Posted binds already
        // hold a fenced lease on their frame.
        if !self.transient_donor_nvme.is_empty() {
            for peer_idx in 0..self.engine.peer_count() {
                let inbound = self.engine.take_inbound_fetches(peer_idx)?;
                self.deferred_peer_fetches.extend(
                    inbound.into_iter().map(|(req_id, key)| (peer_idx, req_id, key))
                );
            }
            self.reclaim_completed_donor_nvme_frames();
        }

        // Make room and stage new warms after admission. Space reclamation
        // can re-enter peer polling during this phase.
        if let Some(tier) = nvme_tier {
            self.in_peer_nvme_warm = true;
            self.stage_inbound_peer_nvme_fetches(tier, nvme_to_stage, warming);
            self.in_peer_nvme_warm = false;
        }

        if _allow_nvme_warm {
            self.poll_write_peers()?;
        }
        Ok(progress)
    }

    fn poll_write_peers(&mut self) -> Result<(), CacheError> {
        for peer_idx in 0..self.write_peers.len() {
            for _ in 0..128 {
                let Some(peer) = self.write_peers[peer_idx].as_mut() else {
                    break;
                };
                if peer.failed {
                    break;
                }
                let message = match self.engine.take_peer_write_message_from(
                    peer_idx,
                    &mut peer.channel,
                    Tracked(self.caps.instance.borrow()),
                ) {
                    Ok(Some(message)) => message,
                    Ok(None) => break,
                    Err(_) => {
                        peer.failed = true;
                        break;
                    }
                };
                match message {
                    EndpointOrFrame::Endpoint(endpoint) if peer.reconnecting => {
                        let result = reconnect_rc(&mut peer.qp, peer.reconnect_psn, endpoint);
                        peer.reconnecting = false;
                        if let Err(error) = result {
                            peer.failed = true;
                            return Err(rdma_error(error).into());
                        }
                    }
                    EndpointOrFrame::Frame(ReceivedFrame::Notice(notice)) => {
                        match decode_control_payload(&notice.user_bytes) {
                            Some(ControlPayload::PushRequest {
                                request_id,
                                key,
                                version,
                            }) => {
                                self.admit_write_request(peer_idx, request_id, key, version)?;
                            }
                            Some(ControlPayload::PushReject { request_id }) => {
                                if peer.waiting_request.is_some_and(|waiting| {
                                    waiting == request_id
                                        || (PUSH_PUBLISHED | (waiting & PUSH_SEQUENCE_MASK)) == request_id
                                }) {
                                    peer.pending_push_notices.push(request_id);
                                }
                            }
                            Some(ControlPayload::WriteRevokeNotice { grant_tag }) => {
                                if let Some(pending) = pop_matching(
                                    &mut peer.pending_inbound_write_grants,
                                    |pending| pending.grant.tag == grant_tag,
                                ) {
                                    peer.pending_push_notices.push(pending.meta.request_id);
                                    self.engine.abort_inbound_write_grant_on_peer(
                                        peer_idx,
                                        &mut peer.channel,
                                        pending.grant,
                                    )?;
                                }
                            }
                            Some(ControlPayload::ReconnectBarrier { .. }) => {
                                for pending in peer.pending_inbound_write_grants.drain(..) {
                                    peer.pending_push_notices.push(pending.meta.request_id);
                                    self.engine.abort_inbound_write_grant_on_peer(
                                        peer_idx,
                                        &mut peer.channel,
                                        pending.grant,
                                    )?;
                                }
                                self.start_write_reconnect(peer_idx, false)?;
                            }
                            _ => {}
                        }
                    }
                    EndpointOrFrame::Frame(ReceivedFrame::WriteGrant(grant)) => {
                        let meta = decode_write_grant_meta(&grant.user_bytes)
                            .ok_or(CoreError::InvalidArgument)?;
                        if peer.waiting_request == Some(meta.request_id) && !peer.reconnecting {
                            peer.pending_inbound_write_grants
                                .push(PendingInboundWriteGrant { meta, grant });
                        } else {
                            self.engine.abort_inbound_write_grant_on_peer(
                                peer_idx,
                                &mut peer.channel,
                                grant,
                            )?;
                        }
                    }
                    EndpointOrFrame::Frame(ReceivedFrame::WriteRelease(release)) => {
                        if let Some(grant) = peer
                            .active_write_grants
                            .first()
                            .filter(|g| g.grant_tag == release.tag)
                        {
                            let request_id = grant.request_id;
                            let result = self.engine.complete_write_release_on_peer(
                                peer_idx,
                                &peer.qp,
                                &mut peer.cq,
                                peer.window.as_mut().ok_or(CoreError::InvalidArgument)?,
                                grant,
                                release,
                                Tracked(self.caps.instance.borrow()),
                            );
                            if result.is_err() {
                                peer.failed = true;
                            }
                            let committed = result?;
                            peer.active_write_grants.clear();
                            if let Some((frame, key, _)) = committed {
                                if self.engine.core().frame_tier(frame) == self.engine.device_tier() {
                                    self.publish_hbm_frame(key, frame);
                                } else {
                                    self.policy.eviction.on_insert(TierKind::HostDram, key, frame);
                                    self.index_insert(TierKind::HostDram, key, frame);
                                }
                                let peer = self.write_peers[peer_idx].as_mut().unwrap();
                                self.engine.send_push_reject_to(
                                    peer_idx, &mut peer.channel,
                                    PUSH_PUBLISHED | (request_id & PUSH_SEQUENCE_MASK),
                                    Tracked(self.caps.instance.borrow()),
                                )?;
                            }
                        }
                    }
                    _ => return Err(CoreError::InvalidArgument.into()),
                }
            }
        }
        Ok(())
    }

    fn admit_write_request(
        &mut self,
        peer_idx: usize,
        request_id: u64,
        key: ObjectKey,
        version: VersionId,
    ) -> Result<(), CacheError> {
        let peer = self.write_peers[peer_idx].as_ref().unwrap();
        let can_grant = !peer.revoking
            && !peer.reconnecting
            && peer.active_write_grants.is_empty()
            && peer.qp.is_ready_to_send()
            && peer.cq.in_flight_count() == 0
            && peer.next_grant_tag != u64::MAX;
        let mode = PushMode::try_from((request_id >> PUSH_MODE_SHIFT) as u32);
        if can_grant && let Ok(mode) = mode {
            for &(target, tier) in mode.targets() {
                if tier == TierKind::GpuVram && !self.peer_metas[peer_idx].supports_gdr {
                    continue;
                }
                if self.ensure_tier_space(tier).is_err() {
                    continue;
                }
                let peer = self.write_peers[peer_idx].as_mut().unwrap();
                if peer.window.is_none() {
                    let pd = peer.qp.protection_domain();
                    peer.window = alloc_window(pd, self.caps.mint_rdma()).ok();
                }
                let Some(window) = &mut peer.window else { break };
                let tag = peer.next_grant_tag;
                peer.next_grant_tag += 1;
                match self.engine.grant_write_to_peer_on(
                    peer_idx,
                    target,
                    &mut peer.channel,
                    &peer.qp,
                    &mut peer.cq,
                    window,
                    0,
                    tag,
                    request_id,
                    key,
                    version,
                    Tracked(self.caps.instance.borrow()),
                ) {
                    Ok(grant) => {
                        peer.active_write_grants.push(grant);
                        self.stats.rdma_write_grants += 1;
                        return Ok(());
                    }
                    Err(CoreError::CapacityExhausted | CoreError::UnsupportedTier) => {}
                    Err(CoreError::Backend { .. }) => {
                        peer.failed = true;
                        break;
                    }
                    Err(_) => break,
                }
            }
        }
        let peer = self.write_peers[peer_idx].as_mut().unwrap();
        self.engine.send_push_reject_to(
            peer_idx,
            &mut peer.channel,
            request_id,
            Tracked(self.caps.instance.borrow()),
        )?;
        Ok(())
    }

    fn take_inbound_grant(&mut self, peer_idx: usize, request_id: u64) -> Option<PendingReadGrant> {
        self.engine.take_inbound_grant(peer_idx, request_id).ok().flatten()
    }

    fn release_unused_inbound_grant(&mut self, peer_idx: usize, grant: PendingReadGrant) {
        let _ = self.engine.discard_peer_grant(peer_idx, grant, Tracked(self.caps.instance.borrow()));
    }

    /// Pipelined multi-window remote RDMA / GPUDirect RDMA batch fetch across a chunk.
    /// Keeps up to `min(window headroom, max_rd_atomic, tier capacity, 64)` remote fetches in flight
    /// per peer while driving full-duplex peer serving (including peer NVMe warm-and-serve).
    #[cfg_attr(not(verus_only), allow(unused_variables, non_shorthand_field_patterns))]
    fn prefetch_remote_batch_for_gpu(
        &mut self,
        candidates: &[(usize, ObjectKey)],
    ) -> HashMap<ObjectKey, RemoteBatchHit> {
        enum RemoteState {
            PendingSend {
                probe_pos: usize,
            },
            AwaitingGrant {
                probe_pos: usize,
                peer_idx: usize,
                req_id: u64,
                use_gdr: bool,
                dst_tier: TierId,
                dst_kind: TierKind,
                pull_target: PullTarget,
            },
            Done,
        }

        struct RemoteItem {
            key: ObjectKey,
            probe_peers: Vec<usize>,
            retries_remaining: u8,
            state: RemoteState,
        }

        let mut resolved: HashMap<ObjectKey, RemoteBatchHit> = HashMap::new();
        if self.peer_metas.is_empty() || candidates.is_empty() {
            return resolved;
        }

        let host_tier = self.engine.host_tier();
        let gpu_tier = self.engine.device_tier();
        let dram_cap = (self.engine.host().num_frames() as usize).max(1);
        let gdr_cap = self
            .engine
            .device()
            .map(|c| (c.device_num_frames() as usize).max(1))
            .unwrap_or(1);

        let num_peers = self.engine.peer_count();
        let mut peer_caps = vec![0usize; num_peers];
        for (pidx, cap) in peer_caps.iter_mut().enumerate() {
            let win_cap = self.engine.peer_window_capacity(pidx).unwrap_or(0);
            let rd_cap = self.engine.peer_max_rd_atomic(pidx).unwrap_or(0) as usize;
            if win_cap > 0 && rd_cap > 0 {
                let meta = self.peer_metas[pidx];
                let tier_cap = if gpu_tier.is_some()
                    && meta.supports_gdr
                    && self.policy.routing.prefer_gdr(DataDomain::Gpu, &meta)
                {
                    gdr_cap
                } else {
                    dram_cap
                };
                *cap = requester_peer_pipeline_cap(win_cap, rd_cap, tier_cap);
            }
        }

        let mut seen = HashSet::with_capacity(candidates.len());
        let mut items: Vec<RemoteItem> = Vec::with_capacity(candidates.len());
        let mut order = core::mem::take(&mut self.probe_buf);
        let mut active_count = 0usize;
        for &(_li, key) in candidates {
            if !seen.insert(key) {
                continue;
            }
            self.policy
                .routing
                .probe_order(key, &self.peer_metas, &mut order);
            let mut probe_peers = Vec::with_capacity(order.len());
            for &peer_idx in &order {
                if peer_idx >= self.peer_metas.len() {
                    self.stats.policy_victims_rejected += 1;
                    continue;
                }
                if peer_caps[peer_idx] > 0 {
                    probe_peers.push(peer_idx);
                }
            }
            let state = if probe_peers.is_empty() {
                RemoteState::Done
            } else {
                active_count += 1;
                RemoteState::PendingSend { probe_pos: 0 }
            };
            items.push(RemoteItem {
                key,
                probe_peers,
                retries_remaining: 1,
                state,
            });
        }
        self.probe_buf = order;

        if active_count == 0 {
            return resolved;
        }

        let mut in_flight_per_peer = vec![0usize; num_peers];
        let mut idle_spins = 0u32;
        let deadline = Instant::now() + Duration::from_secs(5);

        while active_count > 0 {
            let mut progressed = false;

            // Step A: Issue new FetchRequests up to each peer's window/RDMA-READ cap.
            for item in &mut items {
                let probe_pos = match item.state {
                    RemoteState::PendingSend { probe_pos } => probe_pos,
                    _ => continue,
                };
                if probe_pos >= item.probe_peers.len() {
                    item.state = RemoteState::Done;
                    active_count -= 1;
                    continue;
                }
                let peer_idx = item.probe_peers[probe_pos];
                if in_flight_per_peer[peer_idx] >= peer_caps[peer_idx] {
                    continue;
                }
                let meta = self.peer_metas[peer_idx];
                let use_gdr = gpu_tier.is_some()
                    && meta.supports_gdr
                    && self.policy.routing.prefer_gdr(DataDomain::Gpu, &meta);
                let (dst_tier, dst_kind, pull_target) = if use_gdr {
                    (gpu_tier.unwrap(), TierKind::GpuVram, PullTarget::GpuGdr)
                } else {
                    (host_tier, TierKind::HostDram, PullTarget::Host)
                };
                match self.engine.send_fetch_request_to(
                    peer_idx,
                    item.key,
                    Tracked(self.caps.instance.borrow()),
                ) {
                    Ok(req_id) => {
                        in_flight_per_peer[peer_idx] += 1;
                        item.state = RemoteState::AwaitingGrant {
                            probe_pos,
                            peer_idx,
                            req_id,
                            use_gdr,
                            dst_tier,
                            dst_kind,
                            pull_target,
                        };
                        progressed = true;
                    }
                    Err(_) => {
                        let next_pos = probe_pos + 1;
                        if next_pos < item.probe_peers.len() {
                            item.state = RemoteState::PendingSend {
                                probe_pos: next_pos,
                            };
                        } else {
                            item.state = RemoteState::Done;
                            active_count -= 1;
                        }
                        progressed = true;
                    }
                }
            }

            // Step B: Drive full-duplex CQ + TCP channel + peer NVMe warm-and-serve.
            if let Ok(p) = self.poll_peers_nonblocking() {
                if p.cq_processed > 0 || p.grants_completed > 0 || p.windows_replenished > 0 {
                    progressed = true;
                }
            }

            // Batch granted READs by peer and destination while keeping the other
            // peers' requests and completions live on their control channels.
            let mut completed = Vec::new();
            for peer_idx in 0..num_peers {
                for gdr in [false, true] {
                    let candidates: Vec<_> = items
                        .iter()
                        .enumerate()
                        .filter_map(|(i, item)| {
                            let RemoteState::AwaitingGrant {
                                peer_idx: peer,
                                req_id,
                                use_gdr,
                                dst_tier,
                                dst_kind,
                                pull_target,
                                ..
                            } = item.state else {
                                return None;
                            };
                            (peer == peer_idx
                                && use_gdr == gdr
                                && self.engine.has_inbound_grant(peer, req_id))
                                .then_some((i, req_id, dst_tier, dst_kind, pull_target))
                        })
                        .collect();
                    let Some(&(_, _, dst_tier, dst_kind, pull_target)) = candidates.first() else {
                        continue;
                    };
                    if self.ensure_tier_space(dst_kind).is_err() {
                        for (i, request_id, _, _, _) in candidates {
                            if let Some(grant) = self.take_inbound_grant(peer_idx, request_id) {
                                self.release_unused_inbound_grant(peer_idx, grant);
                            }
                            completed.push((i, None, true));
                        }
                        continue;
                    }
                    let batch_limit = self.engine.core().tier_ready_count(dst_tier).unwrap_or(0)
                        .min(peer_caps[peer_idx]);
                    let mut requests = Vec::new();
                    let mut grants = Vec::new();
                    for (i, request_id, _, _, _) in candidates.into_iter().take(batch_limit) {
                        if let Some(grant) = self.take_inbound_grant(peer_idx, request_id) {
                            let donor_nvme_warmed = self.peer_path_telemetry[peer_idx].as_ref()
                                .is_some_and(|telemetry| telemetry.lock().unwrap().take_donor_warm(request_id, grant.tag()));
                            requests.push((i, request_id, donor_nvme_warmed));
                            grants.push(grant);
                        } else {
                            completed.push((i, None, true));
                        }
                    }
                    if grants.is_empty() {
                        continue;
                    }
                    let mut hits = HashMap::with_capacity(grants.len());
                    if let Ok(batch) = self.engine.fetch_batch_from_peer(
                        peer_idx,
                        dst_tier,
                        pull_target,
                        grants,
                        Tracked(self.caps.instance.borrow()),
                    ) {
                        for (request_id, result) in batch.results {
                            if let Ok(FetchOutcome::Hit { frame, .. }) = result {
                                hits.insert(request_id, frame);
                            }
                        }
                    }
                    for (i, request_id, donor_nvme_warmed) in requests {
                        let hit = hits.remove(&request_id);
                        if let Some(frame) = hit {
                            self.index_remote_fetch(items[i].key, dst_kind, frame);
                        }
                        completed.push((i, hit.map(|frame| (frame, donor_nvme_warmed)), true));
                    }
                }
            }

            for (i, item) in items.iter().enumerate() {
                if let RemoteState::AwaitingGrant { peer_idx, req_id, .. } = item.state {
                    if self.engine.take_inbound_miss(peer_idx, req_id).unwrap_or(false) {
                        completed.push((i, None, false));
                    }
                }
            }
            for (i, hit, retryable) in completed {
                let item = &mut items[i];
                let RemoteState::AwaitingGrant {
                    peer_idx, probe_pos, use_gdr, dst_kind, ..
                } = item.state else {
                    continue;
                };
                progressed = true;
                in_flight_per_peer[peer_idx] -= 1;
                if let Some((frame, donor_nvme_warmed)) = hit {
                    self.policy.routing.on_remote_hit(item.key, peer_idx);
                    resolved.insert(item.key, RemoteBatchHit {
                        node_id: self.peer_metas[peer_idx].node_id,
                        gdr: use_gdr,
                        donor_nvme_warmed,
                        frame,
                        dst_kind,
                    });
                    item.state = RemoteState::Done;
                    active_count -= 1;
                } else if retryable && item.retries_remaining > 0 {
                    item.retries_remaining -= 1;
                    item.state = RemoteState::PendingSend { probe_pos };
                } else {
                    self.policy.routing.on_remote_miss(item.key, peer_idx);
                    let next = probe_pos + 1;
                    if next < item.probe_peers.len() {
                        item.retries_remaining = 1;
                        item.state = RemoteState::PendingSend { probe_pos: next };
                    } else {
                        item.state = RemoteState::Done;
                        active_count -= 1;
                    }
                }
            }

            // Release buffered grants if the requester stops waiting.
            if progressed {
                idle_spins = 0;
            } else {
                idle_spins += 1;
                if idle_spins >= 64 {
                    std::thread::sleep(Duration::from_micros(25));
                } else if idle_spins >= 16 {
                    std::thread::yield_now();
                }
                if idle_spins >= 500_000 || Instant::now() >= deadline {
                    eprintln!(
                        "[VeriCache][node={}] prefetch_remote_batch_for_gpu timeout: \
                         active={}/{} resolved={} idle_spins={}",
                        self.node_id,
                        active_count,
                        items.len(),
                        resolved.len(),
                        idle_spins,
                    );
                    // Cooperatively release any buffered grants for abandoned AwaitingGrant items
                    // so no donor Type-2B MW is left pinned on timeout.
                    for item in &items {
                        if let RemoteState::AwaitingGrant {
                            peer_idx, req_id, ..
                        } = item.state
                        {
                            if let Some(g) = self.take_inbound_grant(peer_idx, req_id) {
                                self.release_unused_inbound_grant(peer_idx, g);
                            }
                        }
                    }
                    break;
                }
            }
        }

        resolved
    }

    fn copy_hop_internal(
        &mut self,
        src_frame: FrameId,
        dst_tier: TierId,
    ) -> Result<(VersionId, FrameId), CacheError> {
        let stream = self
            .internal_device_stream
            .as_mut()
            .ok_or(CoreError::UnsupportedTier)?;
        let (stream, timeline) = RT::stream_parts(stream)?;
        self.engine.copy_hop_cuda_sync(
            Tracked(self.caps.instance.borrow()),
            Tracked(self.caps.shares.borrow_mut()),
            stream,
            timeline,
            src_frame,
            dst_tier,
        ).map_err(CacheError::Core)
    }

    fn try_promote_dram_to_gpu(
        &mut self,
        key: ObjectKey,
        dram_frame: FrameId,
    ) -> Result<FrameId, CacheError> {
        let gpu_tier = self
            .engine
            .device_tier()
            .ok_or(CacheError::Core(CoreError::UnsupportedTier))?;
        self.ensure_tier_space(TierKind::GpuVram)?;
        let (_ver, gpu_frame) = self.copy_hop_internal(dram_frame, gpu_tier)?;
        if self.transient_remote_frames.contains(&dram_frame) {
            self.index_remote_fetch(key, TierKind::GpuVram, gpu_frame);
        } else {
            self.index_insert(TierKind::GpuVram, key, gpu_frame);
            self.policy.eviction.on_insert(TierKind::GpuVram, key, gpu_frame);
        }
        Ok(gpu_frame)
    }

    fn fetch_from_peers(
        &mut self,
        key: ObjectKey,
    ) -> Result<Option<(FrameId, u64)>, CacheError> {
        if self.peer_metas.is_empty() {
            return Ok(None);
        }
        let mut order = core::mem::take(&mut self.probe_buf);
        self.policy
            .routing
            .probe_order(key, &self.peer_metas, &mut order);
        let host_tier = self.engine.host_tier();
        let (primary, fallback) = self.serve_tier_pair();

        let mut hit = None;
        for &peer_idx in &order {
            if peer_idx >= self.peer_metas.len() {
                self.stats.policy_victims_rejected += 1;
                continue;
            }
            let meta = self.peer_metas[peer_idx];
            if !meta.supports_host_rdma {
                continue;
            }
            self.ensure_tier_space(TierKind::HostDram)?;
            self.ensure_replenish_tokens(16);
            let outcome = self
                .engine
                .fetch_from_peer_duplex_multi(
                    peer_idx,
                    primary,
                    fallback,
                    self.pd,
                    &mut self.rdma_replenish_tokens,
                    key,
                    host_tier,
                    PullTarget::Host,
                    Tracked(self.caps.shares.borrow_mut()),
                    Tracked(self.caps.instance.borrow()),
                )
                .map_err(CacheError::Core)?;
            match outcome {
                FetchOutcome::Hit { frame, .. } => {
                    self.index_remote_fetch(key, TierKind::HostDram, frame);
                    self.policy.routing.on_remote_hit(key, peer_idx);
                    hit = Some((frame, meta.node_id));
                    break;
                }
                _ => {
                    self.policy.routing.on_remote_miss(key, peer_idx);
                }
            }
        }
        self.probe_buf = order;
        Ok(hit)
    }

    fn fetch_from_peers_for_gpu(
        &mut self,
        key: ObjectKey,
    ) -> Result<Option<(FrameId, u64, bool)>, CacheError> {
        if self.peer_metas.is_empty() {
            return Ok(None);
        }
        let mut order = core::mem::take(&mut self.probe_buf);
        self.policy
            .routing
            .probe_order(key, &self.peer_metas, &mut order);
        let host_tier = self.engine.host_tier();
        let gpu_tier = self.engine.device_tier();
        let (primary, fallback) = self.serve_tier_pair();

        let mut hit = None;
        for &peer_idx in &order {
            if peer_idx >= self.peer_metas.len() {
                self.stats.policy_victims_rejected += 1;
                continue;
            }
            let meta = self.peer_metas[peer_idx];
            let use_gdr =
                gpu_tier.is_some() && meta.supports_gdr && self.policy.routing.prefer_gdr(DataDomain::Gpu, &meta);
            let (dst_tier, dst_kind, pull_target) = if use_gdr {
                (gpu_tier.unwrap(), TierKind::GpuVram, PullTarget::GpuGdr)
            } else {
                (host_tier, TierKind::HostDram, PullTarget::Host)
            };
            self.ensure_tier_space(dst_kind)?;
            self.ensure_replenish_tokens(16);
            let outcome = self
                .engine
                .fetch_from_peer_duplex_multi(
                    peer_idx,
                    primary,
                    fallback,
                    self.pd,
                    &mut self.rdma_replenish_tokens,
                    key,
                    dst_tier,
                    pull_target,
                    Tracked(self.caps.shares.borrow_mut()),
                    Tracked(self.caps.instance.borrow()),
                )
                .map_err(CacheError::Core)?;
            match outcome {
                FetchOutcome::Hit { frame, .. } => {
                    self.index_remote_fetch(key, dst_kind, frame);
                    self.policy.routing.on_remote_hit(key, peer_idx);
                    hit = Some((frame, meta.node_id, use_gdr));
                    break;
                }
                _ => {
                    self.policy.routing.on_remote_miss(key, peer_idx);
                }
            }
        }
        self.probe_buf = order;
        Ok(hit)
    }

    fn reap_completed_spills(&mut self) -> usize {
        if self.pending_spills.is_empty() {
            return 0;
        }
        let _ = self
            .engine
            .poll_nvme_completions(Tracked(self.caps.instance.borrow()), 64);
        let host_tier = self.engine.host_tier();
        let nvme_tier = self.engine.nvme_tier();
        let mut retired = 0usize;
        let mut idx = 0usize;
        while idx < self.pending_spills.len() {
            if self
                .engine.core()
                .is_ticket_retired(self.pending_spills[idx].ticket)
            {
                let sp = self.pending_spills.swap_remove(idx);
                let nvme_committed = nvme_tier
                    .is_some_and(|nt| self.frame_matches_key_tier(sp.key, sp.nvme_frame, nt));
                if nvme_committed {
                    self.stats.nvme_spills += 1;
                    self.index_insert(TierKind::LocalNvme, sp.key, sp.nvme_frame);
                    self.policy
                        .eviction
                        .on_insert(TierKind::LocalNvme, sp.key, sp.nvme_frame);
                    if self.frame_valid_published_on_tier(sp.key, sp.dram_frame, host_tier) {
                        let _ = self.drain_victim(sp.dram_frame);
                        let _ = self.reclaim_draining(host_tier, 32);
                        self.remove_evicted_frame(sp.key, TierKind::HostDram, sp.dram_frame);
                    }
                } else {
                    // Spill failed or was aborted: keep the DRAM copy tracked in LRU.
                    if self.frame_valid_published_on_tier(sp.key, sp.dram_frame, host_tier) {
                        self.policy
                            .eviction
                            .on_insert_cold(TierKind::HostDram, sp.key, sp.dram_frame);
                    }
                }
                retired += 1;
            } else {
                idx += 1;
            }
        }
        retired
    }


    fn wait_pending_spill_for_key(&mut self, key: ObjectKey) -> Result<(), CacheError> {
        while self.pending_spills.iter().any(|p| p.key == key) {
            let _ = self.poll_peers_nonblocking_inner(false);
            if self.reap_completed_spills() == 0 {
                let _ = self.submit_staged_nvme();
                let _ = self
                    .engine
                    .wait_nvme_completion(Tracked(self.caps.instance.borrow()));
                let _ = self.reap_completed_spills();
            }
        }
        Ok(())
    }

    fn kick_async_spills(&mut self) -> Result<(), CacheError> {
        let Some(wm) = self.policy.tiering.dram_spill_watermark() else {
            return Ok(());
        };
        if self.engine.nvme_tier().is_none() {
            return Ok(());
        }
        let host_tier = self.engine.host_tier();
        self.reap_completed_spills();
        let _ = self.reclaim_draining(host_tier, 32);
        let mut staged_any = false;
        while self.engine.core().tier_ready_count(host_tier).unwrap()
            <= wm.high_water_free_frames
            && self.pending_spills.len() < wm.max_in_flight
        {
            let Some((dk, df)) = self.select_evictable_victim(TierKind::HostDram) else {
                break;
            };
            if !self.frame_valid_published_on_tier(dk, df, host_tier) {
                self.stats.policy_victims_rejected += 1;
                continue;
            }
            if self.try_drop_transient_victim(dk, TierKind::HostDram, host_tier, df)? {
                continue;
            }
            // If key already has a replica on NVMe, drop the DRAM copy immediately (zero NVMe write).
            if self.has_matching_nvme_replica(dk, df) {
                let _ = self.drain_victim(df);
                let _ = self.reclaim_draining(host_tier, 32);
                self.remove_evicted_frame(dk, TierKind::HostDram, df);
                continue;
            }
            if self.ensure_tier_space(TierKind::LocalNvme).is_err() {
                self.policy.eviction.on_insert_cold(TierKind::HostDram, dk, df);
                break;
            }
            if self.frame_matches_key_tier(dk, df, host_tier) {
                match self.stage_dram_to_nvme_one(df) {
                    Ok((nf, ticket)) => {
                        self.pending_spills.push(PendingSpill {
                            key: dk,
                            dram_frame: df,
                            nvme_frame: nf,
                            ticket,
                        });
                        staged_any = true;
                    }
                    Err(_) => {
                        self.policy.eviction.on_insert_cold(TierKind::HostDram, dk, df);
                        break;
                    }
                }
            }
        }
        if staged_any {
            let _ = self.submit_staged_nvme();
        }
        Ok(())
    }


    fn frame_valid_published_on_tier(
        &self,
        expected_key: ObjectKey,
        frame: FrameId,
        expected_tier: TierId,
    ) -> bool {
        self.frame_matches_key_tier(expected_key, frame, expected_tier)
    }

    /// Ensure at least one free frame is available in `tier_kind`'s `ready_queue`.
    ///
    /// **Verified Enforcement**:
    /// - Out-of-bounds, wrong-tier, or non-published `FrameId`s suggested by an
    ///   unverified [`EvictionPolicy`] are safely rejected without corrupting state.
    /// - Actively remote-leased frames are fenced via `drain_and_evict_frame_across_peers`
    ///   (cooperative release -> Option-A fenced `LOCAL_INV + ibv_dealloc_mw`) prior to
    ///   reclamation.
    /// - Actively locally-leased frames (`HostLeaseGuard` / `GpuLeaseGuard`) are never
    ///   reclaimed prematurely by `CacheCore::reclaim_draining`.
    fn ensure_tier_space(&mut self, tier_kind: TierKind) -> Result<(), CacheError> {
        let tier_id = self
            .tier_id_for(tier_kind)
            .ok_or(CacheError::Core(CoreError::UnsupportedTier))?;
        let _ = self.reclaim_draining(tier_id, 16);
        if tier_kind == TierKind::HostDram {
            let _ = self.reap_completed_spills();
        }
        if self.engine.core().tier_ready_count(tier_id).unwrap() != 0 {
            return Ok(());
        }

        let max_attempts = self.engine.core().frame_count().saturating_mul(2) + 16;
        let mut attempts = 0usize;
        while self.engine.core().tier_ready_count(tier_id).unwrap() == 0 {
            if attempts >= max_attempts {
                return Err(CacheError::Core(CoreError::CapacityExhausted));
            }
            attempts += 1;

            if tier_kind == TierKind::HostDram {
                // Proactively top up async QD=64 spills before falling back to sync eviction
                // so write bursts never fall off the QD=1 sync-spill cliff.
                if let Some(wm) = self.policy.tiering.dram_spill_watermark() {
                    if self.engine.nvme_tier().is_some()
                        && self.pending_spills.len() < wm.max_in_flight
                    {
                        let _ = self.kick_async_spills();
                        if self.engine.core().tier_ready_count(tier_id).unwrap() != 0 {
                            return Ok(());
                        }
                    }
                }
                if !self.pending_spills.is_empty() {
                    let _ = self.submit_staged_nvme();
                    let _ = self
                        .engine
                        .wait_nvme_completion(Tracked(self.caps.instance.borrow()));
                    let _ = self.reap_completed_spills();
                    let _ = self.reclaim_draining(tier_id, 16);
                    if self.engine.core().tier_ready_count(tier_id).unwrap() != 0 {
                        return Ok(());
                    }
                }
            }

            let Some((vkey, vframe)) = self.select_evictable_victim(tier_kind) else {
                let _ = self.poll_peers_nonblocking_inner(false);
                let _ = self.reclaim_draining(tier_id, 16);
                if self.engine.core().tier_ready_count(tier_id).unwrap() != 0 {
                    return Ok(());
                }
                // The LRU can be empty while its victims are still being spilled.
                // Wait for another completion before reporting exhausted capacity.
                if tier_kind == TierKind::HostDram && !self.pending_spills.is_empty() {
                    continue;
                }
                return Err(CacheError::Core(CoreError::CapacityExhausted));
            };

            // Verified Enforcement Check 1: validate policy hint against CacheCore truth.
            if !self.frame_valid_published_on_tier(vkey, vframe, tier_id) {
                self.stats.policy_victims_rejected += 1;
                continue;
            }

            if self.try_drop_transient_victim(vkey, tier_kind, tier_id, vframe)? {
                continue;
            }

            // Preserve a peer-warmed DRAM replica if its backing NVMe frame is evicted.
            if tier_kind == TierKind::LocalNvme {
                if let Some(df) = self.lookup_tier_fast(vkey, TierKind::HostDram, self.engine.host_tier()) {
                    self.promote_donor_nvme_frame(vkey, df);
                }
            }

            // Optional cascading demotion to colder tier before evicting victim.
            if let Some(demote_to) = self.policy.tiering.demote_on_evict(tier_kind, vkey) {
                match (tier_kind, demote_to) {
                    (TierKind::GpuVram, TierKind::HostDram) => {
                        let host_tier = self.engine.host_tier();
                        if self
                            .lookup_tier_fast(vkey, TierKind::HostDram, host_tier)
                            .is_none()
                            && self.ensure_tier_space(TierKind::HostDram).is_ok()
                        {
                            if let Ok((_v, new_df)) = self.copy_hop_internal(vframe, host_tier) {
                                self.index_insert(TierKind::HostDram, vkey, new_df);
                                self.policy
                                    .eviction
                                    .on_insert(TierKind::HostDram, vkey, new_df);
                            }
                        }
                    }
                    (TierKind::HostDram, TierKind::LocalNvme) => {
                        if self.engine.nvme_tier().is_some() {
                            if !self.has_matching_nvme_replica(vkey, vframe)
                                && self.ensure_tier_space(TierKind::LocalNvme).is_ok()
                            {
                                let _ = self.submit_staged_nvme();
                                let mut spilled = self.engine.spill_host_to_nvme_sync(
                                    Tracked(self.caps.instance.borrow()),
                                    Tracked(self.caps.shares.borrow_mut()),
                                    vkey,
                                );
                                // Never silently drop a cold block on transient ring/lease pressure:
                                // drain one NVMe completion and retry once before giving up.
                                if spilled.is_err() {
                                    let _ = self.submit_staged_nvme();
                                    let _ = self.engine.wait_nvme_completion(Tracked(
                                        self.caps.instance.borrow(),
                                    ));
                                    let _ = self.reap_completed_spills();
                                    if self.frame_matches_key_tier(vkey, vframe, tier_id)
                                        && !self.has_matching_nvme_replica(vkey, vframe)
                                        && self.ensure_tier_space(TierKind::LocalNvme).is_ok()
                                    {
                                        spilled = self.engine.spill_host_to_nvme_sync(
                                            Tracked(self.caps.instance.borrow()),
                                            Tracked(self.caps.shares.borrow_mut()),
                                            vkey,
                                        );
                                    }
                                }
                                if let Ok(new_nf) = spilled {
                                    self.stats.nvme_spills += 1;
                                    self.index_insert(TierKind::LocalNvme, vkey, new_nf);
                                    self.policy
                                        .eviction
                                        .on_insert(TierKind::LocalNvme, vkey, new_nf);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            // Verified Enforcement Check 2: fence active remote RDMA leases and transition
            // to Draining, then reclaim only when CacheCore proves zero active leases remain.
            let _ = self.drain_victim(vframe);
            self.remove_evicted_frame(vkey, tier_kind, vframe);
            let _ = self.poll_peers_nonblocking_inner(false);
            let _ = self.reclaim_draining(tier_id, 16);

            if self.engine.core().frame_state(vframe).unwrap() != STATE_EMPTY {
                // Victim is still held by an active local lease or unresolved fence.
                // CacheCore strictly prevents premature reclamation.
                self.stats.policy_victims_pinned += 1;
            }
        }
        Ok(())
    }
}

} // verus!

impl<'a, T, E, P, R> VeriCache<'a, T, E, P, R, DefaultDeviceRuntime>
where
    T: ByteTransport + 'static,
    E: EvictionPolicy,
    P: TieringPolicy,
    R: PeerRoutingPolicy,
{
    /// Open a cache with the default runtime for the duration of `f`.
    pub fn with_session<F, Out>(
        config: StorageConfig,
        peers: Vec<PeerLink<T>>,
        policy: PolicySet<E, P, R>,
        f: F,
    ) -> Result<Out, CacheError>
    where
        F: FnOnce(&mut VeriCache<'_, T, E, P, R>) -> Result<Out, CacheError>,
    {
        Self::with_runtime_session(config, peers, policy, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{CascadeTiering, DefaultPolicy, LruEviction, ProbeAllPeers};
    use crate::runtime::resources::NvmeConfig;
    use crate::runtime::resources::StorageConfig;
    use crate::runtime::transport::NoTransport;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_nvme_dir(tag: &str) -> PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("unit-nvme")
            .join(format!("vericache_cache_unit_{tag}_{pid}_{n}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp nvme dir");
        dir
    }

    fn key(id: u64) -> ObjectKey {
        ObjectKey([id, id.wrapping_mul(0x9e37_79b9_7f4a_7c15), 0xabcd, 0x1234])
    }

    #[test]
    fn push_request_mode_uses_the_reserved_high_bits() {
        use vericache_core::backends::rdma::protocol::encode_control_payload;

        for (bits, mode) in [PushMode::Dram, PushMode::Gdr, PushMode::Auto].into_iter().enumerate() {
            for seq in [1, PUSH_SEQUENCE_MASK] {
                let request_id = mode.request_id(seq).unwrap();
                let wire = encode_control_payload(ControlPayload::PushRequest {
                    request_id,
                    key: key(17),
                    version: VersionId { origin_node: 1, seq: 1 },
                });
                let Some(ControlPayload::PushRequest { request_id: decoded, .. }) = decode_control_payload(&wire) else {
                    panic!("expected a PushRequest");
                };
                assert_eq!(decoded & PUSH_SEQUENCE_MASK, seq);
                assert_eq!(decoded >> PUSH_MODE_SHIFT, bits as u64);
                assert_eq!(PushMode::try_from((decoded >> PUSH_MODE_SHIFT) as u32), Ok(mode));
                assert_ne!(decoded, PUSH_PUBLISHED | seq);
            }
        }
        assert_eq!(PushMode::Auto.request_id(PUSH_SEQUENCE_MASK + 1), Err(CoreError::SequenceExhausted));
        assert_eq!(PushMode::try_from(3), Err(CoreError::InvalidArgument));
    }

    #[test]
    fn push_modes_choose_available_tiers_in_order() -> Result<(), CacheError> {
        let destination = |mode: PushMode, gpu_ready| {
            mode.targets().iter().find_map(|&(_, tier)| {
                (tier == TierKind::HostDram || gpu_ready).then_some(tier)
            })
        };
        assert_eq!(destination(PushMode::Dram, true), Some(TierKind::HostDram));
        assert_eq!(destination(PushMode::Gdr, true), Some(TierKind::GpuVram));
        assert_eq!(destination(PushMode::Gdr, false), None);
        assert_eq!(destination(PushMode::Auto, true), Some(TierKind::GpuVram));
        assert_eq!(destination(PushMode::Auto, false), Some(TierKind::HostDram));

        VeriCache::<NoTransport, _, _, _>::with_session(
            StorageConfig::new(0, 4096, 2),
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let k = key(17);
                cache.put_host(k, &[7; 4096])?;
                let host = cache.engine.host_tier();
                for mode in [PushMode::Dram, PushMode::Auto] {
                    assert!(matches!(cache.push_source(k, mode, false)?, Some((WriteTarget::Host, tier)) if tier == host));
                }
                assert!(cache.push_source(k, PushMode::Gdr, false)?.is_none());
                assert!(cache.push_source(key(18), PushMode::Auto, false)?.is_none());
                Ok(())
            },
        )
    }

    #[test]
    fn verified_ready_queue_allows_holding_the_first_frame_and_restoring_the_rest() {
        // Host and device writes reserve through the same frozen ready queue.
        VeriCache::<NoTransport, _, _, _>::with_session(
            StorageConfig::new(0, 4096, 3),
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let top = cache.engine.begin_host_write(key(0))?;
                let middle = cache.engine.begin_host_write(key(0))?;
                let first = cache.engine.begin_host_write(key(0))?;
                let top_id = top.frame();
                let first_id = first.frame();
                assert_eq!(first_id.0 + 2, top_id.0);
                assert_eq!(first_id.0 + 1, middle.frame().0);
                cache.engine.abort_host_write(middle);
                cache.engine.abort_host_write(top);
                let next = cache.engine.begin_host_write(key(0))?;
                assert_eq!(next.frame(), top_id);
                assert_eq!(cache.engine.core().frame_state(first_id), Some(vericache_core::frame::STATE_INITIALIZING));
                cache.engine.abort_host_write(next);
                cache.engine.abort_host_write(first);
                Ok(())
            },
        ).unwrap();
    }

    verus! {
    // Publish a verified host frame and register it exactly as a completed RDMA pull.
    fn publish_transient_remote(
        cache: &mut VeriCache<'_, NoTransport, LruEviction, CascadeTiering, ProbeAllPeers>,
        key: ObjectKey,
    ) -> Result<FrameId, CacheError> {
        let (_, frame) = cache.engine.put_host(Tracked(cache.caps.instance.borrow()), key, &[0x42; 4096])?;
        cache.index_remote_fetch(key, TierKind::HostDram, frame);
        Ok(frame)
    }
    #[test]
    fn stale_remote_hit_does_not_reclaim_recycled_frame() {
        VeriCache::<NoTransport, _, _, _>::with_session(
            StorageConfig::new(0, 4096, 1),
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let old = key(0);
                let frame = publish_transient_remote(cache, old)?;
                cache.ensure_tier_space(TierKind::HostDram)?;
                assert_eq!(cache.contains_local(old), None);

                let new = key(1);
                assert_eq!(publish_transient_remote(cache, new)?, frame);
                cache.reclaim_transient_remote_frames([(old, TierKind::HostDram, frame)]);
                assert!(cache.transient_remote_frames.contains(&frame));
                assert_eq!(cache.contains_local(new), Some(HitLocation::LocalDram));
                cache.reclaim_transient_remote_frames([(new, TierKind::HostDram, frame)]);
                assert_eq!(cache.contains_local(new), None);
                assert!(cache.transient_remote_frames.is_empty());
                Ok(())
            },
        )
        .unwrap();
    }

    #[test]
    fn remote_fetch_reclaim_waits_for_overlapping_lease_then_releases_frame() {
        VeriCache::<NoTransport, _, _, _>::with_session(
            StorageConfig::new(0, 4096, 1),
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let k = key(0);
                let frame = publish_transient_remote(cache, k)?;
                let lease = cache.engine.get_lease_host(
                    Tracked(cache.caps.instance.borrow()),
                    Tracked(cache.caps.shares.borrow_mut()),
                    k,
                )?.expect("overlapping chunk lease");

                cache.reclaim_transient_remote_frames([(k, TierKind::HostDram, frame)]);
                assert_eq!(cache.deferred_transient_remote, [(k, TierKind::HostDram, frame)]);
                cache.poll()?;
                assert_eq!(cache.contains_local(k), Some(HitLocation::LocalDram));
                cache.release_local_lease_raw(lease.handle, lease.cap, Ticket::NONE)?;
                cache.poll()?;
                assert_eq!(cache.contains_local(k), None);
                assert!(cache.transient_remote_frames.is_empty());
                assert!(cache.deferred_transient_remote.is_empty());
                let host = cache.engine.host_tier();
                assert_eq!(cache.engine.core().tier_ready_count(host).unwrap(), 1);
                Ok(())
            },
        ).unwrap();
    }
    } // verus!

    #[test]
    fn remote_fetches_drop_without_nvme_writes_under_both_eviction_paths() {
        let nvme_dir = temp_nvme_dir("remote_no_spill");
        let cfg = StorageConfig::new(0, 4096, 1).with_nvme(NvmeConfig::new(&nvme_dir, 4));
        let res = VeriCache::<NoTransport, _, _, _>::with_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let k = key(0);
                let frame = publish_transient_remote(cache, k)?;
                cache.reclaim_transient_remote_frames([(k, TierKind::HostDram, frame)]);
                assert_eq!(cache.contains_local(k), None);

                publish_transient_remote(cache, k)?;
                cache.ensure_tier_space(TierKind::HostDram)?;
                assert_eq!(cache.contains_local(k), None);

                publish_transient_remote(cache, k)?;
                cache.policy.tiering = CascadeTiering::serving_dram_first(1, 4);
                cache.kick_async_spills()?;
                assert!(cache.pending_spills.is_empty());
                assert_eq!(cache.contains_local(k), None);
                assert_eq!(cache.stats.nvme_spills, 0);
                assert!(cache.transient_remote_frames.is_empty());
                let nvme = cache.engine.nvme_tier().unwrap();
                assert_eq!(cache.engine.core().tier_ready_count(nvme).unwrap(), 4);
                Ok(())
            },
        );
        let _ = std::fs::remove_dir_all(nvme_dir);
        res.unwrap();
    }

    #[test]
    fn cpu_only_runtime_supports_host_io_and_eviction() -> Result<(), CacheError> {
        use crate::runtime::{CpuOnlyRuntime, NoDeviceSlot, NoDeviceStream};

        let mut storage =
            NodeStorage::<CpuOnlyRuntime>::new_with_runtime(StorageConfig::new(0, 4096, 1))?;
        let mut attached = storage.attach_tiers()?;
        let mut cache: VeriCache<'_, NoTransport, _, _, _, CpuOnlyRuntime> =
            attached.open_cache(Vec::new(), DefaultPolicy::default())?;
        assert!(cache.engine().device().is_none());
        assert!(!cache.is_host_pinned());

        let first = key(1);
        let data = vec![0xa5; 4096];
        let version = cache.put_host(first, &data)?;
        let mut dst = vec![0; data.len()];
        let hit = cache.get_into_host(first, &mut dst)?.expect("host hit");
        assert_eq!(hit.version, version);
        assert_eq!(hit.location, HitLocation::LocalDram);
        assert_eq!(dst, data);

        {
            let mut lease = cache.lease_host(first)?.expect("host lease");
            assert_eq!(lease.version(), version);
            dst.fill(0);
            lease.copy_into(&mut dst)?;
            assert_eq!(dst, data);
        }

        assert!(matches!(
            cache.put_gpu(first, &mut NoDeviceStream, &mut NoDeviceSlot),
            Err(CacheError::Core(CoreError::UnsupportedTier))
        ));
        assert!(matches!(
            cache.lease_gpu(first),
            Err(CacheError::Core(CoreError::UnsupportedTier))
        ));

        let second = key(2);
        let version = cache.put(second, data.as_slice())?;
        assert!(cache.get_into_host(first, &mut dst)?.is_none());
        assert_eq!(
            cache.get(second, &mut dst)?.expect("host hit").version,
            version
        );
        assert!(cache.evict_from_tier(second, TierKind::HostDram)?);
        assert!(cache.lease_host(second)?.is_none());
        cache.shutdown()
    }

    #[test]
    fn host_write_batch_skip_dedup_and_abort() {
        let mut cfg = StorageConfig::new(0, 4096, 16);
        cfg.max_leases = 256;

        VeriCache::<NoTransport, _, _, _>::with_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                assert!(!cache.is_host_pinned());

                // Pre-populate key(0) via regular put_host.
                let k0 = key(0);
                let data0 = vec![0xA5u8; 4096];
                cache.put_host(k0, &data0)?;

                // Batch contains existing key(0), unique new keys(1..=4), and duplicate key(2).
                let batch = vec![k0, key(1), key(2), key(2), key(3), key(4)];
                let mut seen_indices = Vec::new();
                let mut seen_addrs = HashSet::new();
                let mut flushes = 0usize;

                let written = cache.with_host_write_batch(
                    &batch,
                    |gi, addr| {
                        assert_ne!(addr, 0);
                        assert_eq!(addr % 4096, 0);
                        assert!(seen_addrs.insert(addr), "distinct frame addresses per chunk");
                        seen_indices.push(gi);
                        Ok(())
                    },
                    || {
                        flushes += 1;
                        Ok(())
                    },
                )?;
                assert_eq!(written, batch.len());
                // key(0) skipped, duplicate key(2) at index 3 skipped -> 4 unique new keys.
                assert_eq!(seen_indices, vec![1, 2, 4, 5]);
                assert_eq!(flushes, 1);

                // Verify all keys are resident via contains_batch_local.
                let locs = cache.contains_batch_local(&batch);
                assert!(locs.iter().all(|l| *l == Some(HitLocation::LocalDram)));

                // Verify error path drains on_flush and aborts reserved frames without leaking.
                let host_tier = cache.engine().host_tier();
                let free_before = cache.engine().core().tier_ready_count(host_tier).unwrap();
                let fail_keys = vec![key(10), key(11), key(12)];
                let mut fail_flushes = 0usize;
                let err_res = cache.with_host_write_batch(
                    &fail_keys,
                    |gi, _addr| {
                        if gi == 2 {
                            return Err(CacheError::Init("simulated dma enqueue error".into()));
                        }
                        Ok(())
                    },
                    || {
                        fail_flushes += 1;
                        Ok(())
                    },
                );
                assert!(err_res.is_err());
                assert_eq!(fail_flushes, 1, "on_flush must drain stream before aborting");
                let free_after = cache.engine().core().tier_ready_count(host_tier).unwrap();
                assert_eq!(free_before, free_after, "zero leaked frames on error abort");
                assert!(cache.contains_local(key(10)).is_none());
                assert!(cache.contains_local(key(11)).is_none());
                assert!(cache.contains_local(key(12)).is_none());

                let flush_err = cache.with_host_write_batch(
                    &fail_keys,
                    |_, _| Ok(()),
                    || Err(CacheError::Init("simulated DMA completion error".into())),
                );
                assert!(flush_err.is_err());
                assert_eq!(cache.engine().core().tier_ready_count(host_tier), Some(free_before));
                assert!(fail_keys.iter().all(|&key| cache.contains_local(key).is_none()));

                Ok(())
            },
        )
        .expect("host_write_batch_skip_dedup_and_abort");
    }

    #[test]
    fn gpu_read_batch_chunking_nvme_qd64_and_lease_headroom() {
        let nvme_dir = temp_nvme_dir("batch_qd64");
        // 48 DRAM frames + 96 NVMe frames, max_leases = 256 (and queue_depth = 128).
        let mut cfg = StorageConfig::new(0, 4096, 48).with_nvme(NvmeConfig {
            dir: nvme_dir.clone(),
            nvme_frames: 96,
            queue_depth: 128,
        });
        cfg.max_leases = 256;

        let res = VeriCache::<NoTransport, _, _, _>::with_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                // Insert 80 keys: first ~32 spill to NVMe, last ~48 stay in DRAM.
                let keys: Vec<ObjectKey> = (0..80u64).map(key).collect();
                let buf = vec![0x3Cu8; 4096];
                for &k in &keys {
                    cache.put_host(k, &buf)?;
                }

                // Batch contains all 80 keys + 10 missing keys -> crosses effective_chunk (=48).
                let mut query = keys.clone();
                for i in 1000..1010u64 {
                    query.push(key(i));
                }

                let mut hit_count = 0usize;
                let mut flush_count = 0usize;
                let hits = cache.with_gpu_read_batch(
                    &query,
                    |gi, src| {
                        assert!(gi < 80);
                        match src {
                            BatchReadSource::PageableHost(addr) => {
                                assert_ne!(addr, 0);
                                assert_eq!(addr % 4096, 0);
                            }
                            BatchReadSource::GpuDevice(_) | BatchReadSource::PinnedHost(_) => {
                                panic!("expected pageable Host lease in CPU-only test");
                            }
                        }
                        hit_count += 1;
                        Ok(())
                    },
                    || {
                        flush_count += 1;
                        Ok(())
                    },
                )?;

                assert_eq!(hit_count, 80);
                assert!(flush_count >= 2, "expected multiple chunks for 80 hits with 48 DRAM frames");
                assert!(hits[..80].iter().all(|h| h.is_some()));
                assert!(hits[80..].iter().all(|h| h.is_none()));
                assert!(cache.stats().nvme_hits > 0, "expected NVMe warm hits");
                assert_eq!(
                    cache.engine().core().free_lease_count(),
                    256,
                    "all leases must be released after batch read"
                );
                Ok(())
            },
        );

        let _ = std::fs::remove_dir_all(&nvme_dir);
        res.expect("gpu_read_batch_chunking_nvme_qd64_and_lease_headroom");
    }

    #[test]
    fn nvme_two_hit_promotion_gate_reclaims_first_hit_and_promotes_second() {
        let nvme_dir = temp_nvme_dir("two_hit_promo");
        let mut cfg = StorageConfig::new(0, 4096, 8).with_nvme(NvmeConfig {
            dir: nvme_dir.clone(),
            nvme_frames: 32,
            queue_depth: 64,
        });
        cfg.max_leases = 128;

        let res = VeriCache::<NoTransport, _, _, _>::with_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let buf = vec![0x5Au8; 4096];
                // Fill DRAM (8) and spill 4 keys (0..4) to NVMe.
                for i in 0..12u64 {
                    cache.put_host(key(i), &buf)?;
                }
                assert_eq!(cache.contains_local(key(0)), Some(HitLocation::LocalNvme));
                assert_eq!(cache.contains_local(key(1)), Some(HitLocation::LocalNvme));

                // 1st NVMe batch read of key(0) and key(1): transient warm -> reclaimed immediately
                // after chunk flush (back to LocalNvme, zero DRAM retention thrash!).
                let q = vec![key(0), key(1)];
                let hits1 = cache.with_gpu_read_batch(&q, |_, _| Ok(()), || Ok(()))?;
                assert_eq!(hits1[0].unwrap().location, HitLocation::LocalNvme);
                assert_eq!(hits1[1].unwrap().location, HitLocation::LocalNvme);
                assert_eq!(
                    cache.contains_local(key(0)),
                    Some(HitLocation::LocalNvme),
                    "1st NVMe hit must reclaim transient DRAM frame"
                );
                assert_eq!(
                    cache.contains_local(key(1)),
                    Some(HitLocation::LocalNvme),
                    "1st NVMe hit must reclaim transient DRAM frame"
                );

                // 2nd NVMe batch read of key(0): passes 2-hit gate -> promoted & retained in DRAM!
                let hits2 = cache.with_gpu_read_batch(&[key(0)], |_, _| Ok(()), || Ok(()))?;
                assert_eq!(hits2[0].unwrap().location, HitLocation::LocalNvme);
                assert_eq!(
                    cache.contains_local(key(0)),
                    Some(HitLocation::LocalDram),
                    "2nd NVMe hit must promote into DRAM"
                );

                // 3rd read hits DRAM directly.
                let hits3 = cache.with_gpu_read_batch(&[key(0)], |_, _| Ok(()), || Ok(()))?;
                assert_eq!(hits3[0].unwrap().location, HitLocation::LocalDram);
                assert_eq!(cache.engine().core().free_lease_count(), 128);
                Ok(())
            },
        );

        let _ = std::fs::remove_dir_all(&nvme_dir);
        res.expect("nvme_two_hit_promotion_gate_reclaims_first_hit_and_promotes_second");
    }

    #[test]
    fn gpu_read_batch_pipelined_double_buffer_overlap_and_error_lease_cleanup() {
        let nvme_dir = temp_nvme_dir("pipelined_dbuf");
        let mut cfg = StorageConfig::new(0, 4096, 32).with_nvme(NvmeConfig {
            dir: nvme_dir.clone(),
            nvme_frames: 96,
            queue_depth: 128,
        });
        cfg.max_leases = 256;

        let res = VeriCache::<NoTransport, _, _, _>::with_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let buf = vec![0x77u8; 4096];
                let keys: Vec<ObjectKey> = (0..64u64).map(key).collect();
                for &k in &keys {
                    cache.put_host(k, &buf)?;
                }

                // Append misses at the end to verify miss handling in pipelined path.
                let mut query = keys.clone();
                for i in 500..508u64 {
                    query.push(key(i));
                }

                // Track slot emit/sync sequence to prove true double-buffered overlap:
                // emit(0) -> emit(1) -> sync(0) -> emit(0) -> sync(1) -> ... -> sync(last).
                let events: std::cell::RefCell<Vec<(&'static str, usize)>> =
                    std::cell::RefCell::new(Vec::new());
                let in_flight_slots = std::cell::RefCell::new([false; 2]);
                let mut total_emitted = 0usize;

                let hits = cache.with_gpu_read_batch_pipelined(
                    &query,
                    |slot, entries| {
                        assert!(slot <= 1);
                        let mut slots = in_flight_slots.borrow_mut();
                        assert!(
                            !slots[slot],
                            "slot {slot} must be synced before reuse"
                        );
                        assert!(!entries.is_empty());
                        for &(gi, src) in entries {
                            assert!(gi < 64);
                            match src {
                                BatchReadSource::PageableHost(addr) => {
                                    assert_ne!(addr, 0);
                                    assert_eq!(addr % 4096, 0);
                                }
                                BatchReadSource::GpuDevice(_) | BatchReadSource::PinnedHost(_) => {
                                    panic!("expected pageable Host lease in CPU-only test");
                                }
                            }
                        }
                        slots[slot] = true;
                        total_emitted += entries.len();
                        events.borrow_mut().push(("emit", slot));
                        Ok(())
                    },
                    |slot| {
                        assert!(slot <= 1);
                        let mut slots = in_flight_slots.borrow_mut();
                        assert!(slots[slot], "sync called on idle slot {slot}");
                        slots[slot] = false;
                        events.borrow_mut().push(("sync", slot));
                        Ok(())
                    },
                )?;

                let events = events.into_inner();
                let in_flight_slots = in_flight_slots.into_inner();
                assert_eq!(total_emitted, 64);
                assert!(hits[..64].iter().all(|h| h.is_some()));
                assert!(hits[64..].iter().all(|h| h.is_none()));
                assert!(!in_flight_slots[0] && !in_flight_slots[1]);
                // Verify true double-buffered overlap: first two events must be emit(0), emit(1), then sync(0).
                assert!(events.len() >= 6, "expected >=3 chunks, got {events:?}");
                assert_eq!(events[0], ("emit", 0));
                assert_eq!(events[1], ("emit", 1));
                assert_eq!(events[2], ("sync", 0));
                assert_eq!(cache.engine().core().free_lease_count(), 256);

                // Verify zero leaked leases when on_chunk_emit returns an error mid-pipeline.
                let mut emit_calls = 0usize;
                let err_emit = cache.with_gpu_read_batch_pipelined(
                    &keys,
                    |_slot, _entries| {
                        emit_calls += 1;
                        if emit_calls == 2 {
                            return Err(CacheError::Init("simulated emit failure".into()));
                        }
                        Ok(())
                    },
                    |_slot| Ok(()),
                );
                assert!(err_emit.is_err());
                assert_eq!(
                    cache.engine().core().free_lease_count(),
                    256,
                    "zero leaked leases on on_chunk_emit error"
                );

                // Verify zero leaked leases when on_chunk_sync returns an error mid-pipeline.
                let mut sync_calls = 0usize;
                let err_sync = cache.with_gpu_read_batch_pipelined(
                    &keys,
                    |_slot, _entries| Ok(()),
                    |_slot| {
                        sync_calls += 1;
                        if sync_calls == 1 {
                            return Err(CacheError::Init("simulated sync failure".into()));
                        }
                        Ok(())
                    },
                );
                assert!(err_sync.is_err());
                assert_eq!(
                    cache.engine().core().free_lease_count(),
                    256,
                    "zero leaked leases on on_chunk_sync error"
                );
                Ok(())
            },
        );

        let _ = std::fs::remove_dir_all(&nvme_dir);
        res.expect("gpu_read_batch_pipelined_double_buffer_overlap_and_error_lease_cleanup");
    }

    #[test]
    fn async_spill_watermark_burst_writes_keep_all_keys_resident() {
        use crate::policy::{CascadeTiering, LruEviction, PolicySet, ProbeAllPeers};

        let nvme_dir = temp_nvme_dir("async_spill_burst");
        let mut cfg = StorageConfig::new(0, 4096, 16).with_nvme(NvmeConfig {
            dir: nvme_dir.clone(),
            nvme_frames: 96,
            queue_depth: 128,
        });
        cfg.max_leases = 256;

        let policy = PolicySet::new(
            LruEviction::new(),
            CascadeTiering::serving_dram_first(8, 32),
            ProbeAllPeers,
        );

        let res = VeriCache::<NoTransport, _, _, _>::with_session(
            cfg,
            Vec::new(),
            policy,
            |cache| {
                // Burst-write 80 keys (> 16 DRAM capacity, fits in 16 DRAM + 96 NVMe)
                // via with_host_write_batch.
                let keys: Vec<ObjectKey> = (0..80u64).map(key).collect();
                let written = cache.with_host_write_batch(
                    &keys,
                    |_gi, addr| {
                        assert_ne!(addr, 0);
                        Ok(())
                    },
                    || Ok(()),
                )?;
                assert_eq!(written, 80);

                // Drain any in-flight async spills and verify ZERO cold blocks were dropped.
                for _ in 0..16 {
                    let _ = cache.poll()?;
                }
                let locs = cache.contains_batch_local(&keys);
                let missing = locs.iter().filter(|l| l.is_none()).count();
                assert_eq!(missing, 0, "no cold blocks may be silently dropped during burst spill");
                let nvme_count = locs
                    .iter()
                    .filter(|l| **l == Some(HitLocation::LocalNvme))
                    .count();
                assert!(nvme_count >= 60, "expected >=60 keys spilled to NVMe, got {nvme_count}");
                Ok(())
            },
        );

        let _ = std::fs::remove_dir_all(&nvme_dir);
        res.expect("async_spill_watermark_burst_writes_keep_all_keys_resident");
    }

    #[test]
    fn catalog_buckets_scale_with_total_frames() {
        // Small config keeps DEFAULT_BUCKETS (4096).
        let small_cfg = StorageConfig::new(0, 4096, 16);
        VeriCache::<NoTransport, _, _, _>::with_session(
            small_cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                assert_eq!(
                    cache.engine().core().catalog_bucket_count(),
                    vericache_core::catalog::DEFAULT_BUCKETS
                );
                Ok(())
            },
        )
        .expect("small catalog bucket check");

        // Two buckets per frame round up to 16384 buckets.
        let large_cfg = StorageConfig::new(0, 4096, 5000);
        VeriCache::<NoTransport, _, _, _>::with_session(
            large_cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                assert_eq!(cache.engine().core().catalog_bucket_count(), 16384);
                let k = key(42);
                let data = vec![0xABu8; 4096];
                cache.put_host(k, &data)?;
                let mut out = vec![0u8; 4096];
                let hit = cache.get_into_host(k, &mut out)?.expect("hit");
                assert_eq!(hit.location, HitLocation::LocalDram);
                assert_eq!(out, data);
                Ok(())
            },
        )
        .expect("scaled catalog bucket check");
    }

    #[test]
    fn stale_grant_revoked_during_ensure_tier_space_never_panics() {
        // Regression test for the live Run 1 panic:
        //   "swap_remove index (is 0) should be < len (is 0)"
        // Simulates `pending_inbound_grants` being mutated/emptied by peer revocation
        // inside `ensure_tier_space` between initial presence check and grant pop.
        #[derive(Debug, PartialEq, Eq)]
        struct FakeGrant {
            req_id: u64,
        }

        // Case 1: Single grant (pos=0) is revoked during `ensure_tier_space` -> len becomes 0.
        let mut grants = vec![FakeGrant { req_id: 101 }];
        assert!(grants.iter().any(|g| g.req_id == 101));
        // Simulate peer.rs:6023 removing revoked grant inside `ensure_tier_space` (Ok or Err):
        grants.clear();
        assert_eq!(pop_matching(&mut grants, |g| g.req_id == 101), None);

        // Case 2: Earlier grant (pos=0) is revoked during `ensure_tier_space`, shifting target
        // grant from index 1 -> index 0. Re-lookup finds and pops the exact matching grant.
        let mut grants2 = vec![FakeGrant { req_id: 201 }, FakeGrant { req_id: 202 }];
        assert!(grants2.iter().any(|g| g.req_id == 202));
        // Simulate peer.rs:6023 revoking req_id=201 via swap_remove(0) -> [202] at index 0.
        let _ = pop_matching(&mut grants2, |g| g.req_id == 201);
        assert_eq!(
            pop_matching(&mut grants2, |g| g.req_id == 202),
            Some(FakeGrant { req_id: 202 })
        );
        assert!(grants2.is_empty());
    }

    #[test]
    fn peer_nvme_reaped_frame_survives_dram_pressure() {
        let nvme_dir = temp_nvme_dir("peer_nvme_reap_survive");
        let mut cfg = StorageConfig::new(0, 4096, 4).with_nvme(NvmeConfig {
            dir: nvme_dir.clone(),
            nvme_frames: 16,
            queue_depth: 64,
        });
        cfg.max_leases = 128;

        let res = VeriCache::<NoTransport, _, _, _>::with_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let buf = vec![0x42u8; 4096];
                // Fill 4 DRAM frames and spill keys 0..2 to NVMe; keys 2..6 fill DRAM.
                for i in 0..6u64 {
                    cache.put_host(key(i), &buf)?;
                }
                assert_eq!(cache.contains_local(key(0)), Some(HitLocation::LocalNvme));
                assert_eq!(cache.contains_local(key(1)), Some(HitLocation::LocalNvme));

                // Stage async peer NVMe warm for key(0) and reap via reap_completed_peer_nvme_fetches.
                let nvme_tier = cache.engine().nvme_tier().unwrap();
                let nf0 = cache
                    .lookup_tier_fast(key(0), TierKind::LocalNvme, nvme_tier)
                    .expect("key(0) on NVMe");
                cache.ensure_tier_space(TierKind::HostDram)?;
                let (df0, ticket0) = cache.stage_nvme_to_dram_one(nf0)?;
                let _ = cache.submit_staged_nvme()?;
                cache.pending_peer_nvme_fetches.push(PendingPeerNvmeFetch {
                    peer_idx: 0,
                    req_id: 77,
                    key: key(0),
                    nvme_frame: nf0,
                    dram_frame: df0,
                    ticket: ticket0,
                });
                while !cache.pending_peer_nvme_fetches.is_empty() {
                    if cache.reap_completed_peer_nvme_fetches() == 0 {
                        std::thread::yield_now();
                    }
                }
                // Freshly reaped peer NVMe frame is now in DRAM at MRU.
                assert_eq!(cache.contains_local(key(0)), Some(HitLocation::LocalDram));

                // Subsequent ensure_tier_space(HostDram) (as in Phase 3 staging the next peer
                // NVMe warm for key(1)) must NOT evict key(0) before its ReadGrant completes.
                cache.ensure_tier_space(TierKind::HostDram)?;
                assert_eq!(
                    cache.contains_local(key(0)),
                    Some(HitLocation::LocalDram),
                    "just-reaped peer NVMe frame must not be immediately evicted by ensure_tier_space"
                );

                Ok(())
            },
        );

        let _ = std::fs::remove_dir_all(&nvme_dir);
        res.expect("peer_nvme_reaped_frame_survives_dram_pressure");
    }

    verus! {
    #[test]
    fn donor_nvme_warm_is_reclaimed_after_pending_request_and_lease_release() {
        let nvme_dir = temp_nvme_dir("donor_nvme_grant_release");
        let cfg = StorageConfig::new(0, 4096, 2).with_nvme(NvmeConfig::new(&nvme_dir, 4));
        let res = VeriCache::<NoTransport, _, _, _>::with_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let k = key(0);
                cache.put_host(k, &[0x42; 4096])?;
                assert!(cache.spill_key_to_nvme(k)?);
                let nvme_tier = cache.engine.nvme_tier().unwrap();
                let nf = cache.lookup_tier_fast(k, TierKind::LocalNvme, nvme_tier).unwrap();
                let (df, ticket) = cache.stage_nvme_to_dram_one(nf)?;
                cache.pending_peer_nvme_fetches.push(PendingPeerNvmeFetch {
                    peer_idx: 0, req_id: 1, key: k, nvme_frame: nf, dram_frame: df, ticket,
                });
                cache.drain_background_io();
                assert_eq!(cache.transient_donor_nvme.get(&df), Some(&k));
                assert_eq!(cache.contains_local(k), Some(HitLocation::LocalDram));

                cache.deferred_peer_fetches.push((0, 1, k));
                cache.poll()?;
                assert_eq!(cache.contains_local(k), Some(HitLocation::LocalDram));
                cache.deferred_peer_fetches.clear();

                let lease = cache.engine.get_lease_host(
                    Tracked(cache.caps.instance.borrow()),
                    Tracked(cache.caps.shares.borrow_mut()),
                    k,
                )?.expect("lease on the warmed frame");
                cache.poll()?;
                assert_eq!(cache.transient_donor_nvme.get(&df), Some(&k));
                cache.release_local_lease_raw(lease.handle, lease.cap, Ticket::NONE)?;

                cache.poll()?;
                assert_eq!(cache.contains_local(k), Some(HitLocation::LocalNvme));
                assert!(cache.transient_donor_nvme.is_empty());
                assert_eq!(cache.stats.nvme_spills, 1);
                let host = cache.engine.host_tier();
                assert_eq!(cache.engine.core().tier_ready_count(host).unwrap(), 2);
                Ok(())
            },
        );
        let _ = std::fs::remove_dir_all(nvme_dir);
        res.unwrap();
    }
    } // verus!

    #[test]
    fn window_aware_donor_throttle_and_requester_headroom_prevent_fake_misses() {
        // 1. Requester-side headroom leaves 25% of Type-2B windows free for LOCAL_INV CQE turnaround.
        assert_eq!(requester_peer_pipeline_cap(16, 16, 585), 12);
        assert_eq!(requester_peer_pipeline_cap(32, 16, 585), 16);
        assert_eq!(requester_peer_pipeline_cap(64, 32, 585), 32);
        assert_eq!(requester_peer_pipeline_cap(128, 128, 585), 64);
        assert_eq!(requester_peer_pipeline_cap(64, 32, 7), 7);
        assert_eq!(requester_peer_pipeline_cap(4, 16, 585), 3);
        assert_eq!(requester_peer_pipeline_cap(1, 16, 585), 1);
        assert_eq!(requester_peer_pipeline_cap(0, 16, 585), 0);

        // 2. Donor-side window throttle: with 2 free windows and 4 ready DRAM hits + 1 true miss,
        //    admits exactly 2 hits + 1 true miss immediately and parks 2 excess hits in
        //    `deferred_peer_fetches` (never feeding > bind_budget hits to `serve_bind`).
        let inbound: Vec<(u64, ObjectKey, bool /* is_ready_hit */)> = vec![
            (1, key(1), true),
            (2, key(2), true),
            (3, key(3), false), // true miss
            (4, key(4), true),
            (5, key(5), true),
        ];
        let mut bind_budget = 2usize;
        let mut immediate = Vec::new();
        let mut deferred = Vec::new();
        for (req_id, k, is_ready_hit) in inbound {
            if is_ready_hit {
                if admit_within_bind_budget(&mut bind_budget) {
                    immediate.push((req_id, k));
                } else {
                    deferred.push((req_id, k));
                }
            } else {
                immediate.push((req_id, k));
            }
        }
        assert_eq!(bind_budget, 0);
        assert_eq!(immediate, vec![(1, key(1)), (2, key(2)), (3, key(3))]);
        assert_eq!(deferred, vec![(4, key(4)), (5, key(5))]);

        // Next poll after LOCAL_INV frees 2 windows: deferred hits drain first in FIFO order.
        bind_budget = 2;
        let mut next_immediate = Vec::new();
        for (req_id, k) in deferred {
            assert!(admit_within_bind_budget(&mut bind_budget));
            next_immediate.push((req_id, k));
        }
        assert_eq!(next_immediate, vec![(4, key(4)), (5, key(5))]);
    }
}
