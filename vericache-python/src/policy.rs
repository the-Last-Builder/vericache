#![forbid(unsafe_code)]

//! Composable, unverified placement/eviction/routing policy traits.
//!
//! VeriCache separates **unverified policy** (heuristic hints on what to evict,
//! where to promote/demote, and which peers to probe) from **verified enforcement**
//! (`vericache-core::CacheCore` and `DistributedEngine`, which guarantee memory
//! safety, lease/RDMA MW fencing, and `VersionBinding` value integrity even if a
//! policy suggests an invalid, stale, or actively-leased `FrameId`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Mutex, RwLock};
use vericache_core::spec::{FrameId, ObjectKey, TierKind};

/// Consumer or producer memory domain at the API boundary (not a storage tier).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataDomain {
    Host,
    Gpu,
}

/// Observable location where a `get` / `lease` satisfied a request.
///
/// This metadata is purely diagnostic/statistical and does not alter data
/// correctness semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitLocation {
    LocalGpu,
    LocalDram,
    LocalNvme,
    RemotePeer { node_id: u64, gdr: bool },
}

/// Read-only descriptor of a connected remote peer passed to [`PeerRoutingPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerMeta {
    pub index: usize,
    pub node_id: u64,
    pub supports_gdr: bool,
    pub supports_host_rdma: bool,
}

/// Async DRAM -> NVMe spill watermark parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpillWatermark {
    /// Start proactive async NVMe spills when free DRAM frames drop to or below this count.
    pub high_water_free_frames: usize,
    /// Maximum number of concurrent in-flight `io_uring` NVMe spill operations.
    pub max_in_flight: usize,
}

// ============================================================================
// 1. EvictionPolicy: capacity victim selection (unverified hint)
// ============================================================================

/// Selects victim frames when a storage tier needs space.
///
/// Implementations are **unverified** and need not prove safety: if `select_victim`
/// returns a stale, out-of-bounds, or actively-leased `FrameId`, the verified
/// `DistributedEngine` enforcement layer safely drains/fences or rejects it.
pub trait EvictionPolicy {
    fn on_insert(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId);
    /// Insert a frame at the cold (LRU) tail so transient/cold-warmed entries are
    /// evicted first without displacing hot entries. Defaults to [`Self::on_insert`]
    /// for backwards compatibility with external policy wrappers.
    fn on_insert_cold(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId) {
        self.on_insert(tier, key, frame);
    }
    fn on_access(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId);
    fn on_remove(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId);
    /// Track a temporary frame for eviction without advertising a resident replica.
    fn on_insert_transient(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId) {
        self.on_insert(tier, key, frame);
    }
    fn on_remove_transient(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId) {
        self.on_remove(tier, key, frame);
    }
    fn select_victim(&mut self, tier: TierKind) -> Option<(ObjectKey, FrameId)>;
}

// ============================================================================
// 2. TieringPolicy: cross-tier placement, promotion, demotion & spill hints
// ============================================================================

/// Controls cross-tier movement (promotion on cold hit, demotion on eviction,
/// and proactive async DRAM -> NVMe spilling).
pub trait TieringPolicy {
    /// Keep a local replica after a remote fetch has been consumed.
    fn retain_remote_fetches(&self) -> bool {
        false
    }

    /// When `get` hits a cold/remote location, optionally promote into a hotter local tier.
    fn promote_on_hit(&self, from: HitLocation, consumer: DataDomain) -> Option<TierKind>;

    /// When a frame is evicted from `from`, optionally cascade-demote it to a colder local tier.
    fn demote_on_evict(&self, from: TierKind, _key: ObjectKey) -> Option<TierKind>;

    /// Optional proactive async DRAM -> NVMe spill watermark.
    fn dram_spill_watermark(&self) -> Option<SpillWatermark> {
        None
    }
}

// ============================================================================
// 3. PeerRoutingPolicy: remote peer probe order and RDMA/GDR preference
// ============================================================================

/// Controls which remote peers are probed on a local miss and in what order.
pub trait PeerRoutingPolicy {
    /// Append candidate peer indices (into `peers`) in probe order into `out`.
    fn probe_order(&self, key: ObjectKey, peers: &[PeerMeta], out: &mut Vec<usize>);

    /// Whether to prefer GPUDirect RDMA (`PullTarget::GpuGdr`) over Host RDMA
    /// for a given consumer domain and peer capability.
    fn prefer_gdr(&self, consumer: DataDomain, peer: &PeerMeta) -> bool {
        consumer == DataDomain::Gpu && peer.supports_gdr
    }

    fn on_remote_hit(&mut self, _key: ObjectKey, _peer_idx: usize) {}
    fn on_remote_miss(&mut self, _key: ObjectKey, _peer_idx: usize) {}
}

// ============================================================================
// Composable Policy Bundle
// ============================================================================

/// Composable bundle combining the three orthogonal policy traits.
pub struct PolicySet<E, P, R> {
    pub eviction: E,
    pub tiering: P,
    pub routing: R,
}

pub type DefaultPolicy = PolicySet<LruEviction, CascadeTiering, ProbeAllPeers>;

impl Default for DefaultPolicy {
    fn default() -> Self {
        Self {
            eviction: LruEviction::new(),
            tiering: CascadeTiering::default(),
            routing: ProbeAllPeers,
        }
    }
}

impl<E, P, R> PolicySet<E, P, R> {
    pub fn new(eviction: E, tiering: P, routing: R) -> Self {
        Self {
            eviction,
            tiering,
            routing,
        }
    }

    pub fn with_eviction<E2>(self, eviction: E2) -> PolicySet<E2, P, R> {
        PolicySet {
            eviction,
            tiering: self.tiering,
            routing: self.routing,
        }
    }

    pub fn with_tiering<P2>(self, tiering: P2) -> PolicySet<E, P2, R> {
        PolicySet {
            eviction: self.eviction,
            tiering,
            routing: self.routing,
        }
    }

    pub fn with_routing<R2>(self, routing: R2) -> PolicySet<E, P, R2> {
        PolicySet {
            eviction: self.eviction,
            tiering: self.tiering,
            routing,
        }
    }
}

// ============================================================================
// Built-in Eviction Policies
// ============================================================================

struct LruNode<K, V> {
    key: K,
    val: V,
    prev: Option<usize>,
    next: Option<usize>,
}

/// O(1) intrusive doubly-linked-list LRU tracker for a single tier.
pub struct LruList<K, V> {
    nodes: Vec<Option<LruNode<K, V>>>,
    free: Vec<usize>,
    map: HashMap<K, usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl<K: Eq + Hash + Copy, V: Copy> Default for LruList<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash + Copy, V: Copy> LruList<K, V> {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free: Vec::new(),
            map: HashMap::new(),
            head: None,
            tail: None,
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn insert(&mut self, key: K, val: V) {
        if let Some(&idx) = self.map.get(&key) {
            if let Some(node) = self.nodes[idx].as_mut() {
                node.val = val;
            }
            self.detach(idx);
            self.push_front(idx);
            return;
        }
        let idx = if let Some(free_idx) = self.free.pop() {
            self.nodes[free_idx] = Some(LruNode {
                key,
                val,
                prev: None,
                next: None,
            });
            free_idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(Some(LruNode {
                key,
                val,
                prev: None,
                next: None,
            }));
            idx
        };
        self.push_front(idx);
        self.map.insert(key, idx);
    }

    /// Insert `(key, val)` at the LRU tail without displacing MRU entries.
    /// If `key` is already tracked, updates its value in place without promoting it.
    pub fn insert_cold(&mut self, key: K, val: V) {
        if let Some(&idx) = self.map.get(&key) {
            if let Some(node) = self.nodes[idx].as_mut() {
                node.val = val;
            }
            return;
        }
        let idx = if let Some(free_idx) = self.free.pop() {
            self.nodes[free_idx] = Some(LruNode {
                key,
                val,
                prev: None,
                next: None,
            });
            free_idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(Some(LruNode {
                key,
                val,
                prev: None,
                next: None,
            }));
            idx
        };
        self.push_back(idx);
        self.map.insert(key, idx);
    }

    pub fn touch(&mut self, key: &K) -> Option<V> {
        let &idx = self.map.get(key)?;
        self.detach(idx);
        self.push_front(idx);
        self.nodes[idx].as_ref().map(|n| n.val)
    }

    pub fn pop_lru(&mut self) -> Option<(K, V)> {
        let idx = self.tail?;
        self.detach(idx);
        let node = self.nodes[idx].take()?;
        self.free.push(idx);
        self.map.remove(&node.key);
        Some((node.key, node.val))
    }

    pub fn remove(&mut self, key: &K) -> Option<V> {
        let idx = self.map.remove(key)?;
        self.detach(idx);
        let node = self.nodes[idx].take()?;
        self.free.push(idx);
        Some(node.val)
    }

    fn detach(&mut self, idx: usize) {
        let (prev, next) = {
            let n = self.nodes[idx].as_mut().expect("valid LRU node");
            (n.prev.take(), n.next.take())
        };
        match prev {
            Some(p) => self.nodes[p].as_mut().expect("prev node").next = next,
            None => self.head = next,
        }
        match next {
            Some(nx) => self.nodes[nx].as_mut().expect("next node").prev = prev,
            None => self.tail = prev,
        }
    }

    fn push_front(&mut self, idx: usize) {
        let old_head = self.head;
        {
            let n = self.nodes[idx].as_mut().expect("valid LRU node");
            n.prev = None;
            n.next = old_head;
        }
        if let Some(h) = old_head {
            self.nodes[h].as_mut().expect("head node").prev = Some(idx);
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
    }

    fn push_back(&mut self, idx: usize) {
        let old_tail = self.tail;
        {
            let n = self.nodes[idx].as_mut().expect("valid LRU node");
            n.prev = old_tail;
            n.next = None;
        }
        if let Some(t) = old_tail {
            self.nodes[t].as_mut().expect("tail node").next = Some(idx);
        } else {
            self.head = Some(idx);
        }
        self.tail = Some(idx);
    }
}

/// Bounded O(1) two-generation 2-hit promotion gate for NVMe -> DRAM reads.
///
/// The first NVMe hit records the key and returns `false` (transient read — DRAM copy
/// is reclaimed immediately after DMA with zero NVMe write amplification). A second hit
/// within two generations returns `true` so genuinely hot keys promote into DRAM.
pub struct NvmePromoFilter {
    current: HashSet<ObjectKey>,
    previous: HashSet<ObjectKey>,
    max_entries_per_gen: usize,
}

impl Default for NvmePromoFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl NvmePromoFilter {
    pub const DEFAULT_MAX_ENTRIES_PER_GEN: usize = 131_072;

    pub fn new() -> Self {
        Self::with_capacity_per_gen(Self::DEFAULT_MAX_ENTRIES_PER_GEN)
    }

    pub fn with_capacity_per_gen(max_entries_per_gen: usize) -> Self {
        Self {
            current: HashSet::new(),
            previous: HashSet::new(),
            max_entries_per_gen: max_entries_per_gen.max(1),
        }
    }

    /// Record an NVMe read hit for `key`. Returns `true` iff `key` has already been seen
    /// in the current or previous generation (2nd+ hit -> promote into DRAM).
    pub fn record_hit_and_should_promote(&mut self, key: ObjectKey) -> bool {
        if self.current.contains(&key) {
            return true;
        }
        let seen_prev = self.previous.contains(&key);
        if self.current.len() >= self.max_entries_per_gen {
            self.previous = std::mem::take(&mut self.current);
        }
        self.current.insert(key);
        seen_prev
    }
}

/// Per-tier O(1) LRU eviction policy across GPU VRAM, Host DRAM, and Local NVMe.
#[derive(Default)]
pub struct LruEviction {
    gpu: LruList<ObjectKey, FrameId>,
    dram: LruList<ObjectKey, FrameId>,
    nvme: LruList<ObjectKey, FrameId>,
}

impl LruEviction {
    pub fn new() -> Self {
        Self::default()
    }

    fn list_mut(&mut self, tier: TierKind) -> Option<&mut LruList<ObjectKey, FrameId>> {
        match tier {
            TierKind::GpuVram => Some(&mut self.gpu),
            TierKind::HostDram => Some(&mut self.dram),
            TierKind::LocalNvme => Some(&mut self.nvme),
            _ => None,
        }
    }
}

impl EvictionPolicy for LruEviction {
    fn on_insert(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId) {
        if let Some(list) = self.list_mut(tier) {
            list.insert(key, frame);
        }
    }

    fn on_insert_cold(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId) {
        if let Some(list) = self.list_mut(tier) {
            list.insert_cold(key, frame);
        }
    }

    fn on_access(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId) {
        if let Some(list) = self.list_mut(tier) {
            if list.touch(&key).is_none() {
                list.insert(key, frame);
            }
        }
    }

    fn on_remove(&mut self, tier: TierKind, key: ObjectKey, _frame: FrameId) {
        if let Some(list) = self.list_mut(tier) {
            let _ = list.remove(&key);
        }
    }

    fn select_victim(&mut self, tier: TierKind) -> Option<(ObjectKey, FrameId)> {
        self.list_mut(tier)?.pop_lru()
    }
}

/// Never evicts frames; surfaces `CapacityExhausted` when a tier is full.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoEviction;

impl EvictionPolicy for NoEviction {
    fn on_insert(&mut self, _tier: TierKind, _key: ObjectKey, _frame: FrameId) {}
    fn on_access(&mut self, _tier: TierKind, _key: ObjectKey, _frame: FrameId) {}
    fn on_remove(&mut self, _tier: TierKind, _key: ObjectKey, _frame: FrameId) {}
    fn select_victim(&mut self, _tier: TierKind) -> Option<(ObjectKey, FrameId)> {
        None
    }
}

// ============================================================================
// Built-in Tiering Policies
// ============================================================================

/// Default cascading tiering policy:
/// - Evicting from GPU HBM demotes to Host DRAM.
/// - Evicting from Host DRAM spills to Local NVMe.
/// - GPU reads hitting DRAM/NVMe promote into GPU HBM.
/// - Optional proactive async NVMe spill watermark for DRAM.
#[derive(Clone, Copy, Debug)]
pub struct CascadeTiering {
    pub retain_remote_fetches: bool,
    pub promote_gpu_on_cold_hit: bool,
    pub demote_gpu_to_dram: bool,
    pub demote_dram_to_nvme: bool,
    pub spill_watermark: Option<SpillWatermark>,
}

impl Default for CascadeTiering {
    fn default() -> Self {
        Self {
            retain_remote_fetches: false,
            promote_gpu_on_cold_hit: true,
            demote_gpu_to_dram: true,
            demote_dram_to_nvme: true,
            spill_watermark: None,
        }
    }
}

impl CascadeTiering {
    /// Serving-oriented policy for inference engines (e.g., vLLM) that already
    /// maintain their own large hot GPU KV cache:
    /// - Avoids write amplification from promoting cold DRAM/NVMe hits into a
    ///   secondary GPU HBM tier (reads stream directly via 1-hop pinned H2D).
    /// - Proactively spills cold DRAM frames to NVMe asynchronously via `io_uring`
    ///   before DRAM fills up.
    pub fn serving_dram_first(high_water_free_frames: usize, max_in_flight: usize) -> Self {
        let wm = if high_water_free_frames > 0 && max_in_flight > 0 {
            Some(SpillWatermark {
                high_water_free_frames,
                max_in_flight,
            })
        } else {
            None
        };
        Self {
            retain_remote_fetches: false,
            promote_gpu_on_cold_hit: false,
            demote_gpu_to_dram: true,
            demote_dram_to_nvme: true,
            spill_watermark: wm,
        }
    }
}

impl TieringPolicy for CascadeTiering {
    fn retain_remote_fetches(&self) -> bool {
        self.retain_remote_fetches
    }

    fn promote_on_hit(&self, from: HitLocation, consumer: DataDomain) -> Option<TierKind> {
        if !self.promote_gpu_on_cold_hit {
            return None;
        }
        match (consumer, from) {
            (DataDomain::Gpu, HitLocation::LocalDram | HitLocation::LocalNvme) => {
                Some(TierKind::GpuVram)
            }
            (DataDomain::Gpu, HitLocation::RemotePeer { gdr: false, .. }) => {
                Some(TierKind::GpuVram)
            }
            _ => None,
        }
    }

    fn demote_on_evict(&self, from: TierKind, _key: ObjectKey) -> Option<TierKind> {
        match from {
            TierKind::GpuVram if self.demote_gpu_to_dram => Some(TierKind::HostDram),
            TierKind::HostDram if self.demote_dram_to_nvme => Some(TierKind::LocalNvme),
            _ => None,
        }
    }

    fn dram_spill_watermark(&self) -> Option<SpillWatermark> {
        self.spill_watermark
    }
}

/// Never promotes on cold hit and never cascade-demotes on eviction.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoTiering;

impl TieringPolicy for NoTiering {
    fn promote_on_hit(&self, _from: HitLocation, _consumer: DataDomain) -> Option<TierKind> {
        None
    }

    fn demote_on_evict(&self, _from: TierKind, _key: ObjectKey) -> Option<TierKind> {
        None
    }
}

// ============================================================================
// Built-in Peer Routing Policies
// ============================================================================

/// Sequentially probes every connected peer on a local miss.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProbeAllPeers;

impl PeerRoutingPolicy for ProbeAllPeers {
    fn probe_order(&self, _key: ObjectKey, peers: &[PeerMeta], out: &mut Vec<usize>) {
        out.clear();
        for p in peers {
            out.push(p.index);
        }
    }
}

/// Probes the consistent-hash home peer first, then falls back to remaining peers.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConsistentHashPeers {
    pub fallback_to_others: bool,
}

impl PeerRoutingPolicy for ConsistentHashPeers {
    fn probe_order(&self, key: ObjectKey, peers: &[PeerMeta], out: &mut Vec<usize>) {
        out.clear();
        if peers.is_empty() {
            return;
        }
        let mut h = key.0[0] ^ key.0[1].wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let start = ((h ^ (h >> 31)) as usize) % peers.len();
        out.push(peers[start].index);
        if self.fallback_to_others {
            for offset in 1..peers.len() {
                out.push(peers[(start + offset) % peers.len()].index);
            }
        }
    }
}

const KEY_MIRROR_SHARDS: usize = 64;
const MAX_EVICTED_KEYS: usize = 65_536;
const TIER_BIT_GPU: u8 = 1 << 0;
const TIER_BIT_DRAM: u8 = 1 << 1;
const TIER_BIT_NVME: u8 = 1 << 2;

#[inline]
fn tier_to_idx(tier: TierKind) -> Option<u8> {
    match tier {
        TierKind::GpuVram => Some(0),
        TierKind::HostDram => Some(1),
        TierKind::LocalNvme => Some(2),
        _ => None,
    }
}

#[inline]
fn tier_to_bit(tier: TierKind) -> u8 {
    match tier {
        TierKind::GpuVram => TIER_BIT_GPU,
        TierKind::HostDram => TIER_BIT_DRAM,
        TierKind::LocalNvme => TIER_BIT_NVME,
        _ => 0,
    }
}

#[inline]
fn mask_to_loc(mask: u8) -> u8 {
    if (mask & TIER_BIT_GPU) != 0 {
        1
    } else if (mask & TIER_BIT_DRAM) != 0 {
        2
    } else if (mask & TIER_BIT_NVME) != 0 {
        3
    } else {
        0
    }
}

#[inline]
fn key_shard(key: ObjectKey) -> usize {
    let h = key.0[0] ^ key.0[1].rotate_left(17) ^ key.0[2].rotate_right(13) ^ key.0[3];
    (h as usize) & (KEY_MIRROR_SHARDS - 1)
}

/// Sharded local-tier presence map and bounded queue of evicted keys.
/// Callers can query local presence and drain evictions directly from the mirror.
pub(crate) struct LocalKeyMirror {
    shards: Box<[RwLock<HashMap<ObjectKey, u8>>]>,
    evicted: Mutex<VecDeque<ObjectKey>>,
}

impl LocalKeyMirror {
    pub(crate) fn new() -> Self {
        let mut v = Vec::with_capacity(KEY_MIRROR_SHARDS);
        for _ in 0..KEY_MIRROR_SHARDS {
            v.push(RwLock::new(HashMap::new()));
        }
        Self {
            shards: v.into_boxed_slice(),
            evicted: Mutex::new(VecDeque::new()),
        }
    }

    fn insert(&self, tier: TierKind, key: ObjectKey) {
        let bit = tier_to_bit(tier);
        if bit == 0 {
            return;
        }
        let mut guard = self.shards[key_shard(key)]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard.entry(key).or_insert(0) |= bit;
    }

    fn remove(&self, tier: TierKind, key: ObjectKey) {
        let bit = tier_to_bit(tier);
        if bit == 0 {
            return;
        }
        let became_empty = {
            let mut guard = self.shards[key_shard(key)]
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(mask) = guard.get_mut(&key) {
                let old = *mask;
                *mask &= !bit;
                if *mask == 0 {
                    guard.remove(&key);
                    old != 0
                } else {
                    false
                }
            } else {
                false
            }
        };
        if became_empty {
            let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
            if ev.len() >= MAX_EVICTED_KEYS {
                ev.pop_front();
            }
            ev.push_back(key);
        }
    }

    #[inline]
    fn lookup_loc(&self, key: ObjectKey) -> u8 {
        let guard = self.shards[key_shard(key)]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        guard.get(&key).copied().map(mask_to_loc).unwrap_or(0)
    }

    pub(crate) fn contains_batch_i32(&self, keys: &[ObjectKey], out: &mut [i32]) {
        for (i, &k) in keys.iter().enumerate() {
            out[i] = self.lookup_loc(k) as i32;
        }
    }

    pub(crate) fn contains_batch_u8(&self, keys: &[ObjectKey], out: &mut [u8]) {
        for (i, &k) in keys.iter().enumerate() {
            out[i] = self.lookup_loc(k);
        }
    }

    /// Drain up to `max_keys` evicted keys (still absent from all local tiers) as raw
    /// 32-byte little-endian `<4Q` records into `out_buf`.
    pub(crate) fn take_evicted(&self, out_buf: &mut [u8], max_keys: usize) -> usize {
        let cap = max_keys.min(out_buf.len() / 32);
        if cap == 0 {
            return 0;
        }
        let mut written = 0usize;
        let mut seen: HashSet<ObjectKey> = HashSet::new();
        let mut batch: Vec<ObjectKey> = Vec::with_capacity(cap.min(1024));
        while written < cap {
            batch.clear();
            {
                let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
                let want = (cap - written).min(1024);
                for _ in 0..want {
                    if let Some(k) = ev.pop_front() {
                        batch.push(k);
                    } else {
                        break;
                    }
                }
            }
            if batch.is_empty() {
                break;
            }
            // Check shard presence AFTER releasing `evicted` lock (strict lock order).
            // Filters out keys that were demoted to another tier or re-inserted since eviction.
            for &k in &batch {
                if written >= cap {
                    break;
                }
                if !seen.insert(k) {
                    continue;
                }
                if self.lookup_loc(k) == 0 {
                    let base = written * 32;
                    for w in 0..4 {
                        let le = k.0[w].to_le_bytes();
                        out_buf[base + w * 8..base + (w + 1) * 8].copy_from_slice(&le);
                    }
                    written += 1;
                }
            }
        }
        written
    }
}

/// `EvictionPolicy` wrapper around `LruEviction` that keeps `LocalKeyMirror` synchronized
/// with current local frames.
pub(crate) struct MirroredLruEviction {
    inner: LruEviction,
    mirror: Arc<LocalKeyMirror>,
    /// Worker-local `(tier_idx, ObjectKey) -> latest FrameId` so removing/popping a stale
    /// frame never clears the mirror bit of a newer frame for the same `(tier, key)`.
    key_frames: HashMap<(u8, ObjectKey), u32>,
}

impl MirroredLruEviction {
    fn new(mirror: Arc<LocalKeyMirror>) -> Self {
        Self {
            inner: LruEviction::new(),
            mirror,
            key_frames: HashMap::new(),
        }
    }

    fn clear_if_current(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId) {
        let Some(tidx) = tier_to_idx(tier) else {
            return;
        };
        if self.key_frames.get(&(tidx, key)) == Some(&frame.0) {
            self.key_frames.remove(&(tidx, key));
            self.mirror.remove(tier, key);
        }
    }
}

impl EvictionPolicy for MirroredLruEviction {
    fn on_insert(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId) {
        self.inner.on_insert(tier, key, frame);
        if let Some(tidx) = tier_to_idx(tier) {
            self.key_frames.insert((tidx, key), frame.0);
            self.mirror.insert(tier, key);
        }
    }

    fn on_insert_cold(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId) {
        self.inner.on_insert_cold(tier, key, frame);
        if let Some(tidx) = tier_to_idx(tier) {
            self.key_frames.insert((tidx, key), frame.0);
            self.mirror.insert(tier, key);
        }
    }

    fn on_access(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId) {
        self.inner.on_access(tier, key, frame);
    }

    fn on_remove(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId) {
        self.inner.on_remove(tier, key, frame);
        self.clear_if_current(tier, key, frame);
    }

    fn on_insert_transient(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId) {
        self.inner.on_insert(tier, key, frame);
    }

    fn on_remove_transient(&mut self, tier: TierKind, key: ObjectKey, frame: FrameId) {
        self.inner.on_remove(tier, key, frame);
    }

    fn select_victim(&mut self, tier: TierKind) -> Option<(ObjectKey, FrameId)> {
        // Do NOT clear `LocalKeyMirror` here: `kick_async_spills` and `ensure_tier_space`
        // call `select_victim` BEFORE the frame finishes spilling/demoting to a colder tier.
        // Every eviction path in `VeriCache` calls `on_insert(colder_tier)` before
        // `on_remove(hotter_tier)`, so clearing strictly in `on_remove` guarantees zero
        // transient misses and zero premature eviction notifications during spills/demotions.
        self.inner.select_victim(tier)
    }
}

/// Policy bundle used by the Python serving worker.
pub(crate) fn serving_policy(
    key_mirror: Arc<LocalKeyMirror>,
    has_nvme: bool,
    dram_frames: usize,
) -> PolicySet<MirroredLruEviction, CascadeTiering, ProbeAllPeers> {
    let tiering = if has_nvme && dram_frames >= 64 {
        let high_water = (dram_frames / 16).clamp(16, 4096);
        let max_inflight = (high_water / 4).clamp(4, 64);
        CascadeTiering::serving_dram_first(high_water, max_inflight)
    } else {
        CascadeTiering::serving_dram_first(0, 0)
    };
    PolicySet {
        eviction: MirroredLruEviction::new(key_mirror),
        tiering,
        routing: ProbeAllPeers,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(id: u64) -> ObjectKey {
        ObjectKey([id, 0, 0, 0])
    }

    #[test]
    fn lru_list_insert_cold_places_at_tail_without_displacing_mru() {
        let mut lru: LruList<u64, u32> = LruList::new();
        lru.insert(1, 10);
        lru.insert(2, 20);
        // Order: head=2, tail=1. Insert 3 at cold tail -> head=2, 1, tail=3.
        lru.insert_cold(3, 30);
        assert_eq!(lru.pop_lru(), Some((3, 30)));
        assert_eq!(lru.pop_lru(), Some((1, 10)));
        assert_eq!(lru.pop_lru(), Some((2, 20)));
        assert_eq!(lru.pop_lru(), None);

        // insert_cold on empty list works cleanly.
        lru.insert_cold(9, 90);
        assert_eq!(lru.pop_lru(), Some((9, 90)));

        // insert_cold on existing key updates val without moving it to MRU.
        lru.insert(1, 10);
        lru.insert(2, 20);
        lru.insert_cold(1, 11);
        assert_eq!(lru.pop_lru(), Some((1, 11)));
    }

    #[test]
    fn nvme_promo_filter_two_hit_gate_and_rotation() {
        let mut filter = NvmePromoFilter::with_capacity_per_gen(4);
        assert!(!filter.record_hit_and_should_promote(key(1)));
        assert!(filter.record_hit_and_should_promote(key(1)));

        // Fill generation 1 and rotate into generation 2.
        assert!(!filter.record_hit_and_should_promote(key(2)));
        assert!(!filter.record_hit_and_should_promote(key(3)));
        assert!(!filter.record_hit_and_should_promote(key(4)));
        // Triggers rotation: previous = {1,2,3,4}, current = {5}.
        assert!(!filter.record_hit_and_should_promote(key(5)));
        // key(2) is still in `previous`, so 2nd hit promotes!
        assert!(filter.record_hit_and_should_promote(key(2)));
    }

    #[test]
    fn mirrored_lru_transient_frames_do_not_advertise_or_unregister_keys() {
        let mirror = Arc::new(LocalKeyMirror::new());
        let mut policy = MirroredLruEviction::new(Arc::clone(&mirror));
        let remote = ObjectKey([1, 0, 0, 0]);
        let donor = ObjectKey([2, 0, 0, 0]);
        let mut evicted = [0u8; 64];
        let host = TierKind::HostDram;

        policy.on_insert_transient(host, remote, FrameId(1));
        policy.on_access(host, remote, FrameId(1));
        assert_eq!(mirror.lookup_loc(remote), 0);
        assert_eq!(policy.select_victim(host), Some((remote, FrameId(1))));
        policy.on_remove_transient(host, remote, FrameId(1));
        assert!(policy.key_frames.is_empty());
        assert_eq!(mirror.take_evicted(&mut evicted, 2), 0);

        policy.on_insert(TierKind::LocalNvme, donor, FrameId(10));
        policy.on_insert_transient(host, donor, FrameId(2));
        policy.on_access(host, donor, FrameId(2));
        assert_eq!(mirror.lookup_loc(donor), 3);
        policy.on_remove_transient(host, donor, FrameId(2));
        assert_eq!(mirror.lookup_loc(donor), 3);
        assert_eq!(mirror.take_evicted(&mut evicted, 2), 0);

        policy.on_insert_transient(host, donor, FrameId(3));
        policy.on_insert(host, donor, FrameId(3));
        assert_eq!(mirror.lookup_loc(donor), 2);
        assert_eq!(mirror.take_evicted(&mut evicted, 2), 0);
    }

    #[test]
    fn mirrored_lru_tracks_tiers_evictions_and_filters_demoted_keys() {
        let mirror = Arc::new(LocalKeyMirror::new());
        let mut policy = MirroredLruEviction::new(Arc::clone(&mirror));
        let k1 = ObjectKey([1, 2, 3, 4]);
        let k2 = ObjectKey([10, 20, 30, 40]);
        let k3 = ObjectKey([100, 200, 300, 400]);

        // Insert k1 on DRAM (FrameId 1), then GPU (FrameId 10) -> GPU takes priority
        policy.on_insert(TierKind::HostDram, k1, FrameId(1));
        assert_eq!(mirror.lookup_loc(k1), 2);
        policy.on_insert(TierKind::GpuVram, k1, FrameId(10));
        assert_eq!(mirror.lookup_loc(k1), 1);

        // Overwrite k1 on DRAM with FrameId(11); removing stale FrameId(1) must NOT clear DRAM bit
        policy.on_insert(TierKind::HostDram, k1, FrameId(11));
        policy.on_remove(TierKind::HostDram, k1, FrameId(1));
        assert_eq!(mirror.lookup_loc(k1), 1);

        // Remove GPU frame -> falls back to DRAM, NOT evicted
        policy.on_remove(TierKind::GpuVram, k1, FrameId(10));
        assert_eq!(mirror.lookup_loc(k1), 2);
        let mut buf = [0u8; 128];
        assert_eq!(mirror.take_evicted(&mut buf, 4), 0);

        // Re-insert k1 on DRAM (FrameId 11) and insert k2 (FrameId 2) to test select_victim + demotion
        policy.on_insert(TierKind::HostDram, k1, FrameId(11));
        policy.on_insert(TierKind::HostDram, k2, FrameId(2));
        let v = policy.select_victim(TierKind::HostDram);
        assert_eq!(v, Some((k1, FrameId(11))));
        // While async spill / sync demotion is in flight, k1 MUST remain visible in DRAM and NOT evicted!
        assert_eq!(mirror.lookup_loc(k1), 2);
        assert_eq!(mirror.take_evicted(&mut buf, 4), 0);

        // Spill completes: insert into NVMe, then remove from DRAM -> k1 stays live on NVMe, NOT evicted!
        policy.on_insert(TierKind::LocalNvme, k1, FrameId(50));
        policy.on_remove(TierKind::HostDram, k1, FrameId(11));
        assert_eq!(mirror.lookup_loc(k1), 3);
        assert_eq!(mirror.take_evicted(&mut buf, 4), 0);

        // True eviction of k2 (DRAM only -> empty)
        policy.on_remove(TierKind::HostDram, k2, FrameId(2));
        assert_eq!(mirror.lookup_loc(k2), 0);
        // Batch lookup check
        let mut flags = [0u8; 3];
        mirror.contains_batch_u8(&[k1, k2, k3], &mut flags);
        assert_eq!(flags, [3, 0, 0]);

        let n = mirror.take_evicted(&mut buf, 4);
        assert_eq!(n, 1);
        let got = ObjectKey([
            u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            u64::from_le_bytes(buf[24..32].try_into().unwrap()),
        ]);
        assert_eq!(got, k2);
        // Drained once -> empty now
        assert_eq!(mirror.take_evicted(&mut buf, 4), 0);

        // Final eviction of k1 from NVMe -> now k1 becomes evicted!
        policy.on_remove(TierKind::LocalNvme, k1, FrameId(50));
        assert_eq!(mirror.lookup_loc(k1), 0);
        let n2 = mirror.take_evicted(&mut buf, 4);
        assert_eq!(n2, 1);
        let got1 = ObjectKey([
            u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            u64::from_le_bytes(buf[24..32].try_into().unwrap()),
        ]);
        assert_eq!(got1, k1);
    }
}
