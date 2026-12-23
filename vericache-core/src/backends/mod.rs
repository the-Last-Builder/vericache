#[cfg(verus_only)]
use crate::frame::*;
use crate::{kernel::*, provenance::*, spec::*, timeline::*};
#[cfg(verus_only)]
use foundation::tracked::{closure_from, knowledge_of, untouched};
use transfer_core::{context::*, domain::*};
use vstd::prelude::*;
#[cfg(verus_only)]
use vstd::tokens::InstanceId;

#[cfg(feature = "cuda")]
pub mod cuda;
pub mod device;
pub mod host;
#[cfg(feature = "nvme")]
pub mod nvme;
#[cfg(feature = "rdma")]
pub mod rdma;
pub mod traits;

#[cfg(feature = "cuda")]
pub use device::CudaAttachment;
pub use device::{
    DeviceAttachment, DeviceBackend, DeviceLease, DeviceSlice, DeviceStream, NoDevice,
};
pub use traits::HostSlabBackend;

#[cfg(verus_only)]
pub use vericache_kernel::compose;
#[cfg(verus_only)]
pub use vericache_kernel::compose::*;
pub use vericache_kernel::spi::*;


verus! {

/// State shared with attached backends after an operation imports peer facts.
/// Version allocator cursors are local to the core and do not describe a backend.
pub open spec fn backend_state_preserved(
    before: &CacheCore, after: &CacheCore, fp: CoreFootprint,
) -> bool {
    &&& after.node_id_spec() == before.node_id_spec()
    &&& after.instance_id() == before.instance_id()
    &&& after.tiers_spec() == before.tiers_spec()
    &&& after.frames_spec().same_layout(&before.frames_spec())
    &&& fenced_shares_preserved(before, after, fp.touched_fenced_shares)
    &&& before.frames_spec().versions_spec()@.submap_of(after.frames_spec().versions_spec()@)
    &&& after.timelines_spec() == before.timelines_spec()
    &&& before.ledger_spec()@.submitted.map().submap_of(after.ledger_spec()@.submitted.map())
    &&& revoked_submap(before.ledger_spec()@.revoked, after.ledger_spec()@.revoked)
    &&& before.ledger_spec()@.knows.set().subset_of(after.ledger_spec()@.knows.set())
    &&& before.ledger_spec()@.succeeded.dom().subset_of(after.ledger_spec()@.succeeded.dom())
    &&& forall|f: FrameId|
        f.0 < before.frames_spec().metas_spec().len() && (#[trigger] before.frames_spec().meta(f)).state
            == STATE_INITIALIZING && !fp.touched_init_frames.contains(f) ==> {
            &&& after.frames_spec().meta(f) == before.frames_spec().meta(f)
            &&& after.frames_spec().ovf(f) == before.frames_spec().ovf(f)
            &&& after.frames_spec().frame(f) == before.frames_spec().frame(f)
        }
    &&& after.active_leases_spec().len() == before.active_leases_spec().len()
    &&& forall|s: int|
        0 <= s < before.active_leases_spec().len() && (
        #[trigger] before.active_leases_spec()[s] matches Some(l) && l.internal)
            && !fp.touched_internal_leases.contains(s as u32) ==> after.active_leases_spec()[s]
            == before.active_leases_spec()[s]
}

pub proof fn lemma_backend_state_refl(core: &CacheCore, fp: CoreFootprint)
    ensures backend_state_preserved(core, core, fp),
{
    broadcast use {vstd::map::group_map_lemmas, vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas};
    reveal(FrameTable::same_layout);
}

} // verus!
