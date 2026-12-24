//! Type-2 memory-window operations for one-sided host and GPUDirect RDMA writes.
use super::protocol::{
    decode_write_grant_meta, decode_write_release_payload, encode_control_payload,
    encode_write_grant_meta, encode_write_release_payload, ControlPayload, VeriCacheAttachment,
    WriteCommit, WriteGrantMeta, WriteReleaseMeta,
};
#[cfg(verus_only)]
use super::slab_bound_to_core;
use super::{rdma, rdma_error, RegisteredSlab};
#[cfg(verus_only)]
use crate::backends::*;
use crate::kernel::{CacheCore, WriteHandle};
use crate::provenance::KnowledgeLedger;
#[cfg(verus_only)]
use crate::provenance::{complete_receipts, ReplicaCopy};
use crate::spec::CoreError;
use crate::spec::Ticket;
use crate::spec::{FrameId, ObjectKey, VersionId};
#[cfg(verus_only)]
use transfer::context::{slot_frontier, slot_is_owned, write_admitted};
use transfer::context::{EventSourceToken, ShareSource, TransferInstance};
use transfer::context::{ReadPerm, SlotToken};
#[cfg(verus_only)]
use transfer::domain::copy_effect;
use transfer::domain::TransferEvent;
#[cfg(verus_only)]
use transfer::transport::{attachment_frontier, slot_matches, ChannelAttachment, GrantKind};
use transfer::transport::{ByteTransport, Channel, Received, ReceivedFrame, Statement};
#[cfg(verus_only)]
use vericache_kernel::compose::{
    optional_set, CoreFootprint, VersionFootprint,
};
#[cfg(verus_only)]
use crate::backends::{backend_state_preserved, lemma_backend_state_refl};
use vstd::prelude::*;

verus! {

broadcast use {vstd::map::group_map_lemmas, vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas};

/// Wait for the only outstanding WR on an otherwise idle CQ. A timeout or
/// poll error leaves the WR pending so its owner can drain the CQ before reset.
pub(crate) fn wait_write_cqe(
    cq: &mut rdma::CompletionQueue,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (r: Result<rdma::Completed, CoreError>)
    requires
        old(cq).well_formed(),
        old(cq).infos().instance_id() == instance.id(),
        old(cq).in_flight().len() == 1,
    ensures
        final(cq).same_queue(*old(cq)),
        final(cq).well_formed(),
        r.is_err() ==> *final(cq) == *old(cq),
        r matches Ok(c) ==> c.describes(*old(cq), *final(cq), instance.id())
            && final(cq).in_flight().is_empty(),
{
    let mut remaining = 10_000_000u32;
    while remaining > 0
        invariant
            *cq == *old(cq),
            cq.well_formed(),
            cq.infos().instance_id() == instance.id(),
            cq.in_flight().len() == 1,
        decreases remaining,
    {
        match rdma::poll_completion_queue(cq, Tracked(instance)) {
            Ok(rdma::PollStatus::Completed(c)) => {
                proof {
                    assert(old(cq).in_flight().contains_key(c.id()));
                    let pending = old(cq).in_flight();
                    assert(cq.in_flight() == pending.remove(c.id()));
                    assert(cq.in_flight().dom() =~= pending.dom().remove(c.id()));
                    assert(cq.in_flight().dom().insert(c.id()) =~= pending.dom());
                    assert(cq.in_flight().dom().len() == 0);
                    cq.in_flight().dom().lemma_len0_is_empty();
                }
                return Ok(c);
            },
            Ok(rdma::PollStatus::Empty) => {},
            Err(e) => return Err(rdma_error(e)),
        }
        remaining -= 1;
    }
    Err(rdma_error(rdma::RdmaError(110)))
}

/// Bind an unbound window over a single registered frame and wait for its bind CQE.
/// A failed CQE returns the window to Unbound. On a poll error it stays Binding.
pub fn bind_write_window(
    qp: &rdma::QueuePair,
    cq: &mut rdma::CompletionQueue,
    window: &mut rdma::MemoryWindow,
    slice: &rdma::MemoryRegionSlice,
    wr_id: u64,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (r: Result<rdma::RemoteCapability, CoreError>)
    requires
        qp.can_post(*old(cq), wr_id),
        old(cq).in_flight().is_empty(),
        qp.source().id() == instance.id(),
        old(window).state() == rdma::WindowState::Unbound,
        old(window).node() == qp.source().node(),
        old(window).pd_id() == qp.pd_id(),
        slice.well_formed(),
        slice.slot_ref().is_full(),
        slice.slot_ref().sub_len > 0,
        slice.registration().access().mw_bind,
        slice.registration().access().local_write,
        slice.registration().pd_id() == qp.pd_id(),
        slice.registration().instance_id() == instance.id(),
        slice.slot_ref().loc.node == qp.source().node(),
    ensures
        final(cq).same_queue(*old(cq)),
        final(cq).well_formed(),
        final(window).id() == old(window).id(),
        final(window).node() == old(window).node(),
        final(window).pd_id() == old(window).pd_id(),
        r matches Ok(cap) ==> final(cq).in_flight().is_empty() && final(window).consistent()
            && final(window).state() is Bound && final(window).state()->Bound_qp_id == qp.id()
            && final(window).state()->Bound_instance_id == instance.id()
            && final(window).state()->Bound_share is None && final(window).state()->Bound_slot
            == slice.slot_ref() && final(window).state()->Bound_access
            == rdma::RemoteAccess::ReadWrite && cap.well_formed() && cap.slot_ref()
            == slice.slot_ref() && cap.access() == rdma::RemoteAccess::ReadWrite,
        r.is_err() ==> final(window).state() is Unbound || final(window).state() is Binding,
{
    let rkey = window.next_rkey();
    if let Err((e, _)) = rdma::post_bind_window(
        qp,
        cq,
        slice,
        window,
        rkey,
        rdma::RemoteAccess::ReadWrite,
        Tracked(rdma::WindowBindGrant::ReadWrite),
        wr_id,
    ) {
        return Err(rdma_error(e));
    }
    match wait_write_cqe(cq, Tracked(instance))? {
        rdma::Completed::WindowBound { witness, .. } => {
            window.finish_bind(witness);
            Ok(window.remote_capability())
        },
        rdma::Completed::BindFailed { status, witness, .. } => {
            let _ = window.fail_bind(witness);
            Err(rdma_error(rdma::RdmaError(status)))
        },
        _ => Err(CoreError::InvalidArgument),
    }
}

/// Revoke a write rkey on the live QP. The caller retains the initializing
/// frame until a successful invalidation CQE has been consumed.
pub fn invalidate_write_window(
    qp: &rdma::QueuePair,
    cq: &mut rdma::CompletionQueue,
    window: &mut rdma::MemoryWindow,
    wr_id: u64,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (r: Result<(), CoreError>)
    requires
        qp.can_post(*old(cq), wr_id),
        old(cq).in_flight().is_empty(),
        qp.source().id() == instance.id(),
        old(window).consistent(),
        old(window).state() is Bound,
        old(window).state()->Bound_access == rdma::RemoteAccess::ReadWrite,
        old(window).state()->Bound_share is None,
        old(window).state()->Bound_qp_id == qp.id(),
        old(window).pd_id() == qp.pd_id(),
        old(window).node() == qp.source().node(),
    ensures
        final(cq).same_queue(*old(cq)),
        final(cq).well_formed(),
        final(window).id() == old(window).id(),
        final(window).node() == old(window).node(),
        final(window).pd_id() == old(window).pd_id(),
        r.is_ok() ==> final(window).state() == rdma::WindowState::Unbound
            && final(cq).in_flight().is_empty(),
        r.is_err() ==> *final(window) == *old(window) || (final(window).consistent()
            && final(window).state() is Invalidating && final(window).state()->Invalidating_qp_id
            == qp.id() && final(window).state()->Invalidating_share is None),
{
    rdma::post_local_invalidate(qp, cq, window, wr_id).map_err(rdma_error)?;
    match wait_write_cqe(cq, Tracked(instance))? {
        rdma::Completed::WindowInvalidated { witness, .. } => {
            window.finish_invalidate(witness, Tracked(None));
            Ok(())
        },
        rdma::Completed::ControlFailed { status, .. } => Err(rdma_error(rdma::RdmaError(status))),
        _ => Err(CoreError::InvalidArgument),
    }
}

pub open spec fn write_footprint(frame: Option<FrameId>) -> CoreFootprint {
    CoreFootprint {
        allowed_sources: None,
        touched_init_frames: optional_set(frame),
        versions: VersionFootprint::any(),
        ..CoreFootprint::preserve_all(None, None)
    }
}

/// Decode's initializing frame and the Type-2 MW that exposes it to its peer.
pub struct ActiveWriteGrant {
    pub grant_tag: u64,
    pub mw_slot: u32,
    pub write_handle: WriteHandle,
    pub request_id: u64,
    pub key: ObjectKey,
    pub version: VersionId,
    pub frame_size: u64,
    pub quarantined: bool,
}

impl ActiveWriteGrant {
    pub open spec fn valid(&self, core: &CacheCore) -> bool {
        &&& core.remote_write_pending(self.write_handle)
        &&& self.version == self.write_handle.version
        &&& self.key == self.write_handle.key
        &&& self.frame_size == self.write_handle.slot@.slot_len
        &&& (self.version.origin_node != core.node_id_spec() || self.version.seq
            < core.next_version_seq_spec() || self.version.seq >= core.version_seq_limit_spec())
    }
}

/// Allocate an initializing frame, bind a write window, and send its authority
/// to the remote writer. A transport failure without recovered authority leaves
/// the frame initializing for the remainder of the cache's lifetime.
#[verifier::rlimit(100)]
pub fn grant_write_to_peer<T: ByteTransport>(
    core: &mut CacheCore,
    channel: &mut Channel<T, VeriCacheAttachment>,
    qp: &rdma::QueuePair,
    cq: &mut rdma::CompletionQueue,
    slab: &RegisteredSlab,
    window: &mut rdma::MemoryWindow,
    mw_slot: u32,
    grant_tag: u64,
    request_id: u64,
    key: ObjectKey,
    version: VersionId,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (r: Result<ActiveWriteGrant, CoreError>)
    requires
        old(core).well_formed(),
        old(core).instance_id() == instance.id(),
        old(channel).id() == instance.id(),
        old(channel).local() == old(core).node(),
        old(channel).peer() == qp.peer(),
        !old(channel).sent().contains_key(grant_tag),
        qp.source().id() == instance.id(),
        qp.source().node() == old(core).node(),
        qp.can_post(*old(cq), 0),
        old(cq).in_flight().is_empty(),
        slab.well_formed(old(core), qp.pd_id()),
        slab.mr_spec().access().local_write,
        old(window).state() == rdma::WindowState::Unbound,
        old(window).node() == old(core).node(),
        old(window).pd_id() == qp.pd_id(),
    ensures
        backend_state_preserved(old(core), final(core), write_footprint(None)),
        final(core).well_formed(),
        final(core).kernel_view() == old(core).kernel_view(),
        final(core).frames_spec().same_directory(&old(core).frames_spec()),
        final(core).spec_spec() == old(core).spec_spec(),
        final(core).version_registry_spec() == old(core).version_registry_spec(),
        final(cq).well_formed(),
        final(cq).same_queue(*old(cq)),
        final(channel).same_session(*old(channel)),
        final(channel).received() == old(channel).received(),
        r matches Ok(grant) ==> {
            &&& grant.valid(final(core))
            &&& !grant.quarantined && grant.grant_tag == grant_tag && grant.request_id == request_id
            &&& grant.version == version && grant.key == key && grant.mw_slot == mw_slot
            &&& final(channel).sent() == old(channel).sent().insert(
                grant_tag,
                GrantKind::OwnedSlot { slot: grant.write_handle.slot@ },
            )
            &&& final(window).consistent() && final(window).state() is Bound
            &&& final(window).state()->Bound_access == rdma::RemoteAccess::ReadWrite
            &&& final(window).state()->Bound_share is None
            &&& final(window).state()->Bound_slot == grant.write_handle.slot@
            &&& final(window).state()->Bound_qp_id == qp.id()
            &&& final(window).pd_id() == qp.pd_id()
            &&& final(window).node() == qp.source().node()
            &&& final(cq).in_flight().is_empty()
        },
        r.is_err() ==> final(channel).sent() == old(channel).sent(),
{
    proof {
        reveal(slab_bound_to_core);
    }
    let (write_handle, token) = match core.begin_write_version(slab.tier, key, version) {
        Ok(reservation) => reservation,
        Err(e) => {
            proof { lemma_backend_state_refl(core, write_footprint(None)); }
            return Err(e);
        },
    };
    let ghost reserved = *core;
    proof {
        reveal(crate::frame::FrameTable::same_layout);
        reveal(crate::frame::FrameTable::same_directory);
        reveal(crate::frame::FrameTable::preserves_initializing);
        reveal(crate::frame::FrameTable::preserves_fenced_leases);
        assert(backend_state_preserved(old(core), core, write_footprint(None)));
    }
    proof {
        reveal(crate::frame::FrameTable::same_directory);
        let f = write_handle.frame;
        assert(old(core).frames_spec().frame(f).tier == slab.tier);
        assert(slab.owns(f));
        lemma_slab_frame_slot(
            old(core),
            slab.tier,
            slab.first_frame,
            slab.num_frames,
            slab.mr.space(),
            f,
        );
        let j = (f.0 - slab.first_frame.0) as nat;
        assert(old(core).frames_spec().frame(f).slot == slab.mr.slot_ref(j));
        assert(write_handle.slot@ == slab.mr.slot_ref(j));
    }
    let offset = (write_handle.frame.0 - slab.first_frame.0) as usize;
    let slice = slab.mr.slot_slice(offset);
    let cap = match bind_write_window(qp, cq, window, &slice, 0, Tracked(instance)) {
        Ok(cap) => cap,
        Err(e) => {
            core.abort_write(write_handle, token);
            proof {
                assert forall|f: FrameId|
                    f.0 < old(core).frames_spec().metas_spec().len() &&
                    (#[trigger] old(core).frames_spec().meta(f)).state == crate::frame::STATE_INITIALIZING
                    implies core.frames_spec().frame(f) == old(core).frames_spec().frame(f)
                        && core.frames_spec().meta(f) == old(core).frames_spec().meta(f)
                        && core.frames_spec().ovf(f) == old(core).frames_spec().ovf(f) by {
                    assert(f != write_handle.frame);
                    assert(reserved.frames_spec().meta(f) == old(core).frames_spec().meta(f));
                }
            }
            return Err(e);
        },
    };
    let meta = WriteGrantMeta { request_id, key, version, frame_size: slice.len() };
    let bytes = encode_write_grant_meta(meta);
    let tracked ledger = core.borrow_ledger();
    let tracked statement = Statement {
        submitted: instance.duplicate_submitted(&ledger.submitted),
        knows: instance.duplicate_knows(&ledger.knows),
        succeeded: ledger.succeeded.duplicate(),
        facts: core.citations(),
    };
    let tracked attachment = VeriCacheAttachment::WriteGrant { meta };
    proof {
        assert(statement.facts.subset_of(statement.closure()));
        assert(slot_matches(token@, instance.id(), cap.slot_ref(), statement.closure()));
    }
    match channel.send_remote_write_grant_with(
        grant_tag,
        &cap,
        &bytes,
        Tracked(statement),
        token,
        Tracked(attachment),
    ) {
        Ok(()) => Ok(
            ActiveWriteGrant {
                grant_tag,
                mw_slot,
                write_handle,
                request_id,
                key,
                version,
                frame_size: meta.frame_size,
                quarantined: false,
            },
        ),
        Err((_, recovered)) => {
            let tracked tok = match recovered.get() {
                Some((tok, _)) => Some(tok),
                None => None,
            };
            // The tracked authority can be ambiguous after transport failure.
            // Keep the frame INITIALIZING in both cases until hardware cleanup.
            let _ = Tracked(tok);
            Err(rdma_error(rdma::RdmaError(-1)))
        },
    }
}

/// Apply an already validated WRITE_RELEASE after revoking the rkey.
#[verifier::rlimit(200)]
pub fn complete_write_release(
    core: &mut CacheCore,
    grant: &ActiveWriteGrant,
    slab: &RegisteredSlab,
    qp: &rdma::QueuePair,
    cq: &mut rdma::CompletionQueue,
    window: &mut rdma::MemoryWindow,
    release: Received<VeriCacheAttachment>,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (r: Result<bool, CoreError>)
    requires
        old(core).well_formed(),
        old(core).all_versions_bound(),
        grant.valid(old(core)),
        slab.well_formed(old(core), qp.pd_id()),
        slab.tier_spec() == grant.write_handle.tier,
        slab.owns(grant.write_handle.frame),
        !grant.quarantined,
        instance.id() == old(core).instance_id(),
        qp.can_post(*old(cq), 0),
        old(cq).in_flight().is_empty(),
        qp.source().id() == instance.id(),
        qp.source().node() == old(core).node(),
        old(window).consistent(),
        old(window).state() is Bound,
        old(window).state()->Bound_access == rdma::RemoteAccess::ReadWrite,
        old(window).state()->Bound_share is None,
        old(window).state()->Bound_qp_id == qp.id(),
        old(window).state()->Bound_slot == grant.write_handle.slot@,
        old(window).pd_id() == qp.pd_id(),
        old(window).node() == qp.source().node(),
        release.learned(instance.id(), old(core).node()),
        release.kind@ == Some(GrantKind::OwnedSlot { slot: grant.write_handle.slot@ }),
        release.slot@ matches Some(tok) && slot_matches(
            tok,
            instance.id(),
            grant.write_handle.slot@,
            release.statement@.closure(),
        ),
        release.attachment@.valid(
            instance.id(),
            qp.peer(),
            4,
            release.tag,
            release.user_bytes@,
            release.kind@,
            None,
            attachment_frontier(release.share@, release.slot@),
            release.statement@,
        ),
    ensures
        backend_state_preserved(old(core), final(core), write_footprint(Some(grant.write_handle.frame))),
        final(core).well_formed(),
        final(core).all_versions_bound(),
        final(cq).same_queue(*old(cq)),
        final(cq).well_formed(),
        r.is_err() ==> *final(core) == *old(core) || (
            final(window).state() == rdma::WindowState::Unbound
                && final(core).frames_spec().meta(grant.write_handle.frame).state == crate::frame::STATE_EMPTY
        ),
        r.is_ok() ==> final(window).state() == rdma::WindowState::Unbound
            && final(cq).in_flight().is_empty(),
        r == Ok(true) ==> final(core).catalog_spec().slot(
            grant.key,
            grant.write_handle.tier.index() as int,
        ) == Some(grant.write_handle.frame),
        r == Ok(false) ==> final(core).frames_spec().meta(grant.write_handle.frame).state
            == crate::frame::STATE_EMPTY,
{
    complete_write_release_with_slab(core, grant, Some(slab), qp, cq, window, release, Tracked(instance))
}

#[verifier::rlimit(200)]
pub(crate) fn complete_write_release_with_slab(
    core: &mut CacheCore,
    grant: &ActiveWriteGrant,
    slab: Option<&RegisteredSlab>,
    qp: &rdma::QueuePair,
    cq: &mut rdma::CompletionQueue,
    window: &mut rdma::MemoryWindow,
    release: Received<VeriCacheAttachment>,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (r: Result<bool, CoreError>)
    requires
        old(core).well_formed(),
        old(core).all_versions_bound(),
        grant.valid(old(core)),
        slab matches Some(s) ==> s.well_formed(old(core), s.mr_spec().pd_id())
            && s.tier == grant.write_handle.tier && s.owns(grant.write_handle.frame),
        !grant.quarantined,
        instance.id() == old(core).instance_id(),
        qp.can_post(*old(cq), 0),
        old(cq).in_flight().is_empty(),
        qp.source().id() == instance.id(),
        qp.source().node() == old(core).node(),
        old(window).consistent(),
        old(window).state() is Bound,
        old(window).state()->Bound_access == rdma::RemoteAccess::ReadWrite,
        old(window).state()->Bound_share is None,
        old(window).state()->Bound_qp_id == qp.id(),
        old(window).state()->Bound_slot == grant.write_handle.slot@,
        old(window).pd_id() == qp.pd_id(),
        old(window).node() == qp.source().node(),
        release.learned(instance.id(), old(core).node()),
        release.kind@ == Some(GrantKind::OwnedSlot { slot: grant.write_handle.slot@ }),
        release.slot@ matches Some(tok) && slot_matches(
            tok,
            instance.id(),
            grant.write_handle.slot@,
            release.statement@.closure(),
        ),
        release.attachment@.valid(
            instance.id(),
            qp.peer(),
            4,
            release.tag,
            release.user_bytes@,
            release.kind@,
            None,
            attachment_frontier(release.share@, release.slot@),
            release.statement@,
        ),
    ensures
        backend_state_preserved(old(core), final(core), write_footprint(Some(grant.write_handle.frame))),
        final(core).well_formed(),
        final(core).all_versions_bound(),
        final(cq).same_queue(*old(cq)),
        final(cq).well_formed(),
        r.is_err() ==> *final(core) == *old(core) || (
            final(window).state() == rdma::WindowState::Unbound
                && final(core).frames_spec().meta(grant.write_handle.frame).state == crate::frame::STATE_EMPTY
        ),
        r.is_ok() ==> final(window).state() == rdma::WindowState::Unbound
            && final(cq).in_flight().is_empty(),
        r == Ok(true) ==> final(core).catalog_spec().slot(
            grant.key,
            grant.write_handle.tier.index() as int,
        ) == Some(grant.write_handle.frame),
        r == Ok(false) ==> final(core).frames_spec().meta(grant.write_handle.frame).state
            == crate::frame::STATE_EMPTY,
{
    proof {
        lemma_backend_state_refl(old(core), write_footprint(Some(grant.write_handle.frame)));
        reveal(crate::frame::FrameTable::preserves_initializing);
        reveal(crate::frame::FrameTable::preserves_fenced_leases);
        reveal(crate::frame::FrameTable::same_directory);
    }
    let Some((meta, version)) = decode_write_release_payload(&release.user_bytes) else {
        return Err(CoreError::InvalidArgument);
    };
    if grant.quarantined || release.tag != grant.grant_tag || meta.request_id != grant.request_id {
        return Err(CoreError::InvalidArgument);
    }
    if let Some(v) = version {
        if v.origin_node != grant.version.origin_node || v.seq != grant.version.seq {
            return Err(CoreError::InvalidArgument);
        }
    }
    let target_is_gpu = window.target_is_gpu();
    invalidate_write_window(qp, cq, window, 0, Tracked(instance))?;
    let visibility = if meta.committed {
        match slab {
            Some(s) if s.mr.gpu_device().is_some() => s.mr.flush_gdr_writes().map_err(rdma_error),
            _ if target_is_gpu => Err(CoreError::UnsupportedTier),
            _ => Ok(()),
        }
    } else {
        Ok(())
    };
    let tracked tok = release.slot.get().tracked_unwrap();
    let tracked statement = release.statement.get();
    let tracked attachment = release.attachment.get();
    let tracked commit;
    proof {
        match attachment {
            VeriCacheAttachment::WriteRelease { meta: sent, commit: evidence } => {
                let sent_version = match evidence {
                    Some(ref c) => Some(c.version),
                    None => None,
                };
                assert(release.user_bytes@ == super::protocol::write_release_payload(
                    sent,
                    sent_version,
                ));
                assert(meta == sent && version == sent_version);
                commit = evidence;
            },
            _ => {
                assert(false);
                commit = None;
            },
        }
    }
    let handle = WriteHandle {
        frame: grant.write_handle.frame,
        tier: grant.write_handle.tier,
        version: grant.write_handle.version,
        key: grant.write_handle.key,
        slot: grant.write_handle.slot,
    };
    if meta.committed && visibility.is_ok() {
        let tracked evidence = commit.tracked_unwrap();
        // Keep the pre-publication facts available through the kernel publication
        // interface, which describes the incoming statement rather than all
        // existing ledger components individually.
        let tracked baseline = core.borrow_ledger();
        let tracked submitted = instance.duplicate_submitted(&baseline.submitted);
        let tracked knows = instance.duplicate_knows(&baseline.knows);
        let tracked succeeded = baseline.succeeded.duplicate();
        let tracked revoked = instance.duplicate_revoked(&baseline.revoked);
        core.verify_version_binding(grant.version, Tracked(&evidence.version_binding));
        core.finish_remote_write(
            handle,
            Tracked(tok),
            Tracked(statement),
            Tracked(evidence.revoked),
            Tracked(evidence.version_binding),
            Ghost(evidence.cert),
            Tracked(instance),
        );
        proof {
            lemma_core_wf_facts(core);
            lemma_core_wf_facts(old(core));
            assert(old(core).frames_spec().versions_spec()@.submap_of(core.frames_spec().versions_spec()@));
        }
        core.merge_peer_statement(Tracked(submitted), Tracked(knows), Tracked(succeeded), Tracked(instance));
        core.record_revoked_map(Tracked(revoked));
        return Ok(true);
    } else {
        let ghost closure = statement.closure();
        core.merge_peer_statement(
            Tracked(statement.submitted),
            Tracked(statement.knows),
            Tracked(statement.succeeded),
            Tracked(instance),
        );
        proof {
            assert forall|e| #[trigger]
                closure.contains(e) implies statement.submitted.dom().contains(e) by {
                if !statement.facts.contains(e) {
                    let p = choose|p|
                        statement.facts.contains(p)
                            && #[trigger] statement.submitted.map()[p].preds.contains(e);
                    assert(statement.submitted.map()[p].preds.subset_of(statement.submitted.dom()));
                }
            }
            assert(closure.subset_of(core.citations()));
        }
        core.abort_write(handle, Tracked(tok));
    }
    match visibility {
        Ok(()) => Ok(false),
        Err(error) => Err(error),
    }
}

/// Return a grant's owned token to Decode. A committed return includes a
/// certificate with the successful WRITE and flush READ in its statement.
pub fn send_write_release<T: ByteTransport>(
    channel: &mut Channel<T, VeriCacheAttachment>,
    grant_tag: u64,
    request_id: u64,
    version: Option<VersionId>,
    Tracked(token): Tracked<SlotToken>,
    Tracked(statement): Tracked<Statement>,
    Tracked(commit): Tracked<Option<WriteCommit>>,
) -> (r: Result<(), CoreError>)
    requires
        old(channel).received().contains_key(grant_tag),
        old(channel).received()[grant_tag] is OwnedSlot,
        statement.valid(old(channel).id(), old(channel).local()),
        crate::provenance::complete_receipts_map(statement.submitted),
        slot_matches(
            token,
            old(channel).id(),
            old(channel).received()[grant_tag]->OwnedSlot_slot,
            statement.closure(),
        ),
        version == match commit {
            Some(c) => Some(c.version),
            None => None,
        },
        commit matches Some(c) ==> c.version.well_formed() && c.valid(
            old(channel).id(),
            old(channel).local(),
            old(channel).received()[grant_tag]->OwnedSlot_slot,
            slot_frontier(token),
            statement,
        ),
    ensures
        final(channel).same_session(*old(channel)),
        final(channel).sent() == old(channel).sent(),
        final(channel).received() == if r.is_ok() {
            old(channel).received().remove(grant_tag)
        } else {
            old(channel).received()
        },
{
    let meta = WriteReleaseMeta { request_id, committed: version.is_some() };
    let bytes = encode_write_release_payload(meta, version);
    let tracked attachment = VeriCacheAttachment::WriteRelease { meta, commit };
    match channel.send_remote_write_release_with(
        grant_tag,
        &bytes,
        Tracked(statement),
        Tracked(token),
        Tracked(attachment),
    ) {
        Ok(()) => Ok(()),
        Err(_) => Err(rdma_error(rdma::RdmaError(-1))),
    }
}

/// Send a push request, rejection, or write-revocation notice on the control channel.
pub fn send_push_control<T: ByteTransport>(
    core: &CacheCore,
    channel: &mut Channel<T, VeriCacheAttachment>,
    payload: ControlPayload,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (r: Result<(), CoreError>)
    requires
        core.well_formed(),
        old(channel).id() == instance.id(),
        core.instance_id() == instance.id(),
        old(channel).local() == core.node(),
    ensures
        final(channel).same_session(*old(channel)),
        final(channel).sent() == old(channel).sent(),
        final(channel).received() == old(channel).received(),
{
    if let ControlPayload::FetchBatch { ref entries } = payload {
        if entries.is_empty() || entries.len() > super::protocol::MAX_FETCH_BATCH {
            return Err(CoreError::InvalidArgument);
        }
    }
    let bytes = encode_control_payload(payload);
    let tracked ledger = core.borrow_ledger();
    let tracked attachment = VeriCacheAttachment::Control { payload };
    match channel.send_notice_with(
        &bytes,
        Tracked(instance),
        Tracked(&ledger.submitted),
        Tracked(&ledger.knows),
        Tracked(&ledger.succeeded),
        Ghost(ISet::empty()),
        Tracked(attachment),
    ) {
        Ok(()) => Ok(()),
        Err(_) => Err(rdma_error(rdma::RdmaError(-1))),
    }
}

/// Cooperatively return a pre-received grant before posting a WRITE.
pub fn abort_write_to_peer<T: ByteTransport>(
    channel: &mut Channel<T, VeriCacheAttachment>,
    grant: Received<VeriCacheAttachment>,
) -> (r: Result<(), CoreError>)
    requires
        grant.learned(old(channel).id(), old(channel).local()),
        old(channel).received().contains_key(grant.tag),
        old(channel).received()[grant.tag] is OwnedSlot,
        grant.kind@ == Some(old(channel).received()[grant.tag]),
        grant.slot@ matches Some(tok) && slot_matches(
            tok,
            old(channel).id(),
            old(channel).received()[grant.tag]->OwnedSlot_slot,
            grant.statement@.closure(),
        ),
        grant.attachment@.valid(
            old(channel).id(),
            old(channel).peer(),
            3,
            grant.tag,
            grant.user_bytes@,
            grant.kind@,
            grant.capability,
            attachment_frontier(grant.share@, grant.slot@),
            grant.statement@,
        ),
    ensures
        final(channel).same_session(*old(channel)),
        final(channel).sent() == old(channel).sent(),
        final(channel).received() == if r.is_ok() {
            old(channel).received().remove(grant.tag)
        } else {
            old(channel).received()
        },
{
    let Some(meta) = decode_write_grant_meta(&grant.user_bytes) else {
        return Err(CoreError::InvalidArgument);
    };
    let tracked token = grant.slot.get().tracked_unwrap();
    send_write_release(
        channel,
        grant.tag,
        meta.request_id,
        None,
        Tracked(token),
        grant.statement,
        Tracked(None),
    )
}

/// A remote-access CQE is fatal to the requester's RC QP. Recover the
/// connection after the caller has consumed that CQE and returned its lease.
fn recover_write_qp<T: ByteTransport>(
    core: &CacheCore,
    channel: &mut Channel<T, VeriCacheAttachment>,
    qp: &mut rdma::QueuePair,
    cq: &rdma::CompletionQueue,
    psn: u32,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (out: Result<(), CoreError>)
    requires
        core.well_formed(),
        instance.id() == core.instance_id(),
        old(channel).local() == core.node(),
        old(channel).id() == instance.id(),
        old(channel).peer() == old(qp).peer(),
        old(qp).source().node() == core.node(),
        old(qp).source().well_formed(),
        old(qp).source().source().is_rdma_qp(),
        old(qp).source().node() != old(qp).peer(),
        cq.id() == old(qp).cq_id(),
        cq.observer() == core.node(),
        cq.in_flight().is_empty(),
        psn <= 0xffffff,
    ensures
        final(channel).same_session(*old(channel)),
        out.is_ok() ==> final(qp).ready(),
{
    rdma::modify_queue_pair_error(qp).map_err(rdma_error)?;
    rdma::reset_queue_pair(qp, cq).map_err(rdma_error)?;
    send_push_control(
        core,
        channel,
        ControlPayload::ReconnectBarrier { epoch: psn as u64 },
        Tracked(instance),
    )?;
    let endpoint = qp.reset_endpoint(psn);
    let peer = match channel.exchange_queue_pair_endpoint(&endpoint, Tracked(instance)) {
        Ok(peer) => peer,
        Err(_) => return Err(rdma_error(rdma::RdmaError(-1))),
    };
    rdma::reconnect_rc(qp, psn, peer).map_err(rdma_error)
}

/// Push a published registered frame into a pre-received write grant.
#[verifier::rlimit(120)]
pub fn push_frame_to_peer<T: ByteTransport>(
    core: &mut CacheCore,
    channel: &mut Channel<T, VeriCacheAttachment>,
    qp: &mut rdma::QueuePair,
    cq: &mut rdma::CompletionQueue,
    slab: &RegisteredSlab,
    frame: FrameId,
    grant: Received<VeriCacheAttachment>,
    scratch: &rdma::MemoryRegionSlice,
    reconnect_psn: Option<u32>,
    Tracked(scratch_tok): Tracked<&mut SlotToken>,
    Tracked(shares): Tracked<&mut ShareSource>,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (r: Result<VersionId, CoreError>)
    requires
        old(core).well_formed(),
        old(core).all_versions_bound(),
        old(core).instance_id() == instance.id(),
        old(channel).id() == instance.id(),
        old(channel).local() == old(core).node(),
        old(channel).peer() == old(qp).peer(),
        old(channel).peer() != old(channel).local(),
        old(qp).source().id() == instance.id(),
        old(qp).source().node() == old(core).node(),
        old(qp).source().well_formed(),
        old(qp).source().source().is_rdma_qp(),
        old(qp).can_post(*old(cq), 0),
        old(cq).well_formed(),
        old(qp).effective_max_rd_atomic() > 0,
        old(cq).in_flight().is_empty(),
        reconnect_psn matches Some(psn) ==> psn <= 0xffffff,
        slab.well_formed(old(core), old(qp).pd_id()),
        slab.owns(frame),
        grant.learned(instance.id(), old(core).node()),
        grant.capability matches Some(cap) && cap.well_formed() && cap.access()
            == rdma::RemoteAccess::ReadWrite && cap.share() is None && cap.slot_ref().loc.node
            == old(qp).peer() && cap.slot_ref().is_full() && cap.slot_ref().sub_len
            <= rdma::MAX_RDMA_MSG_LEN,
        old(channel).received().contains_key(grant.tag),
        grant.kind@ == old(channel).received().get(grant.tag),
        grant.kind@ == Some(GrantKind::OwnedSlot { slot: grant.capability->Some_0.slot_ref() }),
        grant.slot@ matches Some(tok) && slot_matches(
            tok,
            instance.id(),
            grant.capability->Some_0.slot_ref(),
            grant.statement@.closure(),
        ),
        grant.attachment@.valid(
            instance.id(),
            old(qp).peer(),
            3,
            grant.tag,
            grant.user_bytes@,
            grant.kind@,
            grant.capability,
            attachment_frontier(grant.share@, grant.slot@),
            grant.statement@,
        ),
        scratch.well_formed(),
        scratch.registration().gpu_device_spec() is None,
        scratch.registration().pd_id() == old(qp).pd_id(),
        scratch.registration().instance_id() == instance.id(),
        scratch.registration().access().local_write,
        scratch.slot_ref().loc.node == old(core).node(),
        0 < scratch.slot_ref().sub_len <= grant.capability->Some_0.slot_ref().sub_len,
        slot_is_owned(*old(scratch_tok), instance.id(), scratch.slot_ref().loc),
        write_admitted(slot_frontier(*old(scratch_tok)), old(core).citations()),
        old(shares).well_formed(),
        old(shares).id() == instance.id(),
        old(shares).node() == old(core).node(),
    ensures
        backend_state_preserved(old(core), final(core), write_footprint(None)),
        final(core).well_formed(),
        final(core).all_versions_bound(),
        final(core).spec_spec() == old(core).spec_spec(),
        final(core).frames_spec().same_directory(&old(core).frames_spec()),
        final(core).version_registry_spec() == old(core).version_registry_spec(),
        final(channel).same_session(*old(channel)),
        final(cq).same_queue(*old(cq)),
        final(cq).well_formed(),
        r.is_ok() ==> final(cq).in_flight().is_empty(),
        slot_is_owned(*final(scratch_tok), instance.id(), scratch.slot_ref().loc),
        final(shares).well_formed(),
        final(shares).id() == old(shares).id(),
        final(shares).node() == old(shares).node(),
{
    hide(CacheCore::well_formed);
    hide(crate::provenance::replica_valid);
    proof {
        lemma_backend_state_refl(old(core), write_footprint(None));
        reveal(crate::frame::FrameTable::same_layout);
        reveal(crate::frame::FrameTable::same_directory);
        reveal(crate::frame::FrameTable::preserves_initializing);
        reveal(crate::frame::FrameTable::preserves_fenced_leases);
    }
    let Some(meta) = decode_write_grant_meta(&grant.user_bytes) else {
        return Err(CoreError::InvalidArgument);
    };
    let Some(cap) = grant.capability else {
        return Err(CoreError::InvalidArgument);
    };
    let remote = Tracked(grant.slot.get().tracked_unwrap());
    let tracked statement = grant.statement.get();
    let ghost closure = statement.closure();
    core.merge_peer_statement(
        Tracked(instance.duplicate_submitted(&statement.submitted)),
        Tracked(instance.duplicate_knows(&statement.knows)),
        Tracked(statement.succeeded.duplicate()),
        Tracked(instance),
    );
    proof {
        assert forall|e| #[trigger] closure.contains(e) implies statement.submitted.dom().contains(
            e,
        ) by {
            if !statement.facts.contains(e) {
                let p = choose|p|
                    statement.facts.contains(p)
                        && #[trigger] statement.submitted.map()[p].preds.contains(e);
                assert(statement.submitted.map()[p].preds.subset_of(statement.submitted.dom()));
            }
        }
        assert(closure.subset_of(core.citations()));
        lemma_slab_frame_slot(
            old(core),
            slab.tier,
            slab.first_frame,
            slab.num_frames,
            slab.mr.space(),
            frame,
        );
    }
    let (lease, version, cert, share) = match core.acquire_local_lease(
        frame,
        true,
        Tracked(shares),
        Tracked(instance),
    ) {
        Ok(lease) => lease,
        Err(e) => {
            send_write_release(
                channel, grant.tag, meta.request_id, None, remote, Tracked(statement), Tracked(None),
            )?;
            return Err(e);
        },
    };
    let ghost leased = *core;
    proof {
        assert forall|s: int| 0 <= s < old(core).active_leases_spec().len()
            && (#[trigger] old(core).active_leases_spec()[s] matches Some(l) && l.internal)
            implies core.active_leases_spec()[s] == old(core).active_leases_spec()[s] by {
            assert(s != lease.slot_spec() as int);
        }
        assert(backend_state_preserved(old(core), core, write_footprint(None)));
    }
    let source = slab.mr.slot_slice((frame.0 - slab.first_frame.0) as usize);
    proof {
        lemma_core_wf_facts(core);
        lemma_published_frame_slot_valid(core, frame);
        assert(cert@.slot == core.frames_spec().frame(frame).slot);
        assert(cert@.bytes.len() == cert@.slot.slot_len);
    }
    let tracked mut ledger = {
        let tracked l = core.borrow_ledger();
        KnowledgeLedger {
            submitted: instance.duplicate_submitted(&l.submitted),
            knows: instance.duplicate_knows(&l.knows),
            succeeded: l.succeeded.duplicate(),
            revoked: instance.duplicate_revoked(&l.revoked),
        }
    };
    let ghost before_write = ledger;
    proof {
        crate::provenance::replica_survives_disjoint_writes(
            core.ledger_spec()@,
            before_write,
            core.node(),
            cert@,
        );
        assert(crate::provenance::replica_valid(before_write, core.node(), cert@));
    }
    if version.origin_node != meta.version.origin_node || version.seq != meta.version.seq
        || source.len() != cap.len() {
        core.release_local_lease(lease, share, Ticket::NONE, Tracked(instance))?;
        proof {
            assert forall|s: int| 0 <= s < old(core).active_leases_spec().len()
                && (#[trigger] old(core).active_leases_spec()[s] matches Some(l) && l.internal)
                implies core.active_leases_spec()[s] == old(core).active_leases_spec()[s] by {
                assert(s != lease.slot_spec() as int);
                assert(leased.active_leases_spec()[s] == old(core).active_leases_spec()[s]);
            }
        }
        let tracked returned = Statement {
            submitted: ledger.submitted,
            knows: ledger.knows,
            succeeded: ledger.succeeded,
            facts: ledger.citations(old(core).node()),
        };
        send_write_release(
            channel,
            grant.tag,
            meta.request_id,
            None,
            remote,
            Tracked(returned),
            Tracked(None),
        )?;
        return Err(CoreError::InvalidArgument);
    }
    let tracked mut perm = ReadPerm::Shared(share.get());
    let proof_binding = core.version_binding_for(version);
    proof {
        reveal(crate::frame::FrameTable::same_directory);
        assert(source.slot_ref() == core.frames_spec().frame(frame).slot);
        assert(source.well_formed());
        assert(core.node() == old(core).node());
        assert(ledger.valid(instance.id(), core.node()));
        assert(complete_receipts(ledger));
        assert(perm.valid_cooperative(instance.id(), source.slot_ref().loc));
        assert(transfer::context::read_admitted(perm.frontier(), ledger.citations(core.node())));
        assert(transfer::context::write_admitted(
            slot_frontier(remote@),
            ledger.citations(core.node()),
        ));
        let cited = ledger.citations(core.node());
        assert(ledger.submitted.instance_id() == instance.id());
        assert(ledger.knows.instance_id() == instance.id());
        assert(cited.subset_of(ledger.submitted.dom()));
        assert(foundation::tracked::knowledge_of(core.node(), cited).subset_of(ledger.knows.set()));
        assert(source.registration().pd_id() == qp.pd_id());
        assert(source.registration().instance_id() == instance.id());
        assert(source.slot_ref().loc.node == qp.source().node());
        assert(cap.slot_ref().loc.node == qp.peer());
        assert(source.slot_ref().sub_len == cap.slot_ref().sub_len);
        assert(ISet::empty().union(cited) =~= cited);
        assert(cited.subset_of(qp.transfer_ordered(false, ledger.submitted, cited)));
        assert(transfer::context::read_admitted(
            perm.frontier(),
            qp.transfer_ordered(false, ledger.submitted, cited),
        ));
        assert(transfer::context::write_admitted(
            slot_frontier(remote@),
            qp.transfer_ordered(false, ledger.submitted, cited),
        ));
        assert(qp.write_transfer_admitted(
            *cq,
            instance.id(),
            source,
            cap,
            0,
            false,
            perm,
            remote@,
            ledger.submitted,
            ledger.knows,
            cited,
        ));
    }
    let result = write_and_flush(
        qp,
        cq,
        &source,
        &cap,
        scratch,
        Tracked(&mut perm),
        remote,
        Tracked(scratch_tok),
        Tracked(&mut ledger),
        Tracked(instance),
    );
    let ghost after_write = ledger;
    proof {
        assert(perm is Shared);
    }
    let tracked returned_share = perm.into_shared();
    core.merge_peer_statement(
        Tracked(instance.duplicate_submitted(&ledger.submitted)),
        Tracked(instance.duplicate_knows(&ledger.knows)),
        Tracked(ledger.succeeded.duplicate()),
        Tracked(instance),
    );
    if cq.in_flight_count() == 0 {
        proof {
            assert(after_write.citations(old(core).node()).subset_of(core.citations()));
        }
        core.release_local_lease(lease, Tracked(returned_share), Ticket::NONE, Tracked(instance))?;
    }
    proof {
        assert forall|s: int| 0 <= s < old(core).active_leases_spec().len()
            && (#[trigger] old(core).active_leases_spec()[s] matches Some(l) && l.internal)
            implies core.active_leases_spec()[s] == old(core).active_leases_spec()[s] by {
            assert(s != lease.slot_spec() as int);
            assert(leased.active_leases_spec()[s] == old(core).active_leases_spec()[s]);
        }
        vstd::imap_lib::lemma_submap_of_trans(
            old(core).ledger_spec()@.submitted.map(),
            leased.ledger_spec()@.submitted.map(),
            core.ledger_spec()@.submitted.map(),
        );
        assert(old(core).ledger_spec()@.knows.set().subset_of(core.ledger_spec()@.knows.set()));
        assert(old(core).ledger_spec()@.succeeded.dom().subset_of(core.ledger_spec()@.succeeded.dom()));
        assert(core.frames_spec().preserves_initializing(&old(core).frames_spec(), None));
        assert(core.frames_spec().preserves_fenced_leases(&old(core).frames_spec()));
        assert(backend_state_preserved(old(core), core, write_footprint(None)));
    }
    let tracked statement_out = Statement {
        submitted: ledger.submitted,
        knows: ledger.knows,
        succeeded: ledger.succeeded,
        facts: ledger.citations(old(core).node()),
    };
    match result {
        Err((e, returned)) => {
            // A failed post still owns the original authority. Any posted write
            // keeps it sealed unless its visibility read also succeeds.
            let _ = returned;
            if let CoreError::Backend { kind: crate::spec::BACKEND_RDMA, code: 10 } = e {
                if let Some(psn) = reconnect_psn {
                    if cq.in_flight_count() == 0 {
                        recover_write_qp(core, channel, qp, cq, psn, Tracked(instance))?;
                    }
                }
            }
            Err(e)
        },
        Ok((token, writer, flush)) => {
            let ghost copy = ReplicaCopy {
                before: before_write,
                source: cert@,
                source_slot: source.slot_ref(),
                writer: writer@,
                destination: cap.slot_ref(),
            };
            let ghost destination_cert;
            proof {
                let node = old(core).node();
                assert(source.slot_ref() == cert@.slot);
                assert(crate::provenance::source_slice_valid(cert@, source.slot_ref()));
                assert(after_write.submitted.dom() =~= before_write.submitted.dom().insert(
                    writer@,
                ).insert(flush@));
                assert(before_write.citations(node).subset_of(after_write.citations(node)));
                assert forall|e| #[trigger]
                    after_write.submitted.dom().contains(e)
                        && !before_write.submitted.dom().contains(e) && e
                        != writer@ implies !after_write.submitted.map()[e].access.writes.contains(
                    cap.slot_ref().loc,
                ) by {
                    assert(e == flush@);
                }
                assert(copy.before.valid(after_write.submitted.instance_id(), node));
                assert(complete_receipts(copy.before));
                assert(crate::provenance::replica_valid(copy.before, node, copy.source));
                assert(cap.slot_ref().well_formed());
                assert(crate::provenance::revoked_submap(copy.before.revoked, after_write.revoked));
                assert(crate::provenance::effect_implies(
                    after_write.submitted.map()[writer@].effect,
                    copy_effect(source.slot_ref(), cap.slot_ref()),
                ));
                assert(copy.retained(after_write, node));
                destination_cert = copy.certify(after_write, node);
                assert(destination_cert.bytes == cert@.bytes) by {
                    assert(cert@.bytes.subrange(0, cert@.bytes.len() as int) =~= cert@.bytes);
                }
                super::protocol::lemma_replica_valid_to_statement(
                    after_write,
                    node,
                    destination_cert,
                );
            }
            let tracked binding = proof_binding.get().tracked_unwrap();
            let tracked evidence = WriteCommit {
                version,
                cert: destination_cert,
                flush: flush@,
                revoked: ledger.revoked,
                version_binding: binding,
            };
            send_write_release(
                channel,
                grant.tag,
                meta.request_id,
                Some(version),
                token,
                Tracked(statement_out),
                Tracked(Some(evidence)),
            )?;
            Ok(version)
        },
    }
}

/// Compatibility name for pushing a registered source frame.
pub use push_frame_to_peer as push_host_frame_to_peer;

/// Give the writer a bounded opportunity to return the grant. Interleaved
/// frames remain available for the peer dispatcher.
#[verifier::rlimit(100)]
pub fn try_revoke_write_grant_cooperatively<T: ByteTransport>(
    core: &mut CacheCore,
    channel: &mut Channel<T, VeriCacheAttachment>,
    grant: &ActiveWriteGrant,
    qp: &rdma::QueuePair,
    cq: &mut rdma::CompletionQueue,
    window: &mut rdma::MemoryWindow,
    pending: &mut Vec<ReceivedFrame<VeriCacheAttachment>>,
    spin_budget: u32,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (r: Result<Option<bool>, CoreError>)
    requires
        old(core).well_formed(),
        old(core).all_versions_bound(),
        grant.valid(old(core)),
        !grant.quarantined,
        instance.id() == old(core).instance_id(),
        old(channel).id() == instance.id(),
        old(channel).local() == old(core).node(),
        old(channel).peer() == qp.peer(),
        old(channel).sent().contains_key(grant.grant_tag),
        old(channel).sent()[grant.grant_tag] == (GrantKind::OwnedSlot {
            slot: grant.write_handle.slot@,
        }),
        qp.can_post(*old(cq), 0),
        old(cq).well_formed(),
        old(cq).in_flight().is_empty(),
        qp.source().id() == instance.id(),
        qp.source().node() == old(core).node(),
        old(window).consistent(),
        old(window).state() is Bound,
        old(window).state()->Bound_access == rdma::RemoteAccess::ReadWrite,
        old(window).state()->Bound_share is None,
        old(window).state()->Bound_qp_id == qp.id(),
        old(window).state()->Bound_slot == grant.write_handle.slot@,
        old(window).pd_id() == qp.pd_id(),
        old(window).node() == qp.source().node(),
    ensures
        backend_state_preserved(old(core), final(core), write_footprint(Some(grant.write_handle.frame))),
        final(core).well_formed(),
        final(core).all_versions_bound(),
        final(channel).same_session(*old(channel)),
        final(cq).same_queue(*old(cq)),
        final(cq).well_formed(),
        r == Ok(None) ==> *final(core) == *old(core) && *final(cq) == *old(cq) && *final(window)
            == *old(window),
        r matches Ok(Some(committed)) ==> final(window).state() == rdma::WindowState::Unbound && (
        committed || final(core).frames_spec().meta(grant.write_handle.frame).state
            == crate::frame::STATE_EMPTY),
{
    try_revoke_write_grant_cooperatively_with_slab(core, channel, grant, None, qp, cq, window, pending, spin_budget, Tracked(instance))
}

#[verifier::rlimit(100)]
pub(crate) fn try_revoke_write_grant_cooperatively_with_slab<T: ByteTransport>(
    core: &mut CacheCore,
    channel: &mut Channel<T, VeriCacheAttachment>,
    grant: &ActiveWriteGrant,
    slab: Option<&RegisteredSlab>,
    qp: &rdma::QueuePair,
    cq: &mut rdma::CompletionQueue,
    window: &mut rdma::MemoryWindow,
    pending: &mut Vec<ReceivedFrame<VeriCacheAttachment>>,
    spin_budget: u32,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (r: Result<Option<bool>, CoreError>)
    requires
        old(core).well_formed(),
        old(core).all_versions_bound(),
        grant.valid(old(core)),
        slab matches Some(s) ==> s.well_formed(old(core), s.mr_spec().pd_id())
            && s.tier == grant.write_handle.tier && s.owns(grant.write_handle.frame),
        !grant.quarantined,
        instance.id() == old(core).instance_id(),
        old(channel).id() == instance.id(),
        old(channel).local() == old(core).node(),
        old(channel).peer() == qp.peer(),
        old(channel).sent().contains_key(grant.grant_tag),
        old(channel).sent()[grant.grant_tag] == (GrantKind::OwnedSlot {
            slot: grant.write_handle.slot@,
        }),
        qp.can_post(*old(cq), 0),
        old(cq).well_formed(),
        old(cq).in_flight().is_empty(),
        qp.source().id() == instance.id(),
        qp.source().node() == old(core).node(),
        old(window).consistent(),
        old(window).state() is Bound,
        old(window).state()->Bound_access == rdma::RemoteAccess::ReadWrite,
        old(window).state()->Bound_share is None,
        old(window).state()->Bound_qp_id == qp.id(),
        old(window).state()->Bound_slot == grant.write_handle.slot@,
        old(window).pd_id() == qp.pd_id(),
        old(window).node() == qp.source().node(),
    ensures
        backend_state_preserved(old(core), final(core), write_footprint(Some(grant.write_handle.frame))),
        final(core).well_formed(),
        final(core).all_versions_bound(),
        final(channel).same_session(*old(channel)),
        final(cq).same_queue(*old(cq)),
        final(cq).well_formed(),
        r == Ok(None) ==> *final(core) == *old(core) && *final(cq) == *old(cq) && *final(window)
            == *old(window),
        r matches Ok(Some(committed)) ==> final(window).state() == rdma::WindowState::Unbound && (
        committed || final(core).frames_spec().meta(grant.write_handle.frame).state
            == crate::frame::STATE_EMPTY),
{
    proof { lemma_backend_state_refl(old(core), write_footprint(Some(grant.write_handle.frame))); }
    if send_push_control(
        core,
        channel,
        ControlPayload::WriteRevokeNotice { grant_tag: grant.grant_tag },
        Tracked(instance),
    ).is_err() {
        return Ok(None);
    }
    let mut remaining = spin_budget;
    while remaining > 0
        invariant
            *core == *old(core),
            backend_state_preserved(old(core), core, write_footprint(Some(grant.write_handle.frame))),
            core.well_formed(),
            core.all_versions_bound(),
            grant.valid(core),
            slab matches Some(s) ==> s.well_formed(core, s.mr_spec().pd_id())
                && s.tier == grant.write_handle.tier && s.owns(grant.write_handle.frame),
            !grant.quarantined,
            *cq == *old(cq),
            cq.well_formed(),
            cq.in_flight().is_empty(),
            qp.can_post(*cq, 0),
            qp.source().id() == instance.id(),
            qp.source().node() == core.node(),
            *window == *old(window),
            window.consistent(),
            window.state() is Bound,
            window.state()->Bound_access == rdma::RemoteAccess::ReadWrite,
            window.state()->Bound_share is None,
            window.state()->Bound_qp_id == qp.id(),
            window.state()->Bound_slot == grant.write_handle.slot@,
            window.pd_id() == qp.pd_id(),
            window.node() == qp.source().node(),
            channel.same_session(*old(channel)),
            channel.id() == instance.id(),
            channel.local() == core.node(),
            channel.peer() == qp.peer(),
            channel.sent().contains_key(grant.grant_tag),
            channel.sent()[grant.grant_tag] == (GrantKind::OwnedSlot {
                slot: grant.write_handle.slot@,
            }),
            instance.id() == core.instance_id(),
            remaining <= spin_budget,
        decreases remaining,
    {
        match channel.try_recv_any(Tracked(instance)) {
            Ok(None) => {},
            Err(_) => return Ok(None),
            Ok(Some(ReceivedFrame::WriteRelease(release))) => {
                if release.tag == grant.grant_tag {
                    proof {
                        let s = choose|s: Statement|
                            s.submitted == release.statement@.submitted && s.succeeded
                                == release.statement@.succeeded && s.facts
                                == release.statement@.facts && #[trigger] release.attachment@.valid(
                                instance.id(),
                                qp.peer(),
                                4,
                                release.tag,
                                release.user_bytes@,
                                release.kind@,
                                release.capability,
                                attachment_frontier(release.share@, release.slot@),
                                s,
                            );
                        assert(release.attachment@.valid(
                            instance.id(),
                            qp.peer(),
                            4,
                            release.tag,
                            release.user_bytes@,
                            release.kind@,
                            None,
                            attachment_frontier(release.share@, release.slot@),
                            release.statement@,
                        ));
                    }
                    return match complete_write_release_with_slab(
                        core,
                        grant,
                        slab,
                        qp,
                        cq,
                        window,
                        release,
                        Tracked(instance),
                    ) {
                        Ok(committed) => Ok(Some(committed)),
                        Err(e) => Err(e),
                    };
                }
                pending.push(ReceivedFrame::WriteRelease(release));
            },
            Ok(Some(frame)) => {
                proof {
                    if let ReceivedFrame::ReadRelease(read) = &frame {
                        assert(read.tag != grant.grant_tag);
                    }
                }
                pending.push(frame);
            },
        }
        remaining -= 1;
    }
    Ok(None)
}

/// Revoke a write window even when the peer is unreachable. The frame remains
/// checked out. Reconnecting the QP is a separate operation.
pub fn quarantine_write_grant<'a>(
    grant: &mut ActiveWriteGrant,
    window: &mut Option<rdma::MemoryWindow<'a>>,
    qp: &mut rdma::QueuePair<'a>,
    cq: &rdma::CompletionQueue<'a>,
) -> (r: Result<(), CoreError>)
    requires
        cq.id() == old(qp).cq_id(),
        cq.observer() == old(qp).source().node(),
        cq.in_flight().is_empty(),
        !old(grant).quarantined,
        *old(window) matches Some(w) && w.consistent() && w.state() is Bound
            && w.state()->Bound_access == rdma::RemoteAccess::ReadWrite
            && w.state()->Bound_qp_id == old(qp).id()
            && w.state()->Bound_slot == old(grant).write_handle.slot@
            && w.node() == old(qp).source().node(),
    ensures
        final(grant).write_handle == old(grant).write_handle,
        final(grant).grant_tag == old(grant).grant_tag,
        final(grant).mw_slot == old(grant).mw_slot,
        final(grant).request_id == old(grant).request_id,
        final(grant).key == old(grant).key,
        final(grant).version == old(grant).version,
        final(grant).frame_size == old(grant).frame_size,
        final(qp).source() == old(qp).source(),
        final(qp).pd_id() == old(qp).pd_id(),
        final(qp).peer() == old(qp).peer(),
        r.is_ok() ==> final(grant).quarantined && *final(window) is None
            && final(qp).state() is Reset,
        r.is_err() ==> !final(grant).quarantined && *final(window) == *old(window),
{
    rdma::modify_queue_pair_error(qp).map_err(rdma_error)?;
    let reset = rdma::reset_queue_pair(qp, cq).map_err(rdma_error)?;
    let Some(bound) = window.take() else {
        return Err(CoreError::InvalidArgument);
    };
    match rdma::dealloc_window_on_reset_qp(bound, Tracked(reset.borrow()), Tracked(None)) {
        Ok(_) => grant.quarantined = true,
        Err((e, bound, _)) => {
            *window = Some(bound);
            return Err(rdma_error(e));
        },
    }
    Ok(())
}

/// Reset the bound QP, destroy the write MW, and reconnect using endpoints
/// already exchanged with the peer. The initializing frame stays checked out.
pub fn revoke_write_grant_unilateral<'a>(
    grant: &mut ActiveWriteGrant,
    window: &mut Option<rdma::MemoryWindow<'a>>,
    qp: &mut rdma::QueuePair<'a>,
    cq: &rdma::CompletionQueue<'a>,
    pd: &'a rdma::ProtectionDomain<'a>,
    psn: u32,
    peer: rdma::QueuePairEndpoint,
    Tracked(window_name): Tracked<EventSourceToken>,
) -> (r: Result<(), CoreError>)
    requires
        cq.id() == old(qp).cq_id(),
        cq.observer() == old(qp).source().node(),
        cq.in_flight().is_empty(),
        old(qp).source().well_formed(),
        old(qp).source().source().is_rdma_qp(),
        old(qp).source().node() != old(qp).peer(),
        psn <= 0xffffff,
        peer.node() == old(qp).peer(),
        pd.id() == old(qp).pd_id(),
        pd.node() == old(qp).source().node(),
        window_name.source().is_rdma_qp(),
        window_name.well_formed(),
        window_name.node() == pd.node(),
        !old(grant).quarantined,
        *old(window) matches Some(w) && w.consistent() && w.state() is Bound
            && w.state()->Bound_access == rdma::RemoteAccess::ReadWrite && w.state()->Bound_qp_id
            == old(qp).id() && w.state()->Bound_slot == old(grant).write_handle.slot@ && w.node()
            == old(qp).source().node(),
    ensures
        final(grant).write_handle == old(grant).write_handle,
        final(grant).grant_tag == old(grant).grant_tag,
        final(grant).mw_slot == old(grant).mw_slot,
        final(grant).request_id == old(grant).request_id,
        final(grant).key == old(grant).key,
        final(grant).version == old(grant).version,
        final(grant).frame_size == old(grant).frame_size,
        r.is_ok() ==> final(grant).quarantined && final(qp).ready()
            && final(qp).state() is ReadyToSend && (*final(window) matches Some(w) && w.state()
            == rdma::WindowState::Unbound && w.pd_id() == pd.id() && w.node() == pd.node()),
        !final(grant).quarantined ==> *final(window) == *old(window),
{
    quarantine_write_grant(grant, window, qp, cq)?;
    rdma::reconnect_rc(qp, psn, peer).map_err(rdma_error)?;
    *window = Some(rdma::alloc_window(pd, Tracked(window_name)).map_err(rdma_error)?);
    Ok(())
}

/// Result of cooperative-first write revocation.
pub enum WriteRevocation {
    Released { committed: bool },
    Quarantined,
}

/// Wait for a cooperative return, then destroy the MW on a reset QP if the
/// writer did not return its token within the polling budget.
pub fn revoke_write_grant_cooperative_first<'a, T: ByteTransport>(
    core: &mut CacheCore,
    channel: &mut Channel<T, VeriCacheAttachment>,
    grant: &mut ActiveWriteGrant,
    window: &mut Option<rdma::MemoryWindow<'a>>,
    qp: &mut rdma::QueuePair<'a>,
    cq: &mut rdma::CompletionQueue<'a>,
    pending: &mut Vec<ReceivedFrame<VeriCacheAttachment>>,
    spin_budget: u32,
    pd: &'a rdma::ProtectionDomain<'a>,
    psn: u32,
    peer: rdma::QueuePairEndpoint,
    Tracked(window_name): Tracked<EventSourceToken>,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (r: Result<WriteRevocation, CoreError>)
    requires
        old(core).well_formed(),
        old(core).all_versions_bound(),
        old(grant).valid(old(core)),
        !old(grant).quarantined,
        instance.id() == old(core).instance_id(),
        old(channel).id() == instance.id(),
        old(channel).local() == old(core).node(),
        old(channel).peer() == old(qp).peer(),
        old(channel).sent().contains_key(old(grant).grant_tag),
        old(channel).sent()[old(grant).grant_tag] == (GrantKind::OwnedSlot {
            slot: old(grant).write_handle.slot@,
        }),
        old(qp).can_post(*old(cq), 0),
        old(cq).well_formed(),
        old(qp).source().well_formed(),
        old(qp).source().source().is_rdma_qp(),
        old(cq).in_flight().is_empty(),
        old(qp).source().id() == instance.id(),
        old(qp).source().node() == old(core).node(),
        old(qp).source().node() != old(qp).peer(),
        psn <= 0xffffff,
        peer.node() == old(qp).peer(),
        pd.id() == old(qp).pd_id(),
        pd.node() == old(qp).source().node(),
        window_name.source().is_rdma_qp(),
        window_name.well_formed(),
        window_name.node() == pd.node(),
        *old(window) matches Some(w) && w.consistent() && w.state() is Bound
            && w.state()->Bound_access == rdma::RemoteAccess::ReadWrite
            && w.state()->Bound_share is None && w.state()->Bound_qp_id == old(qp).id()
            && w.state()->Bound_slot == old(grant).write_handle.slot@ && w.node() == old(
            qp,
        ).source().node() && w.pd_id() == old(qp).pd_id(),
    ensures
        backend_state_preserved(old(core), final(core), write_footprint(Some(old(grant).write_handle.frame))),
        final(core).well_formed(),
        final(core).all_versions_bound(),
        final(channel).same_session(*old(channel)),
        final(cq).well_formed(),
        final(cq).same_queue(*old(cq)),
        r matches Ok(WriteRevocation::Released { committed }) ==> *final(qp) == *old(qp) && (
        committed || final(core).frames_spec().meta(old(grant).write_handle.frame).state
            == crate::frame::STATE_EMPTY),
        r matches Ok(WriteRevocation::Quarantined) ==> final(grant).quarantined && *final(core)
            == *old(core) && final(qp).ready(),
{
    revoke_write_grant_cooperative_first_with_slab(core, channel, grant, None, window, qp, cq, pending, spin_budget, pd, psn, peer, Tracked(window_name), Tracked(instance))
}

#[verifier::rlimit(100)]
pub(crate) fn revoke_write_grant_cooperative_first_with_slab<'a, T: ByteTransport>(
    core: &mut CacheCore,
    channel: &mut Channel<T, VeriCacheAttachment>,
    grant: &mut ActiveWriteGrant,
    slab: Option<&RegisteredSlab>,
    window: &mut Option<rdma::MemoryWindow<'a>>,
    qp: &mut rdma::QueuePair<'a>,
    cq: &mut rdma::CompletionQueue<'a>,
    pending: &mut Vec<ReceivedFrame<VeriCacheAttachment>>,
    spin_budget: u32,
    pd: &'a rdma::ProtectionDomain<'a>,
    psn: u32,
    peer: rdma::QueuePairEndpoint,
    Tracked(window_name): Tracked<EventSourceToken>,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (r: Result<WriteRevocation, CoreError>)
    requires
        old(core).well_formed(),
        old(core).all_versions_bound(),
        old(grant).valid(old(core)),
        slab matches Some(s) ==> s.well_formed(old(core), s.mr_spec().pd_id())
            && s.tier == old(grant).write_handle.tier && s.owns(old(grant).write_handle.frame),
        !old(grant).quarantined,
        instance.id() == old(core).instance_id(),
        old(channel).id() == instance.id(),
        old(channel).local() == old(core).node(),
        old(channel).peer() == old(qp).peer(),
        old(channel).sent().contains_key(old(grant).grant_tag),
        old(channel).sent()[old(grant).grant_tag] == (GrantKind::OwnedSlot {
            slot: old(grant).write_handle.slot@,
        }),
        old(qp).can_post(*old(cq), 0),
        old(cq).well_formed(),
        old(qp).source().well_formed(),
        old(qp).source().source().is_rdma_qp(),
        old(cq).in_flight().is_empty(),
        old(qp).source().id() == instance.id(),
        old(qp).source().node() == old(core).node(),
        old(qp).source().node() != old(qp).peer(),
        psn <= 0xffffff,
        peer.node() == old(qp).peer(),
        pd.id() == old(qp).pd_id(),
        pd.node() == old(qp).source().node(),
        window_name.source().is_rdma_qp(),
        window_name.well_formed(),
        window_name.node() == pd.node(),
        *old(window) matches Some(w) && w.consistent() && w.state() is Bound
            && w.state()->Bound_access == rdma::RemoteAccess::ReadWrite
            && w.state()->Bound_share is None && w.state()->Bound_qp_id == old(qp).id()
            && w.state()->Bound_slot == old(grant).write_handle.slot@ && w.node() == old(
            qp,
        ).source().node() && w.pd_id() == old(qp).pd_id(),
    ensures
        backend_state_preserved(old(core), final(core), write_footprint(Some(old(grant).write_handle.frame))),
        final(core).well_formed(),
        final(core).all_versions_bound(),
        final(channel).same_session(*old(channel)),
        final(cq).well_formed(),
        final(cq).same_queue(*old(cq)),
        r matches Ok(WriteRevocation::Released { committed }) ==> *final(qp) == *old(qp) && (
        committed || final(core).frames_spec().meta(old(grant).write_handle.frame).state
            == crate::frame::STATE_EMPTY),
        r matches Ok(WriteRevocation::Quarantined) ==> final(grant).quarantined && *final(core)
            == *old(core) && final(qp).ready(),
{
    let Some(bound) = window.as_mut() else {
        return Err(CoreError::InvalidArgument);
    };
    if let Some(committed) = try_revoke_write_grant_cooperatively_with_slab(
        core,
        channel,
        grant,
        slab,
        qp,
        cq,
        bound,
        pending,
        spin_budget,
        Tracked(instance),
    )? {
        return Ok(WriteRevocation::Released { committed });
    }
    revoke_write_grant_unilateral(grant, window, qp, cq, pd, psn, peer, Tracked(window_name))?;
    Ok(WriteRevocation::Quarantined)
}

/// Post one-sided WRITE followed by a same-QP READ into host scratch space.
/// The destination token stays sealed until the flush CQE succeeds.
#[verifier::rlimit(100)]
pub fn write_and_flush(
    qp: &mut rdma::QueuePair,
    cq: &mut rdma::CompletionQueue,
    source: &rdma::MemoryRegionSlice,
    destination: &rdma::RemoteCapability,
    scratch: &rdma::MemoryRegionSlice,
    Tracked(source_perm): Tracked<&mut ReadPerm>,
    Tracked(destination_tok): Tracked<SlotToken>,
    Tracked(scratch_tok): Tracked<&mut SlotToken>,
    Tracked(ledger): Tracked<&mut KnowledgeLedger>,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (r: Result<
    (Tracked<SlotToken>, Ghost<TransferEvent>, Ghost<TransferEvent>),
    (CoreError, Tracked<Option<SlotToken>>),
>)
    requires
        old(cq).in_flight().is_empty(),
        old(qp).peer() != old(qp).source().node(),
        old(qp).source().source().is_rdma_qp(),
        old(qp).source().well_formed(),
        old(qp).effective_max_rd_atomic() > 0,
        old(qp).write_transfer_admitted(
            *old(cq),
            instance.id(),
            *source,
            *destination,
            0,
            false,
            *old(source_perm),
            destination_tok,
            old(ledger).submitted,
            old(ledger).knows,
            old(ledger).citations(old(qp).source().node()),
        ),
        old(ledger).valid(instance.id(), old(qp).source().node()),
        complete_receipts(*old(ledger)),
        destination.share() is None,
        scratch.well_formed(),
        scratch.registration().gpu_device_spec() is None,
        scratch.registration().pd_id() == old(qp).pd_id(),
        scratch.registration().instance_id() == instance.id(),
        scratch.registration().access().local_write,
        scratch.slot_ref().loc.node == old(qp).source().node(),
        0 < scratch.slot_ref().sub_len <= destination.slot_ref().sub_len,
        slot_is_owned(*old(scratch_tok), instance.id(), scratch.slot_ref().loc),
        write_admitted(
            slot_frontier(*old(scratch_tok)),
            old(ledger).citations(old(qp).source().node()),
        ),
    ensures
        final(cq).well_formed(),
        final(cq).same_queue(*old(cq)),
        final(qp).ready(),
        final(qp).source().node() == old(qp).source().node(),
        final(qp).source().id() == old(qp).source().id(),
        final(qp).source().source() == old(qp).source().source(),
        final(qp).source().well_formed(),
        final(qp).peer() == old(qp).peer(),
        final(qp).pd_id() == old(qp).pd_id(),
        final(qp).cq_id() == old(qp).cq_id(),
        final(ledger).valid(instance.id(), final(qp).source().node()),
        complete_receipts(*final(ledger)),
        old(ledger).submitted.map().submap_of(final(ledger).submitted.map()),
        old(ledger).knows.set().subset_of(final(ledger).knows.set()),
        old(ledger).succeeded.dom().subset_of(final(ledger).succeeded.dom()),
        final(ledger).revoked == old(ledger).revoked,
        slot_is_owned(*final(scratch_tok), instance.id(), scratch.slot_ref().loc),
        r matches Err((_, ret)) ==> ret@ is Some ==> ret@ == Some(destination_tok)
            && *final(source_perm) == *old(source_perm) && *final(cq) == *old(cq) && *final(qp)
            == *old(qp),
        *final(source_perm) == *old(source_perm) || final(source_perm).advanced_read(
            *old(source_perm),
            old(qp).source().next_event(),
        ),
        final(cq).in_flight().is_empty() ==> (*final(source_perm) == *old(source_perm) || (
        final(source_perm).advanced_read(*old(source_perm), old(qp).source().next_event())
            && final(ledger).citations(final(qp).source().node()).contains(
            old(qp).source().next_event(),
        ))),
        r matches Ok((slot, writer, flush)) ==> {
            let node = final(qp).source().node();
            &&& final(cq).in_flight().is_empty()
            &&& final(source_perm).advanced_read(*old(source_perm), writer@)
            &&& slot_is_owned(slot@, instance.id(), destination.slot_ref().loc)
            &&& slot_frontier(slot@).last_writer == Some(writer@)
            &&& slot_frontier(slot@).readers == ISet::empty().insert(flush@)
            &&& final(ledger).citations(node).contains(writer@)
            &&& final(ledger).citations(node).contains(flush@)
            &&& final(ledger).succeeded.contains(writer@)
            &&& final(ledger).succeeded.contains(flush@)
            &&& writer@ == old(qp).source().next_event()
            &&& writer@.source == flush@.source
            &&& writer@.source.is_rdma_qp()
            &&& flush@.observer == node
            &&& !old(ledger).submitted.dom().contains(writer@)
            &&& final(ledger).submitted.dom() == old(ledger).submitted.dom().insert(writer@).insert(
                flush@,
            )
            &&& final(ledger).submitted.map()[writer@].preds.subset_of(old(ledger).submitted.dom())
            &&& old(ledger).citations(node).subset_of(final(ledger).submitted.map()[writer@].preds)
            &&& final(ledger).submitted.map()[writer@].access.reads.contains(source.slot_ref().loc)
            &&& final(ledger).submitted.map()[writer@].access.writes.contains(
                destination.slot_ref().loc,
            )
            &&& final(ledger).submitted.map()[flush@].access.writes == ISet::empty().insert(
                scratch.slot_ref().loc,
            )
            &&& final(ledger).submitted.map()[flush@].preds.contains(writer@)
            &&& final(ledger).submitted.map()[flush@].access.reads.contains(
                destination.slot_ref().loc,
            )
            &&& final(ledger).submitted.map()[writer@].effect == copy_effect(
                source.slot_ref(),
                destination.slot_ref(),
            )
        },
{
    let ghost node = qp.source().node();
    let ghost initial_ledger = *ledger;
    let ghost cited = ledger.citations(node);
    qp.lemma_next_event_unsubmitted(Tracked(instance), Tracked(&ledger.submitted));
    let (writer, write_sub, pending) = match rdma::post_rdma_write(
        qp,
        cq,
        Tracked(instance),
        source,
        destination,
        0,
        false,
        Tracked(source_perm),
        Tracked(destination_tok),
        Tracked(&mut ledger.submitted),
        Tracked(&ledger.knows),
        Ghost(cited),
    ) {
        Ok(posted) => posted,
        Err((e, tok)) => return Err((rdma_error(e), Tracked(Some(tok.get())))),
    };
    proof {
        ledger.record_submitted(write_sub.get());
        assert(complete_receipts(*ledger));
        assert(ledger.submitted.dom() =~= initial_ledger.submitted.dom().insert(writer@));
        assert(initial_ledger.citations(node).subset_of(ledger.submitted.map()[writer@].preds));
        assert(ledger.submitted.map()[writer@].preds.subset_of(initial_ledger.submitted.dom())) by {
            assert forall|e| #[trigger]
                ledger.submitted.map()[writer@].preds.contains(
                    e,
                ) implies initial_ledger.submitted.dom().contains(e) by {
                if !cited.contains(e) {
                    let p = choose|p|
                        cited.contains(p)
                            && #[trigger] initial_ledger.submitted.map()[p].preds.contains(e);
                    assert(initial_ledger.submitted.map()[p].preds.subset_of(
                        initial_ledger.submitted.dom(),
                    ));
                }
            }
        }
    }
    let write_completion = match wait_write_cqe(cq, Tracked(instance)) {
        Ok(c) => c,
        Err(e) => return Err((e, Tracked(None))),
    };
    match write_completion {
        rdma::Completed::Data { knows, succeeded, .. } => {
            proof {
                ledger.record_knows(knows.get());
                let ghost before_success = *ledger;
                ledger.record_succeeded(succeeded.get());
                assert forall|e| #[trigger]
                    ledger.succeeded.contains(e) implies ledger.submitted.dom().contains(e) by {
                    if e != writer@ {
                        assert(before_success.succeeded.contains(e));
                    }
                }
                assert(ledger.valid(instance.id(), node));
                assert(ledger.citations(node).contains(writer@));
            }
        },
        rdma::Completed::DataFailed { status, knows, .. } => {
            proof {
                ledger.record_knows(knows.get());
            }
            return Err((rdma_error(rdma::RdmaError(status)), Tracked(None)));
        },
        _ => {
            proof {
                assert(false);
            }
            return Err((CoreError::InvalidArgument, Tracked(None)));
        },
    }
    let remote_flush = destination.sub_slice(0, scratch.len());
    let tracked mut pending = pending.get();
    let ghost before_flush_ledger = *ledger;
    let ghost cited = ledger.citations(node);
    qp.lemma_next_event_unsubmitted(Tracked(instance), Tracked(&ledger.submitted));
    let (flush, flush_sub) = match rdma::post_rdma_write_flush_read(
        qp,
        cq,
        Tracked(instance),
        scratch,
        &remote_flush,
        0,
        false,
        Tracked(&mut pending),
        Tracked(scratch_tok),
        Tracked(&mut ledger.submitted),
        Tracked(&ledger.knows),
        Ghost(cited),
    ) {
        Ok(posted) => posted,
        Err(e) => return Err((rdma_error(e), Tracked(None))),
    };
    proof {
        ledger.record_submitted(flush_sub.get());
        assert(complete_receipts(*ledger));
        assert(ledger.submitted.dom() =~= before_flush_ledger.submitted.dom().insert(flush@));
        assert(ledger.submitted.map()[flush@].access.writes =~= ISet::empty().insert(
            scratch.slot_ref().loc,
        ));
    }
    let flush_completion = match wait_write_cqe(cq, Tracked(instance)) {
        Ok(c) => c,
        Err(e) => return Err((e, Tracked(None))),
    };
    match flush_completion {
        rdma::Completed::Data { knows, succeeded, .. } => {
            let tracked tok;
            proof {
                let tracked flush_success = succeeded.get();
                tok =
                rdma::complete_remote_write_visibility(
                    pending,
                    flush,
                    &ledger.submitted,
                    &flush_success,
                );
                ledger.record_knows(knows.get());
                let ghost before_success = *ledger;
                ledger.record_succeeded(flush_success);
                assert forall|e| #[trigger]
                    ledger.succeeded.contains(e) implies ledger.submitted.dom().contains(e) by {
                    if e != flush@ {
                        assert(before_success.succeeded.contains(e));
                    }
                }
                assert(ledger.valid(instance.id(), node));
                assert(ledger.citations(node).contains(flush@));
                assert(ledger.citations(node).contains(writer@));
                assert(writer@ == old(qp).source().next_event());
                assert(flush@.source == writer@.source);
                assert(flush@.observer == node);
                assert(writer@.source.is_rdma_qp());
                assert(slot_frontier(tok).readers =~= ISet::empty().insert(flush@));
                assert(ledger.submitted.dom() =~= initial_ledger.submitted.dom().insert(
                    writer@,
                ).insert(flush@));
                assert(ledger.submitted.map()[flush@].preds.contains(writer@));
                assert(ledger.submitted.map()[flush@].access.reads.contains(
                    destination.slot_ref().loc,
                ));
                assert(ledger.submitted.map()[writer@].access.writes.contains(
                    destination.slot_ref().loc,
                ));
                assert(ledger.submitted.map()[writer@].access.reads.contains(
                    source.slot_ref().loc,
                ));
            }
            Ok((Tracked(tok), writer, flush))
        },
        rdma::Completed::DataFailed { status, knows, .. } => {
            proof {
                ledger.record_knows(knows.get());
            }
            Err((rdma_error(rdma::RdmaError(status)), Tracked(None)))
        },
        _ => Err((CoreError::InvalidArgument, Tracked(None))),
    }
}

} // verus!
