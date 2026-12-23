//! Verified Milestone 3 RDMA peer protocol: LE binary codecs and constructive
//! `VeriCacheAttachment` implementing `ChannelAttachment`.
use super::*;
#[cfg(verus_only)]
use crate::provenance::{
    certificate_valid_in, ledger_consistent_with_history, replica_valid, revoked_submap,
    KnowledgeLedger, ValueCertificate,
};
#[cfg(verus_only)]
pub use crate::provenance::{
    lemma_statement_valid_in_receiver_ledger, statement_consistent_with_history,
    statement_replica_valid,
};
#[cfg(verus_only)]
use foundation::tracked::Frontier;
#[cfg(verus_only)]
use transfer::context::{cluster_version_instance_id, SubmittedMap, SucceededMap};
use transfer::context::{RevokedMap, VersionBinding};
#[cfg(verus_only)]
use transfer::domain::SlotRef;
#[cfg(verus_only)]
use transfer::domain::{NodeId, SlotLoc, TransferDomain, TransferEvent, TransferShare};
#[cfg(verus_only)]
use transfer::rdma::RemoteCapability;
use transfer::transport::ChannelAttachment;
#[cfg(verus_only)]
use transfer::transport::{GrantKind, GrantTag, Statement};
#[cfg(verus_only)]
use vstd::bytes::{
    lemma_auto_spec_u16_to_from_le_bytes, lemma_auto_spec_u64_to_from_le_bytes,
    spec_u16_to_le_bytes, spec_u64_to_le_bytes,
};
use vstd::bytes::{u16_from_le_bytes, u16_to_le_bytes, u64_from_le_bytes, u64_to_le_bytes};
use vstd::prelude::*;
#[cfg(verus_only)]
use vstd::tokens::InstanceId;

verus! {

broadcast use {
    vstd::imap::group_imap_lemmas,
    vstd::iset::group_iset_lemmas,
    vstd::map::group_map_lemmas,
    vstd::seq::group_seq_axioms,
    vstd::seq_lib::group_seq_properties,
};

/// Wire protocol magic isolating Milestone 3 `VeriCacheAttachment` sessions (`b"VCM3"`).
pub const PROTOCOL_MAGIC: u32 = 0x5643_4d33;

/// Control-plane notice payloads carried inside `Channel` `NOTICE` (`op == 5`) frames.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(verus_only, verifier::allow(autoderive_clone_without_spec))]
pub enum ControlPayload {
    FetchRequest { request_id: u64, key: ObjectKey },
    FetchBatch { entries: Vec<(u64, ObjectKey)> },
    FetchMiss { request_id: u64 },
    RevokeNotice { grant_tag: u64 },
    RevokeAck { grant_tag: u64 },
    ReconnectBarrier { epoch: u64 },
    PushRequest { request_id: u64, key: ObjectKey, version: VersionId },
    PushReject { request_id: u64 },
    WriteRevokeNotice { grant_tag: u64 },
    WriteRevokeAck { grant_tag: u64 },
}

/// Wire metadata carried inside `READ_GRANT` (`op == 1`) `user_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadGrantMeta {
    pub request_id: u64,
    pub key: ObjectKey,
    pub version: VersionId,
    pub frame_size: u64,
}

/// Wire metadata carried inside `READ_RELEASE` (`op == 2`) `user_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadReleaseMeta {
    pub request_id: u64,
}

/// Wire metadata carried inside `WRITE_GRANT` (`op == 3`) `user_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteGrantMeta {
    pub request_id: u64,
    pub key: ObjectKey,
    pub version: VersionId,
    pub frame_size: u64,
}

/// Wire metadata carried inside `WRITE_RELEASE` (`op == 4`) `user_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteReleaseMeta {
    pub request_id: u64,
    pub committed: bool,
}

pub const CONTROL_TAG_FETCH_REQUEST: u8 = 1;

pub const CONTROL_TAG_FETCH_MISS: u8 = 2;

pub const CONTROL_TAG_REVOKE_NOTICE: u8 = 3;

pub const CONTROL_TAG_REVOKE_ACK: u8 = 4;

pub const CONTROL_TAG_RECONNECT_BARRIER: u8 = 5;

pub const CONTROL_TAG_FETCH_BATCH: u8 = 6;

pub const CONTROL_TAG_PUSH_REQUEST: u8 = 7;

pub const CONTROL_TAG_PUSH_REJECT: u8 = 8;

pub const CONTROL_TAG_WRITE_REVOKE_NOTICE: u8 = 9;

pub const CONTROL_TAG_WRITE_REVOKE_ACK: u8 = 10;

pub const MAX_FETCH_BATCH: usize = 64;

const FETCH_ENTRY_LEN: usize = 40;

pub const FETCH_REQUEST_LEN: usize = 41;

pub const PUSH_REQUEST_LEN: usize = 51;

pub const RECONNECT_BARRIER_LEN: usize = 9;

pub const READ_GRANT_META_LEN: usize = 58;

pub const READ_RELEASE_META_LEN: usize = 8;

pub const WRITE_GRANT_META_LEN: usize = READ_GRANT_META_LEN;

pub const WRITE_RELEASE_META_LEN: usize = READ_RELEASE_META_LEN + 1;

pub open spec fn encode_key_spec(k: ObjectKey) -> Seq<u8> {
    spec_u64_to_le_bytes(k.0[0]) + spec_u64_to_le_bytes(k.0[1]) + spec_u64_to_le_bytes(k.0[2])
        + spec_u64_to_le_bytes(k.0[3])
}

pub open spec fn encode_fetch_entry(entry: (u64, ObjectKey)) -> Seq<u8> {
    spec_u64_to_le_bytes(entry.0) + encode_key_spec(entry.1)
}

pub open spec fn encode_fetch_entries(entries: Seq<(u64, ObjectKey)>) -> Seq<u8> {
    Seq::new(40 * entries.len(), |i: int| encode_fetch_entry(entries[i / 40])[i % 40])
}

proof fn lemma_fetch_entry_chunk(entries: Seq<(u64, ObjectKey)>, i: int)
    requires
        0 <= i < entries.len(),
    ensures
        encode_fetch_entries(entries).subrange(40 * i, 40 * (i + 1)) == encode_fetch_entry(
            entries[i],
        ),
{
    lemma_auto_spec_u64_to_from_le_bytes();
    let chunk = encode_fetch_entries(entries).subrange(40 * i, 40 * (i + 1));
    let entry = encode_fetch_entry(entries[i]);
    assert forall|j: int| 0 <= j < 40 implies chunk[j] == entry[j] by {
        assert((40 * i + j) / 40 == i && (40 * i + j) % 40 == j) by (nonlinear_arith)
            requires
                0 <= j < 40,
        ;
    }
    assert(chunk =~= entry);
}

proof fn lemma_fetch_entries_push(entries: Seq<(u64, ObjectKey)>, entry: (u64, ObjectKey))
    ensures
        encode_fetch_entries(entries.push(entry)) == encode_fetch_entries(entries)
            + encode_fetch_entry(entry),
{
    lemma_auto_spec_u64_to_from_le_bytes();
    let left = encode_fetch_entries(entries.push(entry));
    let right = encode_fetch_entries(entries) + encode_fetch_entry(entry);
    lemma_fetch_entry_chunk(entries.push(entry), entries.len() as int);
    assert forall|i: int| 0 <= i < left.len() implies left[i] == right[i] by {
        if i < 40 * entries.len() {
            assert(0 <= i / 40 < entries.len()) by (nonlinear_arith)
                requires
                    0 <= i < 40 * entries.len(),
            ;
        } else {
            let start = 40 * entries.len() as int;
            assert(left[i] == left.subrange(start, start + 40)[i - start]);
        }
    }
    assert(left =~= right);
}

pub open spec fn control_payload_valid(p: ControlPayload) -> bool {
    p matches ControlPayload::FetchBatch { entries } ==> 0 < entries.len() <= MAX_FETCH_BATCH
}

pub open spec fn encode_control_payload_spec(p: ControlPayload) -> Seq<u8> {
    match p {
        ControlPayload::FetchRequest { request_id, key } => seq![CONTROL_TAG_FETCH_REQUEST]
            + spec_u64_to_le_bytes(request_id) + encode_key_spec(key),
        ControlPayload::FetchBatch { entries } => seq![CONTROL_TAG_FETCH_BATCH]
            + encode_fetch_entries(entries@),
        ControlPayload::FetchMiss { request_id } => seq![CONTROL_TAG_FETCH_MISS]
            + spec_u64_to_le_bytes(request_id),
        ControlPayload::RevokeNotice { grant_tag } => seq![CONTROL_TAG_REVOKE_NOTICE]
            + spec_u64_to_le_bytes(grant_tag),
        ControlPayload::RevokeAck { grant_tag } => seq![CONTROL_TAG_REVOKE_ACK]
            + spec_u64_to_le_bytes(grant_tag),
        ControlPayload::ReconnectBarrier { epoch } => seq![CONTROL_TAG_RECONNECT_BARRIER]
            + spec_u64_to_le_bytes(epoch),
        ControlPayload::PushRequest { request_id, key, version } => seq![CONTROL_TAG_PUSH_REQUEST]
            + spec_u64_to_le_bytes(request_id) + encode_key_spec(key) + spec_u16_to_le_bytes(
            version.origin_node,
        ) + spec_u64_to_le_bytes(version.seq),
        ControlPayload::PushReject { request_id } => seq![CONTROL_TAG_PUSH_REJECT]
            + spec_u64_to_le_bytes(request_id),
        ControlPayload::WriteRevokeNotice { grant_tag } => seq![CONTROL_TAG_WRITE_REVOKE_NOTICE]
            + spec_u64_to_le_bytes(grant_tag),
        ControlPayload::WriteRevokeAck { grant_tag } => seq![CONTROL_TAG_WRITE_REVOKE_ACK]
            + spec_u64_to_le_bytes(grant_tag),
    }
}

pub open spec fn encode_read_grant_meta_spec(m: ReadGrantMeta) -> Seq<u8> {
    spec_u64_to_le_bytes(m.request_id) + encode_key_spec(m.key) + spec_u16_to_le_bytes(
        m.version.origin_node,
    ) + spec_u64_to_le_bytes(m.version.seq) + spec_u64_to_le_bytes(m.frame_size)
}

pub open spec fn encode_read_release_meta_spec(m: ReadReleaseMeta) -> Seq<u8> {
    spec_u64_to_le_bytes(m.request_id)
}

pub open spec fn encode_write_grant_meta_spec(m: WriteGrantMeta) -> Seq<u8> {
    encode_read_grant_meta_spec(
        ReadGrantMeta {
            request_id: m.request_id,
            key: m.key,
            version: m.version,
            frame_size: m.frame_size,
        },
    )
}

pub open spec fn encode_write_release_meta_spec(m: WriteReleaseMeta) -> Seq<u8> {
    spec_u64_to_le_bytes(m.request_id) + seq![
        if m.committed {
            1u8
        } else {
            0u8
        },
    ]
}

fn push_u16_le(buf: &mut Vec<u8>, v: u16)
    ensures
        final(buf)@ == old(buf)@ + spec_u16_to_le_bytes(v),
{
    let arr = u16_to_le_bytes(v);
    let ghost start = buf@;
    buf.push(arr[0]);
    buf.push(arr[1]);
    proof {
        assert(buf@ =~= start + arr@);
    }
}

fn push_u64_le(buf: &mut Vec<u8>, v: u64)
    ensures
        final(buf)@ == old(buf)@ + spec_u64_to_le_bytes(v),
{
    let arr = u64_to_le_bytes(v);
    let ghost start = buf@;
    buf.push(arr[0]);
    buf.push(arr[1]);
    buf.push(arr[2]);
    buf.push(arr[3]);
    buf.push(arr[4]);
    buf.push(arr[5]);
    buf.push(arr[6]);
    buf.push(arr[7]);
    proof {
        assert(buf@ =~= start + arr@);
    }
}

fn push_key_le(buf: &mut Vec<u8>, key: ObjectKey)
    ensures
        final(buf)@ == old(buf)@ + encode_key_spec(key),
{
    let ghost start = buf@;
    push_u64_le(buf, key.0[0]);
    push_u64_le(buf, key.0[1]);
    push_u64_le(buf, key.0[2]);
    push_u64_le(buf, key.0[3]);
    proof {
        assert(buf@ =~= start + encode_key_spec(key));
    }
}

fn read_u16_le(bytes: &[u8], off: usize) -> (v: u16)
    requires
        off + 2 <= bytes@.len(),
    ensures
        spec_u16_to_le_bytes(v) == bytes@.subrange(off as int, (off + 2) as int),
{
    proof {
        lemma_auto_spec_u16_to_from_le_bytes();
    }
    let arr: [u8; 2] = [bytes[off], bytes[off + 1]];
    let v = u16_from_le_bytes(&arr);
    proof {
        assert(arr@ =~= bytes@.subrange(off as int, (off + 2) as int));
    }
    v
}

fn read_u64_le(bytes: &[u8], off: usize) -> (v: u64)
    requires
        off + 8 <= bytes@.len(),
    ensures
        spec_u64_to_le_bytes(v) == bytes@.subrange(off as int, (off + 8) as int),
{
    proof {
        lemma_auto_spec_u64_to_from_le_bytes();
    }
    let arr: [u8; 8] = [
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ];
    let v = u64_from_le_bytes(&arr);
    proof {
        assert(arr@ =~= bytes@.subrange(off as int, (off + 8) as int));
    }
    v
}

fn read_key_le(bytes: &[u8], off: usize) -> (k: ObjectKey)
    requires
        off <= usize::MAX - 32,
        off + 32 <= bytes@.len(),
    ensures
        encode_key_spec(k) == bytes@.subrange(off as int, (off + 32) as int),
{
    let w0 = read_u64_le(bytes, off);
    let w1 = read_u64_le(bytes, off + 8);
    let w2 = read_u64_le(bytes, off + 16);
    let w3 = read_u64_le(bytes, off + 24);
    let k = ObjectKey([w0, w1, w2, w3]);
    proof {
        assert(encode_key_spec(k) =~= bytes@.subrange(off as int, (off + 32) as int));
    }
    k
}

pub proof fn lemma_encode_key_injective(a: ObjectKey, b: ObjectKey)
    requires
        encode_key_spec(a) == encode_key_spec(b),
    ensures
        a == b,
{
    lemma_auto_spec_u64_to_from_le_bytes();
    assert(encode_key_spec(a).subrange(0, 8) =~= spec_u64_to_le_bytes(a.0[0]));
    assert(encode_key_spec(b).subrange(0, 8) =~= spec_u64_to_le_bytes(b.0[0]));
    assert(encode_key_spec(a).subrange(8, 16) =~= spec_u64_to_le_bytes(a.0[1]));
    assert(encode_key_spec(b).subrange(8, 16) =~= spec_u64_to_le_bytes(b.0[1]));
    assert(encode_key_spec(a).subrange(16, 24) =~= spec_u64_to_le_bytes(a.0[2]));
    assert(encode_key_spec(b).subrange(16, 24) =~= spec_u64_to_le_bytes(b.0[2]));
    assert(encode_key_spec(a).subrange(24, 32) =~= spec_u64_to_le_bytes(a.0[3]));
    assert(encode_key_spec(b).subrange(24, 32) =~= spec_u64_to_le_bytes(b.0[3]));
    assert(a.0 =~= b.0);
}

pub fn encode_control_payload(payload: ControlPayload) -> (out: Vec<u8>)
    ensures
        out@ == encode_control_payload_spec(payload),
{
    let mut out: Vec<u8> = Vec::new();
    match payload {
        ControlPayload::FetchRequest { request_id, key } => {
            out.push(CONTROL_TAG_FETCH_REQUEST);
            push_u64_le(&mut out, request_id);
            push_key_le(&mut out, key);
        },
        ControlPayload::FetchBatch { entries } => {
            out.push(CONTROL_TAG_FETCH_BATCH);
            let mut i = 0;
            while i < entries.len()
                invariant
                    i <= entries.len(),
                    out@ == seq![CONTROL_TAG_FETCH_BATCH] + encode_fetch_entries(
                        entries@.take(i as int),
                    ),
                decreases entries.len() - i,
            {
                let entry = entries[i];
                let ghost prefix = out@;
                push_u64_le(&mut out, entry.0);
                push_key_le(&mut out, entry.1);
                proof {
                    let prior = entries@.take(i as int);
                    lemma_fetch_entries_push(prior, entry);
                    assert(prior.push(entry) =~= entries@.take(i + 1));
                    assert(out@ =~= prefix + encode_fetch_entry(entry));
                }
                i += 1;
            }
            assert(entries@.take(i as int) =~= entries@);
        },
        ControlPayload::FetchMiss { request_id } => {
            out.push(CONTROL_TAG_FETCH_MISS);
            push_u64_le(&mut out, request_id);
        },
        ControlPayload::RevokeNotice { grant_tag } => {
            out.push(CONTROL_TAG_REVOKE_NOTICE);
            push_u64_le(&mut out, grant_tag);
        },
        ControlPayload::RevokeAck { grant_tag } => {
            out.push(CONTROL_TAG_REVOKE_ACK);
            push_u64_le(&mut out, grant_tag);
        },
        ControlPayload::ReconnectBarrier { epoch } => {
            out.push(CONTROL_TAG_RECONNECT_BARRIER);
            push_u64_le(&mut out, epoch);
        },
        ControlPayload::PushRequest { request_id, key, version } => {
            out.push(CONTROL_TAG_PUSH_REQUEST);
            push_u64_le(&mut out, request_id);
            push_key_le(&mut out, key);
            push_u16_le(&mut out, version.origin_node);
            push_u64_le(&mut out, version.seq);
        },
        ControlPayload::PushReject { request_id } => {
            out.push(CONTROL_TAG_PUSH_REJECT);
            push_u64_le(&mut out, request_id);
        },
        ControlPayload::WriteRevokeNotice { grant_tag } => {
            out.push(CONTROL_TAG_WRITE_REVOKE_NOTICE);
            push_u64_le(&mut out, grant_tag);
        },
        ControlPayload::WriteRevokeAck { grant_tag } => {
            out.push(CONTROL_TAG_WRITE_REVOKE_ACK);
            push_u64_le(&mut out, grant_tag);
        },
    }
    proof {
        assert(out@ =~= encode_control_payload_spec(payload));
    }
    out
}

// A wire payload describes the vector elements. Allocation capacity is outside the codec.
pub open spec fn control_payload_equivalent(a: ControlPayload, b: ControlPayload) -> bool {
    match (a, b) {
        (
            ControlPayload::FetchBatch { entries: xs },
            ControlPayload::FetchBatch { entries: ys },
        ) => xs@ == ys@,
        _ => a == b,
    }
}

pub proof fn lemma_encode_control_payload_injective(a: ControlPayload, b: ControlPayload)
    requires
        encode_control_payload_spec(a) == encode_control_payload_spec(b),
    ensures
        control_payload_equivalent(a, b),
{
    lemma_auto_spec_u16_to_from_le_bytes();
    lemma_auto_spec_u64_to_from_le_bytes();
    assert(encode_control_payload_spec(a)[0] == encode_control_payload_spec(b)[0]);
    match (a, b) {
        (
            ControlPayload::FetchRequest { request_id: r1, key: k1 },
            ControlPayload::FetchRequest { request_id: r2, key: k2 },
        ) => {
            assert(encode_control_payload_spec(a).subrange(1, 9) =~= spec_u64_to_le_bytes(r1));
            assert(encode_control_payload_spec(b).subrange(1, 9) =~= spec_u64_to_le_bytes(r2));
            assert(encode_control_payload_spec(a).subrange(9, 41) =~= encode_key_spec(k1));
            assert(encode_control_payload_spec(b).subrange(9, 41) =~= encode_key_spec(k2));
            lemma_encode_key_injective(k1, k2);
        },
        (
            ControlPayload::FetchBatch { entries: xs },
            ControlPayload::FetchBatch { entries: ys },
        ) => {
            let wire = encode_control_payload_spec(a);
            assert(wire.drop_first() =~= encode_fetch_entries(xs@));
            assert(wire.drop_first() =~= encode_fetch_entries(ys@));
            assert(xs.len() == ys.len());
            assert forall|i: int| 0 <= i < xs.len() implies xs@[i] == ys@[i] by {
                lemma_fetch_entry_chunk(xs@, i);
                lemma_fetch_entry_chunk(ys@, i);
                let x = encode_fetch_entry(xs@[i]);
                let y = encode_fetch_entry(ys@[i]);
                assert(x.subrange(0, 8) =~= spec_u64_to_le_bytes(xs@[i].0));
                assert(y.subrange(0, 8) =~= spec_u64_to_le_bytes(ys@[i].0));
                assert(x.subrange(8, 40) =~= encode_key_spec(xs@[i].1));
                assert(y.subrange(8, 40) =~= encode_key_spec(ys@[i].1));
                lemma_encode_key_injective(xs@[i].1, ys@[i].1);
            }
            assert(xs@ =~= ys@);
        },
        (
            ControlPayload::FetchMiss { request_id: r1 },
            ControlPayload::FetchMiss { request_id: r2 },
        ) => {
            assert(encode_control_payload_spec(a).subrange(1, 9) =~= spec_u64_to_le_bytes(r1));
            assert(encode_control_payload_spec(b).subrange(1, 9) =~= spec_u64_to_le_bytes(r2));
        },
        (
            ControlPayload::RevokeNotice { grant_tag: t1 },
            ControlPayload::RevokeNotice { grant_tag: t2 },
        ) => {
            assert(encode_control_payload_spec(a).subrange(1, 9) =~= spec_u64_to_le_bytes(t1));
            assert(encode_control_payload_spec(b).subrange(1, 9) =~= spec_u64_to_le_bytes(t2));
        },
        (
            ControlPayload::RevokeAck { grant_tag: t1 },
            ControlPayload::RevokeAck { grant_tag: t2 },
        ) => {
            assert(encode_control_payload_spec(a).subrange(1, 9) =~= spec_u64_to_le_bytes(t1));
            assert(encode_control_payload_spec(b).subrange(1, 9) =~= spec_u64_to_le_bytes(t2));
        },
        (
            ControlPayload::ReconnectBarrier { epoch: e1 },
            ControlPayload::ReconnectBarrier { epoch: e2 },
        ) => {
            assert(encode_control_payload_spec(a).subrange(1, 9) =~= spec_u64_to_le_bytes(e1));
            assert(encode_control_payload_spec(b).subrange(1, 9) =~= spec_u64_to_le_bytes(e2));
        },
        (
            ControlPayload::PushRequest { request_id: r1, key: k1, version: v1 },
            ControlPayload::PushRequest { request_id: r2, key: k2, version: v2 },
        ) => {
            let wire = encode_control_payload_spec(a);
            assert(wire.subrange(1, 9) =~= spec_u64_to_le_bytes(r1));
            assert(wire.subrange(1, 9) =~= spec_u64_to_le_bytes(r2));
            assert(wire.subrange(9, 41) =~= encode_key_spec(k1));
            assert(wire.subrange(9, 41) =~= encode_key_spec(k2));
            lemma_encode_key_injective(k1, k2);
            assert(wire.subrange(41, 43) =~= spec_u16_to_le_bytes(v1.origin_node));
            assert(wire.subrange(41, 43) =~= spec_u16_to_le_bytes(v2.origin_node));
            assert(wire.subrange(43, 51) =~= spec_u64_to_le_bytes(v1.seq));
            assert(wire.subrange(43, 51) =~= spec_u64_to_le_bytes(v2.seq));
        },
        (
            ControlPayload::PushReject { request_id: id1 },
            ControlPayload::PushReject { request_id: id2 },
        )
        | (
            ControlPayload::WriteRevokeNotice { grant_tag: id1 },
            ControlPayload::WriteRevokeNotice { grant_tag: id2 },
        )
        | (
            ControlPayload::WriteRevokeAck { grant_tag: id1 },
            ControlPayload::WriteRevokeAck { grant_tag: id2 },
        ) => {
            assert(encode_control_payload_spec(a).subrange(1, 9) =~= spec_u64_to_le_bytes(id1));
            assert(encode_control_payload_spec(b).subrange(1, 9) =~= spec_u64_to_le_bytes(id2));
        },
        _ => {
            assert(encode_control_payload_spec(a)[0] == match a {
                ControlPayload::FetchRequest { .. } => CONTROL_TAG_FETCH_REQUEST,
                ControlPayload::FetchBatch { .. } => CONTROL_TAG_FETCH_BATCH,
                ControlPayload::FetchMiss { .. } => CONTROL_TAG_FETCH_MISS,
                ControlPayload::RevokeNotice { .. } => CONTROL_TAG_REVOKE_NOTICE,
                ControlPayload::RevokeAck { .. } => CONTROL_TAG_REVOKE_ACK,
                ControlPayload::ReconnectBarrier { .. } => CONTROL_TAG_RECONNECT_BARRIER,
                ControlPayload::PushRequest { .. } => CONTROL_TAG_PUSH_REQUEST,
                ControlPayload::PushReject { .. } => CONTROL_TAG_PUSH_REJECT,
                ControlPayload::WriteRevokeNotice { .. } => CONTROL_TAG_WRITE_REVOKE_NOTICE,
                ControlPayload::WriteRevokeAck { .. } => CONTROL_TAG_WRITE_REVOKE_ACK,
            });
            assert(encode_control_payload_spec(b)[0] == match b {
                ControlPayload::FetchRequest { .. } => CONTROL_TAG_FETCH_REQUEST,
                ControlPayload::FetchBatch { .. } => CONTROL_TAG_FETCH_BATCH,
                ControlPayload::FetchMiss { .. } => CONTROL_TAG_FETCH_MISS,
                ControlPayload::RevokeNotice { .. } => CONTROL_TAG_REVOKE_NOTICE,
                ControlPayload::RevokeAck { .. } => CONTROL_TAG_REVOKE_ACK,
                ControlPayload::ReconnectBarrier { .. } => CONTROL_TAG_RECONNECT_BARRIER,
                ControlPayload::PushRequest { .. } => CONTROL_TAG_PUSH_REQUEST,
                ControlPayload::PushReject { .. } => CONTROL_TAG_PUSH_REJECT,
                ControlPayload::WriteRevokeNotice { .. } => CONTROL_TAG_WRITE_REVOKE_NOTICE,
                ControlPayload::WriteRevokeAck { .. } => CONTROL_TAG_WRITE_REVOKE_ACK,
            });
        },
    }
}

fn decode_fetch_entries(bytes: &[u8], count: usize) -> (entries: Vec<(u64, ObjectKey)>)
    requires
        bytes@.len() == 1 + FETCH_ENTRY_LEN * count,
        count <= MAX_FETCH_BATCH,
    ensures
        entries.len() == count,
        bytes@.drop_first() == encode_fetch_entries(entries@),
{
    let mut entries = Vec::with_capacity(count);
    while entries.len() < count
        invariant
            entries.len() <= count <= MAX_FETCH_BATCH,
            bytes@.len() == 1 + FETCH_ENTRY_LEN * count,
            bytes@.subrange(1, 1 + 40 * entries.len()) == encode_fetch_entries(entries@),
        decreases count - entries.len(),
    {
        let off = 1 + FETCH_ENTRY_LEN * entries.len();
        let entry = (read_u64_le(bytes, off), read_key_le(bytes, off + 8));
        let ghost prev = entries@;
        entries.push(entry);
        proof {
            lemma_fetch_entries_push(prev, entry);
            assert(encode_fetch_entry(entry) =~= bytes@.subrange(off as int, off + 40));
            assert(bytes@.subrange(1, off + 40) =~= encode_fetch_entries(entries@));
        }
    }
    assert(bytes@.drop_first() =~= bytes@.subrange(1, bytes@.len() as int));
    entries
}

spec fn control_header_valid(bytes: Seq<u8>) -> bool {
    let body_len = bytes.len() - 1;
    let entry_len = FETCH_ENTRY_LEN as int;
    let count = body_len / entry_len;
    &&& bytes.len() > 0
    &&& match bytes[0] {
        CONTROL_TAG_FETCH_BATCH => 0 < count <= MAX_FETCH_BATCH && body_len % entry_len == 0,
        CONTROL_TAG_FETCH_REQUEST => bytes.len() == FETCH_REQUEST_LEN,
        CONTROL_TAG_FETCH_MISS | CONTROL_TAG_REVOKE_NOTICE | CONTROL_TAG_REVOKE_ACK => bytes.len()
            == 9,
        CONTROL_TAG_RECONNECT_BARRIER => bytes.len() == RECONNECT_BARRIER_LEN,
        CONTROL_TAG_PUSH_REQUEST => bytes.len() == PUSH_REQUEST_LEN,
        CONTROL_TAG_PUSH_REJECT
        | CONTROL_TAG_WRITE_REVOKE_NOTICE
        | CONTROL_TAG_WRITE_REVOKE_ACK => bytes.len() == 9,
        _ => false,
    }
}

proof fn lemma_decode_control_payload_complete(bytes: Seq<u8>, result: Option<ControlPayload>)
    requires
        result.is_some() == control_header_valid(bytes),
        result matches Some(q) ==> bytes == encode_control_payload_spec(q),
    ensures
        forall|p: ControlPayload|
            control_payload_valid(p) && bytes == #[trigger] encode_control_payload_spec(p) ==> (
            result matches Some(q) && control_payload_equivalent(p, q)),
{
    hide(encode_fetch_entries);
    lemma_auto_spec_u16_to_from_le_bytes();
    lemma_auto_spec_u64_to_from_le_bytes();
    assert forall|p: ControlPayload|
        control_payload_valid(p) && bytes == #[trigger] encode_control_payload_spec(
            p,
        ) implies result matches Some(q) && control_payload_equivalent(p, q) by {
        if let Some(q) = result {
            lemma_encode_control_payload_injective(p, q);
        } else {
            assert(control_header_valid(encode_control_payload_spec(p))) by {
                if let ControlPayload::FetchBatch { entries } = p {
                    assert(encode_fetch_entries(entries@).len() == FETCH_ENTRY_LEN * entries.len())
                        by {
                        reveal(encode_fetch_entries);
                    }
                }
            }
        }
    }
}

pub fn decode_control_payload(bytes: &[u8]) -> (r: Option<ControlPayload>)
    ensures
        r matches Some(p) ==> bytes@ == encode_control_payload_spec(p) && control_payload_valid(p),
        forall|p: ControlPayload|
            control_payload_valid(p) && bytes@ == #[trigger] encode_control_payload_spec(p) ==> (
            r matches Some(q) && control_payload_equivalent(p, q)),
{
    hide(encode_control_payload_spec);
    hide(encode_fetch_entries);
    proof {
        lemma_auto_spec_u16_to_from_le_bytes();
        lemma_auto_spec_u64_to_from_le_bytes();
    }
    if bytes.len() == 0 {
        proof {
            lemma_decode_control_payload_complete(bytes@, None);
        }
        return None;
    }
    let tag = bytes[0];
    let body_len = bytes.len() - 1;
    let count = body_len / FETCH_ENTRY_LEN;
    let res = if tag == CONTROL_TAG_FETCH_BATCH && 0 < count && count <= MAX_FETCH_BATCH && body_len
        % FETCH_ENTRY_LEN == 0 {
        Some(ControlPayload::FetchBatch { entries: decode_fetch_entries(bytes, count) })
    } else if tag == CONTROL_TAG_FETCH_REQUEST && bytes.len() == FETCH_REQUEST_LEN {
        let request_id = read_u64_le(bytes, 1);
        let key = read_key_le(bytes, 9);
        Some(ControlPayload::FetchRequest { request_id, key })
    } else if tag == CONTROL_TAG_FETCH_MISS && bytes.len() == 9 {
        let request_id = read_u64_le(bytes, 1);
        Some(ControlPayload::FetchMiss { request_id })
    } else if tag == CONTROL_TAG_REVOKE_NOTICE && bytes.len() == 9 {
        let grant_tag = read_u64_le(bytes, 1);
        Some(ControlPayload::RevokeNotice { grant_tag })
    } else if tag == CONTROL_TAG_REVOKE_ACK && bytes.len() == 9 {
        let grant_tag = read_u64_le(bytes, 1);
        Some(ControlPayload::RevokeAck { grant_tag })
    } else if tag == CONTROL_TAG_RECONNECT_BARRIER && bytes.len() == RECONNECT_BARRIER_LEN {
        let epoch = read_u64_le(bytes, 1);
        Some(ControlPayload::ReconnectBarrier { epoch })
    } else if tag == CONTROL_TAG_PUSH_REQUEST && bytes.len() == PUSH_REQUEST_LEN {
        let request_id = read_u64_le(bytes, 1);
        let key = read_key_le(bytes, 9);
        let origin_node = read_u16_le(bytes, 41);
        let seq = read_u64_le(bytes, 43);
        Some(
            ControlPayload::PushRequest {
                request_id,
                key,
                version: VersionId { origin_node, seq },
            },
        )
    } else if tag == CONTROL_TAG_PUSH_REJECT && bytes.len() == 9 {
        let request_id = read_u64_le(bytes, 1);
        Some(ControlPayload::PushReject { request_id })
    } else if tag == CONTROL_TAG_WRITE_REVOKE_NOTICE && bytes.len() == 9 {
        let grant_tag = read_u64_le(bytes, 1);
        Some(ControlPayload::WriteRevokeNotice { grant_tag })
    } else if tag == CONTROL_TAG_WRITE_REVOKE_ACK && bytes.len() == 9 {
        let grant_tag = read_u64_le(bytes, 1);
        Some(ControlPayload::WriteRevokeAck { grant_tag })
    } else {
        None
    };
    proof {
        assert(res.is_some() == control_header_valid(bytes@));
        assert(res matches Some(p) ==> bytes@ == encode_control_payload_spec(p)
            && control_payload_valid(p)) by {
            reveal(encode_control_payload_spec);
            if let Some(ref p) = res {
                assert(bytes@ =~= encode_control_payload_spec(*p));
            }
        }
        lemma_decode_control_payload_complete(bytes@, res);
    }
    res
}

pub fn encode_read_grant_meta(meta: ReadGrantMeta) -> (out: Vec<u8>)
    ensures
        out@ == encode_read_grant_meta_spec(meta),
        out@.len() == READ_GRANT_META_LEN,
{
    let mut out: Vec<u8> = Vec::with_capacity(READ_GRANT_META_LEN);
    push_u64_le(&mut out, meta.request_id);
    push_key_le(&mut out, meta.key);
    push_u16_le(&mut out, meta.version.origin_node);
    push_u64_le(&mut out, meta.version.seq);
    push_u64_le(&mut out, meta.frame_size);
    proof {
        lemma_auto_spec_u16_to_from_le_bytes();
        lemma_auto_spec_u64_to_from_le_bytes();
        assert(out@ =~= encode_read_grant_meta_spec(meta));
    }
    out
}

pub proof fn lemma_encode_read_grant_meta_injective(a: ReadGrantMeta, b: ReadGrantMeta)
    requires
        encode_read_grant_meta_spec(a) == encode_read_grant_meta_spec(b),
    ensures
        a == b,
{
    lemma_auto_spec_u16_to_from_le_bytes();
    lemma_auto_spec_u64_to_from_le_bytes();
    assert(encode_read_grant_meta_spec(a).subrange(0, 8) =~= spec_u64_to_le_bytes(a.request_id));
    assert(encode_read_grant_meta_spec(b).subrange(0, 8) =~= spec_u64_to_le_bytes(b.request_id));
    assert(encode_read_grant_meta_spec(a).subrange(8, 40) =~= encode_key_spec(a.key));
    assert(encode_read_grant_meta_spec(b).subrange(8, 40) =~= encode_key_spec(b.key));
    lemma_encode_key_injective(a.key, b.key);
    assert(encode_read_grant_meta_spec(a).subrange(40, 42) =~= spec_u16_to_le_bytes(
        a.version.origin_node,
    ));
    assert(encode_read_grant_meta_spec(b).subrange(40, 42) =~= spec_u16_to_le_bytes(
        b.version.origin_node,
    ));
    assert(encode_read_grant_meta_spec(a).subrange(42, 50) =~= spec_u64_to_le_bytes(a.version.seq));
    assert(encode_read_grant_meta_spec(b).subrange(42, 50) =~= spec_u64_to_le_bytes(b.version.seq));
    assert(encode_read_grant_meta_spec(a).subrange(50, 58) =~= spec_u64_to_le_bytes(a.frame_size));
    assert(encode_read_grant_meta_spec(b).subrange(50, 58) =~= spec_u64_to_le_bytes(b.frame_size));
}

pub fn decode_read_grant_meta(bytes: &[u8]) -> (r: Option<ReadGrantMeta>)
    ensures
        r matches Some(m) ==> bytes@ == encode_read_grant_meta_spec(m),
        forall|m: ReadGrantMeta|
            bytes@ == #[trigger] encode_read_grant_meta_spec(m) ==> r == Some(m),
{
    proof {
        lemma_auto_spec_u16_to_from_le_bytes();
        lemma_auto_spec_u64_to_from_le_bytes();
    }
    if bytes.len() != READ_GRANT_META_LEN {
        proof {
            assert forall|m: ReadGrantMeta|
                bytes@ == #[trigger] encode_read_grant_meta_spec(m) implies false by {
                assert(encode_read_grant_meta_spec(m).len() == READ_GRANT_META_LEN);
            }
        }
        return None;
    }
    let request_id = read_u64_le(bytes, 0);
    let key = read_key_le(bytes, 8);
    let origin_node = read_u16_le(bytes, 40);
    let seq = read_u64_le(bytes, 42);
    let frame_size = read_u64_le(bytes, 50);
    let m = ReadGrantMeta { request_id, key, version: VersionId { origin_node, seq }, frame_size };
    proof {
        assert(bytes@ =~= encode_read_grant_meta_spec(m));
        assert forall|other: ReadGrantMeta|
            bytes@ == #[trigger] encode_read_grant_meta_spec(other) implies Some(m) == Some(
            other,
        ) by {
            lemma_encode_read_grant_meta_injective(m, other);
        }
    }
    Some(m)
}

pub fn encode_read_release_meta(meta: ReadReleaseMeta) -> (out: Vec<u8>)
    ensures
        out@ == encode_read_release_meta_spec(meta),
        out@.len() == READ_RELEASE_META_LEN,
{
    let mut out: Vec<u8> = Vec::with_capacity(READ_RELEASE_META_LEN);
    push_u64_le(&mut out, meta.request_id);
    proof {
        lemma_auto_spec_u64_to_from_le_bytes();
        assert(out@ =~= encode_read_release_meta_spec(meta));
    }
    out
}

pub proof fn lemma_encode_read_release_meta_injective(a: ReadReleaseMeta, b: ReadReleaseMeta)
    requires
        encode_read_release_meta_spec(a) == encode_read_release_meta_spec(b),
    ensures
        a == b,
{
    lemma_auto_spec_u64_to_from_le_bytes();
}

pub fn decode_read_release_meta(bytes: &[u8]) -> (r: Option<ReadReleaseMeta>)
    ensures
        r matches Some(m) ==> bytes@ == encode_read_release_meta_spec(m),
        forall|m: ReadReleaseMeta|
            bytes@ == #[trigger] encode_read_release_meta_spec(m) ==> r == Some(m),
{
    proof {
        lemma_auto_spec_u64_to_from_le_bytes();
    }
    if bytes.len() != READ_RELEASE_META_LEN {
        proof {
            assert forall|m: ReadReleaseMeta|
                bytes@ == #[trigger] encode_read_release_meta_spec(m) implies false by {
                assert(encode_read_release_meta_spec(m).len() == READ_RELEASE_META_LEN);
            }
        }
        return None;
    }
    let request_id = read_u64_le(bytes, 0);
    let m = ReadReleaseMeta { request_id };
    proof {
        assert(bytes@ =~= encode_read_release_meta_spec(m));
        assert forall|other: ReadReleaseMeta|
            bytes@ == #[trigger] encode_read_release_meta_spec(other) implies Some(m) == Some(
            other,
        ) by {
            lemma_encode_read_release_meta_injective(m, other);
        }
    }
    Some(m)
}

pub fn encode_write_grant_meta(meta: WriteGrantMeta) -> (out: Vec<u8>)
    ensures
        out@ == encode_write_grant_meta_spec(meta),
        out@.len() == WRITE_GRANT_META_LEN,
{
    encode_read_grant_meta(
        ReadGrantMeta {
            request_id: meta.request_id,
            key: meta.key,
            version: meta.version,
            frame_size: meta.frame_size,
        },
    )
}

pub fn decode_write_grant_meta(bytes: &[u8]) -> (r: Option<WriteGrantMeta>)
    ensures
        r matches Some(m) ==> bytes@ == encode_write_grant_meta_spec(m),
        forall|m: WriteGrantMeta|
            bytes@ == #[trigger] encode_write_grant_meta_spec(m) ==> r == Some(m),
{
    let read = decode_read_grant_meta(bytes);
    let result = match read {
        Some(ReadGrantMeta { request_id, key, version, frame_size }) => Some(
            WriteGrantMeta { request_id, key, version, frame_size },
        ),
        None => None,
    };
    proof {
        assert forall|m: WriteGrantMeta|
            bytes@ == #[trigger] encode_write_grant_meta_spec(m) implies result == Some(m) by {
            let fields = ReadGrantMeta {
                request_id: m.request_id,
                key: m.key,
                version: m.version,
                frame_size: m.frame_size,
            };
            assert(bytes@ == encode_read_grant_meta_spec(fields));
            assert(read == Some(fields));
        }
    }
    result
}

pub fn encode_write_release_meta(meta: WriteReleaseMeta) -> (out: Vec<u8>)
    ensures
        out@ == encode_write_release_meta_spec(meta),
        out@.len() == WRITE_RELEASE_META_LEN,
{
    let mut out = Vec::with_capacity(WRITE_RELEASE_META_LEN);
    push_u64_le(&mut out, meta.request_id);
    out.push(
        if meta.committed {
            1
        } else {
            0
        },
    );
    proof {
        lemma_auto_spec_u64_to_from_le_bytes();
        assert(out@ =~= encode_write_release_meta_spec(meta));
    }
    out
}

pub fn decode_write_release_meta(bytes: &[u8]) -> (r: Option<WriteReleaseMeta>)
    ensures
        r matches Some(m) ==> bytes@ == encode_write_release_meta_spec(m),
        forall|m: WriteReleaseMeta|
            bytes@ == #[trigger] encode_write_release_meta_spec(m) ==> r == Some(m),
{
    let result = if bytes.len() == WRITE_RELEASE_META_LEN && bytes[READ_RELEASE_META_LEN] <= 1 {
        let request_id = read_u64_le(bytes, 0);
        let committed = bytes[READ_RELEASE_META_LEN] == 1;
        Some(WriteReleaseMeta { request_id, committed })
    } else {
        None
    };
    proof {
        lemma_auto_spec_u64_to_from_le_bytes();
        if let Some(m) = result {
            assert(bytes@ =~= encode_write_release_meta_spec(m));
        }
        assert forall|m: WriteReleaseMeta|
            bytes@ == #[trigger] encode_write_release_meta_spec(m) implies result == Some(m) by {
            let wire = encode_write_release_meta_spec(m);
            assert(wire.len() == WRITE_RELEASE_META_LEN);
            assert(wire[READ_RELEASE_META_LEN as int] == if m.committed {
                1u8
            } else {
                0u8
            });
            assert(wire.subrange(0, READ_RELEASE_META_LEN as int) =~= spec_u64_to_le_bytes(
                m.request_id,
            ));
            assert(result.is_some());
        }
    }
    result
}

/// Committed releases include the version bound to their certificate. Abort
/// releases carry only the request id and the return of write authority.
pub open spec fn write_release_payload(meta: WriteReleaseMeta, version: Option<VersionId>) -> Seq<
    u8,
> {
    encode_write_release_meta_spec(meta) + match version {
        Some(v) => spec_u64_to_le_bytes(v.packed()),
        None => Seq::empty(),
    }
}

pub fn encode_write_release_payload(meta: WriteReleaseMeta, version: Option<VersionId>) -> (bytes:
    Vec<u8>)
    requires
        meta.committed == version.is_some(),
        version matches Some(v) ==> v.well_formed(),
    ensures
        bytes@ == write_release_payload(meta, version),
{
    let mut bytes = encode_write_release_meta(meta);
    if let Some(v) = version {
        push_u64_le(&mut bytes, v.pack());
    }
    proof {
        assert(bytes@ =~= write_release_payload(meta, version));
    }
    bytes
}

pub fn decode_write_release_payload(bytes: &[u8]) -> (out: Option<
    (WriteReleaseMeta, Option<VersionId>),
>)
    ensures
        out matches Some((meta, version)) ==> meta.committed == version.is_some() && bytes@
            == write_release_payload(meta, version),
        forall|m: WriteReleaseMeta, v: Option<VersionId>|
            m.committed == v.is_some() && (v matches Some(ver) ==> ver.well_formed()) && bytes@
                == #[trigger] write_release_payload(m, v) ==> out == Some((m, v)),
{
    let out = if bytes.len() == WRITE_RELEASE_META_LEN + 8 && bytes[READ_RELEASE_META_LEN] == 1 {
        Some(
            (
                WriteReleaseMeta { request_id: read_u64_le(bytes, 0), committed: true },
                Some(VersionId::unpack(read_u64_le(bytes, WRITE_RELEASE_META_LEN))),
            ),
        )
    } else if let Some(meta) = decode_write_release_meta(bytes) {
        if meta.committed {
            None
        } else {
            Some((meta, None))
        }
    } else {
        None
    };
    proof {
        lemma_auto_spec_u64_to_from_le_bytes();
        if let Some((m, v)) = out {
            if let Some(ver) = v {
                let packed = vstd::bytes::spec_u64_from_le_bytes(
                    bytes@.subrange(WRITE_RELEASE_META_LEN as int, bytes@.len() as int),
                );
                crate::spec::lemma_version_pack_unpack(ver, packed);
                assert(bytes@ =~= write_release_payload(m, v));
            } else {
                assert(bytes@ =~= write_release_payload(m, v));
            }
        }
        assert forall|m: WriteReleaseMeta, v: Option<VersionId>|
            m.committed == v.is_some() && (v matches Some(ver) ==> ver.well_formed()) && bytes@
                == #[trigger] write_release_payload(m, v) implies out == Some((m, v)) by {
            if let Some(ver) = v {
                crate::spec::lemma_version_pack_unpack(ver, ver.packed());
                assert(bytes@.subrange(0, 8) =~= spec_u64_to_le_bytes(m.request_id));
                assert(bytes@.subrange(WRITE_RELEASE_META_LEN as int, bytes@.len() as int)
                    =~= spec_u64_to_le_bytes(ver.packed()));
            } else {
                assert(bytes@ =~= encode_write_release_meta_spec(m));
            }
        }
    }
    out
}

/// Donor-side bridge: a locally valid `ValueCertificate` on `ledger` yields
/// `statement_replica_valid` for `(ledger.submitted, ledger.succeeded, ledger.revoked, ledger.citations(node))`.
pub proof fn lemma_replica_valid_to_statement(
    ledger: KnowledgeLedger,
    node: NodeId,
    cert: ValueCertificate,
)
    requires
        ledger.valid(ledger.submitted.instance_id(), node),
        replica_valid(ledger, node, cert),
        cert.slot.well_formed(),
        cert.bytes.len() == cert.slot.sub_len,
        ledger.citations(node).contains(cert.writer),
    ensures
        statement_replica_valid(
            ledger.submitted,
            ledger.succeeded,
            ledger.revoked,
            ledger.citations(node),
            cert,
        ),
{
    assert(ledger.citations(node).subset_of(ledger.submitted.dom()));
    assert forall|h, run|
        foundation::history::reachable(h) && foundation::value::valid_run(h, run)
            && statement_consistent_with_history(
            ledger.submitted,
            ledger.succeeded,
            ledger.revoked,
            ledger.citations(node),
            h,
            run,
        ) implies #[trigger] certificate_valid_in(cert, h, run) by {
        assert forall|e: TransferEvent| #[trigger]
            crate::provenance::event_succeeded(
                ledger,
                node,
                e,
            ) implies ledger.submitted.dom().contains(e) && (run.succeeded)(e) && (run.end)(
            e,
        ).is_some() by {
            if e.source.succeeds_on_observe() {
                assert(ledger.citations(node).contains(e));
            } else {
                assert(ledger.succeeded.contains(e));
            }
        }
        assert(ledger_consistent_with_history(ledger, node, h, run));
    }
}

/// Extensionality: `statement_replica_valid` depends only on `submitted.map()`.
pub proof fn lemma_statement_replica_valid_ext(
    sub1: SubmittedMap,
    sub2: SubmittedMap,
    succeeded: SucceededMap,
    revoked: RevokedMap,
    facts: ISet<TransferEvent>,
    cert: ValueCertificate,
)
    requires
        statement_replica_valid(sub1, succeeded, revoked, facts, cert),
        sub2.map() == sub1.map(),
    ensures
        statement_replica_valid(sub2, succeeded, revoked, facts, cert),
{
    assert forall|h, run|
        foundation::history::reachable(h) && foundation::value::valid_run(h, run)
            && statement_consistent_with_history(
            sub2,
            succeeded,
            revoked,
            facts,
            h,
            run,
        ) implies #[trigger] certificate_valid_in(cert, h, run) by {
        assert(statement_consistent_with_history(sub1, succeeded, revoked, facts, h, run));
    }
}

/// Extensionality: `statement_replica_valid` depends only on `revoked.map()`.
pub proof fn lemma_statement_replica_valid_revoked_ext(
    submitted: SubmittedMap,
    succeeded: SucceededMap,
    rev1: RevokedMap,
    rev2: RevokedMap,
    facts: ISet<TransferEvent>,
    cert: ValueCertificate,
)
    requires
        statement_replica_valid(submitted, succeeded, rev1, facts, cert),
        rev2.map() == rev1.map(),
    ensures
        statement_replica_valid(submitted, succeeded, rev2, facts, cert),
{
    assert forall|h, run|
        foundation::history::reachable(h) && foundation::value::valid_run(h, run)
            && statement_consistent_with_history(
            submitted,
            succeeded,
            rev2,
            facts,
            h,
            run,
        ) implies #[trigger] certificate_valid_in(cert, h, run) by {
        assert(statement_consistent_with_history(submitted, succeeded, rev1, facts, h, run));
    }
}

/// Certificate and completion evidence for a committed write release.
pub tracked struct WriteCommit {
    pub ghost version: VersionId,
    pub ghost cert: ValueCertificate,
    pub ghost flush: TransferEvent,
    pub tracked revoked: RevokedMap,
    pub tracked version_binding: VersionBinding,
}

impl WriteCommit {
    pub open spec fn valid(
        &self,
        id: InstanceId,
        sender: NodeId,
        slot: SlotRef,
        frontier: Frontier<TransferDomain>,
        statement: Statement,
    ) -> bool {
        &&& self.cert.slot == slot
        &&& slot.is_full()
        &&& self.revoked.instance_id() == id
        &&& self.version_binding.instance_id() == cluster_version_instance_id()
        &&& self.version_binding.key() == (self.version.origin_node as NodeId, self.version.seq)
        &&& self.version_binding.value() == self.cert.bytes
        &&& frontier.last_writer == Some(self.cert.writer)
        &&& frontier.readers.contains(self.flush)
        &&& self.flush.source == self.cert.writer.source
        &&& self.flush.source.is_rdma_qp()
        &&& self.flush.observer == sender
        &&& statement.succeeded.contains(self.cert.writer)
        &&& statement.succeeded.contains(self.flush)
        &&& statement.submitted.dom().contains(self.flush)
        &&& statement.submitted.map()[self.flush].preds.contains(self.cert.writer)
        &&& statement.submitted.map()[self.flush].access.reads.contains(slot.loc)
        &&& statement_replica_valid(
            statement.submitted,
            statement.succeeded,
            self.revoked,
            statement.facts,
            self.cert,
        )
    }
}

/// Constructive Milestone 3 `ChannelAttachment` carried alongside wire frames.
#[allow(inconsistent_fields)]
pub tracked enum VeriCacheAttachment {
    ReadGrant {
        ghost meta: ReadGrantMeta,
        ghost cert: ValueCertificate,
        tracked revoked: RevokedMap,
        tracked version_binding: Option<VersionBinding>,
    },
    ReadRelease { ghost meta: ReadReleaseMeta },
    WriteGrant { ghost meta: WriteGrantMeta },
    WriteRelease { ghost meta: WriteReleaseMeta, tracked commit: Option<WriteCommit> },
    Control { ghost payload: ControlPayload },
}

impl ChannelAttachment for VeriCacheAttachment {
    open spec fn protocol_magic() -> u32 {
        PROTOCOL_MAGIC
    }

    fn magic_exec() -> (m: u32) {
        PROTOCOL_MAGIC
    }

    open spec fn valid(
        &self,
        id: InstanceId,
        sender: NodeId,
        op: u8,
        _tag: GrantTag,
        user: Seq<u8>,
        kind: Option<GrantKind>,
        cap: Option<RemoteCapability>,
        frontier: Option<Frontier<TransferDomain>>,
        statement: Statement,
    ) -> bool {
        match self {
            VeriCacheAttachment::ReadGrant { meta, cert, revoked, version_binding } => {
                &&& op == 1
                &&& user == encode_read_grant_meta_spec(*meta)
                &&& revoked.instance_id() == id
                &&& kind matches Some(GrantKind::ReadShare { slot, .. }) && cert.slot == slot
                    && slot.is_full() && slot.loc.node == sender
                &&& cap matches Some(c) && c.slot_ref() == cert.slot
                &&& frontier matches Some(fr) && fr.last_writer == Some(cert.writer)
                &&& cert.bytes.len() == meta.frame_size
                &&& crate::provenance::complete_receipts_map(statement.submitted)
                &&& statement_replica_valid(
                    statement.submitted,
                    statement.succeeded,
                    *revoked,
                    statement.facts,
                    *cert,
                )
                &&& (version_binding matches Some(b) && b.instance_id()
                    == cluster_version_instance_id() && b.key() == (
                    meta.version.origin_node as NodeId,
                    meta.version.seq,
                ) && b.value() == cert.bytes)
            },
            VeriCacheAttachment::ReadRelease { meta } => {
                &&& op == 2
                &&& user == encode_read_release_meta_spec(*meta)
                &&& crate::provenance::complete_receipts_map(statement.submitted)
            },
            VeriCacheAttachment::WriteGrant { meta } => {
                &&& op == 3
                &&& user == encode_write_grant_meta_spec(*meta)
                &&& kind matches Some(GrantKind::OwnedSlot { slot }) && slot.is_full()
                    && slot.sub_len == meta.frame_size
                &&& crate::provenance::complete_receipts_map(statement.submitted)
            },
            VeriCacheAttachment::WriteRelease { meta, commit } => {
                &&& op == 4
                &&& user == write_release_payload(
                    *meta,
                    match commit {
                        Some(evidence) => Some(evidence.version),
                        None => None,
                    },
                )
                &&& crate::provenance::complete_receipts_map(statement.submitted)
                &&& meta.committed == commit.is_some()
                &&& commit matches Some(evidence) ==> evidence.version.well_formed()
                &&& commit matches Some(evidence) ==> kind matches Some(
                    GrantKind::OwnedSlot { slot },
                ) && frontier matches Some(front) && evidence.valid(
                    id,
                    sender,
                    slot,
                    front,
                    statement,
                )
            },
            VeriCacheAttachment::Control { payload } => {
                &&& op == 5
                &&& user == encode_control_payload_spec(*payload)
            },
        }
    }
}

} // verus!
