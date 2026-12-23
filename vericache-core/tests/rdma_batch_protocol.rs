use vericache_core::backends::rdma::protocol::{
    decode_control_payload, decode_write_grant_meta, decode_write_release_meta,
    encode_control_payload, encode_write_grant_meta, encode_write_release_meta, ControlPayload,
    WriteGrantMeta, WriteReleaseMeta, CONTROL_TAG_FETCH_BATCH, MAX_FETCH_BATCH,
};
use vericache_core::spec::{ObjectKey, VersionId};

#[test]
fn fetch_batch_wire_order_and_little_endian_fields() {
    let entries = vec![
        (0x0123_4567_89ab_cdef, ObjectKey([u64::MAX, 0, 17, 42])),
        (u64::MAX, ObjectKey([9, 10, 11, 12])),
    ];
    let mut wire = vec![CONTROL_TAG_FETCH_BATCH];
    for (id, key) in &entries {
        wire.extend(id.to_le_bytes());
        for word in key.0 {
            wire.extend(word.to_le_bytes());
        }
    }
    assert_eq!(
        wire,
        encode_control_payload(ControlPayload::FetchBatch {
            entries: entries.clone()
        })
    );
    assert_eq!(
        decode_control_payload(&wire),
        Some(ControlPayload::FetchBatch { entries })
    );
    assert_eq!(decode_control_payload(&wire[..wire.len() - 1]), None);
    assert_eq!(decode_control_payload(&wire[..1]), None);
    assert_eq!(decode_control_payload(&[0xff]), None);
}

#[test]
fn fetch_batch_bound_preserves_legacy_fetch_wire_format() {
    let key = ObjectKey([1, 2, 3, 4]);
    let max = vec![(7, key); MAX_FETCH_BATCH];
    let at_bound = encode_control_payload(ControlPayload::FetchBatch {
        entries: max.clone(),
    });
    assert_eq!(
        decode_control_payload(&at_bound),
        Some(ControlPayload::FetchBatch { entries: max })
    );
    let too_many = encode_control_payload(ControlPayload::FetchBatch {
        entries: vec![(7, key); MAX_FETCH_BATCH + 1],
    });
    assert_eq!(decode_control_payload(&too_many), None);

    let single = encode_control_payload(ControlPayload::FetchRequest { request_id: 7, key });
    assert_eq!(single.len(), 41);
    assert_eq!(single[0], 1);
    assert_eq!(
        decode_control_payload(&single),
        Some(ControlPayload::FetchRequest { request_id: 7, key })
    );
}

#[test]
fn push_control_payloads_use_distinct_tags_and_exact_lengths() {
    let request_id: u64 = 0x1122_3344_5566_7788;
    let key = ObjectKey([u64::MAX, 0, 17, 42]);
    let version = VersionId {
        origin_node: 0x1234,
        seq: 0x0123_4567_89ab_cdef,
    };
    let cases = [
        (
            7,
            ControlPayload::PushRequest {
                request_id,
                key,
                version,
            },
        ),
        (8, ControlPayload::PushReject { request_id }),
        (
            9,
            ControlPayload::WriteRevokeNotice {
                grant_tag: request_id,
            },
        ),
        (
            10,
            ControlPayload::WriteRevokeAck {
                grant_tag: request_id,
            },
        ),
    ];
    for (tag, control) in cases {
        let mut wire = vec![tag];
        wire.extend(request_id.to_le_bytes());
        if tag == 7 {
            for word in key.0 {
                wire.extend(word.to_le_bytes());
            }
            wire.extend(version.origin_node.to_le_bytes());
            wire.extend(version.seq.to_le_bytes());
        }
        assert_eq!(encode_control_payload(control.clone()), wire);
        assert_eq!(decode_control_payload(&wire), Some(control));
        for len in 0..wire.len() {
            assert_eq!(decode_control_payload(&wire[..len]), None);
        }
        wire.push(0);
        assert_eq!(decode_control_payload(&wire), None);
    }
}

#[test]
fn write_grant_metadata_preserves_key_version_and_frame_size() {
    let meta = WriteGrantMeta {
        request_id: u64::MAX,
        key: ObjectKey([1, 2, 3, 4]),
        version: VersionId {
            origin_node: u16::MAX,
            seq: 0x0123_4567_89ab_cdef,
        },
        frame_size: 0x0000_0001_0000_0000,
    };
    let mut wire = Vec::new();
    wire.extend(meta.request_id.to_le_bytes());
    for word in meta.key.0 {
        wire.extend(word.to_le_bytes());
    }
    wire.extend(meta.version.origin_node.to_le_bytes());
    wire.extend(meta.version.seq.to_le_bytes());
    wire.extend(meta.frame_size.to_le_bytes());
    assert_eq!(wire.len(), 58);
    assert_eq!(encode_write_grant_meta(meta), wire);
    assert_eq!(decode_write_grant_meta(&wire), Some(meta));
    for len in 0..wire.len() {
        assert_eq!(decode_write_grant_meta(&wire[..len]), None);
    }
    wire.push(0);
    assert_eq!(decode_write_grant_meta(&wire), None);
}

#[test]
fn write_release_metadata_accepts_only_canonical_commit_flags() {
    let request_id: u64 = 0x0123_4567_89ab_cdef;
    for (committed, flag) in [(false, 0), (true, 1)] {
        let meta = WriteReleaseMeta {
            request_id,
            committed,
        };
        let mut wire = request_id.to_le_bytes().to_vec();
        wire.push(flag);
        assert_eq!(encode_write_release_meta(meta), wire);
        assert_eq!(decode_write_release_meta(&wire), Some(meta));
        for len in 0..wire.len() {
            assert_eq!(decode_write_release_meta(&wire[..len]), None);
        }
        wire.push(0);
        assert_eq!(decode_write_release_meta(&wire), None);
        wire.pop();
        for invalid_flag in 2..=u8::MAX {
            wire[8] = invalid_flag;
            assert_eq!(decode_write_release_meta(&wire), None);
        }
    }
}

#[test]
fn committed_write_release_payload_carries_the_certified_version() {
    use vericache_core::backends::rdma::protocol::{
        decode_write_release_payload, encode_write_release_payload,
    };

    let version = VersionId {
        origin_node: 3,
        seq: 271,
    };
    let commit = WriteReleaseMeta {
        request_id: 119,
        committed: true,
    };
    let encoded = encode_write_release_payload(commit, Some(version));
    assert_eq!(
        decode_write_release_payload(&encoded),
        Some((commit, Some(version)))
    );
    assert_eq!(
        decode_write_release_payload(&encode_write_release_meta(commit)),
        None
    );

    let abort = WriteReleaseMeta {
        request_id: 119,
        committed: false,
    };
    let mut encoded = encode_write_release_payload(abort, None);
    assert_eq!(decode_write_release_payload(&encoded), Some((abort, None)));
    encoded.extend_from_slice(&version.pack().to_le_bytes());
    assert_eq!(decode_write_release_payload(&encoded), None);
}
