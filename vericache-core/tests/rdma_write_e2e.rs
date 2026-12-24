//! Host-only ConnectX RC WRITE tests. Set VERICACHE_REQUIRE_HW to fail when
//! no mlx5 device is available, and VERICACHE_RDMA_GID_INDEX for RoCE.
use std::fs::File;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::FileExt;
use std::process::{Child, Command};
use std::time::{Duration, Instant};
use transfer::context::*;
use transfer::host::{self, HostContext};
use transfer::rdma::*;
use transfer::transport::{ByteTransport, Channel, Received, ReceivedFrame};
use vericache_core::backends::host::HostBackend;
use vericache_core::backends::rdma::protocol::{
    decode_control_payload, ControlPayload, VeriCacheAttachment,
};
use vericache_core::backends::rdma::push::{
    abort_write_to_peer, complete_write_release, grant_write_to_peer, push_host_frame_to_peer,
    revoke_write_grant_unilateral, send_push_control, try_revoke_write_grant_cooperatively,
};
use vericache_core::backends::rdma::RegisteredSlab;
use vericache_core::frame::{STATE_EMPTY, STATE_INITIALIZING};
use vericache_core::kernel::CacheCore;
use vericache_core::spec::{CoreError, ObjectKey, BACKEND_RDMA};
use vstd::prelude::*;

const FRAME_SIZE: usize = 4096;
const KEY: ObjectKey = ObjectKey([4, 2, 4, 1]);
const ROLE: &str = "VERICACHE_WRITE_E2E_ROLE";
const ADDRESS: &str = "VERICACHE_WRITE_E2E_ADDRESS";
const TIMEOUT: Duration = Duration::from_secs(20);
const IBV_WC_REM_ACCESS_ERR: i32 = 10;

struct TcpTransport {
    socket: TcpStream,
    pending: Vec<u8>,
}

impl TcpTransport {
    fn new(stream: TcpStream) -> Self {
        stream.set_nodelay(true).unwrap();
        stream.set_read_timeout(Some(TIMEOUT)).unwrap();
        stream.set_write_timeout(Some(TIMEOUT)).unwrap();
        Self {
            socket: stream,
            pending: Vec::new(),
        }
    }

    fn read_frame(&mut self) -> io::Result<Vec<u8>> {
        let mut bytes = [0; 4096];
        loop {
            let needed = if self.pending.len() < 4 {
                4
            } else {
                let len = u32::from_be_bytes(self.pending[..4].try_into().unwrap()) as usize;
                if len > 1024 * 1024 {
                    return Err(io::Error::other("invalid test frame length"));
                }
                4 + len
            };
            if self.pending.len() == needed {
                let frame = self.pending.split_off(4);
                self.pending.clear();
                return Ok(frame);
            }
            let limit = (needed - self.pending.len()).min(bytes.len());
            match self.socket.read(&mut bytes[..limit]) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => self.pending.extend_from_slice(&bytes[..n]),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }
}

impl ByteTransport for TcpTransport {
    type Error = io::Error;

    fn send_frame(&mut self, frame: &[u8]) -> io::Result<()> {
        let len = u32::try_from(frame.len()).map_err(io::Error::other)?;
        self.socket.write_all(&len.to_be_bytes())?;
        self.socket.write_all(frame)
    }

    fn recv_frame(&mut self) -> io::Result<Vec<u8>> {
        self.read_frame()
    }

    fn try_recv_frame(&mut self) -> io::Result<Option<Vec<u8>>> {
        self.socket.set_nonblocking(true)?;
        let result = self.read_frame();
        self.socket.set_nonblocking(false)?;
        match result {
            Ok(frame) => Ok(Some(frame)),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(e) => Err(e),
        }
    }
}

struct PeerProcess(Child);

impl Drop for PeerProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scenario {
    Commit,
    Cooperative,
    Unilateral,
}

fn open_rdma_device(node: u64) -> Option<DeviceContext> {
    let count = match DeviceContext::count() {
        Ok(count) => count,
        Err(RdmaError(19 | 38)) if std::env::var_os("VERICACHE_REQUIRE_HW").is_none() => 0,
        Err(e) => panic!("cannot enumerate RDMA devices: {e:?}"),
    };
    let preferred = std::env::var("VERICACHE_RDMA_DEVICE").ok();
    (0..count).find_map(|i| {
        let device = DeviceContext::open(i, node).ok()?;
        match preferred.as_deref() {
            Some(want) => (device.name() == want).then_some(device),
            None => device.name().starts_with("mlx5_").then_some(device),
        }
    })
}

fn run(test: &str, scenario: Scenario) {
    let role = std::env::var(ROLE).ok();
    match role.as_deref() {
        Some("prefill") => {
            let address = std::env::var(ADDRESS).expect("missing prefill address");
            let device = open_rdma_device(1).expect("ConnectX device required for prefill");
            let deadline = Instant::now() + TIMEOUT;
            let socket = loop {
                match TcpStream::connect(&address) {
                    Ok(socket) => break socket,
                    Err(_) if Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(e) => panic!("prefill connect to {address} failed: {e}"),
                }
            };
            run_peer(1, &device, TcpTransport::new(socket), scenario);
            return;
        }
        Some("decode") => {
            let address = std::env::var(ADDRESS).expect("missing decode listen address");
            let device = open_rdma_device(0).expect("ConnectX device required for decode");
            let listener = TcpListener::bind(&address).unwrap();
            listener.set_nonblocking(true).unwrap();
            let deadline = Instant::now() + TIMEOUT;
            let socket = loop {
                match listener.accept() {
                    Ok((socket, _)) => break socket,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        assert!(Instant::now() < deadline, "Decode accept timed out");
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) => panic!("accept failed: {e}"),
                }
            };
            run_peer(0, &device, TcpTransport::new(socket), scenario);
            return;
        }
        _ => {}
    }

    let Some(_probe) = open_rdma_device(0) else {
        assert!(
            std::env::var_os("VERICACHE_REQUIRE_HW").is_none(),
            "ConnectX device required"
        );
        eprintln!("hardware unavailable: no ConnectX RDMA device");
        return;
    };
    drop(_probe);

    let probe_listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = probe_listener.local_addr().unwrap().to_string();
    drop(probe_listener);

    let mut decode = PeerProcess(
        Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env(ROLE, "decode")
            .env(ADDRESS, &address)
            .spawn()
            .unwrap(),
    );
    let mut prefill = PeerProcess(
        Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env(ROLE, "prefill")
            .env(ADDRESS, &address)
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + TIMEOUT;
    let mut decode_done = None;
    let mut prefill_done = None;
    while decode_done.is_none() || prefill_done.is_none() {
        if decode_done.is_none() {
            decode_done = decode.0.try_wait().unwrap();
        }
        if prefill_done.is_none() {
            prefill_done = prefill.0.try_wait().unwrap();
        }
        if decode_done.is_some() && prefill_done.is_some() {
            break;
        }
        assert!(Instant::now() < deadline, "RDMA write E2E test timed out");
        std::thread::sleep(Duration::from_millis(10));
    }
    let decode_status = decode_done.unwrap();
    let prefill_status = prefill_done.unwrap();
    assert!(decode_status.success(), "Decode failed: {decode_status}");
    assert!(prefill_status.success(), "Prefill failed: {prefill_status}");
}

// Test-only byte observation after MW destruction, while no operation can
// target the quarantined slot. The cache intentionally cannot lease this frame.
fn snapshot_frame(host: &HostBackend, frame: vericache_core::spec::FrameId) -> Vec<u8> {
    let mut bytes = vec![0; FRAME_SIZE];
    let address = host.frame_slice(frame).addr() as u64;
    File::open("/proc/self/mem")
        .unwrap()
        .read_exact_at(&mut bytes, address)
        .unwrap();
    bytes
}

verus! {

fn recv_control(
    channel: &mut Channel<TcpTransport, VeriCacheAttachment>,
    Tracked(instance): Tracked<&TransferInstance>,
) -> ControlPayload {
    let ReceivedFrame::Notice(received) = channel.recv_any(Tracked(instance)).unwrap() else {
        panic!("expected a control notice");
    };
    decode_control_payload(&received.user_bytes).unwrap()
}

fn recv_grant(
    channel: &mut Channel<TcpTransport, VeriCacheAttachment>,
    Tracked(instance): Tracked<&TransferInstance>,
) -> Received<VeriCacheAttachment> {
    let ReceivedFrame::WriteGrant(grant) = channel.recv_any(Tracked(instance)).unwrap() else {
        panic!("expected WRITE_GRANT");
    };
    grant
}

fn reconnect(
    channel: &mut Channel<TcpTransport, VeriCacheAttachment>,
    qp: &mut QueuePair,
    cq: &CompletionQueue,
    psn: u32,
    Tracked(instance): Tracked<&TransferInstance>,
) {
    modify_queue_pair_error(qp).unwrap();
    reset_queue_pair(qp, cq).unwrap();
    let peer = channel.exchange_queue_pair_endpoint(
        &qp.reset_endpoint(psn),
        Tracked(instance),
    ).unwrap();
    reconnect_rc(qp, psn, peer).unwrap();
}

fn finish_release(
    channel: &mut Channel<TcpTransport, VeriCacheAttachment>,
    core: &mut CacheCore,
    grant: &vericache_core::backends::rdma::push::ActiveWriteGrant,
    slab: &RegisteredSlab,
    qp: &QueuePair,
    cq: &mut CompletionQueue,
    window: &mut MemoryWindow,
    Tracked(instance): Tracked<&TransferInstance>,
) -> bool {
    let ReceivedFrame::WriteRelease(release) = channel.recv_any(Tracked(instance)).unwrap() else {
        panic!("expected WRITE_RELEASE");
    };
    complete_write_release(core, grant, slab, qp, cq, window, release, Tracked(instance)).unwrap()
}

fn run_peer(node: u64, device: &DeviceContext, transport: TcpTransport, scenario: Scenario) {
    let (instance, mut alloc, mut events, mut shares, vi, vs) = NodeContext::bootstrap(
        node,
    ).into_sources_with_versions();
    let mut core = CacheCore::new(
        node as u16,
        FRAME_SIZE,
        Vec::new(),
        8,
        Tracked(instance.borrow()),
    );
    core.enable_version_registry(vi, vs);
    let mut ctx = HostContext::new(Tracked(events.borrow_mut().mint(EventSourceKind::host())));
    let host = HostBackend::new(
        &mut core,
        Tracked(instance.borrow()),
        Tracked(alloc.borrow_mut()),
        Tracked(events.borrow_mut().mint(EventSourceKind::host())),
        2,
        FRAME_SIZE,
    ).unwrap();
    let pd = ProtectionDomain::new(
        device,
        Tracked(events.borrow_mut().mint(EventSourceKind::rdma_qp())),
    ).unwrap();
    let mut cq = CompletionQueue::new(
        device,
        16,
        Tracked(events.borrow_mut().mint(EventSourceKind::rdma_qp())),
    ).unwrap();
    let gid = std::env::var("VERICACHE_RDMA_GID_INDEX").map(
        |s| s.parse::<u8>().expect("invalid GID index"),
    ).unwrap_or(0);
    let reset = UnconnectedQueuePair::new(
        &pd,
        &cq,
        16,
        1,
        gid,
        0x420 + node as u32,
        Tracked(events.borrow_mut().mint(EventSourceKind::rdma_qp())),
    ).unwrap();
    let mut channel = Channel::<_, VeriCacheAttachment>::new_with_protocol(
        transport,
        node,
        1 - node,
        Tracked(instance.borrow()),
    );
    let peer = channel.exchange_queue_pair_endpoint(
        &reset.endpoint(),
        Tracked(instance.borrow()),
    ).unwrap();
    let mut qp = connect_rc(reset, peer, 1 - node).unwrap();
    let flags = AccessFlags { local_write: true, mw_bind: true };
    let slab = RegisteredSlab::register_host(
        &core,
        &pd,
        host.buffer(),
        host.tier_id(),
        host.first_frame(),
        host.num_frames(),
        flags,
    ).unwrap();
    let payload: Vec<u8> = (0..FRAME_SIZE).map(|i| (i.wrapping_mul(13) % 251) as u8).collect();
    let Tracked(instance) = Tracked(instance.borrow());

    if node == 1 {
        let (version, frame) = host.put_host_with(
            &mut ctx,
            &mut core,
            Tracked(instance),
            KEY,
            &payload,
        ).unwrap();
        let _ = core.bind_local_version(version);
        let (scratch, scratch_tok) = host::alloc(
            &ctx,
            Tracked(instance),
            Tracked(alloc.borrow_mut()),
            8,
        ).unwrap();
        let scratch_mr = register_memory(
            &pd,
            &scratch,
            AccessFlags { local_write: true, mw_bind: false },
        ).unwrap();
        let tracked mut scratch_tok = scratch_tok.get();

        send_push_control(
            &core,
            &mut channel,
            ControlPayload::PushRequest { request_id: 1, key: KEY, version },
            Tracked(instance),
        ).unwrap();
        let grant = recv_grant(&mut channel, Tracked(instance));
        if scenario == Scenario::Cooperative {
            let notice = recv_control(&mut channel, Tracked(instance));
            assert_eq!(notice, ControlPayload::WriteRevokeNotice { grant_tag: grant.tag });
            abort_write_to_peer(&mut channel, grant).unwrap();
        } else if scenario == Scenario::Unilateral {
            modify_queue_pair_error(&mut qp).unwrap();
            reset_queue_pair(&mut qp, &cq).unwrap();
            let peer = channel.exchange_queue_pair_endpoint(
                &qp.reset_endpoint(0x501),
                Tracked(instance),
            ).unwrap();
            reconnect_rc(&mut qp, 0x501, peer).unwrap();
            let ack = recv_control(&mut channel, Tracked(instance));
            assert_eq!(ack, ControlPayload::WriteRevokeAck { grant_tag: grant.tag });
            let failure = push_host_frame_to_peer(
                &mut core,
                &mut channel,
                &mut qp,
                &mut cq,
                &slab,
                frame,
                grant,
                &scratch_mr.as_slice(),
                Some(0x601),
                Tracked(&mut scratch_tok),
                Tracked(shares.borrow_mut()),
                Tracked(instance),
            );
            assert_eq!(failure, Err(CoreError::Backend {
                kind: BACKEND_RDMA, code: IBV_WC_REM_ACCESS_ERR,
            }));
        } else {
            let committed = push_host_frame_to_peer(
                &mut core,
                &mut channel,
                &mut qp,
                &mut cq,
                &slab,
                frame,
                grant,
                &scratch_mr.as_slice(),
                Some(0x601),
                Tracked(&mut scratch_tok),
                Tracked(shares.borrow_mut()),
                Tracked(instance),
            ).unwrap();
            assert_eq!(committed, version);
        }
        if scenario != Scenario::Commit {
            send_push_control(
                &core,
                &mut channel,
                ControlPayload::PushRequest { request_id: 2, key: KEY, version },
                Tracked(instance),
            ).unwrap();
            let fresh = recv_grant(&mut channel, Tracked(instance));
            let committed = push_host_frame_to_peer(
                &mut core,
                &mut channel,
                &mut qp,
                &mut cq,
                &slab,
                frame,
                fresh,
                &scratch_mr.as_slice(),
                Some(0x601),
                Tracked(&mut scratch_tok),
                Tracked(shares.borrow_mut()),
                Tracked(instance),
            ).unwrap();
            assert_eq!(committed, version);
        }
        let ack = recv_control(&mut channel, Tracked(instance));
        assert_eq!(ack, ControlPayload::WriteRevokeAck { grant_tag: 0 });
        return;
    }
    let mut window = Some(
        alloc_window(&pd, Tracked(events.borrow_mut().mint(EventSourceKind::rdma_qp()))).unwrap(),
    );
    let ControlPayload::PushRequest { request_id, key, version } = recv_control(
        &mut channel,
        Tracked(instance),
    ) else {
        panic!("expected push request");
    };
    assert_eq!(key, KEY);
    let mut grant = grant_write_to_peer(
        &mut core,
        &mut channel,
        &qp,
        &mut cq,
        &slab,
        window.as_mut().unwrap(),
        0,
        1,
        request_id,
        key,
        version,
        Tracked(instance),
    ).unwrap();
    let first_frame = grant.write_handle.frame;
    if scenario == Scenario::Cooperative {
        let mut interleaved = Vec::new();
        let committed = try_revoke_write_grant_cooperatively(
            &mut core,
            &mut channel,
            &grant,
            &qp,
            &mut cq,
            window.as_mut().unwrap(),
            &mut interleaved,
            1_000_000,
            Tracked(instance),
        ).unwrap();
        assert_eq!(committed, Some(false));
        assert_eq!(core.frame_state(first_frame), Some(STATE_EMPTY));
        assert!(qp.is_ready_to_send());
    } else if scenario == Scenario::Unilateral {
        let initial = snapshot_frame(&host, first_frame);
        let peer = channel.exchange_queue_pair_endpoint(
            &qp.reset_endpoint(0x500),
            Tracked(instance),
        ).unwrap();
        revoke_write_grant_unilateral(
            &mut grant,
            &mut window,
            &mut qp,
            &cq,
            &pd,
            0x500,
            peer,
            Tracked(events.borrow_mut().mint(EventSourceKind::rdma_qp())),
        ).unwrap();
        assert!(grant.quarantined);
        send_push_control(
            &core,
            &mut channel,
            ControlPayload::WriteRevokeAck { grant_tag: grant.grant_tag },
            Tracked(instance),
        ).unwrap();
        let barrier = recv_control(&mut channel, Tracked(instance));
        assert_eq!(barrier, ControlPayload::ReconnectBarrier { epoch: 0x601 });
        assert_eq!(snapshot_frame(&host, first_frame), initial);
        assert_eq!(core.frame_state(first_frame), Some(STATE_INITIALIZING));
        assert!(core.lookup_tier(KEY, host.tier_id()).is_none());
        reconnect(&mut channel, &mut qp, &cq, 0x600, Tracked(instance));
    }
    if scenario != Scenario::Commit {
        let ControlPayload::PushRequest { request_id, key, version: fresh_version } = recv_control(
            &mut channel,
            Tracked(instance),
        ) else {
            panic!("expected second push");
        };
        assert_eq!(fresh_version, version);
        grant =
        grant_write_to_peer(
            &mut core,
            &mut channel,
            &qp,
            &mut cq,
            &slab,
            window.as_mut().unwrap(),
            0,
            2,
            request_id,
            key,
            version,
            Tracked(instance),
        ).unwrap();
        assert_eq!(grant.write_handle.frame == first_frame, scenario == Scenario::Cooperative);
    }
    let committed = finish_release(
        &mut channel,
        &mut core,
        &grant,
        &slab,
        &qp,
        &mut cq,
        window.as_mut().unwrap(),
        Tracked(instance),
    );
    assert!(committed);
    assert_eq!(core.lookup_tier(KEY, host.tier_id()), Some((grant.write_handle.frame, version)));
    let mut out = vec![0; FRAME_SIZE];
    let read_version = host.read_frame_into_with(
        &mut ctx,
        &mut core,
        Tracked(instance),
        Tracked(shares.borrow_mut()),
        grant.write_handle.frame,
        &mut out,
    ).unwrap();
    assert_eq!(read_version, version);
    assert_eq!(out, payload);
    send_push_control(
        &core,
        &mut channel,
        ControlPayload::WriteRevokeAck { grant_tag: 0 },
        Tracked(instance),
    ).unwrap();
}

} // verus!
#[test]
fn rdma_one_sided_write_push_commit_and_readback() {
    run(
        "rdma_one_sided_write_push_commit_and_readback",
        Scenario::Commit,
    );
}

#[test]
fn rdma_write_cooperative_revocation() {
    run("rdma_write_cooperative_revocation", Scenario::Cooperative);
}

#[test]
fn rdma_write_unilateral_revocation_blocks_late_write() {
    run(
        "rdma_write_unilateral_revocation_blocks_late_write",
        Scenario::Unilateral,
    );
}
