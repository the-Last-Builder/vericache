#![cfg(all(feature = "cuda", feature = "rdma"))]

//! Real ConnectX and CUDA GPUDirect RDMA writes in isolated prefill and decode
//! processes. VERICACHE_REQUIRE_HW=1 makes missing hardware a test failure.

use std::fs::OpenOptions;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::FileExt;
use std::process::{Child, Command};
use std::time::{Duration, Instant};
use transfer::context::*;
use transfer::cuda::{self, CudaSlice, CudaStream};
use transfer::host::{self, HostContext};
use transfer::rdma::*;
use transfer::transport::{ByteTransport, Channel, Received, ReceivedFrame};
use vericache_core::backends::cuda::CudaBackend;
use vericache_core::backends::host::HostBackend;
use vericache_core::backends::rdma::peer::PeerSession;
use vericache_core::backends::rdma::protocol::{
    decode_control_payload, ControlPayload, VeriCacheAttachment,
};
use vericache_core::backends::rdma::push::{send_push_control, WriteRevocation};
use vericache_core::backends::rdma::RdmaBackend;
use vericache_core::engine::{CudaAttachment, DistributedEngine, NvmeStorage, WriteTarget};
use vericache_core::frame::{STATE_EMPTY, STATE_INITIALIZING};
use vericache_core::kernel::CacheCore;
use vericache_core::spec::{CoreError, ObjectKey, Ticket, BACKEND_RDMA};
use vstd::prelude::*;

const FRAME_SIZE: usize = 4096;
const KEY: ObjectKey = ObjectKey([9, 3, 1, 2]);
const PROVISIONAL_KEY: ObjectKey = ObjectKey([9, 3, 1, 0]);
const ROLE: &str = "VERICACHE_GDR_WRITE_E2E_ROLE";
const ADDRESS: &str = "VERICACHE_GDR_WRITE_E2E_ADDRESS";
const TIMEOUT: Duration = Duration::from_secs(30);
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

fn open_rdma_device(node: u64) -> Option<DeviceContext> {
    let count = DeviceContext::count()
        .or_else(|error| match error {
            RdmaError(19 | 38) if std::env::var_os("VERICACHE_REQUIRE_HW").is_none() => Ok(0),
            other => Err(other),
        })
        .expect("cannot enumerate RDMA devices");
    let preferred = std::env::var("VERICACHE_RDMA_DEVICE").ok();
    (0..count).find_map(|i| {
        let device = DeviceContext::open(i, node).ok()?;
        match preferred.as_deref() {
            Some(want) => (device.name() == want).then_some(device),
            None => device.name().starts_with("mlx5_").then_some(device),
        }
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scenario {
    HbmToHbm,
    HbmToHost,
    Cooperative,
    Unilateral,
}

fn gpu_for(node: u64) -> u32 {
    let (var, default) = if node == 0 {
        ("VERICACHE_GPU_DECODE", 0)
    } else {
        ("VERICACHE_GPU_PREFILL", 2)
    };
    std::env::var(var).map_or(default, |value| {
        value.parse().expect("invalid GPU device ID")
    })
}

fn connect(address: &str) -> TcpStream {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        match TcpStream::connect(address) {
            Ok(stream) => return stream,
            Err(e) => {
                assert!(
                    Instant::now() < deadline,
                    "prefill connect to {address}: {e}"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

fn accept(listener: &TcpListener) -> TcpStream {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        match listener.accept() {
            Ok((stream, _)) => return stream,
            Err(e) => {
                assert_eq!(e.kind(), io::ErrorKind::WouldBlock);
                assert!(Instant::now() < deadline, "decode accept timed out");
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }
}

fn run(test: &str, scenario: Scenario) {
    if let Ok(role) = std::env::var(ROLE) {
        let address = std::env::var(ADDRESS).unwrap();
        let (node, read, write) = if role == "decode" {
            let listener = TcpListener::bind(address).unwrap();
            listener.set_nonblocking(true).unwrap();
            (0, accept(&listener), accept(&listener))
        } else {
            assert_eq!(role, "prefill");
            (1, connect(&address), connect(&address))
        };
        let device = open_rdma_device(node).expect("ConnectX device required");
        run_peer(
            node,
            &device,
            TcpTransport::new(read),
            TcpTransport::new(write),
            scenario,
        );
        return;
    }

    let require_hw = std::env::var_os("VERICACHE_REQUIRE_HW").is_some();
    let decode_gpu = gpu_for(0);
    let prefill_gpu = gpu_for(1);
    assert_ne!(
        decode_gpu, prefill_gpu,
        "use distinct decode and prefill GPUs"
    );
    let count = cuda::device_count();
    let rdma = open_rdma_device(0);
    if rdma.is_none() || !matches!(count, Ok(n) if n > decode_gpu.max(prefill_gpu)) {
        assert!(
            !require_hw,
            "need ConnectX and GPUs {decode_gpu}, {prefill_gpu}; CUDA reported {count:?}"
        );
        eprintln!("hardware unavailable: need ConnectX and GPUs {decode_gpu}, {prefill_gpu}; CUDA reported {count:?}");
        return;
    }
    drop(rdma);

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap().to_string();
    drop(listener);
    let spawn = |role| {
        PeerProcess(
            Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test, "--nocapture"])
                .env(ROLE, role)
                .env(ADDRESS, &address)
                .spawn()
                .unwrap(),
        )
    };
    let mut decode = spawn("decode");
    let mut prefill = spawn("prefill");
    let deadline = Instant::now() + TIMEOUT;
    loop {
        let decode_status = decode.0.try_wait().unwrap();
        let prefill_status = prefill.0.try_wait().unwrap();
        if let Some(status) = decode_status {
            assert!(status.success(), "decode failed: {status}");
        }
        if let Some(status) = prefill_status {
            assert!(status.success(), "prefill failed: {status}");
        }
        if decode_status.is_some() && prefill_status.is_some() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "GPUDirect RDMA write E2E timed out"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

// This integration test plays the external CUDA client. It uses the CUDA
// driver's copy and synchronization at runtime, before handing the frame
// back to the engine. No CUDA event is submitted on an engine timeline here.
fn external_copy(
    stream: &mut CudaStream,
    instance: Tracked<&TransferInstance>,
    dst: &CudaSlice,
    src: &CudaSlice,
) {
    cuda::memcpy_async(
        stream,
        instance,
        dst,
        src,
        Tracked::assume_new(),
        Tracked::assume_new(),
        Tracked::assume_new(),
        Tracked::assume_new(),
        Ghost::assume_new(),
    )
    .unwrap();
    cuda::stream_synchronize(stream, instance).unwrap();
}

verus! {

fn recv_control(
    channel: &mut Channel<TcpTransport, VeriCacheAttachment>,
    Tracked(instance): Tracked<&TransferInstance>,
) -> ControlPayload {
    let ReceivedFrame::Notice(received) = channel.recv_any(Tracked(instance)).unwrap() else {
        unreachable!("expected a control notice");
    };
    decode_control_payload(&received.user_bytes).unwrap()
}

fn recv_grant(
    channel: &mut Channel<TcpTransport, VeriCacheAttachment>,
    Tracked(instance): Tracked<&TransferInstance>,
) -> Received<VeriCacheAttachment> {
    let ReceivedFrame::WriteGrant(grant) = channel.recv_any(Tracked(instance)).unwrap() else {
        unreachable!("expected WRITE_GRANT");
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

fn connect_qp<'a>(
    pd: &'a ProtectionDomain<'a>,
    cq: &CompletionQueue<'a>,
    gid: u8,
    psn: u32,
    peer_node: u64,
    channel: &mut Channel<TcpTransport, VeriCacheAttachment>,
    Tracked(events): Tracked<&mut EventSourceAllocator>,
    Tracked(instance): Tracked<&TransferInstance>,
) -> (QueuePair<'a>, QueuePairEndpoint) {
    let reset = UnconnectedQueuePair::new(
        pd,
        cq,
        16,
        1,
        gid,
        psn,
        Tracked(events.mint(EventSourceKind::rdma_qp())),
    ).unwrap();
    let endpoint = channel.exchange_queue_pair_endpoint(
        &reset.endpoint(),
        Tracked(instance),
    ).unwrap();
    (connect_rc(reset, endpoint, peer_node).unwrap(), endpoint)
}

fn run_peer(
    node: u64,
    rdma_device: &DeviceContext,
    read_transport: TcpTransport,
    write_transport: TcpTransport,
    scenario: Scenario,
) {
    let peer_node = 1 - node;
    let gpu = gpu_for(node);
    let gid = std::env::var("VERICACHE_RDMA_GID_INDEX").map_or(
        0,
        |s| { s.parse::<u8>().expect("invalid GID index") },
    );
    let (instance, mut alloc, mut events, mut shares, vi, vs) = NodeContext::bootstrap(
        node,
    ).into_sources_with_versions();
    let Tracked(instance) = Tracked(instance.borrow());
    let mut core = CacheCore::new(node as u16, FRAME_SIZE, Vec::new(), 8, Tracked(instance));
    core.enable_version_registry(vi, vs);
    let ctx = HostContext::new(Tracked(events.borrow_mut().mint(EventSourceKind::host())));
    let host = HostBackend::new(
        &mut core,
        Tracked(instance),
        Tracked(alloc.borrow_mut()),
        Tracked(events.borrow_mut().mint(EventSourceKind::host())),
        1,
        FRAME_SIZE,
    ).unwrap();
    let gpu_frames = if node == 0 && scenario == Scenario::Unilateral {
        2
    } else {
        1
    };
    let device = CudaBackend::new(
        &mut core,
        Tracked(instance),
        Tracked(alloc.borrow_mut()),
        Tracked(events.borrow_mut().mint(EventSourceKind::cuda_stream())),
        gpu,
        gpu_frames,
        8,
        true,
    ).unwrap();
    let mut compute_stream = CudaStream::new(
        gpu,
        Tracked(events.borrow_mut().mint(EventSourceKind::cuda_stream())),
    ).unwrap();
    let (staging, _staging_tok) = cuda::alloc_host(
        Tracked(alloc.borrow_mut()),
        FRAME_SIZE,
    ).unwrap();
    let staging = staging.as_cuda_slice();
    let memory = OpenOptions::new().read(true).write(true).open("/proc/self/mem").unwrap();

    let pd = ProtectionDomain::new(
        rdma_device,
        Tracked(events.borrow_mut().mint(EventSourceKind::rdma_qp())),
    ).unwrap();
    let read_cq = CompletionQueue::new(
        rdma_device,
        16,
        Tracked(events.borrow_mut().mint(EventSourceKind::rdma_qp())),
    ).unwrap();
    let mut read_channel = Channel::<_, VeriCacheAttachment>::new_with_protocol(
        read_transport,
        node,
        peer_node,
        Tracked(instance),
    );
    let (read_qp, _) = connect_qp(
        &pd,
        &read_cq,
        gid,
        0x320 + node as u32,
        peer_node,
        &mut read_channel,
        Tracked(events.borrow_mut()),
        Tracked(instance),
    );
    let read_window = alloc_window(
        &pd,
        Tracked(events.borrow_mut().mint(EventSourceKind::rdma_qp())),
    ).unwrap();
    let mut rdma = RdmaBackend::new(
        &mut core,
        peer_node,
        read_qp,
        read_cq,
        vec![read_window],
    ).map_err(|(e, _, _, _)| e).unwrap();
    let flags = AccessFlags { local_write: true, mw_bind: true };
    rdma.register_host_slab(
        &core,
        &pd,
        host.buffer(),
        host.tier_id(),
        host.first_frame(),
        host.num_frames(),
        flags,
    ).unwrap();
    if node == 1 || scenario != Scenario::HbmToHost {
        rdma.register_gpu_slab(
            &core,
            &pd,
            device.gpu_buffer(),
            device.gpu_tier_id(),
            device.gpu_first_frame(),
            device.gpu_num_frames(),
            flags,
        ).unwrap();
    }
    let mut cq = CompletionQueue::new(
        rdma_device,
        16,
        Tracked(events.borrow_mut().mint(EventSourceKind::rdma_qp())),
    ).unwrap();
    let mut channel = Channel::<_, VeriCacheAttachment>::new_with_protocol(
        write_transport,
        node,
        peer_node,
        Tracked(instance),
    );
    let (mut qp, peer_write_endpoint) = connect_qp(
        &pd,
        &cq,
        gid,
        0x420 + node as u32,
        peer_node,
        &mut channel,
        Tracked(events.borrow_mut()),
        Tracked(instance),
    );
    let session = PeerSession::new(rdma, read_channel, &core);
    let mut engine = DistributedEngine::new_multi_peer(
        core,
        &host,
        ctx,
        CudaAttachment::Borrowed(&device),
        NvmeStorage::None,
        vec![session],
    ).unwrap();
    let payload: Vec<u8> = (0..FRAME_SIZE).map(|i| (i * 13 % 251 + 1) as u8).collect();
    let target = if scenario == Scenario::HbmToHost {
        WriteTarget::Host
    } else {
        WriteTarget::GpuGdr
    };
    let attempts = if scenario == Scenario::Cooperative || scenario == Scenario::Unilateral {
        2
    } else {
        1
    };
    let (base, size, count, first) = engine.device_slab_info().unwrap();
    assert_eq!((size, count), (FRAME_SIZE, gpu_frames));
    assert_ne!(base, 0);

    if node == 1 {
        let aborted = engine.begin_device_write(PROVISIONAL_KEY).unwrap();
        let frame = aborted.frame();
        engine.abort_device_write(aborted);
        assert_eq!(engine.core().frame_state(frame), Some(STATE_EMPTY));
        let reservation = engine.begin_device_write(PROVISIONAL_KEY).unwrap();
        assert_eq!(reservation.frame(), frame);
        assert_eq!(reservation.frame_size(), size);
        assert_eq!(reservation.device_addr(), base + (frame.0 - first.0) as usize * size);
        {
            let dst = engine.gpu_frame_slice(frame).unwrap();
            assert_eq!(dst.device_addr(), reservation.device_addr());
            memory.write_all_at(&payload, staging.device_addr() as u64).unwrap();
            external_copy(&mut compute_stream, Tracked(instance), &dst, &staging);
        }
        let (version, committed_frame) = engine.commit_device_write(
            Tracked(instance),
            reservation,
            KEY,
        ).unwrap();
        assert_eq!(engine.core().lookup_tier(KEY, device.gpu_tier_id()), Some((frame, version)));
        assert_eq!(committed_frame, frame);
        assert!(engine.core().lookup_tier(PROVISIONAL_KEY, device.gpu_tier_id()).is_none());

        let scratch_ctx = HostContext::new(
            Tracked(events.borrow_mut().mint(EventSourceKind::host())),
        );
        let (scratch, Tracked(mut scratch_tok)) = host::alloc(
            &scratch_ctx,
            Tracked(instance),
            Tracked(alloc.borrow_mut()),
            1,
        ).unwrap();
        let scratch_mr = register_memory(
            &pd,
            &scratch,
            AccessFlags { local_write: true, mw_bind: false },
        ).unwrap();
        for request_id in 1..=attempts {
            send_push_control(
                engine.core(),
                &mut channel,
                ControlPayload::PushRequest { request_id, key: KEY, version },
                Tracked(instance),
            ).unwrap();
            let grant = recv_grant(&mut channel, Tracked(instance));
            if request_id == 1 && scenario == Scenario::Cooperative {
                let notice = recv_control(&mut channel, Tracked(instance));
                assert_eq!(notice, ControlPayload::WriteRevokeNotice { grant_tag: grant.tag });
                engine.abort_inbound_write_grant_on_peer(0, &mut channel, grant).unwrap();
                continue;
            }
            if request_id == 1 && scenario == Scenario::Unilateral {
                reconnect(&mut channel, &mut qp, &cq, 0x501, Tracked(instance));
                let ack = recv_control(&mut channel, Tracked(instance));
                assert_eq!(ack, ControlPayload::WriteRevokeAck { grant_tag: grant.tag });
            }
            let result = engine.push_frame_to_peer(
                0,
                WriteTarget::GpuGdr,
                &mut channel,
                &mut qp,
                &mut cq,
                frame,
                grant,
                &scratch_mr.as_slice(),
                Some(0x601),
                Tracked(&mut scratch_tok),
                Tracked(shares.borrow_mut()),
                Tracked(instance),
            );
            if request_id == 1 && scenario == Scenario::Unilateral {
                assert_eq!(result, Err(CoreError::Backend {
                    kind: BACKEND_RDMA, code: IBV_WC_REM_ACCESS_ERR,
                }));
            } else {
                assert_eq!(result.unwrap(), version);
            }
        }
        let ack = recv_control(&mut channel, Tracked(instance));
        assert_eq!(ack, ControlPayload::WriteRevokeAck { grant_tag: 0 });
    } else {
        let mut window = Some(
            alloc_window(
                &pd,
                Tracked(events.borrow_mut().mint(EventSourceKind::rdma_qp())),
            ).unwrap(),
        );
        let mut first_frame = None;
        for attempt in 1..=attempts {
            let message = recv_control(&mut channel, Tracked(instance));
            let ControlPayload::PushRequest { request_id, key, version } = message else {
                unreachable!("expected push request, received {message:?}");
            };
            assert_eq!((request_id, key), (attempt, KEY));
            let mut grant = engine.grant_write_to_peer_on(
                0,
                target,
                &mut channel,
                &qp,
                &mut cq,
                window.as_mut().unwrap(),
                0,
                request_id,
                request_id,
                key,
                version,
                Tracked(instance),
            ).unwrap();
            let frame = grant.write_handle.frame;
            let unpublished = engine.get_lease_gpu_by_frame(
                Tracked(instance),
                Tracked(shares.borrow_mut()),
                frame,
            ).unwrap();
            assert!(unpublished.is_none());
            if let Some(previous) = first_frame {
                assert_eq!(frame == previous, scenario == Scenario::Cooperative);
            }
            if attempt == 1 && scenario == Scenario::Cooperative {
                let mut pending = Vec::new();
                let result = engine.revoke_write_grant_cooperative_first_on_peer(
                    0,
                    &mut channel,
                    &mut grant,
                    &mut window,
                    &mut qp,
                    &mut cq,
                    &mut pending,
                    10_000_000,
                    &pd,
                    0x500,
                    peer_write_endpoint,
                    Tracked(events.borrow_mut().mint(EventSourceKind::rdma_qp())),
                    Tracked(instance),
                ).unwrap();
                assert!(matches!(result, WriteRevocation::Released { committed: false }));
                assert!(pending.is_empty());
                assert_eq!(engine.core().frame_state(frame), Some(STATE_EMPTY));
                assert!(qp.is_ready_to_send());
                first_frame = Some(frame);
                continue;
            }
            if attempt == 1 && scenario == Scenario::Unilateral {
                let endpoint = channel.exchange_queue_pair_endpoint(
                    &qp.reset_endpoint(0x500),
                    Tracked(instance),
                ).unwrap();
                let result = engine.revoke_write_grant_unilateral_on_peer(
                    0,
                    &mut grant,
                    &mut window,
                    &mut qp,
                    &cq,
                    &pd,
                    0x500,
                    endpoint,
                    Tracked(events.borrow_mut().mint(EventSourceKind::rdma_qp())),
                ).unwrap();
                assert!(matches!(result, WriteRevocation::Quarantined));
                assert!(grant.quarantined);
                send_push_control(
                    engine.core(),
                    &mut channel,
                    ControlPayload::WriteRevokeAck { grant_tag: grant.grant_tag },
                    Tracked(instance),
                ).unwrap();
                let barrier = recv_control(&mut channel, Tracked(instance));
                assert_eq!(barrier, ControlPayload::ReconnectBarrier { epoch: 0x601 });
                let mut bytes = vec![0xff; FRAME_SIZE];
                external_copy(
                    &mut compute_stream,
                    Tracked(instance),
                    &staging,
                    &engine.gpu_frame_slice(frame).unwrap(),
                );
                memory.read_exact_at(&mut bytes, staging.device_addr() as u64).unwrap();
                assert_eq!(bytes, vec![0; FRAME_SIZE]);
                assert_eq!(engine.core().frame_state(frame), Some(STATE_INITIALIZING));
                assert!(engine.core().lookup_tier(KEY, device.gpu_tier_id()).is_none());
                reconnect(&mut channel, &mut qp, &cq, 0x600, Tracked(instance));
                first_frame = Some(frame);
                continue;
            }
            let ReceivedFrame::WriteRelease(release) = channel.recv_any(
                Tracked(instance),
            ).unwrap() else {
                unreachable!("expected WRITE_RELEASE");
            };
            let committed = engine.complete_write_release_on_peer(
                0,
                &qp,
                &mut cq,
                window.as_mut().unwrap(),
                &grant,
                release,
                Tracked(instance),
            ).unwrap();
            assert_eq!(committed, Some((frame, KEY, version)));
            let mut bytes = vec![0; FRAME_SIZE];
            if target == WriteTarget::GpuGdr {
                let lease = engine.get_lease_gpu_by_frame(
                    Tracked(instance),
                    Tracked(shares.borrow_mut()),
                    frame,
                ).unwrap().unwrap();
                assert_eq!((lease.frame, lease.version), (frame, version));
                external_copy(
                    &mut compute_stream,
                    Tracked(instance),
                    &staging,
                    &engine.gpu_frame_slice(lease.frame).unwrap(),
                );
                memory.read_exact_at(&mut bytes, staging.device_addr() as u64).unwrap();
                engine.release_lease(
                    Tracked(instance),
                    lease.handle,
                    lease.cap,
                    Ticket::NONE,
                ).unwrap();
            } else {
                let lease = engine.get_lease_host(
                    Tracked(instance),
                    Tracked(shares.borrow_mut()),
                    KEY,
                ).unwrap().unwrap();
                assert_eq!((lease.handle.frame(), lease.version), (frame, version));
                memory.read_exact_at(&mut bytes, lease.slice.addr() as u64).unwrap();
                engine.release_lease(
                    Tracked(instance),
                    lease.handle,
                    lease.cap,
                    Ticket::NONE,
                ).unwrap();
            }
            assert_eq!(bytes, payload);
        }
        send_push_control(
            engine.core(),
            &mut channel,
            ControlPayload::WriteRevokeAck { grant_tag: 0 },
            Tracked(instance),
        ).unwrap();
    }
    compute_stream.destroy().unwrap();
}

} // verus!
#[test]
fn test_gdr_write_dual_sided_hbm_to_hbm() {
    run("test_gdr_write_dual_sided_hbm_to_hbm", Scenario::HbmToHbm);
}

#[test]
fn test_gdr_write_single_sided_hbm_to_host() {
    run(
        "test_gdr_write_single_sided_hbm_to_host",
        Scenario::HbmToHost,
    );
}

#[test]
fn test_gdr_write_cooperative_revocation_and_reuse() {
    run(
        "test_gdr_write_cooperative_revocation_and_reuse",
        Scenario::Cooperative,
    );
}

#[test]
fn test_gdr_write_unilateral_hw_revocation_blocks_late_write() {
    run(
        "test_gdr_write_unilateral_hw_revocation_blocks_late_write",
        Scenario::Unilateral,
    );
}
