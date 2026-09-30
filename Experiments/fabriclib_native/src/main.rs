//! fabriclib_native -- fabric-lib (pplx-garden
//! @ 2446003) driven through its native Rust `TransferEngine` API, no Python.
//!
//! Two ranks (SLURM_PROCID 0/1), one GPU + one NIC each, a 64 MiB GPU buffer
//! registered `allow_remote`, descriptors exchanged over a TCP rendezvous
//! (`--hosts`, `--port`; no MPI).
//!
//! Modes (all 8 B unless --bytes):
//!   issue    CPU submit-call time only, <= --window in flight, drain outside.
//!   putc     submit -> local completion observed by the caller.
//!   rtt      request = RDMA WRITE_WITH_IMM into the peer; reply = the peer's
//!            WRITE_WITH_IMM back. `--notify counter` waits on the worker-
//!            incremented ImmCounter (no callback thread); `--notify callback`
//!            uses add_imm_callback (the Python driver's protocol).
//!   msgrate  submit_paged_writes-equivalent: PagedTransferRequest of K pages
//!            per call, --outstanding requests in flight (the library chains
//!            <= 4 WRs per post, every WR signalled).
//!   rate     plain single-write loop, --window writes in flight (replaces the
//!            Python-bound `pyrate`).
//!   latload  rtt probe while a pinned CPU thread floods paged batches
//!            (--bg-pages per request, --bg-outstanding in flight, optional
//!            --bg-pace-us). Background-ready handshake + windowed carried
//!            rate as in the SEC43 harness protocol (mini_proxy/mproxy_host.cpp).
//!
//! Completion observation for single/paged writes: `--compl atomic` = the
//! worker increments an AtomicI64 (submit_transfer_atomic) that the caller
//! spins on; `--compl callback` = TransferCallback::on_done run on the
//! engine's callback thread, which then bumps the same kind of counter.
//!
//! CSV row = the 24-column e2 schema used by the Python driver, plus the five
//! SEC43 columns. Timing uses std::time::Instant on the pinned main thread.

use std::{
    ffi::c_void,
    fs,
    path::PathBuf,
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use cuda_lib::{
    CudaDeviceId, CudaDeviceMemory, Device,
    cudart_sys::{cudaMemcpy, cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice},
    rt::cudaSetDevice,
};
use fabric_lib::{
    RdmaDomainInfo, RdmaEngine, TransferCallback, TransferEngine, TransferEngineBuilder,
    api::{
        DomainGroupRouting, MemoryRegionDescriptor, MemoryRegionHandle,
        PagedTransferRequest, SingleTransferRequest, TransferRequest,
    },
    detect_topology,
};

const BUF_SIZE: usize = 64 << 20;
const OFF_FWD: u64 = 0; // rank0 -> rank1 single writes (<= 1 MiB)
const OFF_REV: u64 = 2 << 20; // rank1 -> rank0 rtt replies
const OFF_PAGED: u64 = 4 << 20; // msgrate paged region (<= 28 MiB)
const PAGED_MAX: u64 = 28 << 20;
// latload background: each rank sends from its own OFF_BG_SRC (never written by
// the peer) into the peer's OFF_BG_DST. Bidirectional load with one shared
// offset overwrote the source pattern mid-run (VALIDATE failed).
const OFF_BG_SRC: u64 = 32 << 20;
const OFF_BG_DST: u64 = 48 << 20;
const BG_MAX: u64 = 16 << 20;
const SEED_BASE: u64 = 0xD15C;
const IMM_REQ: u32 = 1;
const IMM_RESP: u32 = 2;
const SPIN_TIMEOUT: Duration = Duration::from_secs(30);

// ------------------------------------------------------------------ args ---
#[derive(Clone, Debug)]
struct Args {
    mode: String,
    bytes: u64,
    iters: u64,
    warmup: u64,
    pages: u64,
    outstanding: u64,
    window: u64,
    bg_pages: u64,
    bg_outstanding: u64,
    bg_pace_us: u64,
    bg_both: bool,
    bg_settle_ms: u64,
    probe_iters: u64,
    hosts: Vec<String>,
    port: u16,
    dev: String,
    gpu: u8,
    worker_cpu: Option<u16>,
    uvm_cpu: Option<u16>,
    main_cpu: Option<u16>,
    bg_cpu: Option<u16>,
    compl: String,  // atomic | callback
    notify: String, // counter | callback
    resp_delay_ns: u64,
    dump: Option<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        mode: String::new(),
        bytes: 8,
        iters: 5000,
        warmup: 200,
        pages: 512,
        outstanding: 4,
        window: 64,
        bg_pages: 512,
        bg_outstanding: 2,
        bg_pace_us: 0,
        bg_both: true,
        bg_settle_ms: 50,
        probe_iters: 1000,
        hosts: vec![],
        port: 47311,
        dev: "mlx5_0".into(),
        gpu: 0,
        worker_cpu: None,
        uvm_cpu: None,
        main_cpu: None,
        bg_cpu: None,
        compl: "atomic".into(),
        notify: "counter".into(),
        resp_delay_ns: 0,
        dump: None,
    };
    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        let k = argv[i].as_str();
        let v = || -> Result<&str> {
            argv.get(i + 1).map(|s| s.as_str()).ok_or_else(|| anyhow!("missing value for {k}"))
        };
        match k {
            "--mode" => a.mode = v()?.into(),
            "--bytes" => a.bytes = v()?.parse()?,
            "--iters" => a.iters = v()?.parse()?,
            "--warmup" => a.warmup = v()?.parse()?,
            "--pages" => a.pages = v()?.parse()?,
            "--outstanding" => a.outstanding = v()?.parse()?,
            "--window" => a.window = v()?.parse()?,
            "--bg-pages" => a.bg_pages = v()?.parse()?,
            "--bg-outstanding" => a.bg_outstanding = v()?.parse()?,
            "--bg-pace-us" => a.bg_pace_us = v()?.parse()?,
            "--bg-both" => a.bg_both = v()?.parse::<u8>()? != 0,
            "--bg-settle-ms" => a.bg_settle_ms = v()?.parse()?,
            "--probe-iters" => a.probe_iters = v()?.parse()?,
            "--hosts" => a.hosts = v()?.split(',').map(|x| x.to_string()).collect(),
            "--port" => a.port = v()?.parse()?,
            "--dev" => a.dev = v()?.into(),
            "--gpu" => a.gpu = v()?.parse()?,
            "--worker-cpu" => a.worker_cpu = Some(v()?.parse()?),
            "--uvm-cpu" => a.uvm_cpu = Some(v()?.parse()?),
            "--main-cpu" => a.main_cpu = Some(v()?.parse()?),
            "--bg-cpu" => a.bg_cpu = Some(v()?.parse()?),
            "--compl" => a.compl = v()?.into(),
            "--notify" => a.notify = v()?.into(),
            "--resp-delay-ns" => a.resp_delay_ns = v()?.parse()?,
            "--dump" => a.dump = Some(PathBuf::from(v()?)),
            _ => bail!("unknown arg {k}"),
        }
        i += 2;
    }
    if a.mode.is_empty() || a.hosts.len() != 2 {
        bail!("usage: --mode {{issue,putc,rtt,msgrate,rate,latload}} --hosts h0,h1 [--port P] [...]");
    }
    if !["atomic", "callback"].contains(&a.compl.as_str()) {
        bail!("--compl atomic|callback");
    }
    if !["counter", "callback"].contains(&a.notify.as_str()) {
        bail!("--notify counter|callback");
    }
    Ok(a)
}

// ------------------------------------------------------------- bootstrap ---
// TCP rendezvous (rank 0 listens on --hosts[0]:--port, rank 1 connects). No
// shared-filesystem dependence: a Lustre client serving stale directory views
// broke the earlier file-based scheme.
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

struct SyncDir {
    rank: usize,
    stream: std::cell::RefCell<TcpStream>,
    pending: std::cell::RefCell<std::collections::HashMap<String, String>>,
}

impl SyncDir {
    fn connect(rank: usize, hosts: &[String], port: u16) -> Result<Self> {
        let stream = if rank == 0 {
            let l = TcpListener::bind(("0.0.0.0", port)).with_context(|| format!("bind :{port}"))?;
            let (s, _) = l.accept()?;
            s
        } else {
            let t0 = Instant::now();
            loop {
                match TcpStream::connect((hosts[0].as_str(), port)) {
                    Ok(s) => break s,
                    Err(e) => {
                        if t0.elapsed() > Duration::from_secs(120) {
                            bail!("connect {}:{port} failed for 120 s: {e}", hosts[0]);
                        }
                        thread::sleep(Duration::from_millis(100));
                    }
                }
            }
        };
        stream.set_nodelay(true)?;
        Ok(SyncDir { rank, stream: std::cell::RefCell::new(stream), pending: Default::default() })
    }
    /// Symmetric exchange: send mine, receive the peer's.
    fn xchg(&self, tag: &str, data: &str) -> Result<String> {
        let mut s = self.stream.borrow_mut();
        let msg = format!("{tag}\n{data}");
        s.write_all(&(msg.len() as u32).to_le_bytes())?;
        s.write_all(msg.as_bytes())?;
        s.flush()?;
        let mut lb = [0u8; 4];
        s.read_exact(&mut lb)?;
        let n = u32::from_le_bytes(lb) as usize;
        let mut buf = vec![0u8; n];
        s.read_exact(&mut buf)?;
        let got = String::from_utf8(buf)?;
        let (ptag, pdata) = got.split_once('\n').unwrap_or((got.as_str(), ""));
        if ptag != tag {
            bail!("sync tag mismatch: mine={tag} peer={ptag} (rank {})", self.rank);
        }
        Ok(pdata.to_string())
    }
    fn put(&self, tag: &str, data: &str) -> Result<()> { self.pending.borrow_mut().insert(tag.to_string(), data.to_string()); Ok(()) }
    fn get(&self, tag: &str) -> Result<String> {
        let mine = self.pending.borrow_mut().remove(tag).unwrap_or_default();
        self.xchg(tag, &mine)
    }
    fn barrier(&self, tag: &str) -> Result<()> { self.xchg(tag, "")?; Ok(()) }
}

fn to_hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
fn from_hex(s: &str) -> Result<Vec<u8>> {
    let s = s.trim();
    (0..s.len() / 2).map(|i| Ok(u8::from_str_radix(&s[2 * i..2 * i + 2], 16)?)).collect()
}

// ------------------------------------------------------------- helpers -----
fn pin_cpus(cpus: &[u16]) -> Result<()> {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &c in cpus {
            libc::CPU_SET(c as usize, &mut set);
        }
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            bail!("sched_setaffinity failed: {}", std::io::Error::last_os_error());
        }
    }
    Ok(())
}
fn current_cpu() -> i32 {
    unsafe { libc::sched_getcpu() }
}

fn fill_pattern(seed: u64, n: usize) -> Vec<u8> {
    // xorshift64*, byte stream; deterministic per rank (SEED_BASE + rank)
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut v = vec![0u8; n];
    let mut i = 0;
    while i < n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let w = s.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
        let k = (n - i).min(8);
        v[i..i + k].copy_from_slice(&w[..k]);
        i += k;
    }
    v
}

fn memcpy_h2d(dst: NonNull<c_void>, src: &[u8]) -> Result<()> {
    let rc = unsafe {
        cudaMemcpy(dst.as_ptr(), src.as_ptr() as *const c_void, src.len(), cudaMemcpyHostToDevice)
    };
    if rc != 0 {
        bail!("cudaMemcpy H2D failed: {rc}");
    }
    Ok(())
}
fn memcpy_d2h(dst: &mut [u8], src: NonNull<c_void>) -> Result<()> {
    let rc = unsafe {
        cudaMemcpy(dst.as_mut_ptr() as *mut c_void, src.as_ptr(), dst.len(), cudaMemcpyDeviceToHost)
    };
    if rc != 0 {
        bail!("cudaMemcpy D2H failed: {rc}");
    }
    Ok(())
}

fn spin_until<F: Fn() -> bool>(what: &str, f: F) -> Result<()> {
    let t0 = Instant::now();
    let mut n = 0u32;
    while !f() {
        std::hint::spin_loop();
        n = n.wrapping_add(1);
        if n & 0xFFFF == 0 && t0.elapsed() > SPIN_TIMEOUT {
            bail!("timeout ({}s) waiting for {what}", SPIN_TIMEOUT.as_secs());
        }
    }
    Ok(())
}

fn spin_ns(ns: u64) {
    if ns == 0 {
        return;
    }
    let t0 = Instant::now();
    while (t0.elapsed().as_nanos() as u64) < ns {
        std::hint::spin_loop();
    }
}

struct Stats {
    p50: u64,
    p99: u64,
    min: u64,
    p10: u64,
    p90: u64,
    p999: u64,
    max: u64,
    mean: f64,
}
fn stats(samples: &[u64]) -> Stats {
    if samples.is_empty() {
        return Stats { p50: 0, p99: 0, min: 0, p10: 0, p90: 0, p999: 0, max: 0, mean: 0.0 };
    }
    let mut v = samples.to_vec();
    v.sort_unstable();
    let n = v.len();
    // numpy.percentile default (linear interpolation), truncated to int like the Python driver
    let q = |p: f64| -> u64 {
        let pos = p / 100.0 * (n - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - lo as f64;
        (v[lo] as f64 + (v[hi] as f64 - v[lo] as f64) * frac) as u64
    };
    Stats {
        p50: q(50.0),
        p99: q(99.0),
        min: v[0],
        p10: q(10.0),
        p90: q(90.0),
        p999: q(99.9),
        max: v[n - 1],
        mean: v.iter().sum::<u64>() as f64 / n as f64,
    }
}

// ------------------------------------------------------------- engine -----
struct Bench {
    args: Args,
    rank: usize,
    host: String,
    engine: Arc<TransferEngine>,
    buf: CudaDeviceMemory,
    mr: MemoryRegionHandle,
    peer: MemoryRegionDescriptor,
    sync: SyncDir,
    transport: String,
}

impl Bench {
    fn single(&self, src_off: u64, dst_off: u64, len: u64, imm: Option<u32>) -> TransferRequest {
        TransferRequest::Single(SingleTransferRequest {
            src_mr: self.mr,
            src_offset: src_off,
            length: len,
            imm_data: imm,
            dst_mr: self.peer.clone(),
            dst_offset: dst_off,
            domain: DomainGroupRouting::Pinned { domain_idx: 0 },
        })
    }
    fn paged(&self, off: u64, len: u64, idx: &Arc<Vec<u32>>) -> TransferRequest {
        TransferRequest::Paged(PagedTransferRequest {
            length: len,
            src_mr: self.mr,
            src_page_indices: idx.clone(),
            src_stride: len,
            src_offset: off,
            dst_mr: self.peer.clone(),
            dst_page_indices: idx.clone(),
            dst_stride: len,
            dst_offset: off,
            imm_data: None,
        })
    }
    /// Submit with the selected completion-observation path; `done` is
    /// incremented exactly once per request when the local completion is
    /// observed (by the worker for atomic, by the callback thread for callback).
    fn submit(&self, req: TransferRequest, done: &Arc<AtomicI64>, err: &Arc<AtomicI64>) -> Result<()> {
        if self.args.compl == "atomic" {
            self.engine.submit_transfer_atomic(req, done.clone(), err.clone())?;
        } else {
            let d = done.clone();
            let e = err.clone();
            self.engine.submit_transfer(
                req,
                TransferCallback {
                    on_done: Box::new(move || {
                        d.fetch_add(1, Ordering::Release);
                        Ok(())
                    }),
                    on_error: Box::new(move |x| {
                        e.fetch_add(1, Ordering::Release);
                        Err(format!("{x:?}"))
                    }),
                },
            )?;
        }
        Ok(())
    }

    fn emit(&self, mode: &str, nbytes: u64, iters: u64, msgs: u64, ms: f64, samples: &[u64],
            bg_ctas: u64, bg_mmps: f64, bg_win: f64, bg_peer_win: f64, tag: &str) {
        let s = stats(samples);
        let mmps = if ms > 0.0 { msgs as f64 / (ms * 1e3) } else { 0.0 };
        let gbps = if ms > 0.0 { (msgs * nbytes) as f64 / (ms * 1e6) } else { 0.0 };
        let transport = if tag.is_empty() { self.transport.clone() } else { format!("{}_{}", self.transport, tag) };
        println!(
            "fabriclib_{mode},{},{transport},{nbytes},1,1,{iters},{msgs},{ms:.4},{mmps:.4},{gbps:.4},{},{},{},0.0,{},{},{},{},{},{:.1},0,{bg_ctas},{bg_mmps:.4},{bg_win:.4},{bg_peer_win:.4},1,1,0",
            self.host, s.p50, s.p99, self.rank, s.min, s.p10, s.p90, s.p999, s.max, s.mean
        );
    }

    fn dump(&self, samples: &[u64]) -> Result<()> {
        if let Some(p) = &self.args.dump {
            let mut s = String::with_capacity(samples.len() * 12);
            for (i, v) in samples.iter().enumerate() {
                s.push_str(&format!("{i},{v}\n"));
            }
            fs::write(p, s)?;
        }
        Ok(())
    }

    /// regions: (my dst offset, peer's src offset, len) -- the peer's seeded
    /// pattern at its source offset must now sit at my destination offset.
    fn validate(&self, mode: &str, regions: &[(u64, u64, u64)]) -> Result<()> {
        let mut got = vec![0u8; BUF_SIZE];
        memcpy_d2h(&mut got, self.buf.ptr())?;
        let want = fill_pattern(SEED_BASE + (1 - self.rank) as u64, BUF_SIZE);
        let (mut checked, mut bad) = (0u64, 0u64);
        for &(doff, soff, len) in regions {
            let (d, s, l) = (doff as usize, soff as usize, len as usize);
            checked += len;
            bad += got[d..d + l].iter().zip(&want[s..s + l]).filter(|(a, b)| a != b).count() as u64;
        }
        eprintln!("[fabriclib r{}] VALIDATE mode={mode} pe={} checked={checked} mismatched={bad}", self.rank, self.rank);
        if bad > 0 {
            std::process::exit(3);
        }
        Ok(())
    }
}

// ------------------------------------------------------------- modes ------
fn mode_issue(b: &Bench) -> Result<()> {
    let a = &b.args;
    let done = Arc::new(AtomicI64::new(0));
    let err = Arc::new(AtomicI64::new(0));
    let total = a.warmup + a.iters;
    let mut samples = Vec::with_capacity(a.iters as usize);
    let t_all = Instant::now();
    for i in 0..total {
        spin_until("issue window", || i as i64 - done.load(Ordering::Acquire) < a.window as i64)?;
        let req = b.single(OFF_FWD, OFF_FWD, a.bytes, None);
        let t0 = Instant::now();
        b.submit(req, &done, &err)?;
        let dt = t0.elapsed().as_nanos() as u64;
        if i >= a.warmup {
            samples.push(dt);
        }
    }
    spin_until("issue drain", || done.load(Ordering::Acquire) >= total as i64)?;
    let ms = t_all.elapsed().as_secs_f64() * 1e3;
    if err.load(Ordering::Acquire) != 0 {
        bail!("transfer errors: {}", err.load(Ordering::Acquire));
    }
    b.dump(&samples)?;
    b.emit("issue", a.bytes, a.iters, a.iters, ms, &samples, 0, 0.0, 0.0, 0.0, "");
    Ok(())
}

fn mode_putc(b: &Bench) -> Result<()> {
    let a = &b.args;
    let done = Arc::new(AtomicI64::new(0));
    let err = Arc::new(AtomicI64::new(0));
    let total = a.warmup + a.iters;
    let mut samples = Vec::with_capacity(a.iters as usize);
    let t_all = Instant::now();
    for i in 0..total {
        let req = b.single(OFF_FWD, OFF_FWD, a.bytes, None);
        let t0 = Instant::now();
        b.submit(req, &done, &err)?;
        spin_until("putc completion", || done.load(Ordering::Acquire) >= i as i64 + 1)?;
        let dt = t0.elapsed().as_nanos() as u64;
        if i >= a.warmup {
            samples.push(dt);
        }
    }
    let ms = t_all.elapsed().as_secs_f64() * 1e3;
    if err.load(Ordering::Acquire) != 0 {
        bail!("transfer errors: {}", err.load(Ordering::Acquire));
    }
    b.dump(&samples)?;
    b.emit("putc", a.bytes, a.iters, a.iters, ms, &samples, 0, 0.0, 0.0, 0.0, "");
    Ok(())
}

/// Immediate-data arrival observer: worker-incremented ImmCounter, or a
/// callback-thread-incremented AtomicI64 (both expose "count >= n").
struct ImmWatch {
    count: Arc<AtomicI64>,
    counter: Option<fabric_lib::api::ImmCounter>,
}
impl ImmWatch {
    fn new(b: &Bench, imm: u32) -> Self {
        if b.args.notify == "counter" {
            // ImmCounter::wait(1) consumes one arrival per call (fetch_sub) --
            // it is a semaphore, so `count` is only a mirror we keep ourselves.
            ImmWatch { count: Arc::new(AtomicI64::new(0)), counter: Some(b.engine.get_imm_counter(imm)) }
        } else {
            let c = Arc::new(AtomicI64::new(0));
            let cc = c.clone();
            b.engine.add_imm_callback(Box::new(move |v| {
                if v == imm {
                    cc.fetch_add(1, Ordering::Release);
                }
                Ok(())
            }));
            ImmWatch { count: c, counter: None }
        }
    }
    /// Wait for the next arrival (one per call).
    fn wait_one(&self, seen: i64) -> Result<()> {
        if let Some(c) = &self.counter {
            // bounded spin: mirror the semaphore with a timeout guard
            let t0 = Instant::now();
            let cnt = self.count.clone();
            // ImmCounter::wait spins unboundedly; guard by racing a timeout thread is
            // overkill -- rely on the responder protocol and the harness timeout.
            c.wait(1);
            cnt.fetch_add(1, Ordering::Release);
            let _ = t0;
            Ok(())
        } else {
            spin_until("imm callback", || self.count.load(Ordering::Acquire) >= seen + 1)
        }
    }
}

/// One rtt pass: initiator writes 8 B + imm REQ, waits for imm RESP; the
/// responder waits for REQ and writes back with RESP. Returns samples (initiator).
fn rtt_pass(b: &Bench, iters: u64, warmup: u64, req_w: &ImmWatch, resp_w: &ImmWatch,
            done: &Arc<AtomicI64>, err: &Arc<AtomicI64>) -> Result<(Vec<u64>, f64)> {
    let a = &b.args;
    let total = iters + warmup;
    let mut samples = Vec::with_capacity(iters as usize);
    let t_all = Instant::now();
    if b.rank == 0 {
        for i in 0..total {
            let req = b.single(OFF_FWD, OFF_FWD, a.bytes, Some(IMM_REQ));
            let t0 = Instant::now();
            b.submit(req, done, err)?;
            resp_w.wait_one(i as i64)?;
            let dt = t0.elapsed().as_nanos() as u64;
            if i >= warmup {
                samples.push(dt);
            }
        }
    } else {
        for i in 0..total {
            req_w.wait_one(i as i64)?;
            spin_ns(a.resp_delay_ns);
            let req = b.single(OFF_REV, OFF_REV, a.bytes, Some(IMM_RESP));
            b.submit(req, done, err)?;
        }
    }
    spin_until("rtt drain", || done.load(Ordering::Acquire) >= total as i64)?;
    Ok((samples, t_all.elapsed().as_secs_f64() * 1e3))
}

fn mode_rtt(b: &Bench) -> Result<()> {
    let a = &b.args;
    let req_w = ImmWatch::new(b, IMM_REQ);
    let resp_w = ImmWatch::new(b, IMM_RESP);
    let done = Arc::new(AtomicI64::new(0));
    let err = Arc::new(AtomicI64::new(0));
    b.sync.barrier("rtt_start")?;
    let (samples, ms) = rtt_pass(b, a.iters, a.warmup, &req_w, &resp_w, &done, &err)?;
    if err.load(Ordering::Acquire) != 0 {
        bail!("transfer errors: {}", err.load(Ordering::Acquire));
    }
    eprintln!("[fabriclib r{}] IMMCOUNT req={} resp={} expected={}", b.rank,
              req_w.count.load(Ordering::Acquire), resp_w.count.load(Ordering::Acquire), a.iters + a.warmup);
    if b.rank == 0 {
        b.dump(&samples)?;
        b.emit("rtt", a.bytes, a.iters, a.iters, ms, &samples, 0, 0.0, 0.0, 0.0, &format!("{}", a.notify));
    }
    Ok(())
}

fn mode_msgrate(b: &Bench) -> Result<()> {
    let a = &b.args;
    let k = a.pages.min(PAGED_MAX / a.bytes.max(1)).max(1);
    let idx = Arc::new((0..k as u32).collect::<Vec<u32>>());
    let done = Arc::new(AtomicI64::new(0));
    let err = Arc::new(AtomicI64::new(0));
    let total = a.warmup + a.iters;
    let mut submitted = 0i64;
    // warmup
    while submitted < a.warmup as i64 {
        spin_until("msgrate window", || submitted - done.load(Ordering::Acquire) < a.outstanding as i64)?;
        b.submit(b.paged(OFF_PAGED, a.bytes, &idx), &done, &err)?;
        submitted += 1;
    }
    spin_until("msgrate warm drain", || done.load(Ordering::Acquire) >= submitted)?;
    let t0 = Instant::now();
    while submitted < total as i64 {
        spin_until("msgrate window", || submitted - done.load(Ordering::Acquire) < a.outstanding as i64)?;
        b.submit(b.paged(OFF_PAGED, a.bytes, &idx), &done, &err)?;
        submitted += 1;
    }
    spin_until("msgrate drain", || done.load(Ordering::Acquire) >= submitted)?;
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    if err.load(Ordering::Acquire) != 0 {
        bail!("transfer errors: {}", err.load(Ordering::Acquire));
    }
    eprintln!("[fabriclib r{}] GEOM pages_per_call={k} outstanding={} wr_chain<=4 signalled=all", b.rank, a.outstanding);
    b.emit("msgrate", a.bytes, a.iters, a.iters * k, ms, &[], 0, 0.0, 0.0, 0.0, &format!("k{k}"));
    Ok(())
}

fn mode_rate(b: &Bench) -> Result<()> {
    let a = &b.args;
    let done = Arc::new(AtomicI64::new(0));
    let err = Arc::new(AtomicI64::new(0));
    let total = a.warmup + a.iters;
    let mut submitted = 0i64;
    while submitted < a.warmup as i64 {
        spin_until("rate window", || submitted - done.load(Ordering::Acquire) < a.window as i64)?;
        b.submit(b.single(OFF_FWD, OFF_FWD, a.bytes, None), &done, &err)?;
        submitted += 1;
    }
    spin_until("rate warm drain", || done.load(Ordering::Acquire) >= submitted)?;
    let t0 = Instant::now();
    while submitted < total as i64 {
        spin_until("rate window", || submitted - done.load(Ordering::Acquire) < a.window as i64)?;
        b.submit(b.single(OFF_FWD, OFF_FWD, a.bytes, None), &done, &err)?;
        submitted += 1;
    }
    spin_until("rate drain", || done.load(Ordering::Acquire) >= submitted)?;
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    if err.load(Ordering::Acquire) != 0 {
        bail!("transfer errors: {}", err.load(Ordering::Acquire));
    }
    b.emit("rate", a.bytes, a.iters, a.iters, ms, &[], 0, 0.0, 0.0, 0.0, &format!("w{}", a.window));
    Ok(())
}

/// Background CPU flood: paged batches, bounded outstanding, optional pacing.
struct BgLoad {
    stop: Arc<AtomicBool>,
    done: Arc<AtomicI64>,     // completed batches (worker-incremented)
    err: Arc<AtomicI64>,
    submitted: Arc<AtomicU64>,
    started: Arc<AtomicBool>, // first batch completed
    handle: Option<thread::JoinHandle<Result<()>>>,
    t0: Instant,
}

fn start_bg(b: &Bench, engine: Arc<TransferEngine>, cpu: u16) -> Result<BgLoad> {
    let a = b.args.clone();
    let k = a.bg_pages.min(BG_MAX / a.bytes.max(1)).max(1);
    let idx = Arc::new((0..k as u32).collect::<Vec<u32>>());
    let stop = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicI64::new(0));
    let err = Arc::new(AtomicI64::new(0));
    let submitted = Arc::new(AtomicU64::new(0));
    let started = Arc::new(AtomicBool::new(false));
    let mr = b.mr;
    let peer = b.peer.clone();
    let (stop2, done2, err2, sub2, started2) = (stop.clone(), done.clone(), err.clone(), submitted.clone(), started.clone());
    let compl_atomic = a.compl == "atomic";
    let handle = thread::Builder::new().name("bgload".into()).spawn(move || -> Result<()> {
        pin_cpus(&[cpu])?;
        let mut n = 0i64;
        while !stop2.load(Ordering::Relaxed) {
            while n - done2.load(Ordering::Acquire) >= a.bg_outstanding as i64 {
                if stop2.load(Ordering::Relaxed) {
                    return Ok(());
                }
                std::hint::spin_loop();
            }
            let req = TransferRequest::Paged(PagedTransferRequest {
                length: a.bytes,
                src_mr: mr,
                src_page_indices: idx.clone(),
                src_stride: a.bytes,
                src_offset: OFF_BG_SRC,
                dst_mr: peer.clone(),
                dst_page_indices: idx.clone(),
                dst_stride: a.bytes,
                dst_offset: OFF_BG_DST,
                imm_data: None,
            });
            if compl_atomic {
                engine.submit_transfer_atomic(req, done2.clone(), err2.clone())?;
            } else {
                let (d, e) = (done2.clone(), err2.clone());
                engine.submit_transfer(req, TransferCallback {
                    on_done: Box::new(move || { d.fetch_add(1, Ordering::Release); Ok(()) }),
                    on_error: Box::new(move |x| { e.fetch_add(1, Ordering::Release); Err(format!("{x:?}")) }),
                })?;
            }
            n += 1;
            sub2.store(n as u64, Ordering::Release);
            if !started2.load(Ordering::Relaxed) && done2.load(Ordering::Acquire) >= 1 {
                started2.store(true, Ordering::Release);
            }
            if a.bg_pace_us > 0 {
                spin_ns(a.bg_pace_us * 1000);
            }
        }
        Ok(())
    })?;
    Ok(BgLoad { stop, done, err, submitted, started, handle: Some(handle), t0: Instant::now() })
}

fn mode_latload(b: &Bench) -> Result<()> {
    let a = &b.args;
    let k = a.bg_pages.min(BG_MAX / a.bytes.max(1)).max(1);
    let req_w = ImmWatch::new(b, IMM_REQ);
    let resp_w = ImmWatch::new(b, IMM_RESP);
    let done = Arc::new(AtomicI64::new(0));
    let err = Arc::new(AtomicI64::new(0));
    let run_bg = a.bg_both || b.rank == 0;
    let bg_cpu = a.bg_cpu.expect("bg cpu resolved in main");
    b.sync.barrier("ll_start")?;
    let bg = if run_bg { Some(start_bg(b, b.engine.clone(), bg_cpu)?) } else { None };
    // SEC43 §1 background-ready handshake: first batch completed, then settle, then barrier
    let t_bg = Instant::now();
    if let Some(bg) = &bg {
        spin_until("BGREADY first batch", || bg.started.load(Ordering::Acquire) || bg.done.load(Ordering::Acquire) >= 1)?;
    }
    let t_ready = t_bg.elapsed().as_secs_f64() * 1e3;
    thread::sleep(Duration::from_millis(a.bg_settle_ms));
    b.sync.barrier("ll_bgready")?;
    eprintln!("[fabriclib r{}] BGREADY ctas={} settle_ms={} t_ready_ms={:.2} bg_pages={k} bg_outstanding={} bg_pace_us={}",
              b.rank, run_bg as u8, a.bg_settle_ms, t_ready, a.bg_outstanding, a.bg_pace_us);
    // SEC43 §2 window
    let p0 = bg.as_ref().map(|g| g.done.load(Ordering::Acquire)).unwrap_or(0);
    let t0 = Instant::now();
    let (samples, ms) = rtt_pass(b, a.probe_iters, a.warmup.min(a.probe_iters / 5), &req_w, &resp_w, &done, &err)?;
    let t1 = t0.elapsed().as_secs_f64();
    let p1 = bg.as_ref().map(|g| g.done.load(Ordering::Acquire)).unwrap_or(0);
    let win_mmps = ((p1 - p0) as f64 * k as f64) / t1 / 1e6;
    // stop background
    let (bg_mmps, bg_total_ms) = if let Some(mut g) = bg {
        g.stop.store(true, Ordering::Release);
        let r = g.handle.take().unwrap().join().map_err(|_| anyhow!("bg thread panicked"))?;
        r?;
        let sub = g.submitted.load(Ordering::Acquire) as i64;
        spin_until("bg drain", || g.done.load(Ordering::Acquire) >= sub)?;
        let ms_bg = g.t0.elapsed().as_secs_f64() * 1e3;
        if g.err.load(Ordering::Acquire) != 0 {
            bail!("bg transfer errors: {}", g.err.load(Ordering::Acquire));
        }
        ((g.done.load(Ordering::Acquire) as f64 * k as f64) / (ms_bg * 1e3), ms_bg)
    } else {
        (0.0, 0.0)
    };
    if err.load(Ordering::Acquire) != 0 {
        bail!("transfer errors: {}", err.load(Ordering::Acquire));
    }
    // exchange windowed rate with the peer
    b.sync.put("ll_win", &format!("{win_mmps:.6}"))?;
    let peer_win: f64 = b.sync.get("ll_win")?.trim().parse().unwrap_or(0.0);
    eprintln!("[fabriclib r{}] WIN bg_win_mmps={win_mmps:.4} peer={peer_win:.4} bg_total_mmps={bg_mmps:.4} bg_ms={bg_total_ms:.1} probe_ms={ms:.1}", b.rank);
    eprintln!("[fabriclib r{}] IMMCOUNT req={} resp={}", b.rank, req_w.count.load(Ordering::Acquire), resp_w.count.load(Ordering::Acquire));
    if b.rank == 0 {
        b.dump(&samples)?;
        b.emit("latload", a.bytes, a.probe_iters, a.probe_iters, ms, &samples, run_bg as u64, bg_mmps, win_mmps, peer_win,
               &format!("{}_bg{}x{}", a.notify, k, a.bg_outstanding));
    }
    Ok(())
}

// --------------------------------------------------------------- main -----
fn main() -> Result<()> {
    let args = parse_args()?;
    let rank: usize = std::env::var("SLURM_PROCID").context("SLURM_PROCID")?.parse()?;
    eprintln!("[fabriclib r{rank}] START mode={} pid={}", args.mode, std::process::id());
    let host = fs::read_to_string("/proc/sys/kernel/hostname")?.trim().to_string();
    let sync = SyncDir::connect(rank, &args.hosts, args.port).context("tcp rendezvous")?;
    eprintln!("[fabriclib r{rank}] SYNC tcp {}:{} ok", args.hosts[0], args.port);

    // topology: the group owning our GPU; the domain named --dev
    let topo = detect_topology()?;
    let group = topo.iter().find(|g| g.cuda_device == args.gpu)
        .ok_or_else(|| anyhow!("cuda:{} not in topology", args.gpu))?;
    let domain = group.domains.iter().find(|d| d.name() == args.dev.as_str())
        .or_else(|| group.domains.first())
        .ok_or_else(|| anyhow!("no RDMA domain for cuda:{}", args.gpu))?
        .clone();
    let cpus = &group.cpus;
    if cpus.len() < 4 {
        bail!("topology group has {} cpus, need >= 4", cpus.len());
    }
    let worker_cpu = args.worker_cpu.unwrap_or(cpus[0]);
    let uvm_cpu = args.uvm_cpu.unwrap_or(cpus[1]);
    let main_cpu = args.main_cpu.unwrap_or(cpus[2]);
    let bg_cpu = args.bg_cpu.unwrap_or(cpus[3]);
    let mut args = args;
    args.bg_cpu = Some(bg_cpu);
    eprintln!("[fabriclib r{rank}] TOPO gpu={} numa={} dev={} link_gbps={} cpus={}..{} n={} worker_cpu={worker_cpu} uvm_cpu={uvm_cpu} main_cpu={main_cpu} bg_cpu={bg_cpu}",
              args.gpu, group.numa, domain.name(), domain.link_speed() / 1_000_000_000,
              cpus[0], cpus[cpus.len() - 1], cpus.len());

    // Pin the process to the group's CPUs before spawning any engine thread so
    // the callback thread inherits a local-NUMA mask; narrow main afterwards.
    let local: Vec<u16> = cpus.iter().copied().filter(|c| *c != worker_cpu && *c != uvm_cpu).collect();
    pin_cpus(&local)?;
    let mut builder = TransferEngineBuilder::default();
    builder.add_gpu_domains(args.gpu, vec![domain], worker_cpu, uvm_cpu);
    let engine = Arc::new(builder.build().context("TransferEngineBuilder::build")?);
    pin_cpus(&[main_cpu])?;
    eprintln!("[fabriclib r{rank}] AFFINITY main_cpu={} (requested {main_cpu}) ndom={}", current_cpu(), engine.num_domains());

    // GPU buffer, seeded fill, registration
    cudaSetDevice(args.gpu as i32)?;
    let buf = CudaDeviceMemory::device(BUF_SIZE)?;
    eprintln!("[fabriclib r{rank}] CUDA buf=0x{:x} size={BUF_SIZE}", buf.ptr().as_ptr() as u64);
    memcpy_h2d(buf.ptr(), &fill_pattern(SEED_BASE + rank as u64, BUF_SIZE))?;
    let (mr, desc) = engine.register_memory_allow_remote(buf.ptr(), BUF_SIZE, Device::Cuda(CudaDeviceId(args.gpu)))?;
    eprintln!("[fabriclib r{rank}] MR registered; exchanging descriptor");
    sync.put("mr", &to_hex(&postcard::to_allocvec(&desc)?))?;
    let peer: MemoryRegionDescriptor = postcard::from_bytes(&from_hex(&sync.get("mr")?)?)?;
    eprintln!("[fabriclib r{rank}] MR local_ptr=0x{:x} peer_ptr=0x{:x} peer_domains={}", desc.ptr, peer.ptr, peer.addr_rkey_list.len());

    let transport = format!("fabriclib_dom{}_{}", engine.num_domains(), args.compl);
    let b = Bench { args: args.clone(), rank, host, engine: engine.clone(), buf, mr, peer, sync, transport };
    eprintln!("[fabriclib r{rank}] PROTO compl={} notify={} rtt=write_imm/{}", args.compl, args.notify,
              if args.notify == "counter" { "imm-counter-spin" } else { "imm-callback-thread" });
    b.sync.barrier("start")?;

    let regions: Vec<(u64, u64, u64)> = match args.mode.as_str() {
        "issue" | "putc" | "rate" => { if rank == 0 { mode_issue_or(&b)?; } vec![(OFF_FWD, OFF_FWD, args.bytes)] }
        "rtt" => { mode_rtt(&b)?; if rank == 0 { vec![(OFF_REV, OFF_REV, args.bytes)] } else { vec![(OFF_FWD, OFF_FWD, args.bytes)] } }
        "msgrate" => {
            if rank == 0 { mode_msgrate(&b)?; }
            let k = args.pages.min(PAGED_MAX / args.bytes.max(1)).max(1);
            vec![(OFF_PAGED, OFF_PAGED, k * args.bytes)]
        }
        "latload" => {
            mode_latload(&b)?;
            let k = args.bg_pages.min(BG_MAX / args.bytes.max(1)).max(1);
            let mut v = if rank == 0 { vec![(OFF_REV, OFF_REV, args.bytes)] } else { vec![(OFF_FWD, OFF_FWD, args.bytes)] };
            if args.bg_both || rank == 1 { v.push((OFF_BG_DST, OFF_BG_SRC, k * args.bytes)); }
            v
        }
        m => bail!("unknown mode {m}"),
    };
    // one-sided modes: the responder only needs to exist until the writer is done
    b.sync.barrier("done")?;
    // check what the PEER wrote into me
    let check: Vec<(u64, u64, u64)> = match args.mode.as_str() {
        "issue" | "putc" | "rate" | "msgrate" => if rank == 1 { regions } else { vec![] },
        _ => regions,
    };
    b.validate(&args.mode, &check)?;
    b.sync.barrier("valid")?;
    engine.stop();
    Ok(())
}

fn mode_issue_or(b: &Bench) -> Result<()> {
    match b.args.mode.as_str() {
        "issue" => mode_issue(b),
        "putc" => mode_putc(b),
        "rate" => mode_rate(b),
        _ => unreachable!(),
    }
}
