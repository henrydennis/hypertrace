//! Zero-dependency pure-Rust HTTP + RFC 6455 WebSocket + SSE Multi-Subscriber Streaming Server!
//!
//! Architecture:
//!   - ONE shared TracerEngine producer thread traces frames once and publishes `Arc<BroadcastFrame>`
//!   - Unlimited simultaneous consumers receive every frame with zero duplicate CPU work:
//!       * `/`          -> Interactive Vector Studio UI (controls, telemetry, live clip recorder)
//!       * `/obs`       -> Clean zero-chrome OBS / VJ Browser Source (supports `?bg=transparent`)
//!       * `/ws`        -> Binary WebSocket stream (Studio + OBS + custom clients)
//!       * `/events`    -> Server-Sent Events (`text/event-stream`) live SVG stream
//!       * `/frame.svg` -> Latest live traced SVG snapshot (`image/svg+xml`)
//!       * `/api/info`  -> Hardware, camera list, active subscriber count, live telemetry JSON

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::camera::{
    camera_auth_status, list_camera_devices, render_demo_frame, FrameSlot, NativeCamera,
};
use crate::curve::CurveMode;
use crate::palette::{ColorStyle, MAX_COLORS};
use crate::simd::PixelFormat;
use crate::svg::RenderMode;
use crate::tracer::{TraceStats, TracerConfig, TracerEngine, VectorCmdFrame};

const UI_HTML: &str = include_str!("ui.html");
const OBS_HTML: &str = include_str!("obs.html");

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceMode {
    NativeCam = 0,
    BrowserCam = 1,
    Demo = 2,
    StaticImage = 3,
    StreamUrl = 4,
}

impl SourceMode {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::BrowserCam,
            2 => Self::Demo,
            3 => Self::StaticImage,
            4 => Self::StreamUrl,
            _ => Self::NativeCam,
        }
    }
}

struct StaticImageBuf {
    rgba: Vec<u8>,
    width: usize,
    height: usize,
    dirty: bool,
}

/// Immutable traced frame shared across all live subscribers (zero-copy `Arc` fanout!).
#[allow(dead_code)]
pub struct BroadcastFrame {
    pub seq: u64,
    pub stats: TraceStats,
    pub mode: SourceMode,
    /// Pre-framed binary WS payload (SVG text): `[0x01][11 x u32 LE telemetry][raw SVG utf-8]`
    pub ws_svg_packet: Option<Vec<u8>>,
    /// Ultra-fast GPU Canvas binary vector packet:
    /// `[0x04][11 x u32 LE telemetry][bg_r, bg_g, bg_b, render_mode: 4 bytes][binary PathCmd stream]`
    pub ws_bin_packet: Option<Vec<u8>>,
    /// Binary vector command stream for CoreGraphics MPEG-TS rasterizer
    pub cmd_frame: Option<VectorCmdFrame>,
}

impl BroadcastFrame {
    #[inline]
    pub fn svg_bytes(&self) -> Option<&[u8]> {
        self.ws_svg_packet.as_deref().map(|p| &p[45..])
    }
}

struct BroadcastHub {
    latest: Mutex<Option<Arc<BroadcastFrame>>>,
    latest_svg: Mutex<Option<Vec<u8>>>,
    notify: Condvar,
    seq: AtomicU64,
    subscribers: AtomicUsize,
    svg_viewers: AtomicUsize,
    bin_viewers: AtomicUsize,
    mpeg_viewers: AtomicUsize,
    want_svg_once: AtomicBool,
}

impl BroadcastHub {
    fn new() -> Self {
        Self {
            latest: Mutex::new(None),
            latest_svg: Mutex::new(None),
            notify: Condvar::new(),
            seq: AtomicU64::new(0),
            subscribers: AtomicUsize::new(0),
            svg_viewers: AtomicUsize::new(0),
            bin_viewers: AtomicUsize::new(0),
            mpeg_viewers: AtomicUsize::new(0),
            want_svg_once: AtomicBool::new(false),
        }
    }

    fn write_header(out: &mut Vec<u8>, kind: u8, stats: TraceStats, mode: SourceMode) {
        out.push(kind);
        for val in [
            stats.width as u32,
            stats.height as u32,
            stats.preprocess_us,
            stats.palette_us,
            stats.quantize_us,
            stats.contour_us,
            stats.curve_svg_us,
            stats.total_us,
            stats.num_contours as u32,
            stats.num_nodes as u32,
            mode as u32,
        ] {
            out.extend_from_slice(&val.to_le_bytes());
        }
    }

    fn publish(
        &self,
        stats: TraceStats,
        mode: SourceMode,
        svg_bytes: Option<&[u8]>,
        cmd_frame: Option<VectorCmdFrame>,
        build_bin_packet: bool,
    ) {
        let seq = self.seq.fetch_add(1, Ordering::AcqRel) + 1;

        let ws_svg_packet = svg_bytes.map(|svg| {
            let mut pkt = Vec::with_capacity(45 + svg.len());
            Self::write_header(&mut pkt, 0x01, stats, mode);
            pkt.extend_from_slice(svg);
            pkt
        });

        if let Some(svg) = svg_bytes {
            let mut g = self.latest_svg.lock().unwrap();
            *g = Some(svg.to_vec());
        }

        let ws_bin_packet = if build_bin_packet {
            cmd_frame.as_ref().map(|cf| {
                let mut pkt = Vec::with_capacity(49 + cf.cmds.len());
                Self::write_header(&mut pkt, 0x04, stats, mode);
                pkt.push(cf.bg_rgb.r);
                pkt.push(cf.bg_rgb.g);
                pkt.push(cf.bg_rgb.b);
                pkt.push(cf.render_mode as u8);
                pkt.extend_from_slice(&cf.cmds);
                pkt
            })
        } else {
            None
        };

        let frame = Arc::new(BroadcastFrame {
            seq,
            stats,
            mode,
            ws_svg_packet,
            ws_bin_packet,
            cmd_frame,
        });
        {
            let mut guard = self.latest.lock().unwrap();
            *guard = Some(frame);
        }
        self.notify.notify_all();
    }

    fn latest_frame(&self) -> Option<Arc<BroadcastFrame>> {
        self.latest.lock().unwrap().clone()
    }

    fn request_svg_snapshot(&self, timeout: Duration) -> Option<Vec<u8>> {
        let start_seq = self.seq.load(Ordering::Acquire);
        self.want_svg_once.store(true, Ordering::Release);
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(f) = self.wait_next(start_seq, Duration::from_millis(80)) {
                if let Some(svg) = f.svg_bytes() {
                    return Some(svg.to_vec());
                }
            }
            if Instant::now() >= deadline {
                return self.latest_svg.lock().unwrap().clone();
            }
        }
    }

    fn wait_next(&self, last_seq: u64, timeout: Duration) -> Option<Arc<BroadcastFrame>> {
        let mut guard = self.latest.lock().unwrap();
        let need_wait = match &*guard {
            Some(f) => f.seq <= last_seq,
            None => true,
        };
        if need_wait {
            let (g, _) = self.notify.wait_timeout(guard, timeout).unwrap();
            guard = g;
        }
        match &*guard {
            Some(f) if f.seq > last_seq => Some(Arc::clone(f)),
            _ => None,
        }
    }
}

struct ServerShared {
    config: Mutex<TracerConfig>,
    config_ver: AtomicU64,
    source_mode: AtomicU8,
    paused: AtomicBool,
    native_slot: Arc<FrameSlot>,
    browser_slot: Arc<FrameSlot>,
    stream_slot: Arc<FrameSlot>,
    static_img: Mutex<StaticImageBuf>,
    camera_status: Mutex<String>,
    stream_url: Mutex<Option<String>>,
    native_cam: Mutex<Option<NativeCamera>>,
    active_device: Mutex<i32>,
    hub: BroadcastHub,
    num_threads: usize,
}

impl ServerShared {
    fn try_start_native_camera(&self, device_idx: i32) {
        let mut cam_guard = self.native_cam.lock().unwrap();
        *cam_guard = None;
        *self.active_device.lock().unwrap() = device_idx;

        // Request 1920x1080 Full HD native capture (automatically falls back to 1280x720 if unsupported)
        match NativeCamera::start(device_idx, 2, Arc::clone(&self.native_slot)) {
            Ok(cam) => {
                *cam_guard = Some(cam);
                let devices = list_camera_devices();
                let name = devices
                    .get(device_idx as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("Camera #{}", device_idx));
                *self.camera_status.lock().unwrap() = format!("native_ok:{}", name);
            }
            Err(e) => {
                *self.camera_status.lock().unwrap() = format!("native_err:{}", e);
            }
        }
    }

    fn stop_native_camera(&self) {
        let mut cam_guard = self.native_cam.lock().unwrap();
        *cam_guard = None;
    }
}

pub fn run_studio_server(
    port: u16,
    initial_cfg: TracerConfig,
    start_demo: bool,
    stream_input: Option<String>,
    device_idx: i32,
    num_threads: usize,
    auto_open: bool,
) -> Result<(), String> {
    let addr = format!("127.0.0.1:{}", port);
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("Failed to bind {}: {}", addr, e))?;

    let devices = list_camera_devices();
    let auth = camera_auth_status();
    let initial_mode = if stream_input.is_some() {
        SourceMode::StreamUrl as u8
    } else if start_demo {
        SourceMode::Demo as u8
    } else {
        SourceMode::NativeCam as u8
    };

    let shared = Arc::new(ServerShared {
        config: Mutex::new(initial_cfg),
        config_ver: AtomicU64::new(1),
        source_mode: AtomicU8::new(initial_mode),
        paused: AtomicBool::new(false),
        native_slot: FrameSlot::new(),
        browser_slot: FrameSlot::new(),
        stream_slot: FrameSlot::new(),
        static_img: Mutex::new(StaticImageBuf {
            rgba: Vec::new(),
            width: 0,
            height: 0,
            dirty: false,
        }),
        camera_status: Mutex::new("initializing".to_string()),
        stream_url: Mutex::new(stream_input.clone()),
        native_cam: Mutex::new(None),
        active_device: Mutex::new(device_idx),
        hub: BroadcastHub::new(),
        num_threads,
    });

    if let Some(url) = stream_input {
        *shared.camera_status.lock().unwrap() = format!("stream:{}", url);
        let slot_c = Arc::clone(&shared.stream_slot);
        let url_c = url.clone();
        thread::Builder::new()
            .name("ht-stream-in".into())
            .spawn(move || stream_ingest_loop(url_c, slot_c))
            .expect("failed to spawn stream ingest thread");
        println!("[stream-in] Pulling live stream: {}", url);
    } else if !start_demo {
        shared.try_start_native_camera(device_idx);
        let status = shared.camera_status.lock().unwrap().clone();
        if status.starts_with("native_err:") {
            eprintln!("[camera] {}", &status["native_err:".len()..]);
            eprintln!("[camera] Falling back to Demo mode — click 'Browser Cam' in Studio UI anytime!");
            shared
                .source_mode
                .store(SourceMode::Demo as u8, Ordering::Release);
        } else {
            println!("[camera] Active: {}", &status["native_ok:".len()..]);
        }
    } else {
        *shared.camera_status.lock().unwrap() = "demo".to_string();
    }

    // Spawn the SINGLE shared high-speed TracerEngine producer thread!
    // Traces every frame ONCE and fans out zero-copy Arc<BroadcastFrame> to Studio, OBS, SSE, and /frame.svg!
    {
        let prod_shared = Arc::clone(&shared);
        thread::Builder::new()
            .name("ht-producer".into())
            .spawn(move || producer_loop(prod_shared))
            .expect("failed to spawn tracer producer thread");
    }

    let url = format!("http://127.0.0.1:{}", port);
    println!();
    println!("  ⚡ HYPERTRACE — Real-Time Vector Studio & Multi-Client Streamer");
    println!("  ─────────────────────────────────────────────────────────────────");
    println!("  Studio UI      : {}", url);
    println!("  OBS Source     : {}/obs  (add ?bg=transparent for chroma-free overlay)", url);
    println!("  MPEG-TS H.264  : {}/stream.ts  (open in VLC / ffplay / OBS Media Source!)", url);
    println!("  Live SVG Frame : {}/frame.svg", url);
    println!("  SSE SVG Stream : {}/events", url);
    println!("  CPU Threads    : {} (ARM64 NEON Mega-Fused L1 Pipeline)", num_threads);
    println!(
        "  Cameras        : {} (macOS auth: {})",
        if devices.is_empty() {
            "None detected".to_string()
        } else {
            devices.join(", ")
        },
        match auth {
            3 => "Authorized",
            0 => "NotDetermined",
            1 => "Restricted",
            _ => "Denied",
        }
    );
    println!("  Press Ctrl+C to stop.");
    println!();

    if auto_open {
        let _ = &url;
        #[cfg(target_os = "macos")]
        {
            let _ = std::process::Command::new("open").arg(&url).spawn();
        }
    }

    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let shared_c = Arc::clone(&shared);
        thread::spawn(move || {
            let _ = handle_connection(stream, shared_c);
        });
    }
    Ok(())
}

fn stream_ingest_loop(url: String, slot: Arc<FrameSlot>) {
    // Ingest streams at crisp 1280x720 HD, paced at 1.0x real-time (`-re`) for HLS/HTTP/file inputs
    // so HLS segments play smoothly at 30fps instead of bursting 180 frames and stalling 5 seconds!
    let (w, h) = (1280usize, 720usize);
    let mut raw = vec![0u8; w * h * 4];
    let lower = url.to_ascii_lowercase();
    let is_push_protocol = lower.starts_with("rtsp://")
        || lower.starts_with("udp://")
        || lower.starts_with("srt://")
        || lower.starts_with("rtmp://");
    loop {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-hide_banner", "-v", "error"]);
        if url.contains("://") {
            cmd.args([
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_delay_max",
                "2",
            ]);
            if !is_push_protocol {
                cmd.arg("-re");
            }
        } else {
            cmd.args(["-stream_loop", "-1", "-re"]);
        }
        cmd.args([
            "-i",
            &url,
            "-vf",
            "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

        if let Ok(mut child) = cmd.spawn() {
            if let Some(mut stdout) = child.stdout.take() {
                while stdout.read_exact(&mut raw).is_ok() {
                    slot.push_raw(&raw, w, h, w * 4, PixelFormat::Rgba);
                }
            }
            let _ = child.wait();
        }
        thread::sleep(Duration::from_secs(1));
    }
}

fn producer_loop(shared: Arc<ServerShared>) {
    let mut engine = TracerEngine::new(shared.num_threads);
    let mut frame_buf = Vec::with_capacity(1920 * 1080 * 4);
    let mut demo_buf = vec![0u8; 1280 * 720 * 4];
    let mut last_native_seq = 0u64;
    let mut last_browser_seq = 0u64;
    let mut last_stream_seq = 0u64;
    let mut last_cfg_ver = 0u64;
    let start_time = Instant::now();

    loop {
        if shared.paused.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(20));
            continue;
        }

        // If nobody is connected and we've already published at least 1 frame (for /frame.svg),
        // pace gently at ~15fps to save battery until a client connects!
        let has_subs = shared.hub.subscribers.load(Ordering::Acquire) > 0;
        let want_once = shared.hub.want_svg_once.swap(false, Ordering::AcqRel);
        let need_svg = want_once
            || shared.hub.svg_viewers.load(Ordering::Acquire) > 0
            || shared.hub.seq.load(Ordering::Acquire) == 0;
        let need_bin = shared.hub.bin_viewers.load(Ordering::Acquire) > 0;
        let need_cmds = need_bin || shared.hub.mpeg_viewers.load(Ordering::Acquire) > 0;
        let cfg = *shared.config.lock().unwrap();
        let cfg_ver = shared.config_ver.load(Ordering::Acquire);
        let cfg_changed = cfg_ver != last_cfg_ver;
        let mode = SourceMode::from_u8(shared.source_mode.load(Ordering::Acquire));

        let traced_stats: Option<TraceStats> = match mode {
            SourceMode::StreamUrl => {
                if let Some((w, h, stride, fmt, seq)) = shared.stream_slot.wait_latest(
                    last_stream_seq,
                    Duration::from_millis(40),
                    &mut frame_buf,
                ) {
                    last_stream_seq = seq;
                    let mut scfg = cfg;
                    scfg.mirror = false;
                    Some(engine.trace_frame_ex(
                        &frame_buf,
                        w,
                        h,
                        stride,
                        fmt,
                        &scfg,
                        need_svg,
                        need_cmds,
                    ))
                } else {
                    None
                }
            }
            SourceMode::NativeCam => {
                if let Some((w, h, stride, fmt, seq)) = shared.native_slot.wait_latest(
                    last_native_seq,
                    Duration::from_millis(40),
                    &mut frame_buf,
                ) {
                    last_native_seq = seq;
                    Some(engine.trace_frame_ex(
                        &frame_buf,
                        w,
                        h,
                        stride,
                        fmt,
                        &cfg,
                        need_svg,
                        need_cmds,
                    ))
                } else {
                    None
                }
            }
            SourceMode::BrowserCam => {
                if let Some((w, h, stride, fmt, seq)) = shared.browser_slot.wait_latest(
                    last_browser_seq,
                    Duration::from_millis(40),
                    &mut frame_buf,
                ) {
                    last_browser_seq = seq;
                    Some(engine.trace_frame_ex(
                        &frame_buf,
                        w,
                        h,
                        stride,
                        fmt,
                        &cfg,
                        need_svg,
                        need_cmds,
                    ))
                } else {
                    None
                }
            }
            SourceMode::Demo => {
                if !has_subs && shared.hub.seq.load(Ordering::Acquire) > 0 {
                    thread::sleep(Duration::from_millis(60));
                } else {
                    thread::sleep(Duration::from_millis(14));
                }
                let t = start_time.elapsed().as_secs_f32();
                render_demo_frame(&mut demo_buf, 1280, 720, t);
                let mut demo_cfg = cfg;
                demo_cfg.mirror = false;
                Some(engine.trace_frame_ex(
                    &demo_buf,
                    1280,
                    720,
                    1280 * 4,
                    PixelFormat::Rgba,
                    &demo_cfg,
                    need_svg,
                    need_cmds,
                ))
            }
            SourceMode::StaticImage => {
                let mut should_trace = false;
                let (mut sw, mut sh) = (0usize, 0usize);
                {
                    let mut st = shared.static_img.lock().unwrap();
                    if !st.rgba.is_empty() && (st.dirty || cfg_changed || want_once) {
                        frame_buf.clear();
                        frame_buf.extend_from_slice(&st.rgba);
                        sw = st.width;
                        sh = st.height;
                        st.dirty = false;
                        should_trace = true;
                    }
                }
                if should_trace && sw > 0 && sh > 0 {
                    let mut img_cfg = cfg;
                    img_cfg.mirror = false;
                    img_cfg.temporal_smooth = false;
                    engine.reset_temporal();
                    Some(engine.trace_frame_ex(
                        &frame_buf,
                        sw,
                        sh,
                        sw * 4,
                        PixelFormat::Rgba,
                        &img_cfg,
                        true,
                        need_cmds,
                    ))
                } else {
                    thread::sleep(Duration::from_millis(20));
                    None
                }
            }
        };

        last_cfg_ver = cfg_ver;

        if let Some(st) = traced_stats {
            let emit_svg_now = need_svg || mode == SourceMode::StaticImage;
            let svg_opt = if emit_svg_now {
                Some(engine.svg_buf.as_slice())
            } else {
                None
            };
            let cmd_opt = if need_cmds {
                Some(engine.last_cmd_frame.clone())
            } else {
                None
            };
            shared.hub.publish(st, mode, svg_opt, cmd_opt, need_bin);
        }
    }
}

fn handle_connection(mut stream: TcpStream, shared: Arc<ServerShared>) -> std::io::Result<()> {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));

    let mut req_buf = [0u8; 4096];
    let n = stream.read(&mut req_buf)?;
    if n == 0 {
        return Ok(());
    }
    let req = String::from_utf8_lossy(&req_buf[..n]);
    let first_line = req.lines().next().unwrap_or("");
    let full_path = first_line.split_whitespace().nth(1).unwrap_or("/");
    let (path, query) = full_path.split_once('?').unwrap_or((full_path, ""));

    // WebSocket upgrade
    let mut ws_key: Option<String> = None;
    for line in req.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("Sec-WebSocket-Key") {
                ws_key = Some(v.trim().to_string());
            }
        }
    }

    if path == "/ws" {
        if let Some(key) = ws_key {
            let accept = ws_accept_key(&key);
            let resp = format!(
                "HTTP/1.1 101 Switching Protocols\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Accept: {}\r\n\r\n",
                accept
            );
            stream.write_all(resp.as_bytes())?;
            stream.flush()?;
            let prefer_bin = query.contains("fmt=bin");
            return handle_websocket(stream, shared, prefer_bin);
        }
    }

    // OBS / VJ clean full-bleed Browser Source
    if path == "/obs" {
        if !query.is_empty() {
            apply_cfg_params(query, &shared);
        }
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            OBS_HTML.len()
        );
        stream.write_all(resp.as_bytes())?;
        stream.write_all(OBS_HTML.as_bytes())?;
        return Ok(());
    }

    // Latest traced live SVG frame over plain HTTP (requests fresh SVG snapshot on-demand if in GPU binary mode!)
    if path == "/frame.svg" {
        let svg: Vec<u8> = match shared.hub.latest_frame().and_then(|f| f.svg_bytes().map(|b| b.to_vec())) {
            Some(v) => v,
            None => shared
                .hub
                .request_svg_snapshot(Duration::from_millis(500))
                .unwrap_or_else(|| {
                    b"<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 640 360\"></svg>".to_vec()
                }),
        };
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: image/svg+xml; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            svg.len()
        );
        stream.write_all(resp.as_bytes())?;
        stream.write_all(&svg)?;
        return Ok(());
    }

    // Live audio stream passthrough for `--input <URL/VIDEO>` (MP3 over HTTP for native <audio> tag!)
    if path == "/audio.mp3" {
        return handle_audio_stream(stream, shared);
    }

    // Live Hardware-Encoded MPEG-TS (video/mp2t, H.264 VideoToolbox) stream for VLC / ffplay / OBS Media Source!
    if path == "/stream.ts" {
        return handle_mpegts_stream(stream, query, shared);
    }

    // Server-Sent Events (SSE) live SVG stream for lightweight browser/script subscribers
    if path == "/events" {
        return handle_sse_stream(stream, shared);
    }

    if path == "/api/info" {
        let devices = list_camera_devices();
        let cam_status = shared.camera_status.lock().unwrap().clone();
        let mode = shared.source_mode.load(Ordering::Acquire);
        let subs = shared.hub.subscribers.load(Ordering::Acquire);
        let has_audio = shared.stream_url.lock().unwrap().is_some();
        let cfg = *shared.config.lock().unwrap();
        let dev_json: Vec<String> = devices
            .iter()
            .map(|d| format!("\"{}\"", d.replace('"', "\\\"")))
            .collect();
        let body = format!(
            "{{\"threads\":{},\"arch\":\"{}\",\"mode\":{},\"subscribers\":{},\"has_audio\":{},\"camera_status\":\"{}\",\"devices\":[{}],\"cfg\":{{\"width\":{},\"colors\":{},\"eps\":{:.2},\"prune\":{},\"smooth\":{},\"blur\":{},\"min_area\":{},\"corner\":{:.0},\"style\":{},\"render\":{},\"curve\":{},\"despeckle\":{},\"temporal\":{},\"mirror\":{},\"gradients\":{},\"compact_coords\":{}}}}}",
            shared.num_threads,
            std::env::consts::ARCH,
            mode,
            subs,
            has_audio,
            cam_status.replace('"', "\\\""),
            dev_json.join(","),
            cfg.target_width,
            cfg.num_colors,
            cfg.simplify_eps,
            cfg.blob_prune,
            cfg.smooth_passes,
            cfg.blur_passes,
            cfg.min_area_px,
            cfg.corner_deg,
            cfg.color_style as u8,
            cfg.render_mode as u8,
            cfg.curve_mode as u8,
            cfg.despeckle,
            cfg.temporal_smooth,
            cfg.mirror,
            cfg.gradients,
            cfg.integer_coords
        );
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(resp.as_bytes())?;
        stream.write_all(body.as_bytes())?;
        return Ok(());
    }

    // Serve main interactive Vector Studio UI
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        UI_HTML.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.write_all(UI_HTML.as_bytes())?;
    Ok(())
}

fn handle_mpegts_stream(
    mut stream: TcpStream,
    query: &str,
    shared: Arc<ServerShared>,
) -> std::io::Result<()> {
    let mut out_w: usize = 1920;
    let mut out_h: usize = 1080;
    let mut fps: u32 = 30;
    let mut bitrate = "8M".to_string();

    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            match k {
                "w" | "width" => {
                    if let Ok(x) = v.parse::<usize>() {
                        out_w = (x.clamp(160, 3840) & !1).max(2);
                    }
                }
                "h" | "height" => {
                    if let Ok(x) = v.parse::<usize>() {
                        out_h = (x.clamp(90, 2160) & !1).max(2);
                    }
                }
                "fps" => {
                    if let Ok(x) = v.parse::<u32>() {
                        fps = x.clamp(5, 60);
                    }
                }
                "bitrate" => {
                    if !v.is_empty() && v.len() <= 12 {
                        bitrate = v.to_string();
                    }
                }
                _ => {}
            }
        }
    }

    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: video/mp2t\r\n\
               Cache-Control: no-store\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()?;

    let size_str = format!("{}x{}", out_w, out_h);
    let fps_str = fps.to_string();
    let gop_str = fps.to_string();

    let mut enc = Command::new("ffmpeg");
    enc.args([
        "-hide_banner",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgra",
        "-s",
        &size_str,
        "-r",
        &fps_str,
        "-i",
        "pipe:0",
    ]);
    #[cfg(target_os = "macos")]
    enc.args([
        "-c:v",
        "h264_videotoolbox",
        "-b:v",
        &bitrate,
        "-g",
        &gop_str,
        "-bf",
        "0",
        "-realtime",
        "1",
        "-pix_fmt",
        "yuv420p",
    ]);
    #[cfg(not(target_os = "macos"))]
    enc.args([
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "zerolatency",
        "-b:v",
        &bitrate,
        "-g",
        &gop_str,
        "-bf",
        "0",
        "-pix_fmt",
        "yuv420p",
    ]);
    enc.args([
        "-f",
        "mpegts",
        "-mpegts_flags",
        "+resend_headers+initial_discontinuity",
        "-flush_packets",
        "1",
        "pipe:1",
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::null());

    let Ok(mut child) = enc.spawn() else {
        return Ok(());
    };
    let mut enc_in = child.stdin.take().unwrap();
    let mut enc_out = child.stdout.take().unwrap();

    shared.hub.subscribers.fetch_add(1, Ordering::AcqRel);
    shared.hub.mpeg_viewers.fetch_add(1, Ordering::AcqRel);

    let alive = Arc::new(AtomicBool::new(true));
    let alive_r = Arc::clone(&alive);

    // Reader thread pipes 188-byte MPEG-TS packets from VideoToolbox straight to HTTP client socket!
    let mut sock_w = stream.try_clone()?;
    let ts_reader = thread::spawn(move || {
        let mut ts_buf = [0u8; 188 * 32]; // 6016-byte aligned MPEG-TS chunks
        while alive_r.load(Ordering::Acquire) {
            match enc_out.read(&mut ts_buf) {
                Ok(0) => break,
                Ok(n) => {
                    if sock_w.write_all(&ts_buf[..n]).is_err() {
                        alive_r.store(false, Ordering::Release);
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        alive_r.store(false, Ordering::Release);
    });

    // Producer loop rasterizes live BroadcastFrame vectors via CoreGraphics -> ffmpeg stdin
    let mut bgra = vec![0u8; out_w * out_h * 4];
    let mut last_seq = 0u64;
    let frame_period = Duration::from_secs_f64(1.0 / fps as f64);

    while alive.load(Ordering::Acquire) {
        if let Some(frame) = shared.hub.wait_next(last_seq, frame_period) {
            last_seq = frame.seq;
            if let Some(cmd_frame) = &frame.cmd_frame {
                if cmd_frame.rasterize_bgra(out_w, out_h, &mut bgra).is_ok() {
                    if enc_in.write_all(&bgra).is_err() {
                        alive.store(false, Ordering::Release);
                        break;
                    }
                }
            }
        }
    }

    drop(enc_in);
    let _ = child.kill();
    let _ = child.wait();
    let _ = ts_reader.join();

    shared.hub.mpeg_viewers.fetch_sub(1, Ordering::AcqRel);
    shared.hub.subscribers.fetch_sub(1, Ordering::AcqRel);
    Ok(())
}

fn handle_audio_stream(mut stream: TcpStream, shared: Arc<ServerShared>) -> std::io::Result<()> {
    let url = { shared.stream_url.lock().unwrap().clone() };
    let Some(url) = url else {
        let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        stream.write_all(resp.as_bytes())?;
        return Ok(());
    };

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-v", "error"]);
    if url.contains("://") {
        cmd.args([
            "-reconnect",
            "1",
            "-reconnect_streamed",
            "1",
            "-reconnect_delay_max",
            "2",
        ]);
    } else {
        cmd.args(["-stream_loop", "-1", "-re"]);
    }
    cmd.args([
        "-i",
        &url,
        "-vn",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "128k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-f",
        "mp3",
        "-flush_packets",
        "1",
        "pipe:1",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::null());

    let Ok(mut child) = cmd.spawn() else {
        let resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        stream.write_all(resp.as_bytes())?;
        return Ok(());
    };
    let mut out = child.stdout.take().unwrap();

    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: audio/mpeg\r\n\
               Cache-Control: no-store\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()?;

    let mut buf = [0u8; 4096];
    loop {
        match out.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if stream.write_all(&buf[..n]).is_err() {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    Ok(())
}

fn handle_sse_stream(mut stream: TcpStream, shared: Arc<ServerShared>) -> std::io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream\r\n\
               Cache-Control: no-cache\r\n\
               Connection: keep-alive\r\n\
               Access-Control-Allow-Origin: *\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()?;

    shared.hub.subscribers.fetch_add(1, Ordering::AcqRel);
    shared.hub.svg_viewers.fetch_add(1, Ordering::AcqRel);
    let mut last_seq = 0u64;
    let mut buf = Vec::with_capacity(65536);

    loop {
        if let Some(frame) = shared.hub.wait_next(last_seq, Duration::from_secs(2)) {
            last_seq = frame.seq;
            if let Some(svg) = frame.svg_bytes() {
                buf.clear();
                buf.extend_from_slice(b"data: ");
                buf.extend_from_slice(svg);
                buf.extend_from_slice(b"\n\n");
                if stream.write_all(&buf).is_err() {
                    break;
                }
            }
        } else if stream.write_all(b": keepalive\n\n").is_err() {
            break;
        }
    }

    shared.hub.svg_viewers.fetch_sub(1, Ordering::AcqRel);
    shared.hub.subscribers.fetch_sub(1, Ordering::AcqRel);
    Ok(())
}

fn handle_websocket(
    stream: TcpStream,
    shared: Arc<ServerShared>,
    prefer_bin: bool,
) -> std::io::Result<()> {
    let mut reader_stream = stream.try_clone()?;
    let writer_stream = Arc::new(Mutex::new(stream));
    let alive = Arc::new(AtomicBool::new(true));
    let use_bin = Arc::new(AtomicBool::new(prefer_bin));
    // Client-driven credit flow control: browser sends "ack" after painting each frame,
    // preventing WebSocket flooding & UI freezes on heavy 1080p frames while always sending the LATEST frame!
    let ack_gate = Arc::new((Mutex::new(true), Condvar::new()));
    let client_uses_ack = Arc::new(AtomicBool::new(false));

    shared.hub.subscribers.fetch_add(1, Ordering::AcqRel);
    if prefer_bin {
        shared.hub.bin_viewers.fetch_add(1, Ordering::AcqRel);
    } else {
        shared.hub.svg_viewers.fetch_add(1, Ordering::AcqRel);
    }

    // Send initial status + latest frame immediately if available
    {
        let status = shared.camera_status.lock().unwrap().clone();
        let mode = shared.source_mode.load(Ordering::Acquire);
        let msg = format!("status:mode={}|cam={}", mode, status);
        let mut w = writer_stream.lock().unwrap();
        let _ = ws_send_frame(&mut *w, 0x1, msg.as_bytes());
        if let Some(latest) = shared.hub.latest_frame() {
            let pkt = if prefer_bin {
                latest.ws_bin_packet.as_deref()
            } else {
                latest.ws_svg_packet.as_deref()
            };
            if let Some(p) = pkt {
                let _ = ws_send_frame(&mut *w, 0x2, p);
            }
        }
    }

    let shared_r = Arc::clone(&shared);
    let alive_r = Arc::clone(&alive);
    let use_bin_r = Arc::clone(&use_bin);
    let ack_gate_r = Arc::clone(&ack_gate);
    let client_uses_ack_r = Arc::clone(&client_uses_ack);
    let writer_r = Arc::clone(&writer_stream);
    let reader_handle = thread::spawn(move || {
        let _ = reader_stream.set_read_timeout(Some(Duration::from_millis(200)));
        let mut payload = Vec::with_capacity(1920 * 1080 * 4 + 32);
        while alive_r.load(Ordering::Acquire) {
            match ws_read_frame(&mut reader_stream, &mut payload) {
                Ok(Some((opcode, _len))) => match opcode {
                    0x1 => {
                        if let Ok(cmd) = std::str::from_utf8(&payload) {
                            if cmd == "ack" {
                                client_uses_ack_r.store(true, Ordering::Release);
                                let mut ready = ack_gate_r.0.lock().unwrap();
                                *ready = true;
                                ack_gate_r.1.notify_one();
                            } else if let Some(fmt) = cmd.strip_prefix("wsfmt:") {
                                let want_bin = fmt == "bin";
                                let prev = use_bin_r.swap(want_bin, Ordering::AcqRel);
                                if prev != want_bin {
                                    if want_bin {
                                        shared_r.hub.bin_viewers.fetch_add(1, Ordering::AcqRel);
                                        shared_r.hub.svg_viewers.fetch_sub(1, Ordering::AcqRel);
                                    } else {
                                        shared_r.hub.svg_viewers.fetch_add(1, Ordering::AcqRel);
                                        shared_r.hub.bin_viewers.fetch_sub(1, Ordering::AcqRel);
                                    }
                                }
                                let mut ready = ack_gate_r.0.lock().unwrap();
                                *ready = true;
                                ack_gate_r.1.notify_one();
                            } else {
                                handle_text_command(cmd, &shared_r, &writer_r);
                            }
                        }
                    }
                    0x2 => {
                        if payload.len() >= 9 {
                            let kind = payload[0];
                            let w = u32::from_le_bytes(payload[1..5].try_into().unwrap()) as usize;
                            let h = u32::from_le_bytes(payload[5..9].try_into().unwrap()) as usize;
                            let rgba = &payload[9..];
                            if w > 0 && h > 0 && rgba.len() >= w * h * 4 {
                                if kind == 0x02 {
                                    shared_r.source_mode.store(
                                        SourceMode::BrowserCam as u8,
                                        Ordering::Release,
                                    );
                                    shared_r.browser_slot.push_raw(
                                        rgba,
                                        w,
                                        h,
                                        w * 4,
                                        PixelFormat::Rgba,
                                    );
                                } else if kind == 0x03 {
                                    {
                                        let mut st = shared_r.static_img.lock().unwrap();
                                        st.rgba.clear();
                                        st.rgba.extend_from_slice(&rgba[..w * h * 4]);
                                        st.width = w;
                                        st.height = h;
                                        st.dirty = true;
                                    }
                                    shared_r.source_mode.store(
                                        SourceMode::StaticImage as u8,
                                        Ordering::Release,
                                    );
                                }
                            }
                        }
                    }
                    0x8 => {
                        alive_r.store(false, Ordering::Release);
                        ack_gate_r.1.notify_all();
                        break;
                    }
                    0x9 => {
                        if let Ok(mut w) = writer_r.lock() {
                            let _ = ws_send_frame(&mut *w, 0xA, &payload);
                        }
                    }
                    _ => {}
                },
                Ok(None) => {}
                Err(_) => {
                    alive_r.store(false, Ordering::Release);
                    ack_gate_r.1.notify_all();
                    break;
                }
            }
        }
    });

    // Zero-copy, credit-paced subscriber broadcast loop (always sends the VERY LATEST frame!)
    let mut last_seq = shared
        .hub
        .latest_frame()
        .map(|f| f.seq)
        .unwrap_or(0);

    while alive.load(Ordering::Acquire) {
        // If this browser uses credit acks, wait until it finishes painting the previous frame
        // (with a 250ms safety timeout so a dropped ack can never deadlock the stream!)
        if client_uses_ack.load(Ordering::Acquire) {
            let mut ready = ack_gate.0.lock().unwrap();
            if !*ready && alive.load(Ordering::Acquire) {
                let (g, _) = ack_gate
                    .1
                    .wait_timeout(ready, Duration::from_millis(250))
                    .unwrap();
                ready = g;
            }
            if !alive.load(Ordering::Acquire) {
                break;
            }
            *ready = false;
        }

        if let Some(frame) = shared.hub.wait_next(last_seq, Duration::from_millis(100)) {
            last_seq = frame.seq;
            let want_bin = use_bin.load(Ordering::Acquire);
            let pkt = if want_bin {
                frame.ws_bin_packet.as_deref()
            } else {
                frame.ws_svg_packet.as_deref()
            };
            if let Some(p) = pkt {
                let send_res = {
                    let mut w = writer_stream.lock().unwrap();
                    ws_send_frame(&mut *w, 0x2, p)
                };
                if send_res.is_err() {
                    alive.store(false, Ordering::Release);
                    break;
                }
            } else {
                // Packet wasn't built for this mode yet; restore credit so we don't wait 250ms
                let mut ready = ack_gate.0.lock().unwrap();
                *ready = true;
            }
        } else {
            // No new frame arrived; keep credit ready
            let mut ready = ack_gate.0.lock().unwrap();
            *ready = true;
        }
    }

    alive.store(false, Ordering::Release);
    if use_bin.load(Ordering::Acquire) {
        shared.hub.bin_viewers.fetch_sub(1, Ordering::AcqRel);
    } else {
        shared.hub.svg_viewers.fetch_sub(1, Ordering::AcqRel);
    }
    shared.hub.subscribers.fetch_sub(1, Ordering::AcqRel);
    let _ = reader_handle.join();
    Ok(())
}

fn apply_cfg_params(params: &str, shared: &Arc<ServerShared>) {
    let mut cfg = shared.config.lock().unwrap();
    for pair in params.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            match k {
                "width" => {
                    if let Ok(x) = v.parse::<usize>() {
                        cfg.target_width = x.clamp(120, 3840);
                    }
                }
                "colors" => {
                    if let Ok(x) = v.parse::<usize>() {
                        cfg.num_colors = x.clamp(2, MAX_COLORS);
                    }
                }
                "blur" => {
                    if let Ok(x) = v.parse::<u8>() {
                        cfg.blur_passes = x.min(3);
                    }
                }
                "despeckle" => cfg.despeckle = v == "1" || v == "true",
                "min_area" => {
                    if let Ok(x) = v.parse::<u32>() {
                        cfg.min_area_px = x.clamp(1, 200);
                    }
                }
                "smooth" => {
                    if let Ok(x) = v.parse::<u8>() {
                        cfg.smooth_passes = x.min(4);
                    }
                }
                "eps" => {
                    if let Ok(x) = v.parse::<f32>() {
                        cfg.simplify_eps = x.clamp(0.1, 8.0);
                    }
                }
                "corner" => {
                    if let Ok(x) = v.parse::<f32>() {
                        cfg.corner_deg = x.clamp(30.0, 175.0);
                    }
                }
                "curve" => {
                    if let Ok(x) = v.parse::<u8>() {
                        cfg.curve_mode = CurveMode::from_u8(x);
                    }
                }
                "render" => {
                    if let Ok(x) = v.parse::<u8>() {
                        cfg.render_mode = RenderMode::from_u8(x);
                    }
                }
                "style" => {
                    if let Ok(x) = v.parse::<u8>() {
                        cfg.color_style = ColorStyle::from_u8(x);
                    }
                }
                "edge" => {
                    if let Ok(x) = v.parse::<u8>() {
                        cfg.edge_threshold = x.clamp(20, 220);
                    }
                }
                "temporal" => cfg.temporal_smooth = v == "1" || v == "true",
                "mirror" => cfg.mirror = v == "1" || v == "true",
                "gradients" => cfg.gradients = v == "1" || v == "true",
                "compact_coords" => cfg.integer_coords = v == "1" || v == "true",
                "prune" => {
                    if let Ok(x) = v.parse::<u32>() {
                        cfg.blob_prune = x.min(5000);
                    }
                }
                "bilateral" => {
                    if let Ok(x) = v.parse::<u8>() {
                        cfg.bilateral = x.min(160);
                    }
                }
                _ => {}
            }
        }
    }
    shared.config_ver.fetch_add(1, Ordering::Release);
}

fn handle_text_command(cmd: &str, shared: &Arc<ServerShared>, writer: &Arc<Mutex<TcpStream>>) {
    if let Some(rest) = cmd.strip_prefix("cfg:") {
        apply_cfg_params(rest, shared);
    } else if let Some(src) = cmd.strip_prefix("source:") {
        match src {
            "native" => {
                let dev = *shared.active_device.lock().unwrap();
                shared.try_start_native_camera(dev);
                let status = shared.camera_status.lock().unwrap().clone();
                if status.starts_with("native_ok:") {
                    shared
                        .source_mode
                        .store(SourceMode::NativeCam as u8, Ordering::Release);
                }
                let mode = shared.source_mode.load(Ordering::Acquire);
                let msg = format!("status:mode={}|cam={}", mode, status);
                if let Ok(mut w) = writer.lock() {
                    let _ = ws_send_frame(&mut *w, 0x1, msg.as_bytes());
                }
            }
            "browser" => {
                shared.stop_native_camera();
                shared
                    .source_mode
                    .store(SourceMode::BrowserCam as u8, Ordering::Release);
                if let Ok(mut w) = writer.lock() {
                    let _ = ws_send_frame(&mut *w, 0x1, b"status:mode=1|cam=browser");
                }
            }
            "demo" => {
                shared.stop_native_camera();
                shared
                    .source_mode
                    .store(SourceMode::Demo as u8, Ordering::Release);
                if let Ok(mut w) = writer.lock() {
                    let _ = ws_send_frame(&mut *w, 0x1, b"status:mode=2|cam=demo");
                }
            }
            _ => {}
        }
    } else if let Some(dev_s) = cmd.strip_prefix("device:") {
        if let Ok(dev) = dev_s.parse::<i32>() {
            shared.try_start_native_camera(dev);
            let status = shared.camera_status.lock().unwrap().clone();
            if status.starts_with("native_ok:") {
                shared
                    .source_mode
                    .store(SourceMode::NativeCam as u8, Ordering::Release);
            }
            let mode = shared.source_mode.load(Ordering::Acquire);
            let msg = format!("status:mode={}|cam={}", mode, status);
            if let Ok(mut w) = writer.lock() {
                let _ = ws_send_frame(&mut *w, 0x1, msg.as_bytes());
            }
        }
    } else if let Some(p) = cmd.strip_prefix("pause:") {
        shared
            .paused
            .store(p == "1" || p == "true", Ordering::Release);
    }
}

// ============================================================================
// Minimal zero-dependency RFC 6455 WebSocket Framing + SHA-1 + Base64
// ============================================================================

fn ws_send_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) -> std::io::Result<()> {
    let len = payload.len();
    let mut hdr = [0u8; 10];
    hdr[0] = 0x80 | (opcode & 0x0F);
    let hdr_len = if len <= 125 {
        hdr[1] = len as u8;
        2
    } else if len <= 65535 {
        hdr[1] = 126;
        hdr[2..4].copy_from_slice(&(len as u16).to_be_bytes());
        4
    } else {
        hdr[1] = 127;
        hdr[2..10].copy_from_slice(&(len as u64).to_be_bytes());
        10
    };
    stream.write_all(&hdr[..hdr_len])?;
    stream.write_all(payload)?;
    Ok(())
}

fn ws_read_frame(
    stream: &mut TcpStream,
    out_payload: &mut Vec<u8>,
) -> std::io::Result<Option<(u8, usize)>> {
    let mut hdr = [0u8; 2];
    match stream.read_exact(&mut hdr) {
        Ok(()) => {}
        Err(e)
            if e.kind() == std::io::ErrorKind::WouldBlock
                || e.kind() == std::io::ErrorKind::TimedOut =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e),
    }

    let opcode = hdr[0] & 0x0F;
    let masked = (hdr[1] & 0x80) != 0;
    let mut len = (hdr[1] & 0x7F) as usize;

    if len == 126 {
        let mut ext = [0u8; 2];
        stream.read_exact(&mut ext)?;
        len = u16::from_be_bytes(ext) as usize;
    } else if len == 127 {
        let mut ext = [0u8; 8];
        stream.read_exact(&mut ext)?;
        len = u64::from_be_bytes(ext) as usize;
    }

    if len > 16 * 1024 * 1024 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "WebSocket frame too large",
        ));
    }

    let mut mask = [0u8; 4];
    if masked {
        stream.read_exact(&mut mask)?;
    }

    out_payload.resize(len, 0);
    if len > 0 {
        stream.read_exact(&mut out_payload[..len])?;
        if masked {
            for (i, b) in out_payload.iter_mut().enumerate() {
                *b ^= mask[i & 3];
            }
        }
    }

    Ok(Some((opcode, len)))
}

fn ws_accept_key(client_key: &str) -> String {
    const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    let mut input = Vec::with_capacity(client_key.len() + GUID.len());
    input.extend_from_slice(client_key.as_bytes());
    input.extend_from_slice(GUID.as_bytes());
    let digest = sha1(&input);
    base64_encode(&digest)
}

fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x67452301;
    let mut h1: u32 = 0xEFCDAB89;
    let mut h2: u32 = 0x98BADCFE;
    let mut h3: u32 = 0x10325476;
    let mut h4: u32 = 0xC3D2E1F0;

    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for i in 0..80 {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A827999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDCu32),
                _ => (b ^ c ^ d, 0xCA62C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(w[i]);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((bytes.len() + 2) / 3) * 4);
    let mut i = 0;
    while i < bytes.len() {
        let b0 = bytes[i] as u32;
        let b1 = if i + 1 < bytes.len() {
            bytes[i + 1] as u32
        } else {
            0
        };
        let b2 = if i + 2 < bytes.len() {
            bytes[i + 2] as u32
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if i + 1 < bytes.len() {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if i + 2 < bytes.len() {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        i += 3;
    }
    out
}
