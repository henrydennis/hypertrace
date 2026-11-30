//! True Video-Stream-In -> Real-Time Vector Trace -> Hardware MPEG-TS / H.264 / RTMP / MP4 Stream-Out!
//!
//! Pipeline:
//!   Input (camera:0 | rtsp:// | rtmp:// | udp:// | http:// | pipe:0 | file.mp4)
//!     -> Mega-Fused ARM64 NEON Vector Engine (trace_frame_ex, zero XML!)
//!     -> Native CoreGraphics Hardware-Antialiased Vector Rasterizer (arbitrary 720p/1080p/4K upscale!)
//!     -> Apple VideoToolbox H.264/HEVC Hardware Encoder (`h264_videotoolbox` / `libx264` fallback)
//!     -> Output (MPEG-TS over HTTP / UDP / TCP / stdout `-` / `.ts` / RTMP / `.mp4` / `.mkv`)

use std::io::{BufReader, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::camera::{render_demo_frame, FrameSlot, NativeCamera};
use crate::simd::PixelFormat;
use crate::tracer::{TracerConfig, TracerEngine};

#[derive(Clone, Debug)]
pub struct StreamOptions {
    /// Input spec: "camera", "camera:0", "demo", "-", "pipe:0", "rtsp://...", "udp://...", "file.mp4"
    pub input: String,
    /// Output spec: "-", "pipe:1", "udp://...", "rtmp://...", "tcp://...", "out.ts", "out.mp4", "out.mkv"
    pub output: String,
    /// Output video width (0 = match trace width; e.g. 1280 or 1920 to infinitely upscale vectors!).
    pub out_width: usize,
    /// Output video height (0 = maintain aspect ratio).
    pub out_height: usize,
    /// Target FPS for stream pacing / encoder timebase (default: 30).
    pub fps: u32,
    /// Target bitrate string (default: "6M").
    pub bitrate: String,
    /// Codec: "h264" (VideoToolbox H.264), "hevc" (VideoToolbox H.265), "x264" (libx264 ultrafast).
    pub codec: String,
    /// Max frames to process (0 = unlimited live stream).
    pub max_frames: usize,
    pub num_threads: usize,
    pub cfg: TracerConfig,
}

/// Infers ffmpeg muxer format (`-f ...`) and extra flags from output target URL/extension.
pub fn infer_output_format(output: &str) -> (&'static str, bool) {
    let lower = output.to_ascii_lowercase();
    if output == "-" || lower == "pipe:1" || lower.ends_with(".ts") || lower.ends_with(".m2ts") {
        ("mpegts", true)
    } else if lower.starts_with("udp://")
        || lower.starts_with("tcp://")
        || lower.starts_with("srt://")
        || lower.starts_with("rtp://")
    {
        ("mpegts", true)
    } else if lower.starts_with("rtmp://") || lower.starts_with("rtmps://") {
        ("flv", true)
    } else if lower.ends_with(".mkv") {
        ("matroska", false)
    } else if lower.ends_with(".mov") {
        ("mov", false)
    } else {
        ("mp4", false)
    }
}

/// Spawns the hardware-accelerated ffmpeg MPEG-TS / H.264 / RTMP / MP4 encoder reading raw BGRA on stdin.
pub fn spawn_video_encoder(
    out_w: usize,
    out_h: usize,
    fps: u32,
    bitrate: &str,
    codec: &str,
    output: &str,
    audio_from: Option<&str>,
) -> Result<Child, String> {
    let (fmt, is_live_stream) = infer_output_format(output);
    let size_str = format!("{}x{}", out_w, out_h);
    let fps_str = fps.max(1).to_string();
    let gop_str = fps.max(1).to_string(); // 1-second GOP for instant live join / seek!

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-hide_banner",
        "-v",
        "error",
        "-y",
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

    // Optional audio passthrough when transcoding a local video file!
    if let Some(audio_src) = audio_from {
        cmd.args(["-i", audio_src, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-shortest"]);
    }

    match codec.to_ascii_lowercase().as_str() {
        "hevc" | "h265" => {
            cmd.args([
                "-c:v",
                "hevc_videotoolbox",
                "-b:v",
                bitrate,
                "-g",
                &gop_str,
                "-realtime",
                "1",
                "-pix_fmt",
                "yuv420p",
            ]);
        }
        "x264" | "libx264" => {
            cmd.args([
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-b:v",
                bitrate,
                "-g",
                &gop_str,
                "-bf",
                "0",
                "-pix_fmt",
                "yuv420p",
            ]);
        }
        _ => {
            // Default: Apple Silicon Hardware VideoToolbox H.264 (zero B-frames, low-latency realtime!)
            #[cfg(target_os = "macos")]
            cmd.args([
                "-c:v",
                "h264_videotoolbox",
                "-b:v",
                bitrate,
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
            cmd.args([
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-b:v",
                bitrate,
                "-g",
                &gop_str,
                "-bf",
                "0",
                "-pix_fmt",
                "yuv420p",
            ]);
        }
    }

    if fmt == "mpegts" {
        cmd.args([
            "-f",
            "mpegts",
            "-mpegts_flags",
            "+resend_headers+initial_discontinuity",
            "-flush_packets",
            "1",
        ]);
    } else if fmt == "mp4" {
        cmd.args(["-f", "mp4", "-movflags", "+faststart"]);
    } else {
        cmd.args(["-f", fmt]);
    }

    if output == "-" || output == "pipe:1" {
        cmd.arg("pipe:1");
        cmd.stdout(Stdio::inherit());
    } else {
        cmd.arg(output);
        if is_live_stream {
            cmd.stdout(Stdio::null());
        } else {
            cmd.stdout(Stdio::null());
        }
    }

    cmd.stdin(Stdio::piped()).stderr(Stdio::inherit());
    cmd.spawn()
        .map_err(|e| format!("Failed to spawn ffmpeg encoder: {}", e))
}

/// Probes dimensions of a file/stream via ffprobe; returns None for non-probable live stdin pipes.
fn probe_dimensions(input: &str) -> Option<(usize, usize)> {
    if input == "-" || input == "pipe:0" {
        return None;
    }
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            input,
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let (ws, hs) = s.trim().split_once('x')?;
    Some((ws.parse().ok()?, hs.parse().ok()?))
}

/// Bounded 1-slot handoff queue so Tracing+Rasterization overlaps cleanly with Hardware H.264 Encoding!
struct EncodeQueue {
    state: Mutex<(Option<Vec<u8>>, bool)>,
    cv: Condvar,
}

impl EncodeQueue {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new((None, false)),
            cv: Condvar::new(),
        })
    }

    fn push(&self, mut buf: Vec<u8>) -> Vec<u8> {
        let mut g = self.state.lock().unwrap();
        while g.0.is_some() && !g.1 {
            g = self.cv.wait(g).unwrap();
        }
        let recycled = g.0.take().unwrap_or_else(|| vec![0u8; buf.len()]);
        g.0 = Some(std::mem::replace(&mut buf, recycled));
        self.cv.notify_one();
        buf
    }

    fn pop(&self) -> Option<Vec<u8>> {
        let mut g = self.state.lock().unwrap();
        while g.0.is_none() && !g.1 {
            g = self.cv.wait(g).unwrap();
        }
        let item = g.0.take();
        self.cv.notify_one();
        item
    }

    fn close(&self) {
        let mut g = self.state.lock().unwrap();
        g.1 = true;
        self.cv.notify_all();
    }
}

/// Runs a full real-time Video Stream In -> Vector Trace -> CoreGraphics Render -> Hardware MPEG-TS/H.264 Stream Out pipeline!
pub fn run_stream_pipeline(opts: StreamOptions) -> Result<(), String> {
    let stdout_is_stream = opts.output == "-" || opts.output == "pipe:1";
    let log = |msg: String| {
        if stdout_is_stream {
            eprintln!("{}", msg);
        } else {
            println!("{}", msg);
        }
    };

    let lower_in = opts.input.to_ascii_lowercase();
    let is_camera = lower_in == "camera" || lower_in.starts_with("camera:");
    let is_demo = lower_in == "demo";

    // Resolve trace & output dimensions
    let (src_w, src_h) = if is_camera {
        (1920usize, 1080usize)
    } else if is_demo {
        (1280usize, 720usize)
    } else {
        probe_dimensions(&opts.input).unwrap_or((1920, 1080))
    };

    let trace_w = if opts.cfg.target_width == 0 {
        src_w.min(1280)
    } else {
        opts.cfg.target_width.clamp(64, 3840)
    };
    let trace_w = (trace_w & !1).max(2);
    let trace_h = ((src_h * trace_w) / src_w.max(1)).max(2);
    let trace_h = (trace_h & !1).max(2);

    let out_w = if opts.out_width == 0 {
        src_w.max(trace_w).min(3840)
    } else {
        opts.out_width.clamp(64, 3840)
    };
    let out_w = (out_w & !1).max(2);
    let out_h = if opts.out_height == 0 {
        ((trace_h * out_w) / trace_w.max(1)).max(2)
    } else {
        opts.out_height.clamp(64, 2160)
    };
    let out_h = (out_h & !1).max(2);

    // Check if audio passthrough applies (local file in -> mp4/mkv/mov/ts file out)
    let is_local_file_in = !is_camera
        && !is_demo
        && opts.input != "-"
        && !lower_in.starts_with("pipe:")
        && !lower_in.contains("://");
    let (_, is_live_out) = infer_output_format(&opts.output);
    let audio_src = if is_local_file_in && !is_live_out {
        Some(opts.input.as_str())
    } else {
        None
    };

    log(String::new());
    log(format!(
        "  ⚡ HYPERTRACE MPEG Stream Pipeline ({} → {})",
        opts.input, opts.output
    ));
    log(format!(
        "  Trace : {}×{} ({} colors)  →  Vector Render : {}×{} @ {} fps ({}, {})",
        trace_w, trace_h, opts.cfg.num_colors, out_w, out_h, opts.fps, opts.codec, opts.bitrate
    ));

    // Spawn hardware H.264/HEVC encoder
    let mut enc_child = spawn_video_encoder(
        out_w,
        out_h,
        opts.fps,
        &opts.bitrate,
        &opts.codec,
        &opts.output,
        audio_src,
    )?;
    let mut enc_stdin = enc_child.stdin.take().ok_or("Missing encoder stdin")?;

    let enc_queue = EncodeQueue::new();
    let enc_q_consumer = Arc::clone(&enc_queue);
    let enc_broken = Arc::new(AtomicBool::new(false));
    let enc_broken_c = Arc::clone(&enc_broken);

    let enc_writer_thread = thread::Builder::new()
        .name("ht-mpeg-enc".into())
        .spawn(move || {
            while let Some(bgra) = enc_q_consumer.pop() {
                if enc_stdin.write_all(&bgra).is_err() {
                    enc_broken_c.store(true, Ordering::Release);
                    break;
                }
            }
            let _ = enc_stdin.flush();
        })
        .map_err(|e| format!("Failed to spawn encoder writer thread: {}", e))?;

    let mut engine = TracerEngine::new(opts.num_threads);
    let mut cfg = opts.cfg;
    cfg.target_width = trace_w;
    cfg.temporal_smooth = true;

    let mut bgra_buf = vec![0u8; out_w * out_h * 4];
    let mut frames_done = 0usize;
    let mut total_trace_us = 0u64;
    let mut total_raster_us = 0u64;
    let t_start = Instant::now();

    if is_camera {
        let dev_idx: i32 = lower_in
            .strip_prefix("camera:")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let slot = FrameSlot::new();
        let _cam = NativeCamera::start(dev_idx, 2, Arc::clone(&slot))?;
        let mut raw_buf = Vec::with_capacity(1920 * 1080 * 4);
        let mut last_seq = 0u64;

        while !enc_broken.load(Ordering::Acquire) {
            if opts.max_frames > 0 && frames_done >= opts.max_frames {
                break;
            }
            if let Some((w, h, stride, fmt, seq)) =
                slot.wait_latest(last_seq, Duration::from_millis(50), &mut raw_buf)
            {
                last_seq = seq;
                let st = engine.trace_frame_ex(&raw_buf, w, h, stride, fmt, &cfg, false, true);
                let tr = Instant::now();
                engine.last_cmd_frame.rasterize_bgra(out_w, out_h, &mut bgra_buf)?;
                total_trace_us += st.total_us as u64;
                total_raster_us += tr.elapsed().as_micros() as u64;
                bgra_buf = enc_queue.push(bgra_buf);
                frames_done += 1;
            }
        }
    } else if is_demo {
        cfg.mirror = false;
        let mut demo_buf = vec![0u8; trace_w * trace_h * 4];
        let frame_dur = Duration::from_secs_f64(1.0 / opts.fps.max(1) as f64);

        while !enc_broken.load(Ordering::Acquire) {
            if opts.max_frames > 0 && frames_done >= opts.max_frames {
                break;
            }
            let t = frames_done as f32 / opts.fps.max(1) as f32;
            render_demo_frame(&mut demo_buf, trace_w, trace_h, t);
            let st = engine.trace_frame_ex(
                &demo_buf,
                trace_w,
                trace_h,
                trace_w * 4,
                PixelFormat::Rgba,
                &cfg,
                false,
                true,
            );
            let tr = Instant::now();
            engine.last_cmd_frame.rasterize_bgra(out_w, out_h, &mut bgra_buf)?;
            total_trace_us += st.total_us as u64;
            total_raster_us += tr.elapsed().as_micros() as u64;
            bgra_buf = enc_queue.push(bgra_buf);
            frames_done += 1;
            if opts.max_frames == 0 {
                thread::sleep(frame_dur);
            }
        }
    } else {
        // Any video stream/file input decoded via low-latency ffmpeg pipe -> raw RGBA!
        cfg.mirror = false;
        let vf = format!("scale={}:{},fps={}", trace_w, trace_h, opts.fps.max(1));
        let mut dec_cmd = Command::new("ffmpeg");
        dec_cmd.args(["-hide_banner", "-v", "error"]);
        if opts.input.contains("://") {
            dec_cmd.args(["-fflags", "nobuffer", "-flags", "low_delay"]);
        }
        dec_cmd
            .args(["-i", if opts.input == "-" { "pipe:0" } else { &opts.input }])
            .args(["-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
            .stdin(if opts.input == "-" || lower_in == "pipe:0" {
                Stdio::inherit()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());

        let mut dec_child = dec_cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn ffmpeg decoder: {}", e))?;
        let dec_stdout = dec_child.stdout.take().ok_or("Missing decoder stdout")?;
        let mut reader = BufReader::with_capacity(trace_w * trace_h * 4 * 2, dec_stdout);
        let mut raw_rgba = vec![0u8; trace_w * trace_h * 4];

        while !enc_broken.load(Ordering::Acquire) {
            if opts.max_frames > 0 && frames_done >= opts.max_frames {
                let _ = dec_child.kill();
                break;
            }
            if reader.read_exact(&mut raw_rgba).is_err() {
                break;
            }
            let st = engine.trace_frame_ex(
                &raw_rgba,
                trace_w,
                trace_h,
                trace_w * 4,
                PixelFormat::Rgba,
                &cfg,
                false,
                true,
            );
            let tr = Instant::now();
            engine.last_cmd_frame.rasterize_bgra(out_w, out_h, &mut bgra_buf)?;
            total_trace_us += st.total_us as u64;
            total_raster_us += tr.elapsed().as_micros() as u64;
            bgra_buf = enc_queue.push(bgra_buf);
            frames_done += 1;
        }
        let _ = dec_child.wait();
    }

    enc_queue.close();
    let _ = enc_writer_thread.join();
    let _ = enc_child.wait();

    let wall_secs = t_start.elapsed().as_secs_f64().max(1e-6);
    if frames_done > 0 {
        let avg_tr = total_trace_us / frames_done as u64;
        let avg_ras = total_raster_us / frames_done as u64;
        log("  ─────────────────────────────────────────────────────────────────".into());
        log(format!(
            "  Streamed  : {} frames in {:.2}s ({:.1} fps end-to-end | trace={} µs, CG raster={} µs)",
            frames_done,
            wall_secs,
            frames_done as f64 / wall_secs,
            avg_tr,
            avg_ras
        ));
    }
    log(String::new());
    Ok(())
}
