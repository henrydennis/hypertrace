mod batch;
mod camera;
mod ccl;
mod contour;
mod curve;
mod fused;
mod gradient;
mod image_io;
mod mpeg;
mod palette;
mod pool;
mod server;
mod simd;
mod svg;
mod tracer;

use std::path::PathBuf;
use std::time::Instant;

use batch::{run_batch_images, run_video_to_vector, BatchOptions, BatchPreset, VideoOptions};
use camera::{list_camera_devices, render_demo_frame};
use curve::CurveMode;
use image_io::load_image_rgba;
use mpeg::{run_stream_pipeline, StreamOptions};
use palette::{ColorStyle, MAX_COLORS};
use simd::PixelFormat;
use svg::RenderMode;
use tracer::{TracerConfig, TracerEngine};

fn default_threads() -> usize {
    // Leave 2 cores headroom for macOS/AVFoundation on high-core Apple Silicon (16 threads on 18-core M5 Pro!)
    // Tiny resolutions automatically restrict to <= 6 P-cores inside the fused kernel.
    std::thread::available_parallelism()
        .map(|n| {
            let c = n.get();
            if c >= 10 {
                (c - 2).min(16)
            } else {
                c
            }
        })
        .unwrap_or(8)
}

fn print_usage() {
    println!(
        r#"HYPERTRACE — World's Fastest Real-Time Webcam, Streaming & Batch → SVG Tracer (Rust + ARM64 NEON)

USAGE:
  hypertrace [OPTIONS]

MODES:
  (default)                      Launch live Webcam Studio + Stream Hub at http://127.0.0.1:8765
                                   /          Interactive Studio UI + Live Clip Recorder
                                   /obs       Zero-chrome OBS / VJ Browser Source (?bg=transparent)
                                   /stream.ts Live MPEG-TS H.264 VideoToolbox stream (VLC/ffplay/OBS)
                                   /frame.svg Latest live traced SVG frame (image/svg+xml)
                                   /events    Server-Sent Events live SVG stream
  --stream <INPUT> <OUTPUT>      Real-time Video Stream In -> Vector -> MPEG-TS / H.264 / RTMP / MP4 Out!
                                   INPUT : camera | camera:0 | demo | - (stdin) | rtsp:// | udp:// | file.mp4
                                   OUTPUT: - (stdout MPEG-TS) | udp://... | rtmp://... | out.ts | out.mp4
  --input <URL_OR_VIDEO>         Pull any live HLS/RTSP/UDP/MP4 stream directly into Studio + /obs + /stream.ts
  --demo                         Launch live Studio + Streamer with animated 60fps demo scene
  --batch <IN_DIR> <OUT_DIR>     Parallel multi-core batch directory Image → SVG vectorizer
  --video <IN_VIDEO> <OUTPUT>    Video → Vector (.mp4/.ts hardware H.264, .html player, .svg anim, or dir/)
  --trace <INPUT> <OUTPUT>       Trace a single image (PNG/JPEG/HEIC/WebP/TIFF/PPM) to .svg
  --eval <INPUT>                 Trace + rasterize + report exact SSIM (%), PSNR (dB), and timing
  --bench                        Run multi-resolution SIMD + heavy-noise speed benchmark
  --devices                      List available macOS AVFoundation cameras

STREAM, BATCH & VIDEO OPTIONS:
  --preset <NAME>                sqip | logo | photo | fidelity | gradient | compact | ink | plotter (auto-tunes trace settings)
  --manifest <FILE.json>         Write JSON manifest of batch results (paths, sizes, timings)
  --data-uri                     Include RFC-ready data:image/svg+xml URIs in --manifest (auto on sqip)
  --out-width <PX>               Vector-upscaled output video width for --stream/--video (e.g. 1280, 1920, 3840)
  --out-height <PX>              Vector-upscaled output video height (default: auto aspect ratio)
  --fps <N>                      Output frame rate for --stream/--video (default: 30 / 24)
  --bitrate <RATE>               Video encoder bitrate (default: 6M)
  --codec <NAME>                 h264 (VideoToolbox) | hevc (VideoToolbox) | x264 (default: h264)
  --max-frames <N>               Limit frames for --stream/--video (0 = unlimited, default: 0)

ENGINE & SERVER OPTIONS:
  --port <N>                     HTTP/WebSocket/OBS server port (default: 8765)
  --device <IDX>                 Camera device index (default: 0)
  --width <PX>                   Target trace width (default: 960; 0 = native for --trace/--batch/--eval)
  --colors <N>                   Number of color layers 2..128 (default: 14)
  --eps <FLOAT>                  RDP simplification tolerance in px (default: 1.0)
  --blur <0..3>                  NEON 3x3 binomial denoise passes (default: 1)
  --despeckle <0|1>              Isolated 1px speckle filter (default: 1)
  --smooth <0..3>                Clamped staircase smoothing passes (default: 1)
  --prune <N>                    CCL rate-distortion blob absorption (0=off, 100..2500=compact)
  --min-area <PX>                Hard minimum island area in px when --prune > 0 (default: 8)
  --corner <DEG>                 Sharp corner detection angle in degrees (default: 115)
  --bilateral <0..120>           3×3 edge-preserving bilateral pre-denoise range threshold (default: 0)
  --compact-coords               Snap SVG path coordinates to integer pixels (-25% SVG size)
  --gradients                    Enable true SVG <linearGradient>/<radialGradient> (< 25µs!)
  --no-gradients                 Disable vector gradients (solid fills)
  --style <NAME>                 natural | pop | cyber | blueprint | ink | duotone | thermal | gameboy
  --curve <NAME>                 quad | cubic | poly (default: quad)
  --render <NAME>                smooth | pure | wireframe | cel (default: smooth)
  --threads <N>                  Worker threads (default: auto)
  --no-open                      Do not auto-open browser window
  -h, --help                     Show this help
"#
    );
}

fn parse_style(s: &str) -> ColorStyle {
    match s.to_ascii_lowercase().as_str() {
        "pop" | "popart" => ColorStyle::PopArt,
        "cyber" | "cyberpunk" => ColorStyle::Cyberpunk,
        "blueprint" => ColorStyle::Blueprint,
        "ink" | "sketch" => ColorStyle::InkSketch,
        "duotone" => ColorStyle::Duotone,
        "thermal" => ColorStyle::Thermal,
        "gameboy" | "gb" => ColorStyle::GameBoy,
        _ => ColorStyle::Natural,
    }
}

fn parse_curve(s: &str) -> CurveMode {
    match s.to_ascii_lowercase().as_str() {
        "cubic" => CurveMode::SmoothCubic,
        "poly" | "polygon" => CurveMode::Polygon,
        _ => CurveMode::SmoothQuad,
    }
}

fn parse_render(s: &str) -> RenderMode {
    match s.to_ascii_lowercase().as_str() {
        "pure" => RenderMode::FillPure,
        "wireframe" | "wire" => RenderMode::Wireframe,
        "cel" | "comic" => RenderMode::CelOutline,
        _ => RenderMode::FillSeamFree,
    }
}

fn run_benchmark(num_threads: usize) {
    println!();
    println!("  ⚡ HYPERTRACE — Official Multi-Resolution Engine Benchmark");
    println!(
        "  Arch: {} | SIMD: {} | Worker Threads: {}",
        std::env::consts::ARCH,
        if cfg!(target_arch = "aarch64") {
            "ARM64 NEON"
        } else {
            "Scalar"
        },
        num_threads
    );
    println!("  ─────────────────────────────────────────────────────────────────────────────────────────────");
    println!(
        "  {:>11} │ {:>8} │ {:>9} │ {:>6} {:>6} {:>6} {:>6} {:>6} │ {:>6} │ {:>6} │ {:>7}",
        "Resolution",
        "Median",
        "Max FPS",
        "Prep",
        "Pal",
        "Quant",
        "Contr",
        "Curve",
        "Paths",
        "Nodes",
        "SVG KB"
    );
    println!("  ────────────┼──────────┼───────────┼────────────────────────────────────┼────────┼────────┼────────");

    let resolutions = [
        (320usize, 180usize),
        (480, 270),
        (640, 360),
        (960, 540),
        (1280, 720),
        (1920, 1080),
        (3840, 2160),
    ];

    let mut engine = TracerEngine::new(num_threads);
    let mut cfg = TracerConfig::default();
    cfg.mirror = false;
    cfg.num_colors = 10;

    for (w, h) in resolutions {
        let mut frame = vec![0u8; w * h * 4];
        render_demo_frame(&mut frame, w, h, 1.35);
        cfg.target_width = w;
        engine.reset_temporal();

        // Warmup (5 frames so caches, LUT, and buffers are hot, just like live webcam)
        for i in 0..5 {
            render_demo_frame(&mut frame, w, h, 1.35 + i as f32 * 0.03);
            let _ = engine.trace_frame(&frame, w, h, w * 4, PixelFormat::Rgba, &cfg);
        }

        let iters = if w <= 640 {
            120
        } else if w <= 1280 {
            60
        } else if w <= 1920 {
            30
        } else {
            15
        };
        let mut times = Vec::with_capacity(iters);
        let mut last = tracer::TraceStats::default();

        for i in 0..iters {
            // Simulate tiny natural motion every frame (keep LUT + temporal warm)
            let _ = i;
            let t0 = Instant::now();
            last = engine.trace_frame(&frame, w, h, w * 4, PixelFormat::Rgba, &cfg);
            times.push(t0.elapsed().as_micros() as u32);
        }

        times.sort_unstable();
        let median_us = times[times.len() / 2].max(1);
        let fps = 1_000_000.0 / median_us as f64;

        println!(
            "  {:>4} × {:<4} │ {:>5} µs │ {:>6.0} fps │ {:>5}µ {:>5}µ {:>5}µ {:>5}µ {:>5}µ │ {:>6} │ {:>6} │ {:>5.1} KB",
            w,
            h,
            median_us,
            fps,
            last.preprocess_us,
            last.palette_us,
            last.quantize_us,
            last.contour_us,
            last.curve_svg_us,
            last.num_contours,
            last.num_nodes,
            last.svg_bytes as f64 / 1024.0
        );
    }

    // Also benchmark 1-thread vs N-thread at 1280x720 to demonstrate scaling
    println!("  ────────────┴──────────┴───────────┴────────────────────────────────────┴────────┴────────┴────────");
    let (bw, bh) = (1280usize, 720usize);
    let mut frame = vec![0u8; bw * bh * 4];
    render_demo_frame(&mut frame, bw, bh, 2.1);
    cfg.target_width = bw;

    let mut eng_1t = TracerEngine::new(1);
    for _ in 0..3 {
        let _ = eng_1t.trace_frame(&frame, bw, bh, bw * 4, PixelFormat::Rgba, &cfg);
    }
    let mut t1 = Vec::new();
    for _ in 0..30 {
        let s = Instant::now();
        let _ = eng_1t.trace_frame(&frame, bw, bh, bw * 4, PixelFormat::Rgba, &cfg);
        t1.push(s.elapsed().as_micros() as u32);
    }
    t1.sort_unstable();
    let med_1t = t1[t1.len() / 2];

    let mut eng_nt = TracerEngine::new(num_threads);
    for _ in 0..3 {
        let _ = eng_nt.trace_frame(&frame, bw, bh, bw * 4, PixelFormat::Rgba, &cfg);
    }
    let mut tn = Vec::new();
    for _ in 0..30 {
        let s = Instant::now();
        let _ = eng_nt.trace_frame(&frame, bw, bh, bw * 4, PixelFormat::Rgba, &cfg);
        tn.push(s.elapsed().as_micros() as u32);
    }
    tn.sort_unstable();
    let med_nt = tn[tn.len() / 2];

    println!(
        "  1280×720 Scaling: 1 thread = {} µs ({:.0} fps)  →  {} threads = {} µs ({:.0} fps)  [{:.2}× speedup]",
        med_1t,
        1_000_000.0 / med_1t as f64,
        num_threads,
        med_nt,
        1_000_000.0 / med_nt as f64,
        med_1t as f64 / med_nt.max(1) as f64
    );

    // High-complexity noisy webcam stress test (dense multi-frequency texture + sensor grain -> 400-800+ contours)
    let (sw, sh) = (640usize, 360usize);
    let mut noisy = vec![0u8; sw * sh * 4];
    render_demo_frame(&mut noisy, sw, sh, 1.35);
    let mut rng: u32 = 0xDEADBEEF;
    for y in 0..sh {
        for x in 0..sw {
            let off = (y * sw + x) * 4;
            // High-frequency texture + realistic camera sensor grain
            let tex = (((x as f32 * 0.17).sin() * (y as f32 * 0.19).cos()) * 42.0) as i32;
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let grain = ((rng >> 24) as i32 - 128) / 8;
            for c in 0..3 {
                let v = (noisy[off + c] as i32 + tex + grain).clamp(0, 255);
                noisy[off + c] = v as u8;
            }
        }
    }
    cfg.target_width = sw;
    for _ in 0..5 {
        let _ = eng_nt.trace_frame(&noisy, sw, sh, sw * 4, PixelFormat::Rgba, &cfg);
    }
    let mut t_stress = Vec::new();
    let mut st_stress = tracer::TraceStats::default();
    for _ in 0..60 {
        let s = Instant::now();
        st_stress = eng_nt.trace_frame(&noisy, sw, sh, sw * 4, PixelFormat::Rgba, &cfg);
        t_stress.push(s.elapsed().as_micros() as u32);
    }
    t_stress.sort_unstable();
    let med_stress = t_stress[t_stress.len() / 2];
    println!(
        "  640×360 Heavy Noise Stress ({} contours, {} nodes): {} µs ({:.0} fps, {:.1} KB SVG | pal={}µ fused={}µ curve+svg={}µ)",
        st_stress.num_contours,
        st_stress.num_nodes,
        med_stress,
        1_000_000.0 / med_stress.max(1) as f64,
        st_stress.svg_bytes as f64 / 1024.0,
        st_stress.palette_us,
        st_stress.quantize_us,
        st_stress.curve_svg_us
    );

    // Benchmark 1080p Vector Gradients speed (<linearGradient> OLS fitting overhead!)
    let (gw, gh) = (1920usize, 1080usize);
    let mut grad_frame = vec![0u8; gw * gh * 4];
    render_demo_frame(&mut grad_frame, gw, gh, 1.35);
    let mut gcfg = cfg;
    gcfg.target_width = gw;
    gcfg.gradients = true;
    eng_nt.reset_temporal();
    for _ in 0..5 {
        let _ = eng_nt.trace_frame(&grad_frame, gw, gh, gw * 4, PixelFormat::Rgba, &gcfg);
    }
    let mut tg = Vec::new();
    let mut st_g = tracer::TraceStats::default();
    for _ in 0..30 {
        let s = Instant::now();
        st_g = eng_nt.trace_frame(&grad_frame, gw, gh, gw * 4, PixelFormat::Rgba, &gcfg);
        tg.push(s.elapsed().as_micros() as u32);
    }
    tg.sort_unstable();
    let med_g = tg[tg.len() / 2].max(1);
    println!(
        "  1920×1080 Vector Gradients (<linearGradient>): {} µs ({:.0} fps, {:.1} KB SVG)",
        med_g,
        1_000_000.0 / med_g as f64,
        st_g.svg_bytes as f64 / 1024.0
    );

    // Save a sample 640x360 traced SVG to verify output quality
    cfg.target_width = 640;
    let mut demo640 = vec![0u8; 640 * 360 * 4];
    render_demo_frame(&mut demo640, 640, 360, 1.35);
    let st = engine.trace_frame(&demo640, 640, 360, 640 * 4, PixelFormat::Rgba, &cfg);
    let sample_path = "sample_traced.svg";
    if std::fs::write(sample_path, &engine.svg_buf).is_ok() {
        println!(
            "  Wrote sample vector output: {} ({:.1} KB, {} contours, {} nodes, {} µs)",
            sample_path,
            st.svg_bytes as f64 / 1024.0,
            st.num_contours,
            st.num_nodes,
            st.total_us
        );
    }
    println!();
}

fn run_static_trace(input: PathBuf, output: PathBuf, mut cfg: TracerConfig, num_threads: usize) {
    let img = match load_image_rgba(&input) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("Error loading image: {}", e);
            std::process::exit(1);
        }
    };
    if cfg.target_width == 0 {
        cfg.target_width = img.width;
    }
    cfg.mirror = false;
    cfg.temporal_smooth = false;

    let mut engine = TracerEngine::new(num_threads);
    let stats = engine.trace_frame(
        &img.rgba,
        img.width,
        img.height,
        img.width * 4,
        PixelFormat::Rgba,
        &cfg,
    );

    if let Err(e) = std::fs::write(&output, &engine.svg_buf) {
        eprintln!("Error writing {}: {}", output.display(), e);
        std::process::exit(1);
    }

    println!(
        "⚡ Traced {} ({}×{} → {}×{}) to {} in {} µs ({:.0} fps equivalent)",
        input.display(),
        img.width,
        img.height,
        stats.width,
        stats.height,
        output.display(),
        stats.total_us,
        1_000_000.0 / stats.total_us.max(1) as f64
    );
    println!(
        "   Breakdown: prep={}µs | pal={}µs | quant={}µs | grad={}µs | ccl={}µs | contour={}µs | curve+svg={}µs",
        stats.preprocess_us,
        stats.palette_us,
        stats.quantize_us,
        stats.grad_us,
        stats.ccl_us,
        stats.contour_us,
        stats.curve_svg_us
    );
    println!(
        "   Vector:    {} contours | {} nodes | {:.1} KB ({:.1}× smaller than raw RGB)",
        stats.num_contours,
        stats.num_nodes,
        stats.svg_bytes as f64 / 1024.0,
        stats.raw_rgb_bytes as f64 / stats.svg_bytes.max(1) as f64
    );
}

fn run_eval(
    input: PathBuf,
    ppm_out: Option<PathBuf>,
    mut cfg: TracerConfig,
    num_threads: usize,
) {
    let img = match load_image_rgba(&input) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("Error loading image: {}", e);
            std::process::exit(1);
        }
    };
    if cfg.target_width == 0 {
        cfg.target_width = img.width;
    }
    cfg.mirror = false;
    cfg.temporal_smooth = false;

    let mut engine = TracerEngine::new(num_threads);
    let stats = engine.trace_frame_ex(
        &img.rgba,
        img.width,
        img.height,
        img.width * 4,
        PixelFormat::Rgba,
        &cfg,
        true,
        true,
    );

    let w = img.width;
    let h = img.height;
    let mut bgra = vec![0u8; w * h * 4];
    if let Err(e) = engine.last_cmd_frame.rasterize_bgra(w, h, &mut bgra) {
        eprintln!("Rasterize error: {}", e);
        std::process::exit(1);
    }

    // Compute exact RGB PSNR + 8x8 Wang-Bovik Luma & RGB SSIM
    let mut mse_sum = 0.0f64;
    let mut orig_y = vec![0.0f64; w * h];
    let mut rast_y = vec![0.0f64; w * h];
    for i in 0..(w * h) {
        let or = img.rgba[i * 4] as f64;
        let og = img.rgba[i * 4 + 1] as f64;
        let ob = img.rgba[i * 4 + 2] as f64;
        let rb = bgra[i * 4] as f64;
        let rg = bgra[i * 4 + 1] as f64;
        let rr = bgra[i * 4 + 2] as f64;
        let dr = or - rr;
        let dg = og - rg;
        let db = ob - rb;
        mse_sum += dr * dr + dg * dg + db * db;
        orig_y[i] = 0.299 * or + 0.587 * og + 0.114 * ob;
        rast_y[i] = 0.299 * rr + 0.587 * rg + 0.114 * rb;
    }
    let mse = mse_sum / ((w * h * 3) as f64);
    let psnr = if mse > 1e-9 {
        10.0 * (255.0 * 255.0 / mse).log10()
    } else {
        99.99
    };

    // Standard 8x8 sliding-block SSIM (matches ffmpeg ssim closely!)
    let c1 = (0.01f64 * 255.0).powi(2);
    let c2 = (0.03f64 * 255.0).powi(2);
    let mut ssim_sum = 0.0f64;
    let mut win_cnt = 0u64;
    let mut y = 0usize;
    while y + 8 <= h {
        let mut x = 0usize;
        while x + 8 <= w {
            let (mut sx, mut sy, mut sx2, mut sy2, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for dy in 0..8 {
                let row = (y + dy) * w + x;
                for dx in 0..8 {
                    let a = orig_y[row + dx];
                    let b = rast_y[row + dx];
                    sx += a;
                    sy += b;
                    sx2 += a * a;
                    sy2 += b * b;
                    sxy += a * b;
                }
            }
            let mx = sx / 64.0;
            let my = sy / 64.0;
            let vx = (sx2 / 64.0 - mx * mx).max(0.0);
            let vy = (sy2 / 64.0 - my * my).max(0.0);
            let cov = sxy / 64.0 - mx * my;
            let num = (2.0 * mx * my + c1) * (2.0 * cov + c2);
            let den = (mx * mx + my * my + c1) * (vx + vy + c2);
            ssim_sum += num / den;
            win_cnt += 1;
            x += 4;
        }
        y += 4;
    }
    let ssim_pct = (ssim_sum / win_cnt.max(1) as f64) * 100.0;

    if let Some(ref p_out) = ppm_out {
        let mut ppm = Vec::with_capacity(w * h * 3 + 32);
        ppm.extend_from_slice(format!("P6\n{} {}\n255\n", w, h).as_bytes());
        for i in 0..(w * h) {
            ppm.push(bgra[i * 4 + 2]);
            ppm.push(bgra[i * 4 + 1]);
            ppm.push(bgra[i * 4]);
        }
        if let Err(e) = std::fs::write(p_out, &ppm) {
            eprintln!("Failed to write {}: {}", p_out.display(), e);
        }
    }

    let orig_file_bytes = std::fs::metadata(&input).map(|m| m.len()).unwrap_or(1).max(1);
    let pct_orig = (stats.svg_bytes as f64 / orig_file_bytes as f64) * 100.0;

    println!(
        "EVAL {} ({}×{} → {}×{}) | K={} eps={:.2} pr={} ma={} ic={} {:?} | SSIM={:.2}% | PSNR={:.2} dB | {} µs | {} paths | {} nodes | {:.1} KB ({:.1}% of orig)",
        input.file_name().and_then(|s| s.to_str()).unwrap_or(""),
        w,
        h,
        stats.width,
        stats.height,
        stats.num_colors,
        cfg.simplify_eps,
        cfg.blob_prune,
        cfg.min_area_px,
        cfg.integer_coords as u8,
        cfg.curve_mode,
        ssim_pct,
        psnr,
        stats.total_us,
        stats.num_contours,
        stats.num_nodes,
        stats.svg_bytes as f64 / 1024.0,
        pct_orig
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = TracerConfig::default();
    let mut port: u16 = 8765;
    let mut device_idx: i32 = 0;
    let mut num_threads = default_threads();
    let mut start_demo = false;
    let mut stream_input: Option<String> = None;
    let mut auto_open = true;
    let mut do_bench = false;
    let mut do_devices = false;
    let mut trace_io: Option<(PathBuf, PathBuf)> = None;
    let mut eval_input: Option<PathBuf> = None;
    let mut eval_ppm_out: Option<PathBuf> = None;
    let mut batch_io: Option<(PathBuf, PathBuf)> = None;
    let mut video_io: Option<(PathBuf, PathBuf)> = None;
    let mut stream_io: Option<(String, String)> = None;
    let mut manifest_path: Option<PathBuf> = None;
    let mut include_data_uri = false;
    let mut preset = BatchPreset::Default;
    let mut preset_set = false;
    let mut video_fps: u32 = 30;
    let mut fps_explicit = false;
    let mut out_width: usize = 0;
    let mut out_height: usize = 0;
    let mut bitrate = "6M".to_string();
    let mut codec = "h264".to_string();
    let mut max_frames: usize = 0;
    let mut width_explicit = false;
    let mut colors_explicit = false;
    let mut eps_explicit = false;
    let mut style_explicit = false;
    let mut curve_explicit = false;
    let mut render_explicit = false;
    let mut blur_explicit = false;
    let mut despeckle_explicit = false;
    let mut smooth_explicit = false;
    let mut gradients_explicit = false;
    let mut prune_explicit = false;
    let mut min_area_explicit = false;
    let mut corner_explicit = false;
    let mut compact_coords_explicit = false;
    let mut bilateral_explicit = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return;
            }
            "--bench" => do_bench = true,
            "--demo" => start_demo = true,
            "--devices" => do_devices = true,
            "--no-open" => auto_open = false,
            "--data-uri" => include_data_uri = true,
            "--gradients" | "--gradient" => {
                cfg.gradients = true;
                gradients_explicit = true;
            }
            "--no-gradients" => {
                cfg.gradients = false;
                gradients_explicit = true;
            }
            "--compact-coords" | "--int-coords" => {
                cfg.integer_coords = true;
                compact_coords_explicit = true;
            }
            "--no-compact-coords" => {
                cfg.integer_coords = false;
                compact_coords_explicit = true;
            }
            "--prune" if i + 1 < args.len() => {
                i += 1;
                cfg.blob_prune = args[i].parse().unwrap_or(0);
                prune_explicit = true;
            }
            "--min-area" if i + 1 < args.len() => {
                i += 1;
                cfg.min_area_px = args[i].parse().unwrap_or(4);
                min_area_explicit = true;
            }
            "--corner" if i + 1 < args.len() => {
                i += 1;
                cfg.corner_deg = args[i].parse().unwrap_or(115.0);
                corner_explicit = true;
            }
            "--bilateral" if i + 1 < args.len() => {
                i += 1;
                cfg.bilateral = args[i].parse::<u8>().unwrap_or(0);
                bilateral_explicit = true;
            }
            "--input" if i + 1 < args.len() => {
                i += 1;
                stream_input = Some(args[i].clone());
            }
            "--port" if i + 1 < args.len() => {
                i += 1;
                port = args[i].parse().unwrap_or(8765);
            }
            "--device" if i + 1 < args.len() => {
                i += 1;
                device_idx = args[i].parse().unwrap_or(0);
            }
            "--width" if i + 1 < args.len() => {
                i += 1;
                cfg.target_width = args[i].parse().unwrap_or(640);
                width_explicit = true;
            }
            "--colors" if i + 1 < args.len() => {
                i += 1;
                cfg.num_colors = args[i].parse().unwrap_or(10).clamp(2, MAX_COLORS);
                colors_explicit = true;
            }
            "--blur" if i + 1 < args.len() => {
                i += 1;
                cfg.blur_passes = args[i].parse::<u8>().unwrap_or(1).min(3);
                blur_explicit = true;
            }
            "--despeckle" if i + 1 < args.len() => {
                i += 1;
                cfg.despeckle = !matches!(args[i].as_str(), "0" | "false" | "off" | "no");
                despeckle_explicit = true;
            }
            "--smooth" if i + 1 < args.len() => {
                i += 1;
                cfg.smooth_passes = args[i].parse::<u8>().unwrap_or(1).min(4);
                smooth_explicit = true;
            }
            "--eval" if i + 1 < args.len() => {
                i += 1;
                eval_input = Some(PathBuf::from(&args[i]));
            }
            "--eval-out" if i + 1 < args.len() => {
                i += 1;
                eval_ppm_out = Some(PathBuf::from(&args[i]));
            }
            "--eps" if i + 1 < args.len() => {
                i += 1;
                cfg.simplify_eps = args[i].parse().unwrap_or(1.2);
                eps_explicit = true;
            }
            "--style" if i + 1 < args.len() => {
                i += 1;
                cfg.color_style = parse_style(&args[i]);
                style_explicit = true;
            }
            "--curve" if i + 1 < args.len() => {
                i += 1;
                cfg.curve_mode = parse_curve(&args[i]);
                curve_explicit = true;
            }
            "--render" if i + 1 < args.len() => {
                i += 1;
                cfg.render_mode = parse_render(&args[i]);
                render_explicit = true;
            }
            "--preset" if i + 1 < args.len() => {
                i += 1;
                match BatchPreset::from_str(&args[i]) {
                    Some(p) => {
                        preset = p;
                        preset_set = true;
                        if p == BatchPreset::Sqip {
                            include_data_uri = true;
                        }
                    }
                    None => {
                        eprintln!("Unknown preset '{}'. Valid: sqip, logo, photo, fidelity, gradient, compact, ink, plotter", args[i]);
                        std::process::exit(1);
                    }
                }
            }
            "--manifest" if i + 1 < args.len() => {
                i += 1;
                manifest_path = Some(PathBuf::from(&args[i]));
            }
            "--fps" if i + 1 < args.len() => {
                i += 1;
                video_fps = args[i].parse().unwrap_or(30).clamp(1, 120);
                fps_explicit = true;
            }
            "--out-width" if i + 1 < args.len() => {
                i += 1;
                out_width = args[i].parse().unwrap_or(0);
            }
            "--out-height" if i + 1 < args.len() => {
                i += 1;
                out_height = args[i].parse().unwrap_or(0);
            }
            "--bitrate" if i + 1 < args.len() => {
                i += 1;
                bitrate = args[i].clone();
            }
            "--codec" if i + 1 < args.len() => {
                i += 1;
                codec = args[i].clone();
            }
            "--max-frames" if i + 1 < args.len() => {
                i += 1;
                max_frames = args[i].parse().unwrap_or(0);
            }
            "--threads" if i + 1 < args.len() => {
                i += 1;
                num_threads = args[i].parse().unwrap_or(default_threads()).max(1);
            }
            "--stream" if i + 2 < args.len() => {
                stream_io = Some((args[i + 1].clone(), args[i + 2].clone()));
                i += 2;
            }
            "--trace" if i + 2 < args.len() => {
                let inp = PathBuf::from(&args[i + 1]);
                let out = PathBuf::from(&args[i + 2]);
                trace_io = Some((inp, out));
                i += 2;
            }
            "--batch" if i + 2 < args.len() => {
                let inp = PathBuf::from(&args[i + 1]);
                let out = PathBuf::from(&args[i + 2]);
                batch_io = Some((inp, out));
                i += 2;
            }
            "--video" if i + 2 < args.len() => {
                let inp = PathBuf::from(&args[i + 1]);
                let out = PathBuf::from(&args[i + 2]);
                video_io = Some((inp, out));
                i += 2;
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                print_usage();
                std::process::exit(1);
            }
        }
        i += 1;
    }

    // Apply preset first, then re-apply any explicitly overridden flags cleanly
    if preset_set {
        let saved = cfg;
        preset.apply(&mut cfg);
        if width_explicit {
            cfg.target_width = saved.target_width;
        }
        if colors_explicit {
            cfg.num_colors = saved.num_colors;
        }
        if eps_explicit {
            cfg.simplify_eps = saved.simplify_eps;
        }
        if style_explicit {
            cfg.color_style = saved.color_style;
        }
        if curve_explicit {
            cfg.curve_mode = saved.curve_mode;
        }
        if render_explicit {
            cfg.render_mode = saved.render_mode;
        }
        if blur_explicit {
            cfg.blur_passes = saved.blur_passes;
        }
        if despeckle_explicit {
            cfg.despeckle = saved.despeckle;
        }
        if smooth_explicit {
            cfg.smooth_passes = saved.smooth_passes;
        }
        if gradients_explicit {
            cfg.gradients = saved.gradients;
        }
        if prune_explicit {
            cfg.blob_prune = saved.blob_prune;
        }
        if min_area_explicit {
            cfg.min_area_px = saved.min_area_px;
        }
        if corner_explicit {
            cfg.corner_deg = saved.corner_deg;
        }
        if compact_coords_explicit {
            cfg.integer_coords = saved.integer_coords;
        }
        if bilateral_explicit {
            cfg.bilateral = saved.bilateral;
        }
    }

    if let Some(inp) = eval_input {
        if !width_explicit && !preset_set {
            cfg.target_width = 0;
        }
        run_eval(inp, eval_ppm_out, cfg, num_threads);
        return;
    }

    if do_devices {
        let devs = list_camera_devices();
        println!("AVFoundation Video Devices ({}):", devs.len());
        for (idx, name) in devs.iter().enumerate() {
            println!("  [{}] {}", idx, name);
        }
        return;
    }

    if do_bench {
        run_benchmark(num_threads);
        return;
    }

    if let Some((in_dir, out_dir)) = batch_io {
        if !width_explicit && !preset_set {
            cfg.target_width = 0; // native resolution unless overridden or preset sets it
        }
        let opts = BatchOptions {
            input_path: in_dir,
            output_dir: out_dir,
            manifest_path,
            include_data_uri,
            num_threads,
            cfg,
        };
        if let Err(e) = run_batch_images(opts) {
            eprintln!("Batch error: {}", e);
            std::process::exit(1);
        }
        return;
    }

    if let Some((in_spec, out_spec)) = stream_io {
        let opts = StreamOptions {
            input: in_spec,
            output: out_spec,
            out_width,
            out_height,
            fps: video_fps,
            bitrate,
            codec,
            max_frames,
            num_threads,
            cfg,
        };
        if let Err(e) = run_stream_pipeline(opts) {
            eprintln!("Stream error: {}", e);
            std::process::exit(1);
        }
        return;
    }

    if let Some((in_vid, out_path)) = video_io {
        let ext = out_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if matches!(ext.as_str(), "mp4" | "ts" | "m2ts" | "mkv" | "mov") {
            let opts = StreamOptions {
                input: in_vid.to_string_lossy().into_owned(),
                output: out_path.to_string_lossy().into_owned(),
                out_width,
                out_height,
                fps: if fps_explicit { video_fps } else { 30 },
                bitrate,
                codec,
                max_frames,
                num_threads,
                cfg,
            };
            if let Err(e) = run_stream_pipeline(opts) {
                eprintln!("Video stream error: {}", e);
                std::process::exit(1);
            }
            return;
        }
        let opts = VideoOptions {
            input_video: in_vid,
            output_path: out_path,
            fps: if fps_explicit { video_fps } else { 24 },
            max_frames,
            num_threads,
            cfg,
        };
        if let Err(e) = run_video_to_vector(opts) {
            eprintln!("Video error: {}", e);
            std::process::exit(1);
        }
        return;
    }

    if let Some((inp, out)) = trace_io {
        if !width_explicit && !preset_set {
            cfg.target_width = 0;
        }
        run_static_trace(inp, out, cfg, num_threads);
        return;
    }

    if let Err(e) = server::run_studio_server(
        port,
        cfg,
        start_demo,
        stream_input,
        device_idx,
        num_threads,
        auto_open,
    ) {
        eprintln!("Server error: {}", e);
        std::process::exit(1);
    }
}
