//! High-throughput multi-core Batch Image → SVG processor (with SQIP/Logo/Photo/Ink/Plotter presets
//! & JSON manifest export) + Zero-temp-file Streaming Video → Vector (HTML5 Player / Animated SVG / SVG Sequence).

use std::fs;
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

use crate::curve::CurveMode;
use crate::image_io::load_image_rgba;
use crate::palette::ColorStyle;
use crate::simd::PixelFormat;
use crate::svg::RenderMode;
use crate::tracer::{TracerConfig, TracerEngine};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchPreset {
    Default,
    Sqip,
    Logo,
    Photo,
    Fidelity,
    Gradient,
    Compact,
    Ink,
    Plotter,
}

impl BatchPreset {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "sqip" | "placeholder" => Some(Self::Sqip),
            "logo" | "icon" => Some(Self::Logo),
            "photo" | "illustration" => Some(Self::Photo),
            "fidelity" | "ultra" | "hq" | "90" => Some(Self::Fidelity),
            "gradient" | "gradients" | "smooth" => Some(Self::Gradient),
            "compact" | "min" | "web" | "tiny" => Some(Self::Compact),
            "ink" | "sketch" => Some(Self::Ink),
            "plotter" | "cnc" | "laser" => Some(Self::Plotter),
            "default" => Some(Self::Default),
            _ => None,
        }
    }

    pub fn apply(self, cfg: &mut TracerConfig) {
        cfg.mirror = false;
        cfg.temporal_smooth = false;
        match self {
            Self::Default => {}
            Self::Sqip => {
                // Ultra-tiny 1-3 KB blur-up SVG placeholders for web build pipelines
                cfg.target_width = 160;
                cfg.num_colors = 6;
                cfg.blur_passes = 2;
                cfg.despeckle = true;
                cfg.min_area_px = 8;
                cfg.smooth_passes = 1;
                cfg.simplify_eps = 1.8;
                cfg.curve_mode = CurveMode::SmoothQuad;
                cfg.render_mode = RenderMode::FillPure;
                cfg.color_style = ColorStyle::Natural;
            }
            Self::Logo => {
                // Crisp high-fidelity logos & UI icons
                cfg.target_width = 0; // native resolution
                cfg.num_colors = 12;
                cfg.blur_passes = 0;
                cfg.despeckle = false;
                cfg.min_area_px = 2;
                cfg.smooth_passes = 1;
                cfg.simplify_eps = 0.7;
                cfg.corner_deg = 105.0;
                cfg.curve_mode = CurveMode::SmoothQuad;
                cfg.render_mode = RenderMode::FillSeamFree;
                cfg.color_style = ColorStyle::Natural;
            }
            Self::Photo => {
                // High-detail smooth vector illustration (~90% SSIM)
                cfg.target_width = 960;
                cfg.num_colors = 32;
                cfg.blur_passes = 0;
                cfg.despeckle = true;
                cfg.min_area_px = 1;
                cfg.smooth_passes = 1;
                cfg.simplify_eps = 0.5;
                cfg.curve_mode = CurveMode::SmoothCubic;
                cfg.render_mode = RenderMode::FillSeamFree;
                cfg.color_style = ColorStyle::Natural;
            }
            Self::Fidelity => {
                // Photorealistic 91–97% SSIM vector fidelity (64 perceptual L2 colors + zero-overshoot Cubic + gradients)
                cfg.target_width = 0; // native resolution
                cfg.num_colors = 64;
                cfg.blur_passes = 0;
                cfg.despeckle = true;
                cfg.min_area_px = 1;
                cfg.smooth_passes = 1;
                cfg.simplify_eps = 0.35;
                cfg.corner_deg = 115.0;
                cfg.curve_mode = CurveMode::SmoothCubic;
                cfg.render_mode = RenderMode::FillSeamFree;
                cfg.color_style = ColorStyle::Natural;
                cfg.gradients = true;
            }
            Self::Gradient => {
                // Silky continuous-tone vector gradients with compact layer count!
                cfg.target_width = 960;
                cfg.num_colors = 24;
                cfg.blur_passes = 0;
                cfg.despeckle = true;
                cfg.min_area_px = 1;
                cfg.smooth_passes = 1;
                cfg.simplify_eps = 0.5;
                cfg.corner_deg = 115.0;
                cfg.curve_mode = CurveMode::SmoothCubic;
                cfg.render_mode = RenderMode::FillSeamFree;
                cfg.color_style = ColorStyle::Natural;
                cfg.gradients = true;
            }
            Self::Compact => {
                // Lowest object count & <20% original file size at 90%+ SSIM!
                // Combines global + local linear/radial gradients, distortion-budgeted CCL R-D
                // pruning, spatial snake-ordered contours, integer SVG coords, and `t` shorthands.
                cfg.target_width = 0; // native resolution for crisp text & 90%+ SSIM
                cfg.num_colors = 48;
                cfg.blur_passes = 0;
                cfg.despeckle = true;
                cfg.min_area_px = 3;
                cfg.smooth_passes = 1;
                cfg.simplify_eps = 0.75;
                cfg.corner_deg = 115.0;
                cfg.curve_mode = CurveMode::SmoothQuad;
                cfg.render_mode = RenderMode::FillSeamFree;
                cfg.color_style = ColorStyle::Natural;
                cfg.gradients = true;
                cfg.blob_prune = 600;
                cfg.integer_coords = true;
                cfg.bilateral = 0;
            }
            Self::Ink => {
                cfg.target_width = 720;
                cfg.blur_passes = 1;
                cfg.despeckle = true;
                cfg.min_area_px = 4;
                cfg.simplify_eps = 1.0;
                cfg.color_style = ColorStyle::InkSketch;
                cfg.render_mode = RenderMode::FillSeamFree;
                cfg.edge_threshold = 78;
            }
            Self::Plotter => {
                // Clean vector outlines for pen plotters / laser cutters
                cfg.target_width = 720;
                cfg.num_colors = 6;
                cfg.blur_passes = 1;
                cfg.despeckle = true;
                cfg.min_area_px = 10;
                cfg.smooth_passes = 1;
                cfg.simplify_eps = 1.1;
                cfg.curve_mode = CurveMode::SmoothQuad;
                cfg.render_mode = RenderMode::Wireframe;
                cfg.color_style = ColorStyle::Natural;
            }
        }
    }
}

pub struct BatchOptions {
    pub input_path: PathBuf,
    pub output_dir: PathBuf,
    pub manifest_path: Option<PathBuf>,
    pub include_data_uri: bool,
    pub num_threads: usize,
    pub cfg: TracerConfig,
}

struct ManifestEntry {
    source_rel: String,
    svg_rel: String,
    width: usize,
    height: usize,
    contours: usize,
    nodes: usize,
    svg_bytes: usize,
    trace_us: u32,
    data_uri: Option<String>,
}

fn is_supported_image(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "heic" | "tif" | "tiff" | "gif" | "bmp" | "ppm"
    )
}

fn collect_images(root: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if root.is_file() {
        if is_supported_image(root) {
            out.push(root.to_path_buf());
        }
        return Ok(());
    }
    if !root.is_dir() {
        return Err(format!("Input path does not exist: {}", root.display()));
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = fs::read_dir(&dir)
            .map_err(|e| format!("Failed to read {}: {}", dir.display(), e))?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if is_supported_image(&p) {
                out.push(p);
            }
        }
    }
    out.sort();
    Ok(())
}

/// Runs a parallel worker-per-core batch image → SVG pipeline!
/// Each core runs its own dedicated 1-thread NEON `TracerEngine` for zero inter-image barrier overhead.
pub fn run_batch_images(opts: BatchOptions) -> Result<(), String> {
    let mut files = Vec::new();
    collect_images(&opts.input_path, &mut files)?;
    if files.is_empty() {
        return Err(format!(
            "No supported images found in {}",
            opts.input_path.display()
        ));
    }

    fs::create_dir_all(&opts.output_dir)
        .map_err(|e| format!("Failed to create {}: {}", opts.output_dir.display(), e))?;

    let base_root = if opts.input_path.is_dir() {
        opts.input_path.clone()
    } else {
        opts.input_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    };

    let total_files = files.len();
    let workers = opts.num_threads.max(1).min(total_files);
    let next_idx = AtomicUsize::new(0);
    let ok_count = AtomicUsize::new(0);
    let err_count = AtomicUsize::new(0);
    let total_src_bytes = AtomicU64::new(0);
    let total_svg_bytes = AtomicU64::new(0);
    let total_pixels = AtomicU64::new(0);
    let total_trace_us = AtomicU64::new(0);
    let manifest_entries: Mutex<Vec<ManifestEntry>> = Mutex::new(Vec::with_capacity(
        if opts.manifest_path.is_some() {
            total_files
        } else {
            0
        },
    ));

    println!();
    println!(
        "  ⚡ HYPERTRACE Batch Engine — {} images across {} parallel NEON workers",
        total_files, workers
    );
    println!(
        "  Input : {}  →  Output : {}",
        opts.input_path.display(),
        opts.output_dir.display()
    );

    let t_wall = Instant::now();

    thread::scope(|scope| {
        for _ in 0..workers {
            let files_ref = &files;
            let base_ref = &base_root;
            let out_ref = &opts.output_dir;
            let next_ref = &next_idx;
            let ok_ref = &ok_count;
            let err_ref = &err_count;
            let src_b_ref = &total_src_bytes;
            let svg_b_ref = &total_svg_bytes;
            let px_ref = &total_pixels;
            let tr_us_ref = &total_trace_us;
            let man_ref = &manifest_entries;
            let want_manifest = opts.manifest_path.is_some();
            let want_uri = opts.include_data_uri;
            let base_cfg = opts.cfg;

            scope.spawn(move || {
                // Dedicated single-thread NEON engine per worker -> zero cross-thread lock contention!
                let mut engine = TracerEngine::new(1);

                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= files_ref.len() {
                        break;
                    }
                    let src_path = &files_ref[idx];
                    let rel = src_path
                        .strip_prefix(base_ref)
                        .unwrap_or_else(|_| Path::new(src_path.file_name().unwrap()));
                    let mut dst_rel = rel.to_path_buf();
                    dst_rel.set_extension("svg");
                    let dst_path = out_ref.join(&dst_rel);

                    if let Some(parent) = dst_path.parent() {
                        let _ = fs::create_dir_all(parent);
                    }

                    if let Ok(meta) = fs::metadata(src_path) {
                        src_b_ref.fetch_add(meta.len(), Ordering::Relaxed);
                    }

                    match load_image_rgba(src_path) {
                        Ok(img) => {
                            let mut cfg = base_cfg;
                            if cfg.target_width == 0 {
                                cfg.target_width = img.width;
                            }
                            cfg.mirror = false;
                            cfg.temporal_smooth = false;
                            engine.reset_temporal();

                            let st = engine.trace_frame(
                                &img.rgba,
                                img.width,
                                img.height,
                                img.width * 4,
                                PixelFormat::Rgba,
                                &cfg,
                            );

                            if let Err(e) = fs::write(&dst_path, &engine.svg_buf) {
                                eprintln!("  [err] write {}: {}", dst_path.display(), e);
                                err_ref.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }

                            ok_ref.fetch_add(1, Ordering::Relaxed);
                            svg_b_ref.fetch_add(st.svg_bytes as u64, Ordering::Relaxed);
                            px_ref.fetch_add((st.width * st.height) as u64, Ordering::Relaxed);
                            tr_us_ref.fetch_add(st.total_us as u64, Ordering::Relaxed);

                            if want_manifest {
                                let data_uri = if want_uri {
                                    let svg_str = String::from_utf8_lossy(&engine.svg_buf);
                                    Some(svg_to_data_uri(&svg_str))
                                } else {
                                    None
                                };
                                man_ref.lock().unwrap().push(ManifestEntry {
                                    source_rel: rel.to_string_lossy().into_owned(),
                                    svg_rel: dst_rel.to_string_lossy().into_owned(),
                                    width: st.width,
                                    height: st.height,
                                    contours: st.num_contours,
                                    nodes: st.num_nodes,
                                    svg_bytes: st.svg_bytes,
                                    trace_us: st.total_us,
                                    data_uri,
                                });
                            }
                        }
                        Err(e) => {
                            eprintln!("  [err] load {}: {}", src_path.display(), e);
                            err_ref.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });

    let wall_secs = t_wall.elapsed().as_secs_f64().max(1e-6);
    let ok = ok_count.load(Ordering::Relaxed);
    let errs = err_count.load(Ordering::Relaxed);
    let src_b = total_src_bytes.load(Ordering::Relaxed);
    let svg_b = total_svg_bytes.load(Ordering::Relaxed);
    let px = total_pixels.load(Ordering::Relaxed);
    let avg_trace_us = if ok > 0 {
        total_trace_us.load(Ordering::Relaxed) / ok as u64
    } else {
        0
    };

    if let Some(mpath) = &opts.manifest_path {
        let mut entries = manifest_entries.into_inner().unwrap();
        entries.sort_by(|a, b| a.source_rel.cmp(&b.source_rel));
        write_manifest_json(mpath, &entries)?;
        println!("  Manifest: {} ({} entries)", mpath.display(), entries.len());
    }

    println!("  ─────────────────────────────────────────────────────────────────");
    println!(
        "  Completed : {} ok, {} failed in {:.3}s  ({:.1} images/sec | {:.1} Mpx/sec)",
        ok,
        errs,
        wall_secs,
        ok as f64 / wall_secs,
        (px as f64 / 1_000_000.0) / wall_secs
    );
    println!(
        "  Trace Avg : {} µs/image (1-core NEON)  |  Output: {:.1} KB SVG ({:.2}× vs {:.1} KB input)",
        avg_trace_us,
        svg_b as f64 / 1024.0,
        src_b as f64 / svg_b.max(1) as f64,
        src_b as f64 / 1024.0
    );
    println!();

    Ok(())
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn svg_to_data_uri(svg: &str) -> String {
    let mut out = String::with_capacity(svg.len() + 32);
    out.push_str("data:image/svg+xml;utf8,");
    for b in svg.bytes() {
        match b {
            b'#' => out.push_str("%23"),
            b'"' => out.push('\''),
            b'<' => out.push_str("%3C"),
            b'>' => out.push_str("%3E"),
            b'%' => out.push_str("%25"),
            c => out.push(c as char),
        }
    }
    out
}

fn write_manifest_json(path: &Path, entries: &[ManifestEntry]) -> Result<(), String> {
    let mut out = String::with_capacity(entries.len() * 256 + 64);
    out.push_str("{\n");
    for (i, e) in entries.iter().enumerate() {
        out.push_str("  \"");
        out.push_str(&json_escape(&e.source_rel));
        out.push_str("\": {\n    \"svg\": \"");
        out.push_str(&json_escape(&e.svg_rel));
        out.push_str(&format!(
            "\",\n    \"width\": {},\n    \"height\": {},\n    \"contours\": {},\n    \"nodes\": {},\n    \"bytes\": {},\n    \"trace_us\": {}",
            e.width, e.height, e.contours, e.nodes, e.svg_bytes, e.trace_us
        ));
        if let Some(uri) = &e.data_uri {
            out.push_str(",\n    \"data_uri\": \"");
            out.push_str(&json_escape(uri));
            out.push('"');
        }
        out.push_str("\n  }");
        if i + 1 < entries.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("}\n");
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(path, out).map_err(|e| format!("Failed to write {}: {}", path.display(), e))
}

// ============================================================================
// Streaming Video -> Vector (HTML5 Interactive Player / Animated SVG / Frame Seq)
// ============================================================================

pub struct VideoOptions {
    pub input_video: PathBuf,
    pub output_path: PathBuf,
    pub fps: u32,
    pub max_frames: usize,
    pub num_threads: usize,
    pub cfg: TracerConfig,
}

fn probe_video_dimensions(input: &Path) -> Result<(usize, usize), String> {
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
        ])
        .arg(input)
        .output()
        .map_err(|e| format!("Failed to run ffprobe (is ffmpeg installed?): {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "ffprobe failed on {}: {}",
            input.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let trimmed = s.trim();
    let (ws, hs) = trimmed
        .split_once('x')
        .ok_or_else(|| format!("Unexpected ffprobe output: '{}'", trimmed))?;
    let w: usize = ws.parse().map_err(|_| "Invalid video width")?;
    let h: usize = hs.parse().map_err(|_| "Invalid video height")?;
    Ok((w, h))
}

/// Pipes decoded RGBA frames from `ffmpeg` directly into our multi-core NEON TracerEngine
/// (zero temporary files!) and outputs `.html` interactive vector video, `.svg` CSS-animated vector,
/// or a directory of numbered `.svg` frames!
pub fn run_video_to_vector(opts: VideoOptions) -> Result<(), String> {
    let (src_w, src_h) = probe_video_dimensions(&opts.input_video)?;
    let target_w = if opts.cfg.target_width == 0 {
        src_w.min(640)
    } else {
        opts.cfg.target_width.clamp(64, 1920).min(src_w)
    };
    let target_w = (target_w & !1).max(2);
    let target_h = ((src_h * target_w) / src_w.max(1)).max(2);
    let target_h = (target_h & !1).max(2);

    let ext = opts
        .output_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    enum VideoOutKind {
        HtmlPlayer,
        AnimatedSvg,
        FrameDir,
    }
    let out_kind = match ext.as_str() {
        "html" | "htm" => VideoOutKind::HtmlPlayer,
        "svg" => VideoOutKind::AnimatedSvg,
        _ => VideoOutKind::FrameDir,
    };

    if matches!(out_kind, VideoOutKind::FrameDir) {
        fs::create_dir_all(&opts.output_path)
            .map_err(|e| format!("Failed to create {}: {}", opts.output_path.display(), e))?;
    } else if let Some(parent) = opts.output_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }

    let vf = format!("scale={}:{},fps={}", target_w, target_h, opts.fps.max(1));
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&opts.input_video)
        .args(["-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("Failed to spawn ffmpeg: {}", e))?;

    let stdout = child.stdout.take().ok_or("Missing ffmpeg stdout")?;
    let mut reader = BufReader::with_capacity(target_w * target_h * 4 * 2, stdout);
    let mut frame_buf = vec![0u8; target_w * target_h * 4];

    let mut engine = TracerEngine::new(opts.num_threads);
    let mut cfg = opts.cfg;
    cfg.target_width = target_w;
    cfg.mirror = false;
    cfg.temporal_smooth = true;

    let mut collected_svgs: Vec<String> = Vec::new();
    let mut frame_count = 0usize;
    let mut total_svg_bytes = 0usize;
    let mut total_trace_us = 0u64;

    println!();
    println!(
        "  ⚡ HYPERTRACE Video → Vector Pipeline ({}×{} @ {} fps → {})",
        target_w,
        target_h,
        opts.fps,
        opts.output_path.display()
    );
    let t_start = Instant::now();

    loop {
        if opts.max_frames > 0 && frame_count >= opts.max_frames {
            let _ = child.kill();
            break;
        }
        if reader.read_exact(&mut frame_buf).is_err() {
            break;
        }
        let st = engine.trace_frame(
            &frame_buf,
            target_w,
            target_h,
            target_w * 4,
            PixelFormat::Rgba,
            &cfg,
        );
        frame_count += 1;
        total_svg_bytes += st.svg_bytes;
        total_trace_us += st.total_us as u64;

        match out_kind {
            VideoOutKind::FrameDir => {
                let p = opts
                    .output_path
                    .join(format!("frame_{:06}.svg", frame_count));
                fs::write(&p, &engine.svg_buf)
                    .map_err(|e| format!("Failed to write {}: {}", p.display(), e))?;
            }
            VideoOutKind::HtmlPlayer | VideoOutKind::AnimatedSvg => {
                collected_svgs.push(String::from_utf8_lossy(&engine.svg_buf).into_owned());
            }
        }
    }

    let _ = child.wait();
    if frame_count == 0 {
        return Err("No frames decoded from video".into());
    }

    match out_kind {
        VideoOutKind::HtmlPlayer => {
            write_vector_video_html(&opts.output_path, &collected_svgs, opts.fps)?;
        }
        VideoOutKind::AnimatedSvg => {
            write_animated_svg(&opts.output_path, &collected_svgs, target_w, target_h, opts.fps)?;
        }
        VideoOutKind::FrameDir => {}
    }

    let wall_secs = t_start.elapsed().as_secs_f64().max(1e-6);
    let avg_us = total_trace_us / frame_count as u64;
    let raw_rgb_total = frame_count * target_w * target_h * 3;
    println!("  ─────────────────────────────────────────────────────────────────");
    println!(
        "  Traced    : {} frames in {:.2}s ({:.1} fps end-to-end | avg trace = {} µs -> {:.0} fps engine)",
        frame_count,
        wall_secs,
        frame_count as f64 / wall_secs,
        avg_us,
        1_000_000.0 / avg_us.max(1) as f64
    );
    println!(
        "  Size      : {:.1} KB total SVG ({:.1} KB/frame, {:.1}× smaller than raw RGB)",
        total_svg_bytes as f64 / 1024.0,
        (total_svg_bytes as f64 / frame_count as f64) / 1024.0,
        raw_rgb_total as f64 / total_svg_bytes.max(1) as f64
    );
    println!();
    Ok(())
}

fn write_vector_video_html(path: &Path, frames: &[String], fps: u32) -> Result<(), String> {
    let mut f = fs::File::create(path)
        .map_err(|e| format!("Failed to create {}: {}", path.display(), e))?;
    let header = format!(
        r#"<!DOCTYPE html><html><head><meta charset="utf-8"><title>HyperTrace Vector Video ({n} frames)</title>
<style>body{{margin:0;background:#080a10;color:#eef2ff;font-family:system-ui,sans-serif;display:flex;flex-direction:column;height:100vh}}
#v{{flex:1;display:flex;align-items:center;justify-content:center;overflow:hidden;padding:16px}}#v svg{{max-width:100%;max-height:100%;border-radius:10px;box-shadow:0 20px 60px rgba(0,0,0,.6)}}
.bar{{display:flex;gap:12px;align-items:center;padding:10px 16px;background:#101522;border-top:1px solid rgba(255,255,255,.08)}}
button{{background:#1c2538;color:#fff;border:1px solid rgba(255,255,255,.15);border-radius:6px;padding:6px 12px;cursor:pointer;font-weight:600}}
input[type=range]{{flex:1;accent-color:#38bdf8}}</style></head><body>
<div id="v"></div><div class="bar"><button id="p">⏸ Pause</button><input id="s" type="range" min="0" max="{max}" value="0">
<span id="info">1 / {n} @ {fps}fps</span><button id="dl">⬇ Download Frame .svg</button></div>
<script>const F=["#,
        n = frames.len(),
        max = frames.len().saturating_sub(1),
        fps = fps
    );
    f.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
    for (i, svg) in frames.iter().enumerate() {
        if i > 0 {
            f.write_all(b",").map_err(|e| e.to_string())?;
        }
        f.write_all(b"\"").map_err(|e| e.to_string())?;
        f.write_all(json_escape(svg).as_bytes())
            .map_err(|e| e.to_string())?;
        f.write_all(b"\"").map_err(|e| e.to_string())?;
    }
    let footer = format!(
        r#"];let i=0,play=true,fps={fps};const v=document.getElementById('v'),s=document.getElementById('s'),info=document.getElementById('info');
function show(idx){{i=(idx+F.length)%F.length;v.innerHTML=F[i];s.value=i;info.textContent=(i+1)+' / '+F.length+' @ '+fps+'fps';}}
document.getElementById('p').onclick=()=>{{play=!play;document.getElementById('p').textContent=play?'⏸ Pause':'▶ Play';}};
s.oninput=()=>{{play=false;document.getElementById('p').textContent='▶ Play';show(+s.value);}};
document.getElementById('dl').onclick=()=>{{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([F[i]],{{type:'image/svg+xml'}}));a.download='frame-'+i+'.svg';a.click();}};
show(0);setInterval(()=>{{if(play)show(i+1);}},1000/fps);</script></body></html>"#,
        fps = fps
    );
    f.write_all(footer.as_bytes()).map_err(|e| e.to_string())?;
    Ok(())
}

/// Emits a zero-JavaScript standalone animated SVG using CSS step keyframes!
fn write_animated_svg(
    path: &Path,
    frames: &[String],
    w: usize,
    h: usize,
    fps: u32,
) -> Result<(), String> {
    let n = frames.len().max(1);
    let dur = n as f64 / fps.max(1) as f64;
    let pct_on = 100.0 / n as f64;

    let mut f = fs::File::create(path)
        .map_err(|e| format!("Failed to create {}: {}", path.display(), e))?;
    let head = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w} {h}\" width=\"{w}\" height=\"{h}\">\
        <style>.f{{opacity:0;animation:ht {dur:.3}s steps(1,end) infinite}}\
        @keyframes ht{{0%{{opacity:1}}{pct:.4}%{{opacity:0}}100%{{opacity:0}}}}</style>",
        w = w,
        h = h,
        dur = dur,
        pct = pct_on
    );
    f.write_all(head.as_bytes()).map_err(|e| e.to_string())?;

    for (i, svg) in frames.iter().enumerate() {
        // Strip outer <svg ...> and </svg> to wrap inner shapes in <g class="f" style="animation-delay:...">
        let inner = svg
            .find('>')
            .and_then(|s| svg.rfind("</svg>").map(|e| &svg[s + 1..e]))
            .unwrap_or("");
        let delay = -(dur - (i as f64 / fps.max(1) as f64));
        let group = format!(
            "<g class=\"f\" style=\"animation-delay:{:.4}s\">{}</g>",
            delay, inner
        );
        f.write_all(group.as_bytes()).map_err(|e| e.to_string())?;
    }
    f.write_all(b"</svg>").map_err(|e| e.to_string())?;
    Ok(())
}
