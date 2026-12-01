//! High-level TracerEngine orchestrating:
//!  - Fast direct-sample adaptive palette (~4µs, zero 32KB LUT rebuild!)
//!  - Mega-Fused Planar NEON L1 Streaming Pipeline (decode + 2x downsample + mirror + 3x3 blur
//!    + pure-NEON quantize + despeckle + edge seed scan + color histogram in ONE parallel pass!)
//!  - LPT load-balanced parallel per-color fused contour→smooth→RDP→Bezier→SVG serialization!

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::ccl::CclWorkspace;
use crate::contour::{
    trace_color_contours, trace_color_contours_spatial, ParallelContourWorkspace, Pt16,
};
use crate::curve::{fit_contour, CurveMode, CurveScratch, PathCmd};
use crate::fused::{run_mega_fused_pipeline, FusedWorkspace};
use crate::gradient::{GradientWorkspace, LayerFill, LinearGradient, RadialGradient};
use crate::palette::{ColorStyle, PaletteEngine, Rgb, MAX_COLORS};
use crate::pool::FastPool;
use crate::simd::{
    bilateral_3x3_rgba, blur_3x3_rgba, blur_and_quantize_fused, despeckle_padded_labels,
    preprocess_frame, quantize_rgba_to_padded_labels, sobel_ink_to_padded_labels, PixelFormat,
};
use crate::svg::{assemble_svg, PathWriter, RenderMode};

#[cfg(target_os = "macos")]
extern "C" {
    fn ht_rasterize_vector_bgra(
        trace_w: u32,
        trace_h: u32,
        out_w: u32,
        out_h: u32,
        bg_r: u8,
        bg_g: u8,
        bg_b: u8,
        render_mode: u32,
        seam_stroke_w: f32,
        cmd_stream: *const u8,
        cmd_len: usize,
        out_bgra: *mut u8,
    ) -> i32;
}

/// Binary vector frame snapshot (used for zero-XML CoreGraphics MPEG/H.264 rasterization).
#[derive(Clone)]
pub struct VectorCmdFrame {
    pub trace_w: usize,
    pub trace_h: usize,
    pub bg_rgb: Rgb,
    pub render_mode: RenderMode,
    pub seam_stroke_w: f32,
    pub cmds: Vec<u8>,
}

impl VectorCmdFrame {
    /// Hardware-rasterizes this vector frame directly into a premultiplied BGRA8888 buffer
    /// at ANY output resolution (`out_w × out_h`, e.g., 720p/1080p/4K) with zero XML parsing!
    pub fn rasterize_bgra(&self, out_w: usize, out_h: usize, out_bgra: &mut [u8]) -> Result<(), String> {
        let needed = out_w * out_h * 4;
        if out_bgra.len() < needed {
            return Err("Output BGRA buffer too small".into());
        }
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe {
                ht_rasterize_vector_bgra(
                    self.trace_w as u32,
                    self.trace_h as u32,
                    out_w as u32,
                    out_h as u32,
                    self.bg_rgb.r,
                    self.bg_rgb.g,
                    self.bg_rgb.b,
                    self.render_mode as u32,
                    self.seam_stroke_w,
                    self.cmds.as_ptr(),
                    self.cmds.len(),
                    out_bgra.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(format!("CoreGraphics rasterizer failed with code {}", rc));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err("Native CoreGraphics vector rasterizer requires macOS".into())
        }
    }
}

#[inline(always)]
fn push_bin_cmd(buf: &mut Vec<u8>, cmd: PathCmd) {
    match cmd {
        PathCmd::MoveTo(x, y) => {
            buf.push(0x01);
            buf.extend_from_slice(&x.to_ne_bytes());
            buf.extend_from_slice(&y.to_ne_bytes());
        }
        PathCmd::LineTo(x, y) => {
            buf.push(0x02);
            buf.extend_from_slice(&x.to_ne_bytes());
            buf.extend_from_slice(&y.to_ne_bytes());
        }
        PathCmd::QuadTo(cx, cy, ex, ey) => {
            buf.push(0x03);
            buf.extend_from_slice(&cx.to_ne_bytes());
            buf.extend_from_slice(&cy.to_ne_bytes());
            buf.extend_from_slice(&ex.to_ne_bytes());
            buf.extend_from_slice(&ey.to_ne_bytes());
        }
        PathCmd::CubicTo(c1x, c1y, c2x, c2y, ex, ey) => {
            buf.push(0x04);
            buf.extend_from_slice(&c1x.to_ne_bytes());
            buf.extend_from_slice(&c1y.to_ne_bytes());
            buf.extend_from_slice(&c2x.to_ne_bytes());
            buf.extend_from_slice(&c2y.to_ne_bytes());
            buf.extend_from_slice(&ex.to_ne_bytes());
            buf.extend_from_slice(&ey.to_ne_bytes());
        }
        PathCmd::Close => {
            buf.push(0x05);
        }
    }
}

#[inline(always)]
fn push_grad_payload(buf: &mut Vec<u8>, opcode: u8, g: LinearGradient) {
    let ns = (g.num_stops as usize).clamp(2, g.stops.len());
    buf.push(opcode);
    buf.push(ns as u8);
    buf.extend_from_slice(&g.x1.to_ne_bytes());
    buf.extend_from_slice(&g.y1.to_ne_bytes());
    buf.extend_from_slice(&g.x2.to_ne_bytes());
    buf.extend_from_slice(&g.y2.to_ne_bytes());
    for s in &g.stops[..ns] {
        buf.push(s.offset_pct);
        buf.push(s.rgb.r);
        buf.push(s.rgb.g);
        buf.push(s.rgb.b);
    }
}

#[inline(always)]
fn push_radial_payload(buf: &mut Vec<u8>, opcode: u8, g: RadialGradient) {
    let ns = (g.num_stops as usize).clamp(2, g.stops.len());
    buf.push(opcode);
    buf.push(ns as u8);
    buf.extend_from_slice(&g.cx.to_ne_bytes());
    buf.extend_from_slice(&g.cy.to_ne_bytes());
    buf.extend_from_slice(&g.r.to_ne_bytes());
    for s in &g.stops[..ns] {
        buf.push(s.offset_pct);
        buf.push(s.rgb.r);
        buf.push(s.rgb.g);
        buf.push(s.rgb.b);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TracerConfig {
    /// Target working width (default 640 -> exact 2x NEON downsample from 1280x720 webcam!).
    pub target_width: usize,
    /// Number of quantized colors (2..=32). Default: 10.
    pub num_colors: usize,
    /// Number of NEON 3x3 binomial denoise passes before quantization (0..=3). Default: 1.
    pub blur_passes: u8,
    /// Run NEON 3x3 majority despeckle on quantized label grid. Default: true.
    pub despeckle: bool,
    /// Minimum contour area in pixels (smaller noise loops dropped on-the-fly). Default: 6.
    pub min_area_px: u32,
    /// Number of symmetric staircase-elimination smoothing passes (0..=3). Default: 1.
    pub smooth_passes: u8,
    /// Ramer-Douglas-Peucker simplification epsilon in pixels. Default: 1.2.
    pub simplify_eps: f32,
    /// Sharp corner detection threshold in degrees. Default: 115.0.
    pub corner_deg: f32,
    /// Curve output type (SmoothQuad / SmoothCubic / Polygon).
    pub curve_mode: CurveMode,
    /// Visual SVG style (FillSeamFree / FillPure / Wireframe / CelOutline).
    pub render_mode: RenderMode,
    /// Color palette style (Natural / PopArt / Cyberpunk / Blueprint / InkSketch / etc.).
    pub color_style: ColorStyle,
    /// Edge threshold for InkSketch Sobel mode (20..220). Default: 78.
    pub edge_threshold: u8,
    /// Temporal palette smoothing across frames (eliminates webcam color flicker!).
    pub temporal_smooth: bool,
    /// Horizontal mirror (selfie mode).
    pub mirror: bool,
    /// Fit per-layer SVG `<linearGradient>` / `<radialGradient>` via parallel OLS (< 25µs!).
    pub gradients: bool,
    /// Rate-distortion CCL small-blob absorption threshold (0 = off; 100..2000 = compact mode).
    /// Absorbs small low-contrast blobs (`area * perceptual_dRGB² < blob_prune * 1000`) into their
    /// dominant boundary neighbor while preserving high-contrast fine text and crisp edges.
    pub blob_prune: u32,
    /// Snap SVG path coordinates to integer pixels (eliminates `.5` suffixes -> -25% SVG bytes).
    pub integer_coords: bool,
    /// Optional 3×3 edge-preserving bilateral pre-denoise L1 RGB range threshold (0 = off; 30..80).
    pub bilateral: u8,
}

impl Default for TracerConfig {
    fn default() -> Self {
        Self {
            target_width: 960,
            num_colors: 14,
            blur_passes: 1,
            despeckle: true,
            min_area_px: 8,
            smooth_passes: 1,
            simplify_eps: 1.0,
            corner_deg: 115.0,
            curve_mode: CurveMode::SmoothQuad,
            render_mode: RenderMode::FillSeamFree,
            color_style: ColorStyle::Natural,
            edge_threshold: 78,
            temporal_smooth: true,
            mirror: true,
            gradients: false,
            blob_prune: 0,
            integer_coords: false,
            bilateral: 0,
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TraceStats {
    pub width: usize,
    pub height: usize,
    pub preprocess_us: u32,
    pub palette_us: u32,
    pub quantize_us: u32,
    pub grad_us: u32,
    pub ccl_us: u32,
    pub contour_us: u32,
    pub curve_svg_us: u32,
    pub total_us: u32,
    pub num_contours: usize,
    pub num_nodes: usize,
    pub num_colors: usize,
    pub svg_bytes: usize,
    pub raw_rgb_bytes: usize,
}

pub struct TracerEngine {
    pool: FastPool,
    palette: PaletteEngine,
    fused_ws: FusedWorkspace,
    contour_ws: ParallelContourWorkspace,
    grad_ws: GradientWorkspace,
    ccl_ws: CclWorkspace,

    // Legacy fallback buffers (only allocated if InkSketch or blur_passes >= 2 is used!)
    rgba_a: Vec<u8>,
    rgba_b: Vec<u8>,
    rgba_tmp: Vec<u8>,
    luma: Vec<u8>,

    // Primary padded label grid (only 1 buffer needed in Mega-Fused mode!)
    labels_a: Vec<u8>,
    labels_b: Vec<u8>,

    // Per-color output path/command buffers (lazily allocated only for active colors!)
    color_paths: [Vec<u8>; MAX_COLORS],
    color_cmds: [Vec<u8>; MAX_COLORS],
    // Per-worker L1-hot reusable curve & contour scratch buffers (1 per thread, NOT 1 per color!)
    worker_scratches: Vec<CurveScratch>,
    worker_raw_pts: Vec<Vec<Pt16>>,

    // Final SVG output buffer (reused every frame!)
    pub svg_buf: Vec<u8>,
    // Final binary vector command buffer (reused when MPEG/video raster output is enabled!)
    pub last_cmd_frame: VectorCmdFrame,
    // Hysteresis for dominant background color (prevents frame-to-frame bg flip-flop!)
    prev_dominant_color: usize,
}

impl TracerEngine {
    pub fn new(num_threads: usize) -> Self {
        let pool = FastPool::new(num_threads);
        let n_workers = pool.num_threads().max(1);
        let mut worker_scratches = Vec::with_capacity(n_workers);
        let mut worker_raw_pts = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            worker_scratches.push(CurveScratch::new());
            worker_raw_pts.push(Vec::with_capacity(2048));
        }
        Self {
            pool,
            palette: PaletteEngine::new(),
            fused_ws: FusedWorkspace::new(),
            contour_ws: ParallelContourWorkspace::new(),
            grad_ws: GradientWorkspace::new(),
            ccl_ws: CclWorkspace::new(),
            rgba_a: Vec::new(),
            rgba_b: Vec::new(),
            rgba_tmp: Vec::new(),
            luma: Vec::new(),
            labels_a: Vec::new(),
            labels_b: Vec::new(),
            color_paths: std::array::from_fn(|_| Vec::new()),
            color_cmds: std::array::from_fn(|_| Vec::new()),
            worker_scratches,
            worker_raw_pts,
            svg_buf: Vec::with_capacity(131072),
            last_cmd_frame: VectorCmdFrame {
                trace_w: 0,
                trace_h: 0,
                bg_rgb: Rgb::new(0, 0, 0),
                render_mode: RenderMode::FillSeamFree,
                seam_stroke_w: 1.15,
                cmds: Vec::new(),
            },
            prev_dominant_color: usize::MAX,
        }
    }

    #[allow(dead_code)]
    pub fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    pub fn reset_temporal(&mut self) {
        self.palette.reset_temporal();
        self.grad_ws.reset_temporal();
        self.prev_dominant_color = usize::MAX;
    }

    fn ensure_labels(&mut self, w: usize, h: usize) {
        let padded_len = (w + 2) * (h + 2);
        if self.labels_a.len() < padded_len {
            self.labels_a.resize(padded_len, 0);
        }
    }

    fn ensure_legacy_buffers(&mut self, w: usize, h: usize) {
        let rgba_len = w * h * 4;
        if self.rgba_a.len() < rgba_len {
            self.rgba_a.resize(rgba_len, 0);
            self.rgba_b.resize(rgba_len, 0);
            self.rgba_tmp.resize(rgba_len, 0);
        }
        let luma_len = w * h;
        if self.luma.len() < luma_len {
            self.luma.resize(luma_len, 0);
        }
        let padded_len = (w + 2) * (h + 2);
        if self.labels_b.len() < padded_len {
            self.labels_b.resize(padded_len, 0);
        }
    }

    /// Traces a raw RGBA or BGRA frame into an SVG byte slice stored in `self.svg_buf`.
    pub fn trace_frame(
        &mut self,
        src: &[u8],
        src_w: usize,
        src_h: usize,
        src_stride: usize,
        fmt: PixelFormat,
        cfg: &TracerConfig,
    ) -> TraceStats {
        self.trace_frame_ex(src, src_w, src_h, src_stride, fmt, cfg, true, false)
    }

    /// Traces a raw RGBA/BGRA frame with selectable outputs:
    ///   `emit_svg`: populate `self.svg_buf` (ASCII SVG)
    ///   `emit_cmds`: populate `self.last_cmd_frame` (compact binary vector commands for CoreGraphics MPEG/H.264)
    #[allow(clippy::too_many_arguments)]
    pub fn trace_frame_ex(
        &mut self,
        src: &[u8],
        src_w: usize,
        src_h: usize,
        src_stride: usize,
        fmt: PixelFormat,
        cfg: &TracerConfig,
        emit_svg: bool,
        emit_cmds: bool,
    ) -> TraceStats {
        let t_total = Instant::now();

        let target_w = cfg.target_width.clamp(64, 3840).min(src_w);
        let target_h = ((src_h * target_w) / src_w.max(1)).max(48);
        let target_h = (target_h & !1).max(2);

        self.ensure_labels(target_w, target_h);

        // Use the Mega-Fused Single-Pass Planar NEON L1 Pipeline for all standard modes up to 128 colors & 4K!
        let use_mega_fused = cfg.color_style != ColorStyle::InkSketch && cfg.blur_passes <= 1;
        // Use O(1) 5-bit Perceptual L2 LUT whenever K > 24 or static high-fidelity (> 14 colors);
        // for live temporal video with K <= 24, use zero-LUT 32px dual-chain NEON!
        let use_fused_lut = use_mega_fused
            && cfg.color_style == ColorStyle::Natural
            && (cfg.num_colors > 24 || (!cfg.temporal_smooth && cfg.num_colors > 14));

        // Stage 1: Adaptive Perceptual Palette (Variance-Minimizing Median-Cut + Weighted L2 K-Means)
        let t_pal = Instant::now();
        self.palette.update_palette_direct(
            src,
            src_w,
            src_h,
            src_stride,
            fmt,
            cfg.num_colors,
            cfg.color_style,
            cfg.temporal_smooth,
            use_fused_lut,
            &self.pool,
        );
        let palette_us = t_pal.elapsed().as_micros() as u32;

        let (preprocess_us, quantize_us, contour_us, dominant_color, use_labels_b) =
            if use_mega_fused && cfg.bilateral > 0 {
                // Edge-preserving 3×3 bilateral pre-denoise -> mega-fused LUT quantize + seeds!
                self.ensure_legacy_buffers(target_w, target_h);
                let t0 = Instant::now();
                preprocess_frame(
                    src,
                    src_w,
                    src_h,
                    src_stride,
                    fmt,
                    &mut self.rgba_a,
                    target_w,
                    target_h,
                    cfg.mirror,
                    &self.pool,
                );
                bilateral_3x3_rgba(
                    &self.rgba_a,
                    &mut self.rgba_b,
                    target_w,
                    target_h,
                    cfg.bilateral,
                    &self.pool,
                );
                let prep_us = t0.elapsed().as_micros() as u32;
                let t_fused = Instant::now();
                let lut_opt = if use_fused_lut {
                    Some(self.palette.lut.as_slice())
                } else {
                    None
                };
                let dom = run_mega_fused_pipeline(
                    &self.rgba_b,
                    target_w,
                    target_h,
                    target_w * 4,
                    PixelFormat::Rgba,
                    target_w,
                    target_h,
                    false,
                    cfg.blur_passes >= 1,
                    cfg.despeckle,
                    &self.palette.colors,
                    lut_opt,
                    cfg.color_style.is_luma_ramp(),
                    &mut self.labels_a,
                    &mut self.fused_ws,
                    &mut self.contour_ws,
                    &self.pool,
                );
                let fused_us = t_fused.elapsed().as_micros() as u32;
                (prep_us, fused_us, 0u32, dom, false)
            } else if use_mega_fused {
                let t_fused = Instant::now();
                let lut_opt = if use_fused_lut {
                    Some(self.palette.lut.as_slice())
                } else {
                    None
                };
                let dom = run_mega_fused_pipeline(
                    src,
                    src_w,
                    src_h,
                    src_stride,
                    fmt,
                    target_w,
                    target_h,
                    cfg.mirror,
                    cfg.blur_passes >= 1,
                    cfg.despeckle,
                    &self.palette.colors,
                    lut_opt,
                    cfg.color_style.is_luma_ramp(),
                    &mut self.labels_a,
                    &mut self.fused_ws,
                    &mut self.contour_ws,
                    &self.pool,
                );
                let fused_us = t_fused.elapsed().as_micros() as u32;
                (0u32, fused_us, 0u32, dom, false)
            } else {
                // Multi-blur (>= 2 passes) or InkSketch Sobel path
                self.ensure_legacy_buffers(target_w, target_h);

                let t0 = Instant::now();
                preprocess_frame(
                    src,
                    src_w,
                    src_h,
                    src_stride,
                    fmt,
                    &mut self.rgba_a,
                    target_w,
                    target_h,
                    cfg.mirror,
                    &self.pool,
                );
                let fuse_final_blur =
                    cfg.blur_passes >= 1 && cfg.color_style != ColorStyle::InkSketch;
                let standalone_blurs = if fuse_final_blur {
                    cfg.blur_passes.min(3) - 1
                } else {
                    cfg.blur_passes.min(3)
                };
                let mut active_a = true;
                for _ in 0..standalone_blurs {
                    if active_a {
                        blur_3x3_rgba(
                            &self.rgba_a,
                            &mut self.rgba_tmp,
                            &mut self.rgba_b,
                            target_w,
                            target_h,
                            &self.pool,
                        );
                    } else {
                        blur_3x3_rgba(
                            &self.rgba_b,
                            &mut self.rgba_tmp,
                            &mut self.rgba_a,
                            target_w,
                            target_h,
                            &self.pool,
                        );
                    }
                    active_a = !active_a;
                }
                let prep_us = t0.elapsed().as_micros() as u32;

                let t2 = Instant::now();
                let active_rgba: &[u8] = if active_a { &self.rgba_a } else { &self.rgba_b };
                if cfg.color_style == ColorStyle::InkSketch {
                    sobel_ink_to_padded_labels(
                        active_rgba,
                        &mut self.luma,
                        &mut self.labels_a,
                        target_w,
                        target_h,
                        cfg.edge_threshold,
                        &self.pool,
                    );
                } else {
                    self.palette.ensure_lut(cfg.color_style, &self.pool);
                    if fuse_final_blur {
                        blur_and_quantize_fused(
                            active_rgba,
                            &mut self.rgba_tmp,
                            &self.palette.lut,
                            &mut self.labels_a,
                            target_w,
                            target_h,
                            &self.pool,
                        );
                    } else {
                        quantize_rgba_to_padded_labels(
                            active_rgba,
                            &self.palette.lut,
                            &mut self.labels_a,
                            target_w,
                            target_h,
                            &self.pool,
                        );
                    }
                }
                let use_b = if cfg.despeckle {
                    despeckle_padded_labels(
                        &self.labels_a,
                        &mut self.labels_b,
                        target_w,
                        target_h,
                        &self.pool,
                    );
                    true
                } else {
                    false
                };
                let q_us = t2.elapsed().as_micros() as u32;

                let t3 = Instant::now();
                let active_lbl = if use_b { &self.labels_b } else { &self.labels_a };
                let num_colors = self.palette.colors.len();
                let scanned_dom = self.contour_ws.scan_seeds_parallel(
                    active_lbl,
                    target_w,
                    target_h,
                    num_colors,
                    &self.pool,
                );
                let dom = if cfg.color_style == ColorStyle::InkSketch {
                    0
                } else {
                    scanned_dom
                };
                let c_us = t3.elapsed().as_micros() as u32;
                (prep_us, q_us, c_us, dom, use_b)
            };

        // Stage 4.5 (Optional): Global Gradient-Aware Region Merging + Multi-Stop OLS Fitting!
        // When `blob_prune > 0` in Natural mode, we defer ALL gradient merging to Stage 4.75's
        // spatially-connected CCL local multi-stop linear/radial promoter (`promote_local_gradients`)
        // so disconnected subjects sharing a palette color (e.g. a dark icon border vs dark radial
        // backdrop, or distant pine trees vs shadows) NEVER cross-bleed or over-merge!
        let use_local_ccl_grads = cfg.blob_prune > 0
            && cfg.color_style == ColorStyle::Natural
            && cfg.render_mode != RenderMode::Wireframe;
        let t_grad = Instant::now();
        let dominant_color = if cfg.gradients
            && cfg.render_mode != RenderMode::Wireframe
            && !use_local_ccl_grads
        {
            let active_mut: &mut [u8] = if use_labels_b {
                &mut self.labels_b
            } else {
                &mut self.labels_a
            };
            if let Some(merged_dom) = self.grad_ws.merge_and_fit_gradients(
                src,
                src_w,
                src_h,
                src_stride,
                fmt,
                active_mut,
                target_w,
                target_h,
                cfg.mirror,
                &self.palette.colors,
                cfg.color_style,
                cfg.temporal_smooth,
                true,
                &mut self.contour_ws,
                &self.pool,
            ) {
                merged_dom
            } else {
                dominant_color
            }
        } else if cfg.gradients && use_local_ccl_grads {
            // Gentle solid-palette Potts relaxation (lambda=420): denoises 1-2px quantization
            // dithering along smooth gradient seams WITHOUT blind global layer merging or erasing
            // thin borders (e.g. glass icon squircle edges / cel ink strokes)!
            let active_mut: &mut [u8] = if use_labels_b {
                &mut self.labels_b
            } else {
                &mut self.labels_a
            };
            self.grad_ws.relax_solid_labels(
                src,
                src_w,
                src_h,
                src_stride,
                fmt,
                cfg.mirror,
                active_mut,
                target_w,
                target_h,
                &self.palette.colors,
                420,
                &self.pool,
            );
            dominant_color
        } else {
            self.grad_ws.set_solid(&self.palette.colors);
            dominant_color
        };
        let grad_us = t_grad.elapsed().as_micros() as u32;

        // Stage 4.75: Fast Run-Length CCL Importance Blob Absorption + Spatial Local Gradient Promotion!
        // Absorbs tiny/low-contrast regions into their nearest-color neighbor with ZERO holes,
        // and when gradients are enabled, merges adjacent smooth components into dedicated local
        // `<linearGradient>` layers (so disconnected regions like house + sign each get their own!).
        let t_ccl = Instant::now();
        let mut rescan_us = 0u32;
        let dominant_color = if cfg.blob_prune > 0
            && cfg.color_style != ColorStyle::InkSketch
            && cfg.render_mode != RenderMode::Wireframe
        {
            let active_mut: &mut [u8] = if use_labels_b {
                &mut self.labels_b
            } else {
                &mut self.labels_a
            };
            let num_c = self.grad_ws.fills.len();
            let hard_min = cfg.min_area_px.max(1);
            let max_absorb = (hard_min * 32).clamp(128, 512);
            let imp_thresh = (cfg.blob_prune as u64) * 1000;
            // Distortion-budgeted R-D cap scaled cleanly by `blob_prune`:
            // bounds total cumulative luma-weighted SSE across the frame so dense text/foliage
            // images automatically protect ~90% SSIM while smooth/high-res photos collapse 50x-100x
            // noise islands cleanly!
            let budget_per_px = (cfg.blob_prune as u64 / 4).clamp(40, 1200);
            let max_total_sse = (target_w as u64) * (target_h as u64) * budget_per_px;
            let absorbed = self.ccl_ws.absorb_small_components(
                active_mut,
                target_w,
                target_h,
                num_c,
                &self.grad_ws.fills[..num_c],
                hard_min,
                max_absorb,
                imp_thresh,
                max_total_sse,
                &self.pool,
            );
            let promoted = if cfg.gradients && cfg.color_style == ColorStyle::Natural {
                self.ccl_ws.promote_local_gradients(
                    src,
                    src_w,
                    src_h,
                    src_stride,
                    fmt,
                    cfg.mirror,
                    active_mut,
                    target_w,
                    target_h,
                    &mut self.grad_ws.fills,
                    48,
                    8.5,
                    &self.pool,
                )
            } else {
                0
            };
            if absorbed > 0 || promoted > 0 || (cfg.gradients && use_local_ccl_grads) {
                let t_rescan = Instant::now();
                let final_c = self.grad_ws.fills.len();
                let dom = self.contour_ws.scan_seeds_parallel(
                    active_mut,
                    target_w,
                    target_h,
                    final_c,
                    &self.pool,
                );
                rescan_us = t_rescan.elapsed().as_micros() as u32;
                dom
            } else {
                dominant_color
            }
        } else {
            dominant_color
        };
        let ccl_us = (t_ccl.elapsed().as_micros() as u32).saturating_sub(rescan_us);
        let contour_us = contour_us.saturating_add(rescan_us);

        let active_labels: &[u8] = if use_labels_b {
            &self.labels_b
        } else {
            &self.labels_a
        };

        // Apply 25% hysteresis to dominant background color during temporal video streaming
        // so two nearly-tied colors never flip-flop the background between consecutive frames!
        let num_colors = self.grad_ws.fills.len();
        let dominant_color = if cfg.color_style == ColorStyle::InkSketch {
            0
        } else if cfg.temporal_smooth && self.prev_dominant_color < num_colors {
            let prev_c = self.prev_dominant_color;
            let prev_cnt = self.contour_ws.color_counts[prev_c];
            let new_cnt = self.contour_ws.color_counts[dominant_color];
            if prev_cnt > 0 && new_cnt * 4 <= prev_cnt * 5 {
                prev_c
            } else {
                dominant_color
            }
        } else {
            dominant_color
        };
        self.prev_dominant_color = dominant_color;

        // Stage 5: LPT Load-Balanced Parallel Per-Color Fused Contour -> Curve -> SVG!
        let t4 = Instant::now();
        let skip_dominant = cfg.render_mode != RenderMode::Wireframe
            && cfg.render_mode != RenderMode::CelOutline;

        // Build LPT (Longest-Processing-Time-First) work list sorted by seed count descending!
        let mut work_colors: [(usize, usize); MAX_COLORS] = [(0, 0); MAX_COLORS];
        let mut work_len = 0usize;
        for c in 0..num_colors {
            if skip_dominant && c == dominant_color {
                if emit_svg {
                    self.color_paths[c].clear();
                }
                if emit_cmds {
                    self.color_cmds[c].clear();
                }
                continue;
            }
            let mut seeds_total = 0usize;
            for tid in 0..self.contour_ws.active_buckets {
                seeds_total += self.contour_ws.buckets[tid].seeds[c].len();
            }
            if seeds_total == 0 {
                if emit_svg {
                    self.color_paths[c].clear();
                }
                if emit_cmds {
                    self.color_cmds[c].clear();
                }
                continue;
            }
            work_colors[work_len] = (c, seeds_total);
            work_len += 1;
        }
        // Sort descending by seed count so heaviest colors start FIRST on P-cores!
        work_colors[..work_len].sort_unstable_by(|a, b| b.1.cmp(&a.1));

        let total_nodes = AtomicUsize::new(0);
        let total_contours_emitted = AtomicUsize::new(0);
        let next_job = AtomicUsize::new(0);

        let img_w_f = target_w as f32;
        let img_h_f = target_h as f32;
        // Zero-gap guarantee:
        // When `render_mode` is FillSeamFree (default), NEVER drop outer island contours in contour
        // extraction if doing so would leave an empty hole! Instead, despeckling in the label grid
        // reassigns noise pixels cleanly to their neighbor color. Only drop tiny inner holes (< min_area)
        // so surrounding shapes stay solid over noise, and drop tiny speckles only in Wireframe/Pure modes!
        let effective_min_area = if cfg.render_mode == RenderMode::FillSeamFree {
            1u32
        } else {
            cfg.min_area_px
        };
        let min_area_px = effective_min_area;
        let smooth_passes = cfg.smooth_passes;
        let simplify_eps = cfg.simplify_eps;
        let corner_deg = cfg.corner_deg;
        let curve_mode = cfg.curve_mode;
        let integer_coords = cfg.integer_coords;

        let paths_base = self.color_paths.as_mut_ptr() as usize;
        let cmds_base = self.color_cmds.as_mut_ptr() as usize;
        let scratches_base = self.worker_scratches.as_mut_ptr() as usize;
        let raw_pts_base = self.worker_raw_pts.as_mut_ptr() as usize;
        let ws_ref = &self.contour_ws;
        let work_slice = &work_colors[..work_len];

        let workers = work_len.min(self.pool.num_threads());
        self.pool.parallel_for(workers, |tid, _| {
            let scratch: &mut CurveScratch =
                unsafe { &mut *(scratches_base as *mut CurveScratch).add(tid) };
            let raw_pts: &mut Vec<Pt16> =
                unsafe { &mut *(raw_pts_base as *mut Vec<Pt16>).add(tid) };
            loop {
                let job_idx = next_job.fetch_add(1, Ordering::Relaxed);
                if job_idx >= work_slice.len() {
                    break;
                }
                let c_idx = work_slice[job_idx].0;
                let path_buf: &mut Vec<u8> =
                    unsafe { &mut *(paths_base as *mut Vec<u8>).add(c_idx) };
                let cmd_buf: &mut Vec<u8> =
                    unsafe { &mut *(cmds_base as *mut Vec<u8>).add(c_idx) };
                if emit_svg {
                    path_buf.clear();
                }
                if emit_cmds {
                    cmd_buf.clear();
                }

                let mut local_nodes = 0usize;
                let mut local_contours = 0usize;

                if emit_svg && !emit_cmds {
                    let mut writer = PathWriter::new_with_precision(path_buf, integer_coords);
                    let mut cb = |pts: &[Pt16], _area_2x: i32, touches_border: bool| {
                        local_nodes += fit_contour(
                            pts,
                            img_w_f,
                            img_h_f,
                            touches_border,
                            smooth_passes,
                            simplify_eps,
                            corner_deg,
                            curve_mode,
                            scratch,
                            |cmd| writer.write_cmd(cmd),
                        );
                        local_contours += 1;
                    };
                    if integer_coords {
                        trace_color_contours_spatial(
                            active_labels,
                            target_w,
                            target_h,
                            c_idx as u8,
                            min_area_px,
                            ws_ref,
                            raw_pts,
                            &mut cb,
                        );
                    } else {
                        trace_color_contours(
                            active_labels,
                            target_w,
                            target_h,
                            c_idx as u8,
                            min_area_px,
                            ws_ref,
                            raw_pts,
                            &mut cb,
                        );
                    }
                } else if !emit_svg && emit_cmds {
                    trace_color_contours(
                        active_labels,
                        target_w,
                        target_h,
                        c_idx as u8,
                        min_area_px,
                        ws_ref,
                        raw_pts,
                        |pts, _area_2x, touches_border| {
                            local_nodes += fit_contour(
                                pts,
                                img_w_f,
                                img_h_f,
                                touches_border,
                                smooth_passes,
                                simplify_eps,
                                corner_deg,
                                curve_mode,
                                scratch,
                                |cmd| push_bin_cmd(cmd_buf, cmd),
                            );
                            local_contours += 1;
                        },
                    );
                } else if emit_svg && emit_cmds {
                    let mut writer = PathWriter::new_with_precision(path_buf, integer_coords);
                    let mut cb = |pts: &[Pt16], _area_2x: i32, touches_border: bool| {
                        local_nodes += fit_contour(
                            pts,
                            img_w_f,
                            img_h_f,
                            touches_border,
                            smooth_passes,
                            simplify_eps,
                            corner_deg,
                            curve_mode,
                            scratch,
                            |cmd| {
                                writer.write_cmd(cmd);
                                let bcmd = if integer_coords {
                                    round_cmd_int(cmd)
                                } else {
                                    cmd
                                };
                                push_bin_cmd(cmd_buf, bcmd);
                            },
                        );
                        local_contours += 1;
                    };
                    if integer_coords {
                        trace_color_contours_spatial(
                            active_labels,
                            target_w,
                            target_h,
                            c_idx as u8,
                            min_area_px,
                            ws_ref,
                            raw_pts,
                            &mut cb,
                        );
                    } else {
                        trace_color_contours(
                            active_labels,
                            target_w,
                            target_h,
                            c_idx as u8,
                            min_area_px,
                            ws_ref,
                            raw_pts,
                            &mut cb,
                        );
                    }
                }

                total_nodes.fetch_add(local_nodes, Ordering::Relaxed);
                total_contours_emitted.fetch_add(local_contours, Ordering::Relaxed);
            }
        });

        // Adaptive seam-seal stroke width: crisp 0.55px at fine eps (0.3) so 1px text/leaves never bloat,
        // up to 1.35px at coarse eps (>= 1.2) so simplified Bezier seams stay 100% crack-free!
        let seam_stroke_w = (cfg.simplify_eps * 0.9 + 0.25).clamp(0.55, 1.35);

        if emit_svg {
            assemble_svg(
                &mut self.svg_buf,
                target_w,
                target_h,
                &self.grad_ws.fills,
                dominant_color,
                &self.color_paths,
                cfg.render_mode,
                skip_dominant,
                seam_stroke_w,
            );
        }

        if emit_cmds {
            self.last_cmd_frame.trace_w = target_w;
            self.last_cmd_frame.trace_h = target_h;
            self.last_cmd_frame.bg_rgb = self
                .grad_ws
                .fills
                .get(dominant_color)
                .map(|f| f.primary_rgb())
                .unwrap_or(Rgb::new(0, 0, 0));
            self.last_cmd_frame.render_mode = cfg.render_mode;
            self.last_cmd_frame.seam_stroke_w = seam_stroke_w;
            self.last_cmd_frame.cmds.clear();

            // If dominant background layer has a fitted gradient, emit BackgroundGradient (0x12 / 0x14)
            if cfg.render_mode != RenderMode::Wireframe {
                match self.grad_ws.fills.get(dominant_color) {
                    Some(&LayerFill::Linear(bg_g)) => {
                        push_grad_payload(&mut self.last_cmd_frame.cmds, 0x12, bg_g);
                    }
                    Some(&LayerFill::Radial(bg_r)) => {
                        push_radial_payload(&mut self.last_cmd_frame.cmds, 0x14, bg_r);
                    }
                    _ => {}
                }
            }

            for (c_idx, &fill) in self.grad_ws.fills.iter().enumerate() {
                if skip_dominant && c_idx == dominant_color && cfg.render_mode != RenderMode::Wireframe {
                    continue;
                }
                let cb = &self.color_cmds[c_idx];
                if cb.is_empty() {
                    continue;
                }
                match fill {
                    LayerFill::Solid(rgb) => {
                        self.last_cmd_frame.cmds.push(0x10); // BeginLayer (solid)
                        self.last_cmd_frame.cmds.push(rgb.r);
                        self.last_cmd_frame.cmds.push(rgb.g);
                        self.last_cmd_frame.cmds.push(rgb.b);
                    }
                    LayerFill::Linear(g) => {
                        push_grad_payload(&mut self.last_cmd_frame.cmds, 0x11, g); // BeginGradientLayer
                    }
                    LayerFill::Radial(g) => {
                        push_radial_payload(&mut self.last_cmd_frame.cmds, 0x13, g); // BeginRadialGradientLayer
                    }
                }
                self.last_cmd_frame.cmds.extend_from_slice(cb);
            }
            self.last_cmd_frame.cmds.push(0xFF); // EndFrame
        }
        let curve_svg_us = t4.elapsed().as_micros() as u32;
        let total_us = t_total.elapsed().as_micros() as u32;

        TraceStats {
            width: target_w,
            height: target_h,
            preprocess_us,
            palette_us,
            quantize_us,
            grad_us,
            ccl_us,
            contour_us,
            curve_svg_us,
            total_us,
            num_contours: total_contours_emitted.load(Ordering::Relaxed),
            num_nodes: total_nodes.load(Ordering::Relaxed),
            num_colors,
            svg_bytes: self.svg_buf.len(),
            raw_rgb_bytes: target_w * target_h * 3,
        }
    }
}

#[inline(always)]
fn round_cmd_int(cmd: PathCmd) -> PathCmd {
    match cmd {
        PathCmd::MoveTo(x, y) => PathCmd::MoveTo(x.round(), y.round()),
        PathCmd::LineTo(x, y) => PathCmd::LineTo(x.round(), y.round()),
        PathCmd::QuadTo(cx, cy, ex, ey) => {
            PathCmd::QuadTo(cx.round(), cy.round(), ex.round(), ey.round())
        }
        PathCmd::CubicTo(c1x, c1y, c2x, c2y, ex, ey) => PathCmd::CubicTo(
            c1x.round(),
            c1y.round(),
            c2x.round(),
            c2y.round(),
            ex.round(),
            ey.round(),
        ),
        PathCmd::Close => PathCmd::Close,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::render_demo_frame;

    #[test]
    fn test_live_preset_switching_and_resize_no_oob() {
        let mut engine = TracerEngine::new(8);
        let (sw, sh) = (1280usize, 720usize);
        let mut frame = vec![0u8; sw * sh * 4];

        let mut crisp = TracerConfig::default();
        crisp.target_width = 960;
        crisp.num_colors = 14;
        crisp.mirror = false;
        crisp.temporal_smooth = true;

        let mut compact = crisp;
        compact.target_width = 1920;
        compact.num_colors = 48;
        compact.simplify_eps = 0.75;
        compact.min_area_px = 3;
        compact.blur_passes = 0;
        compact.gradients = true;
        compact.blob_prune = 600;
        compact.integer_coords = true;

        let mut ultramin = compact;
        ultramin.num_colors = 32;
        ultramin.simplify_eps = 1.4;
        ultramin.min_area_px = 5;
        ultramin.blur_passes = 1;
        ultramin.blob_prune = 1800;

        let mut fidelity = compact;
        fidelity.num_colors = 64;
        fidelity.simplify_eps = 0.35;
        fidelity.min_area_px = 1;
        fidelity.curve_mode = CurveMode::SmoothCubic;
        fidelity.blob_prune = 0;
        fidelity.integer_coords = false;

        let presets = [crisp, compact, ultramin, fidelity, crisp, compact];
        let mut t = 0.5f32;
        for cfg in &presets {
            for _ in 0..4 {
                render_demo_frame(&mut frame, sw, sh, t);
                t += 0.05;
                let st = engine.trace_frame_ex(
                    &frame,
                    sw,
                    sh,
                    sw * 4,
                    PixelFormat::Rgba,
                    cfg,
                    true,
                    true,
                );
                assert!(st.width > 0 && st.height > 0);
            }
        }
    }
}
