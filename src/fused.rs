//! Mega-Fused Planar ARM64 NEON L1-Cache Streaming Pipeline (v2: 32px Dual-Chain + Dynamic Strips)!
//!
//! Executes in ONE SINGLE parallel pass with dynamic P+E core strip work-stealing:
//!   BGRA/RGBA Decode (+ 2x Box Downsample + NEON Mirror)
//!   -> Planar NEON 3x3 Binomial Denoise (`vhaddq_u8`, 16px/2 cycles, zero alpha waste!)
//!   -> 32-Pixel Dual-Chain Zero-LUT Pure-NEON Quantizer (preloaded row centroids, 100% NEON pipe saturation!)
//!   -> Fused NEON 3x3 Majority Despeckle (16-pixel fast-skip!)
//!   -> Fused Vertical-UP Edge Seed Collection + Exact Color Histogram!

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::contour::{ParallelContourWorkspace, ThreadSeedBucket, MAX_SEED_BUCKETS};
use crate::palette::{Rgb, MAX_COLORS};
use crate::pool::FastPool;
use crate::simd::{despeckle_isolated_px, PixelFormat, SENTINEL};

const MAX_NEON_K: usize = 24;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Per-thread reusable L1-resident planar row ring buffers (~24 KB at 1080p!).
pub struct FusedStripScratch {
    raw_r: Vec<u8>,
    raw_g: Vec<u8>,
    raw_b: Vec<u8>,
    rgb_r: [Vec<u8>; 3],
    rgb_g: [Vec<u8>; 3],
    rgb_b: [Vec<u8>; 3],
    lbl: [Vec<u8>; 3],
}

impl FusedStripScratch {
    pub fn new() -> Self {
        Self {
            raw_r: Vec::new(),
            raw_g: Vec::new(),
            raw_b: Vec::new(),
            rgb_r: std::array::from_fn(|_| Vec::new()),
            rgb_g: std::array::from_fn(|_| Vec::new()),
            rgb_b: std::array::from_fn(|_| Vec::new()),
            lbl: std::array::from_fn(|_| Vec::new()),
        }
    }

    fn ensure(&mut self, w: usize) {
        let cap = w + 64;
        if self.raw_r.len() < cap {
            self.raw_r.resize(cap, 0);
            self.raw_g.resize(cap, 0);
            self.raw_b.resize(cap, 0);
            for i in 0..3 {
                self.rgb_r[i].resize(cap, 0);
                self.rgb_g[i].resize(cap, 0);
                self.rgb_b[i].resize(cap, 0);
                self.lbl[i].resize(w + 2 + 64, SENTINEL);
            }
        }
    }
}

pub struct FusedWorkspace {
    strips: Vec<FusedStripScratch>,
}

impl FusedWorkspace {
    pub fn new() -> Self {
        let mut strips = Vec::with_capacity(MAX_SEED_BUCKETS);
        for _ in 0..MAX_SEED_BUCKETS {
            strips.push(FusedStripScratch::new());
        }
        Self { strips }
    }
}

/// Runs the entire Mega-Fused pixel pipeline in ONE single parallel pass with
/// dynamic atomic strip pulling so heterogeneous P+E cores finish in lockstep!
#[allow(clippy::too_many_arguments)]
pub fn run_mega_fused_pipeline(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    src_stride: usize,
    fmt: PixelFormat,
    w: usize,
    h: usize,
    mirror: bool,
    do_blur: bool,
    do_despeckle: bool,
    colors: &[Rgb],
    lut: Option<&[u8]>,
    use_luma_ramp: bool,
    out_labels: &mut [u8],
    fused_ws: &mut FusedWorkspace,
    contour_ws: &mut ParallelContourWorkspace,
    pool: &FastPool,
) -> usize {
    contour_ws.prepare(w, h);

    let stride_l = w + 2;
    out_labels[..stride_l].fill(SENTINEL);
    out_labels[(h + 1) * stride_l..(h + 2) * stride_l].fill(SENTINEL);

    let k = colors.len().min(MAX_COLORS);
    let lut_ptr = lut.map_or(0usize, |l| l.as_ptr() as usize);
    let neon_k = k.min(MAX_NEON_K);
    let mut cr = [0u8; MAX_NEON_K];
    let mut cg = [0u8; MAX_NEON_K];
    let mut cb = [0u8; MAX_NEON_K];
    if lut_ptr == 0 {
        for i in 0..neon_k {
            cr[i] = colors[i].r;
            cg[i] = colors[i].g;
            cb[i] = colors[i].b;
        }
    }

    // Scale active workers with resolution: keep tiny frames on pure P-cores, unleash all cores on HD/FHD!
    let px_count = w * h;
    let max_workers = if px_count < 70_000 {
        6
    } else if px_count < 250_000 {
        12
    } else {
        MAX_SEED_BUCKETS
    };
    let workers = pool
        .num_threads()
        .min(max_workers)
        .min(MAX_SEED_BUCKETS)
        .min(h.max(1));
    contour_ws.active_buckets = workers;

    // Split image into ~2.5x more strips than workers when heterogeneous cores are active,
    // so fast P-cores dynamically steal more strips while E-cores help finish cleanly!
    let num_strips = if workers > 6 && h >= 180 {
        (workers * 3).min(h / 16).max(workers)
    } else {
        workers
    };

    let next_strip = AtomicUsize::new(0);
    let src_ptr = src.as_ptr() as usize;
    let out_ptr = out_labels.as_mut_ptr() as usize;
    let strips_ptr = fused_ws.strips.as_mut_ptr() as usize;
    let buckets_ptr = contour_ws.buckets.as_mut_ptr() as usize;

    let is_2x = src_w == w * 2 && src_h == h * 2;
    let is_1x = src_w == w && src_h == h;

    pool.parallel_for(workers, move |tid, _| {
        let s_base = src_ptr as *const u8;
        let o_base = out_ptr as *mut u8;
        let lut_base = lut_ptr as *const u8;
        let sc: &mut FusedStripScratch =
            unsafe { &mut *(strips_ptr as *mut FusedStripScratch).add(tid) };
        let bucket: &mut ThreadSeedBucket =
            unsafe { &mut *(buckets_ptr as *mut ThreadSeedBucket).add(tid) };

        sc.ensure(w);
        bucket.clear(k);

        // Preload centroid broadcast vectors ONCE per worker thread (zero inner-loop vdupq!)
        #[cfg(target_arch = "aarch64")]
        let (cr_v, cg_v, cb_v, idx_v) = unsafe {
            let mut rv = [vdupq_n_u8(0); MAX_NEON_K];
            let mut gv = [vdupq_n_u8(0); MAX_NEON_K];
            let mut bv = [vdupq_n_u8(0); MAX_NEON_K];
            let mut iv = [vdupq_n_u8(0); MAX_NEON_K];
            if lut_ptr == 0 {
                for c in 0..neon_k {
                    rv[c] = vdupq_n_u8(cr[c]);
                    gv[c] = vdupq_n_u8(cg[c]);
                    bv[c] = vdupq_n_u8(cb[c]);
                    iv[c] = vdupq_n_u8(c as u8);
                }
            }
            (rv, gv, bv, iv)
        };

        let produce_rgb = |ry: isize, slot: usize, sc: &mut FusedStripScratch| {
            let cy = ry.clamp(0, (h - 1) as isize) as usize;
            if do_blur {
                #[cfg(target_arch = "aarch64")]
                if is_1x && !mirror && w >= 32 {
                    unsafe {
                        decode_and_hblur_1x_neon(
                            s_base.add(cy * src_stride),
                            fmt,
                            w,
                            sc.rgb_r[slot].as_mut_ptr(),
                            sc.rgb_g[slot].as_mut_ptr(),
                            sc.rgb_b[slot].as_mut_ptr(),
                        );
                    }
                    return;
                }
                unsafe {
                    decode_row_planar(
                        s_base,
                        src_w,
                        src_h,
                        src_stride,
                        fmt,
                        mirror,
                        is_1x,
                        is_2x,
                        cy,
                        w,
                        h,
                        sc.raw_r.as_mut_ptr(),
                        sc.raw_g.as_mut_ptr(),
                        sc.raw_b.as_mut_ptr(),
                    );
                    hblur_planar_row(sc.raw_r.as_ptr(), sc.rgb_r[slot].as_mut_ptr(), w);
                    hblur_planar_row(sc.raw_g.as_ptr(), sc.rgb_g[slot].as_mut_ptr(), w);
                    hblur_planar_row(sc.raw_b.as_ptr(), sc.rgb_b[slot].as_mut_ptr(), w);
                }
            } else {
                unsafe {
                    decode_row_planar(
                        s_base,
                        src_w,
                        src_h,
                        src_stride,
                        fmt,
                        mirror,
                        is_1x,
                        is_2x,
                        cy,
                        w,
                        h,
                        sc.rgb_r[slot].as_mut_ptr(),
                        sc.rgb_g[slot].as_mut_ptr(),
                        sc.rgb_b[slot].as_mut_ptr(),
                    );
                }
            }
        };

        loop {
            let strip_id = next_strip.fetch_add(1, Ordering::Relaxed);
            if strip_id >= num_strips {
                break;
            }
            let y0 = (strip_id * h) / num_strips;
            let y1 = ((strip_id + 1) * h) / num_strips;
            if y0 >= y1 {
                continue;
            }

            if !do_despeckle {
                if do_blur {
                    let y0_i = y0 as isize;
                    produce_rgb(y0_i - 1, ((y0_i - 1).rem_euclid(3)) as usize, sc);
                    produce_rgb(y0_i, (y0_i.rem_euclid(3)) as usize, sc);
                }

                for y in y0..y1 {
                    let yi = y as isize;
                    let (s_up, s_mid, s_dn) = if do_blur {
                        let s_dn = ((yi + 1).rem_euclid(3)) as usize;
                        produce_rgb(yi + 1, s_dn, sc);
                        (
                            ((yi - 1).rem_euclid(3)) as usize,
                            (yi.rem_euclid(3)) as usize,
                            s_dn,
                        )
                    } else {
                        produce_rgb(yi, 0, sc);
                        (0, 0, 0)
                    };

                    let dst_row = unsafe { o_base.add((y + 1) * stride_l) };
                    unsafe {
                        *dst_row = SENTINEL;
                        *dst_row.add(w + 1) = SENTINEL;
                        vblur_quant_and_seed_row(
                            sc.rgb_r[s_up].as_ptr(),
                            sc.rgb_r[s_mid].as_ptr(),
                            sc.rgb_r[s_dn].as_ptr(),
                            sc.rgb_g[s_up].as_ptr(),
                            sc.rgb_g[s_mid].as_ptr(),
                            sc.rgb_g[s_dn].as_ptr(),
                            sc.rgb_b[s_up].as_ptr(),
                            sc.rgb_b[s_mid].as_ptr(),
                            sc.rgb_b[s_dn].as_ptr(),
                            do_blur,
                            lut_base,
                            &cr,
                            &cg,
                            &cb,
                            #[cfg(target_arch = "aarch64")]
                            &cr_v,
                            #[cfg(target_arch = "aarch64")]
                            &cg_v,
                            #[cfg(target_arch = "aarch64")]
                            &cb_v,
                            #[cfg(target_arch = "aarch64")]
                            &idx_v,
                            neon_k,
                            use_luma_ramp,
                            dst_row,
                            y,
                            w,
                            bucket,
                        );
                    }
                }
            } else {
                let ry_start = y0 as isize - 1;
                if do_blur {
                    produce_rgb(ry_start - 1, ((ry_start - 1).rem_euclid(3)) as usize, sc);
                    produce_rgb(ry_start, (ry_start.rem_euclid(3)) as usize, sc);
                }

                let produce_quant_lbl = |ry: isize, lslot: usize, sc: &mut FusedStripScratch| {
                    let lptr = sc.lbl[lslot].as_mut_ptr();
                    if ry < 0 || ry >= h as isize {
                        unsafe {
                            std::ptr::write_bytes(lptr, SENTINEL, w + 2);
                        }
                        if do_blur && ry < 0 {
                            produce_rgb(ry + 1, ((ry + 1).rem_euclid(3)) as usize, sc);
                        }
                        return;
                    }
                    let (s_up, s_mid, s_dn) = if do_blur {
                        let s_dn = ((ry + 1).rem_euclid(3)) as usize;
                        produce_rgb(ry + 1, s_dn, sc);
                        (
                            ((ry - 1).rem_euclid(3)) as usize,
                            (ry.rem_euclid(3)) as usize,
                            s_dn,
                        )
                    } else {
                        produce_rgb(ry, 0, sc);
                        (0, 0, 0)
                    };
                    unsafe {
                        *lptr = SENTINEL;
                        *lptr.add(w + 1) = SENTINEL;
                        vblur_and_quant_row(
                            sc.rgb_r[s_up].as_ptr(),
                            sc.rgb_r[s_mid].as_ptr(),
                            sc.rgb_r[s_dn].as_ptr(),
                            sc.rgb_g[s_up].as_ptr(),
                            sc.rgb_g[s_mid].as_ptr(),
                            sc.rgb_g[s_dn].as_ptr(),
                            sc.rgb_b[s_up].as_ptr(),
                            sc.rgb_b[s_mid].as_ptr(),
                            sc.rgb_b[s_dn].as_ptr(),
                            do_blur,
                            lut_base,
                            &cr,
                            &cg,
                            &cb,
                            #[cfg(target_arch = "aarch64")]
                            &cr_v,
                            #[cfg(target_arch = "aarch64")]
                            &cg_v,
                            #[cfg(target_arch = "aarch64")]
                            &cb_v,
                            #[cfg(target_arch = "aarch64")]
                            &idx_v,
                            neon_k,
                            use_luma_ramp,
                            lptr.add(1),
                            w,
                        );
                    }
                };

                produce_quant_lbl(ry_start, (ry_start.rem_euclid(3)) as usize, sc);
                produce_quant_lbl(y0 as isize, ((y0 as isize).rem_euclid(3)) as usize, sc);

                for y in y0..y1 {
                    let yi = y as isize;
                    let l_dn = ((yi + 1).rem_euclid(3)) as usize;
                    produce_quant_lbl(yi + 1, l_dn, sc);

                    let l_up = ((yi - 1).rem_euclid(3)) as usize;
                    let l_mid = (yi.rem_euclid(3)) as usize;
                    let dst_row = unsafe { o_base.add((y + 1) * stride_l) };

                    unsafe {
                        *dst_row = SENTINEL;
                        *dst_row.add(w + 1) = SENTINEL;
                        despeckle_and_seed_row(
                            sc.lbl[l_up].as_ptr(),
                            sc.lbl[l_mid].as_ptr(),
                            sc.lbl[l_dn].as_ptr(),
                            dst_row,
                            y,
                            w,
                            bucket,
                        );
                    }
                }
            }
        }
    });

    contour_ws.color_counts.fill(0);
    for tid in 0..workers {
        let cnt = &contour_ws.buckets[tid].counts;
        for c in 0..k {
            contour_ws.color_counts[c] += cnt[c] as u64;
        }
    }

    let mut best_c = 0usize;
    let mut best_cnt = 0u64;
    for c in 0..k {
        if contour_ws.color_counts[c] > best_cnt {
            best_cnt = contour_ws.color_counts[c];
            best_c = c;
        }
    }
    best_c
}

/// Register-fused 1x BGRA/RGBA decode + planar horizontal [1,2,1]/4 NEON blur using `vextq_u8`!
/// Eliminates the entire intermediate `raw_r/g/b` L1 write+read round-trip (12.4 MB saved at 1080p!).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn decode_and_hblur_1x_neon(
    srow: *const u8,
    fmt: PixelFormat,
    w: usize,
    dst_r: *mut u8,
    dst_g: *mut u8,
    dst_b: *mut u8,
) {
    let load16 = |px: usize| -> (uint8x16_t, uint8x16_t, uint8x16_t) {
        let v = vld4q_u8(srow.add(px * 4));
        if fmt == PixelFormat::Bgra {
            (v.2, v.1, v.0)
        } else {
            (v.0, v.1, v.2)
        }
    };

    let (mut cur_r, mut cur_g, mut cur_b) = load16(0);
    // Replicate lane 0 into prev so edge pixel x=0 stays clean
    let mut prev_r = vdupq_n_u8(vgetq_lane_u8::<0>(cur_r));
    let mut prev_g = vdupq_n_u8(vgetq_lane_u8::<0>(cur_g));
    let mut prev_b = vdupq_n_u8(vgetq_lane_u8::<0>(cur_b));

    let mut x = 0usize;
    while x + 32 <= w {
        let (next_r, next_g, next_b) = load16(x + 16);

        let lr = vextq_u8::<15>(prev_r, cur_r);
        let rr = vextq_u8::<1>(cur_r, next_r);
        vst1q_u8(dst_r.add(x), vhaddq_u8(vhaddq_u8(lr, rr), cur_r));

        let lg = vextq_u8::<15>(prev_g, cur_g);
        let rg = vextq_u8::<1>(cur_g, next_g);
        vst1q_u8(dst_g.add(x), vhaddq_u8(vhaddq_u8(lg, rg), cur_g));

        let lb = vextq_u8::<15>(prev_b, cur_b);
        let rb = vextq_u8::<1>(cur_b, next_b);
        vst1q_u8(dst_b.add(x), vhaddq_u8(vhaddq_u8(lb, rb), cur_b));

        prev_r = cur_r;
        prev_g = cur_g;
        prev_b = cur_b;
        cur_r = next_r;
        cur_g = next_g;
        cur_b = next_b;
        x += 16;
    }

    // Last full 16-pixel block (x .. x+16)
    let (next_r, next_g, next_b) = if x + 16 < w {
        let p = srow.add((x + 16) * 4);
        if fmt == PixelFormat::Bgra {
            (vdupq_n_u8(*p.add(2)), vdupq_n_u8(*p.add(1)), vdupq_n_u8(*p))
        } else {
            (vdupq_n_u8(*p), vdupq_n_u8(*p.add(1)), vdupq_n_u8(*p.add(2)))
        }
    } else {
        (
            vdupq_n_u8(vgetq_lane_u8::<15>(cur_r)),
            vdupq_n_u8(vgetq_lane_u8::<15>(cur_g)),
            vdupq_n_u8(vgetq_lane_u8::<15>(cur_b)),
        )
    };
    let lr = vextq_u8::<15>(prev_r, cur_r);
    let rr = vextq_u8::<1>(cur_r, next_r);
    vst1q_u8(dst_r.add(x), vhaddq_u8(vhaddq_u8(lr, rr), cur_r));
    let lg = vextq_u8::<15>(prev_g, cur_g);
    let rg = vextq_u8::<1>(cur_g, next_g);
    vst1q_u8(dst_g.add(x), vhaddq_u8(vhaddq_u8(lg, rg), cur_g));
    let lb = vextq_u8::<15>(prev_b, cur_b);
    let rb = vextq_u8::<1>(cur_b, next_b);
    vst1q_u8(dst_b.add(x), vhaddq_u8(vhaddq_u8(lb, rb), cur_b));
    x += 16;

    // Scalar tail (if w is not a multiple of 16)
    while x < w {
        let xm = x.saturating_sub(1);
        let xp = (x + 1).min(w - 1);
        let pm = srow.add(xm * 4);
        let pc = srow.add(x * 4);
        let pp = srow.add(xp * 4);
        let (ir, ig, ib) = if fmt == PixelFormat::Bgra { (2, 1, 0) } else { (0, 1, 2) };
        *dst_r.add(x) = ((*pm.add(ir) as u32 + 2 * (*pc.add(ir) as u32) + *pp.add(ir) as u32 + 2) >> 2) as u8;
        *dst_g.add(x) = ((*pm.add(ig) as u32 + 2 * (*pc.add(ig) as u32) + *pp.add(ig) as u32 + 2) >> 2) as u8;
        *dst_b.add(x) = ((*pm.add(ib) as u32 + 2 * (*pc.add(ib) as u32) + *pp.add(ib) as u32 + 2) >> 2) as u8;
        x += 1;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_row_planar(
    s_base: *const u8,
    src_w: usize,
    src_h: usize,
    src_stride: usize,
    fmt: PixelFormat,
    mirror: bool,
    is_1x: bool,
    is_2x: bool,
    dy: usize,
    w: usize,
    h: usize,
    dst_r: *mut u8,
    dst_g: *mut u8,
    dst_b: *mut u8,
) {
    let _ = (is_1x, is_2x);
    #[cfg(target_arch = "aarch64")]
    if is_1x {
        let srow = s_base.add(dy * src_stride);
        let mut x = 0usize;
        while x + 16 <= w {
            let v = vld4q_u8(srow.add(x * 4));
            let (mut r, mut g, mut b) = if fmt == PixelFormat::Bgra {
                (v.2, v.1, v.0)
            } else {
                (v.0, v.1, v.2)
            };
            if mirror {
                r = vextq_u8::<8>(vrev64q_u8(r), vrev64q_u8(r));
                g = vextq_u8::<8>(vrev64q_u8(g), vrev64q_u8(g));
                b = vextq_u8::<8>(vrev64q_u8(b), vrev64q_u8(b));
                let dx = w - x - 16;
                vst1q_u8(dst_r.add(dx), r);
                vst1q_u8(dst_g.add(dx), g);
                vst1q_u8(dst_b.add(dx), b);
            } else {
                vst1q_u8(dst_r.add(x), r);
                vst1q_u8(dst_g.add(x), g);
                vst1q_u8(dst_b.add(x), b);
            }
            x += 16;
        }
        while x < w {
            let p = srow.add(x * 4);
            let dx = if mirror { w - 1 - x } else { x };
            if fmt == PixelFormat::Bgra {
                *dst_r.add(dx) = *p.add(2);
                *dst_g.add(dx) = *p.add(1);
                *dst_b.add(dx) = *p;
            } else {
                *dst_r.add(dx) = *p;
                *dst_g.add(dx) = *p.add(1);
                *dst_b.add(dx) = *p.add(2);
            }
            x += 1;
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if is_2x {
        let r0 = s_base.add((dy * 2) * src_stride);
        let r1 = s_base.add((dy * 2 + 1) * src_stride);
        let mut x = 0usize;
        while x + 8 <= w {
            let sx = x * 2;
            let a = vld4q_u8(r0.add(sx * 4));
            let b = vld4q_u8(r1.add(sx * 4));
            let c0 = vrshrn_n_u16::<2>(vaddq_u16(vpaddlq_u8(a.0), vpaddlq_u8(b.0)));
            let c1 = vrshrn_n_u16::<2>(vaddq_u16(vpaddlq_u8(a.1), vpaddlq_u8(b.1)));
            let c2 = vrshrn_n_u16::<2>(vaddq_u16(vpaddlq_u8(a.2), vpaddlq_u8(b.2)));
            let (mut rv, mut gv, mut bv) = if fmt == PixelFormat::Bgra {
                (c2, c1, c0)
            } else {
                (c0, c1, c2)
            };
            if mirror {
                rv = vrev64_u8(rv);
                gv = vrev64_u8(gv);
                bv = vrev64_u8(bv);
                let dx = w - x - 8;
                vst1_u8(dst_r.add(dx), rv);
                vst1_u8(dst_g.add(dx), gv);
                vst1_u8(dst_b.add(dx), bv);
            } else {
                vst1_u8(dst_r.add(x), rv);
                vst1_u8(dst_g.add(x), gv);
                vst1_u8(dst_b.add(x), bv);
            }
            x += 8;
        }
        while x < w {
            let sx = x * 2;
            let p00 = r0.add(sx * 4);
            let p01 = r0.add((sx + 1) * 4);
            let p10 = r1.add(sx * 4);
            let p11 = r1.add((sx + 1) * 4);
            let c0 = ((*p00 as u32 + *p01 as u32 + *p10 as u32 + *p11 as u32 + 2) >> 2) as u8;
            let c1 = ((*p00.add(1) as u32
                + *p01.add(1) as u32
                + *p10.add(1) as u32
                + *p11.add(1) as u32
                + 2)
                >> 2) as u8;
            let c2 = ((*p00.add(2) as u32
                + *p01.add(2) as u32
                + *p10.add(2) as u32
                + *p11.add(2) as u32
                + 2)
                >> 2) as u8;
            let dx = if mirror { w - 1 - x } else { x };
            if fmt == PixelFormat::Bgra {
                *dst_r.add(dx) = c2;
                *dst_g.add(dx) = c1;
                *dst_b.add(dx) = c0;
            } else {
                *dst_r.add(dx) = c0;
                *dst_g.add(dx) = c1;
                *dst_b.add(dx) = c2;
            }
            x += 1;
        }
        return;
    }

    let scale_x_fp = ((src_w as u64) << 16) / (w as u64);
    let scale_y_fp = ((src_h as u64) << 16) / (h as u64);
    let box_2x = src_w >= w * 2 && src_h >= h * 2;
    let sy = (((dy as u64 * scale_y_fp) >> 16) as usize).min(src_h - 1);
    let sy1 = (sy + 1).min(src_h - 1);
    let r0 = s_base.add(sy * src_stride);
    let r1 = s_base.add(sy1 * src_stride);
    for x in 0..w {
        let dx = if mirror { w - 1 - x } else { x };
        let sx = (((x as u64 * scale_x_fp) >> 16) as usize).min(src_w - 1);
        if box_2x {
            let sx1 = (sx + 1).min(src_w - 1);
            let p00 = r0.add(sx * 4);
            let p01 = r0.add(sx1 * 4);
            let p10 = r1.add(sx * 4);
            let p11 = r1.add(sx1 * 4);
            let c0 = ((*p00 as u32 + *p01 as u32 + *p10 as u32 + *p11 as u32 + 2) >> 2) as u8;
            let c1 = ((*p00.add(1) as u32
                + *p01.add(1) as u32
                + *p10.add(1) as u32
                + *p11.add(1) as u32
                + 2)
                >> 2) as u8;
            let c2 = ((*p00.add(2) as u32
                + *p01.add(2) as u32
                + *p10.add(2) as u32
                + *p11.add(2) as u32
                + 2)
                >> 2) as u8;
            if fmt == PixelFormat::Bgra {
                *dst_r.add(dx) = c2;
                *dst_g.add(dx) = c1;
                *dst_b.add(dx) = c0;
            } else {
                *dst_r.add(dx) = c0;
                *dst_g.add(dx) = c1;
                *dst_b.add(dx) = c2;
            }
        } else {
            let p = r0.add(sx * 4);
            if fmt == PixelFormat::Bgra {
                *dst_r.add(dx) = *p.add(2);
                *dst_g.add(dx) = *p.add(1);
                *dst_b.add(dx) = *p;
            } else {
                *dst_r.add(dx) = *p;
                *dst_g.add(dx) = *p.add(1);
                *dst_b.add(dx) = *p.add(2);
            }
        }
    }
}

#[inline(always)]
unsafe fn hblur_planar_row(src: *const u8, dst: *mut u8, w: usize) {
    if w < 3 {
        std::ptr::copy_nonoverlapping(src, dst, w);
        return;
    }
    *dst = *src;
    let mut x = 1usize;
    #[cfg(target_arch = "aarch64")]
    {
        let end = w.saturating_sub(33);
        while x <= end {
            // 32 pixels per iteration (2x unrolled)
            let l0 = vld1q_u8(src.add(x - 1));
            let m0 = vld1q_u8(src.add(x));
            let r0 = vld1q_u8(src.add(x + 1));
            let l1 = vld1q_u8(src.add(x + 15));
            let m1 = vld1q_u8(src.add(x + 16));
            let r1 = vld1q_u8(src.add(x + 17));
            vst1q_u8(dst.add(x), vhaddq_u8(vhaddq_u8(l0, r0), m0));
            vst1q_u8(dst.add(x + 16), vhaddq_u8(vhaddq_u8(l1, r1), m1));
            x += 32;
        }
        let end16 = w.saturating_sub(17);
        while x <= end16 {
            let l = vld1q_u8(src.add(x - 1));
            let m = vld1q_u8(src.add(x));
            let r = vld1q_u8(src.add(x + 1));
            vst1q_u8(dst.add(x), vhaddq_u8(vhaddq_u8(l, r), m));
            x += 16;
        }
    }
    while x < w - 1 {
        let v = (*src.add(x - 1) as u32 + 2 * (*src.add(x) as u32) + *src.add(x + 1) as u32 + 2) >> 2;
        *dst.add(x) = v as u8;
        x += 1;
    }
    *dst.add(w - 1) = *src.add(w - 1);
}

/// 32-PIXEL DUAL-CHAIN Pure-NEON Quantizer!
/// Saturates Apple M5's 4-wide NEON pipelines by interleaving 2 independent 16-pixel chains
/// sharing preloaded centroid broadcast registers!
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn quantize_32px_neon(
    r0: uint8x16_t,
    g0: uint8x16_t,
    b0: uint8x16_t,
    r1: uint8x16_t,
    g1: uint8x16_t,
    b1: uint8x16_t,
    cr_v: &[uint8x16_t; MAX_NEON_K],
    cg_v: &[uint8x16_t; MAX_NEON_K],
    cb_v: &[uint8x16_t; MAX_NEON_K],
    idx_v: &[uint8x16_t; MAX_NEON_K],
    k: usize,
    use_luma_ramp: bool,
) -> (uint8x16_t, uint8x16_t) {
    if use_luma_ramp {
        let kv = vdup_n_u8(k as u8);
        let max_v = vdupq_n_u8((k - 1) as u8);
        let l0 = vhaddq_u8(vhaddq_u8(r0, b0), g0);
        let l1 = vhaddq_u8(vhaddq_u8(r1, b1), g1);
        let o0 = vminq_u8(
            vcombine_u8(
                vshrn_n_u16::<8>(vmull_u8(vget_low_u8(l0), kv)),
                vshrn_n_u16::<8>(vmull_u8(vget_high_u8(l0), kv)),
            ),
            max_v,
        );
        let o1 = vminq_u8(
            vcombine_u8(
                vshrn_n_u16::<8>(vmull_u8(vget_low_u8(l1), kv)),
                vshrn_n_u16::<8>(vmull_u8(vget_high_u8(l1), kv)),
            ),
            max_v,
        );
        return (o0, o1);
    }

    let c_r0 = *cr_v.get_unchecked(0);
    let c_g0 = *cg_v.get_unchecked(0);
    let c_b0 = *cb_v.get_unchecked(0);
    let mut bd0 = vhaddq_u8(vhaddq_u8(vabdq_u8(r0, c_r0), vabdq_u8(b0, c_b0)), vabdq_u8(g0, c_g0));
    let mut bd1 = vhaddq_u8(vhaddq_u8(vabdq_u8(r1, c_r0), vabdq_u8(b1, c_b0)), vabdq_u8(g1, c_g0));
    let mut bi0 = *idx_v.get_unchecked(0);
    let mut bi1 = bi0;

    for c in 1..k {
        let cr = *cr_v.get_unchecked(c);
        let cg = *cg_v.get_unchecked(c);
        let cb = *cb_v.get_unchecked(c);
        let ci = *idx_v.get_unchecked(c);

        let d0 = vhaddq_u8(vhaddq_u8(vabdq_u8(r0, cr), vabdq_u8(b0, cb)), vabdq_u8(g0, cg));
        let d1 = vhaddq_u8(vhaddq_u8(vabdq_u8(r1, cr), vabdq_u8(b1, cb)), vabdq_u8(g1, cg));

        let lt0 = vcltq_u8(d0, bd0);
        let lt1 = vcltq_u8(d1, bd1);
        bd0 = vminq_u8(d0, bd0);
        bd1 = vminq_u8(d1, bd1);
        bi0 = vbslq_u8(lt0, ci, bi0);
        bi1 = vbslq_u8(lt1, ci, bi1);
    }
    (bi0, bi1)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn quantize_16px_neon(
    r: uint8x16_t,
    g: uint8x16_t,
    b: uint8x16_t,
    cr_v: &[uint8x16_t; MAX_NEON_K],
    cg_v: &[uint8x16_t; MAX_NEON_K],
    cb_v: &[uint8x16_t; MAX_NEON_K],
    idx_v: &[uint8x16_t; MAX_NEON_K],
    k: usize,
    use_luma_ramp: bool,
) -> uint8x16_t {
    if use_luma_ramp {
        let luma = vhaddq_u8(vhaddq_u8(r, b), g);
        let kv = vdup_n_u8(k as u8);
        let lo = vshrn_n_u16::<8>(vmull_u8(vget_low_u8(luma), kv));
        let hi = vshrn_n_u16::<8>(vmull_u8(vget_high_u8(luma), kv));
        return vminq_u8(vcombine_u8(lo, hi), vdupq_n_u8((k - 1) as u8));
    }

    let mut best_d = vhaddq_u8(
        vhaddq_u8(vabdq_u8(r, *cr_v.get_unchecked(0)), vabdq_u8(b, *cb_v.get_unchecked(0))),
        vabdq_u8(g, *cg_v.get_unchecked(0)),
    );
    let mut best_i = *idx_v.get_unchecked(0);

    for c in 1..k {
        let dist = vhaddq_u8(
            vhaddq_u8(vabdq_u8(r, *cr_v.get_unchecked(c)), vabdq_u8(b, *cb_v.get_unchecked(c))),
            vabdq_u8(g, *cg_v.get_unchecked(c)),
        );
        let lt = vcltq_u8(dist, best_d);
        best_d = vminq_u8(dist, best_d);
        best_i = vbslq_u8(lt, *idx_v.get_unchecked(c), best_i);
    }
    best_i
}

#[inline(always)]
fn quantize_1px_scalar(
    r: u8,
    g: u8,
    b: u8,
    cr: &[u8; MAX_NEON_K],
    cg: &[u8; MAX_NEON_K],
    cb: &[u8; MAX_NEON_K],
    k: usize,
    use_luma_ramp: bool,
) -> u8 {
    if use_luma_ramp {
        let luma = (r as u32 + 2 * g as u32 + b as u32) >> 2;
        return ((luma * k as u32) >> 8).min((k - 1) as u32) as u8;
    }
    let ri = r as i32;
    let gi = g as i32;
    let bi = b as i32;
    let mut best_c = 0u8;
    let mut best_d = i32::MAX;
    for c in 0..k {
        let d = (ri - cr[c] as i32).abs()
            + 2 * (gi - cg[c] as i32).abs()
            + (bi - cb[c] as i32).abs();
        if d < best_d {
            best_d = d;
            best_c = c as u8;
        }
    }
    best_c
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn vblur_and_quant_row(
    r_up: *const u8,
    r_mid: *const u8,
    r_dn: *const u8,
    g_up: *const u8,
    g_mid: *const u8,
    g_dn: *const u8,
    b_up: *const u8,
    b_mid: *const u8,
    b_dn: *const u8,
    do_vblur: bool,
    lut_base: *const u8,
    cr: &[u8; MAX_NEON_K],
    cg: &[u8; MAX_NEON_K],
    cb: &[u8; MAX_NEON_K],
    #[cfg(target_arch = "aarch64")] cr_v: &[uint8x16_t; MAX_NEON_K],
    #[cfg(target_arch = "aarch64")] cg_v: &[uint8x16_t; MAX_NEON_K],
    #[cfg(target_arch = "aarch64")] cb_v: &[uint8x16_t; MAX_NEON_K],
    #[cfg(target_arch = "aarch64")] idx_v: &[uint8x16_t; MAX_NEON_K],
    k: usize,
    use_luma_ramp: bool,
    dst_lbl: *mut u8,
    w: usize,
) {
    // O(1) L1-resident 5-bit Perceptual L2 LUT path (used for K > 24 or high-fidelity static mode!)
    if !lut_base.is_null() {
        let mut x = 0usize;
        if do_vblur {
            #[cfg(target_arch = "aarch64")]
            {
                let mut rb = [0u8; 16];
                let mut gb = [0u8; 16];
                let mut bb = [0u8; 16];
                while x + 16 <= w {
                    let rv = vhaddq_u8(
                        vhaddq_u8(vld1q_u8(r_up.add(x)), vld1q_u8(r_dn.add(x))),
                        vld1q_u8(r_mid.add(x)),
                    );
                    let gv = vhaddq_u8(
                        vhaddq_u8(vld1q_u8(g_up.add(x)), vld1q_u8(g_dn.add(x))),
                        vld1q_u8(g_mid.add(x)),
                    );
                    let bv = vhaddq_u8(
                        vhaddq_u8(vld1q_u8(b_up.add(x)), vld1q_u8(b_dn.add(x))),
                        vld1q_u8(b_mid.add(x)),
                    );
                    vst1q_u8(rb.as_mut_ptr(), rv);
                    vst1q_u8(gb.as_mut_ptr(), gv);
                    vst1q_u8(bb.as_mut_ptr(), bv);
                    for i in 0..16 {
                        let idx = ((*rb.get_unchecked(i) as usize >> 3) << 10)
                            | ((*gb.get_unchecked(i) as usize >> 3) << 5)
                            | (*bb.get_unchecked(i) as usize >> 3);
                        *dst_lbl.add(x + i) = *lut_base.add(idx);
                    }
                    x += 16;
                }
            }
            while x < w {
                let r = ((*r_up.add(x) as u32 + 2 * (*r_mid.add(x) as u32) + *r_dn.add(x) as u32 + 2) >> 2) as usize;
                let g = ((*g_up.add(x) as u32 + 2 * (*g_mid.add(x) as u32) + *g_dn.add(x) as u32 + 2) >> 2) as usize;
                let b = ((*b_up.add(x) as u32 + 2 * (*b_mid.add(x) as u32) + *b_dn.add(x) as u32 + 2) >> 2) as usize;
                let idx = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3);
                *dst_lbl.add(x) = *lut_base.add(idx);
                x += 1;
            }
        } else {
            // 4x unrolled O(1) L1-resident LUT lookup!
            while x + 4 <= w {
                let i0 = ((*r_mid.add(x) as usize >> 3) << 10)
                    | ((*g_mid.add(x) as usize >> 3) << 5)
                    | (*b_mid.add(x) as usize >> 3);
                let i1 = ((*r_mid.add(x + 1) as usize >> 3) << 10)
                    | ((*g_mid.add(x + 1) as usize >> 3) << 5)
                    | (*b_mid.add(x + 1) as usize >> 3);
                let i2 = ((*r_mid.add(x + 2) as usize >> 3) << 10)
                    | ((*g_mid.add(x + 2) as usize >> 3) << 5)
                    | (*b_mid.add(x + 2) as usize >> 3);
                let i3 = ((*r_mid.add(x + 3) as usize >> 3) << 10)
                    | ((*g_mid.add(x + 3) as usize >> 3) << 5)
                    | (*b_mid.add(x + 3) as usize >> 3);
                *dst_lbl.add(x) = *lut_base.add(i0);
                *dst_lbl.add(x + 1) = *lut_base.add(i1);
                *dst_lbl.add(x + 2) = *lut_base.add(i2);
                *dst_lbl.add(x + 3) = *lut_base.add(i3);
                x += 4;
            }
            while x < w {
                let idx = ((*r_mid.add(x) as usize >> 3) << 10)
                    | ((*g_mid.add(x) as usize >> 3) << 5)
                    | (*b_mid.add(x) as usize >> 3);
                *dst_lbl.add(x) = *lut_base.add(idx);
                x += 1;
            }
        }
        return;
    }

    let mut x = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        if do_vblur {
            while x + 32 <= w {
                let rv0 = vhaddq_u8(
                    vhaddq_u8(vld1q_u8(r_up.add(x)), vld1q_u8(r_dn.add(x))),
                    vld1q_u8(r_mid.add(x)),
                );
                let gv0 = vhaddq_u8(
                    vhaddq_u8(vld1q_u8(g_up.add(x)), vld1q_u8(g_dn.add(x))),
                    vld1q_u8(g_mid.add(x)),
                );
                let bv0 = vhaddq_u8(
                    vhaddq_u8(vld1q_u8(b_up.add(x)), vld1q_u8(b_dn.add(x))),
                    vld1q_u8(b_mid.add(x)),
                );
                let x1 = x + 16;
                let rv1 = vhaddq_u8(
                    vhaddq_u8(vld1q_u8(r_up.add(x1)), vld1q_u8(r_dn.add(x1))),
                    vld1q_u8(r_mid.add(x1)),
                );
                let gv1 = vhaddq_u8(
                    vhaddq_u8(vld1q_u8(g_up.add(x1)), vld1q_u8(g_dn.add(x1))),
                    vld1q_u8(g_mid.add(x1)),
                );
                let bv1 = vhaddq_u8(
                    vhaddq_u8(vld1q_u8(b_up.add(x1)), vld1q_u8(b_dn.add(x1))),
                    vld1q_u8(b_mid.add(x1)),
                );
                let (l0, l1) = quantize_32px_neon(
                    rv0, gv0, bv0, rv1, gv1, bv1, cr_v, cg_v, cb_v, idx_v, k, use_luma_ramp,
                );
                vst1q_u8(dst_lbl.add(x), l0);
                vst1q_u8(dst_lbl.add(x1), l1);
                x += 32;
            }
            while x + 16 <= w {
                let rv = vhaddq_u8(
                    vhaddq_u8(vld1q_u8(r_up.add(x)), vld1q_u8(r_dn.add(x))),
                    vld1q_u8(r_mid.add(x)),
                );
                let gv = vhaddq_u8(
                    vhaddq_u8(vld1q_u8(g_up.add(x)), vld1q_u8(g_dn.add(x))),
                    vld1q_u8(g_mid.add(x)),
                );
                let bv = vhaddq_u8(
                    vhaddq_u8(vld1q_u8(b_up.add(x)), vld1q_u8(b_dn.add(x))),
                    vld1q_u8(b_mid.add(x)),
                );
                let lbl = quantize_16px_neon(rv, gv, bv, cr_v, cg_v, cb_v, idx_v, k, use_luma_ramp);
                vst1q_u8(dst_lbl.add(x), lbl);
                x += 16;
            }
        } else {
            while x + 32 <= w {
                let x1 = x + 16;
                let (l0, l1) = quantize_32px_neon(
                    vld1q_u8(r_mid.add(x)),
                    vld1q_u8(g_mid.add(x)),
                    vld1q_u8(b_mid.add(x)),
                    vld1q_u8(r_mid.add(x1)),
                    vld1q_u8(g_mid.add(x1)),
                    vld1q_u8(b_mid.add(x1)),
                    cr_v,
                    cg_v,
                    cb_v,
                    idx_v,
                    k,
                    use_luma_ramp,
                );
                vst1q_u8(dst_lbl.add(x), l0);
                vst1q_u8(dst_lbl.add(x1), l1);
                x += 32;
            }
            while x + 16 <= w {
                let lbl = quantize_16px_neon(
                    vld1q_u8(r_mid.add(x)),
                    vld1q_u8(g_mid.add(x)),
                    vld1q_u8(b_mid.add(x)),
                    cr_v,
                    cg_v,
                    cb_v,
                    idx_v,
                    k,
                    use_luma_ramp,
                );
                vst1q_u8(dst_lbl.add(x), lbl);
                x += 16;
            }
        }
    }

    while x < w {
        let (r, g, b) = if do_vblur {
            (
                ((*r_up.add(x) as u32 + 2 * (*r_mid.add(x) as u32) + *r_dn.add(x) as u32 + 2) >> 2)
                    as u8,
                ((*g_up.add(x) as u32 + 2 * (*g_mid.add(x) as u32) + *g_dn.add(x) as u32 + 2) >> 2)
                    as u8,
                ((*b_up.add(x) as u32 + 2 * (*b_mid.add(x) as u32) + *b_dn.add(x) as u32 + 2) >> 2)
                    as u8,
            )
        } else {
            (*r_mid.add(x), *g_mid.add(x), *b_mid.add(x))
        };
        *dst_lbl.add(x) = quantize_1px_scalar(r, g, b, cr, cg, cb, k, use_luma_ramp);
        x += 1;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn vblur_quant_and_seed_row(
    r_up: *const u8,
    r_mid: *const u8,
    r_dn: *const u8,
    g_up: *const u8,
    g_mid: *const u8,
    g_dn: *const u8,
    b_up: *const u8,
    b_mid: *const u8,
    b_dn: *const u8,
    do_vblur: bool,
    lut_base: *const u8,
    cr: &[u8; MAX_NEON_K],
    cg: &[u8; MAX_NEON_K],
    cb: &[u8; MAX_NEON_K],
    #[cfg(target_arch = "aarch64")] cr_v: &[uint8x16_t; MAX_NEON_K],
    #[cfg(target_arch = "aarch64")] cg_v: &[uint8x16_t; MAX_NEON_K],
    #[cfg(target_arch = "aarch64")] cb_v: &[uint8x16_t; MAX_NEON_K],
    #[cfg(target_arch = "aarch64")] idx_v: &[uint8x16_t; MAX_NEON_K],
    k: usize,
    use_luma_ramp: bool,
    dst_row_padded: *mut u8,
    py: usize,
    w: usize,
    bucket: &mut ThreadSeedBucket,
) {
    vblur_and_quant_row(
        r_up,
        r_mid,
        r_dn,
        g_up,
        g_mid,
        g_dn,
        b_up,
        b_mid,
        b_dn,
        do_vblur,
        lut_base,
        cr,
        cg,
        cb,
        #[cfg(target_arch = "aarch64")]
        cr_v,
        #[cfg(target_arch = "aarch64")]
        cg_v,
        #[cfg(target_arch = "aarch64")]
        cb_v,
        #[cfg(target_arch = "aarch64")]
        idx_v,
        k,
        use_luma_ramp,
        dst_row_padded.add(1),
        w,
    );

    let py_shifted = (py as u32) << 16;
    let row = dst_row_padded.add(1);
    let mut px = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        while px + 16 <= w {
            let cur = vld1q_u8(row.add(px));
            let left = vld1q_u8(row.add(px).sub(1));
            if vminvq_u8(vceqq_u8(cur, left)) == 0xFF {
                let c = *row.add(px) as usize;
                *bucket.counts.get_unchecked_mut(c) += 16;
                px += 16;
                continue;
            }
            for i in 0..16 {
                let x = px + i;
                let c = *row.add(x);
                let ci = c as usize;
                *bucket.counts.get_unchecked_mut(ci) += 1;
                if c != *row.add(x).sub(1) {
                    bucket.seeds.get_unchecked_mut(ci).push(py_shifted | (x as u32));
                }
            }
            px += 16;
        }
    }
    while px < w {
        let c = *row.add(px);
        let ci = c as usize;
        *bucket.counts.get_unchecked_mut(ci) += 1;
        if c != *row.add(px).sub(1) {
            bucket.seeds.get_unchecked_mut(ci).push(py_shifted | (px as u32));
        }
        px += 1;
    }
}

#[inline]
unsafe fn despeckle_and_seed_row(
    s_up: *const u8,
    s_mid: *const u8,
    s_dn: *const u8,
    drow: *mut u8,
    py: usize,
    w: usize,
    bucket: &mut ThreadSeedBucket,
) {
    let py_shifted = (py as u32) << 16;
    let mut prev_out: u8 = SENTINEL;
    let mut x = 1usize;

    #[cfg(target_arch = "aarch64")]
    {
        while x + 16 <= w + 1 {
            let c = vld1q_u8(s_mid.add(x));
            let n = vld1q_u8(s_up.add(x));
            let s = vld1q_u8(s_dn.add(x));
            let l = vld1q_u8(s_mid.add(x - 1));
            let r = vld1q_u8(s_mid.add(x + 1));

            let all_eq = vandq_u8(
                vandq_u8(vceqq_u8(c, n), vceqq_u8(c, s)),
                vandq_u8(vceqq_u8(c, l), vceqq_u8(c, r)),
            );
            if vminvq_u8(all_eq) == 0xFF {
                vst1q_u8(drow.add(x), c);
                let c0 = *s_mid.add(x);
                let ci = c0 as usize;
                *bucket.counts.get_unchecked_mut(ci) += 16;
                if c0 != prev_out {
                    bucket
                        .seeds
                        .get_unchecked_mut(ci)
                        .push(py_shifted | ((x - 1) as u32));
                    prev_out = c0;
                }
                x += 16;
                continue;
            }

            for k in 0..16 {
                let px = x + k;
                let out_v = despeckle_isolated_px(
                    *s_mid.add(px),
                    *s_up.add(px),
                    *s_dn.add(px),
                    *s_mid.add(px - 1),
                    *s_mid.add(px + 1),
                );

                *drow.add(px) = out_v;
                let ci = out_v as usize;
                *bucket.counts.get_unchecked_mut(ci) += 1;
                if out_v != prev_out {
                    bucket
                        .seeds
                        .get_unchecked_mut(ci)
                        .push(py_shifted | ((px - 1) as u32));
                    prev_out = out_v;
                }
            }
            x += 16;
        }
    }

    while x <= w {
        let out_v = despeckle_isolated_px(
            *s_mid.add(x),
            *s_up.add(x),
            *s_dn.add(x),
            *s_mid.add(x - 1),
            *s_mid.add(x + 1),
        );
        *drow.add(x) = out_v;
        let ci = out_v as usize;
        *bucket.counts.get_unchecked_mut(ci) += 1;
        if out_v != prev_out {
            bucket
                .seeds
                .get_unchecked_mut(ci)
                .push(py_shifted | ((x - 1) as u32));
            prev_out = out_v;
        }
        x += 1;
    }
}
