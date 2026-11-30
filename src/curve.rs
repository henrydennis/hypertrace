//! Ultra-fast geometric smoothing, closed-loop iterative Ramer-Douglas-Peucker simplification,
//! and corner-aware Quadratic/Cubic Bezier curve fitting with ZERO per-contour heap allocation!

use crate::contour::Pt16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveMode {
    /// Corner-aware Quadratic B-Spline (`Q`/`q`) — silky smooth, zero overshoot, compact.
    SmoothQuad = 0,
    /// Interpolating Catmull-Rom Cubic Bezier (`C`/`c`) — crisp & fluid.
    SmoothCubic = 1,
    /// Simplified polygonal (`L`/`l`) — fastest, sharp geometric poster look.
    Polygon = 2,
}

impl CurveMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::SmoothCubic,
            2 => Self::Polygon,
            _ => Self::SmoothQuad,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PtF {
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Copy, Debug)]
pub enum PathCmd {
    MoveTo(f32, f32),
    LineTo(f32, f32),
    QuadTo(f32, f32, f32, f32),
    CubicTo(f32, f32, f32, f32, f32, f32),
    Close,
}

/// Per-thread reusable geometric scratch workspace (zero mallocs during hot loop!).
pub struct CurveScratch {
    pub work_a: Vec<PtF>,
    pub work_b: Vec<PtF>,
    pub simp: Vec<PtF>,
    pub keep: Vec<u8>,
    pub stack: Vec<(usize, usize)>,
    pub corners: Vec<u8>,
}

impl CurveScratch {
    pub fn new() -> Self {
        Self {
            work_a: Vec::with_capacity(2048),
            work_b: Vec::with_capacity(2048),
            simp: Vec::with_capacity(1024),
            keep: Vec::with_capacity(2048),
            stack: Vec::with_capacity(256),
            corners: Vec::with_capacity(1024),
        }
    }
}

/// Processes a single raw closed contour `raw` into smoothed, simplified SVG path commands.
/// Fuses Pt16->PtF conversion + first smoothing pass and skips all border checks for the 97%
/// of contours that don't touch the image boundary!
#[allow(clippy::too_many_arguments)]
pub fn fit_contour<F>(
    raw: &[Pt16],
    img_w: f32,
    img_h: f32,
    touches_border: bool,
    smooth_passes: u8,
    simplify_eps: f32,
    corner_deg: f32,
    mode: CurveMode,
    scratch: &mut CurveScratch,
    mut emit: F,
) -> usize
where
    F: FnMut(PathCmd),
{
    let n = raw.len();
    if n < 3 {
        return 0;
    }

    // Fused Pt16->PtF conversion + Pass 1 of symmetric [0.25, 0.5, 0.25] staircase smoothing!
    let passes = smooth_passes.min(4);
    scratch.work_a.clear();
    scratch.work_a.reserve(n);

    if passes == 0 {
        for &p in raw {
            scratch.work_a.push(PtF {
                x: p.x as f32,
                y: p.y as f32,
            });
        }
    } else if !touches_border {
        // ULTRA-FAST INTERIOR PATH (~97% of contours!): zero border branches, single fused pass!
        let last = n - 1;
        let p_last = raw[last];
        let p0 = raw[0];
        let p1 = raw[1];
        scratch.work_a.push(PtF {
            x: 0.25 * (p_last.x as f32 + p1.x as f32) + 0.5 * p0.x as f32,
            y: 0.25 * (p_last.y as f32 + p1.y as f32) + 0.5 * p0.y as f32,
        });
        for i in 1..last {
            let prev = unsafe { *raw.get_unchecked(i - 1) };
            let cur = unsafe { *raw.get_unchecked(i) };
            let next = unsafe { *raw.get_unchecked(i + 1) };
            scratch.work_a.push(PtF {
                x: 0.25 * (prev.x as f32 + next.x as f32) + 0.5 * cur.x as f32,
                y: 0.25 * (prev.y as f32 + next.y as f32) + 0.5 * cur.y as f32,
            });
        }
        let p_prev = raw[last - 1];
        scratch.work_a.push(PtF {
            x: 0.25 * (p_prev.x as f32 + p0.x as f32) + 0.5 * p_last.x as f32,
            y: 0.25 * (p_prev.y as f32 + p0.y as f32) + 0.5 * p_last.y as f32,
        });
    } else {
        // Border-touching contour: pin vertices on frame edges so outer border stays razor-sharp
        for i in 0..n {
            let p = raw[i];
            let px = p.x as f32;
            let py = p.y as f32;
            let on_bx = px <= 0.01 || px >= img_w - 0.01;
            let on_by = py <= 0.01 || py >= img_h - 0.01;
            if on_bx && on_by {
                scratch.work_a.push(PtF { x: px, y: py });
                continue;
            }
            let prev = raw[if i == 0 { n - 1 } else { i - 1 }];
            let next = raw[if i + 1 == n { 0 } else { i + 1 }];
            let nx = if on_bx {
                px
            } else {
                0.25 * (prev.x as f32 + next.x as f32) + 0.5 * px
            };
            let ny = if on_by {
                py
            } else {
                0.25 * (prev.y as f32 + next.y as f32) + 0.5 * py
            };
            scratch.work_a.push(PtF { x: nx, y: ny });
        }
    }

    // Extra smoothing passes (only if smooth_passes >= 2)
    for _ in 1..passes {
        let len = scratch.work_a.len();
        scratch.work_b.clear();
        scratch.work_b.reserve(len);
        if !touches_border {
            for i in 0..len {
                let p = scratch.work_a[i];
                let prev = scratch.work_a[if i == 0 { len - 1 } else { i - 1 }];
                let next = scratch.work_a[if i + 1 == len { 0 } else { i + 1 }];
                scratch.work_b.push(PtF {
                    x: 0.25 * (prev.x + next.x) + 0.5 * p.x,
                    y: 0.25 * (prev.y + next.y) + 0.5 * p.y,
                });
            }
        } else {
            for i in 0..len {
                let p = scratch.work_a[i];
                let on_bx = p.x <= 0.01 || p.x >= img_w - 0.01;
                let on_by = p.y <= 0.01 || p.y >= img_h - 0.01;
                if on_bx && on_by {
                    scratch.work_b.push(p);
                    continue;
                }
                let prev = scratch.work_a[if i == 0 { len - 1 } else { i - 1 }];
                let next = scratch.work_a[if i + 1 == len { 0 } else { i + 1 }];
                scratch.work_b.push(PtF {
                    x: if on_bx { p.x } else { 0.25 * (prev.x + next.x) + 0.5 * p.x },
                    y: if on_by { p.y } else { 0.25 * (prev.y + next.y) + 0.5 * p.y },
                });
            }
        }
        std::mem::swap(&mut scratch.work_a, &mut scratch.work_b);
    }

    // 3. Closed-loop iterative Ramer-Douglas-Peucker simplification (fast-path tiny <= 4 loops!)
    if n <= 4 {
        scratch.simp.clear();
        scratch.simp.extend_from_slice(&scratch.work_a);
    } else {
        simplify_closed_rdp(
            &scratch.work_a,
            simplify_eps,
            img_w,
            img_h,
            touches_border,
            &mut scratch.keep,
            &mut scratch.stack,
            &mut scratch.simp,
        );
    }

    let m = scratch.simp.len();
    if m < 3 {
        return 0;
    }

    // 4. Emit vector commands according to CurveMode
    match mode {
        CurveMode::Polygon => {
            let p0 = scratch.simp[0];
            emit(PathCmd::MoveTo(p0.x, p0.y));
            for i in 1..m {
                let p = scratch.simp[i];
                emit(PathCmd::LineTo(p.x, p.y));
            }
            emit(PathCmd::Close);
            m
        }
        CurveMode::SmoothQuad => emit_smooth_quadratic(
            &scratch.simp,
            img_w,
            img_h,
            touches_border,
            corner_deg,
            &mut scratch.corners,
            emit,
        ),
        CurveMode::SmoothCubic => emit_smooth_cubic(
            &scratch.simp,
            img_w,
            img_h,
            touches_border,
            corner_deg,
            &mut scratch.corners,
            emit,
        ),
    }
}

/// Iterative zero-allocation closed-loop RDP simplification.
#[allow(clippy::too_many_arguments)]
fn simplify_closed_rdp(
    pts: &[PtF],
    eps: f32,
    img_w: f32,
    img_h: f32,
    touches_border: bool,
    keep: &mut Vec<u8>,
    stack: &mut Vec<(usize, usize)>,
    out: &mut Vec<PtF>,
) {
    let n = pts.len();
    out.clear();
    if n <= 3 || eps <= 0.001 {
        out.extend_from_slice(pts);
        return;
    }

    let eps2 = eps * eps;
    keep.clear();
    keep.resize(n, 0);

    let p0 = pts[0];
    let mut split = n / 2;
    let mut max_d2 = -1.0f32;
    for i in 1..n {
        let p = unsafe { *pts.get_unchecked(i) };
        let dx = p.x - p0.x;
        let dy = p.y - p0.y;
        let d2 = dx * dx + dy * dy;
        if d2 > max_d2 {
            max_d2 = d2;
            split = i;
        }
    }

    keep[0] = 1;
    keep[split] = 1;

    if touches_border {
        let m = pts.len();
        for i in 0..m {
            let p = pts[i];
            let on_l = p.x <= 0.01;
            let on_r = p.x >= img_w - 0.01;
            let on_t = p.y <= 0.01;
            let on_b = p.y >= img_h - 0.01;
            let on_any = on_l || on_r || on_t || on_b;
            if !on_any {
                continue;
            }
            // Pin all 4 image corners AND every border entry/exit vertex where contour meets the frame!
            if (on_l || on_r) && (on_t || on_b) {
                keep[i] = 1;
                continue;
            }
            let prev = pts[if i == 0 { m - 1 } else { i - 1 }];
            let next = pts[if i + 1 == m { 0 } else { i + 1 }];
            let prev_same = (on_l && prev.x <= 0.01)
                || (on_r && prev.x >= img_w - 0.01)
                || (on_t && prev.y <= 0.01)
                || (on_b && prev.y >= img_h - 0.01);
            let next_same = (on_l && next.x <= 0.01)
                || (on_r && next.x >= img_w - 0.01)
                || (on_t && next.y <= 0.01)
                || (on_b && next.y >= img_h - 0.01);
            if !prev_same || !next_same {
                keep[i] = 1;
            }
        }
    }

    rdp_chain(pts, 0, split, eps2, keep, stack);
    rdp_chain_wrap(pts, split, n, eps2, keep, stack);

    for i in 0..n {
        if unsafe { *keep.get_unchecked(i) } != 0 {
            out.push(unsafe { *pts.get_unchecked(i) });
        }
    }
}

#[inline(always)]
fn point_seg_dist2_precomp(p: PtF, a: PtF, dx: f32, dy: f32, inv_len2: f32) -> f32 {
    if inv_len2 <= 0.0 {
        let ex = p.x - a.x;
        let ey = p.y - a.y;
        return ex * ex + ey * ey;
    }
    let rx = p.x - a.x;
    let ry = p.y - a.y;
    let t = ((rx * dx + ry * dy) * inv_len2).clamp(0.0, 1.0);
    let ex = rx - t * dx;
    let ey = ry - t * dy;
    ex * ex + ey * ey
}

fn rdp_chain(
    pts: &[PtF],
    start: usize,
    end: usize,
    eps2: f32,
    keep: &mut [u8],
    stack: &mut Vec<(usize, usize)>,
) {
    stack.clear();
    if end > start + 1 {
        stack.push((start, end));
    }
    while let Some((a, b)) = stack.pop() {
        let pa = pts[a];
        let pb = pts[b];
        // Hoist dx, dy, and 1/len2 OUTSIDE the inner loop -> ZERO divisions per vertex!
        let dx = pb.x - pa.x;
        let dy = pb.y - pa.y;
        let len2 = dx * dx + dy * dy;
        let inv_len2 = if len2 > 1e-8 { 1.0 / len2 } else { 0.0 };

        let mut best_idx = a;
        let mut best_d2 = -1.0f32;
        for i in (a + 1)..b {
            let d2 = point_seg_dist2_precomp(pts[i], pa, dx, dy, inv_len2);
            if d2 > best_d2 {
                best_d2 = d2;
                best_idx = i;
            }
        }
        if best_d2 > eps2 {
            keep[best_idx] = 1;
            if best_idx > a + 1 {
                stack.push((a, best_idx));
            }
            if b > best_idx + 1 {
                stack.push((best_idx, b));
            }
        }
    }
}

fn rdp_chain_wrap(
    pts: &[PtF],
    start: usize,
    end_wrap: usize, // == pts.len(), meaning index 0
    eps2: f32,
    keep: &mut [u8],
    stack: &mut Vec<(usize, usize)>,
) {
    let n = pts.len();
    stack.clear();
    if end_wrap > start + 1 {
        stack.push((start, end_wrap));
    }
    while let Some((a, b)) = stack.pop() {
        let pa = pts[if a == n { 0 } else { a }];
        let pb = pts[if b == n { 0 } else { b }];
        let dx = pb.x - pa.x;
        let dy = pb.y - pa.y;
        let len2 = dx * dx + dy * dy;
        let inv_len2 = if len2 > 1e-8 { 1.0 / len2 } else { 0.0 };

        let mut best_idx = a;
        let mut best_d2 = -1.0f32;
        for i in (a + 1)..b {
            let d2 = point_seg_dist2_precomp(pts[i], pa, dx, dy, inv_len2);
            if d2 > best_d2 {
                best_d2 = d2;
                best_idx = i;
            }
        }
        if best_d2 > eps2 {
            keep[best_idx] = 1;
            if best_idx > a + 1 {
                stack.push((a, best_idx));
            }
            if b > best_idx + 1 {
                stack.push((best_idx, b));
            }
        }
    }
}

/// Detects sharp corners with ZERO `sqrt()` and ZERO division!
fn detect_corners(
    pts: &[PtF],
    img_w: f32,
    img_h: f32,
    touches_border: bool,
    corner_deg: f32,
    corners: &mut Vec<u8>,
) {
    let m = pts.len();
    corners.clear();
    corners.resize(m, 0);
    let cos_thresh = (180.0 - corner_deg.clamp(20.0, 175.0)).to_radians().cos();
    let cos_thresh_sq = cos_thresh * cos_thresh;
    let thresh_pos = cos_thresh >= 0.0;

    for i in 0..m {
        let p = unsafe { *pts.get_unchecked(i) };
        if touches_border {
            let on_bx = p.x <= 0.01 || p.x >= img_w - 0.01;
            let on_by = p.y <= 0.01 || p.y >= img_h - 0.01;
            // Mark EVERY border vertex as sharp so segments along the outer image frame stay
            // 100% flush with the frame edges and NEVER pull inward leaving border gaps!
            if on_bx || on_by {
                corners[i] = 1;
                continue;
            }
        }
        let prev = unsafe { *pts.get_unchecked(if i == 0 { m - 1 } else { i - 1 }) };
        let next = unsafe { *pts.get_unchecked(if i + 1 == m { 0 } else { i + 1 }) };
        let v1x = p.x - prev.x;
        let v1y = p.y - prev.y;
        let v2x = next.x - p.x;
        let v2y = next.y - p.y;
        let l1_sq = v1x * v1x + v1y * v1y;
        let l2_sq = v2x * v2x + v2y * v2y;
        let prod_sq = l1_sq * l2_sq;
        if prod_sq > 1e-8 {
            let dot = v1x * v2x + v1y * v2y;
            let is_corner = if thresh_pos {
                dot <= 0.0 || (dot * dot) < cos_thresh_sq * prod_sq
            } else {
                dot < 0.0 && (dot * dot) > cos_thresh_sq * prod_sq
            };
            if is_corner {
                corners[i] = 1;
            }
        }
    }
}

/// Corner-aware Quadratic B-Spline midpoint fitter (`M ... L / Q ... Z`).
fn emit_smooth_quadratic<F>(
    pts: &[PtF],
    img_w: f32,
    img_h: f32,
    touches_border: bool,
    corner_deg: f32,
    corners: &mut Vec<u8>,
    mut emit: F,
) -> usize
where
    F: FnMut(PathCmd),
{
    let m = pts.len();
    detect_corners(pts, img_w, img_h, touches_border, corner_deg, corners);

    // Start at midpoint between pts[m-1] and pts[0] (or at pts[0] if pts[0] is a corner)
    let p_last = pts[m - 1];
    let p0 = pts[0];
    let start = if corners[0] != 0 {
        p0
    } else {
        PtF {
            x: 0.5 * (p_last.x + p0.x),
            y: 0.5 * (p_last.y + p0.y),
        }
    };
    emit(PathCmd::MoveTo(start.x, start.y));

    let mut nodes = 1usize;
    for i in 0..m {
        let next_idx = if i + 1 == m { 0 } else { i + 1 };
        let cur = pts[i];
        let next = pts[next_idx];
        if corners[i] != 0 {
            // Current pen position is guaranteed to be at `cur`.
            // If `next` is also a sharp corner, draw a straight edge to it;
            // otherwise the next smooth vertex will start its QuadTo right from `cur`.
            if corners[next_idx] != 0 {
                // Skip closing redundant LineTo back to start if i == m - 1 (Close handles it)
                if next_idx != 0 {
                    emit(PathCmd::LineTo(next.x, next.y));
                    nodes += 1;
                }
            }
        } else {
            let (end_x, end_y) = if corners[next_idx] != 0 {
                (next.x, next.y)
            } else {
                (0.5 * (cur.x + next.x), 0.5 * (cur.y + next.y))
            };
            emit(PathCmd::QuadTo(cur.x, cur.y, end_x, end_y));
            nodes += 1;
        }
    }
    emit(PathCmd::Close);
    nodes
}

/// Corner-aware Catmull-Rom -> Cubic Bezier (`C`) interpolating curve fitter.
fn emit_smooth_cubic<F>(
    pts: &[PtF],
    img_w: f32,
    img_h: f32,
    touches_border: bool,
    corner_deg: f32,
    corners: &mut Vec<u8>,
    mut emit: F,
) -> usize
where
    F: FnMut(PathCmd),
{
    let m = pts.len();
    detect_corners(pts, img_w, img_h, touches_border, corner_deg, corners);

    emit(PathCmd::MoveTo(pts[0].x, pts[0].y));
    let mut nodes = 1usize;

    // Tension 1/6 (standard Catmull-Rom to Cubic Bezier conversion)
    const TENSION: f32 = 1.0 / 6.0;

    for i in 0..m {
        let p0 = pts[if i == 0 { m - 1 } else { i - 1 }];
        let p1 = pts[i];
        let p2 = pts[(i + 1) % m];
        let p3 = pts[(i + 2) % m];

        let c1_corner = corners[i] != 0;
        let c2_corner = corners[(i + 1) % m] != 0;

        if c1_corner && c2_corner {
            emit(PathCmd::LineTo(p2.x, p2.y));
        } else {
            let cp1x = if c1_corner {
                p1.x + (p2.x - p1.x) * 0.333
            } else {
                p1.x + (p2.x - p0.x) * TENSION
            };
            let cp1y = if c1_corner {
                p1.y + (p2.y - p1.y) * 0.333
            } else {
                p1.y + (p2.y - p0.y) * TENSION
            };
            let cp2x = if c2_corner {
                p2.x - (p2.x - p1.x) * 0.333
            } else {
                p2.x - (p3.x - p1.x) * TENSION
            };
            let cp2y = if c2_corner {
                p2.y - (p2.y - p1.y) * 0.333
            } else {
                p2.y - (p3.y - p1.y) * TENSION
            };
            emit(PathCmd::CubicTo(cp1x, cp1y, cp2x, cp2y, p2.x, p2.y));
        }
        nodes += 1;
    }

    emit(PathCmd::Close);
    nodes
}
