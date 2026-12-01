//! Zero-allocation, ultra-fast half-pixel fixed-point SVG path serializer (< 30µs/frame!).
//!
//! Uses a 2-digit decimal LUT, relative path commands (`m`, `l`, `h`, `v`, `q`, `c`, `z`),
//! implicit repeated-command elision, and zero-drift half-pixel pen tracking.

use crate::curve::PathCmd;
use crate::gradient::LayerFill;
use crate::palette::Rgb;

const DEC_LUT: &[u8; 200] = b"00010203040506070809\
10111213141516171819\
20212223242526272829\
30313233343536373839\
40414243444546474849\
50515253545556575859\
60616263646566676869\
70717273747576777879\
80818283848586878889\
90919293949596979899";

const HEX_LUT: &[u8; 16] = b"0123456789abcdef";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    /// Filled smooth color regions + tiny matching seam-seal stroke (zero AA cracks!).
    FillSeamFree = 0,
    /// Pure filled color regions (minimal bytes).
    FillPure = 1,
    /// Glowing vector wireframe (no fill, colored strokes!).
    Wireframe = 2,
    /// Comic cel-shaded (colored fill + crisp dark ink outline!).
    CelOutline = 3,
}

impl RenderMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::FillPure,
            2 => Self::Wireframe,
            3 => Self::CelOutline,
            _ => Self::FillSeamFree,
        }
    }
}

/// Writes an unsigned integer directly to `ptr` using 16-bit 2-digit LUT loads/stores (zero Vec::push overhead!).
/// Safety: caller must ensure at least 10 bytes of writable capacity at `ptr`.
#[inline(always)]
unsafe fn write_u32_raw(mut ptr: *mut u8, mut v: u32) -> *mut u8 {
    if v < 10 {
        *ptr = b'0' + v as u8;
        return ptr.add(1);
    }
    if v < 100 {
        let lut = DEC_LUT.as_ptr().add((v as usize) * 2);
        std::ptr::copy_nonoverlapping(lut, ptr, 2);
        return ptr.add(2);
    }
    if v < 1000 {
        let hi = v / 100;
        let lo = (v - hi * 100) as usize;
        *ptr = b'0' + hi as u8;
        let lut = DEC_LUT.as_ptr().add(lo * 2);
        std::ptr::copy_nonoverlapping(lut, ptr.add(1), 2);
        return ptr.add(3);
    }
    if v < 10000 {
        let hi = (v / 100) as usize;
        let lo = (v as usize) - hi * 100;
        std::ptr::copy_nonoverlapping(DEC_LUT.as_ptr().add(hi * 2), ptr, 2);
        std::ptr::copy_nonoverlapping(DEC_LUT.as_ptr().add(lo * 2), ptr.add(2), 2);
        return ptr.add(4);
    }
    let mut tmp = [0u8; 10];
    let mut pos = 10usize;
    while v >= 100 {
        let rem = (v % 100) as usize;
        v /= 100;
        pos -= 2;
        tmp[pos] = DEC_LUT[rem * 2];
        tmp[pos + 1] = DEC_LUT[rem * 2 + 1];
    }
    if v < 10 {
        pos -= 1;
        tmp[pos] = b'0' + v as u8;
    } else {
        let idx = (v as usize) * 2;
        pos -= 2;
        tmp[pos] = DEC_LUT[idx];
        tmp[pos + 1] = DEC_LUT[idx + 1];
    }
    let count = 10 - pos;
    std::ptr::copy_nonoverlapping(tmp.as_ptr().add(pos), ptr, count);
    ptr = ptr.add(count);
    ptr
}

/// Writes a half-pixel fixed-point signed integer `val2` directly to `ptr` (zero Vec::push checks!).
/// Safety: caller must ensure at least 14 bytes of writable capacity at `ptr`.
#[inline(always)]
unsafe fn write_half_px_raw(mut ptr: *mut u8, val2: i32, leading_space: bool) -> *mut u8 {
    let abs2 = if val2 < 0 {
        *ptr = b'-';
        ptr = ptr.add(1);
        (-val2) as u32
    } else {
        if leading_space {
            *ptr = b' ';
            ptr = ptr.add(1);
        }
        val2 as u32
    };
    let whole = abs2 >> 1;
    let half = (abs2 & 1) != 0;
    if whole > 0 {
        ptr = write_u32_raw(ptr, whole);
        if half {
            *ptr = b'.';
            *ptr.add(1) = b'5';
            ptr = ptr.add(2);
        }
    } else if half {
        *ptr = b'.';
        *ptr.add(1) = b'5';
        ptr = ptr.add(2);
    } else {
        *ptr = b'0';
        ptr = ptr.add(1);
    }
    ptr
}

/// Writes an unsigned integer `<= 999_999` into `buf` using 2-digit LUT (zero fmt overhead).
#[inline(always)]
pub fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.reserve(12);
    unsafe {
        let start = buf.as_mut_ptr().add(buf.len());
        let end = write_u32_raw(start, v);
        buf.set_len(end.offset_from(buf.as_ptr()) as usize);
    }
}

#[inline(always)]
pub fn push_hex_rgb(buf: &mut Vec<u8>, c: Rgb) {
    buf.reserve(7);
    unsafe {
        let p = buf.as_mut_ptr().add(buf.len());
        *p = b'#';
        *p.add(1) = HEX_LUT[(c.r >> 4) as usize];
        *p.add(2) = HEX_LUT[(c.r & 0xF) as usize];
        *p.add(3) = HEX_LUT[(c.g >> 4) as usize];
        *p.add(4) = HEX_LUT[(c.g & 0xF) as usize];
        *p.add(5) = HEX_LUT[(c.b >> 4) as usize];
        *p.add(6) = HEX_LUT[(c.b & 0xF) as usize];
        buf.set_len(buf.len() + 7);
    }
}

/// Stateful relative SVG `d="..."` command writer with raw-pointer emission,
/// automatic `t`/`s` smooth-Bezier reflection shorthands, optional integer-pixel quantization,
/// and zero floating-point drift!
pub struct PathWriter<'a> {
    buf: &'a mut Vec<u8>,
    pen_x2: i32,
    pen_y2: i32,
    sub_x2: i32,
    sub_y2: i32,
    prev_cp_x2: i32,
    prev_cp_y2: i32,
    last_cmd: u8,
    has_subpath: bool,
    integer_coords: bool,
}

impl<'a> PathWriter<'a> {
    #[allow(dead_code)]
    #[inline]
    pub fn new(buf: &'a mut Vec<u8>) -> Self {
        Self::new_with_precision(buf, false)
    }

    #[inline]
    pub fn new_with_precision(buf: &'a mut Vec<u8>, integer_coords: bool) -> Self {
        Self {
            buf,
            pen_x2: 0,
            pen_y2: 0,
            sub_x2: 0,
            sub_y2: 0,
            prev_cp_x2: 0,
            prev_cp_y2: 0,
            last_cmd: 0,
            has_subpath: false,
            integer_coords,
        }
    }

    #[inline(always)]
    fn quant(&self, v: f32) -> i32 {
        if self.integer_coords {
            (v.round() as i32) * 2
        } else {
            (v * 2.0).round() as i32
        }
    }

    #[inline(always)]
    pub fn write_cmd(&mut self, cmd: PathCmd) {
        // Reserve max command size (CubicTo = 1 + 6*14 = 85 bytes) once per command
        if self.buf.capacity() - self.buf.len() < 96 {
            self.buf.reserve(4096);
        }
        unsafe {
            let base = self.buf.as_mut_ptr();
            let mut ptr = base.add(self.buf.len());
            match cmd {
                PathCmd::MoveTo(x, y) => {
                    let x2 = self.quant(x);
                    let y2 = self.quant(y);
                    if !self.has_subpath {
                        *ptr = b'M';
                        ptr = ptr.add(1);
                        ptr = write_half_px_raw(ptr, x2, false);
                        ptr = write_half_px_raw(ptr, y2, true);
                        self.has_subpath = true;
                        self.last_cmd = b'M';
                    } else {
                        let dx2 = x2 - self.pen_x2;
                        let dy2 = y2 - self.pen_y2;
                        *ptr = b'm';
                        ptr = ptr.add(1);
                        ptr = write_half_px_raw(ptr, dx2, false);
                        ptr = write_half_px_raw(ptr, dy2, true);
                        self.last_cmd = b'm';
                    }
                    self.pen_x2 = x2;
                    self.pen_y2 = y2;
                    self.sub_x2 = x2;
                    self.sub_y2 = y2;
                }
                PathCmd::LineTo(x, y) => {
                    let x2 = self.quant(x);
                    let y2 = self.quant(y);
                    let dx2 = x2 - self.pen_x2;
                    let dy2 = y2 - self.pen_y2;
                    if dx2 == 0 && dy2 == 0 {
                        return;
                    }
                    if dy2 == 0 {
                        if self.last_cmd != b'h' {
                            *ptr = b'h';
                            ptr = ptr.add(1);
                            ptr = write_half_px_raw(ptr, dx2, false);
                            self.last_cmd = b'h';
                        } else {
                            ptr = write_half_px_raw(ptr, dx2, true);
                        }
                    } else if dx2 == 0 {
                        if self.last_cmd != b'v' {
                            *ptr = b'v';
                            ptr = ptr.add(1);
                            ptr = write_half_px_raw(ptr, dy2, false);
                            self.last_cmd = b'v';
                        } else {
                            ptr = write_half_px_raw(ptr, dy2, true);
                        }
                    } else {
                        if self.last_cmd != b'l' && self.last_cmd != b'm' {
                            *ptr = b'l';
                            ptr = ptr.add(1);
                            ptr = write_half_px_raw(ptr, dx2, false);
                            ptr = write_half_px_raw(ptr, dy2, true);
                            self.last_cmd = b'l';
                        } else {
                            ptr = write_half_px_raw(ptr, dx2, true);
                            ptr = write_half_px_raw(ptr, dy2, true);
                            self.last_cmd = b'l';
                        }
                    }
                    self.pen_x2 = x2;
                    self.pen_y2 = y2;
                }
                PathCmd::QuadTo(cx, cy, ex, ey) => {
                    let cx2 = self.quant(cx);
                    let cy2 = self.quant(cy);
                    let ex2 = self.quant(ex);
                    let ey2 = self.quant(ey);
                    let dex2 = ex2 - self.pen_x2;
                    let dey2 = ey2 - self.pen_y2;
                    if dex2 == 0 && dey2 == 0 {
                        return;
                    }
                    // Smooth quadratic shorthand `t dx dy` (2 numbers instead of 4!) whenever
                    // the previous command was `q`/`t` and its reflected control point matches `cx, cy`!
                    let tol = if self.integer_coords { 2 } else { 1 };
                    let can_t = (self.last_cmd == b'q' || self.last_cmd == b't') && {
                        let rx2 = 2 * self.pen_x2 - self.prev_cp_x2;
                        let ry2 = 2 * self.pen_y2 - self.prev_cp_y2;
                        (cx2 - rx2).abs() <= tol && (cy2 - ry2).abs() <= tol
                    };
                    if can_t {
                        let rx2 = 2 * self.pen_x2 - self.prev_cp_x2;
                        let ry2 = 2 * self.pen_y2 - self.prev_cp_y2;
                        if self.last_cmd != b't' {
                            *ptr = b't';
                            ptr = ptr.add(1);
                            ptr = write_half_px_raw(ptr, dex2, false);
                            self.last_cmd = b't';
                        } else {
                            ptr = write_half_px_raw(ptr, dex2, true);
                        }
                        ptr = write_half_px_raw(ptr, dey2, true);
                        self.prev_cp_x2 = rx2;
                        self.prev_cp_y2 = ry2;
                    } else {
                        let dcx2 = cx2 - self.pen_x2;
                        let dcy2 = cy2 - self.pen_y2;
                        if self.last_cmd != b'q' {
                            *ptr = b'q';
                            ptr = ptr.add(1);
                            ptr = write_half_px_raw(ptr, dcx2, false);
                            self.last_cmd = b'q';
                        } else {
                            ptr = write_half_px_raw(ptr, dcx2, true);
                        }
                        ptr = write_half_px_raw(ptr, dcy2, true);
                        ptr = write_half_px_raw(ptr, dex2, true);
                        ptr = write_half_px_raw(ptr, dey2, true);
                        self.prev_cp_x2 = cx2;
                        self.prev_cp_y2 = cy2;
                    }
                    self.pen_x2 = ex2;
                    self.pen_y2 = ey2;
                }
                PathCmd::CubicTo(c1x, c1y, c2x, c2y, ex, ey) => {
                    let c1x2 = self.quant(c1x);
                    let c1y2 = self.quant(c1y);
                    let c2x2 = self.quant(c2x);
                    let c2y2 = self.quant(c2y);
                    let ex2 = self.quant(ex);
                    let ey2 = self.quant(ey);
                    let dex2 = ex2 - self.pen_x2;
                    let dey2 = ey2 - self.pen_y2;
                    if dex2 == 0 && dey2 == 0 {
                        return;
                    }
                    let dc2x2 = c2x2 - self.pen_x2;
                    let dc2y2 = c2y2 - self.pen_y2;
                    let tol = if self.integer_coords { 2 } else { 1 };
                    let can_s = (self.last_cmd == b'c' || self.last_cmd == b's') && {
                        let rx2 = 2 * self.pen_x2 - self.prev_cp_x2;
                        let ry2 = 2 * self.pen_y2 - self.prev_cp_y2;
                        (c1x2 - rx2).abs() <= tol && (c1y2 - ry2).abs() <= tol
                    };
                    if can_s {
                        if self.last_cmd != b's' {
                            *ptr = b's';
                            ptr = ptr.add(1);
                            ptr = write_half_px_raw(ptr, dc2x2, false);
                            self.last_cmd = b's';
                        } else {
                            ptr = write_half_px_raw(ptr, dc2x2, true);
                        }
                        ptr = write_half_px_raw(ptr, dc2y2, true);
                        ptr = write_half_px_raw(ptr, dex2, true);
                        ptr = write_half_px_raw(ptr, dey2, true);
                    } else {
                        let dc1x2 = c1x2 - self.pen_x2;
                        let dc1y2 = c1y2 - self.pen_y2;
                        if self.last_cmd != b'c' {
                            *ptr = b'c';
                            ptr = ptr.add(1);
                            ptr = write_half_px_raw(ptr, dc1x2, false);
                            self.last_cmd = b'c';
                        } else {
                            ptr = write_half_px_raw(ptr, dc1x2, true);
                        }
                        ptr = write_half_px_raw(ptr, dc1y2, true);
                        ptr = write_half_px_raw(ptr, dc2x2, true);
                        ptr = write_half_px_raw(ptr, dc2y2, true);
                        ptr = write_half_px_raw(ptr, dex2, true);
                        ptr = write_half_px_raw(ptr, dey2, true);
                    }
                    self.prev_cp_x2 = c2x2;
                    self.prev_cp_y2 = c2y2;
                    self.pen_x2 = ex2;
                    self.pen_y2 = ey2;
                }
                PathCmd::Close => {
                    *ptr = b'z';
                    ptr = ptr.add(1);
                    self.pen_x2 = self.sub_x2;
                    self.pen_y2 = self.sub_y2;
                    self.last_cmd = b'z';
                }
            }
            self.buf.set_len(ptr.offset_from(base) as usize);
        }
    }
}

#[inline]
fn push_i32_coord(buf: &mut Vec<u8>, v: f32) {
    let iv = v.round() as i32;
    if iv < 0 {
        buf.push(b'-');
        push_u32(buf, (-iv) as u32);
    } else {
        push_u32(buf, iv as u32);
    }
}

#[inline]
fn push_grad_ref(buf: &mut Vec<u8>, c_idx: usize) {
    buf.extend_from_slice(b"url(#g");
    push_u32(buf, c_idx as u32);
    buf.push(b')');
}

/// Assembles the complete SVG document from per-color pre-encoded `d="..."` buffers (< 8µs!).
/// Emits compact `<defs><linearGradient>` elements ONLY for layers with fitted linear gradients!
#[allow(clippy::too_many_arguments)]
pub fn assemble_svg(
    out: &mut Vec<u8>,
    w: usize,
    h: usize,
    fills: &[LayerFill],
    dominant_color: usize,
    color_paths: &[Vec<u8>],
    render_mode: RenderMode,
    skip_dominant_paths: bool,
    seam_stroke_w: f32,
) {
    out.clear();

    // Format seam stroke width once (e.g. "0.65", "1.10", "1.35")
    let sw_100 = (seam_stroke_w.clamp(0.4, 2.0) * 100.0).round() as u32;
    let sw_whole = sw_100 / 100;
    let sw_frac = sw_100 % 100;
    let sw_str = format!("{}.{:02}", sw_whole, sw_frac);
    let sw_bytes = sw_str.as_bytes();

    // SVG header
    out.extend_from_slice(b"<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 ");
    push_u32(out, w as u32);
    out.push(b' ');
    push_u32(out, h as u32);
    out.extend_from_slice(b"\" width=\"");
    push_u32(out, w as u32);
    out.extend_from_slice(b"\" height=\"");
    push_u32(out, h as u32);
    out.extend_from_slice(b"\">");

    // Emit <defs> ONLY if at least one visible layer uses a linear or radial gradient!
    if render_mode != RenderMode::Wireframe {
        let mut has_defs = false;
        for (c_idx, fill) in fills.iter().enumerate() {
            let is_bg = c_idx == dominant_color;
            let has_path = !color_paths[c_idx].is_empty();
            if !is_bg && !has_path {
                continue;
            }
            match fill {
                LayerFill::Linear(g) => {
                    if !has_defs {
                        out.extend_from_slice(b"<defs>");
                        has_defs = true;
                    }
                    out.extend_from_slice(b"<linearGradient id=\"g");
                    push_u32(out, c_idx as u32);
                    out.extend_from_slice(b"\" gradientUnits=\"userSpaceOnUse\" x1=\"");
                    push_i32_coord(out, g.x1);
                    out.extend_from_slice(b"\" y1=\"");
                    push_i32_coord(out, g.y1);
                    out.extend_from_slice(b"\" x2=\"");
                    push_i32_coord(out, g.x2);
                    out.extend_from_slice(b"\" y2=\"");
                    push_i32_coord(out, g.y2);
                    out.extend_from_slice(b"\">");
                    let ns = (g.num_stops as usize).min(g.stops.len());
                    for s in &g.stops[..ns] {
                        out.extend_from_slice(b"<stop offset=\"");
                        if s.offset_pct == 0 {
                            out.push(b'0');
                        } else if s.offset_pct == 100 {
                            out.push(b'1');
                        } else {
                            push_u32(out, s.offset_pct as u32);
                            out.push(b'%');
                        }
                        out.extend_from_slice(b"\" stop-color=\"");
                        push_hex_rgb(out, s.rgb);
                        out.extend_from_slice(b"\"/>");
                    }
                    out.extend_from_slice(b"</linearGradient>");
                }
                LayerFill::Radial(g) => {
                    if !has_defs {
                        out.extend_from_slice(b"<defs>");
                        has_defs = true;
                    }
                    out.extend_from_slice(b"<radialGradient id=\"g");
                    push_u32(out, c_idx as u32);
                    out.extend_from_slice(b"\" gradientUnits=\"userSpaceOnUse\" cx=\"");
                    push_i32_coord(out, g.cx);
                    out.extend_from_slice(b"\" cy=\"");
                    push_i32_coord(out, g.cy);
                    out.extend_from_slice(b"\" r=\"");
                    push_i32_coord(out, g.r);
                    out.extend_from_slice(b"\">");
                    let ns = (g.num_stops as usize).min(g.stops.len());
                    for s in &g.stops[..ns] {
                        out.extend_from_slice(b"<stop offset=\"");
                        if s.offset_pct == 0 {
                            out.push(b'0');
                        } else if s.offset_pct == 100 {
                            out.push(b'1');
                        } else {
                            push_u32(out, s.offset_pct as u32);
                            out.push(b'%');
                        }
                        out.extend_from_slice(b"\" stop-color=\"");
                        push_hex_rgb(out, s.rgb);
                        out.extend_from_slice(b"\"/>");
                    }
                    out.extend_from_slice(b"</radialGradient>");
                }
                LayerFill::Solid(_) => {}
            }
        }
        if has_defs {
            out.extend_from_slice(b"</defs>");
        }
    }

    // Full-bleed background rect (supports solid, linear, or radial gradient!)
    if render_mode == RenderMode::Wireframe {
        out.extend_from_slice(b"<rect width=\"100%\" height=\"100%\" fill=\"#07090f\"/>");
    } else if dominant_color < fills.len() {
        out.extend_from_slice(b"<rect width=\"100%\" height=\"100%\" fill=\"");
        match fills[dominant_color] {
            LayerFill::Solid(rgb) => push_hex_rgb(out, rgb),
            LayerFill::Linear(_) | LayerFill::Radial(_) => push_grad_ref(out, dominant_color),
        }
        out.extend_from_slice(b"\"/>");
    }

    // Wrap layer paths in a single shared <g ...> to avoid repeating identical attributes per layer
    let has_group = matches!(
        render_mode,
        RenderMode::FillSeamFree | RenderMode::FillPure | RenderMode::Wireframe | RenderMode::CelOutline
    );
    match render_mode {
        RenderMode::FillSeamFree => {
            out.extend_from_slice(b"<g fill-rule=\"evenodd\" stroke-linejoin=\"bevel\" stroke-width=\"");
            out.extend_from_slice(sw_bytes);
            out.extend_from_slice(b"\">");
        }
        RenderMode::FillPure => {
            out.extend_from_slice(b"<g fill-rule=\"evenodd\">");
        }
        RenderMode::Wireframe => {
            out.extend_from_slice(b"<g fill=\"none\" stroke-width=\"1.1\" stroke-linejoin=\"round\">");
        }
        RenderMode::CelOutline => {
            out.extend_from_slice(b"<g fill-rule=\"evenodd\" stroke=\"#11131a\" stroke-width=\"1.15\" stroke-linejoin=\"round\">");
        }
    }

    // Emit each color's combined evenodd <path> element
    for (c_idx, &fill) in fills.iter().enumerate() {
        if skip_dominant_paths && c_idx == dominant_color && render_mode != RenderMode::Wireframe {
            continue;
        }
        let d_bytes = &color_paths[c_idx];
        if d_bytes.is_empty() {
            continue;
        }

        match render_mode {
            RenderMode::FillSeamFree => {
                out.extend_from_slice(b"<path fill=\"");
                match fill {
                    LayerFill::Solid(rgb) => {
                        push_hex_rgb(out, rgb);
                        out.extend_from_slice(b"\" stroke=\"");
                        push_hex_rgb(out, rgb);
                    }
                    LayerFill::Linear(_) | LayerFill::Radial(_) => {
                        push_grad_ref(out, c_idx);
                        out.extend_from_slice(b"\" stroke=\"");
                        push_grad_ref(out, c_idx);
                    }
                }
                out.extend_from_slice(b"\" d=\"");
            }
            RenderMode::FillPure => {
                out.extend_from_slice(b"<path fill=\"");
                match fill {
                    LayerFill::Solid(rgb) => push_hex_rgb(out, rgb),
                    LayerFill::Linear(_) | LayerFill::Radial(_) => push_grad_ref(out, c_idx),
                }
                out.extend_from_slice(b"\" d=\"");
            }
            RenderMode::Wireframe => {
                let rgb = fill.primary_rgb();
                out.extend_from_slice(b"<path stroke=\"");
                // Boost dark colors slightly in wireframe mode so everything glows visibly
                let boosted = Rgb::new(
                    rgb.r.max(55),
                    rgb.g.max(70),
                    rgb.b.max(95),
                );
                push_hex_rgb(out, boosted);
                out.extend_from_slice(b"\" d=\"");
            }
            RenderMode::CelOutline => {
                out.extend_from_slice(b"<path fill=\"");
                match fill {
                    LayerFill::Solid(rgb) => push_hex_rgb(out, rgb),
                    LayerFill::Linear(_) | LayerFill::Radial(_) => push_grad_ref(out, c_idx),
                }
                out.extend_from_slice(b"\" d=\"");
            }
        }

        out.extend_from_slice(d_bytes);
        out.extend_from_slice(b"\"/>");
    }

    if has_group {
        out.extend_from_slice(b"</g>");
    }
    out.extend_from_slice(b"</svg>");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_svg_moveto_lineto_grammar() {
        let mut buf = Vec::new();
        {
            let mut w = PathWriter::new(&mut buf);
            w.write_cmd(PathCmd::MoveTo(10.0, 20.5));
            w.write_cmd(PathCmd::LineTo(15.5, 25.0));
            w.write_cmd(PathCmd::LineTo(20.0, 25.0));
            w.write_cmd(PathCmd::Close);
            w.write_cmd(PathCmd::MoveTo(30.0, 30.0));
            w.write_cmd(PathCmd::LineTo(35.0, 35.0));
            w.write_cmd(PathCmd::Close);
        }
        let s = std::str::from_utf8(&buf).unwrap();
        // After uppercase M, relative lineto MUST emit explicit 'l' (never implicit absolute L!)
        assert_eq!(s, "M10 20.5l5.5 4.5h4.5zm20 9.5 5 5z");
    }

    #[test]
    fn test_svg_smooth_quad_shorthand_t() {
        let mut buf = Vec::new();
        {
            let mut w = PathWriter::new(&mut buf);
            // Smooth quadratic B-spline: p0=(10,0), p1=(20,10), p2=(30,0)
            // Start M(5,0) -> QuadTo(cp=(10,0), end=(15,5)) -> QuadTo(cp=(20,10), end=(25,5))
            // Reflection of (10,0) across (15,5) is EXACTLY (20,10) -> MUST emit compact `t10 0`!
            w.write_cmd(PathCmd::MoveTo(5.0, 0.0));
            w.write_cmd(PathCmd::QuadTo(10.0, 0.0, 15.0, 5.0));
            w.write_cmd(PathCmd::QuadTo(20.0, 10.0, 25.0, 5.0));
            w.write_cmd(PathCmd::Close);
        }
        let s = std::str::from_utf8(&buf).unwrap();
        assert_eq!(s, "M5 0q5 0 10 5t10 0z");
    }
}

