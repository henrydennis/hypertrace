//! Safe Rust wrapper around native macOS AVFoundation webcam capture + procedural test scene generator.

use std::ffi::c_void;
#[cfg(target_os = "macos")]
use std::ffi::{c_char, CStr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::simd::PixelFormat;

#[cfg(target_os = "macos")]
extern "C" {
    fn ht_camera_device_count() -> i32;
    fn ht_camera_device_name(index: i32, buf: *mut c_char, buf_len: i32) -> i32;
    fn ht_camera_auth_status() -> i32;
    fn ht_camera_request_access(timeout_sec: f64) -> i32;
    fn ht_camera_start(
        device_index: i32,
        preset_mode: i32,
        callback: extern "C" fn(*mut c_void, *const u8, u32, u32, u32),
        user_data: *mut c_void,
        err_buf: *mut c_char,
        err_buf_len: i32,
    ) -> *mut c_void;
    fn ht_camera_stop(handle: *mut c_void);
}

#[derive(Clone)]
pub struct CameraFrame {
    pub data: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub format: PixelFormat,
    pub seq: u64,
}

pub struct FrameSlot {
    inner: Mutex<CameraFrame>,
    notify: Condvar,
    seq: AtomicU64,
    active: AtomicBool,
}

impl FrameSlot {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(CameraFrame {
                data: Vec::new(),
                width: 0,
                height: 0,
                stride: 0,
                format: PixelFormat::Bgra,
                seq: 0,
            }),
            notify: Condvar::new(),
            seq: AtomicU64::new(0),
            active: AtomicBool::new(true),
        })
    }

    pub fn push_raw(&self, src: &[u8], w: usize, h: usize, stride: usize, fmt: PixelFormat) {
        let needed = stride * h;
        if src.len() < needed || w == 0 || h == 0 {
            return;
        }
        if let Ok(mut guard) = self.inner.try_lock() {
            if guard.data.len() != needed {
                guard.data.resize(needed, 0);
            }
            guard.data.copy_from_slice(&src[..needed]);
            guard.width = w;
            guard.height = h;
            guard.stride = stride;
            guard.format = fmt;
            let next_seq = self.seq.fetch_add(1, Ordering::AcqRel) + 1;
            guard.seq = next_seq;
            drop(guard);
            self.notify.notify_all();
        }
    }

    #[allow(dead_code)]
    pub fn current_seq(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    /// Copies the latest frame into `dst_buf` if `seq > last_seq`. Returns `Some((w, h, stride, fmt, seq))`.
    pub fn wait_latest(
        &self,
        last_seq: u64,
        timeout: std::time::Duration,
        dst_buf: &mut Vec<u8>,
    ) -> Option<(usize, usize, usize, PixelFormat, u64)> {
        let mut guard = self.inner.lock().unwrap();
        if guard.seq <= last_seq && self.active.load(Ordering::Acquire) {
            let (g, _) = self.notify.wait_timeout(guard, timeout).unwrap();
            guard = g;
        }
        if guard.seq <= last_seq || guard.width == 0 || guard.height == 0 {
            return None;
        }
        if dst_buf.len() != guard.data.len() {
            dst_buf.resize(guard.data.len(), 0);
        }
        dst_buf.copy_from_slice(&guard.data);
        Some((guard.width, guard.height, guard.stride, guard.format, guard.seq))
    }
}

pub fn list_camera_devices() -> Vec<String> {
    #[cfg(target_os = "macos")]
    unsafe {
        let count = ht_camera_device_count();
        let mut out = Vec::new();
        let mut buf = [0i8; 256];
        for i in 0..count {
            let n = ht_camera_device_name(i, buf.as_mut_ptr(), buf.len() as i32);
            if n > 0 {
                let s = CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned();
                out.push(s);
            }
        }
        out
    }
    #[cfg(not(target_os = "macos"))]
    {
        Vec::new()
    }
}

pub fn camera_auth_status() -> i32 {
    #[cfg(target_os = "macos")]
    unsafe {
        ht_camera_auth_status()
    }
    #[cfg(not(target_os = "macos"))]
    {
        2
    }
}

#[allow(dead_code)]
pub fn request_camera_access(timeout_sec: f64) -> bool {
    #[cfg(target_os = "macos")]
    unsafe {
        ht_camera_request_access(timeout_sec) != 0
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

#[cfg(target_os = "macos")]
extern "C" fn avf_frame_callback(
    user_data: *mut c_void,
    bgra_data: *const u8,
    width: u32,
    height: u32,
    stride: u32,
) {
    if user_data.is_null() || bgra_data.is_null() {
        return;
    }
    let slot = unsafe { &*(user_data as *const FrameSlot) };
    let w = width as usize;
    let h = height as usize;
    let st = stride as usize;
    let slice = unsafe { std::slice::from_raw_parts(bgra_data, st * h) };
    slot.push_raw(slice, w, h, st, PixelFormat::Bgra);
}

#[allow(dead_code)]
pub struct NativeCamera {
    handle: *mut c_void,
    slot_raw: *const FrameSlot,
}

unsafe impl Send for NativeCamera {}

impl NativeCamera {
    /// Starts native AVFoundation capture into `slot`.
    /// `preset`: 0 = 640x480, 1 = 1280x720, 2 = 1920x1080.
    pub fn start(device_index: i32, preset: i32, slot: Arc<FrameSlot>) -> Result<Self, String> {
        #[cfg(target_os = "macos")]
        unsafe {
            let status = ht_camera_auth_status();
            if status == 0 {
                // Not determined yet: request with brief timeout so UI never hangs forever
                let _ = ht_camera_request_access(4.0);
            }
            let slot_raw = Arc::into_raw(slot);
            let mut err_buf = [0i8; 512];
            let handle = ht_camera_start(
                device_index,
                preset,
                avf_frame_callback,
                slot_raw as *mut c_void,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            );
            if handle.is_null() {
                drop(Arc::from_raw(slot_raw));
                let msg = CStr::from_ptr(err_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                return Err(if msg.is_empty() {
                    "Failed to start AVFoundation camera".to_string()
                } else {
                    msg
                });
            }
            Ok(Self { handle, slot_raw })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (device_index, preset, slot);
            Err("Native AVFoundation capture is only supported on macOS; use Browser Webcam or Demo mode.".into())
        }
    }
}

impl Drop for NativeCamera {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        unsafe {
            if !self.handle.is_null() {
                ht_camera_stop(self.handle);
                self.handle = std::ptr::null_mut();
            }
            if !self.slot_raw.is_null() {
                drop(Arc::from_raw(self.slot_raw));
                self.slot_raw = std::ptr::null();
            }
        }
    }
}

/// Generates a rich, vivid procedural scene (organic metaballs + sharp vector shapes + portrait-like gradients)
/// at any resolution for benchmarking and instant camera-free demo!
pub fn render_demo_frame(buf: &mut [u8], w: usize, h: usize, t: f32) {
    debug_assert!(buf.len() >= w * h * 4);
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    // Animated blob centers
    let bx1 = 0.30 + 0.14 * (t * 0.9).sin();
    let by1 = 0.42 + 0.14 * (t * 0.7).cos();
    let bx2 = 0.68 + 0.12 * (t * 1.1 + 1.4).cos();
    let by2 = 0.56 + 0.15 * (t * 0.8 + 0.5).sin();
    let bx3 = 0.50 + 0.18 * (t * 0.6 + 2.3).sin();
    let by3 = 0.30 + 0.10 * (t * 1.3).cos();

    let cos_a = (t * 0.55).cos();
    let sin_a = (t * 0.55).sin();

    for y in 0..h {
        let ny = y as f32 * inv_h;
        let row = y * w * 4;
        for x in 0..w {
            let nx = x as f32 * inv_w;

            // Rich studio gradient backdrop
            let mut r = 24.0 + 38.0 * nx + 26.0 * (1.0 - ny);
            let mut g = 30.0 + 28.0 * ny + 22.0 * (nx * 3.14).sin();
            let mut b = 62.0 + 70.0 * (1.0 - ny) + 30.0 * nx;

            // Concentric sunset rings behind subject
            let dx0 = (nx - 0.5) * 1.6;
            let dy0 = ny - 0.5;
            let dist0 = (dx0 * dx0 + dy0 * dy0).sqrt();
            if dist0 < 0.52 {
                let band = (dist0 * 14.0 - t * 1.2).sin() * 0.5 + 0.5;
                r += 42.0 * band;
                g += 18.0 * (1.0 - band);
                b += 35.0;
            }

            // Rotating sharp geometric diamond (tests corner preservation!)
            let rx = (nx - 0.22) * cos_a - (ny - 0.72) * sin_a;
            let ry = (nx - 0.22) * sin_a + (ny - 0.72) * cos_a;
            if rx.abs() + ry.abs() < 0.13 {
                r = 252.0;
                g = 212.0;
                b = 48.0;
            }

            // Organic smooth metaball field (tests smooth Bezier curves!)
            let d1 = ((nx - bx1) * 1.55).powi(2) + (ny - by1).powi(2) + 0.004;
            let d2 = ((nx - bx2) * 1.55).powi(2) + (ny - by2).powi(2) + 0.004;
            let d3 = ((nx - bx3) * 1.55).powi(2) + (ny - by3).powi(2) + 0.004;
            let field = 0.022 / d1 + 0.024 / d2 + 0.018 / d3;

            if field > 1.05 {
                let shade = ((field - 1.05) * 0.45).clamp(0.0, 1.0);
                // Vivid coral-to-cyan-to-gold organic gradient
                r = 235.0 * (1.0 - shade * 0.35) + 20.0 * (nx * 4.0 + t).sin();
                g = 72.0 + 145.0 * shade;
                b = 115.0 + 120.0 * (1.0 - shade);

                // Inner specular highlight ring (creates crisp nested holes!)
                if field > 2.35 && field < 3.4 {
                    r = 250.0;
                    g = 246.0;
                    b = 225.0;
                } else if field >= 3.4 {
                    r = 22.0;
                    g = 210.0;
                    b = 230.0;
                }
            }

            let off = row + x * 4;
            buf[off] = r.clamp(0.0, 255.0) as u8;
            buf[off + 1] = g.clamp(0.0, 255.0) as u8;
            buf[off + 2] = b.clamp(0.0, 255.0) as u8;
            buf[off + 3] = 255;
        }
    }
}
