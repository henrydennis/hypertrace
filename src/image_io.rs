//! Native hardware-accelerated image loader (macOS ImageIO: PNG, JPEG, WebP, HEIC, TIFF, GIF)
//! plus portable PPM (P6) fallback.

#[cfg(target_os = "macos")]
use std::ffi::CString;
use std::path::Path;

#[cfg(target_os = "macos")]
extern "C" {
    fn ht_image_load_rgba(
        path: *const std::ffi::c_char,
        out_rgba: *mut *mut u8,
        out_width: *mut u32,
        out_height: *mut u32,
    ) -> i32;
    fn ht_image_free(ptr: *mut u8);
}

pub struct LoadedImage {
    pub rgba: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

pub fn load_image_rgba(path: &Path) -> Result<LoadedImage, String> {
    #[cfg(target_os = "macos")]
    {
        let path_str = path.to_str().ok_or("Invalid UTF-8 path")?;
        let c_path = CString::new(path_str).map_err(|_| "Path contains NUL byte")?;
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut w: u32 = 0;
        let mut h: u32 = 0;
        let rc = unsafe { ht_image_load_rgba(c_path.as_ptr(), &mut ptr, &mut w, &mut h) };
        if rc == 0 && !ptr.is_null() && w > 0 && h > 0 {
            let len = (w as usize) * (h as usize) * 4;
            let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
            let rgba = slice.to_vec();
            unsafe { ht_image_free(ptr) };
            return Ok(LoadedImage {
                rgba,
                width: w as usize,
                height: h as usize,
            });
        }
    }

    // Fallback: binary PPM (P6)
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
    parse_ppm(&bytes).ok_or_else(|| format!("Unsupported image format: {}", path.display()))
}

fn parse_ppm(bytes: &[u8]) -> Option<LoadedImage> {
    if !bytes.starts_with(b"P6") {
        return None;
    }
    let mut i = 2;
    let mut nums = [0usize; 3];
    let mut found = 0;
    while i < bytes.len() && found < 3 {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if start == i {
            return None;
        }
        nums[found] = std::str::from_utf8(&bytes[start..i]).ok()?.parse().ok()?;
        found += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    i += 1; // single whitespace byte after maxval
    let (w, h, _maxv) = (nums[0], nums[1], nums[2]);
    let rgb = &bytes[i..];
    if rgb.len() < w * h * 3 {
        return None;
    }
    let mut rgba = Vec::with_capacity(w * h * 4);
    for px in rgb[..w * h * 3].chunks_exact(3) {
        rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    Some(LoadedImage {
        rgba,
        width: w,
        height: h,
    })
}
