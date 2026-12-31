use base64::{engine::general_purpose::STANDARD, Engine};
use image::{imageops, ImageFormat, ImageReader, Limits, Rgb, RgbImage};
use std::io::Cursor;

fn decode(data: &[u8]) -> Option<RgbImage> {
    let encoded = data
        .strip_prefix(b"data:image/jpeg;base64,")
        .or_else(|| data.strip_prefix(b"data:image/png;base64,"))
        .unwrap_or(data);
    if encoded.len() > 1_048_576 {
        return None;
    }
    let bytes = STANDARD.decode(encoded).ok()?;
    let mut reader = ImageReader::new(Cursor::new(&bytes))
        .with_guessed_format()
        .ok()?;
    if !matches!(reader.format(), Some(ImageFormat::Png | ImageFormat::Jpeg)) {
        return None;
    }
    let mut limits = Limits::default();
    limits.max_image_width = Some(4096);
    limits.max_image_height = Some(4096);
    limits.max_alloc = Some(96 * 1024 * 1024);
    reader.limits(limits);
    let rgb = reader.decode().ok()?.to_rgb8();
    let (w, h) = rgb.dimensions();
    let scale = 448.0 / f64::from(w.max(h));
    let resized = imageops::resize(
        &rgb,
        (w as f64 * scale).round().max(1.) as u32,
        (h as f64 * scale).round().max(1.) as u32,
        imageops::FilterType::CatmullRom,
    );
    let mut canvas = RgbImage::from_pixel(448, 448, Rgb([128; 3]));
    imageops::replace(
        &mut canvas,
        &resized,
        ((448 - resized.width()) / 2).into(),
        ((448 - resized.height()) / 2).into(),
    );
    Some(canvas)
}

/// # Safety
/// Caller provides n input bytes and 448*448*3 writable output bytes.
#[no_mangle]
pub unsafe extern "C" fn juan_rgb(input: *const u8, n: usize, out: *mut u8) -> i32 {
    std::panic::catch_unwind(|| {
        let Some(rgb) = decode(std::slice::from_raw_parts(input, n)) else {
            return -1;
        };
        std::ptr::copy_nonoverlapping(rgb.as_ptr(), out, 448 * 448 * 3);
        0
    })
    .unwrap_or(-1)
}
