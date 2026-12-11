mod jpeg;
use crate::chat::{ChatMessage, ContentPart, MessageContent};
use std::sync::{Arc, LazyLock};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const MAX_PIXELS: usize = 16 * 1024 * 1024;
const MAX_TOKENS: usize = 4096;
const MAX_IMAGES: usize = 8;

// Decode at most one source raster at a time. A patch permit covers one merged
// token (4 * 588 floats) and travels with its storage through engine admission.
static DECODE: Semaphore = Semaphore::const_new(1);
static PATCHES: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(2 * MAX_TOKENS)));

pub(crate) async fn prepare_request(
    mut messages: Vec<ChatMessage>,
) -> Result<Result<(Vec<ChatMessage>, Vec<Image>), String>, tokio::task::JoinError> {
    let mut patches = PATCHES
        .clone()
        .acquire_many_owned(MAX_TOKENS as u32)
        .await
        .unwrap();
    let decode = DECODE.acquire().await.unwrap();
    tokio::task::spawn_blocking(move || {
        let _decode = decode;
        let mut images = prepare(&mut messages)?;
        for im in &mut images {
            im.memory = Some(patches.split(im.tokens()).expect("validated patch budget"));
        }
        Ok((messages, images))
    })
    .await
}

#[derive(Debug)]
pub struct Image {
    pub(crate) patches: Vec<f32>,
    pub(crate) gh: u32,
    pub(crate) gw: u32,
    memory: Option<OwnedSemaphorePermit>,
}

impl Image {
    pub(crate) fn tokens(&self) -> usize {
        (self.gh * self.gw / 4) as usize
    }
}

pub(crate) fn has_images(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|m| {
        matches!(&m.content, Some(MessageContent::Parts(parts))
        if parts.iter().any(|p| matches!(p, ContentPart::ImageUrl { .. })))
    })
}

pub(crate) fn matches_prompt(images: &[Image], ids: &[u32]) -> bool {
    let mut media = ids
        .iter()
        .enumerate()
        .filter(|(_, id)| (163602..=163605).contains(*id));
    for image in images {
        if !matches!(media.next(), Some((_, 163602))) {
            return false;
        }
        let Some((start, 163603)) = media.next() else {
            return false;
        };
        for i in 1..=image.tokens() {
            if media.next() != Some((start + i, &163605)) {
                return false;
            }
        }
        if media.next() != Some((start + image.tokens() + 1, &163604)) {
            return false;
        }
    }
    media.next().is_none()
}

pub(crate) fn prepare(messages: &mut [ChatMessage]) -> Result<Vec<Image>, String> {
    let mut budget = Budget {
        pixels: MAX_PIXELS,
        tokens: MAX_TOKENS,
    };
    let mut images = Vec::new();
    for message in messages {
        let Some(MessageContent::Parts(parts)) = &mut message.content else {
            continue;
        };
        for part in parts {
            let ContentPart::ImageUrl { image_url } = part else {
                continue;
            };
            if message.role != "user" {
                return Err("image_url requires a user message".into());
            }
            if images.len() == MAX_IMAGES {
                return Err(format!("at most {MAX_IMAGES} images per request"));
            }
            let url = image_url
                .get("url")
                .and_then(|u| u.as_str())
                .ok_or("image_url requires a url string")?;
            let (kind, payload) = url
                .split_once(',')
                .ok_or("image_url requires a base64 PNG or JPEG data URL")?;
            let decode = match kind {
                "data:image/png;base64" => decode_png,
                "data:image/jpeg;base64" => jpeg::decode,
                _ => return Err(
                    "image_url requires a base64 PNG or JPEG data URL; remote URLs are unsupported"
                        .into(),
                ),
            };
            let bytes = base64::decode(payload).map_err(|_| "invalid base64 image")?;
            let (image, width, height) = decode(&bytes, &mut budget)?;
            *part = ContentPart::PreparedImage {
                width,
                height,
                tokens: image.tokens(),
            };
            images.push(image);
        }
    }
    Ok(images)
}

struct Budget {
    pixels: usize,
    tokens: usize,
}

impl Budget {
    fn charge(&mut self, w: usize, h: usize) -> Result<(usize, usize, usize, usize), String> {
        let pixels = w
            .checked_mul(h)
            .filter(|&n| n > 0 && n <= self.pixels)
            .ok_or("image request exceeds 16777216 source pixels")?;
        let (nw, nh, gh, gw) = resize_plan(w, h);
        let tokens = gh * gw / 4;
        if tokens > self.tokens {
            return Err(format!("image request exceeds {MAX_TOKENS} media tokens"));
        }
        self.pixels -= pixels;
        self.tokens -= tokens;
        Ok((nw, nh, gh, gw))
    }
}

fn resize_plan(w: usize, h: usize) -> (usize, usize, usize, usize) {
    let scale = (65536.0 / (((w / 14).max(1) * (h / 14).max(1)) as f64))
        .sqrt()
        .min(7168.0 / w as f64)
        .min(7168.0 / h as f64)
        .min(1.0);
    let nw = ((w as f64 * scale) as usize).clamp(1, 7168);
    let nh = ((h as f64 * scale) as usize).clamp(1, 7168);
    (nw, nh, nh.div_ceil(28) * 2, nw.div_ceil(28) * 2)
}

fn decode_png(data: &[u8], budget: &mut Budget) -> Result<(Image, usize, usize), String> {
    if data.len() < 33 || &data[..8] != b"\x89PNG\r\n\x1a\n" || &data[12..16] != b"IHDR" {
        return Err("invalid PNG header".into());
    }
    let width = u32::from_be_bytes(data[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(data[20..24].try_into().unwrap());
    let (w, h) = (width as usize, height as usize);
    let (nw, nh, gh, gw) = budget.charge(w, h)?;
    let (depth, color) = (data[24], data[25]);
    let gray16 = color == 0 && depth == 16;
    let mut gray_key;
    let mut rgba = if gray16 {
        let mut bytes = vec![0; w * h * 2];
        gray_key = kimi_png::read(data, width, height, true, &mut bytes)?;
        let gray = bytes
            .chunks_exact(2)
            .map(|p| u16::from_be_bytes([p[0], p[1]]))
            .collect();
        resize_gray16(gray, w, h, nw, nh)
    } else {
        let mut rgba = vec![[0u8; 4]; w * h];
        gray_key = kimi_png::read(data, width, height, false, rgba.as_flattened_mut())?;
        resize(
            rgba,
            w,
            h,
            nw,
            nh,
            color == 3 || depth == 1,
            matches!(color, 4 | 6),
        )
    };
    if depth == 1 {
        gray_key = gray_key.map(|key| if key == 0 { 0 } else { 255 });
    }
    if let Some(key) = gray_key {
        for p in &mut rgba {
            p[3] = if p[0] == key { 0 } else { 255 };
        }
    }
    Ok((patchify(&rgba, nw, nh, gh, gw), w, h))
}

// Pillow's separable bicubic filter quantizes coefficients to signed 22-bit fixed point
// and rounds/clips the horizontal pass to bytes before filtering vertically.
fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((1.5 * x - 2.5) * x) * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5
    } else {
        0.0
    }
}

fn coefficients<T>(
    input: usize,
    output: usize,
    convert: impl Fn(f64) -> T,
) -> impl Iterator<Item = (usize, Vec<T>)> {
    let scale = input as f64 / output as f64;
    let support = 2.0 * scale;
    (0..output).map(move |i| {
        let center = (i as f64 + 0.5) * scale;
        let lo = (center - support + 0.5) as usize;
        let hi = ((center + support + 0.5) as usize).min(input);
        let weights: Vec<_> = (lo..hi)
            .map(|x| cubic((x as f64 - center + 0.5) * (1.0 / scale)))
            .collect();
        let sum: f64 = weights.iter().sum();
        (lo, weights.iter().map(|w| convert(w / sum)).collect())
    })
}

fn resize_gray16(mut data: Vec<u16>, w: usize, h: usize, nw: usize, nh: usize) -> Vec<[u8; 4]> {
    fn sample(src: &[u16], start: usize, stride: usize, weights: &[f64]) -> u16 {
        weights
            .iter()
            .enumerate()
            .map(|(i, v)| v * f64::from(src[start + i * stride]))
            .sum::<f64>()
            .round()
            .clamp(0.0, 65535.0) as u16
    }
    if w != nw {
        let mut next = vec![0; nw * h];
        for (x, (lo, weights)) in coefficients(w, nw, |x| x).enumerate() {
            for y in 0..h {
                next[y * nw + x] = sample(&data, y * w + lo, 1, &weights);
            }
        }
        data = next;
    }
    if h != nh {
        let mut next = vec![0; nw * nh];
        for (y, (lo, weights)) in coefficients(h, nh, |x| x).enumerate() {
            for x in 0..nw {
                next[y * nw + x] = sample(&data, lo * nw + x, nw, &weights);
            }
        }
        data = next;
    }
    data.into_iter()
        .map(|v| {
            let b = v.min(255) as u8;
            [b, b, b, 255]
        })
        .collect()
}

fn resample(src: &[[u8; 4]], start: usize, stride: usize, weights: &[i32]) -> [u8; 4] {
    let mut sums = [1i64 << 21; 4];
    for (i, &weight) in weights.iter().enumerate() {
        let pixel = src[start + i * stride];
        for c in 0..4 {
            sums[c] += pixel[c] as i64 * weight as i64;
        }
    }
    sums.map(|v| (v >> 22).clamp(0, 255) as u8)
}

fn resize(
    mut src: Vec<[u8; 4]>,
    w: usize,
    h: usize,
    nw: usize,
    nh: usize,
    nearest: bool,
    alpha: bool,
) -> Vec<[u8; 4]> {
    if (w, h) == (nw, nh) {
        return src;
    }
    if nearest {
        // Pillow's affine nearest-neighbour loop advances the source coordinate by addition.
        let indices = |n: usize, m: usize| {
            let scale = n as f64 / m as f64;
            let mut x = scale * 0.5;
            (0..m)
                .map(|_| {
                    let i = x as usize;
                    x += scale;
                    i
                })
                .collect::<Vec<_>>()
        };
        let xs = indices(w, nw);
        return indices(h, nh)
            .into_iter()
            .flat_map(|y| {
                xs.iter().map({
                    let row = &src[y * w..];
                    move |x| row[*x]
                })
            })
            .collect();
    }
    if alpha {
        for p in &mut src {
            let a = u32::from(p[3]);
            for c in &mut p[..3] {
                *c = ((u32::from(*c) * a + 127) / 255) as u8;
            }
        }
    }
    let fixed = |x: f64| (x * 4194304.0).round() as i32;
    if nw != w {
        let mut next = vec![[0; 4]; nw * h];
        for (x, (lo, weights)) in coefficients(w, nw, fixed).enumerate() {
            for y in 0..h {
                next[y * nw + x] = resample(&src, y * w + lo, 1, &weights);
            }
        }
        src = next;
    }
    if nh != h {
        let mut next = vec![[0; 4]; nw * nh];
        for (y, (lo, weights)) in coefficients(h, nh, fixed).enumerate() {
            for x in 0..nw {
                next[y * nw + x] = resample(&src, lo * nw + x, nw, &weights);
            }
        }
        src = next;
    }
    if alpha {
        for p in &mut src {
            let a = u32::from(p[3]);
            if a > 0 && a < 255 {
                for c in &mut p[..3] {
                    *c = (u32::from(*c) * 255 / a).min(255) as u8;
                }
            }
        }
    }
    src
}

fn patchify(src: &[[u8; 4]], w: usize, h: usize, gh: usize, gw: usize) -> Image {
    let mut patches = vec![-1.0; gh * gw * 588];
    for y in 0..h {
        for x in 0..w {
            let p = src[y * w + x];
            let a = f32::from(p[3]) / 255.0;
            let bg = if (x / 8 + y / 8) % 2 == 0 {
                255.0
            } else {
                180.0
            };
            let index = (y / 14 * gw + x / 14) * 588 + (y % 14) * 14 + x % 14;
            for c in 0..3 {
                let rgb = (a * f32::from(p[c]) + (1.0 - a) * bg) as u8;
                patches[index + c * 196] = (f32::from(rgb) / 255.0 - 0.5) * 2.0;
            }
        }
    }
    Image {
        memory: None,
        patches,
        gh: gh as u32,
        gw: gw as u32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{RenderOptions, render_kimi_k3};
    use serde_json::json;

    #[tokio::test]
    async fn admission_holds_patches_until_drop() {
        let messages = |url: String| {
            serde_json::from_value(json!([{"role":"user","content":[
                {"type":"image_url","image_url":{"url":url}}
            ]}]))
            .unwrap()
        };
        let data = include_bytes!("../tests/fixtures/vision/single-frame-apng.png");
        let held = DECODE.acquire().await.unwrap();
        let request = prepare_request(messages(format!(
            "data:image/png;base64,{}",
            base64::encode(data)
        )));
        tokio::pin!(request);
        assert!(futures_util::poll!(&mut request).is_pending());
        assert_eq!(PATCHES.available_permits(), MAX_TOKENS);
        drop(held);
        let (_, images) = request.await.unwrap().unwrap();
        assert_eq!(DECODE.available_permits(), 1);
        assert_eq!(PATCHES.available_permits(), 2 * MAX_TOKENS - 1);
        drop(images);
        assert!(
            prepare_request(messages("data:image/png;base64,?".into()))
                .await
                .unwrap()
                .is_err()
        );
        assert_eq!(PATCHES.available_permits(), 2 * MAX_TOKENS);
    }

    #[test]
    fn encoded_media_spans_match_each_grid() {
        let images = [Image {
            memory: None,
            patches: Vec::new(),
            gh: 2,
            gw: 4,
        }];
        let ids = [12, 163602, 15, 163603, 163605, 163605, 163604];
        assert!(matches_prompt(&images, &ids));
        let mut interrupted = ids.to_vec();
        interrupted.insert(5, 15);
        assert!(!matches_prompt(&images, &interrupted));
        assert!(!matches_prompt(&images, &ids[..6]));
        assert!(!matches_prompt(&images, &[163605, 163605]));
    }

    fn patch_crc(patches: &[f32]) -> u32 {
        let mut crc = u32::MAX;
        for byte in patches.iter().flat_map(|x| x.to_le_bytes()) {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1));
            }
        }
        !crc
    }

    #[test]
    fn processor_goldens() {
        for (png, gh, gw, expected) in [
            (
                include_bytes!("../tests/fixtures/vision/single-frame-apng.png").as_slice(),
                2,
                2,
                0xe54a333a,
            ),
            (
                include_bytes!("../tests/fixtures/vision/colors_rgb_900x300.png").as_slice(),
                22,
                66,
                0x08181b91,
            ),
            (
                include_bytes!("../tests/fixtures/vision/alpha_text_800x300.png").as_slice(),
                22,
                58,
                0x9f0abcb7,
            ),
            (
                include_bytes!("../tests/fixtures/vision/resize-gray16.png").as_slice(),
                2,
                512,
                0x4b370f8a,
            ),
            (
                include_bytes!("../tests/fixtures/vision/resize-rgb.png").as_slice(),
                2,
                512,
                0x945b99c9,
            ),
            (
                include_bytes!("../tests/fixtures/vision/resize-rgba.png").as_slice(),
                2,
                512,
                0xd5ced62b,
            ),
            (
                include_bytes!("../tests/fixtures/vision/resize-palette.png").as_slice(),
                2,
                512,
                0x89c96c26,
            ),
            (
                include_bytes!("../tests/fixtures/vision/grid3x3_840x840.png").as_slice(),
                60,
                60,
                0xe365a020,
            ),
        ] {
            let mut messages = serde_json::from_value::<Vec<ChatMessage>>(json!([
                {"role":"user","content":[{"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}", base64::encode(png))}}]}
            ])).unwrap();
            let images = prepare(&mut messages).unwrap();
            assert_eq!((images[0].gh, images[0].gw), (gh, gw));
            assert_eq!(patch_crc(&images[0].patches), expected);
            let prompt = render_kimi_k3(&messages, &RenderOptions::default())
                .unwrap()
                .text;
            assert_eq!(
                prompt.matches("<|media_pad|>").count(),
                (gh * gw / 4) as usize
            );
        }
    }
    #[test]
    fn jpeg_keeps_original_orientation() {
        let data = include_bytes!("../tests/fixtures/vision/exif_rot6_800x400.jpg");
        match jpeg::decode(
            data,
            &mut Budget {
                pixels: MAX_PIXELS,
                tokens: MAX_TOKENS,
            },
        ) {
            Ok((image, w, h)) => {
                assert_eq!((w, h, image.gh, image.gw), (800, 400, 30, 58));
                assert_eq!(patch_crc(&image.patches), 0x1c7bca19);
            }
            Err(err) => assert!(err.contains("decoder unavailable"), "{err}"),
        }
    }

    #[test]
    fn bounds_apply_to_the_whole_request() {
        let mut budget = Budget {
            pixels: MAX_PIXELS,
            tokens: MAX_TOKENS,
        };
        assert!(budget.charge(0, 1).is_err());
        assert!(budget.charge(usize::MAX, 2).is_err());
        assert!(
            budget
                .charge(4000, 4000)
                .unwrap_err()
                .contains("media tokens")
        );
        assert!(
            budget
                .charge(5000, 5000)
                .unwrap_err()
                .contains("source pixels")
        );
        assert!(budget.charge(1792, 1792).is_ok());
        assert!(budget.charge(1, 1).is_err());
        let mut parts = vec![
            json!({"type":"image_url","image_url":{"url":format!(
            "data:image/png;base64,{}", base64::encode(include_bytes!("../tests/fixtures/vision/colors_rgb_900x300.png")))}});
            9
        ];
        let mut messages: Vec<ChatMessage> =
            serde_json::from_value(json!([{"role":"user","content":parts}])).unwrap();
        assert!(prepare(&mut messages).unwrap_err().contains("8 images"));
        parts.truncate(1);
        parts[0]["image_url"]["url"] = json!("data:image/png;base64,???");
        let mut messages: Vec<ChatMessage> =
            serde_json::from_value(json!([{"role":"user","content":parts}])).unwrap();
        assert!(
            prepare(&mut messages)
                .unwrap_err()
                .contains("invalid base64")
        );
    }
}
