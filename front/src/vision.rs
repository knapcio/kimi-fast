mod jpeg;
use crate::chat::{ChatMessage, ContentPart, MessageContent};
use std::sync::{Arc, LazyLock};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const MAX_PIXELS: usize = 16 * 1024 * 1024;
const MAX_TOKENS: usize = 4096;
const MAX_IMAGES: usize = 8;
const MAX_IMAGE_BYTES: usize = 8 << 20;
const MAX_SIDE: usize = 32768;
const MAX_ASPECT_RATIO: usize = 1024;
const DECODED_IMAGE_BUDGET_BYTES: usize = 512 << 20;
const PATCH_BYTES_PER_TOKEN: usize = 4 * 588 * size_of::<f32>();
const ADMISSION_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

// Decode at most one source raster at a time. A patch permit covers one merged
// token (4 * 588 floats) and travels with its storage through engine admission.
static DECODE: Semaphore = Semaphore::const_new(1);
static PATCHES: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(DECODED_IMAGE_BUDGET_BYTES / PATCH_BYTES_PER_TOKEN)));

#[derive(Debug)]
pub(crate) enum PrepareError {
    Invalid(String),
    Busy(&'static str),
    Worker(tokio::task::JoinError),
}

async fn reserve_patches(
    budget: &Arc<Semaphore>,
    tokens: usize,
    deadline: tokio::time::Instant,
) -> Result<OwnedSemaphorePermit, PrepareError> {
    match tokio::time::timeout_at(deadline, budget.clone().acquire_many_owned(tokens as u32)).await {
        Ok(Ok(permit)) => Ok(permit),
        _ => Err(PrepareError::Busy("decoded image memory budget exhausted; retry later")),
    }
}

pub(crate) async fn prepare_request(
    messages: Vec<ChatMessage>,
) -> Result<(Vec<ChatMessage>, Vec<Image>), PrepareError> {
    prepare_with_budget(messages, &PATCHES).await
}

async fn prepare_with_budget(
    mut messages: Vec<ChatMessage>,
    budget: &Arc<Semaphore>,
) -> Result<(Vec<ChatMessage>, Vec<Image>), PrepareError> {
    let deadline = tokio::time::Instant::now() + ADMISSION_WAIT;
    let Ok(Ok(header_slot)) = tokio::time::timeout_at(deadline, DECODE.acquire()).await else {
        return Err(PrepareError::Busy("image validation queue is full"));
    };
    let (messages, sources) = tokio::task::spawn_blocking(move || {
        let _slot = header_slot;
        let sources = validate(&mut messages)?;
        Ok((messages, sources))
    })
    .await
    .map_err(PrepareError::Worker)?
    .map_err(PrepareError::Invalid)?;
    let tokens = sources.iter().map(|src| src.plan.tokens()).sum::<usize>();
    let mut patches = reserve_patches(budget, tokens, deadline).await?;
    let Ok(Ok(decode)) = tokio::time::timeout_at(deadline, DECODE.acquire()).await else {
        return Err(PrepareError::Busy("image decode queue is full"));
    };
    tokio::task::spawn_blocking(move || {
        let _decode = decode;
        let mut images = Vec::with_capacity(sources.len());
        for source in sources {
            let mut image = source.decode()?;
            image.memory = Some(
                patches
                    .split(image.tokens())
                    .expect("validated patch budget"),
            );
            images.push(image);
        }
        Ok((messages, images))
    })
    .await
    .map_err(PrepareError::Worker)?
    .map_err(PrepareError::Invalid)
}

#[derive(Debug)]
pub struct Image {
    pub(crate) hash: [u64; 2],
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

struct Source {
    bytes: Vec<u8>,
    plan: ResizePlan,
    png: bool,
}

impl Source {
    fn decode(self) -> Result<Image, String> {
        if self.png {
            decode_png(&self.bytes, self.plan)
        } else {
            jpeg::decode(&self.bytes, self.plan)
        }
    }
}

#[cfg(test)]
fn prepare(messages: &mut [ChatMessage]) -> Result<Vec<Image>, String> {
    validate(messages)?
        .into_iter()
        .map(Source::decode)
        .collect()
}

fn validate(messages: &mut [ChatMessage]) -> Result<Vec<Source>, String> {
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
            let png = match kind {
                "data:image/png;base64" => true,
                "data:image/jpeg;base64" => false,
                _ => return Err(
                    "image_url requires a base64 PNG or JPEG data URL; remote URLs are unsupported"
                        .into(),
                ),
            };
            let bytes = image_bytes(payload)?;
            let (width, height) = if png {
                kimi_png::dimensions(&bytes, MAX_SIDE as u32)?
            } else {
                jpeg::dimensions(&bytes)?
            };
            let plan = budget.charge(width, height)?;
            *part = ContentPart::PreparedImage {
                width,
                height,
                tokens: plan.tokens(),
            };
            images.push(Source { bytes, plan, png });
        }
    }
    Ok(images)
}

fn image_bytes(payload: &str) -> Result<Vec<u8>, String> {
    // base64 0.13 accepts unpadded and partially padded final quanta.
    if payload.len() > MAX_IMAGE_BYTES.div_ceil(3) * 4 {
        return Err("compressed image exceeds 8 MiB".into());
    }
    if payload.len() % 4 != 0 {
        return Err("invalid base64 image padding".into());
    }
    let padding = if payload.ends_with("==") {
        2
    } else {
        usize::from(payload.ends_with('='))
    };
    if payload.len() / 4 * 3 - padding > MAX_IMAGE_BYTES {
        return Err("compressed image exceeds 8 MiB".into());
    }
    base64::decode(payload).map_err(|_| "invalid base64 image".into())
}

#[derive(Debug)]
struct ResizePlan {
    w: usize,
    h: usize,
    nw: usize,
    nh: usize,
    gh: usize,
    gw: usize,
}

impl ResizePlan {
    fn tokens(&self) -> usize {
        self.gh * self.gw / 4
    }
}

struct Budget {
    pixels: usize,
    tokens: usize,
}

impl Budget {
    fn charge(&mut self, w: usize, h: usize) -> Result<ResizePlan, String> {
        let pixels = w
            .checked_mul(h)
            .filter(|&n| n > 0 && n <= self.pixels)
            .ok_or("image request exceeds 16777216 source pixels")?;
        if w.max(h) > MAX_SIDE || w.max(h) > w.min(h) * MAX_ASPECT_RATIO {
            return Err("image exceeds source side or aspect ratio limit".into());
        }
        let (nw, nh, gh, gw) = resize_plan(w, h);
        let tokens = gh * gw / 4;
        if tokens > self.tokens {
            return Err(format!("image request exceeds {MAX_TOKENS} media tokens"));
        }
        self.pixels -= pixels;
        self.tokens -= tokens;
        Ok(ResizePlan {
            w,
            h,
            nw,
            nh,
            gh,
            gw,
        })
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

fn decode_png(data: &[u8], plan: ResizePlan) -> Result<Image, String> {
    let ResizePlan {
        w,
        h,
        nw,
        nh,
        gh,
        gw,
    } = plan;
    let (width, height) = (w as u32, h as u32);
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
    Ok(patchify(&rgba, nw, nh, gh, gw))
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

fn image_hash(patches: &[f32], gh: u32, gw: u32) -> [u64; 2] {
    use xxhash_rust::xxh64::xxh64;
    let shape = (u64::from(gh) << 32) | u64::from(gw);
    // The CUDA ABI uses little-endian IEEE FP32. Every byte of this slice is initialized.
    let bytes = unsafe {
        std::slice::from_raw_parts(
            patches.as_ptr().cast::<u8>(),
            std::mem::size_of_val(patches),
        )
    };
    [xxh64(bytes, shape), xxh64(bytes, !shape)]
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
        hash: image_hash(&patches, gh as u32, gw as u32),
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

    const SMALL_PNG: &[u8] = include_bytes!("../tests/fixtures/vision/single-frame-apng.png");

    fn messages(urls: &[String]) -> Vec<ChatMessage> {
        let parts: Vec<_> = urls.iter().map(|url| {
            json!({"type":"image_url","image_url":{"url":url}})
        }).collect();
        serde_json::from_value(json!([{"role":"user","content":parts}])).unwrap()
    }

    fn png_url(bytes: &[u8]) -> String {
        format!("data:image/png;base64,{}", base64::encode(bytes))
    }

    #[tokio::test]
    async fn patch_budget_rejects_after_bounded_wait() {
        let budget = Arc::new(Semaphore::new(2 * MAX_TOKENS));
        // Two queued maximum-size image requests still own their patch storage.
        let full = [png_url(include_bytes!("../tests/fixtures/vision/full-patch-budget.png"))];
        let first = prepare_with_budget(messages(&full), &budget).await.unwrap();
        let second = prepare_with_budget(messages(&full), &budget)
            .await
            .unwrap();
        assert_eq!(first.1[0].tokens(), MAX_TOKENS);
        assert_eq!(budget.available_permits(), 0);
        let waiting = tokio::spawn({
            let budget = budget.clone();
            async move { prepare_with_budget(messages(&[png_url(SMALL_PNG)]), &budget).await }
        });
        for (invalid, expected) in [
            ("data:image/png;base64,????", "invalid base64"),
            ("https://invalid.example/photo.png", "data URL"),
            ("data:image/png;base64,AAAA", "invalid PNG header"),
        ] {
            let err = tokio::time::timeout(
                ADMISSION_WAIT / 2,
                prepare_with_budget(messages(&[invalid.into()]), &budget),
            )
            .await
            .expect("validation waited for patch storage")
            .unwrap_err();
            assert!(matches!(err, PrepareError::Invalid(e) if e.contains(expected)));
        }
        let err = tokio::time::timeout(2 * ADMISSION_WAIT, waiting)
            .await
            .expect("unbounded admission wait")
            .unwrap()
            .unwrap_err();
        assert!(matches!(err, PrepareError::Busy(e) if e.contains("decoded image memory budget")));
        drop((first, second));
        assert_eq!(budget.available_permits(), 2 * MAX_TOKENS);
    }

    #[tokio::test]
    async fn patch_budget_waits_and_readmits_after_cancel() {
        let budget = Arc::new(Semaphore::new(1));
        let (ready, admitted) = tokio::sync::oneshot::channel();
        let task = tokio::spawn({
            let budget = budget.clone();
            async move {
                let request = prepare_with_budget(messages(&[png_url(SMALL_PNG)]), &budget)
                    .await
                    .unwrap();
                ready.send(()).unwrap();
                std::future::pending::<()>().await;
                drop(request);
            }
        });
        admitted.await.unwrap();
        assert_eq!(budget.available_permits(), 0);
        let deadline = tokio::time::Instant::now() + ADMISSION_WAIT;
        let waiting = reserve_patches(&budget, 1, deadline);
        tokio::pin!(waiting);
        assert!(futures_util::poll!(&mut waiting).is_pending());
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        let admitted = waiting.await.unwrap();
        assert_eq!(budget.available_permits(), 0);
        drop(admitted);
        assert_eq!(budget.available_permits(), 1);
    }

    #[tokio::test]
    async fn patch_budget_released_on_decode_error() {
        let budget = Arc::new(Semaphore::new(2));
        let idat = SMALL_PNG.windows(4).position(|w| w == b"IDAT").unwrap();
        let truncated = &SMALL_PNG[..idat + 4];
        assert!(kimi_png::dimensions(truncated, MAX_SIDE as u32).is_ok());
        let request =
            prepare_with_budget(messages(&[png_url(SMALL_PNG), png_url(truncated)]), &budget).await;
        assert!(matches!(request, Err(PrepareError::Invalid(e)) if e == "invalid PNG"));
        assert_eq!(budget.available_permits(), 2);
    }

    #[test]
    fn normalized_tensor_and_shape_identify_an_image() {
        let patches = [0.25, -0.5];
        let hash = image_hash(&patches, 2, 4);
        assert_eq!(hash, [0xf9e0_e9f5_1cfb_4b87, 0xcd04_3cdf_d4ca_1021]);
        assert_ne!(hash, image_hash(&patches, 4, 2));
        assert_ne!(hash, image_hash(&[0.25, -0.4], 2, 4));
    }

    #[test]
    fn encoded_media_spans_match_each_grid() {
        let images = [Image {
            memory: None,
            hash: [0; 2],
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
    fn jpeg_processor_goldens() {
        // CRC32 over little-endian FP32 from the reference Python preprocess().
        for (data, dims, grid, crc) in [
            (
                include_bytes!("../tests/fixtures/vision/exif_rot6_800x400.jpg").as_slice(),
                (800, 400),
                (30, 58),
                0x1c7bca19,
            ),
            (
                include_bytes!("../tests/fixtures/vision/progressive-41x27.jpg").as_slice(),
                (41, 27),
                (2, 4),
                0xb15809cf,
            ),
        ] {
            assert_eq!(jpeg::dimensions(data).unwrap(), dims);
            let image = prepare_jpeg(data).unwrap();
            assert_eq!((image.gh, image.gw), grid);
            assert_eq!(patch_crc(&image.patches), crc);
        }
    }

    fn prepare_jpeg(data: &[u8]) -> Result<Image, String> {
        let (w, h) = jpeg::dimensions(data)?;
        let plan = Budget {
            pixels: MAX_PIXELS,
            tokens: MAX_TOKENS,
        }
        .charge(w, h)?;
        jpeg::decode(data, plan)
    }

    #[test]
    fn jpeg_rejects_truncation_and_invalid_input() {
        let valid = include_bytes!("../tests/fixtures/vision/progressive-41x27.jpg");
        for end in 0..valid.len() {
            assert!(prepare_jpeg(&valid[..end]).is_err(), "prefix {end}");
        }
        let mut rng = 43_u32;
        for len in 0..512 {
            let mut data = vec![0xff, 0xd8];
            for _ in 0..len {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                data.push((rng >> 24) as u8);
            }
            data.extend([0xff, 0xd9]);
            assert!(prepare_jpeg(&data).is_err());
        }
        // Exercise entropy decoding with valid framing and corrupted scan bytes.
        let scan = valid.windows(2).position(|m| m == [0xff, 0xda]).unwrap();
        for _ in 0..128 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let mut mutated = valid.to_vec();
            let offset = scan + rng as usize % (valid.len() - scan - 2);
            mutated[offset] ^= 1 << (rng >> 29);
            if let Ok(image) = prepare_jpeg(&mutated) {
                assert_eq!((image.gh, image.gw), (2, 4));
            }
        }
        let mut corrupt = valid.to_vec();
        let length = usize::from(u16::from_be_bytes([corrupt[scan + 2], corrupt[scan + 3]]));
        corrupt.truncate(scan + 2 + length);
        corrupt.extend([0xff, 0xd9]);
        assert!(prepare_jpeg(&corrupt).is_err());

        let frame = valid.windows(2).position(|m| m == [0xff, 0xc2]).unwrap();
        for (w, h) in [(65535u16, 65535u16), (32769, 64), (4096, 1)] {
            let mut oversized = valid.to_vec();
            oversized[frame + 5..frame + 7].copy_from_slice(&h.to_be_bytes());
            oversized[frame + 7..frame + 9].copy_from_slice(&w.to_be_bytes());
            assert!(prepare_jpeg(&oversized).is_err());
        }
    }

    #[test]
    fn bounds_apply_to_the_whole_request() {
        let mut budget = Budget {
            pixels: MAX_PIXELS,
            tokens: MAX_TOKENS,
        };
        assert!(budget.charge(0, 1).is_err());
        assert!(budget.charge(1, 8192).unwrap_err().contains("aspect ratio"));
        assert!(budget.charge(16_777_216, 1).is_err());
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
