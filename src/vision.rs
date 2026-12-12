//! Pictures: the image encoder of the mmproj file (Qwen3-VL style "qwen3vl_merger", as llama.cpp's mtmd runs it) and
//! what the language model needs from it.
//!
//! An image is resized to multiples of 32 pixels (between 8 and `max_tokens` tokens' worth, bicubic), cut into 16 x 16
//! patches taken in 2 x 2 groups, embedded (the two temporal kernels of a still image add up), given a learned position
//! embedding (a 48 x 48 table resized bilinearly) and run through 27 ViT layers (LayerNorm, attention with 2-D rotary
//! positions, GELU feed-forward). Each 2 x 2 group becomes one 2048-wide token: post LayerNorm, then GELU(mm.0) and mm.2.
//!
//! The weights (about 0.8 GB in FP16) stay mapped in host memory; each layer's are copied to the GPU as it is run, so
//! pictures take no VRAM from the expert cache except while one is being encoded.

use crate::blas::Operand;
use crate::cuda::{Arg, Mem, Res};
use crate::engine::Engine;
use crate::gguf::Model;
use crate::quant;

const WIDTH: usize = 1152;
const HEADS: usize = 16;
const HEAD: usize = 72;
const FFN: usize = 4304;
const MERGED: usize = 4 * WIDTH;
const OUT: usize = 2048;
const PATCH: usize = 16;
const PATCH_VALUES: usize = 3 * PATCH * PATCH;

pub struct Vision {
    model: Model,
    layers: usize,
    /// The patch embedding (the two temporal kernels added), f32 [1152][768], and its bias.
    patch: Vec<f32>,
    /// The learned positions, [side * side][1152].
    pos: Vec<f32>,
    side: usize,
    /// At most this many tokens per image (ADA_IMAGE_TOKENS, default 1024).
    pub max_tokens: usize,
}

/// One encoded picture: tokens in rows of the merged grid (nx across, ny down), 2048 values each.
pub struct Picture {
    pub embd: Vec<f32>,
    pub nx: usize,
    pub ny: usize,
}

fn floats(model: &Model, name: &str) -> Res<Vec<f32>> {
    let t = model.tensor(name)?;
    let mut out = vec![0f32; t.elements()];
    quant::decode(t.kind, model.data(t), &mut out);
    Ok(out)
}

impl Vision {
    /// The mmproj file to use: ADA_MMPROJ.
    pub fn path() -> Option<String> {
        std::env::var("ADA_MMPROJ").ok().filter(|p| std::path::Path::new(p).exists())
    }

    /// A PNG, JPEG, WebP, GIF or BMP file's pixels, resized (bicubic) to the encoder's size: (RGB, width, height).
    pub fn prepare(&self, bytes: &[u8]) -> Res<(Vec<u8>, usize, usize)> {
        let img = image::load_from_memory(bytes).map_err(|e| format!("cannot read the image: {e}"))?.to_rgb8();
        let (w, h) = self.target(img.width() as usize, img.height() as usize);
        let resized = image::imageops::resize(&img, w as u32, h as u32, image::imageops::FilterType::CatmullRom);
        Ok((resized.into_raw(), w, h))
    }

    pub fn open(path: &str) -> Res<Vision> {
        let model = Model::open(path)?;
        let kind = model.str("clip.projector_type")?;
        if kind != "qwen3vl_merger" {
            return Err(format!("{path}: projector {kind}, not qwen3vl_merger").into());
        }
        let layers = model.int("clip.vision.block_count")? as usize;
        let mut patch = floats(&model, "v.patch_embd.weight")?;
        for (a, b) in patch.iter_mut().zip(floats(&model, "v.patch_embd.weight.1")?) {
            *a += b;
        }
        let pos = floats(&model, "v.position_embd.weight")?;
        let side = ((pos.len() / WIDTH) as f64).sqrt() as usize;
        let max_tokens = std::env::var("ADA_IMAGE_TOKENS").ok().and_then(|v| v.parse().ok()).map_or(1024, |v: usize| v.clamp(16, 4096));
        Ok(Vision { model, layers, patch, pos, side, max_tokens })
    }

    /// The size an image is resized to: multiples of 32, as transformers' smart_resize (round half to even).
    pub fn target(&self, width: usize, height: usize) -> (usize, usize) {
        let f = (PATCH * 2) as f64;
        let (min_px, max_px) = (8.0 * f * f, self.max_tokens as f64 * f * f);
        let (w, h) = (width as f64, height as f64);
        let round = |v: f64| {
            let r = v.round();
            if (v - v.trunc() - 0.5).abs() < 1e-12 && r % 2.0 != 0.0 { r - 1.0 } else { r }
        };
        let (mut hb, mut wb) = (round(h / f) * f, round(w / f) * f);
        if hb * wb > max_px {
            let beta = (h * w / max_px).sqrt();
            hb = (h / beta / f).floor() * f;
            wb = (w / beta / f).floor() * f;
        } else if hb * wb < min_px {
            let beta = (min_px / (h * w)).sqrt();
            hb = (h * beta / f).ceil() * f;
            wb = (w * beta / f).ceil() * f;
        }
        (wb.max(f) as usize, hb.max(f) as usize)
    }

    /// The learned position embedding at patch (y, x) of a gy x gx grid: bilinear, corners aligned.
    fn position(&self, y: usize, x: usize, gy: usize, gx: usize, out: &mut [f32]) {
        let n = self.side;
        let src = |d: usize, size: usize| if size > 1 { d as f64 * (n - 1) as f64 / (size - 1) as f64 } else { 0.0 };
        let (sy, sx) = (src(y, gy), src(x, gx));
        let (y0, x0) = (sy.floor() as usize, sx.floor() as usize);
        let (y1, x1) = ((y0 + 1).min(n - 1), (x0 + 1).min(n - 1));
        let (fy, fx) = ((sy - y0 as f64) as f32, (sx - x0 as f64) as f32);
        let row = |yy: usize, xx: usize| &self.pos[(yy * n + xx) * WIDTH..][..WIDTH];
        let (a, b, c, d) = (row(y0, x0), row(y0, x1), row(y1, x0), row(y1, x1));
        for i in 0..WIDTH {
            let top = a[i] + (b[i] - a[i]) * fx;
            let bottom = c[i] + (d[i] - c[i]) * fx;
            out[i] = top + (bottom - top) * fy;
        }
    }
}

/// Buffers of one encoding, carved from memory the expert cache lends.
struct Work {
    x: Mem,
    ln: Mem,
    qkv: Mem,
    attn: Mem,
    attn_h: Mem,
    y: Mem,
    hid: Mem,
    hid_h: Mem,
    scores: Mem,
    w: [Mem; 4],
    small: Mem,
    patches: Mem,
    patch_w: Mem,
    pos_yx: Mem,
    out: Mem,
}

const SCORES_BYTES: usize = 64 << 20;

impl Work {
    fn build(p: usize, alloc: &mut dyn FnMut(usize) -> Mem) -> Work {
        Work {
            x: alloc(p * WIDTH * 4),
            ln: alloc(p * WIDTH * 2),
            qkv: alloc(p * 3 * WIDTH * 4),
            attn: alloc(p * WIDTH * 4),
            attn_h: alloc(p * WIDTH * 2),
            y: alloc(p * WIDTH * 4),
            hid: alloc(p * FFN * 4),
            hid_h: alloc(p * FFN * 2),
            scores: alloc(SCORES_BYTES),
            w: [alloc(3 * WIDTH * WIDTH * 2), alloc(WIDTH * WIDTH * 2), alloc(FFN * WIDTH * 2), alloc(MERGED * MERGED * 2)],
            small: alloc((6 * WIDTH + 3 * WIDTH + FFN + MERGED + OUT) * 4),
            patches: alloc(p * PATCH_VALUES * 4),
            patch_w: alloc(WIDTH * PATCH_VALUES * 4 + WIDTH * 4),
            pos_yx: alloc(p * 2 * 4),
            out: alloc(p / 4 * OUT * 4),
        }
    }
}

impl Engine<'_> {
    /// Encodes an RGB image (8 bits per channel, rows of `width`) already resized by the caller to `Vision::target`.
    pub fn encode_image(&mut self, v: &Vision, rgb: &[u8], width: usize, height: usize) -> Res<Picture> {
        let (gx, gy) = (width / PATCH, height / PATCH);
        if gx % 2 != 0 || gy % 2 != 0 || rgb.len() != width * height * 3 {
            return Err("the image must be resized to multiples of 32 first".into());
        }
        let p = gx * gy;
        // patches, their grid positions and learned position embeddings, in 2 x 2 group order
        let mut patches = vec![0f32; p * PATCH_VALUES];
        let mut pos_embd = vec![0f32; p * WIDTH];
        let (mut ys, mut xs) = (Vec::with_capacity(p), Vec::with_capacity(p));
        let mut k = 0;
        for ty in 0..gy / 2 {
            for tx in 0..gx / 2 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let (y, x) = (2 * ty + dy, 2 * tx + dx);
                        let out = &mut patches[k * PATCH_VALUES..][..PATCH_VALUES];
                        for c in 0..3 {
                            for ky in 0..PATCH {
                                for kx in 0..PATCH {
                                    let px = rgb[((y * PATCH + ky) * width + x * PATCH + kx) * 3 + c] as f32;
                                    out[(c * PATCH + ky) * PATCH + kx] = (px / 255.0 - 0.5) / 0.5;
                                }
                            }
                        }
                        v.position(y, x, gy, gx, &mut pos_embd[k * WIDTH..][..WIDTH]);
                        ys.push(y as i32);
                        xs.push(x as i32);
                        k += 1;
                    }
                }
            }
        }
        self.end_prompt();
        let mut bytes = 0;
        Work::build(p, &mut |b| {
            bytes += b.next_multiple_of(256);
            Mem::view(0, b)
        });
        let base = self.cache.lend(bytes)?;
        let mut at = base;
        let w = Work::build(p, &mut |b| {
            let m = Mem::view(at, b);
            at += b.next_multiple_of(256) as u64;
            m
        });
        let done = self.run_vision(v, &w, p, &patches, &pos_embd, &ys, &xs);
        self.cache.give_back();
        let embd = done?;
        Ok(Picture { embd, nx: gx / 2, ny: gy / 2 })
    }

    fn run_vision(&self, v: &Vision, w: &Work, p: usize, patches: &[f32], pos_embd: &[f32], ys: &[i32], xs: &[i32]) -> Res<Vec<f32>> {
        let m = &v.model;
        let half = |name: &str, dst: &Mem| -> Res<u64> {
            let t = m.tensor(name)?;
            dst.write(0, m.data(t))?;
            Ok(dst.ptr)
        };
        // the small f32 vectors of one layer, laid end to end
        let smalls = |names: &[&str]| -> Res<Vec<u64>> {
            let mut all = Vec::new();
            let mut at = Vec::new();
            for n in names {
                at.push(w.small.ptr + (all.len() * 4) as u64);
                all.extend(floats(m, n)?);
            }
            w.small.write(0, &all)?;
            Ok(at)
        };
        // patch embedding (f32), plus its bias and the learned positions
        w.patches.write(0, patches)?;
        w.patch_w.write(0, &v.patch)?;
        let patch_bias = w.patch_w.ptr + (WIDTH * PATCH_VALUES * 4) as u64;
        Mem::view(patch_bias, WIDTH * 4).write(0, &floats(m, "v.patch_embd.bias")?)?;
        w.y.write(0, pos_embd)?;
        self.blas.mul(w.patch_w.ptr, WIDTH, PATCH_VALUES, w.patches.ptr, PATCH_VALUES, w.x.ptr, p)?;
        self.each("vis_bias", p * WIDTH, &[Arg::Ptr(w.x.ptr), Arg::Ptr(patch_bias), Arg::Ptr(w.y.ptr), Arg::I32(WIDTH as i32), Arg::I32((p * WIDTH) as i32)])?;
        let mut yx = ys.to_vec();
        yx.extend_from_slice(xs);
        w.pos_yx.write(0, &yx)?;
        let (pos_y, pos_x) = (w.pos_yx.ptr, w.pos_yx.ptr + (p * 4) as u64);
        let slice = (SCORES_BYTES / (HEADS * p * 4)).clamp(1, p);
        let scale = 1.0 / (HEAD as f32).sqrt();
        for l in 0..v.layers {
            let n = |s: &str| format!("v.blk.{l}.{s}");
            let s = smalls(&[&n("ln1.weight"), &n("ln1.bias"), &n("attn_qkv.bias"), &n("attn_out.bias"), &n("ln2.weight"), &n("ln2.bias"), &n("ffn_up.bias"), &n("ffn_down.bias")])?;
            let (ln1w, ln1b, qkvb, ob, ln2w, ln2b, upb, downb) = (s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
            let qkv_w = half(&n("attn_qkv.weight"), &w.w[0])?;
            let o_w = half(&n("attn_out.weight"), &w.w[1])?;
            let up_w = half(&n("ffn_up.weight"), &w.w[2])?;
            let down_w = half(&n("ffn_down.weight"), &w.w[3])?;
            // attention
            self.run("vis_layernorm", p, 256, &[Arg::Ptr(w.x.ptr), Arg::Ptr(ln1w), Arg::Ptr(ln1b), Arg::Ptr(w.ln.ptr), Arg::Ptr(0), Arg::I32(WIDTH as i32)])?;
            self.blas.mul_half(qkv_w, 3 * WIDTH, WIDTH, w.ln.ptr, w.qkv.ptr, p)?;
            self.each("vis_bias", p * 3 * WIDTH, &[Arg::Ptr(w.qkv.ptr), Arg::Ptr(qkvb), Arg::Ptr(0), Arg::I32((3 * WIDTH) as i32), Arg::I32((p * 3 * WIDTH) as i32)])?;
            self.each("vis_rope", p * 2 * HEADS * HEAD / 2, &[Arg::Ptr(w.qkv.ptr), Arg::Ptr(pos_y), Arg::Ptr(pos_x), Arg::I32(p as i32), Arg::I32(HEADS as i32), Arg::I32(HEAD as i32), Arg::F32(10000.0)])?;
            let row = (3 * WIDTH) as usize;
            for s0 in (0..p).step_by(slice) {
                let mm = slice.min(p - s0);
                let op = |ptr, transpose, ld, stride| Operand { ptr, transpose, ld, stride };
                // scores[s][h][k] = q[s][h] . k[k][h] / sqrt(72)
                self.blas.batched(p, mm, HEAD, scale, &op(w.qkv.ptr + (WIDTH * 4) as u64, true, row, HEAD), &op(w.qkv.ptr + (s0 * row * 4) as u64, false, row, HEAD), &op(w.scores.ptr, false, HEADS * p, p), HEADS)?;
                self.run("attn_softmax", mm * HEADS, 256, &[Arg::Ptr(w.scores.ptr), Arg::I32(p as i32), Arg::I32(p as i32)])?;
                self.blas.batched(HEAD, mm, p, 1.0, &op(w.qkv.ptr + (2 * WIDTH * 4) as u64, false, row, HEAD), &op(w.scores.ptr, false, HEADS * p, p), &op(w.attn.ptr + (s0 * WIDTH * 4) as u64, false, WIDTH, HEAD), HEADS)?;
            }
            self.each("f32_to_f16", p * WIDTH, &[Arg::Ptr(w.attn.ptr), Arg::Ptr(w.attn_h.ptr), Arg::I32((p * WIDTH) as i32)])?;
            self.blas.mul_half(o_w, WIDTH, WIDTH, w.attn_h.ptr, w.y.ptr, p)?;
            self.each("vis_residual", p * WIDTH, &[Arg::Ptr(w.x.ptr), Arg::Ptr(w.y.ptr), Arg::Ptr(ob), Arg::I32(WIDTH as i32), Arg::I32((p * WIDTH) as i32)])?;
            // feed-forward
            self.run("vis_layernorm", p, 256, &[Arg::Ptr(w.x.ptr), Arg::Ptr(ln2w), Arg::Ptr(ln2b), Arg::Ptr(w.ln.ptr), Arg::Ptr(0), Arg::I32(WIDTH as i32)])?;
            self.blas.mul_half(up_w, FFN, WIDTH, w.ln.ptr, w.hid.ptr, p)?;
            self.each("vis_gelu", p * FFN, &[Arg::Ptr(w.hid.ptr), Arg::Ptr(upb), Arg::Ptr(w.hid_h.ptr), Arg::I32(FFN as i32), Arg::I32((p * FFN) as i32)])?;
            self.blas.mul_half(down_w, WIDTH, FFN, w.hid_h.ptr, w.y.ptr, p)?;
            self.each("vis_residual", p * WIDTH, &[Arg::Ptr(w.x.ptr), Arg::Ptr(w.y.ptr), Arg::Ptr(downb), Arg::I32(WIDTH as i32), Arg::I32((p * WIDTH) as i32)])?;
        }
        // post LayerNorm; each 2 x 2 group of patches is then one row of 4608 (they are adjacent in group order)
        let s = smalls(&["v.post_ln.weight", "v.post_ln.bias", "mm.0.bias", "mm.2.bias"])?;
        self.run("vis_layernorm", p, 256, &[Arg::Ptr(w.x.ptr), Arg::Ptr(s[0]), Arg::Ptr(s[1]), Arg::Ptr(w.ln.ptr), Arg::Ptr(0), Arg::I32(WIDTH as i32)])?;
        let t = p / 4;
        let mm0 = half("mm.0.weight", &w.w[3])?;
        self.blas.mul_half(mm0, MERGED, MERGED, w.ln.ptr, w.hid.ptr, t)?;
        self.each("vis_gelu", t * MERGED, &[Arg::Ptr(w.hid.ptr), Arg::Ptr(s[2]), Arg::Ptr(w.hid_h.ptr), Arg::I32(MERGED as i32), Arg::I32((t * MERGED) as i32)])?;
        let mm2 = half("mm.2.weight", &w.w[3])?;
        self.blas.mul_half(mm2, OUT, MERGED, w.hid_h.ptr, w.out.ptr, t)?;
        self.each("vis_bias", t * OUT, &[Arg::Ptr(w.out.ptr), Arg::Ptr(s[3]), Arg::Ptr(0), Arg::I32(OUT as i32), Arg::I32((t * OUT) as i32)])?;
        let mut out = vec![0f32; t * OUT];
        w.out.read(&mut out)?;
        Ok(out)
    }
}
