//! int8 symmetric per-channel weight quantization.
//!
//! **Symmetric** — no zero point. The quantized value is `round(x / scale)` and the
//! dequantized value is `q * scale`, so zero maps to zero exactly. Asymmetric
//! quantization (with a zero point) fits skewed distributions better, but weight
//! distributions in a trained transformer are roughly zero-centred, so the extra
//! parameter buys little and costs an add in the inner loop.
//!
//! **Per-channel** — one scale per *output* channel, i.e. per row of the `[out, in]`
//! weight matrix, rather than one scale for the whole tensor. This matters: a single
//! outlier row would otherwise force a huge scale on every other row and crush them
//! toward zero. Per-channel is the standard choice for weight-only quantization and
//! it costs one `f32` per row — for a `[896, 896]` weight that is 896 extra floats
//! against 802,816 saved bytes.
//!
//! Activations stay `f32`. This is *weight-only* quantization: the memory win is
//! real (4× on weights, which dominate) and the accuracy cost is small, but it does
//! not speed up arithmetic by itself, because we dequantize on the fly to multiply.

use crate::Tensor;

/// A weight matrix stored as `i8` with one `f32` scale per row.
///
/// Deliberately a separate type rather than a `Tensor` variant, per
/// docs/ARCHITECTURE.md: quantized weights cannot be fed to the `f32` kernels, and
/// the type system should be the thing that says so rather than a runtime check.
pub struct QTensor {
    data: Vec<i8>,
    scales: Vec<f32>,
    shape: Vec<usize>,
}

impl QTensor {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    pub fn data(&self) -> &[i8] {
        &self.data
    }

    /// Bytes of weight storage, for the memory comparison in the benchmarks.
    pub fn size_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * 4
    }

    /// Quantize a `[out, in]` weight matrix, one scale per row.
    ///
    /// `scale = max|row| / 127`. Note 127, not 128: the `i8` range is `-128..=127`,
    /// and using 127 keeps the mapping symmetric so that `-max` and `+max` are
    /// equally representable. Giving up the single extra negative value costs
    /// nothing and avoids an asymmetry that is easy to get subtly wrong.
    pub fn quantize(w: &Tensor) -> QTensor {
        assert_eq!(w.shape().len(), 2, "quantize expects a 2-D weight");
        let (rows, cols) = (w.shape()[0], w.shape()[1]);
        let wd = w.data();

        let mut data = vec![0i8; rows * cols];
        let mut scales = vec![0.0f32; rows];

        for r in 0..rows {
            let row = &wd[r * cols..(r + 1) * cols];
            let max_abs = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            // An all-zero row would give scale 0 and then a division by zero. Use
            // 1.0 so the row round-trips to zeros, which is the correct answer.
            let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            scales[r] = scale;
            for c in 0..cols {
                // round-half-away-from-zero, then clamp. The clamp is defensive:
                // max_abs/127 * 127 can round to 128 for the extreme element.
                let q = (row[c] / scale).round().clamp(-127.0, 127.0);
                data[r * cols + c] = q as i8;
            }
        }

        QTensor {
            data,
            scales,
            shape: vec![rows, cols],
        }
    }

    /// One dequantized row. Used for embedding lookup, which is a gather rather
    /// than a matmul, so there is no integer dot product to fold the scale into.
    pub fn row_f32(&self, i: usize) -> Vec<f32> {
        let cols = self.shape[1];
        let s = self.scales[i];
        self.data[i * cols..(i + 1) * cols]
            .iter()
            .map(|&q| q as f32 * s)
            .collect()
    }

    /// Reconstruct the `f32` weight. Used only by tests — the whole point is to
    /// avoid materialising this at run time.
    pub fn dequantize(&self) -> Tensor {
        let (rows, cols) = (self.shape[0], self.shape[1]);
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let s = self.scales[r];
            for c in 0..cols {
                out[r * cols + c] = self.data[r * cols + c] as f32 * s;
            }
        }
        Tensor::new(out, vec![rows, cols])
    }
}

/// `y = x @ qw^T (+ bias)`, dequantizing on the fly.
///
/// Shapes: `x [m, k]`, `qw [n, k]`, `bias [n]` → `y [m, n]`.
///
/// The scale is applied **once per output element**, after the integer dot product,
/// not once per multiply. That is the entire trick: `sum_t x[t] * (q[t] * s)` equals
/// `s * sum_t x[t] * q[t]` because `s` is constant across the row. Doing it the
/// naive way — dequantizing each weight inside the loop — would be `k` multiplies
/// instead of one and would defeat the purpose.
pub fn linear_q(x: &Tensor, qw: &QTensor, bias: Option<&Tensor>) -> Tensor {
    assert_eq!(x.shape().len(), 2, "x must be 2-D");
    let (m, k) = (x.shape()[0], x.shape()[1]);
    let (n, k_w) = (qw.shape[0], qw.shape[1]);
    assert_eq!(k, k_w, "inner dimensions disagree");

    let mut out = vec![0.0f32; m * n];
    #[cfg(target_arch = "aarch64")]
    if m >= 4 && k.is_multiple_of(ACT_BLOCK) && actq_enabled() {
        // Opt-in (D31): int8 activations, integer dot products.
        let (xq, xs) = quantize_acts(x.data(), m, k);
        par_cols(m, n, k, &mut out, &|lo, hi, o, on| {
            dot_block_qq(&xq, &xs, &qw.data, &qw.scales, m, k, lo, hi, o, on)
        });
    } else {
        par_cols(m, n, k, &mut out, &|lo, hi, o, on| {
            dot_block_q(x.data(), &qw.data, &qw.scales, m, k, lo, hi, o, on)
        });
    }
    #[cfg(not(target_arch = "aarch64"))]
    par_cols(m, n, k, &mut out, &|lo, hi, o, on| {
        dot_block_q(x.data(), &qw.data, &qw.scales, m, k, lo, hi, o, on)
    });

    if let Some(b) = bias {
        let bd = b.data();
        for i in 0..m {
            for j in 0..n {
                out[i * n + j] += bd[j];
            }
        }
    }

    Tensor::new(out, vec![m, n])
}

type BlockFn<'a> = &'a (dyn Fn(usize, usize, &mut [f32], usize) + Sync);

/// Threaded over output columns, mirroring `ops::par_linear`. Same reasoning:
/// `m == 1` during decode, so splitting by rows would leave every thread idle.
/// `block(lo, hi, out, out_n)` fills columns `[lo, hi)` into `out` (row stride `out_n`).
fn par_cols(m: usize, n: usize, k: usize, out: &mut [f32], block: BlockFn) {
    let threads = crate::pool::threads().min(n).max(1);

    if threads == 1 || m * n * k < 1 << 16 {
        block(0, n, out, n);
        return;
    }

    let chunk = n.div_ceil(threads);
    // One private scratch per task; each is locked exactly once, by its own task,
    // so the mutex is uncontended — it is only there to hand `&mut` to a `Fn`.
    let scratches: Vec<std::sync::Mutex<Vec<f32>>> = (0..threads)
        .map(|t| {
            let lo = (t * chunk).min(n);
            let hi = ((t + 1) * chunk).min(n);
            std::sync::Mutex::new(vec![0.0f32; m * hi.saturating_sub(lo)])
        })
        .collect();

    // Persistent pool, not `thread::scope` (D22): no per-call thread spawn.
    crate::pool::parallel_for(threads, &|t| {
        let lo = (t * chunk).min(n);
        let hi = ((t + 1) * chunk).min(n);
        if lo >= hi {
            return;
        }
        let mut scratch = scratches[t].lock().unwrap();
        block(lo, hi, &mut scratch, hi - lo);
    });

    for (t, scratch) in scratches.iter().enumerate() {
        let scratch = scratch.lock().unwrap();
        let lo = (t * chunk).min(n);
        let hi = ((t + 1) * chunk).min(n);
        if lo >= hi {
            continue;
        }
        let width = hi - lo;
        for i in 0..m {
            out[i * n + lo..i * n + hi].copy_from_slice(&scratch[i * width..(i + 1) * width]);
        }
    }
}

/// Same `i-tile → j → i` order as `ops::dot_block`: the int8 weight row (896 B) stays
/// in L1 while a tile of activation rows streams through it.
#[allow(clippy::too_many_arguments)]
fn dot_block_q(
    xd: &[f32],
    wd: &[i8],
    scales: &[f32],
    m: usize,
    k: usize,
    j_lo: usize,
    j_hi: usize,
    out: &mut [f32],
    out_n: usize,
) {
    const TILE_M: usize = 64;
    let dot = select_dot_q();

    // Prefill (m >= 4): 4x4 register-blocked kernel (D30), as in `ops::dot_block`.
    #[cfg(target_arch = "aarch64")]
    if m >= 4 && crate::ops::micro_enabled() {
        dot_block_q_micro(xd, wd, scales, m, k, j_lo, j_hi, out, out_n);
        return;
    }

    let mut i0 = 0;
    while i0 < m {
        let i1 = (i0 + TILE_M).min(m);
        for j in j_lo..j_hi {
            let w_row = &wd[j * k..(j + 1) * k];
            for i in i0..i1 {
                // Scale once per output element, after the dot product.
                out[i * out_n + (j - j_lo)] = dot(&xd[i * k..(i + 1) * k], w_row) * scales[j];
            }
        }
        i0 = i1;
    }
}

type DotQFn = fn(&[f32], &[i8]) -> f32;

fn select_dot_q() -> DotQFn {
    static CHOICE: std::sync::OnceLock<DotQFn> = std::sync::OnceLock::new();
    *CHOICE.get_or_init(|| {
        #[cfg(target_arch = "aarch64")]
        if std::env::var_os("FOUNDRY_SCALAR").is_none() {
            return dot_q_neon_safe;
        }
        dot_q_scalar
    })
}

/// Scalar reference. f32 accumulation is fine here, unlike the f32 path: the weights
/// are already quantized to 8 bits, so the dominant error is the quantization itself
/// (~1e-3 relative) and it swamps accumulation rounding by three orders of magnitude.
pub fn dot_q_scalar(x_row: &[f32], w_row: &[i8]) -> f32 {
    let k = x_row.len();
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let chunks = k / 4;
    for c in 0..chunks {
        let b = c * 4;
        a0 += x_row[b] * w_row[b] as f32;
        a1 += x_row[b + 1] * w_row[b + 1] as f32;
        a2 += x_row[b + 2] * w_row[b + 2] as f32;
        a3 += x_row[b + 3] * w_row[b + 3] as f32;
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    for t in chunks * 4..k {
        acc += x_row[t] * w_row[t] as f32;
    }
    acc
}

#[cfg(target_arch = "aarch64")]
fn dot_q_neon_safe(x_row: &[f32], w_row: &[i8]) -> f32 {
    assert_eq!(x_row.len(), w_row.len());
    // SAFETY: NEON is mandatory on aarch64; lengths checked equal above.
    unsafe { dot_q_neon(x_row, w_row) }
}

/// NEON int8 kernel, 16 weights per step: load 16 × i8, sign-extend i8→i16→i32,
/// convert to f32, FMA against 4 loads of `x`. The conversions are the cost of
/// weight-only quantization — they are why int8 saves memory and bandwidth but
/// not arithmetic (the module doc says so; this is where it is visible).
///
/// # Safety
/// `x_row.len() == w_row.len()`; loads are within `[0, k16)` with `k16 <= k`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q_neon(x_row: &[f32], w_row: &[i8]) -> f32 {
    use std::arch::aarch64::*;
    let k = x_row.len();
    let k16 = k / 16 * 16;
    let xp = x_row.as_ptr();
    let wp = w_row.as_ptr();
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i < k16 {
        // SAFETY: i + 16 <= k16 <= k.
        let w16 = vld1q_s8(wp.add(i));
        let lo = vmovl_s8(vget_low_s8(w16));
        let hi = vmovl_s8(vget_high_s8(w16));
        let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
        let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)));
        let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
        let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)));
        a0 = vfmaq_f32(a0, vld1q_f32(xp.add(i)), f0);
        a1 = vfmaq_f32(a1, vld1q_f32(xp.add(i + 4)), f1);
        a2 = vfmaq_f32(a2, vld1q_f32(xp.add(i + 8)), f2);
        a3 = vfmaq_f32(a3, vld1q_f32(xp.add(i + 12)), f3);
        i += 16;
    }
    let mut acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for t in k16..k {
        acc += x_row[t] * w_row[t] as f32;
    }
    acc
}

/// 4 rows of `x` x 4 rows of `w` per step; ragged edges fall back to the
/// per-element NEON dot. Same traversal as `ops::dot_block_micro`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn dot_block_q_micro(
    xd: &[f32],
    wd: &[i8],
    scales: &[f32],
    m: usize,
    k: usize,
    j_lo: usize,
    j_hi: usize,
    out: &mut [f32],
    out_n: usize,
) {
    const TILE_M: usize = 64;
    let mut i0 = 0;
    while i0 < m {
        let i1 = (i0 + TILE_M).min(m);
        let mut j = j_lo;
        while j < j_hi {
            let jn = 4.min(j_hi - j);
            let mut i = i0;
            while i < i1 {
                let rn = 4.min(i1 - i);
                if rn == 4 && jn == 4 {
                    let tile = micro_q_4x4(&xd[i * k..(i + 4) * k], &wd[j * k..(j + 4) * k], k);
                    for (r, row) in tile.iter().enumerate() {
                        for (c, &v) in row.iter().enumerate() {
                            out[(i + r) * out_n + (j + c - j_lo)] = v * scales[j + c];
                        }
                    }
                } else {
                    for r in 0..rn {
                        for c in 0..jn {
                            out[(i + r) * out_n + (j + c - j_lo)] = dot_q_neon_safe(
                                &xd[(i + r) * k..(i + r + 1) * k],
                                &wd[(j + c) * k..(j + c + 1) * k],
                            ) * scales[j + c];
                        }
                    }
                }
                i += rn;
            }
            j += jn;
        }
        i0 = i1;
    }
}

/// Unscaled 4x4 tile of `x_r . q_c` (the caller applies the per-row weight scale).
#[cfg(target_arch = "aarch64")]
fn micro_q_4x4(x4: &[f32], w4: &[i8], k: usize) -> [[f32; 4]; 4] {
    assert_eq!(x4.len(), 4 * k);
    assert_eq!(w4.len(), 4 * k);
    // SAFETY: NEON is mandatory on aarch64; slice lengths checked above.
    unsafe { micro_q_4x4_neon(x4.as_ptr(), w4.as_ptr(), k) }
}

/// One 4-lane k-sub-step: widen sub-vector `S` of each of the 4 weight rows to f32
/// (the conversions are amortised over 4 x-rows now) and do 16 FMAs.
///
/// # Safety
/// `xp + r*k + p + 4*S + 4 <= xp + 4*k` for r in 0..4.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn q_step<const S: usize>(
    acc: &mut [[std::arch::aarch64::float32x4_t; 4]; 4],
    xp: *const f32,
    k: usize,
    p: usize,
    w16: &[std::arch::aarch64::int8x16_t; 4],
) {
    use std::arch::aarch64::*;
    let mut wf = [vdupq_n_f32(0.0); 4];
    for c in 0..4 {
        let h = if S < 2 {
            vmovl_s8(vget_low_s8(w16[c]))
        } else {
            vmovl_s8(vget_high_s8(w16[c]))
        };
        let q = if S.is_multiple_of(2) {
            vget_low_s16(h)
        } else {
            vget_high_s16(h)
        };
        wf[c] = vcvtq_f32_s32(vmovl_s16(q));
    }
    for (r, acc_r) in acc.iter_mut().enumerate() {
        let x = vld1q_f32(xp.add(r * k + p + 4 * S));
        for c in 0..4 {
            acc_r[c] = vfmaq_f32(acc_r[c], x, wf[c]);
        }
    }
}

/// # Safety
/// `xp` points to `4 * k` f32 and `wp` to `4 * k` i8 (rows `k` apart); all loads are
/// at offsets `< k16 <= k` within each row.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn micro_q_4x4_neon(xp: *const f32, wp: *const i8, k: usize) -> [[f32; 4]; 4] {
    use std::arch::aarch64::*;
    let k16 = k / 16 * 16;
    let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
    let mut p = 0;
    while p < k16 {
        // SAFETY: p + 16 <= k16 <= k for every row.
        let w16 = [
            vld1q_s8(wp.add(p)),
            vld1q_s8(wp.add(k + p)),
            vld1q_s8(wp.add(2 * k + p)),
            vld1q_s8(wp.add(3 * k + p)),
        ];
        q_step::<0>(&mut acc, xp, k, p, &w16);
        q_step::<1>(&mut acc, xp, k, p, &w16);
        q_step::<2>(&mut acc, xp, k, p, &w16);
        q_step::<3>(&mut acc, xp, k, p, &w16);
        p += 16;
    }
    let mut out = [[0.0f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            let mut t = vaddvq_f32(acc[r][c]);
            for q in k16..k {
                t += *xp.add(r * k + q) * *wp.add(c * k + q) as f32;
            }
            out[r][c] = t;
        }
    }
    out
}

/// Activation quantization block, as in llama.cpp's Q8_0. One scale per 32 elements of
/// a row, not one per row: Qwen has a few massive activations (the attention sink,
/// D25) and a per-row scale would crush every other element in that row.
#[cfg(target_arch = "aarch64")]
const ACT_BLOCK: usize = 32;

/// `FOUNDRY_ACTQ=1` opts in (D31); off by default until the quality gates are
/// recorded. Needs the dot-product extension (`sdot`) and the microkernel path.
#[cfg(target_arch = "aarch64")]
fn actq_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("FOUNDRY_ACTQ").is_some()
            && crate::ops::micro_enabled()
            && std::arch::is_aarch64_feature_detected!("dotprod")
    })
}

/// Symmetric per-block int8 quantization of `x [m, k]` (`k % 32 == 0`).
/// Returns `(q [m, k], scales [m, k / 32])`; `scale = max|block| / 127`, and an
/// all-zero block gets scale 1.0 so it round-trips to zeros (same rule as weights).
#[cfg(target_arch = "aarch64")]
pub fn quantize_acts(x: &[f32], m: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    assert!(k.is_multiple_of(ACT_BLOCK) && x.len() == m * k);
    let nb = k / ACT_BLOCK;
    let mut q = vec![0i8; m * k];
    let mut s = vec![0.0f32; m * nb];
    for i in 0..m {
        for b in 0..nb {
            let blk = &x[i * k + b * ACT_BLOCK..i * k + (b + 1) * ACT_BLOCK];
            let max_abs = blk.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            s[i * nb + b] = scale;
            for (t, &v) in blk.iter().enumerate() {
                q[i * k + b * ACT_BLOCK + t] = (v / scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    (q, s)
}

/// 4x4 tiles of the integer kernel; ragged edges use `dot_qq`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn dot_block_qq(
    xq: &[i8],
    xs: &[f32],
    wd: &[i8],
    scales: &[f32],
    m: usize,
    k: usize,
    j_lo: usize,
    j_hi: usize,
    out: &mut [f32],
    out_n: usize,
) {
    const TILE_M: usize = 64;
    let nb = k / ACT_BLOCK;
    let mut i0 = 0;
    while i0 < m {
        let i1 = (i0 + TILE_M).min(m);
        let mut j = j_lo;
        while j < j_hi {
            let jn = 4.min(j_hi - j);
            let mut i = i0;
            while i < i1 {
                let rn = 4.min(i1 - i);
                if rn == 4 && jn == 4 {
                    // SAFETY: dotprod verified by `actq_enabled`; ranges are in bounds
                    // (4 rows of k i8 / nb f32 for x, 4 rows of k i8 for w).
                    let tile = unsafe {
                        micro_qq_4x4(
                            xq[i * k..(i + 4) * k].as_ptr(),
                            xs[i * nb..(i + 4) * nb].as_ptr(),
                            wd[j * k..(j + 4) * k].as_ptr(),
                            k,
                        )
                    };
                    for (r, row) in tile.iter().enumerate() {
                        for (c, &v) in row.iter().enumerate() {
                            out[(i + r) * out_n + (j + c - j_lo)] = v * scales[j + c];
                        }
                    }
                } else {
                    for r in 0..rn {
                        for c in 0..jn {
                            out[(i + r) * out_n + (j + c - j_lo)] = dot_qq(
                                &xq[(i + r) * k..(i + r + 1) * k],
                                &xs[(i + r) * nb..(i + r + 1) * nb],
                                &wd[(j + c) * k..(j + c + 1) * k],
                            ) * scales[j + c];
                        }
                    }
                }
                i += rn;
            }
            j += jn;
        }
        i0 = i1;
    }
}

/// Unscaled (no weight scale) int8 x int8 dot with per-block activation scales.
#[cfg(target_arch = "aarch64")]
fn dot_qq(xq: &[i8], xs: &[f32], wq: &[i8]) -> f32 {
    let mut acc = 0.0f32;
    for (b, &s) in xs.iter().enumerate() {
        let mut isum = 0i32;
        for t in b * ACT_BLOCK..(b + 1) * ACT_BLOCK {
            isum += xq[t] as i32 * wq[t] as i32;
        }
        acc += isum as f32 * s;
    }
    acc
}

/// `acc += dot4(a, b)`: each int32 lane gains the sum of 4 adjacent i8 products.
///
/// `vdotq_s32` is still behind an unstable feature (`stdarch_neon_dotprod`) on stable
/// Rust, so this is the one instruction written as inline asm. The invariant: the CPU
/// must implement the dot-product extension (callers check
/// `is_aarch64_feature_detected!("dotprod")` in `actq_enabled`), and the asm touches
/// only its three vector operands (`pure, nomem, nostack`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot(
    acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    let mut r = acc;
    std::arch::asm!(
        ".arch_extension dotprod",
        "sdot {r:v}.4s, {a:v}.16b, {b:v}.16b",
        r = inout(vreg) r,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack),
    );
    r
}

/// 4 activation rows x 4 weight rows. Per 32-element block: 2 `sdot` per (r, c) into
/// an int32x4, convert, and FMA by the activation block scale into a per-output f32
/// vector; one horizontal add per output at the very end. x vectors (8 registers)
/// stay resident while the 4 weight rows are streamed through.
///
/// # Safety
/// Requires `dotprod`. `xq` points to `4 * k` i8 and `xs` to `4 * k / 32` f32 (rows
/// contiguous), `wq` to `4 * k` i8; `k % 32 == 0`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn micro_qq_4x4(xq: *const i8, xs: *const f32, wq: *const i8, k: usize) -> [[f32; 4]; 4] {
    use std::arch::aarch64::*;
    let nb = k / ACT_BLOCK;
    let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
    for b in 0..nb {
        let off = b * ACT_BLOCK;
        // SAFETY: off + 32 <= k for each of the 4 rows.
        let xa = [
            vld1q_s8(xq.add(off)),
            vld1q_s8(xq.add(k + off)),
            vld1q_s8(xq.add(2 * k + off)),
            vld1q_s8(xq.add(3 * k + off)),
        ];
        let xb = [
            vld1q_s8(xq.add(off + 16)),
            vld1q_s8(xq.add(k + off + 16)),
            vld1q_s8(xq.add(2 * k + off + 16)),
            vld1q_s8(xq.add(3 * k + off + 16)),
        ];
        let sc = [
            *xs.add(b),
            *xs.add(nb + b),
            *xs.add(2 * nb + b),
            *xs.add(3 * nb + b),
        ];
        for c in 0..4 {
            let wa = vld1q_s8(wq.add(c * k + off));
            let wb = vld1q_s8(wq.add(c * k + off + 16));
            for (r, acc_r) in acc.iter_mut().enumerate() {
                let v = sdot(sdot(vdupq_n_s32(0), xa[r], wa), xb[r], wb);
                acc_r[c] = vfmaq_n_f32(acc_r[c], vcvtq_f32_s32(v), sc[r]);
            }
        }
    }
    let mut out = [[0.0f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = vaddvq_f32(acc[r][c]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::linear;

    /// The 4x4 int8 microkernel against an f64 oracle, over ragged m, n, k.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q_microkernel_matches_the_f64_oracle_on_ragged_shapes() {
        let mut seed = 0x1357_9bdfu32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for &(m, n, k) in &[
            (4usize, 4usize, 16usize),
            (4, 4, 3),
            (5, 7, 17),
            (8, 8, 128),
            (9, 6, 129),
            (67, 13, 896),
            (4, 9, 4871),
        ] {
            let x: Vec<f32> = (0..m * k)
                .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            let w: Vec<i8> = (0..n * k)
                .map(|_| ((rnd() % 255) as i32 - 127) as i8)
                .collect();
            let scales: Vec<f32> = (0..n).map(|j| 0.01 + j as f32 * 0.001).collect();
            let mut got = vec![0.0f32; m * n];
            dot_block_q_micro(&x, &w, &scales, m, k, 0, n, &mut got, n);
            for i in 0..m {
                for j in 0..n {
                    let (mut want, mut mag) = (0.0f64, 0.0f64);
                    for t in 0..k {
                        let p = x[i * k + t] as f64 * w[j * k + t] as f64;
                        want += p;
                        mag += p.abs();
                    }
                    want *= scales[j] as f64;
                    mag = (mag * scales[j] as f64).max(1.0);
                    assert!(
                        (got[i * n + j] as f64 - want).abs() <= 2e-5 * mag,
                        "m={m} n={n} k={k} i={i} j={j}: got {}, want {want}",
                        got[i * n + j]
                    );
                }
            }
        }
    }

    /// The integer kernel is exact in the integer part, so against a scalar
    /// reference that does the *same* quantization it differs only by f32 summation
    /// order; and against the f32-activation result it differs by the quantization
    /// error, bounded here loosely (the real quality gate is KL + perplexity, D31).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn qq_kernel_matches_same_quantization_oracle_and_bounds_quant_error() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut seed = 0x2468_ace1u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for &(m, n, k) in &[
            (4usize, 4usize, 32usize),
            (5, 7, 64),
            (9, 6, 96),
            (67, 13, 896),
            (4, 9, 4864),
        ] {
            let mut x: Vec<f32> = (0..m * k)
                .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            x[3] = 40.0; // an outlier, like the attention sink
            let w: Vec<i8> = (0..n * k)
                .map(|_| ((rnd() % 255) as i32 - 127) as i8)
                .collect();
            let scales: Vec<f32> = (0..n).map(|j| 0.01 + j as f32 * 0.001).collect();
            let (xq, xs) = quantize_acts(&x, m, k);
            let mut got = vec![0.0f32; m * n];
            dot_block_qq(&xq, &xs, &w, &scales, m, k, 0, n, &mut got, n);
            let nb = k / ACT_BLOCK;
            for i in 0..m {
                for j in 0..n {
                    let same = dot_qq(
                        &xq[i * k..(i + 1) * k],
                        &xs[i * nb..(i + 1) * nb],
                        &w[j * k..(j + 1) * k],
                    ) * scales[j];
                    let (mut exact, mut mag) = (0.0f64, 0.0f64);
                    for t in 0..k {
                        let p = x[i * k + t] as f64 * w[j * k + t] as f64;
                        exact += p;
                        mag += p.abs();
                    }
                    exact *= scales[j] as f64;
                    mag = (mag * scales[j] as f64).max(1.0);
                    let g = got[i * n + j];
                    assert!(
                        (g - same).abs() <= 1e-5 * mag as f32,
                        "m={m} n={n} k={k} i={i} j={j}: got {g}, same-quant {same}"
                    );
                    assert!(
                        (g as f64 - exact).abs() <= 2e-2 * mag,
                        "m={m} n={n} k={k} i={i} j={j}: got {g}, exact {exact}"
                    );
                }
            }
        }
    }

    #[test]
    fn selected_q_kernel_matches_the_scalar_one() {
        let dot = select_dot_q();
        let mut seed = 0x9e37_79b9u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for k in [1usize, 5, 15, 16, 17, 33, 255, 896, 4871] {
            let x: Vec<f32> = (0..k)
                .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            let w: Vec<i8> = (0..k).map(|_| (rnd() % 256) as u8 as i8).collect();
            let want = dot_q_scalar(&x, &w);
            let got = dot(&x, &w);
            let scale: f32 = x
                .iter()
                .zip(&w)
                .map(|(a, b)| (a * *b as f32).abs())
                .sum::<f32>()
                .max(1.0);
            assert!(
                (got - want).abs() <= 1e-5 * scale,
                "k={k}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn round_trip_error_is_bounded_by_half_a_step() {
        // Every element must land within half a quantization step of the original.
        let rows = 8;
        let cols = 64;
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 211) as f32 - 105.0) / 100.0)
            .collect();
        let w = Tensor::new(data, vec![rows, cols]);

        let q = QTensor::quantize(&w);
        let back = q.dequantize();

        for r in 0..rows {
            let step = q.scales()[r];
            for c in 0..cols {
                let before = w.data()[r * cols + c];
                let after = back.data()[r * cols + c];
                assert!(
                    (before - after).abs() <= step * 0.5 + 1e-6,
                    "row {r} col {c}: {before} -> {after}, step {step}"
                );
            }
        }
    }

    #[test]
    fn scales_are_per_row_so_one_huge_row_cannot_crush_the_others() {
        // Row 0 is tiny, row 1 is enormous. With a single tensor-wide scale, row 0
        // would quantize to all zeros. Per-channel must preserve it.
        let mut data = vec![0.0f32; 8];
        for (c, slot) in data[..4].iter_mut().enumerate() {
            *slot = 0.001 * (c as f32 + 1.0);
        }
        for (c, slot) in data[4..].iter_mut().enumerate() {
            *slot = 1000.0 * (c as f32 + 1.0);
        }
        let w = Tensor::new(data, vec![2, 4]);
        let q = QTensor::quantize(&w);
        let back = q.dequantize();

        assert!(q.scales()[0] < q.scales()[1]);
        // The small row survives with meaningful precision.
        for c in 0..4 {
            let before = w.data()[c];
            let after = back.data()[c];
            let rel = (before - after).abs() / before.abs();
            assert!(rel < 0.01, "small row lost precision: {before} -> {after}");
        }
    }

    #[test]
    fn quantized_linear_approximates_the_f32_one() {
        let m = 3;
        let k = 32;
        let n = 5;
        let x = Tensor::new(
            (0..m * k).map(|i| ((i % 17) as f32 - 8.0) / 8.0).collect(),
            vec![m, k],
        );
        let w = Tensor::new(
            (0..n * k)
                .map(|i| ((i % 23) as f32 - 11.0) / 11.0)
                .collect(),
            vec![n, k],
        );

        let exact = linear(&x, &w, None);
        let q = QTensor::quantize(&w);
        let approx = linear_q(&x, &q, None);

        let err = exact.max_abs_diff(&approx);
        let magnitude = exact.data().iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            err / magnitude < 0.02,
            "relative error {} too large (abs {err}, magnitude {magnitude})",
            err / magnitude
        );
    }

    #[test]
    fn all_zero_rows_do_not_divide_by_zero() {
        let w = Tensor::new(vec![0.0; 8], vec![2, 4]);
        let q = QTensor::quantize(&w);
        let back = q.dequantize();
        assert!(back.data().iter().all(|&v| v == 0.0));
        assert!(q.scales().iter().all(|s| s.is_finite() && *s > 0.0));
    }

    #[test]
    fn size_is_a_quarter_plus_scales() {
        let w = Tensor::new(vec![0.5; 896 * 896], vec![896, 896]);
        let q = QTensor::quantize(&w);
        let f32_bytes = 896 * 896 * 4;
        assert_eq!(q.size_bytes(), 896 * 896 + 896 * 4);
        // Just under 4× smaller — the scales are the overhead.
        let ratio = f32_bytes as f64 / q.size_bytes() as f64;
        assert!(ratio > 3.9 && ratio < 4.0, "ratio was {ratio}");
    }
}
