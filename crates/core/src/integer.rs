//! Matrix products on the integers of Q4_1 weights. Each row's inputs are rounded to 8 bits a block of 32 at a time, each
//! block's products are added as integers, and the sum is scaled into a float32 output. The relaxed SIMD build adds sixteen
//! products in one instruction where the float32 product makes four, at the cost of the inputs' rounding.
//!
//! Every build adds the integers exactly and does the same float32 operations in the same order, without fused
//! multiply-adds, so the native and the relaxed SIMD builds give the same bits. The SIMD build without relaxed SIMD has no
//! instruction that pays for the rounding and multiplies in float32 as `linear::linear_rows` does.
use crate::linear;
use crate::weights::{BLOCK, Weights, half_at};

/// Bytes of a Q4_1 block: the float16 scale and minimum, then 32 values of 4 bits.
const Q4_BYTES: usize = 20;

/// Quads of rows that one tile takes.
const QUADS: usize = 3;

/// Q4_1 weights with their 4-bit values in bytes, [outputs, inputs], and each block's scale and minimum in float32,
/// [outputs, blocks]. The outputs are filled with zeros to a multiple of four.
pub struct Packed {
    inputs: usize,
    outputs: usize,
    blocks: usize,
    values: Vec<u8>,
    scale: Vec<f32>,
    minimum: Vec<f32>,
}

impl Packed {
    /// The matrix w[outputs, inputs] unpacked, if it is Q4_1 and its inputs fill whole blocks.
    pub fn of(w: &Weights, outputs: usize, inputs: usize) -> Option<Packed> {
        let Weights::Q4(raw) = *w else { return None };
        if !inputs.is_multiple_of(BLOCK) {
            return None;
        }
        let blocks = inputs / BLOCK;
        assert!(raw.len() >= outputs * blocks * Q4_BYTES);
        let padded = outputs.next_multiple_of(4);
        let mut p = Packed { inputs, outputs, blocks, values: vec![0; padded * inputs], scale: vec![0.0; padded * blocks],
                             minimum: vec![0.0; padded * blocks] };
        for (k, block) in raw[..outputs * blocks * Q4_BYTES].chunks_exact(Q4_BYTES).enumerate() {
            let values = &mut p.values[k * BLOCK..(k + 1) * BLOCK];
            for (j, &q) in block[4..].iter().enumerate() {
                values[j] = q & 15;
                values[16 + j] = q >> 4;
            }
            p.scale[k] = half_at(block, 0);
            p.minimum[k] = half_at(block, 2);
        }
        Some(p)
    }

    /// x[rows, inputs] · wᵀ + bias.
    pub fn apply(&self, x: &[f32], bias: Option<&[f32]>, rows: usize) -> Vec<f32> {
        assert!(x.len() >= rows * self.inputs);
        let x = Rounded::of(x, rows, self.inputs);
        let mut y = vec![0f32; rows * self.outputs];
        let quads = rows.div_ceil(4);
        let mut q = 0;
        while q < quads {
            let n = (quads - q).min(QUADS);
            for g in 0..self.outputs.div_ceil(4) {
                let mut sums = [[[0f32; 4]; 4]; QUADS];
                for (k, sum) in sums[0].iter_mut().enumerate() {
                    *sum = [bias.map_or(0.0, |b| b.get(4 * g + k).copied().unwrap_or(0.0)); 4];
                }
                for i in 1..QUADS {
                    sums[i] = sums[0];
                }
                match n {
                    3 => self.tile::<3>(&x, q, g, &mut sums),
                    2 => self.tile::<2>(&x, q, g, &mut sums),
                    _ => self.tile::<1>(&x, q, g, &mut sums),
                }
                for (i, sum) in sums[..n].iter().enumerate() {
                    for l in 0..(rows - 4 * (q + i)).min(4) {
                        for k in 0..(self.outputs - 4 * g).min(4) {
                            y[(4 * (q + i) + l) * self.outputs + 4 * g + k] = sum[k][l];
                        }
                    }
                }
            }
            q += n;
        }
        y
    }

    /// sums[i][k][l] += output 4g + k of row 4(q + i) + l, for the N quads of rows from q.
    #[cfg(not(all(target_arch = "wasm32", target_feature = "relaxed-simd")))]
    fn tile<const N: usize>(&self, x: &Rounded, q: usize, g: usize, sums: &mut [[[f32; 4]; 4]; QUADS]) {
        for (i, sums) in sums[..N].iter_mut().enumerate() {
            for b in 0..self.blocks {
                let s = ((q + i) * self.blocks + b) * 4;
                let at = ((q + i) * self.inputs / 4 + b * 8) * 16;
                // [group h][row l][byte t]
                let xs: &[i8; 128] = x.values[at..at + 128].try_into().unwrap();
                for (k, sum) in sums.iter_mut().enumerate() {
                    let o = 4 * g + k;
                    let w: &[u8; BLOCK] = self.values[o * self.inputs + b * BLOCK..o * self.inputs + (b + 1) * BLOCK].try_into().unwrap();
                    for (l, sum) in sum.iter_mut().enumerate() {
                        let mut p = 0i32;
                        for h in 0..8 {
                            for t in 0..4 {
                                p += i32::from(xs[16 * h + 4 * l + t]) * i32::from(w[4 * h + t]);
                            }
                        }
                        *sum += x.scale[s + l] * self.scale[o * self.blocks + b] * p as f32;
                        *sum += self.minimum[o * self.blocks + b] * x.sum[s + l];
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    fn tile<const N: usize>(&self, x: &Rounded, q: usize, g: usize, sums: &mut [[[f32; 4]; 4]; QUADS]) {
        use core::arch::wasm32::*;
        unsafe {
            let mut acc: [[v128; 4]; N] = std::array::from_fn(|i| std::array::from_fn(|k| v128_load(sums[i][k].as_ptr().cast())));
            let groups = self.inputs / 4;
            let xp: [*const i8; N] = std::array::from_fn(|i| x.values.as_ptr().add((q + i) * groups * 16));
            let wp: [*const u8; 4] = std::array::from_fn(|k| self.values.as_ptr().add((4 * g + k) * self.inputs));
            for b in 0..self.blocks {
                let mut p = [[i32x4_splat(0); 4]; N];
                for h in 8 * b..8 * b + 8 {
                    let a: [v128; N] = std::array::from_fn(|i| v128_load(xp[i].add(16 * h).cast()));
                    for k in 0..4 {
                        let w = v128_load32_splat(wp[k].add(4 * h).cast());
                        for i in 0..N {
                            p[i][k] = i32x4_relaxed_dot_i8x16_i7x16_add(a[i], w, p[i][k]);
                        }
                    }
                }
                for k in 0..4 {
                    let o = (4 * g + k) * self.blocks + b;
                    let (scale, minimum) = (f32x4_splat(self.scale[o]), f32x4_splat(self.minimum[o]));
                    for i in 0..N {
                        let s = ((q + i) * self.blocks + b) * 4;
                        let (xs, sum) = (v128_load(x.scale.as_ptr().add(s).cast()), v128_load(x.sum.as_ptr().add(s).cast()));
                        acc[i][k] = f32x4_add(acc[i][k], f32x4_mul(f32x4_mul(xs, scale), f32x4_convert_i32x4(p[i][k])));
                        acc[i][k] = f32x4_add(acc[i][k], f32x4_mul(minimum, sum));
                    }
                }
            }
            for i in 0..N {
                for k in 0..4 {
                    v128_store(sums[i][k].as_mut_ptr().cast(), acc[i][k]);
                }
            }
        }
    }
}

/// A matrix with the integer product where its storage allows it, and `linear::linear_rows` elsewhere.
pub struct Matrix<'a> {
    pub w: Weights<'a>,
    packed: Option<Packed>,
}

impl<'a> Matrix<'a> {
    /// A matrix that always multiplies in float32, for one that is used rarely or never.
    pub fn plain(w: Weights<'a>) -> Self {
        Matrix { w, packed: None }
    }

    pub fn new(w: Weights<'a>, outputs: usize, inputs: usize) -> Self {
        let packed = if cfg!(target_arch = "wasm32") && !cfg!(target_feature = "relaxed-simd") { None } else { Packed::of(&w, outputs, inputs) };
        Matrix { w, packed }
    }

    pub fn apply(&self, x: &[f32], bias: Option<&[f32]>, rows: usize, inputs: usize, outputs: usize) -> Vec<f32> {
        match &self.packed {
            Some(p) => p.apply(x, bias, rows),
            None => linear::linear_rows(x, &self.w, bias, rows, inputs, outputs),
        }
    }
}

/// The rows' inputs rounded to 8 bits a block at a time: value · scale, with the scale the block's largest magnitude / 127.
/// Four rows go together: values [rows / 4][inputs / 4][4 rows][4 inputs], scale and sum [rows / 4][blocks][4 rows], the
/// rows past the last filled with zeros.
struct Rounded {
    values: Vec<i8>,
    scale: Vec<f32>,
    /// The sum of each block's inputs as they were, which the weights' minimum multiplies.
    sum: Vec<f32>,
}

impl Rounded {
    fn of(x: &[f32], rows: usize, inputs: usize) -> Self {
        let (blocks, padded) = (inputs / BLOCK, rows.next_multiple_of(4));
        let mut r = Rounded { values: vec![0; padded * inputs], scale: vec![0.0; padded * blocks], sum: vec![0.0; padded * blocks] };
        for row in 0..rows {
            let (q, l) = (row / 4, row % 4);
            for b in 0..blocks {
                let block: &[f32; BLOCK] = x[row * inputs + b * BLOCK..row * inputs + (b + 1) * BLOCK].try_into().unwrap();
                // Byte t of group h of the block, among the four rows' groups.
                let at = |h: usize| ((q * inputs / 4 + b * 8 + h) * 4 + l) * 4;
                let (scale, sum) = round(block, &mut r.values, at);
                r.scale[(q * blocks + b) * 4 + l] = scale;
                r.sum[(q * blocks + b) * 4 + l] = sum;
            }
        }
        r
    }
}

/// Rounds a block into the 4-byte groups out[at(h)..at(h) + 4] and gives its scale and the sum of its values, added in four
/// lanes of eight values each (lane j takes values j, j + 4, ...) and then (lane 0 + lane 1) + (lane 2 + lane 3).
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn round(block: &[f32; BLOCK], out: &mut [i8], at: impl Fn(usize) -> usize) -> (f32, f32) {
    let largest = block.iter().fold(0f32, |m, v| m.max(v.abs()));
    let inverse = if largest > 0.0 { 127.0 / largest } else { 0.0 };
    for h in 0..8 {
        for t in 0..4 {
            out[at(h) + t] = (block[4 * h + t] * inverse).round_ties_even() as i8;
        }
    }
    let mut lanes = [0f32; 4];
    for (j, lane) in lanes.iter_mut().enumerate() {
        *lane = block[j];
        for h in 1..8 {
            *lane += block[4 * h + j];
        }
    }
    (largest / 127.0, (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn round(block: &[f32; BLOCK], out: &mut [i8], at: impl Fn(usize) -> usize) -> (f32, f32) {
    use core::arch::wasm32::*;
    unsafe {
        let v: [v128; 8] = std::array::from_fn(|h| v128_load(block.as_ptr().add(4 * h).cast()));
        let mut most = f32x4_abs(v[0]);
        let mut lanes = v[0];
        for h in 1..8 {
            most = f32x4_max(most, f32x4_abs(v[h]));
            lanes = f32x4_add(lanes, v[h]);
        }
        let largest = f32x4_extract_lane::<0>(most).max(f32x4_extract_lane::<1>(most))
            .max(f32x4_extract_lane::<2>(most).max(f32x4_extract_lane::<3>(most)));
        let inverse = f32x4_splat(if largest > 0.0 { 127.0 / largest } else { 0.0 });
        let q: [v128; 8] = std::array::from_fn(|h| i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v[h], inverse))));
        let low = i8x16_narrow_i16x8(i16x8_narrow_i32x4(q[0], q[1]), i16x8_narrow_i32x4(q[2], q[3]));
        let high = i8x16_narrow_i16x8(i16x8_narrow_i32x4(q[4], q[5]), i16x8_narrow_i32x4(q[6], q[7]));
        let p = out.as_mut_ptr();
        assert!(at(7) + 4 <= out.len());
        v128_store32_lane::<0>(low, p.add(at(0)).cast());
        v128_store32_lane::<1>(low, p.add(at(1)).cast());
        v128_store32_lane::<2>(low, p.add(at(2)).cast());
        v128_store32_lane::<3>(low, p.add(at(3)).cast());
        v128_store32_lane::<0>(high, p.add(at(4)).cast());
        v128_store32_lane::<1>(high, p.add(at(5)).cast());
        v128_store32_lane::<2>(high, p.add(at(6)).cast());
        v128_store32_lane::<3>(high, p.add(at(7)).cast());
        let sum = (f32x4_extract_lane::<0>(lanes) + f32x4_extract_lane::<1>(lanes))
            + (f32x4_extract_lane::<2>(lanes) + f32x4_extract_lane::<3>(lanes));
        (largest / 127.0, sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The packed product must add each block's integer products exactly: on inputs that round to themselves it gives what
    /// the expanded weights give, up to float32 rounding.
    #[test]
    fn packed_product_matches_the_expanded_weights() {
        let (outputs, inputs) = (7, 64);
        let mut raw = Vec::new();
        for o in 0..outputs * inputs / BLOCK {
            raw.extend_from_slice(&[0x00, 0x34, 0x00, if o % 2 == 0 { 0xbc } else { 0x3c }]);
            raw.extend((0..16u8).map(|j| j.wrapping_mul(7).wrapping_add(o as u8)));
        }
        let w = Weights::Q4(&raw);
        let bias: Vec<f32> = (0..outputs).map(|o| o as f32 * 0.5).collect();
        for rows in [1, 3, 4, 9] {
            let x: Vec<f32> = (0..rows * inputs).map(|i| if i % BLOCK == 0 { 1.0 } else { ((i * 13 % 255) as f32 - 127.0) / 127.0 }).collect();
            let got = Packed::of(&w, outputs, inputs).unwrap().apply(&x, Some(&bias), rows);
            let want = linear::linear_rows(&x, &w, Some(&bias), rows, inputs, outputs);
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-4 * b.abs().max(1.0), "{rows} rows: {a} against {b}");
            }
        }
    }
}
