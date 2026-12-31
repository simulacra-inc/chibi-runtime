//! Matrix products on the integers of Q8_0 weights, read where the file stores them. Each row's inputs are rounded to 14
//! bits in blocks of 32, between the block's least and greatest value; a block's products are added as integers and
//! scaled into a float32 output. Every build adds the same integers and does the same float32 operations in the same
//! order, so all give the same bits.
//!
//! With relaxed SIMD the 14 bits are multiplied as two halves of 7 bits and no sign, all that its sum of four products
//! defines for its second factor. 7 bits alone doubled the encoder's error (chibi-asr-v2's earlier port, 2026-12-30).
//!
//! Four rows go together, one in each lane. One or two alone, as a model that streams two speakers has, would leave half
//! the lanes empty, so there the lanes are four outputs.
use crate::lanes::Lanes;
use crate::weights::half;

pub const BLOCK: usize = 32;
/// Bytes of a Q8_0 block: a float16 scale, then the values.
const STORED: usize = 34;
/// Quads of rows that one tile takes.
const QUADS: usize = 3;
/// The greatest rounded input.
const FINEST: f32 = 16383.0;

/// Q8_0 weights [outputs, inputs] with whole blocks along the inputs.
pub struct Eight<'a> {
    raw: &'a [u8],
    inputs: usize,
    outputs: usize,
    blocks: usize,
    /// [outputs / 4 rounded up][blocks]: the scale of each of four outputs' blocks, then the sum of the block's weights.
    scales: Vec<[[f32; 4]; 2]>,
}

/// A block of four rows, rounded: 16 vectors, each with 4 bytes of every row, which are 2 inputs or, with relaxed SIMD, the
/// upper halves of 4 inputs in the first 8 and their lower halves in the others.
#[repr(align(16))]
#[derive(Clone)]
struct Quad([[[u8; 4]; 4]; 16]);

/// A block of one row, rounded: the 4 vectors of which each lane of a Quad has one group of 4 bytes.
#[repr(align(16))]
#[derive(Clone)]
struct Row([[[u8; 4]; 4]; 4]);

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
type Vector = core::arch::wasm32::v128;
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
type Vector = [[u8; 4]; 4];

/// x ≈ low + scale · rounded, for quads of rows, [rows / 4 rounded up][blocks]. The rows past the last are zeros.
struct Rounded {
    values: Vec<Quad>,
    ranges: Vec<[[f32; 4]; 2]>,
}

impl<'a> Eight<'a> {
    pub fn new(raw: &'a [u8], outputs: usize, inputs: usize) -> Self {
        let blocks = inputs / BLOCK;
        assert!(inputs.is_multiple_of(BLOCK) && raw.len() == outputs * blocks * STORED);
        let mut scales = vec![[[0f32; 4]; 2]; outputs.div_ceil(4) * blocks];
        for (at, block) in raw.as_chunks::<STORED>().0.iter().enumerate() {
            let (o, b) = (at / blocks, at % blocks);
            let scale = half(u16::from_le_bytes([block[0], block[1]]));
            let sum: i32 = block[2..].iter().map(|v| i32::from(*v as i8)).sum();
            let [scales, sums] = &mut scales[o / 4 * blocks + b];
            (scales[o % 4], sums[o % 4]) = (scale, scale * sum as f32);
        }
        Eight { raw, inputs, outputs, blocks, scales }
    }

    /// x[rows, inputs] · wᵀ + bias.
    pub fn apply(&self, x: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
        assert!(x.len().is_multiple_of(self.inputs) && bias.is_none_or(|b| b.len() == self.outputs));
        let rows = x.len() / self.inputs;
        match rows {
            1 => return self.few::<1>(x, bias),
            2 => return self.few::<2>(x, bias),
            _ => {}
        }
        let x = Rounded::of(x, self.inputs);
        let mut y = vec![0f32; rows * self.outputs];
        let quads = rows.div_ceil(4);
        for q in (0..quads).step_by(QUADS) {
            for g in 0..self.outputs.div_ceil(4) {
                let start = first(bias, g);
                let sums = match quads - q {
                    1 => self.tile::<1>(&x, q, g, start),
                    2 => self.tile::<2>(&x, q, g, start),
                    _ => self.tile::<3>(&x, q, g, start),
                };
                for (row, y) in y[4 * q * self.outputs..].chunks_mut(self.outputs).take(4 * QUADS).enumerate() {
                    for (k, y) in y[4 * g..].iter_mut().take(4).enumerate() {
                        *y = sums[row / 4][k][row % 4];
                    }
                }
            }
        }
        y
    }

    /// `apply` of R rows, with the same integers and the same float32 operations in the same order.
    fn few<const R: usize>(&self, x: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
        let (mut values, mut ranges) = (vec![Row([[[0; 4]; 4]; 4]); R * self.blocks], vec![(0f32, 0f32); R * self.blocks]);
        for ((x, to), range) in x.as_chunks::<BLOCK>().0.iter().zip(&mut values).zip(&mut ranges) {
            *range = round(x, |h, v| to.store(h, v));
        }
        let mut y = vec![0f32; R * self.outputs];
        for g in 0..self.outputs.div_ceil(4) {
            let (w, scales) = (self.four(g), &self.scales[g * self.blocks..][..self.blocks]);
            let mut acc = [unsafe { Lanes::load(first(bias, g).as_ptr()) }; R];
            for (b, [scale, sum]) in scales.iter().enumerate() {
                let p = sums::<R>(std::array::from_fn(|r| &values[r * self.blocks + b]), block(w, b));
                let [scale, sum] = [scale, sum].map(|v| unsafe { Lanes::load(v.as_ptr()) });
                for r in 0..R {
                    let (row, low) = ranges[r * self.blocks + b];
                    acc[r] = acc[r].plus(Lanes::splat(row).times(scale).times(p[r])).plus(Lanes::splat(low).times(sum));
                }
            }
            for (y, acc) in y.chunks_exact_mut(self.outputs).zip(acc) {
                y[4 * g..].iter_mut().zip(acc.array()).for_each(|(y, v)| *y = v);
            }
        }
        y
    }

    /// The bytes of outputs 4g to 4g + 3, the last output standing in for those past it.
    #[inline(always)]
    fn four(&self, g: usize) -> [&[u8]; 4] {
        let size = self.blocks * STORED;
        std::array::from_fn(|k| &self.raw[(4 * g + k).min(self.outputs - 1) * size..][..size])
    }

    /// [quad][output][row] for the N quads of rows from q and the outputs from 4g.
    #[inline(always)]
    fn tile<const N: usize>(&self, x: &Rounded, q: usize, g: usize, start: [f32; 4]) -> [[[f32; 4]; 4]; QUADS] {
        let w = self.four(g);
        let scales = &self.scales[g * self.blocks..][..self.blocks];
        let values: [&[Quad]; N] = std::array::from_fn(|i| &x.values[(q + i) * self.blocks..][..self.blocks]);
        let ranges: [&[[[f32; 4]; 2]]; N] = std::array::from_fn(|i| &x.ranges[(q + i) * self.blocks..][..self.blocks]);
        let mut acc: [[Lanes; 4]; N] = [start.map(Lanes::splat); N];
        for (b, [scale, sum]) in scales.iter().enumerate() {
            let p = products::<N>(std::array::from_fn(|i| &values[i][b]), block(w, b));
            for i in 0..N {
                let [rows, low] = ranges[i][b].map(|v| unsafe { Lanes::load(v.as_ptr()) });
                for k in 0..4 {
                    let whole = rows.times(Lanes::splat(scale[k])).times(p[i][k]);
                    acc[i][k] = acc[i][k].plus(whole).plus(low.times(Lanes::splat(sum[k])));
                }
            }
        }
        std::array::from_fn(|i| if i < N { acc[i].map(Lanes::array) } else { [[0.0; 4]; 4] })
    }
}

/// The bias of outputs 4g to 4g + 3, zero where there is none.
fn first(bias: Option<&[f32]>, g: usize) -> [f32; 4] {
    std::array::from_fn(|k| bias.and_then(|b| b.get(4 * g + k)).copied().unwrap_or(0.0))
}

/// The values of block b of four outputs.
#[inline(always)]
fn block(w: [&[u8]; 4], b: usize) -> [&[i8; BLOCK]; 4] {
    w.map(|w| unsafe { &*w[b * STORED + 2..][..BLOCK].as_ptr().cast() })
}

/// The whole numbers Σ_i x[i] · w[i] over a block: [quad][output][row].
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn products<const N: usize>(x: [&Quad; N], w: [&[i8; BLOCK]; 4]) -> [[Lanes; 4]; N] {
    use core::arch::wasm32::*;
    let mut p = [[i32x4_splat(0); 4]; N];
    for part in 0..4 {
        // The 16 or 8 weights that this part's 4 vectors of inputs meet, their lanes of 32 bits one vector each.
        #[cfg(target_feature = "relaxed-simd")]
        let w: [v128; 4] = w.map(|w| unsafe { v128_load(w.as_ptr().add(part % 2 * 16).cast()) });
        #[cfg(not(target_feature = "relaxed-simd"))]
        let w: [v128; 4] = w.map(|w| unsafe { i16x8_load_extend_i8x8(w.as_ptr().add(part * 8)) });
        #[cfg(target_feature = "relaxed-simd")]
        if part == 2 {
            p = p.map(|p| p.map(|p| i32x4_shl(p, 7)));
        }
        for t in 0..4 {
            let x: [v128; N] = std::array::from_fn(|i| unsafe { v128_load(x[i].0[4 * part + t].as_ptr().cast()) });
            for k in 0..4 {
                let w = match t {
                    0 => i32x4_shuffle::<0, 0, 0, 0>(w[k], w[k]),
                    1 => i32x4_shuffle::<1, 1, 1, 1>(w[k], w[k]),
                    2 => i32x4_shuffle::<2, 2, 2, 2>(w[k], w[k]),
                    _ => i32x4_shuffle::<3, 3, 3, 3>(w[k], w[k]),
                };
                for i in 0..N {
                    #[cfg(target_feature = "relaxed-simd")]
                    {
                        p[i][k] = i32x4_relaxed_dot_i8x16_i7x16_add(w, x[i], p[i][k]);
                    }
                    #[cfg(not(target_feature = "relaxed-simd"))]
                    {
                        p[i][k] = i32x4_add(p[i][k], i32x4_dot_i16x8(w, x[i]));
                    }
                }
            }
        }
    }
    p.map(|p| p.map(|p| Lanes(f32x4_convert_i32x4(p))))
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn products<const N: usize>(x: [&Quad; N], w: [&[i8; BLOCK]; 4]) -> [[Lanes; 4]; N] {
    x.map(|x| w.map(|w| {
        let mut p = [0i32; 4];
        for (x, w) in x.0.iter().zip(w.as_chunks::<2>().0) {
            for (p, x) in p.iter_mut().zip(x) {
                *p += i32::from(u16::from_le_bytes([x[0], x[1]])) * i32::from(w[0]) + i32::from(u16::from_le_bytes([x[2], x[3]])) * i32::from(w[1]);
            }
        }
        Lanes(p.map(|p| p as f32))
    }))
}

/// The whole numbers Σ_i x[i] · w[i] over a block: [row][output].
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn sums<const R: usize>(x: [&Row; R], w: [&[i8; BLOCK]; 4]) -> [Lanes; R] {
    use core::arch::wasm32::*;
    // Two neighbours of a, then two of b, added.
    let pairs = |a: v128, b: v128| i32x4_add(i32x4_shuffle::<0, 2, 4, 6>(a, b), i32x4_shuffle::<1, 3, 5, 7>(a, b));
    #[cfg(target_feature = "relaxed-simd")]
    let w: [[v128; 2]; 4] = w.map(|w| std::array::from_fn(|h| unsafe { v128_load(w.as_ptr().add(16 * h).cast()) }));
    #[cfg(not(target_feature = "relaxed-simd"))]
    let w: [[v128; 4]; 4] = w.map(|w| std::array::from_fn(|h| unsafe { i16x8_load_extend_i8x8(w.as_ptr().add(8 * h)) }));
    x.map(|x| {
        let x: [v128; 4] = std::array::from_fn(|h| unsafe { v128_load(x.0[h].as_ptr().cast()) });
        #[cfg(target_feature = "relaxed-simd")]
        let p = w.map(|w| {
            let upper = i32x4_relaxed_dot_i8x16_i7x16_add(w[1], x[1], i32x4_relaxed_dot_i8x16_i7x16_add(w[0], x[0], i32x4_splat(0)));
            i32x4_relaxed_dot_i8x16_i7x16_add(w[1], x[3], i32x4_relaxed_dot_i8x16_i7x16_add(w[0], x[2], i32x4_shl(upper, 7)))
        });
        #[cfg(not(target_feature = "relaxed-simd"))]
        let p = w.map(|w| {
            let p: [v128; 4] = std::array::from_fn(|h| i32x4_dot_i16x8(w[h], x[h]));
            i32x4_add(i32x4_add(p[0], p[1]), i32x4_add(p[2], p[3]))
        });
        Lanes(f32x4_convert_i32x4(pairs(pairs(p[0], p[1]), pairs(p[2], p[3]))))
    })
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn sums<const R: usize>(x: [&Row; R], w: [&[i8; BLOCK]; 4]) -> [Lanes; R] {
    x.map(|x| Lanes(w.map(|w| {
        let x = x.0.as_flattened().as_flattened().as_chunks::<2>().0;
        x.iter().zip(w).map(|(x, w)| i32::from(u16::from_le_bytes(*x)) * i32::from(*w)).sum::<i32>() as f32
    })))
}

impl Row {
    #[inline(always)]
    fn store(&mut self, h: usize, v: Vector) {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            core::arch::wasm32::v128_store(self.0[h].as_mut_ptr().cast(), v);
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            self.0[h] = v;
        }
    }
}

impl Quad {
    /// Vector h of a row's block goes, a group to a vector, to the row's lane.
    #[inline(always)]
    fn store(&mut self, row: usize, h: usize, v: Vector) {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            use core::arch::wasm32::*;
            let mut at = |t: usize| self.0[4 * h + t][row].as_mut_ptr().cast();
            v128_store32_lane::<0>(v, at(0));
            v128_store32_lane::<1>(v, at(1));
            v128_store32_lane::<2>(v, at(2));
            v128_store32_lane::<3>(v, at(3));
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for (t, group) in v.into_iter().enumerate() {
            self.0[4 * h + t][row] = group;
        }
    }
}

impl Rounded {
    fn of(x: &[f32], inputs: usize) -> Self {
        let quads = (x.len() / inputs).div_ceil(4);
        let blocks = inputs / BLOCK;
        let mut r = Rounded { values: vec![Quad([[[0; 4]; 4]; 16]); quads * blocks], ranges: vec![[[0.0; 4]; 2]; quads * blocks] };
        for (row, x) in x.chunks_exact(inputs).enumerate() {
            for (b, x) in x.as_chunks::<BLOCK>().0.iter().enumerate() {
                let at = row / 4 * blocks + b;
                let [scales, lows] = &mut r.ranges[at];
                (scales[row % 4], lows[row % 4]) = round(x, |h, v| r.values[at].store(row % 4, h, v));
            }
        }
        r
    }
}

/// Rounds a block of one row, hands its 4 vectors to `put` with their numbers, and gives the scale and the least value.
#[inline(always)]
fn round(x: &[f32; BLOCK], mut put: impl FnMut(usize, Vector)) -> (f32, f32) {
    let x: [Lanes; BLOCK / 4] = std::array::from_fn(|v| unsafe { Lanes::load(x.as_ptr().add(4 * v)) });
    let (mut low, mut high) = (x[0], x[0]);
    for v in &x[1..] {
        low = low.least(*v);
        high = high.most(*v);
    }
    // Not f32::min and f32::max, which wasm calls as functions.
    let low = low.array().into_iter().fold(f32::INFINITY, |a, b| if b < a { b } else { a });
    let range = high.array().into_iter().fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a }) - low;
    if range <= 0.0 {
        // Where they go already holds zeros.
        return (0.0, low);
    }
    let (from, inverse, nearest) = (Lanes::splat(low), Lanes::splat(FINEST / range), Lanes::splat(0.5));
    let whole = x.map(|v| v.minus(from).times(inverse).plus(nearest));
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let v = whole.map(|v| i32x4_trunc_sat_f32x4(v.0));
        let pairs: [v128; 4] = std::array::from_fn(|h| i16x8_narrow_i32x4(v[2 * h], v[2 * h + 1]));
        #[cfg(target_feature = "relaxed-simd")]
        let pairs = {
            let (upper, lower) = (pairs.map(|v| u16x8_shr(v, 7)), pairs.map(|v| v128_and(v, i16x8_splat(127))));
            [u8x16_narrow_i16x8(upper[0], upper[1]), u8x16_narrow_i16x8(upper[2], upper[3]),
             u8x16_narrow_i16x8(lower[0], lower[1]), u8x16_narrow_i16x8(lower[2], lower[3])]
        };
        pairs.into_iter().enumerate().for_each(|(h, v)| put(h, v));
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for (h, v) in whole.as_chunks::<2>().0.iter().enumerate() {
        put(h, std::array::from_fn(|t| {
            let [a, b] = [2 * t, 2 * t + 1].map(|i| (v[i / 4].0[i % 4] as u16).to_le_bytes());
            [a[0], a[1], b[0], b[1]]
        }));
    }
    (range / FINEST, low)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::Weights;

    /// Inputs that 14 bits hold exactly give the products of the stored weights, whatever the number of rows and outputs.
    #[test]
    fn products_match_the_plain_sums() {
        let value = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 504.0;
        for (inputs, outputs) in [(32, 8), (96, 21), (288, 3)] {
            let raw: Vec<u8> = (0..outputs * inputs / BLOCK).flat_map(|b| {
                // A float16 scale of 1/64 or 1/32, then the extremes and others.
                let scale = [0x00u8, if b % 2 == 0 { 0x24 } else { 0x28 }];
                scale.into_iter().chain((0..BLOCK).map(move |i| match i { 0 => -128i8, 1 => 127, _ => (value(b * 40 + i) * 127.0) as i8 } as u8))
            }).collect();
            let mut w = vec![0f32; outputs * inputs];
            Weights::Q8(&raw).values(0, outputs * inputs, &mut w);
            let bias: Vec<f32> = (0..outputs).map(|o| value(o + 5)).collect();
            for rows in [1, 2, 4, 7, 13, 30] {
                let x: Vec<f32> = (0..rows * inputs).map(|i| match i % BLOCK {
                    0 => -1.5,
                    1 => 16383.0 / 4096.0 - 1.5,
                    _ => ((i * 7919) % 16384) as f32 / 4096.0 - 1.5,
                }).collect();
                let y = Eight::new(&raw, outputs, inputs).apply(&x, Some(&bias));
                // A row alone goes another way than one among many, to the same bits.
                let alone: Vec<f32> = x.chunks_exact(inputs).flat_map(|x| Eight::new(&raw, outputs, inputs).apply(x, Some(&bias))).collect();
                assert!(y.iter().zip(&alone).all(|(a, b)| a.to_bits() == b.to_bits()), "{inputs} -> {outputs}, {rows} rows");
                for r in 0..rows {
                    for o in 0..outputs {
                        let want: f64 = f64::from(bias[o]) + (0..inputs).map(|i| f64::from(x[r * inputs + i]) * f64::from(w[o * inputs + i])).sum::<f64>();
                        assert!((f64::from(y[r * outputs + o]) - want).abs() < 1e-3, "{inputs} -> {outputs}, row {r} of {rows}, output {o}");
                    }
                }
            }
        }
    }
}
