//! ALiBi attention of each of two speakers to the last steps of one of them. The keys and values of the window are 16-bit
//! integers: in float32 the three models' would be 32 MB, all of which every step reads.
use chibi_core::gguf::Gguf;
use chibi_core::layer::Linear;
use chibi_core::ops;

use crate::encoder::WIDTH;

pub const HEADS: usize = 4;
const EACH: usize = WIDTH / HEADS;
/// Less than this of a value changes a float32 sum of the window by less than its rounding does.
const LEAST: f32 = 1.0 / (1u32 << 27) as f32;

/// One head's part of a query, key or value, times a scale that makes the most of 16 bits.
type Part = [i16; EACH];

/// The rounded part and what one of its units is worth.
fn rounded(x: &[f32]) -> (Part, f32) {
    let x: &[f32; EACH] = x.try_into().unwrap();
    let most = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    if most == 0.0 {
        return ([0; EACH], 0.0);
    }
    // Two parts of a length up to sqrt(2^31) have a product that fits in 32 bits, and so has each sum on the way.
    let scale = (32767.0 / most).min(46300.0 / ops::dot(x, x).sqrt());
    (std::array::from_fn(|i| (x[i] * scale).round_ties_even() as i16), 1.0 / scale)
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn product(a: &Part, b: &Part) -> i32 {
    a.iter().zip(b).map(|(a, b)| i32::from(*a) * i32::from(*b)).sum()
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn product(a: &Part, b: &Part) -> i32 {
    use core::arch::wasm32::*;
    let mut sum = i32x4_splat(0);
    for (a, b) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        sum = i32x4_add(sum, unsafe { i32x4_dot_i16x8(v128_load(a.as_ptr().cast()), v128_load(b.as_ptr().cast())) });
    }
    let sum = i32x4_add(sum, i64x2_shuffle::<1, 0>(sum, sum));
    i32x4_extract_lane::<0>(sum).wrapping_add(i32x4_extract_lane::<1>(sum))
}

/// The keys and values of one speaker's last steps, [HEADS][window], the step t at t % window.
pub struct Past {
    keys: Vec<Part>,
    key_units: Vec<f32>,
    values: Vec<Part>,
    value_units: Vec<f32>,
}

impl Past {
    pub fn new(window: usize) -> Self {
        let n = HEADS * window;
        Past { keys: vec![[0; EACH]; n], key_units: vec![0.0; n], values: vec![[0; EACH]; n], value_units: vec![0.0; n] }
    }
}

pub struct Attention<'a> {
    query: Linear<'a>,
    key: Linear<'a>,
    value: Linear<'a>,
    out: Linear<'a>,
    window: usize,
}

impl<'a> Attention<'a> {
    pub fn read(g: &Gguf<'a>, name: &str, window: usize) -> Result<Self, String> {
        let part = |p: &str| Linear::without_bias(g, &format!("{name}.{p}"), WIDTH, WIDTH);
        Ok(Attention { query: part("query")?, key: part("key")?, value: part("value")?, out: part("proj")?, window })
    }

    /// What each speaker asks and what it reads, both [2 speakers, WIDTH], at step t.
    pub fn run(&self, asks: &[f32], source: &[f32], past: &mut [Past; 2], t: usize) -> Vec<f32> {
        let (q, k, v) = (self.query.apply(asks), self.key.apply(source), self.value.apply(source));
        let (slot, filled) = (t % self.window, (t + 1).min(self.window));
        let mut y = vec![0f32; 2 * WIDTH];
        let mut scores = vec![0f32; filled];
        for (c, past) in past.iter_mut().enumerate() {
            for h in 0..HEADS {
                let part = c * WIDTH + h * EACH..c * WIDTH + (h + 1) * EACH;
                let row = h * self.window;
                (past.keys[row + slot], past.key_units[row + slot]) = rounded(&k[part.clone()]);
                (past.values[row + slot], past.value_units[row + slot]) = rounded(&v[part.clone()]);
                let (query, unit) = rounded(&q[part.clone()]);
                // The scale is by the width of all heads together, as the models were trained.
                let unit = unit / (WIDTH as f32).sqrt();
                let slope = 0.25f32.powi(h as i32 + 1);
                let read = row..row + filled;
                for (s, ((score, key), key_unit)) in scores.iter_mut().zip(&past.keys[read.clone()]).zip(&past.key_units[read.clone()]).enumerate() {
                    let age = if s <= slot { slot - s } else { slot + self.window - s };
                    *score = product(&query, key) as f32 * (unit * key_unit) - slope * age as f32;
                }
                ops::softmax(&mut scores, 1.0);
                let sum: &mut [f32; EACH] = (&mut y[part]).try_into().unwrap();
                for ((weight, value), unit) in scores.iter().zip(&past.values[read.clone()]).zip(&past.value_units[read]) {
                    if *weight > LEAST {
                        let weight = weight * unit;
                        for j in 0..EACH {
                            sum[j] += weight * f32::from(value[j]);
                        }
                    }
                }
            }
        }
        self.out.apply(&y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_of_rounded_parts_are_those_of_the_values() {
        // One value, equal values and values of many sizes: the first is bounded by the largest, the second by the length.
        let one = |i: usize| if i == 5 { 3.0 } else { 0.0 };
        let equal = |_: usize| -0.7f32;
        let mixed = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 50.0;
        let parts = [one, equal, mixed].map(|f| -> [f32; EACH] { std::array::from_fn(f) });
        for a in &parts {
            for b in &parts {
                let ((x, unit_x), (y, unit_y)) = (rounded(a), rounded(b));
                let exact: i64 = x.iter().zip(&y).map(|(a, b)| i64::from(*a) * i64::from(*b)).sum();
                assert_eq!(i64::from(product(&x, &y)), exact, "the sum overflows");
                let (got, want) = (exact as f32 * unit_x * unit_y, ops::dot(a, b));
                let size = (ops::dot(a, a) * ops::dot(b, b)).sqrt();
                // Rounding moves a part by up to 4 of its units, and its length is 32767 of them or more.
                assert!((got - want).abs() < 2.5e-4 * size, "{got} for {want}");
            }
        }
        assert_eq!(rounded(&[0.0; EACH]), ([0; EACH], 0.0));
    }
}
