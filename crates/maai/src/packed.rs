//! A matrix expanded once to float32 and kept in tiles of 16 outputs, for the encoder: its weights are float16, whose
//! expansion at every product would cost more than the products of the few rows it has at a time.
use chibi_core::gguf::{Gguf, floats, weights};

const COLUMNS: usize = 16;
/// Inputs per pass over a tile, which keeps its part (16 KB) in the first-level cache.
const SPAN: usize = 256;

pub struct Packed {
    pub inputs: usize,
    pub outputs: usize,
    /// [outputs / 16 rounded up][inputs][16], zeros past the last output.
    tiles: Vec<f32>,
    bias: Vec<f32>,
}

impl Packed {
    /// `w` is [outputs, inputs], given an output at a time by `line`.
    pub fn new(line: impl Fn(usize, &mut [f32]), bias: &[f32], inputs: usize, outputs: usize) -> Self {
        assert!(bias.len() == outputs);
        let mut tiles = vec![0f32; outputs.div_ceil(COLUMNS) * inputs * COLUMNS];
        let mut w = vec![0f32; inputs];
        for o in 0..outputs {
            line(o, &mut w);
            let tile = &mut tiles[o / COLUMNS * inputs * COLUMNS..];
            for (i, v) in w.iter().enumerate() {
                tile[i * COLUMNS + o % COLUMNS] = *v;
            }
        }
        Packed { inputs, outputs, tiles, bias: bias.to_vec() }
    }

    pub fn read(g: &Gguf, weight: &str, bias: &str, inputs: usize, outputs: usize) -> Result<Self, String> {
        let w = weights(g, weight, &[outputs, inputs])?;
        Ok(Self::new(|o, line| w.values(o * inputs, inputs, line), floats(g, bias, &[outputs])?, inputs, outputs))
    }

    /// Row r of the input starts at x[r * step]: a convolution, where its patches lie one after another in the frames.
    pub fn apply(&self, x: &[f32], step: usize, rows: usize) -> Vec<f32> {
        assert!(rows == 0 || x.len() >= (rows - 1) * step + self.inputs);
        let mut y = vec![0f32; rows * self.outputs];
        for (t, tile) in self.tiles.chunks_exact(self.inputs * COLUMNS).enumerate() {
            let o = t * COLUMNS;
            let width = (self.outputs - o).min(COLUMNS);
            let mut start = [0f32; COLUMNS];
            start[..width].copy_from_slice(&self.bias[o..o + width]);
            for r in (0..rows).step_by(4) {
                let n = (rows - r).min(4);
                let mut sums = [start; 4];
                for i in (0..self.inputs).step_by(SPAN) {
                    let span = (self.inputs - i).min(SPAN);
                    let (x, w) = (&x[r * step + i..], &tile[i * COLUMNS..(i + span) * COLUMNS]);
                    match n {
                        4 => add::<4>(x, step, w, &mut sums),
                        3 => add::<3>(x, step, w, &mut sums),
                        2 => add::<2>(x, step, w, &mut sums),
                        _ => add::<1>(x, step, w, &mut sums),
                    }
                }
                for (a, sum) in sums[..n].iter().enumerate() {
                    y[(r + a) * self.outputs + o..][..width].copy_from_slice(&sum[..width]);
                }
            }
        }
        y
    }
}

/// sums[a] += the inputs of row a times the 16 weights each has in `w`.
#[inline(always)]
fn add<const R: usize>(x: &[f32], step: usize, w: &[f32], sums: &mut [[f32; COLUMNS]; 4]) {
    use chibi_core::lanes::Lanes;
    let w = w.as_chunks::<COLUMNS>().0;
    assert!(x.len() >= (R - 1) * step + w.len());
    unsafe {
        let mut acc: [[Lanes; 4]; R] = std::array::from_fn(|a| std::array::from_fn(|v| Lanes::load(sums[a].as_ptr().add(4 * v))));
        for (i, w) in w.iter().enumerate() {
            let w: [Lanes; 4] = std::array::from_fn(|v| Lanes::load(w.as_ptr().add(4 * v)));
            for (a, row) in acc.iter_mut().enumerate() {
                let x = Lanes::spread(x.as_ptr().add(a * step + i));
                for v in 0..4 {
                    row[v] = x.times_plus(w[v], row[v]);
                }
            }
        }
        for (sum, row) in sums.iter_mut().zip(&acc) {
            for (v, lane) in row.iter().enumerate() {
                lane.store(sum.as_mut_ptr().add(4 * v));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_match_the_plain_sums() {
        let value = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 504.0;
        for (inputs, outputs, step) in [(10, 256, 5), (300, 37, 300), (2, 16, 4), (513, 1, 600)] {
            let w: Vec<f32> = (0..inputs * outputs).map(value).collect();
            let bias: Vec<f32> = (0..outputs).map(|o| value(o + 5)).collect();
            let m = Packed::new(|o, line| line.copy_from_slice(&w[o * inputs..][..inputs]), &bias, inputs, outputs);
            for rows in [1, 2, 3, 4, 7] {
                let x: Vec<f32> = (0..(rows - 1) * step + inputs).map(|i| value(i + 3)).collect();
                let y = m.apply(&x, step, rows);
                for r in 0..rows {
                    for o in 0..outputs {
                        let want = f64::from(bias[o]) + (0..inputs).map(|i| f64::from(x[r * step + i]) * f64::from(w[o * inputs + i])).sum::<f64>();
                        assert!((f64::from(y[r * outputs + o]) - want).abs() < 1e-4, "{inputs} -> {outputs}, row {r} of {rows}");
                    }
                }
            }
        }
    }
}
