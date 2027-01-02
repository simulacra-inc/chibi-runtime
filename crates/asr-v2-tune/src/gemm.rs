//! The matrix products that a linear layer's training needs: its output, and the gradients of its input and of its weights.
use chibi_core::weights::half;

use chibi_core::lanes::Lanes;

const ROWS: usize = 4;
const COLUMNS: usize = 16;
/// Terms of the sums per pass: 256 of a tile of 16 columns are 16 KB, which stay in the first-level cache.
const SPAN: usize = 256;

/// A matrix read at `data[r · down + c · across]`.
#[derive(Clone, Copy)]
pub struct View<'a> {
    pub data: &'a [f32],
    pub down: usize,
    pub across: usize,
}

impl<'a> View<'a> {
    pub fn rows(data: &'a [f32], width: usize) -> Self {
        View { data, down: width, across: 1 }
    }

    /// The transpose of a matrix whose rows are `width` long.
    pub fn turned(data: &'a [f32], width: usize) -> Self {
        View { data, down: 1, across: width }
    }
}

/// A matrix [outputs, inputs] of weights: floats, or the Q8_0 blocks of a file, which are read where they lie.
#[derive(Clone, Copy)]
pub enum Matrix<'a> {
    Floats(&'a [f32]),
    Blocks(&'a [u8]),
}

const BLOCK: usize = 32;

/// `out.len()` values from value `start` on, both multiples of 16.
#[inline]
fn decode(raw: &[u8], start: usize, out: &mut [f32]) {
    for (k, out) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let at = start + 16 * k;
        let block = &raw[at / BLOCK * 34..][..34];
        let step = half(u16::from_le_bytes([block[0], block[1]]));
        let q: &[u8; 16] = block[2 + at % BLOCK..][..16].try_into().unwrap();
        for j in 0..16 {
            out[j] = f32::from(q[j] as i8) * step;
        }
    }
}

/// Rows of x taken at a time, so that they stay in the first-level cache while the matrix's rows go by.
const TURN: usize = 64;

/// y[r, o] += Σ_k x[r, k] · w[o, k]
pub fn add_applied(x: &[f32], w: Matrix, inputs: usize, outputs: usize, y: &mut [f32]) {
    assert!(x.len().is_multiple_of(inputs) && y.len() == x.len() / inputs * outputs);
    match w {
        Matrix::Floats(w) => assert!(w.len() == inputs * outputs),
        Matrix::Blocks(raw) => assert!(inputs.is_multiple_of(BLOCK) && raw.len() == inputs * outputs / BLOCK * 34),
    }
    let mut held = [0f32; 4 * SPAN];
    for (x, y) in x.chunks(TURN * inputs).zip(y.chunks_mut(TURN * outputs)) {
        let rows = x.len() / inputs;
        for from in (0..inputs).step_by(SPAN) {
            let n = (inputs - from).min(SPAN);
            for o in (0..outputs).step_by(4) {
                let height = (outputs - o).min(4);
                let (w, ws): (&[f32], usize) = match w {
                    Matrix::Floats(w) => (&w[o * inputs + from..], inputs),
                    Matrix::Blocks(raw) => {
                        (0..height).for_each(|k| decode(raw, (o + k) * inputs + from, &mut held[k * SPAN..][..n]));
                        (&held, SPAN)
                    }
                };
                let whole = if height == 4 { rows / 4 * 4 } else { 0 };
                for r in (0..whole).step_by(4) {
                    let sums = unsafe { dots(&x[r * inputs + from..], inputs, w, ws, n) };
                    for (l, sums) in sums.iter().enumerate() {
                        y[(r + l) * outputs + o..][..4].iter_mut().zip(sums).for_each(|(y, s)| *y += s);
                    }
                }
                for r in whole..rows {
                    for k in 0..height {
                        y[r * outputs + o + k] += chibi_core::ops::dot(&x[r * inputs + from..][..n], &w[k * ws..][..n]);
                    }
                }
            }
        }
    }
}

/// The products of four rows of x and four of w, over `n` terms.
#[inline(always)]
unsafe fn dots(x: &[f32], xs: usize, w: &[f32], ws: usize, n: usize) -> [[f32; 4]; 4] {
    debug_assert!(x.len() >= 3 * xs + n && w.len() >= 3 * ws + n);
    unsafe {
        let (x0, w0) = (x.as_ptr(), w.as_ptr());
        let mut sums = [[Lanes::splat(0.0); 4]; 4];
        for k in (0..n / 4 * 4).step_by(4) {
            let w: [Lanes; 4] = std::array::from_fn(|o| Lanes::load(w0.add(o * ws + k)));
            for (l, row) in sums.iter_mut().enumerate() {
                let x = Lanes::load(x0.add(l * xs + k));
                for o in 0..4 {
                    row[o] = x.times_plus(w[o], row[o]);
                }
            }
        }
        let mut out = sums.map(|row| row.map(|s| s.sum()));
        for k in n / 4 * 4..n {
            for (l, row) in out.iter_mut().enumerate() {
                for (o, v) in row.iter_mut().enumerate() {
                    *v += *x0.add(l * xs + k) * *w0.add(o * ws + k);
                }
            }
        }
        out
    }
}

/// The right side of a product, which is packed a tile of 16 columns at a time.
pub trait Side: Copy {
    fn holds(&self, terms: usize, columns: usize) -> bool;
    /// Columns o..o + width of the rows from..from + n, as rows of 16 values, zeros past the last column.
    fn pack(&self, from: usize, n: usize, o: usize, width: usize, tile: &mut [f32]);
}

impl Side for View<'_> {
    fn holds(&self, terms: usize, columns: usize) -> bool {
        self.data.len() > (terms - 1) * self.down + (columns - 1) * self.across
    }

    fn pack(&self, from: usize, n: usize, o: usize, width: usize, tile: &mut [f32]) {
        pack(*self, from, n, o, width, tile);
    }
}

/// Q8_0 blocks [terms, width] as the right side.
#[derive(Clone, Copy)]
pub struct Blocks<'a> {
    pub raw: &'a [u8],
    pub width: usize,
}

impl Side for Blocks<'_> {
    fn holds(&self, terms: usize, columns: usize) -> bool {
        self.width == columns && columns.is_multiple_of(BLOCK) && self.raw.len() == terms * columns / BLOCK * 34
    }

    fn pack(&self, from: usize, n: usize, o: usize, _: usize, tile: &mut [f32]) {
        for (k, line) in tile.chunks_exact_mut(COLUMNS).take(n).enumerate() {
            decode(self.raw, (from + k) * self.width + o, line);
        }
    }
}

/// y[r · ys + c] += Σ_k a[r, k] · b[k, c] for `rows` x `columns` outputs and `terms` of k.
pub fn add_product(a: View, b: impl Side, rows: usize, terms: usize, columns: usize, y: &mut [f32], ys: usize) {
    if rows == 0 || terms == 0 || columns == 0 {
        return;
    }
    assert!(a.data.len() > (rows - 1) * a.down + (terms - 1) * a.across);
    assert!(b.holds(terms, columns));
    assert!(columns <= ys && y.len() >= (rows - 1) * ys + columns);
    let panels = rows.div_ceil(ROWS);
    let mut left = vec![0f32; panels * ROWS * SPAN.min(terms)];
    let mut tile = vec![0f32; COLUMNS * SPAN.min(terms)];
    for from in (0..terms).step_by(SPAN) {
        let n = (terms - from).min(SPAN);
        for (p, panel) in left.chunks_exact_mut(ROWS * n).take(panels).enumerate() {
            for l in 0..ROWS {
                let r = p * ROWS + l;
                if r < rows {
                    let at = r * a.down + from * a.across;
                    for k in 0..n {
                        panel[k * ROWS + l] = a.data[at + k * a.across];
                    }
                } else {
                    (0..n).for_each(|k| panel[k * ROWS + l] = 0.0);
                }
            }
        }
        for o in (0..columns).step_by(COLUMNS) {
            let width = (columns - o).min(COLUMNS);
            b.pack(from, n, o, width, &mut tile);
            for (p, panel) in left.chunks_exact(ROWS * n).take(panels).enumerate() {
                let (first, height) = (p * ROWS, (rows - p * ROWS).min(ROWS));
                if width == COLUMNS && height == ROWS {
                    unsafe { kernel(panel, &tile, n, &mut y[first * ys + o..], ys) };
                } else {
                    let mut part = [0f32; ROWS * COLUMNS];
                    unsafe { kernel(panel, &tile, n, &mut part, COLUMNS) };
                    for l in 0..height {
                        for (to, v) in y[(first + l) * ys + o..][..width].iter_mut().zip(&part[l * COLUMNS..]) {
                            *to += v;
                        }
                    }
                }
            }
        }
    }
}

/// Columns o..o + width of the rows from..from + n of b, as rows of 16 values, zeros past the last column.
fn pack(b: View, from: usize, n: usize, o: usize, width: usize, tile: &mut [f32]) {
    if b.across == 1 {
        for (k, line) in tile.chunks_exact_mut(COLUMNS).take(n).enumerate() {
            line[..width].copy_from_slice(&b.data[(from + k) * b.down + o..][..width]);
            line[width..].fill(0.0);
        }
        return;
    }
    if width < COLUMNS {
        tile[..n * COLUMNS].fill(0.0);
    }
    for c in 0..width {
        let at = from * b.down + (o + c) * b.across;
        if b.down == 1 {
            for (line, v) in tile.chunks_exact_mut(COLUMNS).zip(&b.data[at..at + n]) {
                line[c] = *v;
            }
        } else {
            for (k, line) in tile.chunks_exact_mut(COLUMNS).take(n).enumerate() {
                line[c] = b.data[at + k * b.down];
            }
        }
    }
}

#[inline(always)]
unsafe fn kernel(a: &[f32], b: &[f32], n: usize, y: &mut [f32], ys: usize) {
    debug_assert!(a.len() >= n * ROWS && b.len() >= n * COLUMNS && y.len() >= (ROWS - 1) * ys + COLUMNS);
    unsafe {
        let (a, b, y) = (a.as_ptr(), b.as_ptr(), y.as_mut_ptr());
        let mut sums: [[Lanes; 4]; ROWS] = std::array::from_fn(|l| std::array::from_fn(|v| Lanes::load(y.add(l * ys + 4 * v))));
        for k in 0..n {
            let line: [Lanes; 4] = std::array::from_fn(|v| Lanes::load(b.add(k * COLUMNS + 4 * v)));
            for (l, row) in sums.iter_mut().enumerate() {
                let each = Lanes::spread(a.add(k * ROWS + l));
                for v in 0..4 {
                    row[v] = each.times_plus(line[v], row[v]);
                }
            }
        }
        for (l, row) in sums.iter().enumerate() {
            for (v, lane) in row.iter().enumerate() {
                lane.store(y.add(l * ys + 4 * v));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_give_what_their_floats_give() {
        for (rows, inputs, outputs) in [(1, 32, 5), (5, 288, 12), (37, 544, 9)] {
            let raw: Vec<u8> = (0..inputs * outputs / 32).flat_map(|b| {
                let step = (0x1c00 + b as u16 * 37 % 0x800).to_le_bytes();
                step.into_iter().chain((0..32).map(move |j| (b * 31 + j * 77) as u8))
            }).collect();
            let mut w = vec![0f32; inputs * outputs];
            decode(&raw, 0, &mut w);
            let value = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 504.0;
            let (x, d): (Vec<f32>, Vec<f32>) = ((0..rows * inputs).map(value).collect(), (0..rows * outputs).map(value).collect());
            let (mut a, mut b, mut c) = (vec![0.5f32; rows * outputs], vec![0.5f32; rows * outputs], vec![0.5f32; rows * outputs]);
            add_applied(&x, Matrix::Blocks(&raw), inputs, outputs, &mut a);
            add_applied(&x, Matrix::Floats(&w), inputs, outputs, &mut b);
            add_product(View::rows(&x, inputs), View::turned(&w, inputs), rows, inputs, outputs, &mut c, outputs);
            assert_eq!(a, b);
            assert!(a.iter().zip(&c).all(|(a, c)| (a - c).abs() < 1e-4));
            let (mut a, mut b) = (vec![0f32; rows * inputs], vec![0f32; rows * inputs]);
            add_product(View::rows(&d, outputs), Blocks { raw: &raw, width: inputs }, rows, outputs, inputs, &mut a, inputs);
            add_product(View::rows(&d, outputs), View::rows(&w, inputs), rows, outputs, inputs, &mut b, inputs);
            assert_eq!(a, b);
        }
    }

    #[test]
    fn products_match_the_plain_sums_however_the_sides_are_read() {
        let value = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 504.0;
        for (rows, terms, columns) in [(1, 3, 4), (6, 300, 28), (4, 8, 48), (7, 513, 17)] {
            let a: Vec<f32> = (0..rows * terms).map(value).collect();
            let b: Vec<f32> = (0..terms * columns).map(|i| value(i + 9)).collect();
            let at: Vec<f32> = (0..terms * rows).map(|i| a[i % rows * terms + i / rows]).collect();
            let bt: Vec<f32> = (0..terms * columns).map(|i| b[i % terms * columns + i / terms]).collect();
            for (a, b) in [(View::rows(&a, terms), View::rows(&b, columns)), (View::turned(&at, rows), View::turned(&bt, terms)),
                           (View::rows(&a, terms), View::turned(&bt, terms))] {
                let ys = columns + 3;
                let mut y = vec![0.5f32; rows * ys];
                add_product(a, b, rows, terms, columns, &mut y, ys);
                for r in 0..rows {
                    for c in 0..columns {
                        let want = 0.5 + (0..terms).map(|k| f64::from(a.data[r * a.down + k * a.across]) * f64::from(b.data[k * b.down + c * b.across])).sum::<f64>();
                        assert!((f64::from(y[r * ys + c]) - want).abs() < 1e-4, "{rows} x {terms} x {columns} at {r}, {c}");
                    }
                }
            }
        }
    }
}
