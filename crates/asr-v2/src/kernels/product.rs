//! Products whose two sides are both computed, as attention's are, and depthwise convolutions.
use chibi_core::lanes::Lanes;

/// y[r][o] += Σ_i x[r][i] · w[i][o] for `width` outputs, a multiple of 4. Row r of x, of w and of y starts at r · xs, r · ws
/// and r · ys. Rows of x may overlap, as a convolution's patches do.
#[allow(clippy::too_many_arguments)]
pub fn product(x: &[f32], xs: usize, w: &[f32], ws: usize, rows: usize, inputs: usize, width: usize, y: &mut [f32], ys: usize) {
    if rows == 0 || inputs == 0 {
        return;
    }
    assert!(width.is_multiple_of(4) && width <= ys && width <= ws);
    assert!(x.len() >= (rows - 1) * xs + inputs && w.len() >= (inputs - 1) * ws + width && y.len() >= (rows - 1) * ys + width);
    let mut o = 0;
    while o < width {
        let lanes = ((width - o) / 4).min(4);
        let mut r = 0;
        while r < rows {
            let n = (rows - r).min(4);
            let (x, w, y) = (&x[r * xs..], &w[o..], &mut y[r * ys + o..]);
            macro_rules! tile {
                ($($r:literal)*) => {
                    match (n, lanes) {
                        $(($r, 4) => unsafe { tile::<$r, 4>(x, xs, w, ws, inputs, y, ys) },
                          ($r, 3) => unsafe { tile::<$r, 3>(x, xs, w, ws, inputs, y, ys) },
                          ($r, 2) => unsafe { tile::<$r, 2>(x, xs, w, ws, inputs, y, ys) },
                          ($r, 1) => unsafe { tile::<$r, 1>(x, xs, w, ws, inputs, y, ys) },)*
                        _ => unreachable!(),
                    }
                };
            }
            tile!(1 2 3 4);
            r += n;
        }
        o += 4 * lanes;
    }
}

#[inline(always)]
unsafe fn tile<const R: usize, const V: usize>(x: &[f32], xs: usize, w: &[f32], ws: usize, inputs: usize, y: &mut [f32], ys: usize) {
    unsafe {
        let (x, w) = (x.as_ptr(), w.as_ptr());
        let mut acc: [[Lanes; V]; R] = std::array::from_fn(|a| std::array::from_fn(|v| Lanes::load(y.as_ptr().add(a * ys + 4 * v))));
        for i in 0..inputs {
            let line: [Lanes; V] = std::array::from_fn(|v| Lanes::load(w.add(i * ws + 4 * v)));
            for (a, row) in acc.iter_mut().enumerate() {
                let each = Lanes::spread(x.add(a * xs + i));
                for v in 0..V {
                    row[v] = each.times_plus(line[v], row[v]);
                }
            }
        }
        for (a, row) in acc.iter().enumerate() {
            for (v, lane) in row.iter().enumerate() {
                lane.store(y.as_mut_ptr().add(a * ys + 4 * v));
            }
        }
    }
}

/// y[r][c] = bias[c] + Σ_k x[r · step + taps[k] + c] · w[k][c] for `bias.len()` channels, a multiple of 32.
pub fn depthwise(x: &[f32], step: usize, taps: &[usize], w: &[f32], bias: &[f32], rows: usize, y: &mut [f32]) {
    const V: usize = 8;
    let channels = bias.len();
    let reach = taps.iter().max().map_or(0, |t| t + channels);
    assert!(channels.is_multiple_of(4 * V) && w.len() == taps.len() * channels && y.len() == rows * channels);
    assert!(rows == 0 || x.len() >= (rows - 1) * step + reach);
    for r in 0..rows {
        for c in (0..channels).step_by(4 * V) {
            unsafe {
                let (x, w) = (x.as_ptr().add(r * step + c), w.as_ptr().add(c));
                let mut acc: [Lanes; V] = std::array::from_fn(|v| Lanes::load(bias.as_ptr().add(c + 4 * v)));
                for (k, tap) in taps.iter().enumerate() {
                    for (v, lane) in acc.iter_mut().enumerate() {
                        *lane = Lanes::load(x.add(tap + 4 * v)).times_plus(Lanes::load(w.add(k * channels + 4 * v)), *lane);
                    }
                }
                for (v, lane) in acc.iter().enumerate() {
                    lane.store(y.as_mut_ptr().add(r * channels + c + 4 * v));
                }
            }
        }
    }
}

/// y[j] += Σ_d p[d] · positions[d][at + j]: the part of a row of attention scores that depends on how far apart the two
/// frames are, which moves along `positions` by one from row to row.
pub fn add_shifted(p: &[f32], positions: &[f32], width: usize, at: usize, y: &mut [f32]) {
    assert!(positions.len() == p.len() * width && at + y.len() <= width);
    let whole = y.len() / 4 * 4;
    for (d, p) in p.iter().enumerate() {
        let line = &positions[d * width + at..][..y.len()];
        for j in whole..y.len() {
            y[j] += p * line[j];
        }
    }
    let p4: Vec<Lanes> = p.iter().map(|v| Lanes::splat(*v)).collect();
    for j in (0..whole).step_by(4) {
        unsafe {
            let mut sum = Lanes::load(y.as_ptr().add(j));
            for (d, p) in p4.iter().enumerate() {
                sum = p.times_plus(Lanes::load(positions.as_ptr().add(d * width + at + j)), sum);
            }
            sum.store(y.as_mut_ptr().add(j));
        }
    }
}

/// Σ (x - bias)², in lanes.
pub fn squared_distance(x: &[f32], bias: &[f32]) -> f32 {
    assert!(x.len() == bias.len() && x.len().is_multiple_of(8));
    let mut acc = [Lanes::splat(0.0); 2];
    for i in (0..x.len()).step_by(8) {
        for (v, lane) in acc.iter_mut().enumerate() {
            unsafe {
                let d = Lanes::load(x.as_ptr().add(i + 4 * v)).minus(Lanes::load(bias.as_ptr().add(i + 4 * v)));
                *lane = d.times_plus(d, *lane);
            }
        }
    }
    acc[0].plus(acc[1]).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(i: usize) -> f32 {
        ((i * 7919 % 1009) as f32 - 504.0) / 504.0
    }

    #[test]
    fn products_match_the_plain_sums() {
        for (rows, inputs, width) in [(1, 3, 4), (6, 33, 28), (4, 8, 48), (7, 5, 12)] {
            let (xs, ws, ys) = (inputs - 1, width + 5, width + 1);
            let x: Vec<f32> = (0..rows * xs + 1).map(value).collect();
            let w: Vec<f32> = (0..inputs * ws).map(|i| value(i + 9)).collect();
            let mut y = vec![0.5f32; rows * ys];
            product(&x, xs, &w, ws, rows, inputs, width, &mut y, ys);
            for r in 0..rows {
                for o in 0..width {
                    let want = 0.5 + (0..inputs).map(|i| x[r * xs + i] * w[i * ws + o]).sum::<f32>();
                    assert!((y[r * ys + o] - want).abs() < 2e-5, "{rows} x {inputs} x {width} at {r}, {o}");
                }
            }
        }
    }

    #[test]
    fn depthwise_matches_the_plain_sums() {
        let (channels, rows, taps) = (64, 5, [0, 64, 192]);
        let x: Vec<f32> = (0..(rows - 1) * 64 + 256).map(value).collect();
        let w: Vec<f32> = (0..3 * channels).map(|i| value(i + 5)).collect();
        let bias: Vec<f32> = (0..channels).map(|i| value(i + 77)).collect();
        let mut y = vec![0f32; rows * channels];
        depthwise(&x, 64, &taps, &w, &bias, rows, &mut y);
        for r in 0..rows {
            for c in 0..channels {
                let want: f32 = bias[c] + taps.iter().enumerate().map(|(k, t)| x[r * 64 + t + c] * w[k * channels + c]).sum::<f32>();
                assert!((y[r * channels + c] - want).abs() < 1e-5, "row {r}, channel {c}");
            }
        }
    }
}
