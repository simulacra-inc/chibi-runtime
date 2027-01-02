//! The layers' pieces, each with what it computes and the gradient of its input given that of its output; a linear layer
//! with low-rank matrices beside it also adds their gradients. Arrays are [frames, channels].
use chibi_asr_v2::Swoosh;
use chibi_core::lanes::Lanes;

use crate::gemm::{Blocks, Matrix, View, add_applied, add_product};
use crate::store::Store;

/// A matrix [outputs, inputs], its bias, and the low-rank matrices beside it if it has them.
#[derive(Clone, Copy)]
pub struct Linear {
    w: usize,
    b: Option<usize>,
    /// The places of a low-rank pair: [rank, inputs] and [outputs, rank].
    low: Option<(usize, usize)>,
    pub inputs: usize,
    pub outputs: usize,
}

impl Linear {
    pub fn read(s: &Store, name: &str) -> Result<Self, String> {
        Ok(Linear { b: Some(s.place(&format!("{name}.bias"))?), ..Self::without_bias(s, name)? })
    }

    pub fn without_bias(s: &Store, name: &str) -> Result<Self, String> {
        let w = s.place(&format!("{name}.weight"))?;
        let shape = &s.params[w].shape;
        let low = s.place(&format!("{name}.lora_down")).and_then(|down| Ok((down, s.place(&format!("{name}.lora_up"))?))).ok();
        Ok(Linear { w, b: None, low, inputs: shape[1], outputs: shape[0] })
    }

    pub fn apply(&self, s: &Store, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.inputs;
        let mut y = match self.b {
            Some(b) => s.w(b).repeat(rows),
            None => vec![0f32; rows * self.outputs],
        };
        add_applied(x, s.matrix(self.w), self.inputs, self.outputs, &mut y);
        if let Some((_, up)) = self.low {
            let (low, rank) = self.lowered(s, x);
            add_applied(&low, s.matrix(up), rank, self.outputs, &mut y);
        }
        y
    }

    /// scale · down x, and its width.
    fn lowered(&self, s: &Store, x: &[f32]) -> (Vec<f32>, usize) {
        let down = self.low.unwrap().0;
        let (rank, rows) = (s.params[down].shape[0], x.len() / self.inputs);
        let mut low = vec![0f32; rows * rank];
        add_applied(x, s.matrix(down), self.inputs, rank, &mut low);
        low.iter_mut().for_each(|v| *v *= s.scale);
        (low, rank)
    }

    /// Adds the low-rank matrices' gradients, and gives the input's.
    pub fn back(&self, s: &mut Store, x: &[f32], dy: &[f32]) -> Vec<f32> {
        self.learn(s, x, dy);
        let rows = x.len() / self.inputs;
        let mut dx = vec![0f32; x.len()];
        let d = View::rows(dy, self.outputs);
        match s.matrix(self.w) {
            Matrix::Floats(w) => add_product(d, View::rows(w, self.inputs), rows, self.outputs, self.inputs, &mut dx, self.inputs),
            Matrix::Blocks(raw) => add_product(d, Blocks { raw, width: self.inputs }, rows, self.outputs, self.inputs, &mut dx, self.inputs),
        }
        if let Some((down, up)) = self.low {
            let (dlow, rank) = self.raised(s, up, dy);
            add_product(View::rows(&dlow, rank), View::rows(s.w(down), self.inputs), rows, rank, self.inputs, &mut dx, self.inputs);
        }
        dx
    }

    /// The gradient of `down x`.
    fn raised(&self, s: &Store, up: usize, dy: &[f32]) -> (Vec<f32>, usize) {
        let (rank, rows) = (s.params[up].shape[1], dy.len() / self.outputs);
        let mut dlow = vec![0f32; rows * rank];
        add_product(View::rows(dy, self.outputs), View::rows(s.w(up), rank), rows, self.outputs, rank, &mut dlow, rank);
        dlow.iter_mut().for_each(|v| *v *= s.scale);
        (dlow, rank)
    }

    /// Adds the low-rank matrices' gradients, where the layer has them.
    pub fn learn(&self, s: &mut Store, x: &[f32], dy: &[f32]) {
        let Some((down, up)) = self.low else { return };
        let rows = x.len() / self.inputs;
        let (low, rank) = self.lowered(s, x);
        let (dlow, _) = self.raised(s, up, dy);
        add_product(View::turned(dy, self.outputs), View::rows(&low, rank), self.outputs, rows, rank, &mut s.params[up].g, rank);
        add_product(View::turned(&dlow, rank), View::rows(x, self.inputs), rank, rows, self.inputs, &mut s.params[down].g, self.inputs);
    }
}

pub fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

pub fn times(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x *= y);
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + chibi_core::fastmath::exp(-x))
}

/// Swoosh of each x, as recognition computes it.
pub fn swoosh(x: &[f32], swoosh: &Swoosh) -> Vec<f32> {
    let mut y = x.to_vec();
    swoosh.apply(&mut y);
    y
}

/// The slope of a Swoosh at each x: sigmoid(x - shift) - slope.
pub fn swoosh_slope(x: &[f32], swoosh: &Swoosh) -> Vec<f32> {
    let (one, zero, shift, slope) = (Lanes::splat(1.0), Lanes::splat(0.0), Lanes::splat(swoosh.shift), Lanes::splat(swoosh.slope));
    let mut y = vec![0f32; x.len()];
    let whole = x.len() / 4 * 4;
    for i in (0..whole).step_by(4) {
        unsafe {
            let e = zero.minus(Lanes::load(x.as_ptr().add(i)).minus(shift)).least(Lanes::splat(87.0)).exp();
            one.over(one.plus(e)).minus(slope).store(y.as_mut_ptr().add(i));
        }
    }
    for i in whole..x.len() {
        y[i] = sigmoid(x[i] - swoosh.shift) - swoosh.slope;
    }
    y
}

/// x + out(swoosh(into(x)))
pub struct FeedForward {
    into: Linear,
    out: Linear,
    swoosh: Swoosh,
}

pub struct FeedForwardSeen {
    x: Vec<f32>,
    hidden: Vec<f32>,
    active: Vec<f32>,
}

impl FeedForward {
    pub fn read(s: &Store, name: &str, swoosh: Swoosh) -> Result<Self, String> {
        Ok(FeedForward { into: Linear::read(s, &format!("{name}.in_proj"))?, out: Linear::read(s, &format!("{name}.out_proj"))?, swoosh })
    }

    pub fn add(&self, s: &Store, x: &mut [f32]) -> FeedForwardSeen {
        let hidden = self.into.apply(s, x);
        let active = swoosh(&hidden, &self.swoosh);
        let seen = FeedForwardSeen { x: x.to_vec(), hidden, active };
        add(x, &self.out.apply(s, &seen.active));
        seen
    }

    pub fn back(&self, s: &mut Store, seen: &FeedForwardSeen, dx: &mut [f32]) {
        let mut d = self.out.back(s, &seen.active, dx);
        times(&mut d, &swoosh_slope(&seen.hidden, &self.swoosh));
        add(dx, &self.into.back(s, &seen.x, &d));
    }
}

/// A frame divided by the root mean square of its distance from the bias, times exp(log_scale).
pub struct Norm {
    bias: usize,
    log_scale: usize,
}

impl Norm {
    pub fn read(s: &Store, name: &str) -> Result<Self, String> {
        Ok(Norm { bias: s.place(&format!("{name}.bias"))?, log_scale: s.place(&format!("{name}.log_scale"))? })
    }

    fn scales(&self, s: &Store, x: &[f32]) -> Vec<(f32, f32)> {
        let (bias, scale) = (s.w(self.bias), s.w(self.log_scale)[0].exp());
        x.chunks_exact(bias.len()).map(|row| {
            let square = row.iter().zip(bias).map(|(x, b)| (x - b) * (x - b)).sum::<f32>() / row.len() as f32;
            (scale / square.sqrt(), square)
        }).collect()
    }

    pub fn apply(&self, s: &Store, x: &[f32]) -> Vec<f32> {
        let width = s.w(self.bias).len();
        let mut y = x.to_vec();
        for (row, (scale, _)) in y.chunks_exact_mut(width).zip(self.scales(s, x)) {
            row.iter_mut().for_each(|v| *v *= scale);
        }
        y
    }

    pub fn back(&self, s: &Store, x: &[f32], dy: &[f32]) -> Vec<f32> {
        let bias = s.w(self.bias);
        let width = bias.len();
        let mut dx = vec![0f32; x.len()];
        for (((x, dy), dx), (scale, square)) in x.chunks_exact(width).zip(dy.chunks_exact(width)).zip(dx.chunks_exact_mut(width)).zip(self.scales(s, x)) {
            let pull = x.iter().zip(dy).map(|(x, d)| x * d).sum::<f32>() * scale / (square * width as f32);
            for c in 0..width {
                dx[c] = dy[c] * scale - (x[c] - bias[c]) * pull;
            }
        }
        dx
    }
}

/// before + (after - before) · scale, channel by channel.
#[derive(Clone, Copy)]
pub struct Bypass(usize);

impl Bypass {
    pub fn read(s: &Store, name: &str) -> Result<Self, String> {
        Ok(Bypass(s.place(&format!("{name}.bypass_scale"))?))
    }

    pub fn apply(&self, s: &Store, before: &[f32], after: &[f32]) -> Vec<f32> {
        let scale = s.w(self.0);
        let mut y = after.to_vec();
        for (y, before) in y.chunks_exact_mut(scale.len()).zip(before.chunks_exact(scale.len())) {
            for c in 0..scale.len() {
                y[c] = before[c] + (y[c] - before[c]) * scale[c];
            }
        }
        y
    }

    /// The gradients of `before` and `after`.
    pub fn back(&self, s: &Store, dy: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let scale = s.w(self.0);
        let mut da = dy.to_vec();
        da.chunks_exact_mut(scale.len()).for_each(|row| times(row, scale));
        let db = dy.iter().zip(&da).map(|(d, a)| d - a).collect();
        (db, da)
    }
}

/// The weighted mean of every few frames, the last frame standing in for those past it.
#[derive(Clone, Copy)]
pub struct Downsample(usize);

impl Downsample {
    pub fn read(s: &Store, name: &str) -> Result<Self, String> {
        Ok(Downsample(s.place(name)?))
    }

    fn shares(&self, s: &Store) -> Vec<f32> {
        let mut w = s.w(self.0).to_vec();
        chibi_core::ops::softmax(&mut w, 1.0);
        w
    }

    pub fn apply(&self, s: &Store, x: &[f32], dim: usize) -> Vec<f32> {
        let (w, frames) = (self.shares(s), x.len() / dim);
        let count = w.len();
        let mut y = vec![0f32; frames.div_ceil(count) * dim];
        for (t, y) in y.chunks_exact_mut(dim).enumerate() {
            for (k, w) in w.iter().enumerate() {
                chibi_core::ops::add_scaled(y, &x[(t * count + k).min(frames - 1) * dim..][..dim], *w);
            }
        }
        y
    }

    /// The gradient of an input of `frames` frames. `dy` may have fewer frames than the output, the others having none.
    pub fn back(&self, s: &Store, frames: usize, dy: &[f32], dim: usize) -> Vec<f32> {
        let w = self.shares(s);
        let mut dx = vec![0f32; frames * dim];
        for (t, dy) in dy.chunks_exact(dim).enumerate() {
            for (k, share) in w.iter().enumerate() {
                let at = (t * w.len() + k).min(frames - 1) * dim;
                chibi_core::ops::add_scaled(&mut dx[at..][..dim], dy, *share);
            }
        }
        dx
    }
}
