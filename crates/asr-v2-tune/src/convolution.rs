//! A layer's convolution module: a causal kernel, and a wider one inside the chunk that is scaled near the chunk's edges.
use chibi_asr_v2::Swoosh;

use crate::attention::Sight;
use crate::ops::{Linear, add, sigmoid, swoosh, swoosh_slope, times};
use crate::store::Store;

pub struct Convolution {
    dim: usize,
    kernel: usize,
    into: Linear,
    out: Linear,
    causal: (usize, usize),
    chunkwise: (usize, usize),
    edges: usize,
    swoosh: Swoosh,
}

pub struct ConvolutionSeen {
    x: Vec<f32>,
    wide: Vec<f32>,
    sum: Vec<f32>,
    active: Vec<f32>,
}

/// [channels, taps] as [taps, channels], or back.
fn turned(w: &[f32], across: usize) -> Vec<f32> {
    let down = w.len() / across;
    (0..across).flat_map(|c| (0..down).map(move |r| w[r * across + c])).collect()
}

impl Convolution {
    pub fn read(s: &Store, name: &str, dim: usize, kernel: usize, swoosh: Swoosh) -> Result<Self, String> {
        let pair = |part: &str| Ok::<_, String>((s.place(&format!("{name}.depthwise_conv.{part}.weight"))?, s.place(&format!("{name}.depthwise_conv.{part}.bias"))?));
        Ok(Convolution {
            dim,
            kernel,
            into: Linear::read(s, &format!("{name}.in_proj"))?,
            out: Linear::read(s, &format!("{name}.out_proj"))?,
            causal: pair("causal_conv")?,
            chunkwise: pair("chunkwise_conv")?,
            edges: s.place(&format!("{name}.depthwise_conv.chunkwise_conv_scale"))?,
            swoosh,
        })
    }

    /// What each frame's chunkwise part is scaled by, [frames, dim].
    fn scales(&self, s: &Store, frames: usize, chunk: usize) -> Vec<f32> {
        let (k, dim, edges) = (self.kernel, self.dim, s.w(self.edges));
        let mut y = vec![1f32; frames * dim];
        for (t, line) in y.chunks_exact_mut(dim).enumerate() {
            for (side, tap) in self.edge(t, frames, chunk).into_iter().enumerate() {
                let Some(tap) = tap else { continue };
                line.iter_mut().enumerate().for_each(|(c, v)| *v += edges[(side * dim + c) * k + tap]);
            }
        }
        y
    }

    /// The tap of the first and of the last frames' scales that frame t takes, where it is that near the chunk's edge.
    fn edge(&self, t: usize, frames: usize, chunk: usize) -> [Option<usize>; 2] {
        let start = t / chunk * chunk;
        let n = chunk.min(frames - start);
        let (from, near) = (t - start, self.kernel.min(n));
        let after = n - from;
        [(from < near).then_some(from), (after <= near).then(|| self.kernel - after)]
    }

    pub fn add(&self, s: &Store, x: &mut [f32], sight: Sight) -> ConvolutionSeen {
        let (dim, frames) = (self.dim, x.len() / self.dim);
        let wide = self.into.apply(s, x);
        let mut gated = vec![0f32; frames * dim];
        for (line, to) in wide.chunks_exact(2 * dim).zip(gated.chunks_exact_mut(dim)).take(sight.valid) {
            for c in 0..dim {
                to[c] = line[c] * sigmoid(line[dim + c]);
            }
        }
        let (causal, chunkwise) = (turned(s.w(self.causal.0), self.kernel / 2 + 1), turned(s.w(self.chunkwise.0), self.kernel));
        let (mut sum, mut own) = (s.w(self.causal.1).repeat(frames), s.w(self.chunkwise.1).repeat(frames));
        self.taps(frames, sight.chunk, |t, k, from, inside| {
            let source = &gated[from * dim..][..dim];
            if k <= self.kernel / 2 {
                madd(&mut sum[t * dim..][..dim], source, &causal[k * dim..][..dim]);
            }
            if inside {
                madd(&mut own[t * dim..][..dim], source, &chunkwise[k * dim..][..dim]);
            }
        });
        let scales = self.scales(s, frames, sight.chunk);
        madd(&mut sum, &own, &scales);
        let active = swoosh(&sum, &self.swoosh);
        let seen = ConvolutionSeen { x: x.to_vec(), wide, sum, active };
        add(x, &self.out.apply(s, &seen.active));
        seen
    }

    /// Every (frame, tap, the frame that tap reads, whether it lies in the same chunk) of the two kernels.
    fn taps(&self, frames: usize, chunk: usize, mut f: impl FnMut(usize, usize, usize, bool)) {
        let half = self.kernel / 2;
        for t in 0..frames {
            for k in 0..self.kernel {
                let Some(from) = (t + k).checked_sub(half).filter(|from| *from < frames) else { continue };
                let inside = from / chunk == t / chunk;
                if k <= half || inside {
                    f(t, k, from, inside);
                }
            }
        }
    }

    pub fn back(&self, s: &mut Store, seen: &ConvolutionSeen, sight: Sight, dx: &mut [f32]) {
        let (dim, frames) = (self.dim, seen.x.len() / self.dim);
        let mut dsum = self.out.back(s, &seen.active, dx);
        times(&mut dsum, &swoosh_slope(&seen.sum, &self.swoosh));
        let mut down = dsum.clone();
        times(&mut down, &self.scales(s, frames, sight.chunk));
        let half = self.kernel / 2;
        let (causal, chunkwise) = (turned(s.w(self.causal.0), half + 1), turned(s.w(self.chunkwise.0), self.kernel));
        let mut dgated = vec![0f32; frames * dim];
        self.taps(frames, sight.chunk, |t, k, from, inside| {
            let at = from * dim..(from + 1) * dim;
            if k <= half {
                madd(&mut dgated[at.clone()], &dsum[t * dim..][..dim], &causal[k * dim..][..dim]);
            }
            if inside {
                madd(&mut dgated[at], &down[t * dim..][..dim], &chunkwise[k * dim..][..dim]);
            }
        });
        let mut dwide = vec![0f32; seen.wide.len()];
        for ((line, d), to) in seen.wide.chunks_exact(2 * dim).zip(dgated.chunks_exact(dim)).zip(dwide.chunks_exact_mut(2 * dim)).take(sight.valid) {
            for c in 0..dim {
                let g = sigmoid(line[dim + c]);
                to[c] = d[c] * g;
                to[dim + c] = d[c] * line[c] * g * (1.0 - g);
            }
        }
        add(dx, &self.into.back(s, &seen.x, &dwide));
    }
}

/// y += a · b
#[inline(always)]
fn madd(y: &mut [f32], a: &[f32], b: &[f32]) {
    for ((y, a), b) in y.iter_mut().zip(a).zip(b) {
        *y += a * b;
    }
}
