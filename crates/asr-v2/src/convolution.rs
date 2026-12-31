//! A layer's convolution over time, which was trained to run in chunks: a causal kernel sees the frames before, and a second
//! one, twice as wide, sees only its own chunk and is scaled near the chunk's edges.
use chibi_core::gguf::Gguf;
use chibi_core::ops;

use crate::config::{Network, Stack};
use crate::kernels::activation::{Swoosh, sigmoid_gate};
use crate::kernels::linear::Linear;
use crate::kernels::product::depthwise;
use crate::layout::{floats, turned};
use crate::zipformer::Left;

pub struct Convolution<'a> {
    dim: usize,
    kernel: usize,
    into: Linear<'a>,
    /// [taps, dim], and the bias.
    causal: (Vec<f32>, &'a [f32]),
    chunkwise: (Vec<f32>, &'a [f32]),
    /// What the chunkwise part's scale has over 1, [first frames then last frames, kernel, dim].
    edges: Vec<f32>,
    swoosh: Swoosh,
    out: Linear<'a>,
}

impl<'a> Convolution<'a> {
    pub fn read(g: &Gguf<'a>, name: &str, stack: &Stack, net: &Network) -> Result<Self, String> {
        let (dim, kernel) = (stack.dim, stack.kernel);
        let part = |part: &str, taps: usize| {
            let name = format!("{name}.depthwise_conv.{part}");
            Ok::<_, String>((turned(g, &format!("{name}.weight"), dim, taps)?, floats(g, &format!("{name}.bias"), &[dim])?))
        };
        let scale = floats(g, &format!("{name}.depthwise_conv.chunkwise_conv_scale"), &[2, dim, kernel])?;
        Ok(Convolution {
            dim,
            kernel,
            into: Linear::read(g, &format!("{name}.in_proj"), dim, 2 * dim)?,
            causal: part("causal_conv", kernel / 2 + 1)?,
            chunkwise: part("chunkwise_conv", kernel)?,
            edges: scale.chunks_exact(dim * kernel).flat_map(|side| {
                (0..kernel).flat_map(move |k| (0..dim).map(move |c| side[c * kernel + k]))
            }).collect(),
            swoosh: net.swoosh_r,
            out: Linear::read(g, &format!("{name}.out_proj"), dim, dim)?,
        })
    }

    /// The frames before the audio count as zeros.
    pub fn start(&self) -> Left {
        Left::zeros(self.kernel / 2, self.dim)
    }

    /// x += the convolution of x [frames, dim], whose frames from `valid` on it reads as zeros.
    pub fn add(&self, x: &mut [f32], valid: usize, left: &mut Left) {
        let (dim, before, frames) = (self.dim, self.kernel / 2, x.len() / self.dim);
        let mut gated = vec![0f32; frames * dim];
        for (line, to) in self.into.apply(x).chunks_exact(2 * dim).zip(gated.chunks_exact_mut(dim)) {
            sigmoid_gate(&line[..dim], &line[dim..], to);
        }
        gated[valid * dim..].fill(0.0);
        let mut alone = vec![0f32; (frames + 2 * before) * dim];
        alone[before * dim..][..frames * dim].copy_from_slice(&gated);
        let taps: Vec<usize> = (0..self.kernel).map(|k| k * dim).collect();
        let (mut y, mut own) = (vec![0f32; frames * dim], vec![0f32; frames * dim]);
        depthwise(&left.join(gated), dim, &taps[..before + 1], &self.causal.0, self.causal.1, frames, &mut y);
        depthwise(&alone, dim, &taps, &self.chunkwise.0, self.chunkwise.1, frames, &mut own);
        ops::add(&mut y, &own);
        // The first frames take the first scales, and the last frames the last ones.
        let near = self.kernel.min(frames);
        let (first, last) = self.edges.split_at(self.kernel * dim);
        for (at, edge) in [(0, first), (frames - near, &last[(self.kernel - near) * dim..])] {
            for ((y, own), scale) in y[at * dim..].iter_mut().zip(&own[at * dim..]).zip(&edge[..near * dim]) {
                *y += own * scale;
            }
        }
        self.swoosh.apply(&mut y);
        ops::add(x, &self.out.apply(&y));
    }
}
