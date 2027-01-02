//! The Zipformer's stacks over a whole utterance, with what their gradients need kept.
use chibi_asr_v2::Swoosh;
use chibi_asr_v2::config::{Config, Network, Stack};
use chibi_asr_v2::layout::layer_name;
use chibi_asr_v2::zipformer::Distances;

use crate::attention::{Asks, AsksSeen, Attend, AttendSeen, Gated, GatedSeen, Sight, Weights};
use crate::convolution::{Convolution, ConvolutionSeen};
use crate::ops::{Bypass, Downsample, FeedForward, FeedForwardSeen, Norm, add};
use crate::store::Store;

struct Layer {
    asks: Asks,
    attend: [Attend; 2],
    gated: Gated,
    convolutions: [Convolution; 2],
    feedforward: [FeedForward; 3],
    middle: Bypass,
    norm: Norm,
    bypass: Bypass,
}

struct LayerSeen {
    weights: Weights,
    asks: AsksSeen,
    feedforward: [FeedForwardSeen; 3],
    gated: GatedSeen,
    attend: [AttendSeen; 2],
    convolutions: [ConvolutionSeen; 2],
    /// What entered the norm.
    last: Vec<f32>,
}

fn swooshes(net: &Network) -> [Swoosh; 2] {
    [&net.swoosh_l, &net.swoosh_r].map(|s| Swoosh { shift: s.shift, slope: s.slope, offset: s.offset })
}

impl Layer {
    fn read(s: &Store, name: &str, stack: &Stack, net: &Network) -> Result<Self, String> {
        let at = |part: &str| format!("{name}.{part}");
        let [l, r] = swooshes(net);
        Ok(Layer {
            asks: Asks::read(s, &at("self_attn_weights"), stack.heads, stack.query, stack.position)?,
            attend: [Attend::read(s, &at("self_attn1"), stack.heads)?, Attend::read(s, &at("self_attn2"), stack.heads)?],
            gated: Gated::read(s, &at("nonlin_attention"))?,
            convolutions: [Convolution::read(s, &at("conv_module1"), stack.dim, stack.kernel, r)?, Convolution::read(s, &at("conv_module2"), stack.dim, stack.kernel, r)?],
            feedforward: [FeedForward::read(s, &at("feed_forward1"), l)?, FeedForward::read(s, &at("feed_forward2"), l)?, FeedForward::read(s, &at("feed_forward3"), l)?],
            middle: Bypass::read(s, &at("bypass_mid"))?,
            norm: Norm::read(s, &at("norm"))?,
            bypass: Bypass::read(s, &at("bypass"))?,
        })
    }

    fn forward(&self, s: &Store, before: Vec<f32>, distances: &[f32], sight: Sight) -> (Vec<f32>, LayerSeen) {
        let (weights, asks) = self.asks.weigh(s, &before, distances, sight);
        let mut x = before.clone();
        let f1 = self.feedforward[0].add(s, &mut x);
        let gated = self.gated.add(s, &mut x, &weights);
        let a1 = self.attend[0].add(s, &mut x, &weights);
        let c1 = self.convolutions[0].add(s, &mut x, sight);
        let f2 = self.feedforward[1].add(s, &mut x);
        let middle = x;
        let mut x = self.middle.apply(s, &before, &middle);
        let a2 = self.attend[1].add(s, &mut x, &weights);
        let c2 = self.convolutions[1].add(s, &mut x, sight);
        let f3 = self.feedforward[2].add(s, &mut x);
        let last = x;
        let y = self.bypass.apply(s, &before, &self.norm.apply(s, &last));
        (y, LayerSeen { weights, asks, feedforward: [f1, f2, f3], gated, attend: [a1, a2], convolutions: [c1, c2], last })
    }

    fn back(&self, s: &mut Store, seen: &LayerSeen, sight: Sight, dy: &[f32]) -> Vec<f32> {
        let mut dw = vec![0f32; seen.weights.values.len()];
        let (mut dbefore, dnormed) = self.bypass.back(s, dy);
        let mut d = self.norm.back(s, &seen.last, &dnormed);
        self.feedforward[2].back(s, &seen.feedforward[2], &mut d);
        self.convolutions[1].back(s, &seen.convolutions[1], sight, &mut d);
        self.attend[1].back(s, &seen.attend[1], &seen.weights, &mut dw, &mut d);
        let (db, mut d) = self.middle.back(s, &d);
        add(&mut dbefore, &db);
        self.feedforward[1].back(s, &seen.feedforward[1], &mut d);
        self.convolutions[0].back(s, &seen.convolutions[0], sight, &mut d);
        self.attend[0].back(s, &seen.attend[0], &seen.weights, &mut dw, &mut d);
        self.gated.back(s, &seen.gated, &seen.weights, &mut dw, &mut d);
        self.feedforward[0].back(s, &seen.feedforward[0], &mut d);
        add(&mut dbefore, &d);
        add(&mut dbefore, &self.asks.back(s, &seen.asks, sight, &seen.weights, dw));
        dbefore
    }
}

struct Layers {
    stack: Stack,
    layers: Vec<Layer>,
    slower: Option<(Downsample, Bypass)>,
}

struct StackSeen {
    /// The frames of the stack's input.
    frames: usize,
    layers: Vec<LayerSeen>,
}

pub struct Encoder {
    stacks: Vec<Layers>,
    downsample: Downsample,
    factor: usize,
}

/// What the gradient of the stacks from `from` on needs.
pub struct EncoderSeen {
    stacks: Vec<StackSeen>,
    from: usize,
    sight: Sight,
    frames: usize,
}

impl Encoder {
    pub fn read(s: &Store, c: &Config) -> Result<Self, String> {
        let stacks = c.network.stacks.iter().enumerate().map(|(i, stack)| Ok(Layers {
            layers: (0..stack.layers).map(|k| Layer::read(s, &layer_name(i, stack, k), stack, &c.network)).collect::<Result<_, String>>()?,
            slower: if stack.downsample == 1 { None } else {
                let name = format!("encoder.encoders.{i}");
                Some((Downsample::read(s, &format!("{name}.downsample.bias"))?, Bypass::read(s, &format!("{name}.out_combiner"))?))
            },
            stack: stack.clone(),
        })).collect::<Result<Vec<_>, String>>()?;
        Ok(Encoder { stacks, downsample: Downsample::read(s, "encoder.downsample_output.bias")?, factor: c.network.output_downsample })
    }

    /// The input of stack `from`, [frames, dim], as `lower` gives it -> the encoder's output [valid / 2 rounded up, last
    /// dim], and what the gradient of the stacks from `from` on needs.
    pub fn forward(&self, s: &Store, mut x: Vec<f32>, mut dim: usize, from: usize, sight: Sight) -> (Vec<f32>, EncoderSeen) {
        let distances = Distances::new(x.len() / dim, self.stacks[0].stack.encoding);
        let mut seen = Vec::new();
        for stack in &self.stacks[from..] {
            x = resized(&x, dim, stack.stack.dim);
            dim = stack.stack.dim;
            let (y, kept) = stack.forward(s, x, &distances, sight);
            seen.push(kept);
            x = y;
        }
        let mut out = self.downsample.apply(s, &x, dim);
        out.truncate(sight.valid.div_ceil(self.factor) * dim);
        (out, EncoderSeen { stacks: seen, from, sight, frames: x.len() / dim })
    }

    /// The stacks before `below`, whose output is the input of stack `below`.
    pub fn lower(&self, s: &Store, mut x: Vec<f32>, mut dim: usize, below: usize, sight: Sight) -> (Vec<f32>, usize) {
        let distances = Distances::new(x.len() / dim, self.stacks[0].stack.encoding);
        for stack in &self.stacks[..below] {
            x = resized(&x, dim, stack.stack.dim);
            dim = stack.stack.dim;
            x = stack.forward(s, x, &distances, sight).0;
        }
        (x, dim)
    }

    /// Adds the gradients of the stacks from `seen.from` on, given that of the encoder's output.
    pub fn back(&self, s: &mut Store, seen: &EncoderSeen, dout: &[f32]) {
        let mut dim = self.stacks[self.stacks.len() - 1].stack.dim;
        let mut d = self.downsample.back(s, seen.frames, dout, dim);
        for i in (seen.from..self.stacks.len()).rev() {
            d = self.stacks[i].back(s, &seen.stacks[i - seen.from], seen.sight, &d);
            if i > seen.from {
                let before = self.stacks[i - 1].stack.dim;
                d = resized(&d, dim, before);
                dim = before;
            }
        }
    }
}

impl Layers {
    fn slow(&self, sight: Sight) -> Sight {
        let by = self.stack.downsample;
        Sight { chunk: sight.chunk.div_ceil(by), left: sight.left / by, valid: sight.valid.div_ceil(by) }
    }

    fn forward(&self, s: &Store, x: Vec<f32>, distances: &Distances, sight: Sight) -> (Vec<f32>, StackSeen) {
        let dim = self.stack.dim;
        let sight = self.slow(sight);
        let mut y = match &self.slower {
            Some((downsample, _)) => downsample.apply(s, &x, dim),
            None => x.clone(),
        };
        let frames = y.len() / dim;
        let between = distances.between(frames, frames);
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (next, seen) = layer.forward(s, y, between, sight);
            layers.push(seen);
            y = next;
        }
        let seen = StackSeen { frames: x.len() / dim, layers };
        let Some((_, combiner)) = &self.slower else { return (y, seen) };
        let by = self.stack.downsample;
        let fast: Vec<f32> = (0..x.len() / dim).flat_map(|t| y[t / by * dim..][..dim].iter().copied()).collect();
        (combiner.apply(s, &x, &fast), seen)
    }

    fn back(&self, s: &mut Store, seen: &StackSeen, sight: Sight, dy: &[f32]) -> Vec<f32> {
        let (dim, by) = (self.stack.dim, self.stack.downsample);
        let sight = self.slow(sight);
        let (around, mut d) = match &self.slower {
            Some((_, combiner)) => {
                let (dx, dfast) = combiner.back(s, dy);
                let mut slow = vec![0f32; seen.frames.div_ceil(by) * dim];
                dfast.chunks_exact(dim).enumerate().for_each(|(t, d)| add(&mut slow[t / by * dim..][..dim], d));
                (Some(dx), slow)
            }
            None => (None, dy.to_vec()),
        };
        for (layer, seen) in self.layers.iter().zip(&seen.layers).rev() {
            d = layer.back(s, seen, sight, &d);
        }
        match (&self.slower, around) {
            (Some((downsample, _)), Some(mut dx)) => {
                add(&mut dx, &downsample.back(s, seen.frames, &d, dim));
                dx
            }
            _ => d,
        }
    }
}

/// Frames with the channels past the last left out, or zeros in their place. Its gradient is the same with the sizes swapped.
pub fn resized(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    let kept = from.min(to);
    let mut y = vec![0f32; x.len() / from * to];
    for (x, y) in x.chunks_exact(from).zip(y.chunks_exact_mut(to)) {
        y[..kept].copy_from_slice(&x[..kept]);
    }
    y
}
