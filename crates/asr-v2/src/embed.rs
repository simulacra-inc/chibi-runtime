//! Three convolutions and a ConvNeXt block over time and frequency, which halve the frames, then one vector a frame.
//! Arrays are [frames, bands, channels].
use chibi_core::gguf::Gguf;
use chibi_core::ops;

use crate::config::Network;
use crate::kernels::activation::Swoosh;
use crate::kernels::linear::Linear;
use crate::kernels::product::{depthwise, product};
use crate::layer::Norm;
use crate::layout::{floats, turned};
use crate::zipformer::Left;

/// Steps in time and in frequency of the three convolutions, whose kernels are 3 x 3.
const STEPS: [(usize, usize); 3] = [(1, 1), (2, 2), (1, 2)];
/// Frames computed at a time, so that what a layer hands to the next stays in the cache.
const FRAMES: usize = 4;

pub struct Embed<'a> {
    mels: usize,
    bands: usize,
    channels: usize,
    small: [Small<'a>; 2],
    last: Linear<'a>,
    /// Frames after a frame that the ConvNeXt block reads, as many as before it.
    pub ahead: usize,
    /// [taps, channels], the taps (time, band), and the bias.
    depthwise: (Vec<f32>, &'a [f32]),
    up: Linear<'a>,
    down: Linear<'a>,
    out: Linear<'a>,
    norm: Norm<'a>,
    swoosh_l: Swoosh,
    swoosh_r: Swoosh,
}

/// A 3 x 3 convolution of few channels, multiplied where the frames lie.
struct Small<'a> {
    /// [3 times, 3 bands, inputs, outputs]
    weight: Vec<f32>,
    bias: &'a [f32],
}

/// The number of patches along `frames` and across `bands`, without padding.
fn patches(frames: usize, bands: usize, step: (usize, usize)) -> (usize, usize) {
    ((frames - 3) / step.0 + 1, (bands - 3) / step.1 + 1)
}

impl<'a> Small<'a> {
    fn read(g: &Gguf<'a>, name: &str, inputs: usize, outputs: usize) -> Result<Self, String> {
        if !outputs.is_multiple_of(4) {
            return Err(format!("{name} has {outputs} channels; this runtime computes a multiple of 4"));
        }
        Ok(Small { weight: turned(g, &format!("{name}.weight"), outputs, 9 * inputs)?, bias: floats(g, &format!("{name}.bias"), &[outputs])? })
    }

    /// x [frames, bands, inputs] -> [along, across, outputs], activated.
    fn apply(&self, x: &[f32], bands: usize, step: (usize, usize), swoosh: &Swoosh) -> Vec<f32> {
        let outputs = self.bias.len();
        let part = self.weight.len() / 3;
        let inputs = part / outputs / 3;
        let line = bands * inputs;
        let (along, across) = patches(x.len() / line, bands, step);
        let mut y = self.bias.repeat(along * across);
        for (t, y) in y.chunks_exact_mut(across * outputs).enumerate() {
            for (k, w) in self.weight.chunks_exact(part).enumerate() {
                product(&x[(t * step.0 + k) * line..][..line], step.1 * inputs, w, outputs, across, 3 * inputs, outputs, y, outputs);
            }
            swoosh.apply(y);
        }
        y
    }
}

/// x [frames, bands, channels] with `around` bands of zeros on each side.
fn padded(x: &[f32], bands: usize, channels: usize, around: usize) -> Vec<f32> {
    let (line, wide) = (bands * channels, (bands + 2 * around) * channels);
    let mut y = vec![0f32; x.len() / line * wide];
    for (from, to) in x.chunks_exact(line).zip(y.chunks_exact_mut(wide)) {
        to[around * channels..][..line].copy_from_slice(from);
    }
    y
}

impl<'a> Embed<'a> {
    pub fn read(g: &Gguf<'a>, mels: usize, net: &Network) -> Result<Self, String> {
        let [a, b, channels] = net.embed_channels;
        let bands = patches(3, patches(3, mels, STEPS[1]).1, STEPS[2]).1;
        let kernel = net.convnext_kernel;
        if !channels.is_multiple_of(32) || kernel.is_multiple_of(2) {
            return Err(format!("a ConvNeXt block of {channels} channels and kernel {kernel} is not one this runtime computes"));
        }
        let name = |part: &str| format!("encoder_embed.{part}");
        Ok(Embed {
            mels,
            bands,
            channels,
            small: [Small::read(g, &name("conv.0"), 1, a)?, Small::read(g, &name("conv.4"), a, b)?],
            last: Linear::read(g, &name("conv.7"), 9 * b, channels)?,
            ahead: kernel / 2,
            depthwise: (turned(g, &name("convnext.depthwise_conv.weight"), channels, kernel * kernel)?,
                        floats(g, &name("convnext.depthwise_conv.bias"), &[channels])?),
            up: Linear::read(g, &name("convnext.pointwise_conv1"), channels, net.convnext_hidden)?,
            down: Linear::read(g, &name("convnext.pointwise_conv2"), net.convnext_hidden, channels)?,
            out: Linear::read(g, &name("out"), bands * channels, net.stacks[0].dim)?,
            norm: Norm::read(g, &name("out_norm"), net.stacks[0].dim)?,
            swoosh_l: net.swoosh_l,
            swoosh_r: net.swoosh_r,
        })
    }

    /// Log-mel frames read past the 2 T that T output frames advance by.
    pub fn reach(&self) -> usize {
        7 + 2 * self.ahead
    }

    /// The output frames of a whole utterance of `frames` log-mel frames.
    pub fn frames_of(&self, frames: usize) -> usize {
        (frames - 7) / 2
    }

    /// The state before any audio: the ConvNeXt block's input counts as zeros.
    pub fn start(&self) -> Left {
        Left::zeros(self.ahead, self.bands * self.channels)
    }

    /// The next log-mel [frames, mels] -> [(frames - reach) / 2, dim], or [frames_of(frames), dim] where the audio `ends`
    /// with them and zeros take the place of the frames ahead.
    pub fn forward(&self, mel: &[f32], left: &mut Left, ends: bool) -> Vec<f32> {
        let x = self.small[0].apply(&padded(mel, self.mels, 1, 1), self.mels + 2, STEPS[0], &self.swoosh_r);
        let x = self.small[1].apply(&x, self.mels, STEPS[1], &self.swoosh_r);
        let mut x = self.convolve(&x);
        let line = self.bands * self.channels;
        if ends {
            x.resize(x.len() + self.ahead * line, 0.0);
        }
        let ahead = x.split_off(x.len() - self.ahead * line);
        let mut around = left.join(x.clone());
        around.extend(ahead);
        self.convnext(&mut x, &around);
        let mut y = self.out.apply(&x);
        self.norm.apply(&mut y);
        y
    }

    /// The last 3 x 3 convolution, whose patches are gathered for a product over all their values at once.
    fn convolve(&self, x: &[f32]) -> Vec<f32> {
        let part = self.last.inputs / 3;
        let across = patches(3, self.mels, STEPS[1]).1;
        let line = across * part / 3;
        let (along, bands) = patches(x.len() / line, across, STEPS[2]);
        let mut y = Vec::with_capacity(along * bands * self.channels);
        let mut gathered = vec![0f32; FRAMES * bands * self.last.inputs];
        for t in (0..along).step_by(FRAMES) {
            let rows = (along - t).min(FRAMES) * bands;
            for (r, patch) in gathered.chunks_exact_mut(self.last.inputs).take(rows).enumerate() {
                for (k, to) in patch.chunks_exact_mut(part).enumerate() {
                    to.copy_from_slice(&x[((t + r / bands) * STEPS[2].0 + k) * line + r % bands * STEPS[2].1 * part / 3..][..part]);
                }
            }
            y.extend(self.last.apply(&gathered[..rows * self.last.inputs]));
        }
        self.swoosh_r.apply(&mut y);
        y
    }

    /// x += the ConvNeXt block of x, `around` being x with `ahead` frames more on each side.
    fn convnext(&self, x: &mut [f32], around: &[f32]) {
        let (bands, channels, kernel) = (self.bands, self.channels, 2 * self.ahead + 1);
        let (line, wide) = (bands * channels, (bands + 2 * self.ahead) * channels);
        let around = padded(around, bands, channels, self.ahead);
        let taps: Vec<usize> = (0..kernel * kernel).map(|k| k / kernel * wide + k % kernel * channels).collect();
        let mut near = vec![0f32; FRAMES * line];
        for (chunk, x) in x.chunks_mut(FRAMES * line).enumerate() {
            let near = &mut near[..x.len()];
            for (r, near) in near.chunks_exact_mut(line).enumerate() {
                depthwise(&around[(chunk * FRAMES + r) * wide..], channels, &taps, &self.depthwise.0, self.depthwise.1, bands, near);
            }
            let mut hidden = self.up.apply(near);
            self.swoosh_l.apply(&mut hidden);
            ops::add(x, &self.down.apply(&hidden));
        }
    }
}
