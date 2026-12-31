//! The encoder: stacks of layers, all but the first over fewer frames, each of those joined to its input again by a bypass.
//! A whole utterance is read as one chunk with nothing to its left, so both modes run the same code.
use chibi_core::gguf::{Gguf, floats};
use chibi_core::ops;

use crate::config::{Config, Stack};
use crate::layer::{Layer, LayerState, bypass};
use crate::layout::layer_name;

/// The last `keep` rows of one module's input, which its next chunk sees to its left.
pub struct Left {
    keep: usize,
    width: usize,
    rows: Vec<f32>,
}

impl Left {
    /// With no rows yet.
    pub fn new(keep: usize, width: usize) -> Self {
        Left { keep, width, rows: Vec::new() }
    }

    /// With `keep` rows of zeros.
    pub fn zeros(keep: usize, width: usize) -> Self {
        Left { keep, width, rows: vec![0.0; keep * width] }
    }

    /// `x` after the rows held; the last of the result are held for the next chunk.
    pub fn join(&mut self, x: Vec<f32>) -> Vec<f32> {
        let joined = if self.rows.is_empty() { x } else { [std::mem::take(&mut self.rows), x].concat() };
        self.rows = joined[joined.len().saturating_sub(self.keep * self.width)..].to_vec();
        joined
    }
}

/// Icefall's CompactRelPositionalEncoding of the distances -(frames - 1)..frames, [2 · frames - 1, width]: cosines and
/// sines of an angle that grows ever more slowly with the distance, and 1 in the last place.
pub struct Distances {
    values: Vec<f32>,
    width: usize,
}

impl Distances {
    pub fn new(frames: usize, width: usize) -> Self {
        let near = (width as f64).sqrt();
        let scale = width as f64 / (2.0 * std::f64::consts::PI);
        let mut values = vec![0f32; (2 * frames - 1) * width];
        for d in 0..frames {
            let angle = (near * ((d as f64 + near).ln() - near.ln()) / scale).atan();
            for k in 0..width / 2 {
                let (sin, cos) = (angle * (k + 1) as f64).sin_cos();
                for (row, sin) in [(frames - 1 + d, sin), (frames - 1 - d, -sin)] {
                    values[row * width + 2 * k] = cos as f32;
                    values[row * width + 2 * k + 1] = sin as f32;
                }
            }
            for row in [frames - 1 + d, frames - 1 - d] {
                values[(row + 1) * width - 1] = 1.0;
            }
        }
        Distances { values, width }
    }

    /// Those from -(sources - 1) to targets - 1, source minus target, of `targets` frames that see `sources`.
    pub fn between(&self, sources: usize, targets: usize) -> &[f32] {
        let zero = self.values.len() / self.width / 2;
        &self.values[(zero + 1 - sources) * self.width..(zero + targets) * self.width]
    }
}

struct Layers<'a> {
    stack: Stack,
    layers: Vec<Layer<'a>>,
    /// The weights of the frames that become one, and the scale of the stack's part in its output.
    slower: Option<(Vec<f32>, &'a [f32])>,
}

pub struct Zipformer<'a> {
    stacks: Vec<Layers<'a>>,
    downsample: Vec<f32>,
}

/// What the encoder keeps between chunks.
pub struct State {
    layers: Vec<Vec<LayerState>>,
    distances: Distances,
}

/// The softmax of a tensor of `count` values.
fn shares(g: &Gguf, name: &str, count: usize) -> Result<Vec<f32>, String> {
    let mut w = floats(g, name, &[count])?.to_vec();
    ops::softmax(&mut w, 1.0);
    Ok(w)
}

impl<'a> Zipformer<'a> {
    pub fn read(g: &Gguf<'a>, c: &Config) -> Result<Self, String> {
        let stacks = c.network.stacks.iter().enumerate().map(|(s, stack)| Ok(Layers {
            layers: (0..stack.layers).map(|k| Layer::read(g, &layer_name(s, stack, k), stack, &c.network)).collect::<Result<_, String>>()?,
            slower: if stack.downsample == 1 { None } else {
                let name = format!("encoder.encoders.{s}");
                Some((shares(g, &format!("{name}.downsample.bias"), stack.downsample)?,
                      floats(g, &format!("{name}.out_combiner.bypass_scale"), &[stack.dim])?))
            },
            stack: stack.clone(),
        })).collect::<Result<_, String>>()?;
        Ok(Zipformer { stacks, downsample: shares(g, "encoder.downsample_output.bias", c.network.output_downsample)? })
    }

    /// The state before any audio, for chunks of up to `chunk` frames whose attention sees `left` past ones.
    pub fn start(&self, chunk: usize, left: usize) -> State {
        State {
            layers: self.stacks.iter().map(|s| s.layers.iter().map(|l| l.start(left / s.stack.downsample)).collect()).collect(),
            distances: Distances::new(left + chunk, self.stacks[0].stack.encoding),
        }
    }

    /// About the most bytes that `forward` holds for `frames` frames read as one chunk: each head's weights between all of
    /// them, and 10 KB a frame for the rest, which took 8 (225 s of audio, 2026-12-31).
    pub fn bytes(&self, frames: usize) -> u64 {
        let weights = self.stacks.iter().map(|s| s.stack.heads as u64 * (frames.div_ceil(s.stack.downsample) as u64).pow(2) * 4).max();
        weights.unwrap_or(0) + 10240 * frames as u64
    }

    /// The next [frames, first stack's dim] at 50 frames a second -> [valid / 2 rounded up, last stack's dim]. The frames
    /// from `valid` on are the padding of a whole utterance. `see` gets each stack's output without them.
    pub fn forward(&self, mut x: Vec<f32>, valid: usize, state: &mut State, see: &mut dyn FnMut(usize, &[f32])) -> Vec<f32> {
        let mut dim = self.stacks[0].stack.dim;
        for (s, (stack, states)) in self.stacks.iter().zip(&mut state.layers).enumerate() {
            x = resized(x, dim, stack.stack.dim);
            dim = stack.stack.dim;
            x = stack.forward(x, valid, states, &state.distances);
            see(s, &x[..valid * dim]);
        }
        let mut out = downsampled(&x, dim, &self.downsample);
        out.truncate(valid.div_ceil(self.downsample.len()) * dim);
        out
    }
}

impl Layers<'_> {
    fn forward(&self, mut x: Vec<f32>, valid: usize, states: &mut [LayerState], distances: &Distances) -> Vec<f32> {
        let dim = self.stack.dim;
        let mut run = |x: &mut [f32], valid| self.layers.iter().zip(&mut *states).for_each(|(layer, state)| layer.forward(x, valid, distances, state));
        let Some((weights, scale)) = &self.slower else {
            run(&mut x, valid);
            return x;
        };
        let mut slow = downsampled(&x, dim, weights);
        // A group is the audio's when its first frame is, so the last of them may have padding mixed in.
        run(&mut slow, valid.div_ceil(weights.len()));
        let mut y = vec![0f32; x.len()];
        for (t, y) in y.chunks_exact_mut(dim).enumerate() {
            y.copy_from_slice(&slow[t / weights.len() * dim..][..dim]);
        }
        bypass(&mut y, &x, scale);
        y
    }
}

/// Frames with the channels past the last left out, or zeros in their place.
fn resized(x: Vec<f32>, from: usize, to: usize) -> Vec<f32> {
    if from == to {
        return x;
    }
    let mut y = vec![0f32; x.len() / from * to];
    let kept = from.min(to);
    for (x, y) in x.chunks_exact(from).zip(y.chunks_exact_mut(to)) {
        y[..kept].copy_from_slice(&x[..kept]);
    }
    y
}

/// The weighted sums of as many frames as there are weights, the last frame standing in for those past it.
fn downsampled(x: &[f32], dim: usize, weights: &[f32]) -> Vec<f32> {
    let frames = x.len() / dim;
    let mut y = vec![0f32; frames.div_ceil(weights.len()) * dim];
    for (t, y) in y.chunks_exact_mut(dim).enumerate() {
        for (k, w) in weights.iter().enumerate() {
            let from = (t * weights.len() + k).min(frames - 1);
            ops::add_scaled(y, &x[from * dim..][..dim], *w);
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn left_gives_the_last_rows_seen_however_the_input_is_cut() {
        let x: Vec<f32> = (0..60).map(|v| v as f32).collect();
        for keep in [0, 3, 8] {
            for cut in [2, 6, 10] {
                let (mut left, mut at) = (Left::zeros(keep, 2), 0);
                let before: Vec<f32> = vec![0.0; 2 * keep];
                let all = [before, x.clone()].concat();
                for chunk in x.chunks(cut) {
                    at += chunk.len();
                    assert_eq!(left.join(chunk.to_vec()), all[at - chunk.len()..at + 2 * keep]);
                }
            }
        }
    }

    #[test]
    fn distances_do_not_depend_on_how_many_frames_there_are() {
        let (few, many) = (Distances::new(5, 6), Distances::new(40, 6));
        for (sources, targets) in [(5, 5), (5, 2), (3, 1), (2, 2)] {
            let rows = few.between(sources, targets);
            assert_eq!(rows.len(), (sources + targets - 1) * 6);
            assert_eq!(rows, many.between(sources, targets));
        }
    }
}
