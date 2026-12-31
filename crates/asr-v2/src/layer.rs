//! One Zipformer2 layer over frames [frames, dim]. Its attention weights are computed once and used three times.
use chibi_core::gguf::Gguf;
use chibi_core::ops;

use crate::config::{Network, Stack};
use crate::convolution::Convolution;
use crate::kernels::activation::{Swoosh, tanh_gate};
use crate::kernels::linear::Linear;
use crate::kernels::product::{add_shifted, product, squared_distance};
use crate::layout::floats;
use crate::zipformer::{Distances, Left};

/// Frames that go through a feed-forward module at a time, so that its hidden values stay in the cache.
const FRAMES: usize = 32;

/// Icefall's BiasNorm: a frame divided by the root mean square of its distance from the bias, times a scale.
pub struct Norm<'a> {
    bias: &'a [f32],
    scale: f32,
}

impl<'a> Norm<'a> {
    pub fn read(g: &Gguf<'a>, name: &str, dim: usize) -> Result<Self, String> {
        Ok(Norm { bias: floats(g, &format!("{name}.bias"), &[dim])?, scale: floats(g, &format!("{name}.log_scale"), &[1])?[0].exp() })
    }

    pub fn apply(&self, x: &mut [f32]) {
        for row in x.chunks_exact_mut(self.bias.len()) {
            let scale = self.scale / (squared_distance(row, self.bias) / row.len() as f32).sqrt();
            row.iter_mut().for_each(|v| *v *= scale);
        }
    }
}

/// x = before + (x - before) · scale, channel by channel.
pub fn bypass(x: &mut [f32], before: &[f32], scale: &[f32]) {
    for (x, before) in x.chunks_exact_mut(scale.len()).zip(before.chunks_exact(scale.len())) {
        for ((x, before), scale) in x.iter_mut().zip(before).zip(scale) {
            *x = before + (*x - before) * scale;
        }
    }
}

struct FeedForward<'a> {
    into: Linear<'a>,
    swoosh: Swoosh,
    out: Linear<'a>,
}

impl<'a> FeedForward<'a> {
    fn read(g: &Gguf<'a>, name: &str, dim: usize, hidden: usize, net: &Network) -> Result<Self, String> {
        Ok(FeedForward { into: Linear::read(g, &format!("{name}.in_proj"), dim, hidden)?, swoosh: net.swoosh_l,
                         out: Linear::read(g, &format!("{name}.out_proj"), hidden, dim)? })
    }

    fn add(&self, x: &mut [f32]) {
        for x in x.chunks_mut(FRAMES * self.into.inputs) {
            let mut hidden = self.into.apply(x);
            self.swoosh.apply(&mut hidden);
            ops::add(x, &self.out.apply(&hidden));
        }
    }
}

/// Attention weights [heads, targets, stride], of which the first `sources` in each row are used: those of the audio.
struct Weights {
    values: Vec<f32>,
    targets: usize,
    sources: usize,
    stride: usize,
}

pub struct Layer<'a> {
    stack: Stack,
    /// Each head's queries, then each one's keys, then what each asks of the distances.
    asks: Linear<'a>,
    position: Linear<'a>,
    attend: [(Linear<'a>, Linear<'a>); 2],
    gate: (Linear<'a>, Linear<'a>),
    convolutions: [Convolution<'a>; 2],
    feedforward: [FeedForward<'a>; 3],
    middle: &'a [f32],
    norm: Norm<'a>,
    bypass: &'a [f32],
}

/// What a layer keeps between chunks: the keys, the values of its three attentions, and its convolutions' input.
pub struct LayerState {
    key: Left,
    gated: Left,
    values: [Left; 2],
    convolutions: [Left; 2],
}

impl<'a> Layer<'a> {
    pub fn read(g: &Gguf<'a>, name: &str, stack: &Stack, net: &Network) -> Result<Self, String> {
        let (dim, heads, gated) = (stack.dim, stack.heads, stack.nonlin_attention);
        let attend = |n: usize| {
            let name = format!("{name}.self_attn{n}");
            Ok::<_, String>((Linear::read(g, &format!("{name}.in_proj"), dim, heads * stack.value)?,
                             Linear::read(g, &format!("{name}.out_proj"), heads * stack.value, dim)?))
        };
        let convolution = |n: usize| Convolution::read(g, &format!("{name}.conv_module{n}"), stack, net);
        let feedforward = |n: usize| FeedForward::read(g, &format!("{name}.feed_forward{n}"), dim, stack.feedforward[n - 1], net);
        Ok(Layer {
            asks: Linear::read(g, &format!("{name}.self_attn_weights.in_proj"), dim, heads * (2 * stack.query + stack.position))?,
            position: Linear::without_bias(g, &format!("{name}.self_attn_weights.linear_pos"), stack.encoding, heads * stack.position)?,
            attend: [attend(1)?, attend(2)?],
            gate: (Linear::read(g, &format!("{name}.nonlin_attention.in_proj"), dim, 3 * gated)?,
                   Linear::read(g, &format!("{name}.nonlin_attention.out_proj"), gated, dim)?),
            convolutions: [convolution(1)?, convolution(2)?],
            feedforward: [feedforward(1)?, feedforward(2)?, feedforward(3)?],
            middle: floats(g, &format!("{name}.bypass_mid.bypass_scale"), &[dim])?,
            norm: Norm::read(g, &format!("{name}.norm"), dim)?,
            bypass: floats(g, &format!("{name}.bypass.bypass_scale"), &[dim])?,
            stack: stack.clone(),
        })
    }

    /// The state before any audio; attention will see `left` past frames.
    pub fn start(&self, left: usize) -> LayerState {
        let s = &self.stack;
        LayerState {
            key: Left::new(left, s.heads * s.query),
            gated: Left::new(left, s.nonlin_attention),
            values: std::array::from_fn(|_| Left::new(left, s.heads * s.value)),
            convolutions: std::array::from_fn(|n| self.convolutions[n].start()),
        }
    }

    /// The frames of x from `valid` on are padding: computed as the others, but seen by no other frame.
    pub fn forward(&self, x: &mut [f32], valid: usize, distances: &Distances, state: &mut LayerState) {
        let before = x.to_vec();
        let weights = self.weigh(x, valid, distances, &mut state.key);
        self.feedforward[0].add(x);
        self.add_gated(x, &weights, &mut state.gated);
        self.add_attended(0, x, &weights, &mut state.values[0]);
        self.convolutions[0].add(x, valid, &mut state.convolutions[0]);
        self.feedforward[1].add(x);
        bypass(x, &before, self.middle);
        self.add_attended(1, x, &weights, &mut state.values[1]);
        self.convolutions[1].add(x, valid, &mut state.convolutions[1]);
        self.feedforward[2].add(x);
        self.norm.apply(x);
        bypass(x, &before, self.bypass);
    }

    fn weigh(&self, x: &[f32], valid: usize, distances: &Distances, left: &mut Left) -> Weights {
        let Stack { heads, query, position, .. } = self.stack;
        let asks = self.asks.apply(x);
        let (width, keys) = (self.asks.outputs, heads * query);
        let keys = left.join(asks.chunks_exact(width).flat_map(|row| &row[keys..2 * keys]).copied().collect());
        let (targets, sources) = (x.len() / self.stack.dim, keys.len() / (heads * query));
        let (stride, seen) = (sources.next_multiple_of(4), sources - targets + valid);
        let spans = sources + targets - 1;
        // [spans, heads · position] -> [heads · position, spans]
        let shifts = columns(&self.position.apply(distances.between(sources, targets)), heads * position, 0, heads * position, spans);
        let mut values = vec![0f32; heads * targets * stride];
        for (h, scores) in values.chunks_exact_mut(targets * stride).enumerate() {
            let keys = columns(&keys, heads * query, h * query, query, stride);
            product(&asks[h * query..], width, &keys, stride, targets, query, stride, scores, stride);
            let shifts = &shifts[h * position * spans..][..position * spans];
            for (t, row) in scores.chunks_exact_mut(stride).enumerate() {
                let asked = &asks[t * width + 2 * heads * query + h * position..][..position];
                add_shifted(asked, shifts, spans, targets - 1 - t, &mut row[..seen]);
                ops::softmax(&mut row[..seen], 1.0);
            }
        }
        Weights { values, targets, sources: seen, stride }
    }

    fn add_attended(&self, n: usize, x: &mut [f32], weights: &Weights, left: &mut Left) {
        let (into, out) = &self.attend[n];
        let (width, each) = (into.outputs, self.stack.value);
        let values = left.join(into.apply(x));
        let mut y = vec![0f32; weights.targets * width];
        for (h, w) in weights.values.chunks_exact(weights.targets * weights.stride).enumerate() {
            product(w, weights.stride, &values[h * each..], width, weights.targets, weights.sources, each, &mut y[h * each..], width);
        }
        ops::add(x, &out.apply(&y));
    }

    /// Attention by the first head alone, between two gates.
    fn add_gated(&self, x: &mut [f32], weights: &Weights, left: &mut Left) {
        let (into, out) = &self.gate;
        let c = out.inputs;
        let wide = into.apply(x);
        let mut values = vec![0f32; weights.targets * c];
        for (line, to) in wide.chunks_exact(3 * c).zip(values.chunks_exact_mut(c)) {
            tanh_gate(&line[c..2 * c], &line[..c], to);
        }
        let mut y = vec![0f32; weights.targets * c];
        product(&weights.values, weights.stride, &left.join(values), c, weights.targets, weights.sources, c, &mut y, c);
        for (line, y) in wide.chunks_exact(3 * c).zip(y.chunks_exact_mut(c)) {
            y.iter_mut().zip(&line[2 * c..]).for_each(|(y, gate)| *y *= gate);
        }
        ops::add(x, &out.apply(&y));
    }
}

/// Columns from..from + count of x, whose rows are `width` long, as rows of `stride` values, zeros past the last row of x.
fn columns(x: &[f32], width: usize, from: usize, count: usize, stride: usize) -> Vec<f32> {
    let mut y = vec![0f32; count * stride];
    for (r, row) in x.chunks_exact(width).enumerate() {
        for (c, v) in row[from..from + count].iter().enumerate() {
            y[c * stride + r] = *v;
        }
    }
    y
}
