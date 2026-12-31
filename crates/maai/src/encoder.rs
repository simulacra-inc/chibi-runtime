//! CPC (Rivière et al. 2020): five strided convolutions from 16 kHz samples to 100 frames a second and an LSTM, for the two
//! speakers. Each convolution keeps the frames its next output still needs, so a step computes nothing twice and gives
//! exactly what one pass over the whole recording gives.
use chibi_core::fastmath;
use chibi_core::gguf::{Gguf, floats};

use crate::packed::Packed;

/// Samples of one step, 80 ms.
pub const STEP: usize = 1280;
pub const WIDTH: usize = 256;
/// What a model reads of the LSTM in a step: 3 frames from before, or 4 of zeros, and the new.
pub const FRAMES: usize = 11;
/// Taps, stride and zeros before the first frame of each convolution.
const CONVS: [(usize, usize, usize); 5] = [(10, 5, 3), (8, 4, 2), (4, 2, 1), (4, 2, 1), (4, 2, 1)];
const GATES: usize = 4 * WIDTH;

struct Conv<'a> {
    product: Packed,
    weight: &'a [f32],
    bias: &'a [f32],
    taps: usize,
    stride: usize,
}

impl Conv<'_> {
    /// The outputs whose inputs are all there; `kept` is left with the frames the next output starts from.
    fn run(&self, kept: &mut Vec<f32>, new: &[f32]) -> Vec<f32> {
        let width = self.product.inputs / self.taps;
        let x = [&kept[..], new].concat();
        let frames = x.len() / width;
        let n = if frames < self.taps { 0 } else { (frames - self.taps) / self.stride + 1 };
        let mut y = self.product.apply(&x, self.stride * width, n);
        *kept = x[n * self.stride * width..].to_vec();
        for row in y.chunks_exact_mut(WIDTH) {
            self.norm_relu(row);
        }
        y
    }

    /// CPC's ChannelNorm, whose variance is divided by one less than the width, and the rectifier.
    fn norm_relu(&self, row: &mut [f32]) {
        let mean = sum(row, |v| v) / WIDTH as f32;
        let variance = sum(row, |v| (v - mean) * (v - mean)) / (WIDTH - 1) as f32;
        let scale = 1.0 / (variance + 1e-5).sqrt();
        for ((v, w), b) in row.iter_mut().zip(self.weight).zip(self.bias) {
            *v = ((*v - mean) * scale * w + b).max(0.0);
        }
    }
}

/// Eight partial sums, which the compiler turns into SIMD.
fn sum(row: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let mut acc = [0f32; 8];
    for c in row.as_chunks::<8>().0 {
        for j in 0..8 {
            acc[j] += f(c[j]);
        }
    }
    acc.iter().sum()
}

pub struct Encoder<'a> {
    convs: Vec<Conv<'a>>,
    /// The LSTM's gates from a frame, and from its last output.
    heard: Packed,
    recalled: Packed,
    /// The gates from a frame of digital silence, once every convolution has only silence behind it.
    silent: Vec<f32>,
}

/// One speaker's sound so far, as far as the frames to come depend on it.
struct Channel {
    kept: [Vec<f32>; 5],
    /// Whether the last whole step was digital silence, after which another gives eight times the same frame.
    silent: bool,
}

impl Channel {
    fn new() -> Self {
        Channel { kept: std::array::from_fn(|i| vec![0.0; CONVS[i].2 * if i == 0 { 1 } else { WIDTH }]), silent: false }
    }
}

pub struct State {
    channels: [Channel; 2],
    /// [2 speakers][WIDTH]
    hidden: Vec<f32>,
    cell: Vec<f32>,
    /// The LSTM's last outputs of each speaker, which the models read again.
    context: [Vec<f32>; 2],
}

impl State {
    pub fn new() -> Self {
        State { channels: [Channel::new(), Channel::new()], hidden: vec![0.0; 2 * WIDTH], cell: vec![0.0; 2 * WIDTH],
                context: std::array::from_fn(|_| vec![0.0; 4 * WIDTH]) }
    }
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> Encoder<'a> {
    pub fn read(g: &Gguf<'a>) -> Result<Self, String> {
        let convs = CONVS.iter().enumerate().map(|(i, &(taps, stride, _))| {
            let (conv, norm) = (format!("cpc.gEncoder.conv{i}"), format!("cpc.gEncoder.batchNorm{i}"));
            let inputs = taps * if i == 0 { 1 } else { WIDTH };
            Ok(Conv {
                product: Packed::read(g, &format!("{conv}.weight"), &format!("{conv}.bias"), inputs, WIDTH)?,
                weight: floats(g, &format!("{norm}.weight"), &[WIDTH])?,
                bias: floats(g, &format!("{norm}.bias"), &[WIDTH])?,
                taps,
                stride,
            })
        }).collect::<Result<_, String>>()?;
        let gates = |of: &str| Packed::read(g, &format!("cpc.gAR.baseNet.weight_{of}_l0"), &format!("cpc.gAR.baseNet.bias_{of}_l0"), WIDTH, GATES);
        let mut encoder = Encoder { convs, heard: gates("ih")?, recalled: gates("hh")?, silent: Vec::new() };
        let mut channel = Channel::new();
        encoder.hear(&mut channel, &[0.0; STEP]);
        encoder.silent = encoder.hear(&mut channel, &[0.0; STEP])[7 * GATES..].to_vec();
        Ok(encoder)
    }

    /// The LSTM's gates from each frame that the samples complete.
    fn hear(&self, channel: &mut Channel, samples: &[f32]) -> Vec<f32> {
        let mut x = self.convs[0].run(&mut channel.kept[0], samples);
        for (conv, kept) in self.convs.iter().zip(&mut channel.kept).skip(1) {
            x = conv.run(kept, &x);
        }
        self.heard.apply(&x, WIDTH, x.len() / WIDTH)
    }

    /// STEP samples of each speaker -> [FRAMES, WIDTH] of each, ending with this step's frames. The first step gives 7 frames
    /// and each other 8, since the frame at a step's end needs samples of the next.
    pub fn step(&self, state: &mut State, sound: [&[f32]; 2]) -> [Vec<f32>; 2] {
        let heard: [Vec<f32>; 2] = std::array::from_fn(|c| {
            let channel = &mut state.channels[c];
            let silent = sound[c].iter().all(|v| *v == 0.0);
            // The frames kept by the convolutions are already those of silence, and stay so.
            let gates = if silent && channel.silent { self.silent.repeat(8) } else { self.hear(channel, sound[c]) };
            channel.silent = silent;
            gates
        });
        let mut out = std::mem::take(&mut state.context);
        for t in 0..heard[0].len() / GATES {
            let recalled = self.recalled.apply(&state.hidden, WIDTH, 2);
            for c in 0..2 {
                let (hidden, cell) = (&mut state.hidden[c * WIDTH..][..WIDTH], &mut state.cell[c * WIDTH..][..WIDTH]);
                lstm(&heard[c][t * GATES..][..GATES], &recalled[c * GATES..][..GATES], hidden, cell);
                out[c].extend_from_slice(hidden);
            }
        }
        state.context = std::array::from_fn(|c| out[c][out[c].len() - 3 * WIDTH..].to_vec());
        out
    }
}

/// One step of an LSTM from the two parts of its gates, in PyTorch's order: input, forget, new cell, output.
fn lstm(heard: &[f32], recalled: &[f32], hidden: &mut [f32], cell: &mut [f32]) {
    let sigmoid = |v: f32| 1.0 / (1.0 + fastmath::exp(-v));
    let tanh = |v: f32| 1.0 - 2.0 / (1.0 + fastmath::exp(2.0 * v));
    let mut g = [0f32; GATES];
    for ((g, a), b) in g.iter_mut().zip(heard).zip(recalled) {
        *g = a + b;
    }
    let (input, rest) = g.split_at(WIDTH);
    let (forget, rest) = rest.split_at(WIDTH);
    let (new, output) = rest.split_at(WIDTH);
    for i in 0..WIDTH {
        cell[i] = sigmoid(forget[i]) * cell[i] + sigmoid(input[i]) * tanh(new[i]);
        hidden[i] = sigmoid(output[i]) * tanh(cell[i]);
    }
}
