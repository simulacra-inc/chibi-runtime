//! What each model has of its own up to its heads: a convolution that takes the encoder's 100 frames a second to 12.5, and a
//! transformer, first over each speaker alone and then with each reading the other.
use chibi_core::gguf::{Gguf, floats};
use chibi_core::layer::Linear;
use chibi_core::ops;

use crate::attention::{Attention, Past};
use crate::encoder::{FRAMES, WIDTH};
use crate::layout::Sizes;

/// Taps and stride of the convolution, and the frames it gives of FRAMES.
const TAPS: usize = 5;
const STRIDE: usize = 2;
const PATCHES: usize = (FRAMES - TAPS) / STRIDE + 1;

pub struct Norm<'a> {
    weight: &'a [f32],
    bias: &'a [f32],
}

impl<'a> Norm<'a> {
    pub fn read(g: &Gguf<'a>, name: &str, width: usize) -> Result<Self, String> {
        Ok(Norm { weight: floats(g, &format!("{name}.weight"), &[width])?, bias: floats(g, &format!("{name}.bias"), &[width])? })
    }

    pub fn of(&self, x: &[f32]) -> Vec<f32> {
        ops::normed(x, self.weight, self.bias)
    }
}

/// Attention to the other speaker, with the norms of what asks and of what is read.
struct Cross<'a> {
    attention: Attention<'a>,
    asks: Norm<'a>,
    read: Norm<'a>,
}

struct Layer<'a> {
    own: Attention<'a>,
    own_norm: Norm<'a>,
    other: Option<Cross<'a>>,
    norm: Norm<'a>,
    up: Linear<'a>,
    down: Linear<'a>,
}

impl<'a> Layer<'a> {
    fn read(g: &Gguf<'a>, name: &str, crossed: bool, sizes: &Sizes) -> Result<Self, String> {
        let norm = |n: &str| Norm::read(g, &format!("{name}.{n}"), WIDTH);
        let attention = |n: &str| Attention::read(g, &format!("{name}.{n}"), sizes.window);
        let other = if crossed {
            Some(Cross { attention: attention("mha_cross")?, asks: norm("ln_src_attn")?, read: norm("ln_src_kv")? })
        } else {
            None
        };
        Ok(Layer {
            own: attention("mha")?,
            own_norm: norm("ln_self_attn")?,
            other,
            norm: norm("ln_ffnetwork")?,
            up: Linear::without_bias(g, &format!("{name}.ffnetwork.0"), WIDTH, sizes.feedforward)?,
            down: Linear::without_bias(g, &format!("{name}.ffnetwork.3"), sizes.feedforward, WIDTH)?,
        })
    }
}

pub struct Trunk<'a> {
    downsample: Linear<'a>,
    downsample_norm: Norm<'a>,
    project: Linear<'a>,
    layers: Vec<Layer<'a>>,
    combine: [Linear<'a>; 2],
    combine_norm: Norm<'a>,
    window: usize,
}

pub struct State {
    /// Of each attention in the order they run.
    past: Vec<[Past; 2]>,
    t: usize,
}

impl State {
    /// Of a stream that has heard nothing; what `past` holds is not read before it is written again.
    pub fn reset(&mut self) {
        self.t = 0;
    }
}

/// What a step gives the heads: both speakers together [WIDTH], and each alone [2 speakers, WIDTH].
pub struct Output {
    pub both: Vec<f32>,
    pub each: Vec<f32>,
}

impl<'a> Trunk<'a> {
    pub fn read(g: &Gguf<'a>, model: &str, sizes: &Sizes) -> Result<Self, String> {
        let at = |p: &str| format!("{model}.{p}");
        let alone = (0..sizes.alone).map(|i| Layer::read(g, &at(&format!("ar_channel.layers.{i}")), false, sizes));
        let crossed = (0..sizes.crossed).map(|i| Layer::read(g, &at(&format!("ar.layers.{i}")), true, sizes));
        let combine = |p: &str| Linear::without_bias(g, &at(&format!("ar.combinator.{p}")), WIDTH, WIDTH);
        Ok(Trunk {
            downsample: Linear::read(g, &at("encoders.cpc12.enc.downsample.1"), TAPS * WIDTH, WIDTH)?,
            downsample_norm: Norm::read(g, &at("encoders.cpc12.enc.downsample.2.ln"), WIDTH)?,
            project: Linear::read(g, &at("proj.cpc12"), PATCHES * WIDTH, WIDTH)?,
            layers: alone.chain(crossed).collect::<Result<_, _>>()?,
            combine: [combine("h0_a")?, combine("h0_b")?],
            combine_norm: Norm::read(g, &at("ar.combinator.ln"), WIDTH)?,
            window: sizes.window,
        })
    }

    pub fn state(&self) -> State {
        let attentions = self.layers.iter().map(|l| 1 + usize::from(l.other.is_some())).sum();
        State { past: (0..attentions).map(|_| [Past::new(self.window), Past::new(self.window)]).collect(), t: 0 }
    }

    /// The encoder's frames of two speakers -> what the transformer reads, [2 speakers, WIDTH].
    pub fn input(&self, frames: [&[f32]; 2]) -> Vec<f32> {
        let mut patches = Vec::with_capacity(2 * PATCHES * TAPS * WIDTH);
        for frames in frames {
            assert!(frames.len() == FRAMES * WIDTH);
            (0..PATCHES).for_each(|p| patches.extend_from_slice(&frames[p * STRIDE * WIDTH..][..TAPS * WIDTH]));
        }
        let mut y = self.downsample_norm.of(&self.downsample.apply(&patches));
        ops::gelu(&mut y);
        ops::layer_norm(&mut y, &[1.0; PATCHES * WIDTH], &[0.0; PATCHES * WIDTH]);
        let mut x = self.project.apply(&y);
        x.iter_mut().for_each(|v| *v = v.max(0.0));
        x
    }

    pub fn step(&self, state: &mut State, mut x: Vec<f32>) -> Output {
        let t = state.t;
        state.t += 1;
        let mut past = state.past.iter_mut();
        for layer in &self.layers {
            let other = layer.other.as_ref().map(|cross| (cross, cross.read.of(&[&x[WIDTH..], &x[..WIDTH]].concat())));
            let z = layer.own_norm.of(&x);
            ops::add(&mut x, &layer.own.run(&z, &z, past.next().unwrap(), t));
            if let Some((cross, source)) = other {
                let asks = cross.asks.of(&x);
                ops::add(&mut x, &cross.attention.run(&asks, &source, past.next().unwrap(), t));
            }
            let mut z = layer.up.apply(&layer.norm.of(&x));
            ops::gelu(&mut z);
            ops::add(&mut x, &layer.down.apply(&z));
        }
        let mut both = vec![0f32; WIDTH];
        for (combine, x) in self.combine.iter().zip(x.chunks_exact(WIDTH)) {
            let mut y = self.combine_norm.of(&combine.apply(x));
            ops::gelu(&mut y);
            ops::add(&mut both, &y);
        }
        Output { both, each: x }
    }
}
