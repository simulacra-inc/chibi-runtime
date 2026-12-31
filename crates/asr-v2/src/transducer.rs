//! The predictor, which sees only the last tokens, and the joiner, which scores every next token for a frame and them.
use chibi_core::gguf::Gguf;
use chibi_core::linear::row_of;
use chibi_core::ops;
use chibi_core::weights::Weights;

use crate::config::Config;
use crate::kernels::activation::tanh;
use crate::kernels::linear::Linear;
use crate::layout::{floats, weights};

pub const BLANK: u32 = 0;

pub struct Transducer<'a> {
    pub vocab: usize,
    context: usize,
    group: usize,
    embedding: Weights<'a>,
    /// [channels, group, context]
    convolution: &'a [f32],
    encoder: Linear<'a>,
    decoder: Linear<'a>,
    output: Linear<'a>,
}

impl<'a> Transducer<'a> {
    pub fn read(g: &Gguf<'a>, c: &Config) -> Result<Self, String> {
        let (net, vocab) = (&c.network, c.tokens.len());
        let (dim, group, context) = (net.predictor_dim, net.predictor_group, net.predictor_context);
        if context == 0 || group == 0 || dim % group != 0 {
            return Err(format!("a predictor of {dim} channels in groups of {group} over {context} tokens is not one this runtime computes"));
        }
        Ok(Transducer {
            vocab,
            context,
            group,
            embedding: weights(g, "decoder.embedding.weight", &[vocab, dim])?,
            convolution: floats(g, "decoder.conv.weight", &[dim, group, context])?,
            encoder: Linear::read(g, "joiner.encoder_proj", net.stacks[net.stacks.len() - 1].dim, net.joiner_dim)?,
            decoder: Linear::read(g, "joiner.decoder_proj", dim, net.joiner_dim)?,
            output: Linear::read(g, "joiner.output_linear", net.joiner_dim, vocab)?,
        })
    }

    /// Tokens the predictor sees.
    pub fn context(&self) -> usize {
        self.context
    }

    /// The last tokens before the next of `tokens`. Before the first one training pads with nothing and then one blank;
    /// starting from blanks alone, the first token rarely wins.
    pub fn history(&self, tokens: &[u32]) -> Vec<Option<u32>> {
        let mut last: Vec<Option<u32>> = tokens[tokens.len().saturating_sub(self.context)..].iter().map(|t| Some(*t)).collect();
        if last.len() < self.context {
            last.insert(0, Some(BLANK));
        }
        [vec![None; self.context - last.len()], last].concat()
    }

    /// The predictor's output for the last tokens.
    pub fn predict(&self, history: &[Option<u32>]) -> Vec<f32> {
        let dim = self.decoder.inputs;
        let (mut y, mut row) = (vec![0f32; dim], vec![0f32; dim]);
        for (k, token) in history.iter().enumerate() {
            let Some(token) = token else { continue };
            row_of(&self.embedding, *token as usize, dim, &mut row);
            for (c, y) in y.iter_mut().enumerate() {
                let group = &row[c / self.group * self.group..][..self.group];
                *y += group.iter().enumerate().map(|(i, v)| v * self.convolution[(c * self.group + i) * self.context + k]).sum::<f32>();
            }
        }
        y.iter_mut().for_each(|v| *v = v.max(0.0));
        y
    }

    /// The joiner's part of the encoder's frames, [frames, joiner_dim].
    pub fn project_frames(&self, frames: &[f32]) -> Vec<f32> {
        self.encoder.apply(frames)
    }

    /// The joiner's part of the predictor's output.
    pub fn project_predicted(&self, predicted: &[f32]) -> Vec<f32> {
        self.decoder.apply(predicted)
    }

    /// The width of a projected frame.
    pub fn width(&self) -> usize {
        self.output.inputs
    }

    /// The logits of every token for one projected frame with each of the `predicted` rows, [rows, vocab].
    pub fn join(&self, frame: &[f32], predicted: &[f32]) -> Vec<f32> {
        let mut x = predicted.to_vec();
        x.chunks_exact_mut(frame.len()).for_each(|row| ops::add(row, frame));
        tanh(&mut x);
        self.output.apply(&x)
    }
}
