//! Layout 2 of chibi-asr-v2's file, as reference/asr-v2/convert.py writes it: every constant of the checkpoint's
//! config.json as a typed key under `chibi-asr-v2.`, and every tensor under its checkpoint name. The lists network.stacks
//! and decoding.searches are arrays with a value for each entry, feedforward with three. Matrices are [outputs, inputs]; the
//! inputs of encoder_embed.conv are ordered (time, band, channel) and those of encoder_embed.out (band, channel), as `embed`
//! builds its patches. The kernels of the depthwise convolutions are [channels, taps], and a convolution module's
//! chunkwise_conv_scale [2, channels, taps], all float32, as is every matrix whose inputs are not whole blocks of 32. The
//! checkpoint's scalars are [1].
use chibi_core::gguf::{Gguf, shape_text};
use chibi_core::weights::Weights;

use crate::config::Stack;

pub const ARCH: &str = "chibi-asr-v2";
pub const LAYOUT: u32 = 2;

pub fn key(name: &str) -> String {
    format!("{ARCH}.{name}")
}

/// Every tensor of a model with these stacks.
pub fn tensors(stacks: &[Stack]) -> Vec<String> {
    let pair = |name: &str| [format!("{name}.weight"), format!("{name}.bias")];
    let norm = |name: &str| [format!("{name}.log_scale"), format!("{name}.bias")];
    let mut names: Vec<String> = ["frontend.mean", "frontend.std", "encoder.downsample_output.bias", "decoder.embedding.weight",
                                  "decoder.conv.weight"].map(String::from).into();
    for part in ["conv.0", "conv.4", "conv.7", "convnext.depthwise_conv", "convnext.pointwise_conv1", "convnext.pointwise_conv2", "out"] {
        names.extend(pair(&format!("encoder_embed.{part}")));
    }
    names.extend(norm("encoder_embed.out_norm"));
    for part in ["encoder_proj", "decoder_proj", "output_linear"] {
        names.extend(pair(&format!("joiner.{part}")));
    }
    for (s, stack) in stacks.iter().enumerate() {
        if stack.downsample > 1 {
            names.extend([format!("encoder.encoders.{s}.downsample.bias"), format!("encoder.encoders.{s}.out_combiner.bypass_scale")]);
        }
        for k in 0..stack.layers {
            let layer = layer_name(s, stack, k);
            for part in ["self_attn_weights.in_proj", "self_attn1.in_proj", "self_attn1.out_proj", "self_attn2.in_proj",
                         "self_attn2.out_proj", "feed_forward1.in_proj", "feed_forward1.out_proj", "feed_forward2.in_proj",
                         "feed_forward2.out_proj", "feed_forward3.in_proj", "feed_forward3.out_proj", "nonlin_attention.in_proj",
                         "nonlin_attention.out_proj"] {
                names.extend(pair(&format!("{layer}.{part}")));
            }
            for module in ["conv_module1", "conv_module2"] {
                for part in ["in_proj", "depthwise_conv.causal_conv", "depthwise_conv.chunkwise_conv", "out_proj"] {
                    names.extend(pair(&format!("{layer}.{module}.{part}")));
                }
                names.push(format!("{layer}.{module}.depthwise_conv.chunkwise_conv_scale"));
            }
            names.extend(norm(&format!("{layer}.norm")));
            names.extend(["self_attn_weights.linear_pos.weight", "bypass.bypass_scale", "bypass_mid.bypass_scale"].map(|n| format!("{layer}.{n}")));
        }
    }
    names
}

/// The name of layer k of stack s. Around a stack at the full rate there is no downsampling, which its layers' names show.
pub fn layer_name(s: usize, stack: &Stack, k: usize) -> String {
    let inner = if stack.downsample > 1 { "encoder." } else { "" };
    format!("encoder.encoders.{s}.{inner}layers.{k}")
}

/// `name`, which must be float32 of `shape`.
pub fn floats<'a>(g: &Gguf<'a>, name: &str, shape: &[usize]) -> Result<&'a [f32], String> {
    weights(g, name, shape)?.as_f32().ok_or_else(|| format!("{name} is not float32"))
}

pub fn weights<'a>(g: &Gguf<'a>, name: &str, shape: &[usize]) -> Result<Weights<'a>, String> {
    let t = g.tensors.get(name).ok_or_else(|| format!("the file has no tensor {name}"))?;
    if t.shape != shape {
        return Err(format!("{name} is {}, not {}", shape_text(&t.shape), shape_text(shape)));
    }
    Ok(t.weights)
}

/// A float32 [rows, columns] tensor as [columns, rows].
pub fn turned(g: &Gguf, name: &str, rows: usize, columns: usize) -> Result<Vec<f32>, String> {
    let w = floats(g, name, &[rows, columns])?;
    Ok((0..columns).flat_map(|c| (0..rows).map(move |r| w[r * columns + c])).collect())
}
