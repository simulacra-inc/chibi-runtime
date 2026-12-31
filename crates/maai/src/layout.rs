//! Layout 2 of MaAI's file, as reference/maai/convert.py writes it: the constants of each model's configuration as typed
//! keys under `maai.<model>.`, and every tensor under its checkpoint name after its model's, `vap.`, `bc_type.` and `nod.`, or
//! `cpc.` for the encoder they share. Matrices are [outputs, inputs]; the inputs of a convolution's kernel are ordered
//! (tap, channel), as the frames it reads lie.
use chibi_core::gguf::Gguf;

use crate::attention::HEADS;
use crate::encoder::WIDTH;

pub const ARCH: &str = "maai";
pub const LAYOUT: u32 = 2;

/// The kinds of backchannel that bc_type tells apart.
pub const KINDS: usize = 8;

/// The sizes of a model's transformer that the file gives; the others are built in, and checked.
#[derive(Clone)]
pub struct Sizes {
    /// Layers of one speaker alone, then layers in which each reads the other.
    pub alone: usize,
    pub crossed: usize,
    pub feedforward: usize,
    /// Steps that attention sees, the present one included.
    pub window: usize,
}

pub fn sizes(g: &Gguf, model: &str) -> Result<Sizes, String> {
    let size = |name: &str| g.usize(&format!("{ARCH}.{model}.{name}"));
    if [size("dim")?, size("heads")?] != [WIDTH, HEADS] {
        return Err(format!("{model} has another width or number of heads than the {WIDTH} and {HEADS} this runtime computes with"));
    }
    Ok(Sizes { alone: size("ch_layers")?, crossed: size("cross_layers")?, feedforward: size("dff_k")? * WIDTH, window: size("window")? })
}

/// The file is of this layout and holds the tensors of models with these sizes and no others. Gives the width of the
/// layer before bc_type's kinds.
pub fn check(g: &Gguf, models: [(&str, &Sizes); 3]) -> Result<usize, String> {
    let kinds = g.usize(&format!("{ARCH}.bc_type.bc_type.num_clusters"))?;
    if kinds != KINDS {
        return Err(format!("the file tells {kinds} kinds of backchannel apart, not {KINDS}"));
    }
    let pair = |name: &str| [format!("{name}.weight"), format!("{name}.bias")];
    let mut names: Vec<String> = ["weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"].map(|n| format!("cpc.gAR.baseNet.{n}")).into();
    for i in 0..5 {
        names.extend(pair(&format!("cpc.gEncoder.conv{i}")).into_iter().chain(pair(&format!("cpc.gEncoder.batchNorm{i}"))));
    }
    for (model, sizes) in models {
        for part in ["encoders.cpc12.enc.downsample.1", "encoders.cpc12.enc.downsample.2.ln", "proj.cpc12", "ar.combinator.ln"] {
            names.extend(pair(&format!("{model}.{part}")));
        }
        names.extend(["h0_a", "h0_b"].map(|n| format!("{model}.ar.combinator.{n}.weight")));
        let alone = (0..sizes.alone).map(|i| (format!("{model}.ar_channel.layers.{i}"), false));
        for (layer, crossed) in alone.chain((0..sizes.crossed).map(|i| (format!("{model}.ar.layers.{i}"), true))) {
            let (norms, attentions): (&[&str], &[&str]) = if crossed {
                (&["ln_self_attn", "ln_ffnetwork", "ln_src_attn", "ln_src_kv"], &["mha", "mha_cross"])
            } else {
                (&["ln_self_attn", "ln_ffnetwork"], &["mha"])
            };
            names.extend(norms.iter().flat_map(|n| pair(&format!("{layer}.{n}"))));
            for attention in attentions {
                names.extend(["query", "key", "value", "proj"].map(|n| format!("{layer}.{attention}.{n}.weight")));
            }
            names.extend(["0", "3"].map(|n| format!("{layer}.ffnetwork.{n}.weight")));
        }
    }
    for head in ["vap.vap_head", "vap.va_classifier", "bc_type.bc_head", "bc_type.bc_cluster_head.0", "bc_type.bc_cluster_head.1",
                 "bc_type.bc_cluster_head.4", "nod.nod_head"] {
        names.extend(pair(head));
    }
    g.require_tensors(&names)?;
    g.usize(&format!("{ARCH}.bc_type.bc_type.bc_head_hidden"))
}
