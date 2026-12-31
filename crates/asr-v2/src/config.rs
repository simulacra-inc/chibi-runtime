//! The constants of a file: the network's sizes, how it streams, and what the development sets chose for its searches.
use chibi_core::gguf::Gguf;

use crate::kernels::activation::Swoosh;
use crate::layout::{ARCH, LAYOUT, key, tensors};

/// The sizes of a stack's layers.
#[derive(Clone)]
pub struct Stack {
    pub dim: usize,
    /// Of the 50 frames a second that the convolutions give.
    pub downsample: usize,
    pub layers: usize,
    pub heads: usize,
    pub feedforward: [usize; 3],
    pub nonlin_attention: usize,
    pub kernel: usize,
    /// Per head: of a query or key, a value, and what a query asks of a distance.
    pub query: usize,
    pub value: usize,
    pub position: usize,
    /// Of the encoding of a distance.
    pub encoding: usize,
}

pub struct Network {
    pub embed_channels: [usize; 3],
    pub convnext_hidden: usize,
    pub convnext_kernel: usize,
    pub stacks: Vec<Stack>,
    pub output_downsample: usize,
    pub predictor_dim: usize,
    /// Tokens the predictor sees, and the channels per group of its convolution.
    pub predictor_context: usize,
    pub predictor_group: usize,
    pub joiner_dim: usize,
    pub swoosh_l: Swoosh,
    pub swoosh_r: Swoosh,
}

/// What the development sets chose for one beam width; width 1 is greedy search.
pub struct Chosen {
    pub beam: usize,
    pub penalty_stream: f32,
    pub penalty_full: f32,
    pub word_score: Option<f64>,
}

pub struct Config {
    pub network: Network,
    /// Frames of 50 a second: those of a chunk, and those of the past that attention sees.
    pub chunk: usize,
    pub left: usize,
    /// Log-mel frames of silence read after the audio.
    pub tail: usize,
    /// Log-mel frames of silence after a whole utterance and its tail, read as the padding of a batch.
    pub padding: usize,
    /// The beam width used when none is asked for.
    pub beam: usize,
    pub searches: Vec<Chosen>,
    pub write_fillers: bool,
    pub tokens: Vec<String>,
    /// The tokens that write a filler.
    pub fillers: Vec<String>,
    /// With the fillers left out, one spelled in characters goes at the start and after one of these characters.
    pub filler_before: String,
}

fn swoosh(g: &Gguf, name: &str) -> Result<Swoosh, String> {
    let of = |field: &str| g.f32(&key(&format!("network.{name}.{field}")));
    Ok(Swoosh { shift: of("shift")?, slope: of("slope")?, offset: of("offset")? })
}

impl Network {
    fn read(g: &Gguf) -> Result<Self, String> {
        let size = |name: &str| g.usize(&key(&format!("network.{name}")));
        let sizes = |name: &str| g.u32s(&key(&format!("network.{name}"))).map(|v| v.into_iter().map(|v| v as usize).collect::<Vec<_>>());
        let dims = sizes("stacks.dim")?;
        let field = |name: &str, each: usize| {
            let v = sizes(&format!("stacks.{name}"))?;
            if v.len() == each * dims.len() { Ok(v) } else { Err(format!("{} has {} values for {} stacks", key(&format!("network.stacks.{name}")), v.len(), dims.len())) }
        };
        let (downsample, layers, heads) = (field("downsample", 1)?, field("layers", 1)?, field("heads", 1)?);
        let (feedforward, nonlin_attention, kernel) = (field("feedforward", 3)?, field("nonlin_attention", 1)?, field("kernel", 1)?);
        let (query, value, position, encoding) = (size("query_head_dim")?, size("value_head_dim")?, size("pos_head_dim")?, size("pos_dim")?);
        let stacks: Vec<Stack> = (0..dims.len()).map(|s| Stack {
            dim: dims[s], downsample: downsample[s], layers: layers[s], heads: heads[s],
            feedforward: std::array::from_fn(|k| feedforward[3 * s + k]), nonlin_attention: nonlin_attention[s], kernel: kernel[s],
            query, value, position, encoding,
        }).collect();
        if dims.last() != dims.iter().max() {
            return Err("the last stack must be the widest: its output is the encoder's".into());
        }
        // The loops over channels take 32 at a time, and those over a head's values four.
        if stacks.iter().any(|s| s.dim % 32 != 0 || s.nonlin_attention % 4 != 0 || s.kernel % 2 == 0) || value % 4 != 0 || encoding % 2 != 0 {
            return Err("the stacks' sizes are not those this runtime computes with".into());
        }
        Ok(Network {
            embed_channels: sizes("embed_channels")?.try_into().map_err(|_| "network.embed_channels are not three")?,
            convnext_hidden: size("convnext_hidden")?,
            convnext_kernel: size("convnext_kernel")?,
            stacks,
            output_downsample: size("output_downsample")?,
            predictor_dim: size("predictor_dim")?,
            predictor_context: size("predictor_context")?,
            predictor_group: size("predictor_group")?,
            joiner_dim: size("joiner_dim")?,
            swoosh_l: swoosh(g, "swoosh_l")?,
            swoosh_r: swoosh(g, "swoosh_r")?,
        })
    }
}

impl Config {
    /// The constants of a file that is of this layout and has exactly its tensors.
    pub fn read(g: &Gguf) -> Result<Self, String> {
        g.require_layout(ARCH, LAYOUT)?;
        let network = Network::read(g)?;
        g.require_tensors(&tensors(&network.stacks))?;
        let beams = g.u32s(&key("decoding.searches.beam"))?;
        let penalties = |mode: &str| g.f32s(&key(&format!("decoding.searches.blank_penalty.{mode}")));
        let (stream, full, scores) = (penalties("stream")?, penalties("full")?, g.f64s(&key("decoding.searches.word_score"))?);
        if [stream.len(), full.len(), scores.len()] != [beams.len(); 3] {
            return Err(format!("{} and what goes with it have different lengths", key("decoding.searches.beam")));
        }
        let searches = (0..beams.len()).map(|i| Chosen {
            beam: beams[i] as usize, penalty_stream: stream[i], penalty_full: full[i],
            // NaN stands for the checkpoint's null.
            word_score: (!scores[i].is_nan()).then_some(scores[i]),
        }).collect();
        let (tokens, fillers) = (g.strings(&key("tokens"))?, g.strings(&key("fillers"))?);
        if let Some(wrong) = fillers.iter().find(|f| f.is_empty() || !tokens.contains(f)) {
            return Err(format!("the filler {wrong:?} is not a token"));
        }
        let (chunk, left) = (g.usize(&key("stream.chunk"))?, g.usize(&key("stream.left"))?);
        let whole = |frames: usize| network.stacks.iter().map(|s| s.downsample).chain([network.output_downsample]).all(|d| frames.is_multiple_of(d));
        if chunk == 0 || !whole(chunk) || !whole(left) {
            return Err(format!("chunks of {chunk} frames after {left} are not whole frames of every stack"));
        }
        Ok(Config {
            chunk,
            left,
            tail: g.usize(&key("decoding.tail"))?,
            padding: g.usize(&key("decoding.padding"))?,
            beam: g.usize(&key("decoding.beam"))?,
            searches,
            write_fillers: g.bool(&key("decoding.write_fillers"))?,
            filler_before: g.str(&key("filler_before"))?.to_owned(),
            fillers,
            tokens,
            network,
        })
    }
}
