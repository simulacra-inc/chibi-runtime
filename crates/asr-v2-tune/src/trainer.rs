//! One utterance at a time: its log-mel as recognition computes it, the encoder, the loss, and the low-rank matrices'
//! gradients.
use chibi_asr_v2::config::Config;
use chibi_asr_v2::embed::Embed;
use chibi_asr_v2::frontend::Frontend;
use chibi_asr_v2::words::token_ids;
use chibi_core::gguf::Gguf;

use crate::attention::Sight;
use crate::encoder::Encoder;
use crate::store::Store;
use crate::transducer::{Band, Loss, Transducer};

/// The matrices a LoRA from stack `from` on lies beside: the joiner's three, and the in_proj and out_proj of each module of
/// the encoder's stacks from `from` on. On 0.1.0's weights, measured by 2027-01-02, a LoRA over all six stacks wrote no more
/// of the words than one over stacks 3 to 5, and its Common Voice error rate was 0.4 to 1.0 points higher.
pub fn lowered(name: &str, from: usize) -> bool {
    ["joiner.encoder_proj", "joiner.decoder_proj", "joiner.output_linear"].contains(&name)
        || stack_of(name).is_some_and(|n| n >= from) && (name.ends_with(".in_proj") || name.ends_with(".out_proj"))
}

/// The labels of an utterance's text as the model writes it: a filler such as えっと、 is its own token, as the model
/// was trained to write it, and every other character is one as a registered word's are found.
pub fn labels(text: &str, config: &Config, nfkc: &dyn Fn(&str) -> String) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        match config.fillers.iter().filter(|f| rest.starts_with(f.as_str())).max_by_key(|f| f.len()) {
            Some(filler) => {
                out.push(config.tokens.iter().position(|t| t == filler).ok_or("a filler is not a token")? as u32);
                rest = &rest[filler.len()..];
            }
            None => {
                out.extend(token_ids(&c.to_string(), &config.tokens, nfkc).map_err(|_| format!("the text {text} has {c}, which the vocabulary cannot write"))?);
                rest = &rest[c.len_utf8()..];
            }
        }
    }
    if out.is_empty() { Err("an utterance's text has no characters".into()) } else { Ok(out) }
}

/// The encoder's stack a tensor belongs to.
fn stack_of(name: &str) -> Option<usize> {
    name.strip_prefix("encoder.encoders.")?.split('.').next()?.parse().ok()
}

pub struct Trainer {
    pub store: Store,
    pub config: Config,
    frontend: Frontend,
    embed: Embed<'static>,
    encoder: Encoder,
    pub transducer: Transducer,
    silence: Vec<f32>,
    from: usize,
    /// Utterances whose gradients the store holds.
    pub waiting: usize,
}

/// An utterance's input to the first stack with low-rank matrices, which training does not change.
pub struct Heard {
    x: Vec<f32>,
    dim: usize,
    sight: Sight,
}

impl Trainer {
    pub fn new(g: &Gguf<'static>, rank: usize, scale: f32, from: usize) -> Result<Self, String> {
        let config = Config::read(g)?;
        if rank == 0 || from > config.network.stacks.len() {
            return Err(format!("a LoRA has a rank of 1 or more, and starts at a stack from 0 to {}", config.network.stacks.len()));
        }
        let store = Store::new(g, rank, scale, |name| lowered(name, from))?;
        let frontend = Frontend::read(g)?;
        let embed = Embed::read(g, frontend.bands(), &config.network)?;
        let encoder = Encoder::read(&store, &config)?;
        let transducer = Transducer::read(&store, &config)?;
        let silence = frontend.silence();
        Ok(Trainer { store, config, frontend, embed, encoder, transducer, silence, from, waiting: 0 })
    }

    pub fn bands(&self) -> usize {
        self.silence.len()
    }

    /// The log-mel frames the encoder reads, in full or as a stream does.
    pub fn listen(&self, samples: &[f32], stream: bool) -> Vec<f32> {
        let c = &self.config;
        if !stream {
            let mut feats = self.frontend.features(&[samples, &vec![0.0; c.tail * self.frontend.hop]].concat());
            feats.extend(self.silence.repeat(c.padding));
            return feats;
        }
        let bands = self.silence.len();
        let (chunk, reach) = (2 * c.chunk, self.embed.reach());
        let mut feats = self.frontend.features(samples);
        let n = feats.len() / bands;
        let pushed = n.saturating_sub(reach) / chunk;
        let flushed = (n - pushed * chunk + c.tail).div_ceil(chunk);
        feats.extend(self.silence.repeat((pushed + flushed) * chunk + reach - n));
        feats
    }

    /// The stacks without low-rank matrices, computed once for an utterance.
    pub fn hear(&self, feats: &[f32], stream: bool) -> Heard {
        let c = &self.config;
        let frames = feats.len() / self.silence.len();
        let x = self.embed.forward(feats, &mut self.embed.start(), !stream);
        let dim = c.network.stacks[0].dim;
        let t = x.len() / dim;
        let sight = if stream { Sight { chunk: c.chunk, left: c.left, valid: t } }
                    else { Sight { chunk: t, left: 0, valid: self.embed.frames_of(frames - c.padding) } };
        let (x, dim) = self.encoder.lower(&self.store, x, dim, self.from, sight);
        Heard { x, dim, sight }
    }

    /// The encoder's output, [frames, last dim].
    pub fn encoded(&self, heard: &Heard) -> Vec<f32> {
        self.encoder.forward(&self.store, heard.x.clone(), heard.dim, self.from, heard.sight).0
    }

    /// Adds the gradients of an utterance's loss per label. Fails for an utterance too short to give the encoder a frame.
    pub fn learn(&mut self, heard: &Heard, labels: &[u32], band: Option<&Band>) -> Result<Loss, String> {
        if heard.sight.valid == 0 {
            return Err("the utterance is too short for the encoder to hear".into());
        }
        let scale = 1.0 / labels.len().max(1) as f32;
        let (out, seen) = self.encoder.forward(&self.store, heard.x.clone(), heard.dim, self.from, heard.sight);
        let wanted = self.from < self.config.network.stacks.len();
        let (loss, dout) = self.transducer.learn(&mut self.store, &out, labels, scale, wanted, band);
        if wanted {
            self.encoder.back(&mut self.store, &seen, &dout);
        }
        self.waiting += 1;
        Ok(loss)
    }

    /// Moves the low-rank matrices by the mean gradient of the utterances since the last step.
    pub fn step(&mut self, rate: f32) -> Result<f32, String> {
        let scale = 1.0 / self.waiting.max(1) as f32;
        self.waiting = 0;
        self.store.step(rate, scale, 5.0)
    }
}
