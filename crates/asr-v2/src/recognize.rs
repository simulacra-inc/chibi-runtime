//! The model of a file, and recognition of a whole utterance or of one as its samples arrive, as infer.py computes them.
use std::collections::HashMap;
use std::rc::Rc;

use chibi_core::gguf::Gguf;

use crate::config::{Chosen, Config};
use crate::embed::Embed;
use crate::fillers::without_fillers;
use crate::frontend::Frontend;
use crate::search::Search;
use crate::transducer::Transducer;
use crate::words::{Dictionary, token_ids};
use crate::zipformer::{Left, State, Zipformer};

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    /// The whole utterance, with full context.
    Full,
    /// Chunk by chunk.
    Stream,
}

/// What a caller may set; the file gives what is left out.
#[derive(Clone, Default)]
pub struct Options {
    /// Hypotheses kept; 1 is greedy search.
    pub beam: Option<usize>,
    pub blank_penalty: Option<f32>,
    /// Words to prefer, as they are written.
    pub words: Vec<String>,
    /// The bonus for each character of a word.
    pub word_score: Option<f64>,
    /// Whether えー、 and the like are written.
    pub fillers: Option<bool>,
}

/// The milliseconds of each stage.
#[derive(Clone, Copy, Default)]
pub struct Time {
    pub frontend: f64,
    pub encoder: f64,
    pub search: f64,
}

/// A stage and its output: embed, stack0 and on, encoded.
pub type See<'s> = &'s mut dyn FnMut(&str, &[f32]);

pub struct Model<'a> {
    pub config: Config,
    pub frontend: Frontend,
    pub embed: Embed<'a>,
    pub encoder: Zipformer<'a>,
    pub transducer: Transducer<'a>,
    /// The log-mel of a frame of digital silence.
    silence: Vec<f32>,
    /// How many tensors are stored in each kind.
    pub kinds: HashMap<&'static str, usize>,
}

impl<'a> Model<'a> {
    pub fn new(g: &Gguf<'a>) -> Result<Self, String> {
        let config = Config::read(g)?;
        let frontend = Frontend::read(g)?;
        let mut kinds = HashMap::new();
        for t in g.tensors.values() {
            *kinds.entry(t.weights.kind()).or_insert(0) += 1;
        }
        Ok(Model {
            embed: Embed::read(g, frontend.bands(), &config.network)?,
            encoder: Zipformer::read(g, &config)?,
            transducer: Transducer::read(g, &config)?,
            silence: frontend.silence(),
            config,
            frontend,
            kinds,
        })
    }

    /// The search `options` ask for. `nfkc` gives a character's NFKC form.
    pub fn search(&self, mode: Mode, options: &Options, nfkc: &dyn Fn(&str) -> String) -> Result<Search, String> {
        let beam = options.beam.unwrap_or(self.config.beam);
        if beam == 0 {
            return Err("a beam keeps at least 1 hypothesis".into());
        }
        let chosen = self.config.searches.iter().find(|s| s.beam == beam);
        let penalty = |c: &Chosen| if mode == Mode::Full { c.penalty_full } else { c.penalty_stream };
        let penalty = options.blank_penalty.or(chosen.map(penalty))
            .ok_or_else(|| format!("the model has no blank penalty for a beam of {beam}; give one"))?;
        if !penalty.is_finite() {
            return Err(format!("the blank penalty is {penalty}, not a finite number"));
        }
        if options.words.is_empty() {
            return Ok(Search::new(beam, penalty, None));
        }
        let score = options.word_score.or(chosen.and_then(|c| c.word_score))
            .ok_or_else(|| format!("the model has no word score for a beam of {beam}; give one"))?;
        if !score.is_finite() {
            return Err(format!("the word score is {score}, not a finite number"));
        }
        let words = options.words.iter().map(|w| token_ids(w, &self.config.tokens, nfkc)).collect::<Result<Vec<_>, _>>()?;
        Ok(Search::new(beam, penalty, Some(Dictionary::new(&words, score))))
    }

    /// What `tokens` write, with the fillers or without them.
    pub fn text(&self, tokens: &[u32], fillers: Option<bool>) -> String {
        let shown = tokens.iter().map(|&t| self.config.tokens[t as usize].as_str());
        if fillers.unwrap_or(self.config.write_fillers) {
            return shown.collect();
        }
        without_fillers(shown, &self.config.fillers, &self.config.filler_before)
    }

    /// The log-mel [frames, mels] of a whole utterance -> the encoder's output [frames, dim] with full context. The encoder
    /// reads `padding` frames of silence after them as it did those that filled a batch in training.
    pub fn encode(&self, mut feats: Vec<f32>, see: See) -> Vec<f32> {
        let (mels, chunk) = (self.frontend.bands(), 2 * self.config.chunk);
        let valid = self.embed.frames_of(feats.len() / mels);
        feats.extend(self.silence.repeat(self.config.padding));
        // The convolutions see a few frames, so they read the utterance in chunks, which holds less at a time.
        let (mut left, mut x, mut at) = (self.embed.start(), Vec::new(), 0);
        while feats.len() / mels - at >= chunk + self.embed.reach() {
            x.extend(self.embed.forward(&feats[at * mels..(at + chunk + self.embed.reach()) * mels], &mut left, false));
            at += chunk;
        }
        x.extend(self.embed.forward(&feats[at * mels..], &mut left, true));
        let frames = x.len() / self.config.network.stacks[0].dim;
        self.stacks(x, valid, &mut self.encoder.start(frames, 0), see)
    }

    fn stacks(&self, x: Vec<f32>, valid: usize, state: &mut State, see: See) -> Vec<f32> {
        see("embed", &x[..valid * self.config.network.stacks[0].dim]);
        let out = self.encoder.forward(x, valid, state, &mut |s, y| see(&format!("stack{s}"), y));
        see("encoded", &out);
        out
    }

    /// The tokens of a whole utterance, of samples in -1..1, and the time each stage took. It should hold speech: the padding
    /// that `encode` adds makes beam search often write a short interjection such as あっ！ on digital silence, as the
    /// package's does.
    pub fn recognize(&self, samples: &[f32], mut search: Search, now: &dyn Fn() -> f64, see: See) -> Result<(Vec<u32>, Time), String> {
        let start = now();
        let feats = self.frontend.features(&[samples, &vec![0.0; self.config.tail * self.frontend.hop]].concat());
        see("features", &feats);
        // Running out of memory within the encoder would end the whole wasm module.
        let bytes = self.encoder.bytes(self.embed.frames_of(feats.len() / self.frontend.bands() + self.config.padding));
        let room = usize::try_from(bytes).is_ok_and(|bytes| std::hint::black_box(Vec::<u8>::new()).try_reserve_exact(bytes).is_ok());
        if !room {
            return Err(format!("{:.0} s of audio needs {} MB of memory to be recognized at once; give it to a stream",
                               samples.len() as f64 / 16000.0, bytes / 1_000_000));
        }
        let heard = now();
        let x = self.encode(feats, see);
        let encoded = now();
        search.advance(&self.transducer, &x);
        Ok((search.tokens(&self.transducer).to_vec(), Time { frontend: heard - start, encoder: encoded - heard, search: now() - encoded }))
    }

    pub fn stream(self: &Rc<Self>, search: Search, fillers: Option<bool>) -> Stream<'a> {
        Stream {
            embed: self.embed.start(),
            encoder: self.encoder.start(self.config.chunk, self.config.left),
            model: Rc::clone(self),
            search,
            fillers,
            samples: Vec::new(),
            feats: Vec::new(),
            finished: false,
        }
    }
}

/// One utterance, or one session, recognized as its samples arrive.
pub struct Stream<'a> {
    model: Rc<Model<'a>>,
    search: Search,
    fillers: Option<bool>,
    /// The samples not yet in a frame, and the frames not yet in a chunk.
    samples: Vec<f32>,
    feats: Vec<f32>,
    embed: Left,
    encoder: State,
    finished: bool,
}

impl Stream<'_> {
    /// The best hypothesis so far.
    pub fn tokens(&self) -> &[u32] {
        self.search.tokens(&self.model.transducer)
    }

    pub fn text(&self) -> String {
        self.model.text(self.tokens(), self.fillers)
    }

    /// The next samples, any number of them -> the text so far after each chunk they complete. Beam search may still change
    /// its last words with later chunks. Greedy search only adds, but with fillers left out a spelled one goes once its 、
    /// comes.
    pub fn accept(&mut self, samples: &[f32], see: See) -> Result<Vec<String>, String> {
        if self.finished {
            return Err("the stream has finished; start another".into());
        }
        self.samples.extend_from_slice(samples);
        let feats = self.model.frontend.features(&self.samples);
        self.samples.drain(..feats.len() / self.model.frontend.bands() * self.model.frontend.hop);
        self.feats.extend(feats);
        Ok(self.chunks(see))
    }

    /// The text of all the audio, once no more comes.
    pub fn finish(&mut self, see: See) -> Result<String, String> {
        if self.finished {
            return Err("the stream has finished; start another".into());
        }
        self.finished = true;
        // The audio is followed by the tail of silence, and by what more of it fills the last chunk.
        let (mels, chunk) = (self.model.frontend.bands(), 2 * self.model.config.chunk);
        let frames = (self.feats.len() / mels + self.model.config.tail).next_multiple_of(chunk) + self.model.embed.reach();
        while self.feats.len() < frames * mels {
            self.feats.extend_from_slice(&self.model.silence);
        }
        self.chunks(see);
        Ok(self.text())
    }

    fn chunks(&mut self, see: See) -> Vec<String> {
        let model = Rc::clone(&self.model);
        let (mels, chunk) = (model.frontend.bands(), 2 * model.config.chunk);
        let mut texts = Vec::new();
        while self.feats.len() >= (chunk + model.embed.reach()) * mels {
            let x = model.embed.forward(&self.feats[..(chunk + model.embed.reach()) * mels], &mut self.embed, false);
            self.feats.drain(..chunk * mels);
            self.search.advance(&model.transducer, &model.stacks(x, model.config.chunk, &mut self.encoder, see));
            texts.push(self.text());
        }
        texts
    }
}
