//! The interface to a page's workers. Each worker holds one Tuner and the labels of every utterance, and computes the
//! gradients of those it is handed with their samples; all of them take the same step on the sum of the gradients, so their
//! low-rank matrices stay equal. The samples stay with the page, which hands each worker those of its share of a batch.
use chibi_asr_v2::lora::{self, Lora, Word};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::augment;
use crate::store::Chance;
use crate::trainer::{Trainer, labels};
use crate::transducer::Band;

/// The rate chibi-asr-v2's frontend reads, which refuses a model of another.
const RATE: f64 = 16000.0;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = String)]
    type JsString;
    #[wasm_bindgen(method, js_class = "String")]
    fn normalize(this: &JsString, form: &str) -> String;
}

fn nfkc(text: &str) -> String {
    JsValue::from_str(text).unchecked_ref::<JsString>().normalize("NFKC")
}

#[wasm_bindgen]
pub fn wasm_memory() -> JsValue {
    wasm_bindgen::memory()
}

#[wasm_bindgen]
pub fn reserve(length: usize) -> Result<usize, JsError> {
    chibi_core::memory::reserve(length).map_err(|e| JsError::new(&e))
}

#[wasm_bindgen]
pub fn heap() -> Vec<f64> {
    let (live, peak) = chibi_core::memory::heap();
    vec![live as f64, peak as f64]
}

fn error(e: String) -> JsError {
    JsError::new(&e)
}

#[wasm_bindgen]
pub struct Tuner {
    trainer: Trainer,
    /// The model file's version and checkpoint, which the LoRA names as its base.
    base: (String, String),
    labels: Vec<Vec<u32>>,
    band: Band,
}

#[wasm_bindgen]
impl Tuner {
    /// The model in the GGUF file written where `reserve` pointed, with low-rank matrices of `rank` beside the joiner's
    /// matrices and those of the encoder's stacks from `from` on. The file stays in memory as long as the worker runs.
    pub fn from_reserved(rank: usize, scale: f32, from: usize) -> Result<Tuner, JsError> {
        let file = chibi_core::memory::take_reserved().ok_or_else(|| JsError::new("call reserve first"))?;
        let g = chibi_core::gguf::read(file).map_err(error)?;
        let trainer = Trainer::new(&g, rank, scale, from).map_err(error)?;
        Ok(Tuner { trainer, base: lora::identity(&g), labels: Vec::new(), band: Vec::new() })
    }

    /// What an utterance says, as the model writes it -> its number here.
    pub fn add(&mut self, text: &str) -> Result<usize, JsError> {
        self.labels.push(labels(text, &self.trainer.config, &nfkc).map_err(error)?);
        Ok(self.labels.len() - 1)
    }

    /// Adds the gradients of utterance `number`, its `samples` at 16 kHz heard as a stream or whole, read `speed` times as
    /// fast and its log-mel masked at random by `seed`, or not masked without one -> [loss, labels, seconds of audio].
    /// `band` is what `band` gave after an earlier pass over it, heard the same way, or is empty.
    pub fn learn(&mut self, number: usize, samples: &[i16], stream: bool, speed: f32, seed: Option<u32>, band: &[u32]) -> Result<Vec<f64>, JsError> {
        let labels = self.labels.get(number).ok_or_else(|| JsError::new(&format!("no utterance was added as {number}")))?;
        if samples.is_empty() || !(speed.is_finite() && speed > 0.0) || band.len() % 2 == 1 {
            return Err(JsError::new("an utterance has samples, a speed above 0 and a band of pairs"));
        }
        let samples = augment::faster(&samples.iter().map(|&v| f32::from(v) / 32768.0).collect::<Vec<_>>(), speed);
        let mut feats = self.trainer.listen(&samples, stream);
        if let Some(seed) = seed {
            augment::mask(&mut feats, self.trainer.bands(), &mut Chance(u64::from(seed)));
        }
        let heard = self.trainer.hear(&feats, stream);
        let band: Option<Band> = (!band.is_empty()).then(|| band.as_chunks::<2>().0.to_vec());
        let loss = self.trainer.learn(&heard, labels, band.as_ref()).map_err(error)?;
        self.band = loss.band;
        Ok(vec![loss.value, labels.len() as f64, samples.len() as f64 / RATE])
    }

    /// Where the last utterance's paths went, for its next pass.
    pub fn band(&self) -> Vec<u32> {
        self.band.as_flattened().to_vec()
    }

    /// The sum of the gradients since the last call.
    pub fn gradients(&mut self) -> Vec<f32> {
        self.trainer.store.take_gradients()
    }

    /// A step on the sum of the gradients of `count` utterances, those of every worker -> their mean's norm.
    pub fn step(&mut self, gradients: &[f32], count: usize, rate: f32) -> Result<f32, JsError> {
        self.trainer.store.take_gradients();
        self.trainer.store.add_gradients(gradients).map_err(error)?;
        self.trainer.waiting = count;
        self.trainer.step(rate).map_err(error)
    }

    /// The values of the LoRA file `lora` in the place of the low-rank matrices, to go on from it. It must have been
    /// trained on this model file, with the same matrices, rank and scale.
    pub fn put(&mut self, lora: &[u8]) -> Result<(), JsError> {
        let lora = Lora::read(lora).map_err(error)?;
        if (lora.base_version.clone(), lora.base_checkpoint.clone()) != self.base || lora.scale != self.trainer.store.scale {
            return Err(JsError::new("the LoRA was trained on another model file or with another scale"));
        }
        self.trainer.store.put(&lora.pairs).map_err(error)
    }

    /// The low-rank matrices, {name, shape}, as JSON, in the order of the gradients.
    pub fn tensors(&self) -> String {
        let all: Vec<_> = self.trainer.store.lows().map(|p| serde_json::json!({ "name": p.name, "shape": p.shape })).collect();
        serde_json::Value::from(all).to_string()
    }

    /// The LoRA file of the low-rank matrices now, for the words `words`, a JSON list of {written, readings}.
    pub fn lora(&self, words: &str) -> Result<Vec<u8>, JsError> {
        let words: Vec<serde_json::Value> = serde_json::from_str(words).map_err(|e| JsError::new(&format!("the words: {e}")))?;
        let words = words.iter().map(|w| Some(Word {
            written: w["written"].as_str()?.to_owned(),
            readings: w["readings"].as_array()?.iter().map(|r| r.as_str().map(str::to_owned)).collect::<Option<_>>()?,
        })).collect::<Option<Vec<_>>>().ok_or_else(|| JsError::new("each word is {written, readings}, readings a list of text"))?;
        let (base_version, base_checkpoint) = self.base.clone();
        Ok(Lora { base_version, base_checkpoint, scale: self.trainer.store.scale, words, pairs: self.trainer.store.pairs() }.write())
    }
}
