use std::rc::Rc;

use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::lora::{self, Lora};
use crate::recognize::{self, Mode, Model, Options};
use crate::search::Search;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = performance)]
    fn now() -> f64;

    #[wasm_bindgen(js_name = String)]
    type JsString;
    #[wasm_bindgen(method, js_class = "String")]
    fn normalize(this: &JsString, form: &str) -> String;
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

#[wasm_bindgen]
pub fn reset_peak() {
    chibi_core::memory::reset_peak();
}

fn nfkc(text: &str) -> String {
    JsValue::from_str(text).unchecked_ref::<JsString>().normalize("NFKC")
}

/// One value that is not a number would stay in a stream's state, and every later text would be wrong.
fn finite(samples: &[f32]) -> Result<&[f32], JsError> {
    if samples.iter().all(|s| s.is_finite()) { Ok(samples) } else { Err(JsError::new("the samples are not all finite numbers")) }
}

/// The settings of `recognize` and `stream`; the model file gives those left out. `beam` is the hypotheses kept, 1 for
/// greedy search; `words` are those to prefer, each character of one adding `word_score`; `fillers` writes えー、 and the like.
#[wasm_bindgen]
pub struct Recognizer {
    model: Rc<Model<'static>>,
}

impl Recognizer {
    fn of(bytes: &'static [u8]) -> Result<Recognizer, JsError> {
        let file = chibi_core::gguf::read(bytes).map_err(|e| JsError::new(&e))?;
        let model = Model::new(&file).map_err(|e| JsError::new(&e))?;
        Ok(Recognizer { model: Rc::new(model) })
    }

    fn search(&self, mode: Mode, options: &Options) -> Result<Search, JsError> {
        self.model.search(mode, options, &nfkc).map_err(|e| JsError::new(&e))
    }
}

#[wasm_bindgen]
impl Recognizer {
    /// The model in the GGUF file written where `reserve` pointed.
    pub fn from_reserved() -> Result<Recognizer, JsError> {
        let bytes = chibi_core::memory::take_reserved().ok_or_else(|| JsError::new("call reserve first"))?;
        Recognizer::of(bytes)
    }

    /// The same with a LoRA added into its matrices, its file read as Lora::from_parts takes it. asr-v2.mjs reads the file's
    /// JSON, which a JSON reader here would have made this module 84 KB larger to do (2027-01-02).
    pub fn from_reserved_with_lora(matrices: Vec<String>, sizes: &[u32], values: &[u16], scale: f32, base_version: String,
                                   base_checkpoint: String) -> Result<Recognizer, JsError> {
        let bytes = chibi_core::memory::take_reserved_mut().ok_or_else(|| JsError::new("call reserve first"))?;
        let lora = Lora::from_parts(matrices, sizes, values, scale, base_version, base_checkpoint).map_err(|e| JsError::new(&e))?;
        lora::apply(bytes, &lora).map_err(|e| JsError::new(&e))?;
        Recognizer::of(bytes)
    }

    /// 16 kHz audio in -1..1, a whole utterance -> {text, tokens, time} as JSON, `time` the milliseconds of each stage.
    pub fn recognize(&self, samples: &[f32], beam: Option<usize>, blank_penalty: Option<f32>, words: Vec<String>,
                     word_score: Option<f64>, fillers: Option<bool>) -> Result<String, JsError> {
        let options = Options { beam, blank_penalty, words, word_score, fillers };
        let (tokens, time) = self.model.recognize(finite(samples)?, self.search(Mode::Full, &options)?, &|| now(), &mut |_, _| ())
            .map_err(|e| JsError::new(&e))?;
        let time = serde_json::json!({ "frontend": time.frontend, "encoder": time.encoder, "search": time.search });
        Ok(serde_json::json!({ "text": self.model.text(&tokens, fillers), "tokens": tokens, "time": time }).to_string())
    }

    /// A Stream for one utterance or one session. It keeps its Recognizer's model.
    pub fn stream(&self, beam: Option<usize>, blank_penalty: Option<f32>, words: Vec<String>, word_score: Option<f64>,
                  fillers: Option<bool>) -> Result<Stream, JsError> {
        let options = Options { beam, blank_penalty, words, word_score, fillers };
        Ok(Stream { stream: self.model.stream(self.search(Mode::Stream, &options)?, fillers) })
    }

    pub fn kinds(&self) -> String {
        serde_json::to_string(&self.model.kinds).unwrap_or_default()
    }
}

/// Audio recognized as it arrives.
#[wasm_bindgen]
pub struct Stream {
    stream: recognize::Stream<'static>,
}

#[wasm_bindgen]
impl Stream {
    /// More 16 kHz audio in -1..1, in pieces of any length -> the text so far after each chunk that it completes.
    pub fn accept(&mut self, samples: &[f32]) -> Result<Vec<String>, JsError> {
        self.stream.accept(finite(samples)?, &mut |_, _| ()).map_err(|e| JsError::new(&e))
    }

    /// The end of the audio -> its text.
    pub fn finish(&mut self) -> Result<String, JsError> {
        self.stream.finish(&mut |_, _| ()).map_err(|e| JsError::new(&e))
    }

    /// The text so far.
    pub fn text(&self) -> String {
        self.stream.text()
    }

    pub fn tokens(&self) -> Vec<u32> {
        self.stream.tokens().to_vec()
    }
}
