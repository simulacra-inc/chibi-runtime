use wasm_bindgen::prelude::*;

use crate::{Model, State, encoder::STEP};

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

/// The three models and one conversation.
#[wasm_bindgen]
pub struct Maai {
    model: Model<'static>,
    state: State,
    // Fields are dropped in this order: the model reads its weights from the file.
    _file: chibi_core::memory::Reserved,
}

#[wasm_bindgen]
impl Maai {
    /// The models in the GGUF file written where `reserve` pointed.
    pub fn from_reserved() -> Result<Maai, JsError> {
        let reserved = chibi_core::memory::own_reserved().ok_or_else(|| JsError::new("call reserve first"))?;
        let file = chibi_core::gguf::read(unsafe { reserved.bytes() }).map_err(|e| JsError::new(&e))?;
        let model = Model::read(&file).map_err(|e| JsError::new(&e))?;
        Ok(Maai { state: model.state(), model, _file: reserved })
    }

    /// Forgets the conversation.
    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// 1280 samples of 16 kHz audio in -1..1 of each -> the 22 values of a Frame, in the order of its fields.
    pub fn step(&mut self, user: &[f32], system: &[f32]) -> Result<Vec<f32>, JsError> {
        if user.len() != STEP || system.len() != STEP {
            return Err(JsError::new(&format!("a step is {STEP} samples of each, not {} and {}", user.len(), system.len())));
        }
        // One value that is not a number would stay in the state, and every later step would be wrong.
        if !user.iter().chain(system).all(|s| s.is_finite()) {
            return Err(JsError::new("the samples are not all finite numbers"));
        }
        Ok(self.model.step(&mut self.state, user, system).values())
    }
}
