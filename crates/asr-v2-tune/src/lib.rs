//! A LoRA of chibi-asr-v2 trained in the browser for a user's words: an utterance and its text -> the transducer loss and
//! the gradients of low-rank matrices beside some of the model's matrices (`trainer`), AdamW (`store`), and the LoRA file
//! that chibi-asr-v2's `lora` adds into the model file. The model's own weights stay as the file has them, int8 included.
pub mod attention;
pub mod augment;
pub mod convolution;
pub mod encoder;
pub mod gemm;
pub mod ops;
pub mod store;
pub mod trainer;
pub mod transducer;
#[cfg(target_arch = "wasm32")]
mod web;
