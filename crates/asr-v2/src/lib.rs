//! chibi-asr-v2, a streaming Zipformer2 transducer (icefall's): samples -> log-mel (`frontend`) -> convolutions that halve
//! its frames (`embed`) -> stacks of layers (`zipformer`, `layer`, `convolution`) -> the predictor and the joiner
//! (`transducer`) -> greedy or beam search (`search`), with a user's words (`words`) -> text. `recognize` runs them on a
//! whole utterance or on one as it arrives, and `lora` adds a LoRA trained for a user's words into the file first.
pub mod config;
pub mod convolution;
pub mod embed;
mod fillers;
pub mod frontend;
mod kernels;
pub mod layer;
pub mod layout;
pub mod lora;
pub mod recognize;
pub mod search;
pub mod transducer;
#[cfg(all(target_arch = "wasm32", feature = "web"))]
mod web;
pub mod words;
pub mod zipformer;

/// Zipformer's activation, which chibi-asr-v2-tune computes as recognition does.
pub use kernels::activation::Swoosh;
