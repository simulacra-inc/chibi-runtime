//! chibi-asr-v2, a streaming Zipformer2 transducer (icefall's): samples -> log-mel (`frontend`) -> convolutions that halve
//! its frames (`embed`) -> stacks of layers (`zipformer`, `layer`, `convolution`) -> the predictor and the joiner
//! (`transducer`) -> greedy or beam search (`search`), with a user's words (`words`) -> text. `recognize` runs them on a
//! whole utterance or on one as it arrives.
pub mod config;
pub mod convolution;
pub mod embed;
mod fillers;
pub mod frontend;
mod kernels;
pub mod layer;
pub mod layout;
pub mod recognize;
pub mod search;
pub mod transducer;
#[cfg(target_arch = "wasm32")]
mod web;
pub mod words;
pub mod zipformer;
