//! The loops of this model that chibi-core has none for: attention's products of two computed matrices, depthwise
//! convolutions, Zipformer's activations and the integer product of Q8_0 weights, each written once over `lanes`.
pub mod activation;
mod eight;
pub mod lanes;
pub mod linear;
pub mod product;
