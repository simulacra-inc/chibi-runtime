//! The loops of this model that chibi-core has none for: attention's products of two computed matrices, depthwise
//! convolutions and Zipformer's activations, each written once over chibi-core's `lanes`.
pub mod activation;
pub mod product;
