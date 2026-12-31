//! A linear layer computed as its weights are stored.
use chibi_core::gguf::Gguf;
use chibi_core::integer::Matrix;
use chibi_core::weights::Weights;

use crate::kernels::eight::{BLOCK, Eight};
use crate::layout::{floats, weights};

enum Stored<'a> {
    Eight(Eight<'a>),
    Other(Matrix<'a>),
}

/// A matrix [outputs, inputs], read where the file stores it, and its bias.
pub struct Linear<'a> {
    matrix: Stored<'a>,
    bias: Option<&'a [f32]>,
    pub inputs: usize,
    pub outputs: usize,
}

impl<'a> Linear<'a> {
    pub fn read(g: &Gguf<'a>, name: &str, inputs: usize, outputs: usize) -> Result<Self, String> {
        Ok(Linear { bias: Some(floats(g, &format!("{name}.bias"), &[outputs])?), ..Self::without_bias(g, name, inputs, outputs)? })
    }

    pub fn without_bias(g: &Gguf<'a>, name: &str, inputs: usize, outputs: usize) -> Result<Self, String> {
        let matrix = match weights(g, &format!("{name}.weight"), &[outputs, inputs])? {
            Weights::Q8(raw) if inputs.is_multiple_of(BLOCK) => Stored::Eight(Eight::new(raw, outputs, inputs)),
            w => Stored::Other(Matrix::new(w, outputs, inputs)),
        };
        Ok(Linear { matrix, bias: None, inputs, outputs })
    }

    /// [rows, inputs] -> [rows, outputs]
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        match &self.matrix {
            Stored::Eight(matrix) => matrix.apply(x, self.bias),
            Stored::Other(matrix) => matrix.apply(x, self.bias, x.len() / self.inputs, self.inputs, self.outputs),
        }
    }
}
