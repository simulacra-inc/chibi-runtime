//! The model's weights, the low-rank matrices beside some of its matrices with their gradients, and AdamW. A tensor is
//! known by its place in the store.
use std::collections::HashMap;

use chibi_asr_v2::lora::Pair;
use chibi_core::gguf::Gguf;
use chibi_core::weights::Weights;

use crate::gemm::Matrix;

pub struct Param {
    pub name: String,
    pub shape: Vec<usize>,
    /// Empty for a matrix left in the file's int8 blocks.
    pub w: Vec<f32>,
    pub raw: Option<&'static [u8]>,
    /// The gradient and AdamW's two moments, which only the low-rank matrices have.
    pub g: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

pub struct Store {
    pub params: Vec<Param>,
    places: HashMap<String, usize>,
    steps: i32,
    /// What the low-rank matrices' product is multiplied by.
    pub scale: f32,
}

/// SplitMix64 as floats in -1..1.
pub struct Chance(pub u64);

impl Chance {
    pub fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    /// 0..count
    pub fn below(&mut self, count: usize) -> usize {
        (((self.next() + 1.0) * 0.5 * count as f32) as usize).min(count - 1)
    }
}

impl Store {
    /// Every tensor of `g` but the convolutions before the encoder, which the runtime reads from the file, and low-rank
    /// matrices of `rank` beside each matrix that `lowered` picks by its name without ".weight": W x becomes
    /// W x + scale · up (down x). down starts at random and up at zeros, so that nothing changes before the first step;
    /// the seed is fixed so that every worker starts from the same values.
    pub fn new(g: &Gguf<'static>, rank: usize, scale: f32, lowered: impl Fn(&str) -> bool) -> Result<Self, String> {
        let mut names: Vec<&String> = g.tensors.keys().filter(|n| !n.starts_with("encoder_embed.")).collect();
        names.sort();
        let mut params = Vec::new();
        for name in names {
            let t = &g.tensors[name];
            let count = t.shape.iter().product();
            let (w, raw) = match t.weights {
                Weights::Q8(raw) => (Vec::new(), Some(raw)),
                Weights::Q4(_) => return Err("a LoRA is trained on a file of int8, float16 or float32 weights, not int4".into()),
                _ => {
                    let mut w = vec![0f32; count];
                    t.weights.values(0, count, &mut w);
                    (w, None)
                }
            };
            params.push(Param { name: name.clone(), shape: t.shape.clone(), w, raw, g: Vec::new(), m: Vec::new(), v: Vec::new() });
        }
        let mut chance = Chance(1);
        for i in 0..params.len() {
            let Some(name) = params[i].name.strip_suffix(".weight").filter(|n| lowered(n)).map(str::to_owned) else { continue };
            let (outputs, inputs) = (params[i].shape[0], params[i].shape[1]);
            let bound = 1.0 / (inputs as f32).sqrt();
            let down = (0..rank * inputs).map(|_| chance.next() * bound).collect();
            params.push(low(format!("{name}.lora_down"), vec![rank, inputs], down));
            params.push(low(format!("{name}.lora_up"), vec![outputs, rank], vec![0f32; outputs * rank]));
        }
        let places = params.iter().enumerate().map(|(i, p)| (p.name.clone(), i)).collect();
        Ok(Store { params, places, steps: 0, scale })
    }

    pub fn place(&self, name: &str) -> Result<usize, String> {
        self.places.get(name).copied().ok_or_else(|| format!("the file has no tensor {name}"))
    }

    pub fn w(&self, place: usize) -> &[f32] {
        &self.params[place].w
    }

    pub fn matrix(&self, place: usize) -> Matrix<'_> {
        let p = &self.params[place];
        p.raw.map_or(Matrix::Floats(&p.w), Matrix::Blocks)
    }

    /// Row `r` of a matrix.
    pub fn row(&self, place: usize, r: usize, width: usize) -> Vec<f32> {
        let p = &self.params[place];
        let mut out = vec![0f32; width];
        p.raw.map_or(Weights::F32(&p.w), Weights::Q8).values(r * width, width, &mut out);
        out
    }

    /// The low-rank matrices, down before up, in the order of their gradients.
    pub fn lows(&self) -> impl Iterator<Item = &Param> {
        self.params.iter().filter(|p| !p.g.is_empty())
    }

    /// How many values the low-rank matrices have, as their gradients.
    pub fn size(&self) -> usize {
        self.lows().map(|p| p.g.len()).sum()
    }

    /// The low-rank matrices' gradients one after another, which are then cleared.
    pub fn take_gradients(&mut self) -> Vec<f32> {
        let all = self.lows().flat_map(|p| p.g.iter().copied()).collect();
        self.params.iter_mut().for_each(|p| p.g.fill(0.0));
        all
    }

    /// Adds the gradients of another copy, as `take_gradients` gave them.
    pub fn add_gradients(&mut self, mut all: &[f32]) -> Result<(), String> {
        if all.len() != self.size() {
            return Err(format!("{} gradients were given for {} values", all.len(), self.size()));
        }
        for p in self.params.iter_mut().filter(|p| !p.g.is_empty()) {
            let (own, rest) = all.split_at(p.g.len());
            p.g.iter_mut().zip(own).for_each(|(g, d)| *g += d);
            all = rest;
        }
        Ok(())
    }

    /// One AdamW step without decay on the gradients scaled by `scale` and clipped to a norm of `most`, which are then
    /// cleared. Gives their norm before the clip.
    pub fn step(&mut self, rate: f32, scale: f32, most: f32) -> Result<f32, String> {
        let (b1, b2, tiny) = (0.9f32, 0.98f32, 1e-8f32);
        let norm = self.lows().map(|p| p.g.iter().map(|g| f64::from(*g) * f64::from(*g)).sum::<f64>()).sum::<f64>().sqrt() as f32 * scale;
        if !norm.is_finite() {
            return Err("the gradients are not finite".into());
        }
        let scale = scale * (most / (norm + 1e-6)).min(1.0);
        self.steps += 1;
        let (c1, c2) = (1.0 - b1.powi(self.steps), 1.0 - b2.powi(self.steps));
        for p in &mut self.params {
            for (((w, g), m), v) in p.w.iter_mut().zip(&mut p.g).zip(&mut p.m).zip(&mut p.v) {
                let d = *g * scale;
                *m = b1 * *m + (1.0 - b1) * d;
                *v = b2 * *v + (1.0 - b2) * d * d;
                *w -= rate * (*m / c1) / ((*v / c2).sqrt() + tiny);
                *g = 0.0;
            }
        }
        Ok(norm)
    }

    /// The low-rank matrices as a LoRA's pairs.
    pub fn pairs(&self) -> Vec<Pair> {
        self.lows().filter_map(|p| {
            let matrix = p.name.strip_suffix(".lora_down")?;
            let up = &self.params[self.places[&format!("{matrix}.lora_up")]];
            Some(Pair { matrix: matrix.to_owned(), rank: p.shape[0], inputs: p.shape[1], outputs: up.shape[0], down: p.w.clone(), up: up.w.clone() })
        }).collect()
    }

    /// The values of a LoRA's pairs in the place of the low-rank matrices, which must be the same matrices.
    pub fn put(&mut self, pairs: &[Pair]) -> Result<(), String> {
        if pairs.len() * 2 != self.lows().count() {
            return Err(format!("the LoRA has {} pairs, and the trainer {}", pairs.len(), self.lows().count() / 2));
        }
        for pair in pairs {
            for (part, shape, values) in [("lora_down", [pair.rank, pair.inputs], &pair.down), ("lora_up", [pair.outputs, pair.rank], &pair.up)] {
                let name = format!("{}.{part}", pair.matrix);
                let p = self.place(&name).ok().map(|i| &mut self.params[i]).filter(|p| p.shape == shape)
                    .ok_or_else(|| format!("the trainer has no {name} of {} x {}", shape[0], shape[1]))?;
                p.w.copy_from_slice(values);
            }
        }
        Ok(())
    }
}

fn low(name: String, shape: Vec<usize>, w: Vec<f32>) -> Param {
    let zeros = vec![0f32; w.len()];
    Param { name, shape, w, raw: None, g: zeros.clone(), m: zeros.clone(), v: zeros }
}
