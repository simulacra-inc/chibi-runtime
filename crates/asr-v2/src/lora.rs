//! A LoRA of chibi-asr-v2: low-rank matrices trained beside some of its matrices, for a user's words. It is a safetensors
//! file of float16 tensors `<matrix>.lora_down` [rank, inputs] and `<matrix>.lora_up` [outputs, rank], beside the matrix
//! `<matrix>.weight` [outputs, inputs], and of text metadata: `model` "chibi-asr-v2", `base_version` and
//! `base_checkpoint`, the `general.version` and `chibi.checkpoint.sha256` of the model file it was trained on, `scale`,
//! and `words`, a JSON list of {written, readings}. `apply` adds scale x up x down into a model file's own matrices, in
//! their own types, before the model is read, so recognition runs as fast as without it.
use chibi_core::gguf::{self, Gguf, Value};
use chibi_core::weights::{Weights, half};

const BLOCK: usize = 32;

/// A word the LoRA was trained for: how it is written, which recognition registers, and the readings it was spoken in.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub written: String,
    pub readings: Vec<String>,
}

/// The two low-rank matrices beside `<matrix>.weight`, in float32.
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    pub matrix: String,
    pub rank: usize,
    pub inputs: usize,
    pub outputs: usize,
    /// [rank, inputs]
    pub down: Vec<f32>,
    /// [outputs, rank]
    pub up: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Lora {
    pub base_version: String,
    pub base_checkpoint: String,
    pub scale: f32,
    pub words: Vec<Word>,
    pub pairs: Vec<Pair>,
}

fn text<'a>(about: &'a serde_json::Map<String, serde_json::Value>, key: &str) -> Result<&'a str, String> {
    about.get(key).and_then(|v| v.as_str()).ok_or_else(|| format!("the LoRA has no metadata {key}"))
}

/// The `general.version` and `chibi.checkpoint.sha256` of a chibi-asr-v2 file, which a LoRA names as its base.
pub fn identity(g: &Gguf) -> (String, String) {
    let key = |k: &str| match g.keys.get(k) { Some(Value::Str(s)) => s.clone(), _ => String::new() };
    (key("general.version"), key("chibi.checkpoint.sha256"))
}

impl Lora {
    pub fn read(bytes: &[u8]) -> Result<Lora, String> {
        let size = bytes.get(..8).map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize).ok_or("the LoRA file is cut short")?;
        let head = bytes.get(8..8usize.saturating_add(size)).ok_or("the LoRA file is cut short")?;
        let data = &bytes[8 + size..];
        let serde_json::Value::Object(mut header) = serde_json::from_slice(head).map_err(|e| format!("the LoRA's header: {e}"))? else {
            return Err("the LoRA's header is not an object".into());
        };
        let Some(serde_json::Value::Object(about)) = header.remove("__metadata__") else { return Err("the LoRA has no metadata".into()) };
        if text(&about, "model")? != "chibi-asr-v2" {
            return Err(format!("the LoRA is for {}, not chibi-asr-v2", text(&about, "model")?));
        }
        let scale: f32 = text(&about, "scale")?.parse().map_err(|_| "the LoRA's scale is not a number")?;
        let words: Vec<serde_json::Value> = serde_json::from_str(text(&about, "words")?).map_err(|e| format!("the LoRA's words: {e}"))?;
        let words = words.iter().map(|w| {
            let written = w["written"].as_str().ok_or("a word of the LoRA has no written form")?.to_owned();
            let readings = w["readings"].as_array().ok_or("a word of the LoRA has no readings")?.iter()
                .map(|r| r.as_str().map(str::to_owned).ok_or("a reading of the LoRA is not text")).collect::<Result<_, _>>()?;
            Ok(Word { written, readings })
        }).collect::<Result<Vec<_>, &str>>()?;

        let tensor = |name: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
            let t = header.get(name).ok_or_else(|| format!("the LoRA has no tensor {name}"))?;
            if t["dtype"] != "F16" {
                return Err(format!("the LoRA's {name} is not float16"));
            }
            let shape: Vec<usize> = t["shape"].as_array().ok_or("a LoRA tensor has no shape")?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
            let [from, to] = [0, 1].map(|i| t["data_offsets"][i].as_u64().unwrap_or(u64::MAX) as usize);
            let raw = data.get(from..to).filter(|r| r.len() == 2 * shape.iter().product::<usize>()).ok_or_else(|| format!("the LoRA's {name} lies outside it"))?;
            Ok((shape, raw.chunks_exact(2).map(|b| half(u16::from_le_bytes([b[0], b[1]]))).collect()))
        };
        let mut matrices: Vec<&str> = header.keys().filter_map(|k| k.strip_suffix(".lora_down")).collect();
        matrices.sort_unstable();
        let mut pairs = Vec::new();
        for matrix in matrices {
            let (down_shape, down) = tensor(&format!("{matrix}.lora_down"))?;
            let (up_shape, up) = tensor(&format!("{matrix}.lora_up"))?;
            let [rank, inputs] = down_shape[..] else { return Err(format!("the LoRA's {matrix}.lora_down is not a matrix")) };
            if up_shape.len() != 2 || up_shape[1] != rank {
                return Err(format!("the LoRA's {matrix}.lora_up does not go with its lora_down"));
            }
            pairs.push(Pair { matrix: matrix.to_owned(), rank, inputs, outputs: up_shape[0], down, up });
        }
        if let Some(other) = header.keys().find(|k| !k.strip_suffix(".lora_up").or(k.strip_suffix(".lora_down")).is_some_and(|m| pairs.iter().any(|p| p.matrix == m))) {
            return Err(format!("the LoRA's tensor {other} is no half of a pair"));
        }
        Ok(Lora { base_version: text(&about, "base_version")?.to_owned(), base_checkpoint: text(&about, "base_checkpoint")?.to_owned(),
                  scale, words, pairs })
    }

    /// A LoRA read elsewhere, as chibi-runtime/asr-v2 reads the file's JSON: each pair's matrix, its rank, inputs and
    /// outputs in `sizes`, and the float16 values of its lora_down and then its lora_up in `values`, one pair after another.
    pub fn from_parts(matrices: Vec<String>, sizes: &[u32], values: &[u16], scale: f32, base_version: String, base_checkpoint: String)
                      -> Result<Lora, String> {
        if sizes.len() != 3 * matrices.len() {
            return Err("the LoRA gives no rank, inputs and outputs for each matrix".into());
        }
        let mut rest = values;
        let mut pairs = Vec::new();
        for (matrix, size) in matrices.into_iter().zip(sizes.chunks_exact(3)) {
            let [rank, inputs, outputs] = [0, 1, 2].map(|i| size[i] as usize);
            let (down, up) = (rank * inputs, outputs * rank);
            if rest.len() < down + up {
                return Err(format!("the LoRA's values end before those of {matrix}"));
            }
            let (own, after) = rest.split_at(down + up);
            let own: Vec<f32> = own.iter().map(|v| half(*v)).collect();
            pairs.push(Pair { matrix, rank, inputs, outputs, down: own[..down].to_vec(), up: own[down..].to_vec() });
            rest = after;
        }
        if !rest.is_empty() {
            return Err("the LoRA has values past those of its matrices".into());
        }
        Ok(Lora { base_version, base_checkpoint, scale, words: Vec::new(), pairs })
    }

    /// The file `read` reads, its values rounded to float16.
    pub fn write(&self) -> Vec<u8> {
        let words: Vec<_> = self.words.iter().map(|w| serde_json::json!({ "written": w.written, "readings": w.readings })).collect();
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".into(), serde_json::json!({
            "model": "chibi-asr-v2", "base_version": self.base_version, "base_checkpoint": self.base_checkpoint,
            "scale": self.scale.to_string(), "words": serde_json::Value::from(words).to_string(),
        }));
        let mut data = Vec::new();
        for p in &self.pairs {
            for (part, shape, values) in [("lora_down", [p.rank, p.inputs], &p.down), ("lora_up", [p.outputs, p.rank], &p.up)] {
                let from = data.len();
                data.extend(values.iter().flat_map(|v| to_half(*v).to_le_bytes()));
                header.insert(format!("{}.{part}", p.matrix), serde_json::json!({ "dtype": "F16", "shape": shape, "data_offsets": [from, data.len()] }));
            }
        }
        let mut head = serde_json::Value::Object(header).to_string().into_bytes();
        head.resize(head.len().next_multiple_of(8), b' ');
        [&(head.len() as u64).to_le_bytes()[..], &head, &data].concat()
    }
}

/// The nearest float16, ties to even, as numpy casts.
pub fn to_half(v: f32) -> u16 {
    let (sign, a) = ((v.to_bits() >> 16 & 0x8000) as u16, v.abs());
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    if a < 6.103_515_6e-5 {
        return sign | (f64::from(a) * f64::from(1u32 << 24)).round_ties_even() as u16;
    }
    let bits = a.to_bits() - (112 << 23);
    let (kept, rest) = (bits >> 13, bits & 0x1fff);
    sign | (kept + u32::from(rest > 0x1000 || rest == 0x1000 && kept & 1 == 1)) as u16
}

/// Q8_0 as reference/common's quant.py writes it.
fn q8_blocks(w: &[f32], out: &mut [u8]) {
    for (values, block) in w.chunks_exact(BLOCK).zip(out.chunks_exact_mut(34)) {
        let d = to_half(values.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0);
        let step = half(d);
        block[..2].copy_from_slice(&d.to_le_bytes());
        for (v, q) in values.iter().zip(&mut block[2..]) {
            *q = if step > 0.0 { (v / step).round_ties_even().clamp(-127.0, 127.0) as i8 as u8 } else { 0 };
        }
    }
}

enum Kind {
    F32,
    F16,
    Q8,
}

/// Adds `lora` into the matrices of the chibi-asr-v2 file `file`, which must be the one it was trained on.
pub fn apply(file: &mut [u8], lora: &Lora) -> Result<(), String> {
    let mut changes = Vec::new();
    {
        let g = gguf::read(file)?;
        let (version, checkpoint) = identity(&g);
        if (version.as_str(), checkpoint.as_str()) != (lora.base_version.as_str(), lora.base_checkpoint.as_str()) {
            let short = |s: &str| s.chars().take(12).collect::<String>();
            return Err(format!("the LoRA was trained on chibi-asr-v2 {} ({}), not on this file's {version} ({})", lora.base_version,
                               short(&lora.base_checkpoint), short(&checkpoint)));
        }
        for p in &lora.pairs {
            let name = format!("{}.weight", p.matrix);
            let t = g.tensor(&name)?;
            if t.shape != [p.outputs, p.inputs] {
                return Err(format!("the LoRA's {} is {} x {} and {name} is {}", p.matrix, p.outputs, p.inputs, gguf::shape_text(&t.shape)));
            }
            let (kind, raw) = match t.weights {
                Weights::F32(data) => (Kind::F32, (data.as_ptr() as usize, 4 * data.len())),
                Weights::F16(raw) => (Kind::F16, (raw.as_ptr() as usize, raw.len())),
                Weights::Q8(raw) => (Kind::Q8, (raw.as_ptr() as usize, raw.len())),
                Weights::Q4(_) => return Err("a LoRA is added only to a file of int8, float16 or float32 weights, not int4".into()),
            };
            let mut w = vec![0f32; p.outputs * p.inputs];
            t.weights.values(0, w.len(), &mut w);
            for (o, row) in w.chunks_exact_mut(p.inputs).enumerate() {
                for r in 0..p.rank {
                    let u = lora.scale * p.up[o * p.rank + r];
                    for (x, d) in row.iter_mut().zip(&p.down[r * p.inputs..(r + 1) * p.inputs]) {
                        *x += u * d;
                    }
                }
            }
            changes.push((kind, raw.0 - file.as_ptr() as usize, raw.1, w));
        }
    }
    for (kind, at, size, w) in changes {
        let to = &mut file[at..at + size];
        match kind {
            Kind::F32 => to.chunks_exact_mut(4).zip(&w).for_each(|(b, v)| b.copy_from_slice(&v.to_le_bytes())),
            Kind::F16 => to.chunks_exact_mut(2).zip(&w).for_each(|(b, v)| b.copy_from_slice(&to_half(*v).to_le_bytes())),
            Kind::Q8 => q8_blocks(&w, to),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_float16_comes_back_and_ties_go_to_even() {
        for bits in (0..0x7c00u16).chain(0x8000..0xfc00) {
            assert_eq!(to_half(half(bits)), bits);
        }
        for bits in [0x3c00u16, 0x3c01, 0x0001, 0x0400, 0x7bfe] {
            let middle = (half(bits) + half(bits + 1)) / 2.0;
            assert_eq!(to_half(middle) % 2, 0, "{bits:x}");
        }
    }

    #[test]
    fn int8_blocks_read_back_are_written_again_as_they_were() {
        let mut state = 1u64;
        let values: Vec<f32> = (0..4 * BLOCK).map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 3.0
        }).collect();
        let mut first = vec![0u8; 4 * 34];
        q8_blocks(&values, &mut first);
        let mut read = vec![0f32; values.len()];
        Weights::Q8(&first).values(0, read.len(), &mut read);
        let mut second = vec![0u8; 4 * 34];
        q8_blocks(&read, &mut second);
        assert_eq!(first, second);
    }

    #[test]
    fn a_written_lora_reads_back_as_it_was_in_float16() {
        let value = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 5040.0;
        let pair = |matrix: &str, rank, inputs, outputs| Pair {
            matrix: matrix.into(), rank, inputs, outputs,
            down: (0..rank * inputs).map(value).collect(), up: (0..outputs * rank).map(|i| value(i + 3)).collect(),
        };
        let lora = Lora {
            base_version: "0.2.0".into(), base_checkpoint: "ab".repeat(32), scale: 0.5,
            words: vec![Word { written: "逆瀬川".into(), readings: vec!["サカセガワ".into()] }],
            pairs: vec![pair("joiner.output_linear", 2, 3, 5), pair("encoder.encoders.3.x.in_proj", 4, 1, 2)],
        };
        let mut want = lora.clone();
        want.pairs.iter_mut().for_each(|p| p.down.iter_mut().chain(&mut p.up).for_each(|v| *v = half(to_half(*v))));
        want.pairs.sort_by(|a, b| a.matrix.cmp(&b.matrix));
        assert_eq!(Lora::read(&lora.write()).unwrap(), want);
    }
}
