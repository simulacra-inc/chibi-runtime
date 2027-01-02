//! The transducer loss of one utterance over its whole lattice, and the gradients of the joiner's low-rank matrices and of
//! the encoder's output. The logits are computed twice, first for the arcs' probabilities and then, only at the nodes that the
//! paths pass, for the gradient, so that the lattice of 4,935 logits a node is never held.
use chibi_asr_v2::config::Config;

use crate::ops::Linear;
use crate::store::Store;

const BLANK: usize = 0;
/// Nodes whose logits are computed at a time.
const NODES: usize = 64;

pub struct Transducer {
    embedding: usize,
    convolution: usize,
    context: usize,
    group: usize,
    encoder: Linear,
    decoder: Linear,
    output: Linear,
    /// Nodes that the paths pass with less than this probability get no gradient.
    pub least: f64,
}

/// For each frame of the encoder's output, the states first..end that its paths pass, with a margin. The paths of an
/// utterance hardly move from one pass over it to the next, so the next one computes only these nodes.
pub type Band = Vec<[u32; 2]>;
/// States kept on each side of those that the paths pass.
const MARGIN: usize = 1;

/// A band for the same utterance spoken faster or slower, in `frames` frames.
pub fn stretched(band: &Band, frames: usize) -> Band {
    if band.len() == frames {
        return band.clone();
    }
    let by = band.len() as f64 / frames as f64;
    (0..frames).map(|t| {
        let from = ((t as f64 * by) as usize).saturating_sub(1).min(band.len() - 1);
        let to = (((t + 1) as f64 * by).ceil() as usize + 1).clamp(from + 1, band.len());
        [band[from..to].iter().map(|b| b[0]).min().unwrap(), band[from..to].iter().map(|b| b[1]).max().unwrap()]
    }).collect()
}

/// The loss, how many of the lattice's nodes were computed, and at how many of them the gradient was.
pub struct Loss {
    pub value: f64,
    pub nodes: usize,
    pub passed: usize,
    pub band: Band,
}

fn add_logs(a: f64, b: f64) -> f64 {
    let (most, least) = if a > b { (a, b) } else { (b, a) };
    if least == f64::NEG_INFINITY { most } else { most + (least - most).exp().ln_1p() }
}

/// The log-likelihood, and each node's probability of being left by the blank and by its next label. `arcs` holds the two
/// log-probabilities of each node [frames, labels + 1].
fn posteriors(arcs: &[[f64; 2]], frames: usize, labels: usize) -> (f64, Vec<[f64; 2]>) {
    let (width, none) = (labels + 1, f64::NEG_INFINITY);
    let (mut a, mut b) = (vec![none; frames * width], vec![none; (frames + 1) * width]);
    a[0] = 0.0;
    for t in 0..frames {
        for u in 0..width {
            let i = t * width + u;
            if t > 0 {
                a[i] = a[i - width] + arcs[i - width][0];
            }
            if u > 0 {
                a[i] = add_logs(a[i], a[i - 1] + arcs[i - 1][1]);
            }
        }
    }
    b[frames * width + labels] = 0.0;
    for t in (0..frames).rev() {
        for u in (0..width).rev() {
            let i = t * width + u;
            b[i] = b[i + width] + arcs[i][0];
            if u < labels {
                b[i] = add_logs(b[i], b[i + 1] + arcs[i][1]);
            }
        }
    }
    let total = b[0];
    let leave = (0..frames * width).map(|i| {
        let by_label = if i % width < labels { (a[i] + arcs[i][1] + b[i + 1] - total).exp() } else { 0.0 };
        [(a[i] + arcs[i][0] + b[i + width] - total).exp(), by_label]
    }).collect();
    (total, leave)
}

impl Transducer {
    pub fn read(s: &Store, c: &Config) -> Result<Self, String> {
        Ok(Transducer {
            embedding: s.place("decoder.embedding.weight")?,
            convolution: s.place("decoder.conv.weight")?,
            context: c.network.predictor_context,
            group: c.network.predictor_group,
            encoder: Linear::read(s, "joiner.encoder_proj")?,
            decoder: Linear::read(s, "joiner.decoder_proj")?,
            output: Linear::read(s, "joiner.output_linear")?,
            least: 1e-4,
        })
    }

    /// The tokens before label u: nothing, then one blank, then the labels.
    fn history(&self, labels: &[u32], u: usize) -> Vec<Option<usize>> {
        (0..self.context).map(|k| match (u + k).checked_sub(self.context) {
            Some(at) => Some(labels[at] as usize),
            None => (u + k + 1 == self.context).then_some(BLANK),
        }).collect()
    }

    /// The predictor before each label and after the last, [labels + 1, dim], before its activation.
    fn predict(&self, s: &Store, labels: &[u32]) -> Vec<f32> {
        let (dim, group) = (self.decoder.inputs, self.group);
        let w = s.w(self.convolution);
        let mut y = vec![0f32; (labels.len() + 1) * dim];
        for (u, y) in y.chunks_exact_mut(dim).enumerate() {
            for (k, token) in self.history(labels, u).into_iter().enumerate() {
                let Some(token) = token else { continue };
                let row = s.row(self.embedding, token, dim);
                for (c, y) in y.iter_mut().enumerate() {
                    for i in 0..group {
                        *y += row[c / group * group + i] * w[(c * group + i) * self.context + k];
                    }
                }
            }
        }
        y
    }

    /// The loss of `labels` on the encoder's output [frames, dim], over the nodes of `band` if there is one. Adds `scale`
    /// times its gradients to the low-rank matrices', and gives that of the encoder's output, or nothing where `wanted` is
    /// false.
    pub fn learn(&self, s: &mut Store, out: &[f32], labels: &[u32], scale: f32, wanted: bool, band: Option<&Band>) -> (Loss, Vec<f32>) {
        let (width, vocab) = (self.output.inputs, self.output.outputs);
        let frames = out.len() / self.encoder.inputs;
        let states = labels.len() + 1;
        let encoded = self.encoder.apply(s, out);
        let raw = self.predict(s, labels);
        let active: Vec<f32> = raw.iter().map(|v| v.max(0.0)).collect();
        let predicted = self.decoder.apply(s, &active);
        let joined = |nodes: &[usize]| -> Vec<f32> {
            nodes.iter().flat_map(|i| {
                let (e, p) = (&encoded[i / states * width..][..width], &predicted[i % states * width..][..width]);
                e.iter().zip(p).map(|(e, p)| crate::attention::tanh(e + p))
            }).collect()
        };
        let band = band.map(|b| stretched(b, frames));
        let all: Vec<usize> = match &band {
            Some(band) => band.iter().enumerate().flat_map(|(t, [a, b])| t * states + *a as usize..t * states + *b as usize).collect(),
            None => (0..frames * states).collect(),
        };
        let mut arcs = vec![[f64::NEG_INFINITY; 2]; frames * states];
        for nodes in all.chunks(NODES) {
            let mut logits = self.output.apply(s, &joined(nodes));
            for (i, row) in nodes.iter().zip(logits.chunks_exact_mut(vocab)) {
                let next = labels.get(i % states).map(|l| *l as usize);
                let total = log_sum(row);
                arcs[*i] = [f64::from(row[BLANK]) - total, next.map_or(f64::NEG_INFINITY, |l| f64::from(row[l]) - total)];
            }
        }
        let (total, leave) = posteriors(&arcs, frames, labels.len());
        let computed = all.len();
        let passed: Vec<usize> = all.into_iter().filter(|i| leave[*i][0] + leave[*i][1] > self.least).collect();
        let band = (0..frames).map(|t| {
            let on = |u: &usize| leave[t * states + u][0] + leave[t * states + u][1] > 1e-6;
            let (a, b) = ((0..states).find(on).unwrap_or(0), (0..states).rev().find(on).unwrap_or(states - 1));
            [a.saturating_sub(MARGIN) as u32, (b + 1 + MARGIN).min(states) as u32]
        }).collect();
        let (mut dencoded, mut dpredicted) = (vec![0f32; encoded.len()], vec![0f32; predicted.len()]);
        for nodes in passed.chunks(NODES) {
            let x = joined(nodes);
            let mut d = self.output.apply(s, &x);
            for (i, row) in nodes.iter().zip(d.chunks_exact_mut(vocab)) {
                let [blank, label] = leave[*i];
                let total = log_sum(row) as f32;
                row.iter_mut().for_each(|v| *v = chibi_core::fastmath::exp(*v - total));
                let through = (blank + label) as f32 * scale;
                row.iter_mut().for_each(|v| *v *= through);
                row[BLANK] -= blank as f32 * scale;
                if let Some(l) = labels.get(i % states) {
                    row[*l as usize] -= label as f32 * scale;
                }
            }
            let dx = self.output.back(s, &x, &d);
            for ((i, dx), x) in nodes.iter().zip(dx.chunks_exact(width)).zip(x.chunks_exact(width)) {
                let (e, p) = (&mut dencoded[i / states * width..][..width], &mut dpredicted[i % states * width..][..width]);
                for c in 0..width {
                    let d = dx[c] * (1.0 - x[c] * x[c]);
                    e[c] += d;
                    p[c] += d;
                }
            }
        }
        self.decoder.learn(s, &active, &dpredicted);
        let dout = if wanted { self.encoder.back(s, out, &dencoded) } else {
            self.encoder.learn(s, out, &dencoded);
            Vec::new()
        };
        (Loss { value: -total, nodes: computed, passed: passed.len(), band }, dout)
    }
}

/// log Σ exp(row), summed in float64: in float32 the thousands of terms far below the largest were rounded away one by
/// one, and the loss came out 2.7e-4 to 3.7e-4 below PyTorch's on utterances of 2.5 and 5.6 s (2027-01-02).
fn log_sum(row: &[f32]) -> f64 {
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    f64::from(top) + row.iter().map(|v| f64::from(chibi_core::fastmath::exp(v - top))).sum::<f64>().ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posteriors_match_the_sum_over_every_path() {
        // 4 frames and 3 labels: a path is the frame at which each label is written, in order.
        let (frames, labels) = (4, 3);
        let arcs: Vec<[f64; 2]> = (0..frames * (labels + 1)).map(|i| [-0.3 - (i * 7 % 5) as f64 * 0.4, -0.2 - (i * 3 % 7) as f64 * 0.3]).collect();
        let (mut sum, mut leave) = (0.0, vec![[0.0; 2]; arcs.len()]);
        for a in 0..frames { for b in a..frames { for c in b..frames {
            let (mut u, mut p, mut passed) = (0, 0.0, Vec::new());
            for t in 0..frames {
                while u < labels && [a, b, c][u] == t {
                    passed.push((t * (labels + 1) + u, 1));
                    u += 1;
                }
                passed.push((t * (labels + 1) + u, 0));
            }
            passed.iter().for_each(|(i, k)| p += arcs[*i][*k]);
            sum += p.exp();
            passed.iter().for_each(|(i, k)| leave[*i][*k] += p.exp());
        } } }
        let (total, got) = posteriors(&arcs, frames, labels);
        assert!((total - sum.ln()).abs() < 1e-12);
        for (got, want) in got.iter().zip(&leave) {
            assert!((got[0] - want[0] / sum).abs() < 1e-12 && (got[1] - want[1] / sum).abs() < 1e-12);
        }
    }
}
