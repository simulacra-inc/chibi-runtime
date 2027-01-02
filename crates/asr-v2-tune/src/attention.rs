//! The attention weights of a layer, computed once, and the three modules that use them.
use crate::gemm::{View, add_product};
use crate::ops::{Linear, add};
use crate::store::Store;

/// Which frames a frame sees. A whole utterance is one chunk; streaming, a chunk sees itself and `left` frames before it.
#[derive(Clone, Copy, Debug)]
pub struct Sight {
    pub chunk: usize,
    pub left: usize,
    /// The frames that are audio; those after are padding, seen by none.
    pub valid: usize,
}

impl Sight {
    pub fn of(&self, t: usize) -> std::ops::Range<usize> {
        let start = t / self.chunk * self.chunk;
        start.saturating_sub(self.left)..(start + self.chunk).min(self.valid)
    }
}

/// [heads, frames, frames]
pub struct Weights {
    pub values: Vec<f32>,
    pub frames: usize,
}

pub struct Asks {
    asks: Linear,
    position: Linear,
    heads: usize,
    query: usize,
    each: usize,
}

pub struct AsksSeen {
    x: Vec<f32>,
    asks: Vec<f32>,
    /// [2 · frames - 1, heads · each], the distances' part.
    spans: Vec<f32>,
}

impl Asks {
    pub fn read(s: &Store, name: &str, heads: usize, query: usize, each: usize) -> Result<Self, String> {
        Ok(Asks { asks: Linear::read(s, &format!("{name}.in_proj"))?, position: Linear::without_bias(s, &format!("{name}.linear_pos"))?, heads, query, each })
    }

    /// `distances` [2 · frames - 1, encoding], from -(frames - 1) up, of source minus target.
    pub fn weigh(&self, s: &Store, x: &[f32], distances: &[f32], sight: Sight) -> (Weights, AsksSeen) {
        let (heads, q, p) = (self.heads, self.query, self.each);
        let asks = self.asks.apply(s, x);
        let spans = self.position.apply(s, distances);
        let (width, t) = (self.asks.outputs, x.len() / self.asks.inputs);
        let mut values = vec![0f32; heads * t * t];
        for (h, scores) in values.chunks_exact_mut(t * t).enumerate() {
            let (queries, keys) = (View::rows(&asks[h * q..], width), View { data: &asks[(heads + h) * q..], down: 1, across: width });
            add_product(queries, keys, t, q, t, scores, t);
            for (r, row) in scores.chunks_exact_mut(t).enumerate() {
                let asked = &asks[r * width + 2 * heads * q + h * p..][..p];
                let seen = sight.of(r);
                for c in seen.clone() {
                    let span = &spans[(c + t - 1 - r) * heads * p + h * p..][..p];
                    row[c] += asked.iter().zip(span).map(|(a, b)| a * b).sum::<f32>();
                }
                chibi_core::ops::softmax(&mut row[seen.clone()], 1.0);
                row[..seen.start].fill(0.0);
                row[seen.end..].fill(0.0);
            }
        }
        (Weights { values, frames: t }, AsksSeen { x: x.to_vec(), asks, spans })
    }

    /// `dw` is the gradient of the weights. Gives that of x.
    pub fn back(&self, s: &mut Store, seen: &AsksSeen, sight: Sight, weights: &Weights, mut dw: Vec<f32>) -> Vec<f32> {
        let (heads, q, p) = (self.heads, self.query, self.each);
        let (width, t) = (self.asks.outputs, weights.frames);
        let mut da = vec![0f32; seen.asks.len()];
        for (h, (d, w)) in dw.chunks_exact_mut(t * t).zip(weights.values.chunks_exact(t * t)).enumerate() {
            for (r, (d, w)) in d.chunks_exact_mut(t).zip(w.chunks_exact(t)).enumerate() {
                let see = sight.of(r);
                let (d, w) = (&mut d[..], &w[see.clone()]);
                let mean = chibi_core::ops::dot(&d[see.clone()], w);
                d[..see.start].fill(0.0);
                d[see.end..].fill(0.0);
                d[see.clone()].iter_mut().zip(w).for_each(|(d, w)| *d = (*d - mean) * w);
                let at = r * width + 2 * heads * q + h * p;
                let mut asked = [0f32; 16];
                for c in see {
                    let span = (c + t - 1 - r) * heads * p + h * p;
                    for k in 0..p {
                        asked[k] += d[c] * seen.spans[span + k];
                    }
                }
                da[at..][..p].copy_from_slice(&asked[..p]);
            }
            let (queries, keys) = (&seen.asks[h * q..], &seen.asks[(heads + h) * q..]);
            add_product(View::rows(d, t), View::rows(keys, width), t, t, q, &mut da[h * q..], width);
            add_product(View::turned(d, t), View::rows(queries, width), t, t, q, &mut da[(heads + h) * q..], width);
        }
        self.asks.back(s, &seen.x, &da)
    }
}

/// x + out(weights · into(x)), head by head.
pub struct Attend {
    into: Linear,
    out: Linear,
    heads: usize,
}

pub struct AttendSeen {
    x: Vec<f32>,
    values: Vec<f32>,
    mixed: Vec<f32>,
}

impl Attend {
    pub fn read(s: &Store, name: &str, heads: usize) -> Result<Self, String> {
        Ok(Attend { into: Linear::read(s, &format!("{name}.in_proj"))?, out: Linear::read(s, &format!("{name}.out_proj"))?, heads })
    }

    pub fn add(&self, s: &Store, x: &mut [f32], weights: &Weights) -> AttendSeen {
        let (t, width) = (weights.frames, self.into.outputs);
        let each = width / self.heads;
        let values = self.into.apply(s, x);
        let mut mixed = vec![0f32; values.len()];
        for (h, w) in weights.values.chunks_exact(t * t).enumerate() {
            add_product(View::rows(w, t), View::rows(&values[h * each..], width), t, t, each, &mut mixed[h * each..], width);
        }
        let seen = AttendSeen { x: x.to_vec(), values, mixed };
        add(x, &self.out.apply(s, &seen.mixed));
        seen
    }

    pub fn back(&self, s: &mut Store, seen: &AttendSeen, weights: &Weights, dw: &mut [f32], dx: &mut [f32]) {
        let (t, width) = (weights.frames, self.into.outputs);
        let each = width / self.heads;
        let dmixed = self.out.back(s, &seen.mixed, dx);
        let mut dvalues = vec![0f32; seen.values.len()];
        for (h, (w, dw)) in weights.values.chunks_exact(t * t).zip(dw.chunks_exact_mut(t * t)).enumerate() {
            add_product(View::turned(w, t), View::rows(&dmixed[h * each..], width), t, t, each, &mut dvalues[h * each..], width);
            let values = View { data: &seen.values[h * each..], down: 1, across: width };
            add_product(View::rows(&dmixed[h * each..], width), values, t, each, t, dw, t);
        }
        add(dx, &self.into.back(s, &seen.x, &dvalues));
    }
}

/// x + out((weights of the first head · (v · tanh(gate))) · o), with gate, v and o from one matrix.
pub struct Gated {
    into: Linear,
    out: Linear,
}

pub struct GatedSeen {
    x: Vec<f32>,
    wide: Vec<f32>,
    /// v · tanh(gate)
    values: Vec<f32>,
    mixed: Vec<f32>,
    given: Vec<f32>,
}

impl Gated {
    pub fn read(s: &Store, name: &str) -> Result<Self, String> {
        Ok(Gated { into: Linear::read(s, &format!("{name}.in_proj"))?, out: Linear::read(s, &format!("{name}.out_proj"))? })
    }

    pub fn add(&self, s: &Store, x: &mut [f32], weights: &Weights) -> GatedSeen {
        let (t, c) = (weights.frames, self.out.inputs);
        let wide = self.into.apply(s, x);
        let mut values = vec![0f32; t * c];
        for (line, to) in wide.chunks_exact(3 * c).zip(values.chunks_exact_mut(c)) {
            for k in 0..c {
                to[k] = line[c + k] * tanh(line[k]);
            }
        }
        let mut mixed = vec![0f32; t * c];
        add_product(View::rows(&weights.values[..t * t], t), View::rows(&values, c), t, t, c, &mut mixed, c);
        let mut given = mixed.clone();
        for (line, to) in wide.chunks_exact(3 * c).zip(given.chunks_exact_mut(c)) {
            to.iter_mut().zip(&line[2 * c..]).for_each(|(y, o)| *y *= o);
        }
        let seen = GatedSeen { x: x.to_vec(), wide, values, mixed, given };
        add(x, &self.out.apply(s, &seen.given));
        seen
    }

    pub fn back(&self, s: &mut Store, seen: &GatedSeen, weights: &Weights, dw: &mut [f32], dx: &mut [f32]) {
        let (t, c) = (weights.frames, self.out.inputs);
        let dgiven = self.out.back(s, &seen.given, dx);
        let mut dwide = vec![0f32; seen.wide.len()];
        let mut dmixed = dgiven.clone();
        for (r, line) in seen.wide.chunks_exact(3 * c).enumerate() {
            for k in 0..c {
                dwide[r * 3 * c + 2 * c + k] = dgiven[r * c + k] * seen.mixed[r * c + k];
                dmixed[r * c + k] *= line[2 * c + k];
            }
        }
        let first = &weights.values[..t * t];
        let mut dvalues = vec![0f32; t * c];
        add_product(View::turned(first, t), View::rows(&dmixed, c), t, t, c, &mut dvalues, c);
        add_product(View::rows(&dmixed, c), View::turned(&seen.values, c), t, c, t, &mut dw[..t * t], t);
        for (r, line) in seen.wide.chunks_exact(3 * c).enumerate() {
            for k in 0..c {
                let (g, d) = (tanh(line[k]), dvalues[r * c + k]);
                dwide[r * 3 * c + c + k] = d * g;
                dwide[r * 3 * c + k] = d * line[c + k] * (1.0 - g * g);
            }
        }
        add(dx, &self.into.back(s, &seen.x, &dwide));
    }
}

#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    1.0 - 2.0 / (1.0 + chibi_core::fastmath::exp(2.0 * x))
}
