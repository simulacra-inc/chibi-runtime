//! Greedy and modified beam search over the encoder's output, as search.py computes them, resumable: `advance` takes the
//! next frames, and `tokens` is the best hypothesis so far. Both write at most one token a frame.
use chibi_core::ops;

use crate::transducer::{BLANK, Transducer};
use crate::words::Dictionary;

pub enum Search {
    Greedy(Greedy),
    Beam(Beam),
}

impl Search {
    /// Width 1 without a dictionary is greedy search. `penalty` is taken from the blank's logit.
    pub fn new(beam: usize, penalty: f32, dictionary: Option<Dictionary>) -> Self {
        if beam == 1 && dictionary.is_none() {
            return Search::Greedy(Greedy { penalty, tokens: Vec::new(), predicted: Vec::new() });
        }
        let first = Hypothesis { tokens: Vec::new(), score: 0.0, word: 0 };
        Search::Beam(Beam { beam, penalty, dictionary, hypotheses: vec![first], predicted: Vec::new() })
    }

    /// Reads the encoder's output [frames, dim].
    pub fn advance(&mut self, t: &Transducer, frames: &[f32]) {
        for frame in t.project_frames(frames).chunks_exact(t.width()) {
            match self {
                Search::Greedy(s) => s.step(t, frame),
                Search::Beam(s) => s.step(t, frame),
            }
        }
    }

    pub fn tokens(&self, t: &Transducer) -> &[u32] {
        match self {
            Search::Greedy(s) => &s.tokens,
            Search::Beam(s) => s.best(t),
        }
    }
}

pub struct Greedy {
    penalty: f32,
    tokens: Vec<u32>,
    /// The joiner's part of the predictor's output for `tokens`; empty until the first frame.
    predicted: Vec<f32>,
}

impl Greedy {
    fn step(&mut self, t: &Transducer, frame: &[f32]) {
        if self.predicted.is_empty() {
            self.predicted = t.project_predicted(&t.predict(&t.history(&self.tokens)));
        }
        let mut logits = t.join(frame, &self.predicted);
        logits[BLANK as usize] -= self.penalty;
        let token = ops::argmax(&logits) as u32;
        if token != BLANK {
            self.tokens.push(token);
            self.predicted.clear();
        }
    }
}

struct Hypothesis {
    tokens: Vec<u32>,
    /// The log-probability of all its paths in the beam, dictionary bonuses included.
    score: f64,
    /// The dictionary's state.
    word: usize,
}

/// Keeps the `beam` best hypotheses. Paths with the same tokens are one hypothesis, their probabilities added.
pub struct Beam {
    beam: usize,
    penalty: f32,
    dictionary: Option<Dictionary>,
    hypotheses: Vec<Hypothesis>,
    /// The joiner's part of the predictor's output for each history the hypotheses end in.
    predicted: Vec<(Vec<Option<u32>>, Vec<f32>)>,
}

impl Beam {
    fn step(&mut self, t: &Transducer, frame: &[f32]) {
        // The predictor sees only the last tokens, so hypotheses that end alike share a row of logits.
        let mut histories: Vec<Vec<Option<u32>>> = Vec::new();
        let rows: Vec<usize> = self.hypotheses.iter().map(|h| {
            let history = t.history(&h.tokens);
            histories.iter().position(|x| *x == history).unwrap_or_else(|| {
                histories.push(history);
                histories.len() - 1
            })
        }).collect();
        self.predicted = histories.into_iter().map(|history| {
            let known = self.predicted.iter_mut().find(|(x, _)| *x == history).map(|(_, p)| std::mem::take(p));
            let predicted = known.unwrap_or_else(|| t.project_predicted(&t.predict(&history)));
            (history, predicted)
        }).collect();
        let predicted: Vec<f32> = self.predicted.iter().flat_map(|(_, p)| p).copied().collect();
        let mut logits = t.join(frame, &predicted);
        for row in logits.chunks_exact_mut(t.vocab) {
            row[BLANK as usize] -= self.penalty;
            ops::log_softmax(row);
        }
        let mut best = Best::new(self.beam);
        for (source, (h, row)) in self.hypotheses.iter().zip(rows).enumerate() {
            let row = &logits[row * t.vocab..][..t.vocab];
            let score = h.score as f32;
            let Some(dictionary) = &mut self.dictionary else {
                best.offer(source, row, |v| v + score);
                continue;
            };
            let bonuses = dictionary.bonuses(h.word);
            let mut scores: Vec<f32> = row.iter().map(|v| v + score + bonuses.others).collect();
            for &(token, bonus) in &bonuses.tokens {
                scores[token as usize] = row[token as usize] + score + bonus;
            }
            scores[BLANK as usize] = row[BLANK as usize] + score;
            best.offer(source, &scores, |v| v);
        }
        let mut merged: Vec<Hypothesis> = Vec::with_capacity(self.beam);
        for (score, source, token) in best.kept {
            let (h, score) = (&self.hypotheses[source], f64::from(score));
            let mut tokens = h.tokens.clone();
            if token != BLANK {
                tokens.push(token);
            }
            match merged.iter_mut().find(|m| m.tokens == tokens) {
                Some(same) => same.score = same.score.max(score) + (-(same.score - score).abs()).exp().ln_1p(),
                None => {
                    let word = self.dictionary.as_ref().map_or(0, |d| d.step(h.word, token));
                    merged.push(Hypothesis { tokens, score, word });
                }
            }
        }
        self.hypotheses = merged;
    }

    /// The best hypothesis by its score over its length, the predictor's first context counted, without the bonus of a
    /// word it has not finished.
    fn best(&self, t: &Transducer) -> &[u32] {
        let mean = |h: &Hypothesis| {
            let unfinished = self.dictionary.as_ref().map_or(0.0, |d| d.unfinished(h.word));
            (h.score + unfinished) / (h.tokens.len() + t.context()) as f64
        };
        let mut best = &self.hypotheses[0];
        for h in &self.hypotheses[1..] {
            if mean(h) > mean(best) {
                best = h;
            }
        }
        &best.tokens
    }
}

/// The highest scores offered, best first, each with its source and token; of equal ones the first offered.
struct Best {
    most: usize,
    kept: Vec<(f32, usize, u32)>,
}

impl Best {
    fn new(most: usize) -> Self {
        Best { most, kept: Vec::with_capacity(most + 1) }
    }

    #[inline(always)]
    fn offer(&mut self, source: usize, values: &[f32], score: impl Fn(f32) -> f32) {
        let mut least = self.least();
        for (token, v) in values.iter().enumerate() {
            let score = score(*v);
            if score > least {
                let at = self.kept.partition_point(|k| k.0 >= score);
                self.kept.insert(at, (score, source, token as u32));
                self.kept.truncate(self.most);
                least = self.least();
            }
        }
    }

    fn least(&self) -> f32 {
        if self.kept.len() < self.most { f32::NEG_INFINITY } else { self.kept[self.most - 1].0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_keeps_what_a_sort_of_all_scores_puts_first() {
        // Few distinct values, so that many are equal.
        let values: Vec<f32> = (0..300u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 27) as f32 - 40.0).collect();
        for most in [1, 4, 8, 400] {
            let mut best = Best::new(most);
            values.chunks(100).enumerate().for_each(|(source, row)| best.offer(source, row, |v| v));
            let mut all: Vec<_> = values.iter().enumerate().map(|(i, v)| (*v, i / 100, (i % 100) as u32)).collect();
            all.sort_by(|a, b| b.0.total_cmp(&a.0));
            all.truncate(most);
            assert_eq!(best.kept, all);
        }
    }
}
