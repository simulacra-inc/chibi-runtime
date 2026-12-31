//! The user dictionary, as words.py computes it: beam search adds `score` to a hypothesis for every token by which it
//! follows a registered word, and takes it back when the hypothesis leaves the word unfinished. The states are those of an
//! Aho-Corasick automaton, icefall's ContextGraph.
use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::transducer::BLANK;

/// The ids of `word`'s characters, each as the vocabulary writes it or else in the form `nfkc` gives it: the vocabulary
/// writes Latin letters and digits half-width but keeps full-width ！ and ？.
pub fn token_ids(word: &str, tokens: &[String], nfkc: &dyn Fn(&str) -> String) -> Result<Vec<u32>, String> {
    let find = |c: &str| tokens.iter().position(|t| t == c).map(|i| i as u32);
    let mut ids = Vec::new();
    for c in word.chars().map(String::from) {
        if let Some(id) = find(&c) {
            ids.push(id);
            continue;
        }
        for d in nfkc(&c).chars().map(String::from) {
            ids.push(find(&d).ok_or_else(|| format!("the word {word} has {d}, which the vocabulary cannot write"))?);
        }
    }
    if ids.is_empty() { Err("an empty word cannot be registered".into()) } else { Ok(ids) }
}

struct State {
    next: BTreeMap<u32, usize>,
    /// The state of the longest proper suffix that is one.
    fail: usize,
    /// The bonus a hypothesis has only while it is here.
    held: f64,
    /// What it gets for good on reaching this state: the bonuses of all words that end here.
    finished: f64,
}

/// What the next token adds to a hypothesis: `others` for all tokens but these and the blank, which adds nothing.
pub struct Bonuses {
    pub others: f32,
    pub tokens: Vec<(u32, f32)>,
}

pub struct Dictionary {
    /// The first is the root.
    states: Vec<State>,
    bonuses: HashMap<usize, Bonuses>,
}

impl Dictionary {
    pub fn new(words: &[Vec<u32>], score: f64) -> Self {
        let state = |held: f64| State { next: BTreeMap::new(), fail: 0, held, finished: 0.0 };
        let mut states = vec![state(0.0)];
        for word in words {
            let mut at = 0;
            for token in word {
                at = match states[at].next.get(token) {
                    Some(&next) => next,
                    None => {
                        let next = states.len();
                        states.push(state(states[at].held + score));
                        states[at].next.insert(*token, next);
                        next
                    }
                };
            }
            states[at].finished = states[at].held;
        }
        let mut d = Dictionary { states, bonuses: HashMap::new() };
        // Breadth first, so that a state's suffixes, all shorter, are done before it.
        let mut queue = VecDeque::from([0]);
        while let Some(at) = queue.pop_front() {
            for (token, after) in d.states[at].next.clone() {
                if at != 0 {
                    d.states[after].fail = d.step(d.states[at].fail, token);
                }
                d.states[after].finished += d.states[d.states[after].fail].finished;
                queue.push_back(after);
            }
        }
        d
    }

    /// The state after `token`; the blank keeps it.
    pub fn step(&self, mut state: usize, token: u32) -> usize {
        if token == BLANK {
            return state;
        }
        loop {
            match self.states[state].next.get(&token) {
                Some(&next) => return next,
                None if state == 0 => return 0,
                None => state = self.states[state].fail,
            }
        }
    }

    pub fn bonuses(&mut self, state: usize) -> &Bonuses {
        if !self.bonuses.contains_key(&state) {
            let held = self.states[state].held;
            let mut tokens = BTreeMap::new();
            let mut suffix = state;
            loop {
                for &token in self.states[suffix].next.keys() {
                    let after = &self.states[self.step(state, token)];
                    tokens.insert(token, (after.held - held + after.finished) as f32);
                }
                if suffix == 0 {
                    break;
                }
                suffix = self.states[suffix].fail;
            }
            self.bonuses.insert(state, Bonuses { others: -held as f32, tokens: tokens.into_iter().collect() });
        }
        &self.bonuses[&state]
    }

    /// What a hypothesis that ends in `state` gets: the bonus of the word it has not finished, taken back.
    pub fn unfinished(&self, state: usize) -> f64 {
        -self.states[state].held
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKENS: [&str; 8] = ["<blank>", "<unk>", " ", "x", "y", "z", "A", "！"];

    fn ids(word: &str) -> Result<Vec<u32>, String> {
        let nfkc = |c: &str| match c { "Ａ" => "A".to_owned(), "㍱" => "hPa".to_owned(), _ => c.to_owned() };
        token_ids(word, &TOKENS.map(str::to_owned), &nfkc)
    }

    fn bonus(d: &mut Dictionary, state: usize, token: u32) -> f64 {
        let b = d.bonuses(state);
        f64::from(b.tokens.iter().find(|(t, _)| *t == token).map_or(b.others, |(_, v)| *v))
    }

    #[test]
    fn a_hypothesis_ends_with_the_bonus_of_every_word_in_it_and_nothing_for_unfinished_ones() {
        let (words, score) = (["xy", "xyz", "yz", "zx", "y", "xxy"], 1.5);
        // xy is registered twice and counts once.
        let given: Vec<Vec<u32>> = words.iter().chain(&["xy"]).map(|w| ids(w).unwrap()).collect();
        let mut d = Dictionary::new(&given, score);
        for length in 0..7u32 {
            for n in 0..3usize.pow(length) {
                let text: String = (0..length).map(|i| ['x', 'y', 'z'][n / 3usize.pow(i) % 3]).collect();
                let (mut state, mut total) = (0, 0.0);
                for c in text.chars() {
                    let token = ids(&c.to_string()).unwrap()[0];
                    total += bonus(&mut d, state, token);
                    state = d.step(state, token);
                }
                let found: f64 = words.iter()
                    .map(|w| score * w.len() as f64 * (0..text.len()).filter(|&i| text[i..].starts_with(w)).count() as f64).sum();
                assert!((total + d.unfinished(state) - found).abs() < 1e-6, "{text}");
            }
        }
    }

    #[test]
    fn the_blank_does_not_leave_a_word() {
        let d = Dictionary::new(&[ids("xyz").unwrap()], 1.0);
        let state = d.step(d.step(0, 3), 4);
        assert!(state != 0 && d.step(state, BLANK) == state);
    }

    #[test]
    fn words_take_the_vocabularys_forms_or_are_refused() {
        assert_eq!(ids("Ａ！ x"), Ok(vec![6, 7, 2, 3]));
        assert!(ids("xq").is_err() && ids("㍱").is_err() && ids("").is_err());
    }
}
