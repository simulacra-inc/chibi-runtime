//! What makes each pass over an utterance a little different: a change of speed, and bands of the log-mel left out.
use crate::store::Chance;

/// The samples read `speed` times as fast, between samples by a cubic through the four around.
pub fn faster(x: &[f32], speed: f32) -> Vec<f32> {
    if speed == 1.0 || x.len() < 4 {
        return x.to_vec();
    }
    (0..(x.len() as f64 / f64::from(speed)) as usize).map(|i| {
        let at = i as f64 * f64::from(speed);
        let (k, f) = (at as usize, (at - at.floor()) as f32);
        let p = |d: isize| x[(k as isize + d).clamp(0, x.len() as isize - 1) as usize];
        let (a, b, c, d) = (p(-1), p(0), p(1), p(2));
        b + 0.5 * f * (c - a + f * (2.0 * a - 5.0 * b + 4.0 * c - d + f * (3.0 * (b - c) + d - a)))
    }).collect()
}

/// Sets two stretches of up to 12 bands and one of up to 12 frames to zero, which is each band's mean.
pub fn mask(feats: &mut [f32], bands: usize, chance: &mut Chance) {
    let frames = feats.len() / bands;
    for _ in 0..2 {
        let width = chance.below(13);
        let from = chance.below(bands - width + 1);
        feats.chunks_exact_mut(bands).for_each(|row| row[from..from + width].fill(0.0));
    }
    let width = chance.below(13.min(frames / 5 + 1));
    let from = chance.below(frames - width + 1);
    feats[from * bands..(from + width) * bands].fill(0.0);
}
