//! The normalised log-mel of audio.py's Frontend. The FFT and the mel sums run in float64 where PyTorch uses float32; both
//! stay close to the exact values. A frame's values depend on its samples alone, so a stream gives the same ones however
//! its samples are cut.
use std::f64::consts::PI;

use chibi_core::gguf::{Gguf, floats};

use crate::layout::key;

pub struct Frontend {
    pub hop: usize,
    window: Vec<f64>,
    /// exp(-2πik / n) for k < n / 2, n being the FFT's size.
    turns: Vec<[f64; 2]>,
    /// The order in which the FFT of n / 2 points reads its input.
    reversed: Vec<usize>,
    /// For each mel filter, the first frequency it covers and its weights from there, rounded to float32 as PyTorch's are.
    filters: Vec<(usize, Vec<f64>)>,
    log_floor: f64,
    mean: Vec<f32>,
    std: Vec<f32>,
}

/// numpy.linspace's values, whose last one is the stop itself.
fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    let step = (stop - start) / (count - 1) as f64;
    let mut out: Vec<f64> = (0..count).map(|i| start + i as f64 * step).collect();
    out[count - 1] = stop;
    out
}

impl Frontend {
    pub fn read(g: &Gguf) -> Result<Self, String> {
        let size = |name: &str| g.usize(&key(&format!("audio.{name}")));
        let real = |name: &str| g.f64(&key(&format!("audio.{name}")));
        let (rate, n, window, bands) = (size("sample_rate")?, size("n_fft")?, size("window")?, size("n_mels")?);
        if rate != 16000 || !n.is_power_of_two() || n < 4 || window == 0 || window > n {
            return Err(format!("audio at {rate} Hz in windows of {window} for an FFT of {n}; this runtime reads 16000 Hz in windows no longer than an FFT of a power of two"));
        }
        let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
        let mel_to_hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
        let freqs = linspace(0.0, rate as f64 / 2.0, n / 2 + 1);
        let points: Vec<f64> = linspace(hz_to_mel(real("f_min")?), hz_to_mel(real("f_max")?), bands + 2)
            .into_iter().map(mel_to_hz).collect();
        let filters = points.windows(3).map(|p| {
            let weights: Vec<f64> = freqs.iter()
                .map(|&f| f64::from(((f - p[0]) / (p[1] - p[0])).min((p[2] - f) / (p[2] - p[1])).max(0.0) as f32)).collect();
            let first = weights.iter().position(|&w| w > 0.0).unwrap_or(0);
            let last = weights.iter().rposition(|&w| w > 0.0).map_or(first, |l| l + 1);
            (first, weights[first..last].to_vec())
        }).collect();
        let half = n as u32 / 2;
        Ok(Frontend {
            hop: size("hop")?,
            // Periodic, as torch.hann_window.
            window: (0..window).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / window as f64).cos()).collect(),
            turns: (0..n / 2).map(|k| (-2.0 * PI * k as f64 / n as f64).sin_cos()).map(|(s, c)| [c, s]).collect(),
            reversed: (0..half).map(|i| (i.reverse_bits() >> (32 - half.trailing_zeros())) as usize).collect(),
            filters,
            log_floor: real("log_floor")?,
            mean: floats(g, "frontend.mean", &[bands])?.to_vec(),
            std: floats(g, "frontend.std", &[bands])?.to_vec(),
        })
    }

    pub fn bands(&self) -> usize {
        self.mean.len()
    }

    /// The frames whose windows `samples` fill.
    pub fn frames_of(&self, samples: usize) -> usize {
        if samples < self.window.len() { 0 } else { (samples - self.window.len()) / self.hop + 1 }
    }

    /// Samples in -1..1 -> [frames_of(samples), bands].
    pub fn features(&self, samples: &[f32]) -> Vec<f32> {
        let bands = self.bands();
        let mut out = vec![0f32; self.frames_of(samples.len()) * bands];
        let mut z = vec![[0f64; 2]; self.reversed.len()];
        let mut power = vec![0f64; z.len() + 1];
        for (t, line) in out.chunks_exact_mut(bands).enumerate() {
            self.power(&samples[t * self.hop..][..self.window.len()], &mut z, &mut power);
            for (m, (first, weights)) in self.filters.iter().enumerate() {
                let sum: f64 = weights.iter().zip(&power[*first..]).map(|(w, p)| w * p).sum();
                line[m] = ((sum + self.log_floor).ln() as f32 - self.mean[m]) / self.std[m];
            }
        }
        out
    }

    /// The frame of digital silence.
    pub fn silence(&self) -> Vec<f32> {
        self.features(&vec![0.0; self.window.len()])
    }

    /// The power of each frequency of a window of samples. The n real values go through an FFT of n / 2 complex ones, the
    /// even ones as their real parts and the odd ones as their imaginary parts.
    fn power(&self, samples: &[f32], z: &mut [[f64; 2]], power: &mut [f64]) {
        z.fill([0.0; 2]);
        for (i, (v, w)) in samples.iter().zip(&self.window).enumerate() {
            z[self.reversed[i / 2]][i % 2] = f64::from(*v) * w;
        }
        let mut half = 1;
        while half < z.len() {
            let step = self.turns.len() / half;
            for part in z.chunks_exact_mut(2 * half) {
                let (a, b) = part.split_at_mut(half);
                for ((a, b), [c, s]) in a.iter_mut().zip(b).zip(self.turns.iter().step_by(step)) {
                    let (x, y) = (b[0] * c - b[1] * s, b[0] * s + b[1] * c);
                    *b = [a[0] - x, a[1] - y];
                    *a = [a[0] + x, a[1] + y];
                }
            }
            half *= 2;
        }
        let m = z.len();
        for (k, power) in power.iter_mut().enumerate() {
            let (a, b) = (z[k % m], z[(m - k) % m]);
            let (even, odd) = ([(a[0] + b[0]) / 2.0, (a[1] - b[1]) / 2.0], [(a[1] + b[1]) / 2.0, (b[0] - a[0]) / 2.0]);
            let [c, s] = if k < m { self.turns[k] } else { [-1.0, 0.0] };
            let (re, im) = (even[0] + odd[0] * c - odd[1] * s, even[1] + odd[0] * s + odd[1] * c);
            *power = re * re + im * im;
        }
    }
}
