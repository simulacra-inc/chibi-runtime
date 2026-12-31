//! Zipformer's activations over whole arrays.
use chibi_core::lanes::Lanes;

/// log(1 + z) / z for z in 0..=1 within 3.3e-8, a minimax polynomial.
const LOG1P: [f32; 8] = [0.999_996_4, -0.499_874_06, 0.331_798_26, -0.240_730_76, 0.167_647_87, -0.095_322_505, 0.036_084_53,
                         -0.006_452_615];

/// log(1 + exp(x - shift)) - slope · x - offset
#[derive(Clone, Copy)]
pub struct Swoosh {
    pub shift: f32,
    pub slope: f32,
    pub offset: f32,
}

impl Swoosh {
    pub fn apply(&self, x: &mut [f32]) {
        let (shift, slope, offset) = (Lanes::splat(self.shift), Lanes::splat(-self.slope), Lanes::splat(self.offset));
        each(x, |x| {
            let y = x.minus(shift);
            let e = Lanes::splat(0.0).minus(y.magnitude()).exp();
            let mut p = Lanes::splat(LOG1P[7]);
            for c in LOG1P[..7].iter().rev() {
                p = p.times_plus(e, Lanes::splat(*c));
            }
            let soft = p.times_plus(e, y.most(Lanes::splat(0.0)));
            x.times_plus(slope, soft).minus(offset)
        });
    }
}

#[inline(always)]
fn each(x: &mut [f32], f: impl Fn(Lanes) -> Lanes) {
    let (whole, rest) = x.as_chunks_mut::<4>();
    for v in whole {
        unsafe { f(Lanes::load(v.as_ptr())).store(v.as_mut_ptr()) };
    }
    if !rest.is_empty() {
        let mut last = [0f32; 4];
        last[..rest.len()].copy_from_slice(rest);
        rest.copy_from_slice(&unsafe { f(Lanes::load(last.as_ptr())) }.array()[..rest.len()]);
    }
}

#[inline(always)]
fn gated(x: &[f32], gate: &[f32], y: &mut [f32], f: impl Fn(Lanes, Lanes) -> Lanes) {
    assert!(x.len() == y.len() && gate.len() == y.len() && y.len().is_multiple_of(4));
    for i in (0..y.len()).step_by(4) {
        unsafe { f(Lanes::load(x.as_ptr().add(i)), Lanes::load(gate.as_ptr().add(i))).store(y.as_mut_ptr().add(i)) };
    }
}

/// y = x · sigmoid(gate), a multiple of 4 values.
pub fn sigmoid_gate(x: &[f32], gate: &[f32], y: &mut [f32]) {
    let one = Lanes::splat(1.0);
    gated(x, gate, y, |x, g| x.over(one.plus(Lanes::splat(0.0).minus(g).least(Lanes::splat(87.0)).exp())));
}

/// y = x · tanh(gate), a multiple of 4 values.
pub fn tanh_gate(x: &[f32], gate: &[f32], y: &mut [f32]) {
    gated(x, gate, y, |x, g| x.times(tanh4(g)));
}

/// The absolute error is about 1e-7, so that a value near 0 keeps fewer digits.
#[inline(always)]
fn tanh4(g: Lanes) -> Lanes {
    let (one, two) = (Lanes::splat(1.0), Lanes::splat(2.0));
    one.minus(two.over(one.plus(g.times(two).least(Lanes::splat(87.0)).exp())))
}

pub fn tanh(x: &mut [f32]) {
    each(x, tanh4);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activations_stay_close_to_the_exact_values() {
        let x: Vec<f32> = (-40_000..40_001).map(|i| i as f32 * 0.0025).collect();
        let check = |name: &str, f: &dyn Fn(&mut [f32]), exact: fn(f64) -> f64| {
            let mut y = x.clone();
            f(&mut y);
            for (x, y) in x.iter().zip(&y) {
                let want = exact(f64::from(*x));
                assert!((f64::from(*y) - want).abs() < 4e-7 + 2e-7 * want.abs(), "{name}({x}) = {y}, not {want}");
            }
        };
        let swoosh = Swoosh { shift: 4.0, slope: 0.08, offset: 0.035 };
        check("swoosh", &|x| swoosh.apply(x), |x| (x - 4.0).exp().ln_1p() - 0.08 * x - 0.035);
        check("tanh", &|x| tanh(x), f64::tanh);
        check("sigmoid", &|g| {
            let gate = [&g[..], &[0.0; 3]].concat();
            let mut y = vec![0.0; gate.len()];
            sigmoid_gate(&vec![1.0; gate.len()], &gate, &mut y);
            g.copy_from_slice(&y[..g.len()]);
        }, |x| 1.0 / (1.0 + (-x).exp()));
    }
}
