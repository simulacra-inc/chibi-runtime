//! Four float32 values: a v128 in wasm, and an array elsewhere, so that a kernel is written once and checked natively.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::*;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Lanes(pub v128);

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::missing_safety_doc)]
impl Lanes {
    #[inline(always)]
    pub fn splat(v: f32) -> Self {
        Lanes(f32x4_splat(v))
    }
    #[inline(always)]
    pub unsafe fn load(at: *const f32) -> Self {
        Lanes(unsafe { v128_load(at.cast()) })
    }
    #[inline(always)]
    pub unsafe fn spread(at: *const f32) -> Self {
        Lanes(unsafe { v128_load32_splat(at.cast()) })
    }
    #[inline(always)]
    pub unsafe fn store(self, at: *mut f32) {
        unsafe { v128_store(at.cast(), self.0) }
    }
    #[inline(always)]
    pub fn plus(self, b: Self) -> Self {
        Lanes(f32x4_add(self.0, b.0))
    }
    #[inline(always)]
    pub fn minus(self, b: Self) -> Self {
        Lanes(f32x4_sub(self.0, b.0))
    }
    #[inline(always)]
    pub fn times(self, b: Self) -> Self {
        Lanes(f32x4_mul(self.0, b.0))
    }
    #[inline(always)]
    pub fn over(self, b: Self) -> Self {
        Lanes(f32x4_div(self.0, b.0))
    }
    /// self · b + c, rounded once where the build has the instruction.
    #[inline(always)]
    pub fn times_plus(self, b: Self, c: Self) -> Self {
        #[cfg(target_feature = "relaxed-simd")]
        return Lanes(f32x4_relaxed_madd(self.0, b.0, c.0));
        #[cfg(not(target_feature = "relaxed-simd"))]
        Lanes(f32x4_add(f32x4_mul(self.0, b.0), c.0))
    }
    #[inline(always)]
    pub fn least(self, b: Self) -> Self {
        Lanes(f32x4_pmin(self.0, b.0))
    }
    #[inline(always)]
    pub fn most(self, b: Self) -> Self {
        Lanes(f32x4_pmax(self.0, b.0))
    }
    #[inline(always)]
    pub fn magnitude(self) -> Self {
        Lanes(f32x4_abs(self.0))
    }
    /// The lowest bits of the mantissa as the exponent.
    #[inline(always)]
    fn to_exponent(self) -> Self {
        Lanes(i32x4_shl(self.0, 23))
    }
    #[inline(always)]
    pub fn array(self) -> [f32; 4] {
        let mut out = [0f32; 4];
        unsafe { self.store(out.as_mut_ptr()) };
        out
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Lanes(pub [f32; 4]);

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[allow(clippy::missing_safety_doc)]
impl Lanes {
    #[inline(always)]
    fn of(f: impl Fn(usize) -> f32) -> Self {
        Lanes([f(0), f(1), f(2), f(3)])
    }
    #[inline(always)]
    pub fn splat(v: f32) -> Self {
        Lanes([v; 4])
    }
    #[inline(always)]
    pub unsafe fn load(at: *const f32) -> Self {
        Lanes(unsafe { at.cast::<[f32; 4]>().read_unaligned() })
    }
    #[inline(always)]
    pub unsafe fn spread(at: *const f32) -> Self {
        Lanes([unsafe { *at }; 4])
    }
    #[inline(always)]
    pub unsafe fn store(self, at: *mut f32) {
        unsafe { at.cast::<[f32; 4]>().write_unaligned(self.0) }
    }
    #[inline(always)]
    pub fn plus(self, b: Self) -> Self {
        Self::of(|i| self.0[i] + b.0[i])
    }
    #[inline(always)]
    pub fn minus(self, b: Self) -> Self {
        Self::of(|i| self.0[i] - b.0[i])
    }
    #[inline(always)]
    pub fn times(self, b: Self) -> Self {
        Self::of(|i| self.0[i] * b.0[i])
    }
    #[inline(always)]
    pub fn over(self, b: Self) -> Self {
        Self::of(|i| self.0[i] / b.0[i])
    }
    #[inline(always)]
    pub fn times_plus(self, b: Self, c: Self) -> Self {
        Self::of(|i| self.0[i] * b.0[i] + c.0[i])
    }
    #[inline(always)]
    pub fn least(self, b: Self) -> Self {
        Self::of(|i| if b.0[i] < self.0[i] { b.0[i] } else { self.0[i] })
    }
    #[inline(always)]
    pub fn most(self, b: Self) -> Self {
        Self::of(|i| if self.0[i] < b.0[i] { b.0[i] } else { self.0[i] })
    }
    #[inline(always)]
    pub fn magnitude(self) -> Self {
        Self::of(|i| self.0[i].abs())
    }
    #[inline(always)]
    fn to_exponent(self) -> Self {
        Self::of(|i| f32::from_bits(self.0[i].to_bits() << 23))
    }
    #[inline(always)]
    pub fn array(self) -> [f32; 4] {
        self.0
    }
}

impl Lanes {
    /// exp of each value, for values up to 88; those under -87 give exp(-87), about 1e-38.
    #[inline(always)]
    pub fn exp(self) -> Self {
        // Adding 1.5 · 2^23 rounds to a whole number and leaves it, with the exponent's 127, in the lowest bits.
        let shift = Self::splat(12_582_912.0 + 127.0);
        let x = self.most(Self::splat(-87.0));
        let n = x.times_plus(Self::splat(std::f32::consts::LOG2_E), shift);
        let whole = n.minus(shift);
        let r = whole.times_plus(Self::splat(-1.428_606_8e-6), whole.times_plus(Self::splat(-0.693_145_75), x));
        let mut p = Self::splat(0.001_391_7);
        for c in [0.008_333_45, 0.041_666_42, 0.166_666_67, 0.5, 1.0, 1.0] {
            p = p.times_plus(r, Self::splat(c));
        }
        p.times(n.to_exponent())
    }

    #[inline(always)]
    pub fn sum(self) -> f32 {
        let [a, b, c, d] = self.array();
        (a + b) + (c + d)
    }
}
