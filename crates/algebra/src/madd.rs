//! Multiply-add that is fast on every target.
//!
//! `x.madd(a, b)` is `x * a + b`. Native targets have a fused multiply-add
//! instruction, so it is `mul_add` there and results are unchanged. wasm32 has
//! no FMA instruction: `mul_add` lowers to a call to compiler-builtins'
//! software `fma`, which costs dozens of integer operations per lane. On wasm
//! it is an unfused multiply then add, which differs from the fused result by
//! at most a rounding of the product.
//!
//! Code whose correctness needs the exact fused product (error-free
//! transformations such as double-double `two_prod`) must keep `mul_add`.

use std::simd::{Simd, StdFloat};

pub trait Madd {
    /// `self * a + b`: fused where the target has FMA, unfused on wasm32.
    fn madd(self, a: Self, b: Self) -> Self;
}

macro_rules! scalar_madd {
    ($($float:ty),*) => {$(
        impl Madd for $float {
            #[inline(always)]
            fn madd(self, a: Self, b: Self) -> Self {
                #[cfg(target_arch = "wasm32")]
                {
                    self * a + b
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    self.mul_add(a, b)
                }
            }
        }
    )*};
}

scalar_madd!(f32, f64);

macro_rules! vector_madd {
    ($($float:ty),*) => {$(
        impl<const N: usize> Madd for Simd<$float, N> {
            #[inline(always)]
            fn madd(self, a: Self, b: Self) -> Self {
                #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
                {
                    relaxed_madd(self, a, b)
                }
                #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
                {
                    self * a + b
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    StdFloat::mul_add(self, a, b)
                }
            }
        }
    )*};
}

vector_madd!(f32, f64);

/// Lane-wise relaxed multiply-add: fused where the engine's hardware has FMA.
/// Results may differ between browsers by a rounding of the product.
#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
#[inline(always)]
fn relaxed_madd<T: RelaxedLanes, const N: usize>(x: Simd<T, N>, a: Simd<T, N>, b: Simd<T, N>) -> Simd<T, N>
where
    T: std::simd::SimdElement,
{
    let mut out = b;
    let lanes = 16 / std::mem::size_of::<T>();
    let mut start = 0;
    while start + lanes <= N {
        T::relaxed_madd_lanes(&x.as_array()[start..], &a.as_array()[start..], &mut out.as_mut_array()[start..]);
        start += lanes;
    }
    for lane in start..N {
        out[lane] = x[lane] * a[lane] + b[lane];
    }
    out
}

#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
trait RelaxedLanes: Sized + Copy + std::ops::Mul<Output = Self> + std::ops::Add<Output = Self> {
    fn relaxed_madd_lanes(x: &[Self], a: &[Self], out: &mut [Self]);
}

#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
impl RelaxedLanes for f64 {
    #[inline(always)]
    fn relaxed_madd_lanes(x: &[f64], a: &[f64], out: &mut [f64]) {
        use core::arch::wasm32::{f64x2, f64x2_extract_lane, f64x2_relaxed_madd};
        let r = f64x2_relaxed_madd(f64x2(x[0], x[1]), f64x2(a[0], a[1]), f64x2(out[0], out[1]));
        out[0] = f64x2_extract_lane::<0>(r);
        out[1] = f64x2_extract_lane::<1>(r);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
impl RelaxedLanes for f32 {
    #[inline(always)]
    fn relaxed_madd_lanes(x: &[f32], a: &[f32], out: &mut [f32]) {
        use core::arch::wasm32::{f32x4, f32x4_extract_lane, f32x4_relaxed_madd};
        let r = f32x4_relaxed_madd(
            f32x4(x[0], x[1], x[2], x[3]),
            f32x4(a[0], a[1], a[2], a[3]),
            f32x4(out[0], out[1], out[2], out[3]),
        );
        out[0] = f32x4_extract_lane::<0>(r);
        out[1] = f32x4_extract_lane::<1>(r);
        out[2] = f32x4_extract_lane::<2>(r);
        out[3] = f32x4_extract_lane::<3>(r);
    }
}

#[cfg(test)]
mod tests {
    use super::Madd;
    use std::simd::{Simd, StdFloat};

    #[test]
    fn native_madd_is_fused() {
        let (x, a, b) = (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0);
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(x.madd(a, b), x.mul_add(a, b));
        let v = Simd::<f64, 4>::splat(x);
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(
            v.madd(Simd::splat(a), Simd::splat(b)),
            StdFloat::mul_add(v, Simd::splat(a), Simd::splat(b))
        );
    }
}
