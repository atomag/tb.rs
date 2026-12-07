#[allow(unused_imports)]
use crate::Madd;
#[cfg_attr(not(all(target_arch = "wasm32", target_feature = "relaxed-simd")), allow(dead_code))]
pub(crate) mod packed_gemm;

use crate::{Error, Real, Result};
#[cfg(any(feature = "system-openblas", all(target_os = "macos", not(feature = "portable-math"))))]
use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayView2, ArrayViewMut2};
use num_complex::Complex64;
#[cfg(any(
    test,
    not(target_os = "macos"),
    feature = "portable-math",
    feature = "system-openblas"
))]
use std::simd::cmp::SimdPartialOrd;
use std::simd::num::SimdFloat;
#[cfg(any(
    test,
    not(target_os = "macos"),
    feature = "portable-math",
    feature = "system-openblas"
))]
use std::simd::num::SimdInt;
use std::simd::Simd;

type F64x4 = Simd<Real, 4>;
#[cfg(any(
    test,
    not(target_os = "macos"),
    feature = "portable-math",
    feature = "system-openblas"
))]
type F32x8 = Simd<f32, 8>;

const LANES: usize = 4;
const ZERO: Real = 0.0;
const ONE: Real = 1.0;

// Exactly one dense backend is selected at compile time, in this order:
// `system-openblas` explicitly requests host OpenBLAS; otherwise macOS uses
// Accelerate; every other target uses faer. `portable-math` replaces the
// macOS default with faer for local parity testing and is mutually exclusive
// with `system-openblas`. Selected OpenBLAS/faer builds never fall back to a
// different GEMM implementation at runtime.
#[cfg(feature = "system-openblas")]
pub(crate) const ACTIVE_DENSE_BACKEND: &str = "openblas";
#[cfg(all(
    target_os = "macos",
    not(feature = "portable-math"),
    not(feature = "system-openblas")
))]
pub(crate) const ACTIVE_DENSE_BACKEND: &str = "accelerate";
#[cfg(all(
    not(feature = "system-openblas"),
    any(not(target_os = "macos"), feature = "portable-math")
))]
pub(crate) const ACTIVE_DENSE_BACKEND: &str = "faer";

// Whether a caller holding a tall row-major GEMM should hand the whole batch to
// one backend call instead of splitting the rows across its own rayon tasks.
//
// faer parallelizes internally on the global rayon pool (`faer_par` grants
// `TB_THREADS` workers to large products). A caller that row-splits and then calls
// SGEMM from inside rayon workers nests rayon inside rayon: each inner GEMM
// finds no spare workers and runs effectively single-threaded. The SKALA model
// measurement behind this constant (plan D8, mango/EPYC 2026-08-20) put
// `fwd_nl_concat_gemm` at 1.92 s against a ~150 ms Zen2 f32 roofline for that
// shape - roughly 13x below peak, about 7% of one core's f32 peak per worker,
// which is exactly the nested-starvation signature. Handing faer the whole
// batch from outside the pool lets its own parallel blocking engage.
//
// Accelerate and OpenBLAS are the opposite case: an isolated A/B measured the
// whole-batch call 13-19% SLOWER than the caller's row-split on macOS
// Accelerate, so those backends keep the split. OpenBLAS additionally
// serializes on a process-global call lock here (D8), so a single large call
// buys it nothing either.
//
// This is a scheduling policy only. It is bitwise-neutral on faer: `faer_sgemm`
// pads sub-16-row calls to one fixed microkernel size, and
// `faer_sgemm_is_invariant_to_streaming_row_partitions` /
// `faer_sgemm_small_rows_are_invariant_to_streaming_partitions` assert that a
// whole-batch product equals the row-partitioned product bit for bit.
#[cfg(feature = "system-openblas")]
pub(crate) const DENSE_BACKEND_PREFERS_WHOLE_BATCH_SGEMM: bool = false;
#[cfg(all(
    target_os = "macos",
    not(feature = "portable-math"),
    not(feature = "system-openblas")
))]
pub(crate) const DENSE_BACKEND_PREFERS_WHOLE_BATCH_SGEMM: bool = false;
#[cfg(all(
    not(feature = "system-openblas"),
    any(not(target_os = "macos"), feature = "portable-math")
))]
pub(crate) const DENSE_BACKEND_PREFERS_WHOLE_BATCH_SGEMM: bool = true;

// Whether a caller holding a complex GEMM should decompose it into real DGEMM
// calls on split (re/im) planes rather than issuing one ZGEMM.
//
// Backend-dependent, and the backends disagree sharply. Measured on the
// periodic AO contraction shapes (nao=104, 128-4096 grid rows, single-threaded,
// 2026-08-21): Accelerate's ZGEMM costs 1.87-2.76x the four equivalent DGEMMs
// on `A*B` and 2.01-3.06x on `A^H*B`, and routing the periodic density build
// through the split form cut TiO2 k222 instructions retired by 1.28%. The same
// rewrite measured 0.5-0.8x - i.e. 20-50% SLOWER - on faer and on OpenBLAS-zen
// (`docs/benchmarks/density-build-levers-2026-08-06.md`), whose ZGEMM kernels
// do not carry Accelerate's per-call complex overhead. Accelerate is the
// outlier that likes this decomposition, not the rule, so it must not be
// applied unconditionally.
//
// This is a decomposition, not a scheduling policy: the split form reassociates
// the complex product, so results move by a few ulp. Callers that need bitwise
// agreement across backends must not switch on this.
#[cfg(feature = "system-openblas")]
pub(crate) const DENSE_BACKEND_PREFERS_SPLIT_COMPLEX_GEMM: bool = false;
#[cfg(all(
    target_os = "macos",
    not(feature = "portable-math"),
    not(feature = "system-openblas")
))]
pub(crate) const DENSE_BACKEND_PREFERS_SPLIT_COMPLEX_GEMM: bool = true;
#[cfg(all(
    not(feature = "system-openblas"),
    any(not(target_os = "macos"), feature = "portable-math")
))]
pub(crate) const DENSE_BACKEND_PREFERS_SPLIT_COMPLEX_GEMM: bool = false;

// Whether a caller holding a `GEMM -> bias -> elementwise activation` sequence
// over a tall row-major batch should fuse the three into one dispatch per
// row span instead of running three separate parallel passes over the batch.
//
// Measured on the SKALA model's `Linear::forward_silu` (plan D8, 2026-08-20).
// Apple/Accelerate: fusing at rayon-task granularity - one sgemm, then the bias
// add, then the activation, all over the same span while it is still warm - cut
// `model_forward` 0.2373 s -> 0.2163 s (-8.9%) and `model_total` -4.0%.
// mango/EPYC/faer: the same fusion at task granularity regressed `model_total`
// +4.6%, and the L2-blocked variants of it regressed too (+0.0% / +1.4% /
// +2.4% at 128/256/512-row blocks), because splitting the 14 MB intermediate
// into shorter vector-exponential calls costs more than the reuse saves there.
// The two hosts want opposite call granularities, so this is a per-backend
// policy rather than a global one.
//
// Scheduling only: the GEMM keeps its row partition, the bias add is per-row,
// and the activation is elementwise, so the fused route is bitwise identical to
// the unfused one on every backend.
#[cfg(feature = "system-openblas")]
pub(crate) const DENSE_BACKEND_PREFERS_FUSED_SILU: bool = false;
#[cfg(all(
    target_os = "macos",
    not(feature = "portable-math"),
    not(feature = "system-openblas")
))]
pub(crate) const DENSE_BACKEND_PREFERS_FUSED_SILU: bool = true;
#[cfg(all(
    not(feature = "system-openblas"),
    any(not(target_os = "macos"), feature = "portable-math")
))]
pub(crate) const DENSE_BACKEND_PREFERS_FUSED_SILU: bool = false;

// Exponential selection follows the same portable-test override: the default
// macOS build keeps vForce, while every non-Apple, system-OpenBLAS, or
// `portable-math` build uses the in-tree SIMD polynomial. Exceptional
// lanes use scalar `exp` explicitly to preserve IEEE overflow, subnormal, and
// non-finite behavior; this is part of the portable algorithm, not a hidden
// backend fallback.
#[cfg(all(
    target_os = "macos",
    not(feature = "portable-math"),
    not(feature = "system-openblas")
))]
pub(crate) const ACTIVE_EXP_BACKEND: &str = "accelerate-vforce";
#[cfg(any(
    not(target_os = "macos"),
    feature = "portable-math",
    feature = "system-openblas"
))]
pub(crate) const ACTIVE_EXP_BACKEND: &str = "portable-simd";

#[cfg(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
))]
const CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
))]
const CBLAS_NO_TRANS: i32 = 111;
#[cfg(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
))]
const CBLAS_TRANS: i32 = 112;
#[cfg(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
))]
const CBLAS_CONJ_TRANS: i32 = 113;
#[cfg(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
))]
const CBLAS_LOWER: i32 = 122;
#[cfg(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
))]
const CBLAS_COL_MAJOR: i32 = 102;

#[cfg(all(
    target_os = "macos",
    not(feature = "portable-math"),
    not(feature = "system-openblas")
))]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vvexpf(output: *mut f32, input: *const f32, count: *const i32);
    fn vvexp(output: *mut f64, input: *const f64, count: *const i32);
}

#[cfg(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
))]
#[cfg_attr(
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    ),
    link(name = "Accelerate", kind = "framework")
)]
unsafe extern "C" {
    fn cblas_dgemm(
        layout: i32,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );

    fn cblas_sgemm(
        layout: i32,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );

    fn cblas_zgemm(
        layout: i32,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const Complex64,
        a: *const Complex64,
        lda: i32,
        b: *const Complex64,
        ldb: i32,
        beta: *const Complex64,
        c: *mut Complex64,
        ldc: i32,
    );

    fn cblas_dsyrk(
        layout: i32,
        uplo: i32,
        trans: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );

    fn cblas_dsyr2k(
        layout: i32,
        uplo: i32,
        trans: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
}

/// `C ← C + alpha (A Bᵀ + B Aᵀ)` on the lower triangle of the column-major
/// `n x n` matrix `C` (leading dimension `ldc`), with column-major `n x k`
/// factors `A` and `B`, on the vendor BLAS (`dsyr2k`).
///
/// # Safety
/// `a` and `b` point to `lda * k` and `ldb * k` readable values with
/// `lda, ldb >= n`; `c` to `ldc * n` writable values with `ldc >= n`, and `c`
/// does not overlap `a` or `b`.
#[cfg(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
))]
pub(crate) unsafe fn dsyr2k_lower_col_major(
    n: usize,
    k: usize,
    alpha: Real,
    a: *const Real,
    lda: usize,
    b: *const Real,
    ldb: usize,
    c: *mut Real,
    ldc: usize,
) -> Result<()> {
    let n = cblas_dimension(n, "DSYR2K n")?;
    let k = cblas_dimension(k, "DSYR2K k")?;
    let lda = cblas_dimension(lda, "DSYR2K lda")?;
    let ldb = cblas_dimension(ldb, "DSYR2K ldb")?;
    let ldc = cblas_dimension(ldc, "DSYR2K ldc")?;
    #[cfg(feature = "system-openblas")]
    let _openblas_guard = crate::system_openblas::call_guard();
    // SAFETY: the caller guarantees the extents and non-overlap; CBLAS keeps
    // no pointer.
    unsafe {
        cblas_dsyr2k(
            CBLAS_COL_MAJOR,
            CBLAS_LOWER,
            CBLAS_NO_TRANS,
            n,
            k,
            alpha,
            a,
            lda,
            b,
            ldb,
            1.0,
            c,
            ldc,
        );
    }
    Ok(())
}

pub(crate) fn exp_f32_slice(input: &[f32], output: &mut [f32]) -> Result<()> {
    if input.len() != output.len() {
        return Err(Error::InvalidInput(format!(
            "vector exp input/output lengths differ: {}/{}",
            input.len(),
            output.len()
        )));
    }
    if input.is_empty() {
        return Ok(());
    }

    #[cfg(all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    ))]
    {
        let count = cblas_dimension(input.len(), "vForce exp length")?;
        // SAFETY: both slices contain `count` elements and vForce does not
        // retain their non-overlapping pointers.
        unsafe { vvexpf(output.as_mut_ptr(), input.as_ptr(), &count) };
        Ok(())
    }

    #[cfg(any(
        not(target_os = "macos"),
        feature = "portable-math",
        feature = "system-openblas"
    ))]
    {
        portable_simd_exp_f32(input, output);
        Ok(())
    }
}

pub(crate) fn exp_f64_slice(input: &[f64], output: &mut [f64]) -> Result<()> {
    if input.len() != output.len() {
        return Err(Error::InvalidInput(format!(
            "vector exp input/output lengths differ: {}/{}",
            input.len(),
            output.len()
        )));
    }
    if input.is_empty() {
        return Ok(());
    }

    #[cfg(all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    ))]
    {
        let count = cblas_dimension(input.len(), "vForce exp length")?;
        // SAFETY: both slices contain `count` elements and vForce does not
        // retain their non-overlapping pointers.
        unsafe { vvexp(output.as_mut_ptr(), input.as_ptr(), &count) };
        Ok(())
    }

    #[cfg(any(
        not(target_os = "macos"),
        feature = "portable-math",
        feature = "system-openblas"
    ))]
    {
        portable_simd_exp_f64(input, output);
        Ok(())
    }
}

#[cfg(any(
    test,
    not(target_os = "macos"),
    feature = "portable-math",
    feature = "system-openblas"
))]
fn portable_simd_exp_f32(input: &[f32], output: &mut [f32]) {
    const LANES: usize = 8;

    debug_assert_eq!(input.len(), output.len());
    for (input_chunk, output_chunk) in input.chunks(LANES).zip(output.chunks_mut(LANES)) {
        if input_chunk.len() == LANES {
            let value = F32x8::from_slice(input_chunk);
            let safe = value.simd_ge(F32x8::splat(-87.0)) & value.simd_le(F32x8::splat(88.0));
            if safe.all() {
                // `copy_to_slice` is a vector store. The `to_array()` +
                // `copy_from_slice` it replaces spilled the result to the stack
                // and read it back through a length-checked memcpy on every
                // eight elements.
                portable_simd_exp_f32_normal(value).copy_to_slice(output_chunk);
                continue;
            }
        }

        let mut values = [0.0_f32; LANES];
        let mut simd_safe = [false; LANES];
        for (lane, &value) in input_chunk.iter().enumerate() {
            simd_safe[lane] = (-87.0..=88.0).contains(&value);
            values[lane] = if simd_safe[lane] { value } else { 0.0 };
        }

        let mut result = portable_simd_exp_f32_normal(F32x8::from_array(values)).to_array();
        for lane in 0..input_chunk.len() {
            if !simd_safe[lane] {
                result[lane] = input_chunk[lane].exp();
            }
            output_chunk[lane] = result[lane];
        }
    }
}

#[inline]
#[cfg(any(
    test,
    not(target_os = "macos"),
    feature = "portable-math",
    feature = "system-openblas"
))]
fn portable_simd_exp_f32_normal(value: F32x8) -> F32x8 {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 6.931_457_5e-1;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const P1: f32 = 1.666_662_5e-1;
    const P2: f32 = -2.766_733_3e-3;

    // `Simd::round` lowers to `llvm.round`, for which baseline x86-64 (SSE2,
    // no SSE4.1 `roundps`) has no instruction: LLVM emits one `roundf` libcall
    // per lane, eight indirect calls with a full vector spill and reload around
    // each, verified in the disassembly on the EPYC acceptance host. aarch64
    // has the instruction and never paid it. Removing the libcalls measured
    // (mango, 2026-08-20, caffeine/def2-SVP, 8 threads) -19% on the SKALA
    // model's warm-cache exponential and -3.2% on `model_total`; the pass as a
    // whole is memory-bound, so the kernel win does not carry one for one.
    //
    // `trunc(x + copysign(0.5, x))` is round-half-away-from-zero, exactly what
    // `f32::round` computes, and here it is bit-for-bit that function: the only
    // caller admits `value` in `[-87, 88]`, so `|x| <= 127` and `|x| + 0.5`
    // stays inside the binade where the sum is exactly representable, leaving
    // no case where the addition itself rounds across an integer. The
    // truncation rides the `f32 -> i32` cast (SSE2 `cvttps2dq`), whose integer
    // result the exponent scale below needs anyway.
    let scaled = value * F32x8::splat(LOG2_E);
    let half = F32x8::from_bits(
        (scaled.to_bits() & Simd::<u32, 8>::splat(0x8000_0000)) | F32x8::splat(0.5).to_bits(),
    );
    let exponent_int = (scaled + half).cast::<i32>();
    let exponent = exponent_int.cast::<f32>();
    let hi = value - exponent * F32x8::splat(LN2_HI);
    let lo = exponent * F32x8::splat(LN2_LO);
    let reduced = hi - lo;

    // FreeBSD msun's expf minimax rational on [-ln(2)/2, ln(2)/2].
    let squared = reduced * reduced;
    let correction = reduced - squared * (F32x8::splat(P1) + squared * F32x8::splat(P2));
    let exp_reduced =
        F32x8::splat(1.0) + (reduced * correction / (F32x8::splat(2.0) - correction) - lo + hi);

    // Bitwise identical to the `to_array().map(|value| ((value as i32 + 127)
    // as u32) << 23)` this replaces, lane for lane: the `i32` add wraps the
    // same way, `i32 -> u32` is a reinterpret at equal width, and the shift is
    // the same bit pattern. The array round trip spilled the vector to the
    // stack and rebuilt it per eight elements.
    let exponent_bits = (exponent_int + Simd::<i32, 8>::splat(127)) << Simd::<i32, 8>::splat(23);
    let scale = F32x8::from_bits(exponent_bits.cast::<u32>());
    exp_reduced * scale
}

#[cfg(any(
    test,
    not(target_os = "macos"),
    feature = "portable-math",
    feature = "system-openblas"
))]
fn portable_simd_exp_f64(input: &[f64], output: &mut [f64]) {
    // One feature dispatch per slice: the polynomial's `mul_add` is a libm
    // call on baseline x86-64 and a `vfmadd` inside the AVX2+FMA instance.
    crate::isa::dispatch(
        #[inline(always)]
        || portable_simd_exp_f64_body(input, output),
    );
}

#[inline(always)]
#[cfg(any(
    test,
    not(target_os = "macos"),
    feature = "portable-math",
    feature = "system-openblas"
))]
fn portable_simd_exp_f64_body(input: &[f64], output: &mut [f64]) {
    debug_assert_eq!(input.len(), output.len());
    for (input_chunk, output_chunk) in input.chunks(LANES).zip(output.chunks_mut(LANES)) {
        if input_chunk.len() == LANES {
            let value = F64x4::from_slice(input_chunk);
            let safe = value.simd_ge(F64x4::splat(-708.0)) & value.simd_le(F64x4::splat(708.0));
            if safe.all() {
                output_chunk.copy_from_slice(&portable_simd_exp_f64_normal(value).to_array());
                continue;
            }
        }

        let mut values = [0.0_f64; LANES];
        let mut simd_safe = [false; LANES];
        for (lane, &value) in input_chunk.iter().enumerate() {
            simd_safe[lane] = (-708.0..=708.0).contains(&value);
            values[lane] = if simd_safe[lane] { value } else { 0.0 };
        }

        let mut result = portable_simd_exp_f64_normal(F64x4::from_array(values)).to_array();
        for lane in 0..input_chunk.len() {
            if !simd_safe[lane] {
                result[lane] = input_chunk[lane].exp();
            }
            output_chunk[lane] = result[lane];
        }
    }
}

#[inline(always)]
#[cfg(any(
    test,
    not(target_os = "macos"),
    feature = "portable-math",
    feature = "system-openblas"
))]
fn portable_simd_exp_f64_normal(value: F64x4) -> F64x4 {
    const LOG2_E: f64 = std::f64::consts::LOG2_E;
    const LN2_HI: f64 = 0.693_145_751_953_125;
    const LN2_LO: f64 = 1.428_606_820_309_417_3e-6;

    // Same `llvm.round` libcall trap as the f32 kernel above, and the same
    // exact rewrite: the only caller admits `value` in `[-708, 708]`, so
    // `|value * LOG2_E| <= 1022` and `+/- 0.5` is exact there, making
    // `trunc(x + copysign(0.5, x))` bit-for-bit `f64::round`. The integer lands
    // in `i32` because the exponent cannot leave that range, which keeps the
    // conversion on packed SSE2 instructions; the original `as i64` produced
    // the same value.
    let scaled = value * F64x4::splat(LOG2_E);
    let half = F64x4::from_bits(
        (scaled.to_bits() & Simd::<u64, 4>::splat(0x8000_0000_0000_0000))
            | F64x4::splat(0.5).to_bits(),
    );
    let exponent_int = (scaled + half).cast::<i32>();
    let exponent = exponent_int.cast::<f64>();
    let reduced = value - exponent * F64x4::splat(LN2_HI) - exponent * F64x4::splat(LN2_LO);

    // exp(r) on r in [-ln(2)/2, ln(2)/2], through r^13 / 13!.
    let mut polynomial = F64x4::splat(1.0 / 6_227_020_800.0);
    for coefficient in [
        1.0 / 479_001_600.0,
        1.0 / 39_916_800.0,
        1.0 / 3_628_800.0,
        1.0 / 362_880.0,
        1.0 / 40_320.0,
        1.0 / 5_040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        1.0 / 2.0,
    ] {
        polynomial = polynomial.madd(reduced, F64x4::splat(coefficient));
    }
    let exp_reduced = (polynomial * reduced).madd(reduced, reduced) + F64x4::splat(1.0);

    let exponent_bits =
        (exponent_int.cast::<i64>() + Simd::<i64, 4>::splat(1_023)) << Simd::<i64, 4>::splat(52);
    let scale = F64x4::from_bits(exponent_bits.cast::<u64>());
    exp_reduced * scale
}

pub(crate) fn dgemm(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    mut c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    if b.nrows() != k || c.nrows() != m || c.ncols() != n {
        return Err(Error::InvalidInput(
            "DGEMM backend: matrix dimensions are inconsistent".to_string(),
        ));
    }

    if m == 0 || n == 0 || ((alpha == ZERO || k == 0) && beta == ONE) {
        return Ok(());
    }

    if alpha == ZERO || k == 0 {
        scale_matrix(c.view_mut(), beta);
        return Ok(());
    }

    #[cfg(any(
        feature = "system-openblas",
        all(
            target_os = "macos",
            not(feature = "portable-math"),
            not(feature = "system-openblas")
        )
    ))]
    if let (Some((transa, lda)), Some((transb, ldb))) =
        (cblas_operand(a.view()), cblas_operand(b.view()))
    {
        let [c_row_stride, c_col_stride] = *c.strides() else {
            unreachable!("rank-two ndarray view has two strides")
        };
        if c_col_stride == 1 && c_row_stride >= n as isize {
            let m = cblas_dimension(m, "DGEMM m")?;
            let n = cblas_dimension(n, "DGEMM n")?;
            let k = cblas_dimension(k, "DGEMM k")?;
            let lda = cblas_dimension(lda, "DGEMM lda")?;
            let ldb = cblas_dimension(ldb, "DGEMM ldb")?;
            let ldc = cblas_dimension(c_row_stride as usize, "DGEMM ldc")?;
            #[cfg(feature = "system-openblas")]
            let _openblas_guard = crate::system_openblas::call_guard();
            // SAFETY: dimensions and positive strides were validated above.
            // The accepted operands are row-major matrices with optional row
            // padding, or their transpose views. CBLAS does not retain any
            // pointer.
            unsafe {
                cblas_dgemm(
                    CBLAS_ROW_MAJOR,
                    transa,
                    transb,
                    m,
                    n,
                    k,
                    alpha,
                    a.as_ptr(),
                    lda,
                    b.as_ptr(),
                    ldb,
                    beta,
                    c.as_mut_ptr(),
                    ldc,
                );
            }
            return Ok(());
        }
    }

    #[cfg(any(feature = "system-openblas", all(target_os = "macos", not(feature = "portable-math"))))]
    {
        cblas_packed_dgemm(alpha, a, b, beta, c)
    }

    #[cfg(all(
        not(feature = "system-openblas"),
        any(not(target_os = "macos"), feature = "portable-math")
    ))]
    {
        faer_dgemm(alpha, a, b, beta, c);
        Ok(())
    }
}

pub(crate) fn weighted_gram_lower_product_count(order: usize, columns: usize) -> Result<usize> {
    order
        .checked_mul(
            order
                .checked_add(1)
                .ok_or_else(|| Error::InvalidInput("weighted Gram order overflow".to_string()))?,
        )
        .and_then(|value| value.checked_div(2))
        .and_then(|value| value.checked_mul(columns))
        .ok_or_else(|| Error::InvalidInput("weighted Gram product count overflow".to_string()))
}

pub(crate) fn weighted_gram_lower(
    a: ArrayView2<'_, Real>,
    weights: &[Real],
    packed_columns: &mut [usize],
    packed_scales: &mut [Real],
    mut scratch: ArrayViewMut2<'_, Real>,
    c: ArrayViewMut2<'_, Real>,
    accumulate: bool,
) -> Result<()> {
    let order = a.nrows();
    let columns = a.ncols();
    if weights.len() != columns
        || packed_columns.len() < columns
        || packed_scales.len() < columns
        || scratch.dim() != a.dim()
        || c.nrows() != order
        || c.ncols() != order
    {
        return Err(Error::InvalidInput(
            "weighted Gram backend: matrix dimensions are inconsistent".to_string(),
        ));
    }
    if weights.iter().any(|weight| !weight.is_finite()) {
        return Err(Error::InvalidInput(
            "weighted Gram backend: weights must be finite".to_string(),
        ));
    }
    if order == 0 {
        return Ok(());
    }

    #[cfg(any(
        feature = "system-openblas",
        all(
            target_os = "macos",
            not(feature = "portable-math"),
            not(feature = "system-openblas")
        )
    ))]
    {
        let mut c = c;
        let positive = weights.iter().filter(|&&weight| weight > 0.0).count();
        let negative = weights.iter().filter(|&&weight| weight < 0.0).count();
        let [scratch_row_stride, scratch_col_stride] = *scratch.strides() else {
            unreachable!("rank-two ndarray view has two strides")
        };
        let [c_row_stride, c_col_stride] = *c.strides() else {
            unreachable!("rank-two ndarray view has two strides")
        };
        if scratch_col_stride != 1
            || scratch_row_stride < columns as isize
            || c_col_stride != 1
            || c_row_stride < order as isize
        {
            return Err(Error::InvalidInput(
                "weighted Gram backend: CBLAS outputs must be row-major".to_string(),
            ));
        }
        let mut positive_column = 0_usize;
        let mut negative_column = positive;
        for (column, &weight) in weights.iter().enumerate() {
            let packed_column = if weight > 0.0 {
                let packed_column = positive_column;
                positive_column += 1;
                packed_column
            } else if weight < 0.0 {
                let packed_column = negative_column;
                negative_column += 1;
                packed_column
            } else {
                continue;
            };
            packed_columns[packed_column] = column;
            packed_scales[packed_column] = weight.abs().sqrt();
        }
        debug_assert_eq!(positive_column, positive);
        debug_assert_eq!(negative_column, positive + negative);
        let packed_columns = &packed_columns[..positive + negative];
        let packed_scales = &packed_scales[..positive + negative];
        fill_row_chunks(scratch.view_mut(), packed_columns.len(), |first, mut rows| {
            for (local, mut target) in rows.outer_iter_mut().enumerate() {
                let source = a.row(first + local);
                for ((value, &column), &scale) in
                    target.iter_mut().zip(packed_columns).zip(packed_scales)
                {
                    *value = source[column] * scale;
                }
            }
        });
        if positive + negative == 0 {
            if !accumulate {
                for row in 0..order {
                    for column in 0..=row {
                        c[[row, column]] = 0.0;
                    }
                }
            }
            return Ok(());
        }
        let n = cblas_dimension(order, "weighted Gram order")?;
        let lda = cblas_dimension(scratch_row_stride as usize, "weighted Gram lda")?;
        let ldc = cblas_dimension(c_row_stride as usize, "weighted Gram ldc")?;
        #[cfg(feature = "system-openblas")]
        let _openblas_guard = crate::system_openblas::call_guard();
        let mut initialized = accumulate;
        if positive > 0 {
            let k = cblas_dimension(positive, "positive weighted Gram columns")?;
            // SAFETY: the row-major buffers and leading dimensions were
            // validated. CBLAS does not retain either pointer.
            unsafe {
                cblas_dsyrk(
                    CBLAS_ROW_MAJOR,
                    CBLAS_LOWER,
                    CBLAS_NO_TRANS,
                    n,
                    k,
                    1.0,
                    scratch.as_ptr(),
                    lda,
                    if initialized { 1.0 } else { 0.0 },
                    c.as_mut_ptr(),
                    ldc,
                );
            }
            initialized = true;
        }
        if negative > 0 {
            let k = cblas_dimension(negative, "negative weighted Gram columns")?;
            // SAFETY: `positive` selects the first packed negative column.
            // The validated row stride covers all packed columns.
            unsafe {
                cblas_dsyrk(
                    CBLAS_ROW_MAJOR,
                    CBLAS_LOWER,
                    CBLAS_NO_TRANS,
                    n,
                    k,
                    -1.0,
                    scratch.as_ptr().add(positive),
                    lda,
                    if initialized { 1.0 } else { 0.0 },
                    c.as_mut_ptr(),
                    ldc,
                );
            }
        }
        Ok(())
    }

    #[cfg(all(
        not(feature = "system-openblas"),
        any(not(target_os = "macos"), feature = "portable-math")
    ))]
    {
        fill_row_chunks(scratch.view_mut(), columns, |first, mut rows| {
            for (local, mut target) in rows.outer_iter_mut().enumerate() {
                let source = a.row(first + local);
                for ((value, &entry), &weight) in target.iter_mut().zip(&source).zip(weights) {
                    *value = entry * weight;
                }
            }
        });
        faer_dgemm_lower(a, scratch.t(), c, accumulate, 1.0);
        Ok(())
    }
}

/// Run `fill(first_row, rows)` over contiguous row blocks of `target` on the
/// `TB_THREADS` cohort. Each element is written independently, so the result
/// does not depend on the worker count.
fn fill_row_chunks<F>(mut target: ArrayViewMut2<'_, Real>, work_per_row: usize, fill: F)
where
    F: Fn(usize, ArrayViewMut2<'_, Real>) + Sync,
{
    let order = target.nrows();
    let workers =
        crate::parallel::thread_count(order, order.saturating_mul(work_per_row), 1 << 15);
    if workers <= 1 {
        fill(0, target);
        return;
    }
    let rows = order.div_ceil(workers);
    let blocks: Vec<std::sync::Mutex<Option<(usize, ArrayViewMut2<'_, Real>)>>> = target
        .axis_chunks_iter_mut(ndarray::Axis(0), rows)
        .enumerate()
        .map(|(block, view)| std::sync::Mutex::new(Some((block * rows, view))))
        .collect();
    crate::parallel::parallel_for(blocks.len(), |block| {
        let (first, view) = blocks[block]
            .lock()
            .expect("row block mutex poisoned")
            .take()
            .expect("row block claimed once");
        fill(first, view);
    });
}

pub(crate) fn signed_gram_lower_add(
    packed: ArrayView2<'_, Real>,
    positive: usize,
    mut c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let n = packed.nrows();
    if positive > packed.ncols() || c.dim() != (n, n) {
        return Err(Error::InvalidInput(
            "signed Gram dimensions are inconsistent".into(),
        ));
    }
    if n == 0 || packed.ncols() == 0 {
        return Ok(());
    }
    #[cfg(any(
        feature = "system-openblas",
        all(
            target_os = "macos",
            not(feature = "portable-math"),
            not(feature = "system-openblas")
        )
    ))]
    {
        let [rs, cs] = *packed.strides() else {
            unreachable!()
        };
        let [crs, ccs] = *c.strides() else {
            unreachable!()
        };
        if cs != 1 || rs < packed.ncols() as isize || ccs != 1 || crs < n as isize {
            return Err(Error::InvalidInput(
                "signed Gram CBLAS views must be row-major".into(),
            ));
        }
        let n = cblas_dimension(n, "signed Gram order")?;
        let lda = cblas_dimension(rs as usize, "signed Gram lda")?;
        let ldc = cblas_dimension(crs as usize, "signed Gram ldc")?;
        #[cfg(feature = "system-openblas")]
        let _guard = crate::system_openblas::call_guard();
        for (start, end, sign) in [(0, positive, 1.0), (positive, packed.ncols(), -1.0)] {
            if start == end {
                continue;
            }
            let k = cblas_dimension(end - start, "signed Gram columns")?;
            // SAFETY: validated dimensions and strides cover both column ranges.
            unsafe {
                cblas_dsyrk(
                    CBLAS_ROW_MAJOR,
                    CBLAS_LOWER,
                    CBLAS_NO_TRANS,
                    n,
                    k,
                    sign,
                    packed.as_ptr().add(start),
                    lda,
                    1.0,
                    c.as_mut_ptr(),
                    ldc,
                );
            }
        }
    }
    #[cfg(all(
        not(feature = "system-openblas"),
        any(not(target_os = "macos"), feature = "portable-math")
    ))]
    for (start, end, sign) in [(0, positive, 1.0), (positive, packed.ncols(), -1.0)] {
        if start == end {
            continue;
        }
        let panel = packed.slice(ndarray::s![.., start..end]);
        faer_dgemm_lower(panel, panel.t(), c.view_mut(), true, sign);
    }
    Ok(())
}

pub(crate) fn zgemm(
    alpha: Complex64,
    a: ArrayView2<'_, Complex64>,
    b: ArrayView2<'_, Complex64>,
    beta: Complex64,
    mut c: ArrayViewMut2<'_, Complex64>,
) -> Result<()> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    if b.nrows() != k || c.nrows() != m || c.ncols() != n {
        return Err(Error::InvalidInput(
            "ZGEMM backend: matrix dimensions are inconsistent".to_string(),
        ));
    }

    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    if m == 0 || n == 0 || ((alpha == zero || k == 0) && beta == one) {
        return Ok(());
    }
    if alpha == zero || k == 0 {
        if beta == zero {
            c.fill(zero);
        } else if beta != one {
            for value in &mut c {
                *value *= beta;
            }
        }
        return Ok(());
    }

    #[cfg(any(
        feature = "system-openblas",
        all(
            target_os = "macos",
            not(feature = "portable-math"),
            not(feature = "system-openblas")
        )
    ))]
    if let (Some((transa, lda)), Some((transb, ldb))) =
        (cblas_operand(a.view()), cblas_operand(b.view()))
    {
        let [c_row_stride, c_col_stride] = *c.strides() else {
            unreachable!("rank-two ndarray view has two strides")
        };
        if c_col_stride == 1 && c_row_stride >= n as isize {
            let m = cblas_dimension(m, "ZGEMM m")?;
            let n = cblas_dimension(n, "ZGEMM n")?;
            let k = cblas_dimension(k, "ZGEMM k")?;
            let lda = cblas_dimension(lda, "ZGEMM lda")?;
            let ldb = cblas_dimension(ldb, "ZGEMM ldb")?;
            let ldc = cblas_dimension(c_row_stride as usize, "ZGEMM ldc")?;
            #[cfg(feature = "system-openblas")]
            let _openblas_guard = crate::system_openblas::call_guard();
            // SAFETY: the accepted operands and output have the same validated
            // row-major/transpose layout contract as the real CBLAS adapter.
            unsafe {
                cblas_zgemm(
                    CBLAS_ROW_MAJOR,
                    transa,
                    transb,
                    m,
                    n,
                    k,
                    &alpha,
                    a.as_ptr(),
                    lda,
                    b.as_ptr(),
                    ldb,
                    &beta,
                    c.as_mut_ptr(),
                    ldc,
                );
            }
            return Ok(());
        }
    }

    #[cfg(any(
        feature = "system-openblas",
        all(
            target_os = "macos",
            not(feature = "portable-math"),
            not(feature = "system-openblas")
        )
    ))]
    {
        cblas_packed_zgemm(alpha, a, b, beta, c)
    }

    // Exact complement of the CBLAS condition above, so precisely one complex
    // backend is compiled in on every target and feature combination.
    #[cfg(not(any(
        feature = "system-openblas",
        all(
            target_os = "macos",
            not(feature = "portable-math"),
            not(feature = "system-openblas")
        )
    )))]
    {
        faer_zgemm(alpha, a, b, beta, c);
        Ok(())
    }
}

/// Complex matrix product `C = alpha * Aᴴ * B + beta * C`.
///
/// The native CBLAS backends consume a contiguous row-major `A` directly
/// with `ConjTrans`, avoiding the full conjugate-transpose workspace used by
/// the portable fallback.
#[allow(unused_mut)]
pub(crate) fn zgemm_conj_trans_a(
    alpha: Complex64,
    a: ArrayView2<'_, Complex64>,
    b: ArrayView2<'_, Complex64>,
    beta: Complex64,
    mut c: ArrayViewMut2<'_, Complex64>,
) -> Result<()> {
    let k = a.nrows();
    let m = a.ncols();
    let n = b.ncols();
    if b.nrows() != k || c.dim() != (m, n) {
        return Err(Error::InvalidInput(
            "ZGEMM ConjTrans-A backend: matrix dimensions are inconsistent".to_string(),
        ));
    }

    #[cfg(any(
        feature = "system-openblas",
        all(
            target_os = "macos",
            not(feature = "portable-math"),
            not(feature = "system-openblas")
        )
    ))]
    {
        let [a_row_stride, a_col_stride] = *a.strides() else {
            unreachable!("rank-two ndarray view has two strides")
        };
        let [c_row_stride, c_col_stride] = *c.strides() else {
            unreachable!("rank-two ndarray view has two strides")
        };
        if a_col_stride == 1
            && a_row_stride >= m as isize
            && c_col_stride == 1
            && c_row_stride >= n as isize
        {
            if let Some((transb, ldb)) = cblas_operand(b.view()) {
                let m_i32 = cblas_dimension(m, "ZGEMM ConjTrans-A m")?;
                let n_i32 = cblas_dimension(n, "ZGEMM ConjTrans-A n")?;
                let k_i32 = cblas_dimension(k, "ZGEMM ConjTrans-A k")?;
                let lda = cblas_dimension(a_row_stride as usize, "ZGEMM ConjTrans-A lda")?;
                let ldb = cblas_dimension(ldb, "ZGEMM ConjTrans-A ldb")?;
                let ldc = cblas_dimension(c_row_stride as usize, "ZGEMM ConjTrans-A ldc")?;
                #[cfg(feature = "system-openblas")]
                let _openblas_guard = crate::system_openblas::call_guard();
                // SAFETY: dimensions and positive row-major strides were
                // validated above. CBLAS does not retain any pointer.
                unsafe {
                    cblas_zgemm(
                        CBLAS_ROW_MAJOR,
                        CBLAS_CONJ_TRANS,
                        transb,
                        m_i32,
                        n_i32,
                        k_i32,
                        &alpha,
                        a.as_ptr(),
                        lda,
                        b.as_ptr(),
                        ldb,
                        &beta,
                        c.as_mut_ptr(),
                        ldc,
                    );
                }
                return Ok(());
            }
        }
    }

    let conjugate_transpose = a.t().mapv(|value| value.conj());
    zgemm(alpha, conjugate_transpose.view(), b, beta, c)
}

#[cfg(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
))]
fn cblas_packed_zgemm(
    alpha: Complex64,
    a: ArrayView2<'_, Complex64>,
    b: ArrayView2<'_, Complex64>,
    beta: Complex64,
    mut c: ArrayViewMut2<'_, Complex64>,
) -> Result<()> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    let zero = Complex64::new(0.0, 0.0);
    let packed_a = Array2::from_shape_fn((m, k), |(row, col)| a[[row, col]]);
    let packed_b = Array2::from_shape_fn((k, n), |(row, col)| b[[row, col]]);
    let mut packed_c = if beta == zero {
        Array2::<Complex64>::zeros((m, n))
    } else {
        Array2::from_shape_fn((m, n), |(row, col)| c[[row, col]])
    };
    let m_i32 = cblas_dimension(m, "ZGEMM m")?;
    let n_i32 = cblas_dimension(n, "ZGEMM n")?;
    let k_i32 = cblas_dimension(k, "ZGEMM k")?;
    #[cfg(feature = "system-openblas")]
    let _openblas_guard = crate::system_openblas::call_guard();
    // SAFETY: all packed buffers are contiguous row-major allocations with
    // validated dimensions, and CBLAS does not retain their pointers.
    unsafe {
        cblas_zgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            m_i32,
            n_i32,
            k_i32,
            &alpha,
            packed_a.as_ptr(),
            k_i32,
            packed_b.as_ptr(),
            n_i32,
            &beta,
            packed_c.as_mut_ptr(),
            n_i32,
        );
    }
    for row in 0..m {
        for col in 0..n {
            c[[row, col]] = packed_c[[row, col]];
        }
    }
    Ok(())
}

#[cfg(any(feature = "system-openblas", all(target_os = "macos", not(feature = "portable-math"))))]
fn cblas_packed_dgemm(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    mut c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    let packed_a = Array2::from_shape_fn((m, k), |(row, col)| a[[row, col]]);
    let packed_b = Array2::from_shape_fn((k, n), |(row, col)| b[[row, col]]);
    let mut packed_c = if beta == ZERO {
        Array2::<Real>::zeros((m, n))
    } else {
        Array2::from_shape_fn((m, n), |(row, col)| c[[row, col]])
    };
    let m_i32 = cblas_dimension(m, "DGEMM m")?;
    let n_i32 = cblas_dimension(n, "DGEMM n")?;
    let k_i32 = cblas_dimension(k, "DGEMM k")?;
    #[cfg(feature = "system-openblas")]
    let _openblas_guard = crate::system_openblas::call_guard();
    // SAFETY: the packed arrays are contiguous row-major buffers with the
    // validated dimensions. The system CBLAS does not retain their pointers.
    unsafe {
        cblas_dgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            m_i32,
            n_i32,
            k_i32,
            alpha,
            packed_a.as_ptr(),
            k_i32,
            packed_b.as_ptr(),
            n_i32,
            beta,
            packed_c.as_mut_ptr(),
            n_i32,
        );
    }
    for row in 0..m {
        for col in 0..n {
            c[[row, col]] = packed_c[[row, col]];
        }
    }
    Ok(())
}

#[cfg(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
))]
fn cblas_operand<T>(view: ArrayView2<'_, T>) -> Option<(i32, usize)> {
    let [row_stride, col_stride] = *view.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    if col_stride == 1 && row_stride >= view.ncols() as isize {
        Some((CBLAS_NO_TRANS, row_stride as usize))
    } else if row_stride == 1 && col_stride >= view.nrows() as isize {
        Some((CBLAS_TRANS, col_stride as usize))
    } else {
        None
    }
}

#[cfg(any(feature = "system-openblas", all(target_os = "macos", not(feature = "portable-math"))))]
fn cblas_dimension(value: usize, name: &str) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::InvalidInput(format!("{name} exceeds CBLAS i32 range")))
}

pub(crate) fn sgemm(
    alpha: f32,
    a: ArrayView2<'_, f32>,
    b: ArrayView2<'_, f32>,
    beta: f32,
    mut c: ArrayViewMut2<'_, f32>,
) -> Result<()> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    if b.nrows() != k || c.nrows() != m || c.ncols() != n {
        return Err(Error::InvalidInput(
            "SGEMM backend: matrix dimensions are inconsistent".to_string(),
        ));
    }

    if m == 0 || n == 0 || ((alpha == 0.0 || k == 0) && beta == 1.0) {
        return Ok(());
    }
    if alpha == 0.0 || k == 0 {
        if beta == 0.0 {
            c.fill(0.0);
        } else if beta != 1.0 {
            for value in &mut c {
                *value *= beta;
            }
        }
        return Ok(());
    }
    #[cfg(any(
        feature = "system-openblas",
        all(
            target_os = "macos",
            not(feature = "portable-math"),
            not(feature = "system-openblas")
        )
    ))]
    if a.strides() == [k as isize, 1]
        && b.strides() == [n as isize, 1]
        && c.strides() == [n as isize, 1]
    {
        let m = i32::try_from(m)
            .map_err(|_| Error::InvalidInput("SGEMM m exceeds CBLAS i32 range".to_string()))?;
        let n = i32::try_from(n)
            .map_err(|_| Error::InvalidInput("SGEMM n exceeds CBLAS i32 range".to_string()))?;
        let k = i32::try_from(k)
            .map_err(|_| Error::InvalidInput("SGEMM k exceeds CBLAS i32 range".to_string()))?;
        #[cfg(feature = "system-openblas")]
        let _openblas_guard = crate::system_openblas::call_guard();
        // SAFETY: the ndarray views validated dimensions above, all three are
        // contiguous row-major, and CBLAS does not retain their pointers.
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                m,
                n,
                k,
                alpha,
                a.as_ptr(),
                k,
                b.as_ptr(),
                n,
                beta,
                c.as_mut_ptr(),
                n,
            );
        }
        return Ok(());
    }

    #[cfg(feature = "system-openblas")]
    {
        openblas_packed_sgemm(alpha, a, b, beta, c)
    }

    #[cfg(all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    ))]
    {
        if portable_strided_sgemm(alpha, a.view(), b.view(), beta, c.view_mut()) {
            return Ok(());
        }
        general_mat_mul(alpha, &a, &b, beta, &mut c);
        return Ok(());
    }

    #[cfg(all(
        not(feature = "system-openblas"),
        any(not(target_os = "macos"), feature = "portable-math")
    ))]
    {
        faer_sgemm(alpha, a, b, beta, c);
        Ok(())
    }
}

#[cfg(feature = "system-openblas")]
fn openblas_packed_sgemm(
    alpha: f32,
    a: ArrayView2<'_, f32>,
    b: ArrayView2<'_, f32>,
    beta: f32,
    mut c: ArrayViewMut2<'_, f32>,
) -> Result<()> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    let packed_a = Array2::from_shape_fn((m, k), |(row, col)| a[[row, col]]);
    let packed_b = Array2::from_shape_fn((k, n), |(row, col)| b[[row, col]]);
    let mut packed_c = if beta == 0.0 {
        Array2::<f32>::zeros((m, n))
    } else {
        Array2::from_shape_fn((m, n), |(row, col)| c[[row, col]])
    };
    let m_i32 = cblas_dimension(m, "SGEMM m")?;
    let n_i32 = cblas_dimension(n, "SGEMM n")?;
    let k_i32 = cblas_dimension(k, "SGEMM k")?;
    let _openblas_guard = crate::system_openblas::call_guard();
    // SAFETY: the packed arrays satisfy the same CBLAS contract as the f64
    // adapter above.
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            m_i32,
            n_i32,
            k_i32,
            alpha,
            packed_a.as_ptr(),
            k_i32,
            packed_b.as_ptr(),
            n_i32,
            beta,
            packed_c.as_mut_ptr(),
            n_i32,
        );
    }
    for row in 0..m {
        for col in 0..n {
            c[[row, col]] = packed_c[[row, col]];
        }
    }
    Ok(())
}

pub(crate) fn dgemm_lower(
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let n = a.nrows();
    let k = a.ncols();
    if b.nrows() != k || b.ncols() != n || c.nrows() != n || c.ncols() != n {
        return Err(Error::InvalidInput(
            "lower DGEMM backend: expected A(n,k), B(k,n), and C(n,n)".to_string(),
        ));
    }

    #[cfg(any(feature = "system-openblas", all(target_os = "macos", not(feature = "portable-math"))))]
    { dgemm(1.0, a, b, 0.0, c) }
    #[cfg(all(not(feature = "system-openblas"), any(not(target_os = "macos"), feature = "portable-math")))]
    { faer_dgemm_lower(a, b, c, false, 1.0); Ok(()) }
}

/// Smallest `m * n * k` that faer may spread across `TB_THREADS` workers.
///
/// faer's default (`get_global_parallelism()`, i.e. every rayon worker, from
/// `m * n * k >= 32768`) ignores `TB_THREADS` and wakes the whole machine for
/// tiny products. On mango (EPYC, 64 rayon threads, `gemm_shapes` example,
/// 2026-12-07) that ran 300x300x16 at 0.6 GFLOP/s against 37 GFLOP/s serial,
/// and 330^3 at 8 against 40. With 16 workers 330^3 still loses (34 vs 45)
/// while 792^3 wins 4.8x (204 vs 42).
#[cfg(all(
    not(feature = "system-openblas"),
    any(not(target_os = "macos"), feature = "portable-math")
))]
const FAER_PARALLEL_MIN_WORK: usize = 64_000_000;

/// Work each additional faer worker must be given (`m * n * k` units).
#[cfg(all(
    not(target_arch = "wasm32"),
    not(feature = "system-openblas"),
    any(not(target_os = "macos"), feature = "portable-math")
))]
const FAER_WORK_PER_WORKER: usize = 16_000_000;

/// faer parallelism for one `m x n x k` product: serial unless `TB_THREADS`
/// requests workers, the caller is not already inside a parallel region, and
/// the product is large enough to pay for them.
#[cfg(all(
    not(feature = "system-openblas"),
    any(not(target_os = "macos"), feature = "portable-math")
))]
fn faer_par(m: usize, n: usize, k: usize) -> faer::Par {
    let work = m.saturating_mul(n).saturating_mul(k);
    if work < FAER_PARALLEL_MIN_WORK {
        return faer::Par::Seq;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = crate::parallel::thread_count(usize::MAX, work, FAER_WORK_PER_WORKER);
        if threads > 1 {
            return faer::Par::rayon(threads);
        }
    }
    faer::Par::Seq
}

#[cfg(all(
    not(feature = "system-openblas"),
    any(not(target_os = "macos"), feature = "portable-math")
))]
fn faer_dgemm(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    mut c: ArrayViewMut2<'_, Real>,
) {
    let accum = if beta == ZERO {
        faer::Accum::Replace
    } else {
        if beta != ONE {
            scale_matrix(c.view_mut(), beta);
        }
        faer::Accum::Add
    };
    let [a_row_stride, a_col_stride] = *a.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    let [b_row_stride, b_col_stride] = *b.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    let [c_row_stride, c_col_stride] = *c.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    // SAFETY: ndarray validates every logical input address. ArrayViewMut2
    // guarantees distinct logical output elements, matching faer's MatMut
    // aliasing requirement. faer does not retain any pointer.
    unsafe {
        faer::linalg::matmul::matmul(
            faer::MatMut::from_raw_parts_mut(
                c.as_mut_ptr(),
                c.nrows(),
                c.ncols(),
                c_row_stride,
                c_col_stride,
            ),
            accum,
            faer::MatRef::from_raw_parts(
                a.as_ptr(),
                a.nrows(),
                a.ncols(),
                a_row_stride,
                a_col_stride,
            ),
            faer::MatRef::from_raw_parts(
                b.as_ptr(),
                b.nrows(),
                b.ncols(),
                b_row_stride,
                b_col_stride,
            ),
            alpha,
            faer_par(c.nrows(), c.ncols(), a.ncols()),
        );
    }
}

#[cfg(all(
    not(feature = "system-openblas"),
    any(not(target_os = "macos"), feature = "portable-math")
))]
fn faer_dgemm_lower(
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    mut c: ArrayViewMut2<'_, Real>,
    accumulate: bool,
    alpha: Real,
) {
    let [a_row_stride, a_col_stride] = *a.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    let [b_row_stride, b_col_stride] = *b.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    let [c_row_stride, c_col_stride] = *c.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    // SAFETY: ndarray validates every logical input address. ArrayViewMut2
    // guarantees distinct logical output elements. Faer does not retain them.
    unsafe {
        faer::linalg::matmul::triangular::matmul(
            faer::MatMut::from_raw_parts_mut(
                c.as_mut_ptr(),
                c.nrows(),
                c.ncols(),
                c_row_stride,
                c_col_stride,
            ),
            faer::linalg::matmul::triangular::BlockStructure::TriangularLower,
            if accumulate {
                faer::Accum::Add
            } else {
                faer::Accum::Replace
            },
            faer::MatRef::from_raw_parts(
                a.as_ptr(),
                a.nrows(),
                a.ncols(),
                a_row_stride,
                a_col_stride,
            ),
            faer::linalg::matmul::triangular::BlockStructure::Rectangular,
            faer::MatRef::from_raw_parts(
                b.as_ptr(),
                b.nrows(),
                b.ncols(),
                b_row_stride,
                b_col_stride,
            ),
            faer::linalg::matmul::triangular::BlockStructure::Rectangular,
            alpha,
            faer_par(c.nrows(), c.ncols(), a.ncols()),
        );
    }
}

// Compiled whenever `zgemm` routes to it: everywhere except a CBLAS build, and
// on macOS unless `accelerate-zgemm` opts back into Accelerate.
#[cfg(not(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
)))]
fn faer_zgemm(
    alpha: Complex64,
    a: ArrayView2<'_, Complex64>,
    b: ArrayView2<'_, Complex64>,
    beta: Complex64,
    mut c: ArrayViewMut2<'_, Complex64>,
) {
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let accum = if beta == zero {
        faer::Accum::Replace
    } else {
        if beta != one {
            for value in &mut c {
                *value *= beta;
            }
        }
        faer::Accum::Add
    };
    let [a_row_stride, a_col_stride] = *a.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    let [b_row_stride, b_col_stride] = *b.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    let [c_row_stride, c_col_stride] = *c.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    // SAFETY: the complex adapter has the same ndarray/faer view contract as
    // the real adapter above.
    unsafe {
        faer::linalg::matmul::matmul(
            faer::MatMut::from_raw_parts_mut(
                c.as_mut_ptr(),
                c.nrows(),
                c.ncols(),
                c_row_stride,
                c_col_stride,
            ),
            accum,
            faer::MatRef::from_raw_parts(
                a.as_ptr(),
                a.nrows(),
                a.ncols(),
                a_row_stride,
                a_col_stride,
            ),
            faer::MatRef::from_raw_parts(
                b.as_ptr(),
                b.nrows(),
                b.ncols(),
                b_row_stride,
                b_col_stride,
            ),
            alpha,
            faer_par(c.nrows(), c.ncols(), a.ncols()),
        );
    }
}

#[cfg(all(
    not(feature = "system-openblas"),
    any(not(target_os = "macos"), feature = "portable-math")
))]
fn faer_sgemm(
    alpha: f32,
    a: ArrayView2<'_, f32>,
    b: ArrayView2<'_, f32>,
    beta: f32,
    mut c: ArrayViewMut2<'_, f32>,
) {
    // faer selects different microkernels below sixteen rows. Pad those calls
    // to one fixed faer kernel size so atom-chunked SKALA inference is bitwise
    // consistent with the same rows evaluated in one batch. This is still a
    // faer GEMM; the adapter never falls back to another backend.
    const ROW_INVARIANT_KERNEL_ROWS: usize = 16;
    if a.nrows() < ROW_INVARIANT_KERNEL_ROWS {
        let mut padded_a = Array2::<f32>::zeros((ROW_INVARIANT_KERNEL_ROWS, a.ncols()));
        let mut padded_c = Array2::<f32>::zeros((ROW_INVARIANT_KERNEL_ROWS, c.ncols()));
        for row in 0..a.nrows() {
            for col in 0..a.ncols() {
                padded_a[[row, col]] = a[[row, col]];
            }
            if beta != 0.0 {
                for col in 0..c.ncols() {
                    padded_c[[row, col]] = c[[row, col]];
                }
            }
        }
        faer_sgemm_raw(alpha, padded_a.view(), b, beta, padded_c.view_mut());
        for row in 0..c.nrows() {
            for col in 0..c.ncols() {
                c[[row, col]] = padded_c[[row, col]];
            }
        }
        return;
    }
    faer_sgemm_raw(alpha, a, b, beta, c);
}

#[cfg(all(
    not(feature = "system-openblas"),
    any(not(target_os = "macos"), feature = "portable-math")
))]
fn faer_sgemm_raw(
    alpha: f32,
    a: ArrayView2<'_, f32>,
    b: ArrayView2<'_, f32>,
    beta: f32,
    mut c: ArrayViewMut2<'_, f32>,
) {
    let accum = if beta == 0.0 {
        faer::Accum::Replace
    } else {
        if beta != 1.0 {
            for value in &mut c {
                *value *= beta;
            }
        }
        faer::Accum::Add
    };
    let [a_row_stride, a_col_stride] = *a.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    let [b_row_stride, b_col_stride] = *b.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    let [c_row_stride, c_col_stride] = *c.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    // SAFETY: the f32 adapter has the same ndarray/faer view contract as the
    // f64 adapter above.
    unsafe {
        faer::linalg::matmul::matmul(
            faer::MatMut::from_raw_parts_mut(
                c.as_mut_ptr(),
                c.nrows(),
                c.ncols(),
                c_row_stride,
                c_col_stride,
            ),
            accum,
            faer::MatRef::from_raw_parts(
                a.as_ptr(),
                a.nrows(),
                a.ncols(),
                a_row_stride,
                a_col_stride,
            ),
            faer::MatRef::from_raw_parts(
                b.as_ptr(),
                b.nrows(),
                b.ncols(),
                b_row_stride,
                b_col_stride,
            ),
            alpha,
            faer_par(c.nrows(), c.ncols(), a.ncols()),
        );
    }
}

#[cfg(test)]
fn portable_strided_dgemm(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    mut c: ArrayViewMut2<'_, Real>,
) -> bool {
    // Keep tiny products on ndarray's scalar fallback. Larger general-stride
    // products go directly to the same pure-Rust blocked kernel nalgebra uses,
    // without constructing a broad slice or storage view across ndarray holes.
    if a.nrows() <= 5 || a.ncols() <= 5 || b.ncols() <= 5 {
        return false;
    }
    let [a_row_stride, a_col_stride] = *a.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    let [b_row_stride, b_col_stride] = *b.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    let [c_row_stride, c_col_stride] = *c.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    if [
        a_row_stride,
        a_col_stride,
        b_row_stride,
        b_col_stride,
        c_row_stride,
        c_col_stride,
    ]
    .iter()
    .any(|stride| *stride < 0)
    {
        return false;
    }

    let Some(_) = injective_positive_stride_span(
        c.nrows(),
        c.ncols(),
        c_row_stride as usize,
        c_col_stride as usize,
    ) else {
        return false;
    };
    if c_col_stride != 1 && c_row_stride != 1 {
        return false;
    }
    // SAFETY: ndarray validates every logical input address. ArrayViewMut
    // guarantees distinct logical output elements, and the explicit
    // injectivity check above defends that requirement at this unsafe call.
    // matrixmultiply does not retain any pointer and accesses only addresses
    // described by the supplied shapes and strides.
    unsafe {
        matrixmultiply::dgemm(
            a.nrows(),
            a.ncols(),
            b.ncols(),
            alpha,
            a.as_ptr(),
            a_row_stride,
            a_col_stride,
            b.as_ptr(),
            b_row_stride,
            b_col_stride,
            beta,
            c.as_mut_ptr(),
            c_row_stride,
            c_col_stride,
        );
    }
    true
}

#[cfg(any(
    test,
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
))]
fn portable_strided_sgemm(
    alpha: f32,
    a: ArrayView2<'_, f32>,
    b: ArrayView2<'_, f32>,
    beta: f32,
    mut c: ArrayViewMut2<'_, f32>,
) -> bool {
    if a.nrows() <= 5 || a.ncols() <= 5 || b.ncols() <= 5 {
        return false;
    }
    let [a_row_stride, a_col_stride] = *a.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    let [b_row_stride, b_col_stride] = *b.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    let [c_row_stride, c_col_stride] = *c.strides() else {
        unreachable!("rank-two ndarray view has two strides")
    };
    if [
        a_row_stride,
        a_col_stride,
        b_row_stride,
        b_col_stride,
        c_row_stride,
        c_col_stride,
    ]
    .iter()
    .any(|stride| *stride < 0)
    {
        return false;
    }

    let Some(_) = injective_positive_stride_span(
        c.nrows(),
        c.ncols(),
        c_row_stride as usize,
        c_col_stride as usize,
    ) else {
        return false;
    };

    if c_col_stride != 1 && c_row_stride != 1 {
        return false;
    }
    // SAFETY: see the f64 adapter above; matrixmultiply has the same contract
    // for f32.
    unsafe {
        matrixmultiply::sgemm(
            a.nrows(),
            a.ncols(),
            b.ncols(),
            alpha,
            a.as_ptr(),
            a_row_stride,
            a_col_stride,
            b.as_ptr(),
            b_row_stride,
            b_col_stride,
            beta,
            c.as_mut_ptr(),
            c_row_stride,
            c_col_stride,
        );
    }
    true
}

#[cfg(any(
    test,
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
))]
fn injective_positive_stride_span(
    nrows: usize,
    ncols: usize,
    row_stride: usize,
    col_stride: usize,
) -> Option<usize> {
    if nrows == 0 || ncols == 0 {
        return Some(0);
    }
    if (nrows > 1 && row_stride == 0) || (ncols > 1 && col_stride == 0) {
        return None;
    }
    if nrows > 1 && ncols > 1 {
        let stride_gcd = gcd(row_stride, col_stride);
        if col_stride / stride_gcd < nrows && row_stride / stride_gcd < ncols {
            return None;
        }
    }
    (nrows - 1)
        .checked_mul(row_stride)?
        .checked_add((ncols - 1).checked_mul(col_stride)?)?
        .checked_add(1)
}

#[cfg(any(
    test,
    all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    )
))]
fn gcd(mut lhs: usize, mut rhs: usize) -> usize {
    while rhs != 0 {
        (lhs, rhs) = (rhs, lhs % rhs);
    }
    lhs
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{s, ArrayView2, ShapeBuilder};

    #[test]
    fn portable_simd_exponential_matches_scalar_reference() {
        let input_f32: Vec<f32> = (-2_784..=2_816)
            .map(|step| step as f32 / 32.0)
            .chain([
                f32::NEG_INFINITY,
                -100.0,
                -87.5,
                -0.0,
                f32::MIN_POSITIVE,
                88.5,
                100.0,
                f32::INFINITY,
                f32::NAN,
            ])
            .collect();
        let mut actual_f32 = vec![0.0; input_f32.len()];
        portable_simd_exp_f32(&input_f32, &mut actual_f32);
        let mut max_f32_relative_error = 0.0_f32;
        let mut max_f32_ulp_error = 0_u32;
        let mut differing_f32_values = 0_usize;
        for (&argument, &actual) in input_f32.iter().zip(&actual_f32) {
            let expected = argument.exp();
            if expected.is_nan() {
                assert!(actual.is_nan(), "exp({argument:?}) should be NaN");
            } else if expected.is_infinite() || expected == 0.0 {
                assert_eq!(actual, expected, "exp({argument:?}) mismatch");
            } else {
                let relative_error = ((actual - expected) / expected).abs();
                max_f32_relative_error = max_f32_relative_error.max(relative_error);
                let ulp_error = actual.to_bits().abs_diff(expected.to_bits());
                max_f32_ulp_error = max_f32_ulp_error.max(ulp_error);
                differing_f32_values += usize::from(ulp_error != 0);
                assert!(
                    relative_error <= 1.2e-7 && ulp_error <= 1,
                    "exp({argument:?}) mismatch: got {actual:?}, expected {expected:?}, relative error {relative_error:e}"
                );
            }
        }
        eprintln!(
            "portable f32 exp max relative error {max_f32_relative_error:e}, max ULP error {max_f32_ulp_error}, {differing_f32_values}/{} rounded values differ",
            input_f32.len(),
        );

        let input_f64: Vec<f64> = (-22_656..=22_656)
            .map(|step| step as f64 / 32.0)
            .chain([
                f64::NEG_INFINITY,
                -745.0,
                -708.5,
                -0.0,
                f64::MIN_POSITIVE,
                708.5,
                710.0,
                f64::INFINITY,
                f64::NAN,
            ])
            .collect();
        let mut actual_f64 = vec![0.0; input_f64.len()];
        portable_simd_exp_f64(&input_f64, &mut actual_f64);
        let mut max_f64_relative_error = 0.0_f64;
        let mut max_f64_ulp_error = 0_u64;
        for (&argument, &actual) in input_f64.iter().zip(&actual_f64) {
            let expected = argument.exp();
            if expected.is_nan() {
                assert!(actual.is_nan(), "exp({argument:?}) should be NaN");
            } else if expected.is_infinite() || expected == 0.0 {
                assert_eq!(actual, expected, "exp({argument:?}) mismatch");
            } else {
                let relative_error = ((actual - expected) / expected).abs();
                max_f64_relative_error = max_f64_relative_error.max(relative_error);
                let ulp_error = actual.to_bits().abs_diff(expected.to_bits());
                max_f64_ulp_error = max_f64_ulp_error.max(ulp_error);
                assert!(
                    relative_error <= 3.0e-15 && ulp_error <= 1,
                    "exp({argument:?}) mismatch: got {actual:?}, expected {expected:?}, relative error {relative_error:e}"
                );
            }
        }
        eprintln!(
            "portable f64 exp max relative error {max_f64_relative_error:e}, max ULP error {max_f64_ulp_error}"
        );
    }

    #[test]
    fn portable_simd_f32_exponential_is_invariant_to_streaming_partitions() {
        let mut input: Vec<f32> = (0..79)
            .map(|index| (index as f32 * 0.371 - 13.0).sin() * 24.0)
            .collect();
        input[7] = -100.0;
        input[8] = 100.0;
        input[22] = f32::INFINITY;
        let mut dense = vec![0.0; input.len()];
        let mut streamed = vec![0.0; input.len()];
        portable_simd_exp_f32(&input, &mut dense);

        for (start, end) in [(0, 1), (1, 8), (8, 21), (21, 38), (38, 79)] {
            portable_simd_exp_f32(&input[start..end], &mut streamed[start..end]);
        }

        for (index, (&dense, &streamed)) in dense.iter().zip(&streamed).enumerate() {
            assert_eq!(
                dense.to_bits(),
                streamed.to_bits(),
                "stream partition changed exp output at index {index}"
            );
        }
    }

    #[cfg(feature = "portable-math")]
    #[test]
    fn faer_sgemm_is_invariant_to_streaming_row_partitions() {
        let rows = 1_288;
        let split = 644;
        let inner = 256;
        let cols = 256;
        let a = Array2::from_shape_fn((rows, inner), |(row, col)| {
            ((row * 17 + col * 29 + 3) as f32 * 0.013_7).sin() * 0.125
        });
        let b = Array2::from_shape_fn((inner, cols), |(row, col)| {
            ((row * 31 + col * 11 + 7) as f32 * 0.009_1).cos() * 0.125
        });
        let mut dense = Array2::<f32>::zeros((rows, cols));
        let mut streamed = Array2::<f32>::zeros((rows, cols));

        sgemm(1.0, a.view(), b.view(), 0.0, dense.view_mut()).unwrap();
        sgemm(
            1.0,
            a.slice(s![..split, ..]),
            b.view(),
            0.0,
            streamed.slice_mut(s![..split, ..]),
        )
        .unwrap();
        sgemm(
            1.0,
            a.slice(s![split.., ..]),
            b.view(),
            0.0,
            streamed.slice_mut(s![split.., ..]),
        )
        .unwrap();

        let max_error = dense
            .iter()
            .zip(&streamed)
            .map(|(dense, streamed)| (dense - streamed).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(
            max_error, 0.0,
            "row partition changed GEMM by {max_error:e}"
        );
    }

    #[cfg(feature = "portable-math")]
    #[test]
    fn faer_sgemm_small_rows_are_invariant_to_streaming_partitions() {
        for (rows, inner, cols) in [(2, 16, 16), (6, 16, 16), (10, 16, 16), (14, 16, 16)] {
            let split = rows / 2;
            let a = Array2::from_shape_fn((rows, inner), |(row, col)| {
                ((row * 17 + col * 29 + 3) as f32 * 0.013_7).sin() * 0.125
            });
            let b = Array2::from_shape_fn((inner, cols), |(row, col)| {
                ((row * 31 + col * 11 + 7) as f32 * 0.009_1).cos() * 0.125
            });
            let mut dense = Array2::<f32>::zeros((rows, cols));
            let mut streamed = Array2::<f32>::zeros((rows, cols));

            sgemm(1.0, a.view(), b.view(), 0.0, dense.view_mut()).unwrap();
            sgemm(
                1.0,
                a.slice(s![..split, ..]),
                b.view(),
                0.0,
                streamed.slice_mut(s![..split, ..]),
            )
            .unwrap();
            sgemm(
                1.0,
                a.slice(s![split.., ..]),
                b.view(),
                0.0,
                streamed.slice_mut(s![split.., ..]),
            )
            .unwrap();

            let max_error = dense
                .iter()
                .zip(&streamed)
                .map(|(dense, streamed)| (dense - streamed).abs())
                .fold(0.0_f32, f32::max);
            assert_eq!(
                max_error, 0.0,
                "{rows}x{inner}x{cols} row partition changed GEMM by {max_error:e}"
            );
        }
    }

    #[test]
    fn portable_dgemm_accepts_holey_interleaved_views_without_spanning_holes() {
        let mut backing = Array2::from_shape_fn((12, 6), |(row, col)| (row * 10 + col + 1) as Real);
        let identity = Array2::<Real>::eye(6);
        let (a, mut c) = backing.multi_slice_mut((s![..;2, ..], s![1..;2, ..]));
        let expected = a.to_owned();

        assert!(portable_strided_dgemm(
            2.0,
            a.view(),
            identity.view(),
            0.0,
            c.view_mut(),
        ));

        assert_eq!(c, expected.mapv(|value| 2.0 * value));
        assert_eq!(a, expected);
    }

    #[test]
    fn portable_sgemm_accepts_holey_interleaved_views_without_spanning_holes() {
        let mut backing = Array2::from_shape_fn((12, 6), |(row, col)| (row * 10 + col + 1) as f32);
        let identity = Array2::<f32>::eye(6);
        let (a, mut c) = backing.multi_slice_mut((s![..;2, ..], s![1..;2, ..]));
        let expected = a.to_owned();

        assert!(portable_strided_sgemm(
            2.0,
            a.view(),
            identity.view(),
            0.0,
            c.view_mut(),
        ));

        assert_eq!(c, expected.mapv(|value| 2.0 * value));
        assert_eq!(a, expected);
    }

    #[test]
    fn portable_dgemm_accepts_overlapping_and_broadcast_inputs() {
        let overlapping_data = (0..11).map(|value| value as Real).collect::<Vec<_>>();
        let overlapping =
            ArrayView2::from_shape((6, 6).strides((1, 1)), &overlapping_data).unwrap();
        let broadcast_source = Array2::<Real>::ones((1, 6));
        let broadcast = broadcast_source.broadcast((6, 6)).unwrap();
        let identity = Array2::<Real>::eye(6);
        let mut output = Array2::<Real>::zeros((6, 6));

        assert!(portable_strided_dgemm(
            1.0,
            overlapping,
            identity.view(),
            0.0,
            output.view_mut(),
        ));
        assert_eq!(output, overlapping);
        assert!(portable_strided_dgemm(
            1.0,
            broadcast,
            identity.view(),
            0.0,
            output.view_mut(),
        ));
        assert_eq!(output, broadcast);
    }

    #[test]
    fn portable_sgemm_accepts_overlapping_and_broadcast_inputs() {
        let overlapping_data = (0..11).map(|value| value as f32).collect::<Vec<_>>();
        let overlapping =
            ArrayView2::from_shape((6, 6).strides((1, 1)), &overlapping_data).unwrap();
        let broadcast_source = Array2::<f32>::ones((1, 6));
        let broadcast = broadcast_source.broadcast((6, 6)).unwrap();
        let identity = Array2::<f32>::eye(6);
        let mut output = Array2::<f32>::zeros((6, 6));

        assert!(portable_strided_sgemm(
            1.0,
            overlapping,
            identity.view(),
            0.0,
            output.view_mut(),
        ));
        assert_eq!(output, overlapping);
        assert!(portable_strided_sgemm(
            1.0,
            broadcast,
            identity.view(),
            0.0,
            output.view_mut(),
        ));
        assert_eq!(output, broadcast);
    }
}

pub(crate) fn syrk(
    upper: bool,
    transposed: bool,
    alpha: Real,
    a: ArrayView2<'_, Real>,
    beta: Real,
    mut c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let (n, k) = if transposed {
        (a.ncols(), a.nrows())
    } else {
        (a.nrows(), a.ncols())
    };
    if c.nrows() != n || c.ncols() != n {
        return Err(Error::InvalidInput(
            "SYRK backend: matrix dimensions are inconsistent".to_string(),
        ));
    }

    if n == 0 || ((alpha == ZERO || k == 0) && beta == ONE) {
        return Ok(());
    }

    for row in 0..n {
        let (start_col, end_col) = if upper { (row, n) } else { (0, row + 1) };
        for col in start_col..end_col {
            let update = if alpha == ZERO || k == 0 {
                ZERO
            } else if transposed {
                dot_columns(a.view(), row, a.view(), col, k)
            } else {
                dot_rows(a.view(), row, a.view(), col, k)
            };
            c[[row, col]] = if beta == ZERO {
                alpha * update
            } else {
                beta * c[[row, col]] + alpha * update
            };
        }
    }

    Ok(())
}

pub(crate) fn syr2k(
    upper: bool,
    transposed: bool,
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    mut c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let (n, k) = if transposed {
        (a.ncols(), a.nrows())
    } else {
        (a.nrows(), a.ncols())
    };
    if b.dim() != a.dim() || c.nrows() != n || c.ncols() != n {
        return Err(Error::InvalidInput(
            "SYR2K backend: matrix dimensions are inconsistent".to_string(),
        ));
    }

    if n == 0 || ((alpha == ZERO || k == 0) && beta == ONE) {
        return Ok(());
    }

    for row in 0..n {
        let (start_col, end_col) = if upper { (row, n) } else { (0, row + 1) };
        for col in start_col..end_col {
            let update = if alpha == ZERO || k == 0 {
                ZERO
            } else if transposed {
                dot_columns(a.view(), row, b.view(), col, k)
                    + dot_columns(b.view(), row, a.view(), col, k)
            } else {
                dot_rows(a.view(), row, b.view(), col, k)
                    + dot_rows(b.view(), row, a.view(), col, k)
            };
            c[[row, col]] = if beta == ZERO {
                alpha * update
            } else {
                beta * c[[row, col]] + alpha * update
            };
        }
    }

    Ok(())
}

pub(crate) fn trmm(
    side_left: bool,
    upper: bool,
    transposed: bool,
    unit_diag: bool,
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    if a.nrows() != a.ncols() {
        return Err(Error::InvalidInput(
            "TRMM backend: triangular matrix must be square".to_string(),
        ));
    }
    let n = a.nrows();
    if (side_left && b.nrows() != n) || (!side_left && b.ncols() != n) {
        return Err(Error::InvalidInput(
            "TRMM backend: matrix dimensions are inconsistent".to_string(),
        ));
    }

    let mut out = Array2::<Real>::zeros(b.dim());
    if alpha == ZERO || b.is_empty() {
        return Ok(out);
    }

    let alpha_vec = F64x4::splat(alpha);
    if side_left {
        let m = b.nrows();
        let cols = b.ncols();
        for row in 0..m {
            let mut col = 0usize;
            while col + LANES <= cols {
                let mut acc = F64x4::splat(ZERO);
                for depth in 0..m {
                    let value =
                        triangular_entry(a.view(), row, depth, upper, transposed, unit_diag);
                    if value != ZERO {
                        acc += F64x4::splat(value) * load4(b.view(), depth, col);
                    }
                }
                store4(out.view_mut(), row, col, alpha_vec * acc);
                col += LANES;
            }
            while col < cols {
                let mut sum = ZERO;
                for depth in 0..m {
                    let value =
                        triangular_entry(a.view(), row, depth, upper, transposed, unit_diag);
                    if value != ZERO {
                        sum += value * b[[depth, col]];
                    }
                }
                out[[row, col]] = alpha * sum;
                col += 1;
            }
        }
    } else {
        let rows = b.nrows();
        for row in 0..rows {
            for col in 0..n {
                let mut sum = ZERO;
                for depth in 0..n {
                    let value =
                        triangular_entry(a.view(), depth, col, upper, transposed, unit_diag);
                    if value != ZERO {
                        sum += b[[row, depth]] * value;
                    }
                }
                out[[row, col]] = alpha * sum;
            }
        }
    }

    Ok(out)
}

pub(crate) fn gemv(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    x: &[Real],
    beta: Real,
    y: &mut [Real],
) -> Result<()> {
    let m = a.nrows();
    let n = a.ncols();
    if x.len() < n || y.len() < m {
        return Err(Error::InvalidInput(
            "DGEMV backend: vector dimensions are inconsistent".to_string(),
        ));
    }

    if m == 0 || ((alpha == ZERO || n == 0) && beta == ONE) {
        return Ok(());
    }

    if alpha == ZERO || n == 0 {
        scale_vector(&mut y[..m], beta);
        return Ok(());
    }

    for (row, y_value) in y.iter_mut().take(m).enumerate() {
        let sum = dot_row(a.view(), row, &x[..n]);
        *y_value = if beta == ZERO {
            alpha * sum
        } else {
            beta * *y_value + alpha * sum
        };
    }
    Ok(())
}

pub(crate) fn gemv_trans(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    x: &[Real],
    beta: Real,
    y: &mut [Real],
) -> Result<()> {
    let m = a.nrows();
    let n = a.ncols();
    if x.len() < m || y.len() < n {
        return Err(Error::InvalidInput(
            "DGEMV backend: vector dimensions are inconsistent".to_string(),
        ));
    }

    if n == 0 || ((alpha == ZERO || m == 0) && beta == ONE) {
        return Ok(());
    }

    scale_vector(&mut y[..n], beta);
    if alpha == ZERO || m == 0 {
        return Ok(());
    }

    for (row, &x_value) in x.iter().take(m).enumerate() {
        let scale = alpha * x_value;
        if scale != ZERO {
            axpy_row(scale, a.view(), row, &mut y[..n]);
        }
    }
    Ok(())
}

pub(crate) fn symv(
    upper: bool,
    alpha: Real,
    a: ArrayView2<'_, Real>,
    x: &[Real],
    beta: Real,
    y: &mut [Real],
) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n || x.len() < n || y.len() < n {
        return Err(Error::InvalidInput(
            "DSYMV backend: matrix and vector dimensions are inconsistent".to_string(),
        ));
    }

    if n == 0 || ((alpha == ZERO) && (beta == ONE)) {
        return Ok(());
    }

    scale_vector(&mut y[..n], beta);
    if alpha == ZERO {
        return Ok(());
    }

    if upper {
        for col in 0..n {
            let temp1 = alpha * x[col];
            let mut temp2 = ZERO;
            let mut row = 0usize;
            while row + LANES <= col {
                let values = load_column4(a.view(), row, col);
                let updated =
                    F64x4::from_slice(&y[row..row + LANES]) + F64x4::splat(temp1) * values;
                updated.copy_to_slice(&mut y[row..row + LANES]);
                for lane in 0..LANES {
                    temp2 += a[[row + lane, col]] * x[row + lane];
                }
                row += LANES;
            }
            while row < col {
                y[row] += temp1 * a[[row, col]];
                temp2 += a[[row, col]] * x[row];
                row += 1;
            }
            y[col] += temp1 * a[[col, col]] + alpha * temp2;
        }
    } else {
        for col in 0..n {
            let temp1 = alpha * x[col];
            let mut temp2 = ZERO;
            y[col] += temp1 * a[[col, col]];
            let mut row = col + 1;
            while row + LANES <= n {
                let values = load_column4(a.view(), row, col);
                let updated =
                    F64x4::from_slice(&y[row..row + LANES]) + F64x4::splat(temp1) * values;
                updated.copy_to_slice(&mut y[row..row + LANES]);
                for lane in 0..LANES {
                    temp2 += a[[row + lane, col]] * x[row + lane];
                }
                row += LANES;
            }
            while row < n {
                y[row] += temp1 * a[[row, col]];
                temp2 += a[[row, col]] * x[row];
                row += 1;
            }
            y[col] += alpha * temp2;
        }
    }

    Ok(())
}

pub(crate) fn dot_contiguous(lhs: &[Real], rhs: &[Real]) -> Real {
    debug_assert_eq!(lhs.len(), rhs.len());
    let mut sum = F64x4::splat(ZERO);
    let mut idx = 0usize;
    while idx + LANES <= lhs.len() {
        sum +=
            F64x4::from_slice(&lhs[idx..idx + LANES]) * F64x4::from_slice(&rhs[idx..idx + LANES]);
        idx += LANES;
    }
    let mut out = sum.reduce_sum();
    while idx < lhs.len() {
        out += lhs[idx] * rhs[idx];
        idx += 1;
    }
    out
}

fn scale_vector(values: &mut [Real], beta: Real) {
    if beta == ZERO {
        values.fill(ZERO);
        return;
    }
    if beta == ONE {
        return;
    }

    let beta_vec = F64x4::splat(beta);
    let mut idx = 0usize;
    while idx + LANES <= values.len() {
        let updated = beta_vec * F64x4::from_slice(&values[idx..idx + LANES]);
        updated.copy_to_slice(&mut values[idx..idx + LANES]);
        idx += LANES;
    }
    while idx < values.len() {
        values[idx] *= beta;
        idx += 1;
    }
}

fn dot_rows(
    a: ArrayView2<'_, Real>,
    row_a: usize,
    b: ArrayView2<'_, Real>,
    row_b: usize,
    len: usize,
) -> Real {
    let a_strides = a.strides();
    let b_strides = b.strides();
    unsafe {
        dot_strided(
            a.as_ptr().offset((row_a as isize) * a_strides[0]),
            a_strides[1],
            b.as_ptr().offset((row_b as isize) * b_strides[0]),
            b_strides[1],
            len,
        )
    }
}

fn dot_columns(
    a: ArrayView2<'_, Real>,
    col_a: usize,
    b: ArrayView2<'_, Real>,
    col_b: usize,
    len: usize,
) -> Real {
    let a_strides = a.strides();
    let b_strides = b.strides();
    unsafe {
        dot_strided(
            a.as_ptr().offset((col_a as isize) * a_strides[1]),
            a_strides[0],
            b.as_ptr().offset((col_b as isize) * b_strides[1]),
            b_strides[0],
            len,
        )
    }
}

unsafe fn dot_strided(
    lhs: *const Real,
    lhs_stride: isize,
    rhs: *const Real,
    rhs_stride: isize,
    len: usize,
) -> Real {
    if lhs_stride == 1 && rhs_stride == 1 {
        let lhs_slice = unsafe { std::slice::from_raw_parts(lhs, len) };
        let rhs_slice = unsafe { std::slice::from_raw_parts(rhs, len) };
        return dot_contiguous(lhs_slice, rhs_slice);
    }

    let mut sum = F64x4::splat(ZERO);
    let mut idx = 0usize;
    while idx + LANES <= len {
        let base = idx as isize;
        let lhs_values = F64x4::from_array(unsafe {
            [
                *lhs.offset(base * lhs_stride),
                *lhs.offset((base + 1) * lhs_stride),
                *lhs.offset((base + 2) * lhs_stride),
                *lhs.offset((base + 3) * lhs_stride),
            ]
        });
        let rhs_values = F64x4::from_array(unsafe {
            [
                *rhs.offset(base * rhs_stride),
                *rhs.offset((base + 1) * rhs_stride),
                *rhs.offset((base + 2) * rhs_stride),
                *rhs.offset((base + 3) * rhs_stride),
            ]
        });
        sum += lhs_values * rhs_values;
        idx += LANES;
    }

    let mut out = sum.reduce_sum();
    while idx < len {
        let offset = idx as isize;
        out += unsafe { *lhs.offset(offset * lhs_stride) * *rhs.offset(offset * rhs_stride) };
        idx += 1;
    }
    out
}

fn triangular_entry(
    matrix: ArrayView2<'_, Real>,
    row: usize,
    col: usize,
    upper: bool,
    transposed: bool,
    unit_diag: bool,
) -> Real {
    if row == col && unit_diag {
        return ONE;
    }

    let (src_row, src_col) = if transposed { (col, row) } else { (row, col) };
    if (upper && src_row <= src_col) || (!upper && src_row >= src_col) {
        matrix[[src_row, src_col]]
    } else {
        ZERO
    }
}

fn scale_matrix(mut matrix: ArrayViewMut2<'_, Real>, beta: Real) {
    if beta == ZERO {
        matrix.fill(ZERO);
    } else if beta != ONE {
        for value in matrix.iter_mut() {
            *value *= beta;
        }
    }
}

fn dot_row(a: ArrayView2<'_, Real>, row: usize, x: &[Real]) -> Real {
    let n = x.len();
    let row_stride = a.strides()[0];
    let col_stride = a.strides()[1];
    if col_stride == 1 {
        unsafe {
            let row_ptr = a.as_ptr().offset((row as isize) * row_stride);
            let row_slice = std::slice::from_raw_parts(row_ptr, n);
            return dot_contiguous(row_slice, x);
        }
    }

    let mut sum = F64x4::splat(ZERO);
    let mut col = 0usize;
    while col + LANES <= n {
        let values = F64x4::from_array([
            a[[row, col]],
            a[[row, col + 1]],
            a[[row, col + 2]],
            a[[row, col + 3]],
        ]);
        sum += values * F64x4::from_slice(&x[col..col + LANES]);
        col += LANES;
    }
    let mut out = sum.reduce_sum();
    while col < n {
        out += a[[row, col]] * x[col];
        col += 1;
    }
    out
}

fn axpy_row(alpha: Real, a: ArrayView2<'_, Real>, row: usize, y: &mut [Real]) {
    let n = y.len();
    let row_stride = a.strides()[0];
    let col_stride = a.strides()[1];
    let alpha_vec = F64x4::splat(alpha);
    if col_stride == 1 {
        unsafe {
            let row_ptr = a.as_ptr().offset((row as isize) * row_stride);
            let row_slice = std::slice::from_raw_parts(row_ptr, n);
            let mut col = 0usize;
            while col + LANES <= n {
                let updated = F64x4::from_slice(&y[col..col + LANES])
                    + alpha_vec * F64x4::from_slice(&row_slice[col..col + LANES]);
                updated.copy_to_slice(&mut y[col..col + LANES]);
                col += LANES;
            }
            while col < n {
                y[col] += alpha * row_slice[col];
                col += 1;
            }
        }
        return;
    }

    let mut col = 0usize;
    while col + LANES <= n {
        let values = F64x4::from_array([
            a[[row, col]],
            a[[row, col + 1]],
            a[[row, col + 2]],
            a[[row, col + 3]],
        ]);
        let updated = F64x4::from_slice(&y[col..col + LANES]) + alpha_vec * values;
        updated.copy_to_slice(&mut y[col..col + LANES]);
        col += LANES;
    }
    while col < n {
        y[col] += alpha * a[[row, col]];
        col += 1;
    }
}

fn load4(matrix: ArrayView2<'_, Real>, row: usize, col: usize) -> F64x4 {
    let row_stride = matrix.strides()[0];
    let col_stride = matrix.strides()[1];
    unsafe {
        let ptr = matrix
            .as_ptr()
            .offset((row as isize) * row_stride + (col as isize) * col_stride);
        if col_stride == 1 {
            F64x4::from_slice(std::slice::from_raw_parts(ptr, LANES))
        } else {
            F64x4::from_array([
                *ptr,
                *ptr.offset(col_stride),
                *ptr.offset(2 * col_stride),
                *ptr.offset(3 * col_stride),
            ])
        }
    }
}

fn load_column4(matrix: ArrayView2<'_, Real>, row: usize, col: usize) -> F64x4 {
    let row_stride = matrix.strides()[0];
    let col_stride = matrix.strides()[1];
    unsafe {
        let ptr = matrix
            .as_ptr()
            .offset((row as isize) * row_stride + (col as isize) * col_stride);
        if row_stride == 1 {
            F64x4::from_slice(std::slice::from_raw_parts(ptr, LANES))
        } else {
            F64x4::from_array([
                *ptr,
                *ptr.offset(row_stride),
                *ptr.offset(2 * row_stride),
                *ptr.offset(3 * row_stride),
            ])
        }
    }
}

fn store4(mut matrix: ArrayViewMut2<'_, Real>, row: usize, col: usize, values: F64x4) {
    let row_stride = matrix.strides()[0];
    let col_stride = matrix.strides()[1];
    unsafe {
        let ptr = matrix
            .as_mut_ptr()
            .offset((row as isize) * row_stride + (col as isize) * col_stride);
        if col_stride == 1 {
            values.copy_to_slice(std::slice::from_raw_parts_mut(ptr, LANES));
        } else {
            let lanes = values.to_array();
            *ptr = lanes[0];
            *ptr.offset(col_stride) = lanes[1];
            *ptr.offset(2 * col_stride) = lanes[2];
            *ptr.offset(3 * col_stride) = lanes[3];
        }
    }
}
