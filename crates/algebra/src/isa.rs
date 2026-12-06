//! Process-wide CPU instruction level for the hot non-GEMM kernels.
//!
//! The default build targets baseline x86-64, where `mul_add` lowers to a libm
//! `fma` call. Hot kernels are therefore written once as an `#[inline(always)]`
//! body and instantiated twice: a plain instance (the explicit algorithm for
//! CPUs without AVX2+FMA) and a `#[target_feature(enable = "avx2,fma")]`
//! instance. [`cpu_isa`] decides once per process which one runs; every kernel
//! and every result diagnostic reads the same answer.
//!
//! The implementation selects AVX2 and FMA when supported on x86-64.

#[allow(unused_imports)]
use crate::Madd;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

/// Instruction level selected for the hot CPU kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuIsa {
    /// Plain codegen for the compile target (native FMA on aarch64).
    Baseline,
    /// x86-64 with AVX2 and FMA enabled through `#[target_feature]`.
    Avx2Fma,
}

impl CpuIsa {
    /// Stable lowercase instruction-level name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Avx2Fma => "avx2",
        }
    }
}

/// Whether this CPU supports the AVX2+FMA instantiation.
pub fn hardware_has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Resolve the requested level against hardware capabilities.
pub fn resolve_cpu_isa(request: Option<&str>, hardware_avx2_fma: bool) -> Result<CpuIsa, String> {
    match request.map(str::trim) {
        None | Some("") | Some("auto") => Ok(if hardware_avx2_fma {
            CpuIsa::Avx2Fma
        } else {
            CpuIsa::Baseline
        }),
        Some("baseline") => Ok(CpuIsa::Baseline),
        Some("avx2") if hardware_avx2_fma => Ok(CpuIsa::Avx2Fma),
        Some("avx2") => Err("the requested AVX2 backend requires both AVX2 and FMA".to_string()),
        Some(other) => Err(format!("unknown CPU instruction level {other:?}")),
    }
}

const OVERRIDE_NONE: u8 = 0;
const OVERRIDE_BASELINE: u8 = 1;
const OVERRIDE_AVX2: u8 = 2;
static OVERRIDE: AtomicU8 = AtomicU8::new(OVERRIDE_NONE);

fn process_isa() -> CpuIsa {
    static LEVEL: OnceLock<CpuIsa> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let request = crate::development::var("QC_CPU_ISA").ok();
        resolve_cpu_isa(request.as_deref(), hardware_has_avx2_fma())
            .unwrap_or_else(|message| panic!("{message}"))
    })
}

/// The instruction level every hot kernel uses in this process.
#[inline]
pub fn cpu_isa() -> CpuIsa {
    match OVERRIDE.load(Ordering::Relaxed) {
        OVERRIDE_BASELINE => CpuIsa::Baseline,
        OVERRIDE_AVX2 => CpuIsa::Avx2Fma,
        _ => process_isa(),
    }
}

/// Test hook: force a level for subsequent kernel calls, `None` to restore the
/// process level. Forcing `Avx2Fma` on a CPU without it panics. Callers must
/// serialise users of this global (tests run it under a mutex).
#[doc(hidden)]
pub fn set_cpu_isa_override(level: Option<CpuIsa>) {
    let code = match level {
        None => OVERRIDE_NONE,
        Some(CpuIsa::Baseline) => OVERRIDE_BASELINE,
        Some(CpuIsa::Avx2Fma) => {
            assert!(
                hardware_has_avx2_fma(),
                "cannot force avx2 on a CPU without AVX2+FMA"
            );
            OVERRIDE_AVX2
        }
    };
    OVERRIDE.store(code, Ordering::Relaxed);
}

/// Run `body` as an instance compiled for `isa`.
///
/// `body` must be a closure marked `#[inline(always)]` that only calls
/// `#[inline(always)]` kernels, so the feature-enabled instance contains the
/// hot code (code reached through a non-inlined call keeps baseline codegen).
/// Use at the boundary of a coarse unit of work.
#[inline(always)]
pub fn dispatch<R>(body: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    if cpu_isa() == CpuIsa::Avx2Fma {
        // SAFETY: `Avx2Fma` is only produced when both features are detected.
        return unsafe { run_avx2_fma(body) };
    }
    body()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_avx2_fma<R, F: FnOnce() -> R>(body: F) -> R {
    body()
}

/// `out[i] = a[i].madd(b[i], out[i])` over the shortest common prefix, in
/// portable SIMD. Elementwise fused, so bitwise equal to the scalar loop; the
/// explicit vectors matter because closure-captured slices lose `noalias` and
/// LLVM otherwise leaves such loops scalar. Inline it into a dispatched body.
#[inline(always)]
pub fn fma_rows(out: &mut [f64], a: &[f64], b: &[f64]) {
    use std::simd::Simd;
    const LANES: usize = 4;
    let n = out.len().min(a.len()).min(b.len());
    let (out, a, b) = (&mut out[..n], &a[..n], &b[..n]);
    let mut out_chunks = out.chunks_exact_mut(LANES);
    let mut a_chunks = a.chunks_exact(LANES);
    let mut b_chunks = b.chunks_exact(LANES);
    for ((o, x), y) in (&mut out_chunks).zip(&mut a_chunks).zip(&mut b_chunks) {
        Simd::<f64, LANES>::from_slice(x)
            .madd(Simd::from_slice(y), Simd::from_slice(o))
            .copy_to_slice(o);
    }
    for ((o, &x), &y) in out_chunks
        .into_remainder()
        .iter_mut()
        .zip(a_chunks.remainder())
        .zip(b_chunks.remainder())
    {
        *o = x.madd(y, *o);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn env_override_resolution() {
        assert_eq!(resolve_cpu_isa(None, true), Ok(CpuIsa::Avx2Fma));
        assert_eq!(resolve_cpu_isa(Some("auto"), false), Ok(CpuIsa::Baseline));
        assert_eq!(
            resolve_cpu_isa(Some("baseline"), true),
            Ok(CpuIsa::Baseline)
        );
        assert_eq!(resolve_cpu_isa(Some("avx2"), true), Ok(CpuIsa::Avx2Fma));
        assert!(resolve_cpu_isa(Some("avx2"), false).is_err());
        assert!(resolve_cpu_isa(Some("sse9"), true).is_err());
    }

    #[test]
    fn override_changes_level() {
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_cpu_isa_override(Some(CpuIsa::Baseline));
        assert_eq!(cpu_isa(), CpuIsa::Baseline);
        set_cpu_isa_override(None);
        let expected = if hardware_has_avx2_fma() && std::env::var("QC_CPU_ISA").is_err() {
            CpuIsa::Avx2Fma
        } else {
            cpu_isa()
        };
        assert_eq!(cpu_isa(), expected);
    }

    #[test]
    fn exp_levels_agree() {
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !hardware_has_avx2_fma() {
            eprintln!("skip exp_levels_agree: no AVX2+FMA on this CPU");
            return;
        }
        let input: Vec<f64> = (0..4099)
            .map(|i| (i as f64 - 2000.0) * 0.0371 + (i % 7) as f64 * 1.0e-3)
            .chain([-800.0, 800.0, -0.0, 0.0])
            .collect();
        let mut base = vec![0.0; input.len()];
        let mut fast = vec![0.0; input.len()];
        set_cpu_isa_override(Some(CpuIsa::Baseline));
        crate::blas::exp_f64_slice(&input, &mut base).unwrap();
        set_cpu_isa_override(Some(CpuIsa::Avx2Fma));
        crate::blas::exp_f64_slice(&input, &mut fast).unwrap();
        set_cpu_isa_override(None);
        for (i, (a, b)) in base.iter().zip(&fast).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "exp bits differ at {i}");
        }
    }

    #[test]
    fn fma_rows_matches_scalar() {
        for n in [0, 1, 3, 4, 5, 17] {
            let a: Vec<f64> = (0..n).map(|i| 0.37 * i as f64 - 1.1).collect();
            let b: Vec<f64> = (0..n).map(|i| 1.0 / (i as f64 + 1.3)).collect();
            let mut fast: Vec<f64> = (0..n).map(|i| i as f64 * 0.01).collect();
            let mut slow = fast.clone();
            fma_rows(&mut fast, &a, &b);
            for i in 0..n {
                slow[i] = a[i].madd(b[i], slow[i]);
            }
            assert_eq!(fast, slow);
        }
    }
}
