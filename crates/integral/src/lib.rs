#![feature(portable_simd)]

//! `integral` — native-Rust Gaussian integrals for quantum mechanics.
//!
//! This is the public, Layer-3 crate: basis/molecule description and the
//! one-electron integral drivers. It exposes overlap,
//! kinetic, nuclear-attraction, dipole, and spin-free scalar-relativistic pVp
//! ([`Basis::pvp`] / [`Basis::pvp_charges`]) integrals over contracted Cartesian
//! (and real-spherical) Gaussian shells, two ERI engines, geometric first
//! derivatives, and a one-electron **operator DSL** ([`Operator`] /
//! [`Basis::int1e`]) over polynomials in the position `r` and momentum `p = −i∇`
//! operators — adding a new 1e integral type is a single [`Operator`]
//! declaration, not an engine change.
//!
//! ## Quick start
//!
//! ```
//! use integral::{Basis, Shell};
//!
//! // A single normalized s function (one primitive) at the origin.
//! let s = Shell::new(0, [0.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap();
//! let basis = Basis::new(vec![s]);
//! let ovlp = basis.overlap();
//! assert_eq!(ovlp.len(), 1);
//! assert!((ovlp[0] - 1.0).abs() < 1e-12); // self-overlap of a normalized s = 1
//! ```
//!
//! ## Conventions
//!
//! - **Storage.** Dense `f64`, row-major. Square one-electron matrices are
//!   `nao × nao` with `nao = `[`Basis::nao_cart`]; dipole returns three such
//!   matrices `[x, y, z]`.
//! - **Cartesian or spherical.** Shells default to Cartesian, with components in
//!   [`crate::math::am`] ordering (e.g. `d`: `xx, xy, xz, yy, yz, zz`).
//!   [`Shell::new_spherical`] requests the `2l+1` real spherical-harmonic
//!   components instead (see [`ShellKind`]); a basis may mix the two.
//! - **Normalization.** Each primitive is scaled by the shell-level constant
//!   `N(α, l)` (see [`Shell::primitive_coeff`]) and the user-supplied
//!   contraction coefficients. The Cartesian convention normalizes each
//!   **monomial** so that the stretched component `x^l` has unit self-overlap
//!   (`cart_norm`); off-axis components such as `d_xy` therefore have a smaller
//!   self-overlap. (This differs from the *solid-harmonic* Cartesian
//!   normalization by a single scalar per shell — `1` for `s`/`p`; the relative
//!   pattern of components is the same in both.)
//! - **Units.** Atomic units (bohr) throughout.
//!
//! The C ABI lives in the separate `integral-sys` crate.

#![forbid(unsafe_code)]

pub mod coulomb;
pub mod engine;
pub mod magnetic;
pub mod math;
pub mod relativistic;
#[allow(unreachable_pub, clippy::needless_borrow, rust_2018_idioms)]
pub mod tblite;

mod cd;
mod df;
mod ecp;
mod eri_builder;
mod grad;
mod grid;
mod hess;
mod integrals;
mod multipole;
mod operator;
#[path = "periodic/fourier_nuclear.rs"]
pub mod fourier;
pub mod scoped;
mod shell;
mod shell_rotation;
pub use shell_rotation::{shell_rotation, tblite_shell_rotation};
mod spherical;
mod time;

use std::fmt;

pub use cd::{
    pair_count, pair_index, CholeskyEri, CholeskyEriError, CholeskyEriOptions, CholeskyEriStats,
    CholeskyMemoryModel,
};
pub use df::{
    Bra3cFill, DensityFitCertificate, DensityFittingPassDiagnostics, DensityFittingScreeningStats,
    DensityFittingStoredState, DensityFittingStreamingDiagnostics, DensityFittingStreamingState,
    Eri3cBuilder, HermiteAxis, HermiteClassWork, HermiteJ, MetricCholeskySnapshot, MetricFactor,
    MetricInversePredictorSnapshot, MetricRegularization, MetricSolve, RiNearFarPassDiagnostics,
    RiNearFarPlan, RiReplayCache, RiStreamingTopology, RijPredictorSnapshot, RijStorageCertificate,
    RijStoragePrecision, StoredRijTensor,
};
pub use ecp::spin_orbit::angular_momentum_imaginary;
pub use ecp::{Ecp, EcpPrimitive, MAX_ECP_GRAD_L};
pub use eri_builder::{
    BraPairFill, CoulombDirectScfStats, CoulombS8Cache, CoulombS8CachePlan,
    CoulombS8ExceptionPolicy, CoulombS8Fingerprint, CoulombS8LayoutKey, CoulombS8PairDesc,
    CoulombS8QIndexKind, CoulombScreeningStats, EriBuilder, ExchangeIntegralPlan,
    ExchangeScreeningStats, ExchangeWork, PackedRshEri,
};
pub use grad::{
    BraGradient1e, DirectJEnergyGradientStats, DirectJGrad, DirectJGradWorker,
    DirectJGradientStats, ExchangeGradientOutput, Gradient1e, GradientEri, GradientRect,
    HcoreGradientScreeningStats, RijFirstDerivative, RijGrad, MAX_GRAD_L,
};
pub use grid::{
    BlockColumns, BlockScratch, BlockWork, GridCoulombPotential, GridExchangeBlock,
    GridExchangePlan, GridForcePlan, PairEstimate,
};
pub use hess::cubic;
pub use hess::{HessianContract, MAX_HESS_L};
pub use integrals::{
    select_engine, shell_pair_screening_radius, Engine, EriKernel, GaussianLocalPotential,
    RiPairBoundStats, ScreeningStats,
};
pub use multipole::{CartesianCoulombTensor, CartesianMomentLayout};
pub use operator::{Factor, Operator, OperatorMatrix, Term};
pub use shell::{Basis, Shell, ShellKind};
pub use spherical::shell_transform_ref;

/// Errors returned when constructing or using a [`Shell`] / [`Basis`].
#[derive(Debug, Clone, PartialEq)]
pub enum IntegralError {
    /// A shell's exponent and coefficient vectors had different lengths.
    MismatchedContraction {
        exponents: usize,
        coefficients: usize,
    },
    /// A shell's angular momentum exceeds the engine's supported maximum.
    AngularMomentumTooHigh { l: usize, max: usize },
    /// A shell was constructed with no primitives.
    EmptyContraction,
    /// A geometric-derivative build was requested for a shell whose angular
    /// momentum exceeds the gradient maximum. The center-derivative relation
    /// raises the differentiated shell to `l + 1`, so gradients require
    /// `l ≤ MAX_L − 1` to keep the raised shell inside the engines' validated
    /// `MAX_L` range.
    AngularMomentumTooHighForGradient { l: usize, max: usize },
    /// A second geometric derivative requires a shell raise by two.
    AngularMomentumTooHighForHessian { l: usize, max: usize },
    /// A center that must coincide with a basis atom ([`Basis::atoms`]) does
    /// not. Two builders return this:
    ///
    /// - [`Basis::nuclear_grad`]: a point charge's center is not a basis atom
    ///   (the Hellmann–Feynman term is placed on the charge's atom, so each
    ///   charge must sit on a basis center — the physical molecular case).
    /// - [`Basis::eri_3c_grad_contract`]: the auxiliary basis's atom list
    ///   differs from the orbital basis's (`aux.atoms() != self.atoms()`);
    ///   `center` is the first non-shared (or out-of-order) atom. This doubles
    ///   as the DF-gradient atom-mismatch error because the enum is exhaustive
    ///   (not `#[non_exhaustive]`), so adding a variant would be a breaking
    ///   change.
    ChargeNotOnAtom { center: [f64; 3] },
    /// A density-contracted build was given a coefficient slice of the wrong
    /// length: `nao²` for [`Basis::coulomb_matrix`] /
    /// [`Basis::coulomb_matrix_screened`] /
    /// [`Basis::density_fitted_coulomb_matrix`] /
    /// [`Basis::density_fitted_coulomb_matrix_screened`], `nao⁴` for
    /// [`Basis::eri_grad_contract`], `nao²·naux` for
    /// [`Basis::eri_3c_grad_contract`], `naux²` for
    /// [`Basis::eri_2c_grad_contract`].
    GammaLengthMismatch { expected: usize, got: usize },
    /// An auxiliary Coulomb metric was not positive definite enough for the
    /// Cholesky solve used by [`Basis::density_fitted_coulomb_matrix`].
    MetricNotPositiveDefinite { pivot: usize, value: f64 },
    /// A conservative RI shell-pair Schwarz factor could not be established.
    ///
    /// [`Basis::ri_primitive_triangle_schwarz_pair_bounds`] promises a finite
    /// upper bound for every canonical shell pair; a nonfinite factor would
    /// silently disable the direct-SCF prescreen for that pair.
    RiPairBoundNonFinite {
        /// Orbital bra shell.
        ish: usize,
        /// Orbital ket shell.
        jsh: usize,
        /// Computed factor.
        value: f64,
    },
    /// A one-electron operator-DSL build ([`Basis::int1e`]) was requested for a
    /// shell whose angular momentum is too high for the operator's degree. The
    /// DSL folds the operator onto the ket, raising it to `l + degree`, which
    /// must stay inside the engines' validated `MAX_L`; so a degree-`d` operator
    /// requires every shell to have `l ≤ MAX_L − d`.
    OperatorMomentumTooHigh { l: usize, degree: usize, max: usize },
    /// A canonical `s8` Coulomb index, descriptor field, or byte count would
    /// overflow the machine word (or its `u32` storage) for this basis. The
    /// dimensions involved are not chemically realizable on a 64-bit target, but
    /// a public API that publishes exact byte accounts must not wrap silently.
    CoulombS8SizeOverflow {
        /// Which quantity overflowed.
        what: &'static str,
        /// The value that could not be represented.
        value: usize,
    },
    /// A direct device RI-J predictor payload or descriptor offset cannot fit
    /// its published 31-bit word indexing format.
    RijPredictorSizeOverflow {
        /// Which predictor quantity overflowed.
        what: &'static str,
        /// The value that could not be represented.
        value: usize,
    },
    /// An `s8` cache or plan was presented to a builder it was not derived from.
    /// Pair count and packed length alone do not identify a basis: another
    /// geometry, basis, kernel, engine, screening threshold, or Schwarz
    /// generation with the same pair topology would otherwise be accepted.
    CoulombS8IdentityMismatch {
        /// Which component of the identity key disagreed.
        what: &'static str,
    },
    /// An RI-J replay cache was presented to a different three-center builder.
    RijReplayIdentityMismatch {
        /// Which component of the identity key disagreed.
        what: &'static str,
    },
    /// A stored `s8` integral did not survive the `f64 → f32` cast as a finite
    /// value. Rust's cast yields infinity on overflow, which would make the
    /// storage certificate vacuous rather than merely loose.
    CoulombS8NonFiniteStorage {
        /// Canonical bra shell-pair row.
        p: usize,
        /// Canonical ket shell-pair row.
        q: usize,
        /// The offending `f64` value.
        value: f64,
    },
}

impl fmt::Display for IntegralError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IntegralError::MismatchedContraction {
                exponents,
                coefficients,
            } => write!(
                f,
                "contraction length mismatch: {exponents} exponents but {coefficients} coefficients"
            ),
            IntegralError::AngularMomentumTooHigh { l, max } => {
                write!(f, "angular momentum l={l} exceeds supported maximum {max}")
            }
            IntegralError::EmptyContraction => write!(f, "shell has no primitives"),
            IntegralError::AngularMomentumTooHighForGradient { l, max } => write!(
                f,
                "angular momentum l={l} exceeds the gradient maximum {max} \
                 (the derivative raises the shell to l+1)"
            ),
            IntegralError::AngularMomentumTooHighForHessian { l, max } => write!(
                f,
                "angular momentum l={l} exceeds the Hessian maximum {max} \
                 (the second derivative raises the shell to l+2)"
            ),
            IntegralError::ChargeNotOnAtom { center } => write!(
                f,
                "gradient center {center:?} is not a basis atom (point charge \
                 off-atom, or aux/orbital basis atom-list mismatch)"
            ),
            IntegralError::GammaLengthMismatch { expected, got } => write!(
                f,
                "density coefficient array has {got} elements, expected {expected}"
            ),
            IntegralError::MetricNotPositiveDefinite { pivot, value } => write!(
                f,
                "auxiliary Coulomb metric is not positive definite at pivot {pivot}: {value}"
            ),
            IntegralError::RiPairBoundNonFinite { ish, jsh, value } => write!(
                f,
                "RI shell-pair Schwarz factor ({ish},{jsh}) is not finite: {value}"
            ),
            IntegralError::OperatorMomentumTooHigh { l, degree, max } => write!(
                f,
                "angular momentum l={l} is too high for a degree-{degree} operator \
                 (the operator raises the ket to l+{degree}, which must stay ≤ {max})"
            ),
            IntegralError::CoulombS8SizeOverflow { what, value } => write!(
                f,
                "s8 Coulomb store quantity `{what}` overflowed at {value}"
            ),
            IntegralError::RijPredictorSizeOverflow { what, value } => {
                write!(f, "RI-J predictor quantity `{what}` overflowed at {value}")
            }
            IntegralError::CoulombS8IdentityMismatch { what } => write!(
                f,
                "s8 Coulomb plan/cache does not belong to this builder: {what} differs"
            ),
            IntegralError::RijReplayIdentityMismatch { what } => write!(
                f,
                "RI-J replay cache does not belong to this builder: {what} differs"
            ),
            IntegralError::CoulombS8NonFiniteStorage { p, q, value } => write!(
                f,
                "s8 Coulomb block ({p}, {q}) holds {value:e}, which does not cast to a \
                 finite binary32 value"
            ),
        }
    }
}

impl std::error::Error for IntegralError {}

/// Rejected pair-contract input or an arithmetic range overflow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairError(pub(crate) String);

impl fmt::Display for PairError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for PairError {}
