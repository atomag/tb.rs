// This file is part of ctb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Pair damping formulas translated from simple-dftd3 v1.2.1 for
// rational/zero/mzero/optimized-power and tagged v1.6.0 for CSO/Z.
//
// Every damping family is reduced to species-pair constants, built once per call into a
// tiny `nspecies x nspecies` table, plus a minimal per-distance kernel. The algebra of each
// kernel (single batched reciprocal, shared powers) was verified against the original
// expressions with SymPy (`sympy_d3_cpu.py`).

use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::Array2;

use super::damping::{
    D3CsoParameters, D3DampingParameters, D3ModifiedZeroParameters, D3OptimizedPowerParameters,
    D3ZParameters, D3ZeroParameters,
};
use super::model::{AtomicC6, D3Model, PARALLEL_MIN_ATOMS};
use super::ncoord::add_molecular_sigma;
use super::D3Parameters;

#[derive(Debug, Clone, Copy)]
struct PairTerms {
    /// Pair energy is `-C6 * energy_factor` after symmetric accounting.
    energy_factor: Real,
    /// Cartesian pair gradient is `-C6 * gradient_factor * r_vec`.
    gradient_factor: Real,
    /// Derivative of the complete pair energy with respect to C6.
    c6_derivative: Real,
}

impl PairTerms {
    #[inline(always)]
    fn linear(energy_factor: Real, gradient_factor: Real) -> Self {
        Self {
            energy_factor,
            gradient_factor,
            c6_derivative: -energy_factor,
        }
    }
}

/// Species-pair table plus damping constants. `pair` is `species_i * nspecies + species_j`
/// for atoms `i >= j`.
trait PairKernel: Sync {
    fn active(&self) -> bool;

    fn terms(&self, pair: usize, distance_squared: Real, c6: Real) -> PairTerms;
}

trait PairDamping: Copy {
    type Kernel: PairKernel;

    fn kernel(self, model: &D3Model) -> Self::Kernel;
}

fn species_table<T>(model: &D3Model, f: impl Fn(usize) -> T) -> Vec<T> {
    (0..model.nspecies * model.nspecies).map(f).collect()
}

/// `x^exponent` with a repeated-multiplication fast path for small integer exponents.
#[derive(Debug, Clone, Copy)]
enum Power {
    Integer(i32),
    General(Real),
}

impl Power {
    fn new(exponent: Real) -> Self {
        if exponent.fract() == 0.0 && exponent.abs() <= 128.0 {
            Self::Integer(exponent as i32)
        } else {
            Self::General(exponent)
        }
    }

    #[inline(always)]
    fn apply(self, x: Real) -> Real {
        match self {
            Self::Integer(n) => x.powi(n),
            Self::General(e) => x.powf(e),
        }
    }
}

/// `(r^2)^(exponent / 2) = r^exponent` from the squared distance without a square root
/// whenever `exponent` is an even integer.
#[derive(Debug, Clone, Copy)]
enum SquarePower {
    Half(i32),
    Odd(i32),
    General(Real),
}

impl SquarePower {
    fn new(exponent: Real) -> Self {
        let half = 0.5 * exponent;
        if half.fract() == 0.0 && half.abs() <= 64.0 {
            Self::Half(half as i32)
        } else if exponent.fract() == 0.0 && exponent.abs() <= 128.0 {
            Self::Odd(exponent as i32)
        } else {
            Self::General(half)
        }
    }

    #[inline(always)]
    fn apply(self, square: Real) -> Real {
        match self {
            Self::Half(n) => square.powi(n),
            Self::Odd(n) => square.sqrt().powi(n),
            Self::General(h) => square.powf(h),
        }
    }
}

// ---------------------------------------------------------------- rational (BJ)

#[derive(Debug, Clone, Copy)]
struct BjPair {
    r0_6: Real,
    r0_8: Real,
    /// `s8 * ratio` and `8 * s8 * ratio`.
    s8_ratio: Real,
    eight_s8_ratio: Real,
}

struct BjKernel {
    s6: Real,
    six_s6: Real,
    active: bool,
    table: Vec<BjPair>,
}

impl PairDamping for D3Parameters {
    type Kernel = BjKernel;

    fn kernel(self, model: &D3Model) -> BjKernel {
        BjKernel {
            s6: self.s6,
            six_s6: 6.0 * self.s6,
            active: self.s6.abs() >= Real::EPSILON || self.s8.abs() >= Real::EPSILON,
            table: species_table(model, |k| {
                let ratio = model.species_r4r2_ratio[k];
                let radius = self.a1 * model.species_r4r2_sqrt[k] + self.a2;
                let s8_ratio = self.s8 * ratio;
                BjPair {
                    r0_6: radius.powi(6),
                    r0_8: radius.powi(8),
                    s8_ratio,
                    eight_s8_ratio: 8.0 * s8_ratio,
                }
            }),
        }
    }
}

impl PairKernel for BjKernel {
    #[inline(always)]
    fn active(&self) -> bool {
        self.active
    }

    /// One division: `1/d6 = d8 / (d6 d8)`, `1/d8 = d6 / (d6 d8)`;
    /// `G = -r^4 (6 s6 inv6^2 + 8 s8 ratio r^2 inv8^2)`.
    #[inline(always)]
    fn terms(&self, pair: usize, r2: Real, _c6: Real) -> PairTerms {
        let p = &self.table[pair];
        let r4 = r2 * r2;
        let d6 = r4 * r2 + p.r0_6;
        let d8 = r4 * r4 + p.r0_8;
        let inverse_product = 1.0 / (d6 * d8);
        let inverse_6 = d8 * inverse_product;
        let inverse_8 = d6 * inverse_product;
        let energy = self.s6 * inverse_6 + p.s8_ratio * inverse_8;
        let gradient = -r4
            * (self.six_s6 * (inverse_6 * inverse_6)
                + (p.eight_s8_ratio * r2) * (inverse_8 * inverse_8));
        PairTerms::linear(energy, gradient)
    }
}

// ---------------------------------------------------------------- zero

#[derive(Debug, Clone, Copy)]
struct ZeroPair {
    radius_6_squared: Real,
    radius_8_squared: Real,
    s8_ratio: Real,
}

struct ZeroKernel {
    s6: Real,
    alpha: Real,
    power_6: SquarePower,
    power_8: SquarePower,
    /// `p8 = p6 * k * (rs8 R / r)^2` with `k = (rs8 / rs6)^alp` replaces a second pow.
    reuse_power: Option<Real>,
    active: bool,
    table: Vec<ZeroPair>,
}

impl PairDamping for D3ZeroParameters {
    type Kernel = ZeroKernel;

    fn kernel(self, model: &D3Model) -> ZeroKernel {
        let k = (self.rs8 / self.rs6).powf(self.alp);
        let reuse = (self.rs6 > 0.0 && self.rs8 > 0.0 && k.is_finite() && k > 0.0).then_some(k);
        ZeroKernel {
            s6: self.s6,
            alpha: self.alp,
            power_6: SquarePower::new(self.alp),
            power_8: SquarePower::new(self.alp + 2.0),
            reuse_power: reuse,
            active: self.s6.abs() >= Real::EPSILON || self.s8.abs() >= Real::EPSILON,
            table: species_table(model, |k| {
                let radius = model.species_vdw_radii[k];
                let x6 = self.rs6 * radius;
                let x8 = self.rs8 * radius;
                ZeroPair {
                    radius_6_squared: x6 * x6,
                    radius_8_squared: x8 * x8,
                    s8_ratio: self.s8 * model.species_r4r2_ratio[k],
                }
            }),
        }
    }
}

impl PairKernel for ZeroKernel {
    #[inline(always)]
    fn active(&self) -> bool {
        self.active
    }

    #[inline(always)]
    fn terms(&self, pair: usize, r2: Real, _c6: Real) -> PairTerms {
        let p = &self.table[pair];
        let inverse_r2 = 1.0 / r2;
        let scaled_8 = p.radius_8_squared * inverse_r2;
        let power_6 = self.power_6.apply(p.radius_6_squared * inverse_r2);
        let power_8 = match self.reuse_power {
            Some(k) => power_6 * k * scaled_8,
            None => self.power_8.apply(scaled_8),
        };
        let exponent_8 = self.alpha + 2.0;
        let denominator_6 = 1.0 + 6.0 * power_6;
        let denominator_8 = 1.0 + 6.0 * power_8;
        let inverse_product = 1.0 / (denominator_6 * denominator_8);
        let damping_6 = denominator_8 * inverse_product;
        let damping_8 = denominator_6 * inverse_product;
        let inverse_r4 = inverse_r2 * inverse_r2;
        let inverse_r6 = inverse_r4 * inverse_r2;
        let inverse_r8 = inverse_r4 * inverse_r4;
        let energy = inverse_r6 * (self.s6 * damping_6 + p.s8_ratio * damping_8 * inverse_r2);
        let gradient =
            6.0 * self.s6 * inverse_r8 * damping_6 * (self.alpha * power_6 * damping_6 - 1.0)
                + p.s8_ratio
                    * (inverse_r8 * inverse_r2)
                    * damping_8
                    * (6.0 * exponent_8 * power_8 * damping_8 - 8.0);
        PairTerms::linear(energy, gradient)
    }
}

// ---------------------------------------------------------------- modified zero

#[derive(Debug, Clone, Copy)]
struct ModifiedZeroPair {
    inverse_scale_6: Real,
    inverse_scale_8: Real,
    offset: Real,
    tilt_6: Real,
    tilt_8: Real,
    s8_ratio: Real,
}

struct ModifiedZeroKernel {
    s6: Real,
    alpha: Real,
    power_6: Power,
    power_8: Power,
    active: bool,
    table: Vec<ModifiedZeroPair>,
}

impl PairDamping for D3ModifiedZeroParameters {
    type Kernel = ModifiedZeroKernel;

    fn kernel(self, model: &D3Model) -> ModifiedZeroKernel {
        ModifiedZeroKernel {
            s6: self.s6,
            alpha: self.alp,
            power_6: Power::new(-self.alp),
            power_8: Power::new(-(self.alp + 2.0)),
            active: self.s6.abs() >= Real::EPSILON || self.s8.abs() >= Real::EPSILON,
            table: species_table(model, |k| {
                let radius = model.species_vdw_radii[k];
                ModifiedZeroPair {
                    inverse_scale_6: 1.0 / (self.rs6 * radius),
                    inverse_scale_8: 1.0 / (self.rs8 * radius),
                    offset: self.bet * radius,
                    tilt_6: self.rs6 * self.bet * radius * radius,
                    tilt_8: self.rs8 * self.bet * radius * radius,
                    s8_ratio: self.s8 * model.species_r4r2_ratio[k],
                }
            }),
        }
    }
}

impl PairKernel for ModifiedZeroKernel {
    #[inline(always)]
    fn active(&self) -> bool {
        self.active
    }

    #[inline(always)]
    fn terms(&self, pair: usize, r2: Real, _c6: Real) -> PairTerms {
        let p = &self.table[pair];
        let inverse_r2 = 1.0 / r2;
        let distance = r2.sqrt();
        let exponent_8 = self.alpha + 2.0;
        let power_6 = self.power_6.apply(distance * p.inverse_scale_6 + p.offset);
        let power_8 = self.power_8.apply(distance * p.inverse_scale_8 + p.offset);
        let denominator_6 = 1.0 + 6.0 * power_6;
        let denominator_8 = 1.0 + 6.0 * power_8;
        let inverse_product = 1.0 / (denominator_6 * denominator_8);
        let damping_6 = denominator_8 * inverse_product;
        let damping_8 = denominator_6 * inverse_product;
        let chain_6 = r2 + p.tilt_6 * distance;
        let chain_8 = r2 + p.tilt_8 * distance;
        let inverse_chain = 1.0 / (chain_6 * chain_8);
        let derivative_6 = -6.0 * damping_6 * inverse_r2
            + 6.0 * self.alpha * power_6 * damping_6 * damping_6 * (chain_8 * inverse_chain);
        let derivative_8 = -8.0 * damping_8 * inverse_r2
            + 6.0 * exponent_8 * power_8 * damping_8 * damping_8 * (chain_6 * inverse_chain);
        let inverse_r6 = inverse_r2 * inverse_r2 * inverse_r2;
        let energy = inverse_r6 * (self.s6 * damping_6 + p.s8_ratio * damping_8 * inverse_r2);
        let gradient =
            inverse_r6 * (self.s6 * derivative_6 + p.s8_ratio * derivative_8 * inverse_r2);
        PairTerms::linear(energy, gradient)
    }
}

// ---------------------------------------------------------------- optimized power

#[derive(Debug, Clone, Copy)]
struct OptimizedPowerPair {
    damping_6: Real,
    damping_8: Real,
    s8_ratio: Real,
}

struct OptimizedPowerKernel {
    s6: Real,
    beta: Real,
    radial_power: SquarePower,
    active: bool,
    table: Vec<OptimizedPowerPair>,
}

impl PairDamping for D3OptimizedPowerParameters {
    type Kernel = OptimizedPowerKernel;

    fn kernel(self, model: &D3Model) -> OptimizedPowerKernel {
        OptimizedPowerKernel {
            s6: self.s6,
            beta: self.bet,
            radial_power: SquarePower::new(self.bet),
            active: self.s6.abs() >= Real::EPSILON || self.s8.abs() >= Real::EPSILON,
            table: species_table(model, |k| {
                let radius = self.a1 * model.species_r4r2_sqrt[k] + self.a2;
                let power = radius.powf(self.bet);
                OptimizedPowerPair {
                    damping_6: power * radius.powi(6),
                    damping_8: power * radius.powi(8),
                    s8_ratio: self.s8 * model.species_r4r2_ratio[k],
                }
            }),
        }
    }
}

impl PairKernel for OptimizedPowerKernel {
    #[inline(always)]
    fn active(&self) -> bool {
        self.active
    }

    /// One division for `1/d6`, `1/d8` and `1/(rp r^2)` together.
    #[inline(always)]
    fn terms(&self, pair: usize, r2: Real, _c6: Real) -> PairTerms {
        let p = &self.table[pair];
        let radial_power = self.radial_power.apply(r2);
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let r8 = r4 * r4;
        let d6 = radial_power * r6 + p.damping_6;
        let d8 = radial_power * r8 + p.damping_8;
        let scaled = radial_power * r2;
        let reciprocal = 1.0 / (scaled * d6 * d8);
        let inverse_product = scaled * reciprocal;
        let inverse_scaled = d6 * d8 * reciprocal;
        let inverse_6 = radial_power * d8 * inverse_product;
        let inverse_8 = radial_power * d6 * inverse_product;
        let energy = self.s6 * inverse_6 + p.s8_ratio * inverse_8;
        let gradient = self.s6
            * (inverse_6 * inverse_6)
            * (-6.0 * r4 + self.beta * p.damping_6 * inverse_scaled)
            + p.s8_ratio
                * (inverse_8 * inverse_8)
                * (-8.0 * r6 + self.beta * p.damping_8 * inverse_scaled);
        PairTerms::linear(energy, gradient)
    }
}

// ---------------------------------------------------------------- CSO

#[derive(Debug, Clone, Copy)]
struct CsoPair {
    /// `a2 * sqrt(ratio)`.
    sigmoid_center: Real,
    r0_6: Real,
}

struct CsoKernel {
    s6: Real,
    a1: Real,
    active: bool,
    table: Vec<CsoPair>,
}

impl PairDamping for D3CsoParameters {
    type Kernel = CsoKernel;

    fn kernel(self, model: &D3Model) -> CsoKernel {
        CsoKernel {
            s6: self.s6,
            a1: self.a1,
            active: self.s6.abs() >= Real::EPSILON || self.a1.abs() >= Real::EPSILON,
            table: species_table(model, |k| {
                let reference = model.species_r4r2_sqrt[k];
                let radius = self.a3 * reference + self.a4;
                CsoPair {
                    sigmoid_center: self.a2 * reference,
                    r0_6: radius.powi(6),
                }
            }),
        }
    }
}

impl PairKernel for CsoKernel {
    #[inline(always)]
    fn active(&self) -> bool {
        self.active
    }

    /// Stable logistic function with `1/d6`, `1/(1+e)` and `1/r` from one division.
    #[inline(always)]
    fn terms(&self, pair: usize, r2: Real, _c6: Real) -> PairTerms {
        let p = &self.table[pair];
        let distance = r2.sqrt();
        let r4 = r2 * r2;
        let d6 = r4 * r2 + p.r0_6;
        let argument = p.sigmoid_center - distance;
        let exponential = (-argument.abs()).exp();
        let one_plus = 1.0 + exponential;
        let reciprocal = 1.0 / (d6 * one_plus * distance);
        let inverse_6 = one_plus * distance * reciprocal;
        let logistic = d6 * distance * reciprocal; // 1 / (1 + e)
        let inverse_distance = d6 * one_plus * reciprocal;
        let scale = if argument >= 0.0 {
            logistic
        } else {
            exponential * logistic
        };
        let sigma = self.s6 + self.a1 * scale;
        let energy = sigma * inverse_6;
        // `scale * (1 - scale) == e / (1 + e)^2` for both signs of `argument`, without cancellation.
        let logistic_derivative = exponential * (logistic * logistic);
        let gradient = -self.a1 * logistic_derivative * inverse_distance * inverse_6
            - 6.0 * r4 * sigma * (inverse_6 * inverse_6);
        PairTerms::linear(energy, gradient)
    }
}

// ---------------------------------------------------------------- Z

#[derive(Debug, Clone, Copy)]
struct ZPair {
    damping: Real,
    ratio: Real,
    s8_ratio: Real,
}

struct ZKernel {
    s6: Real,
    active: bool,
    table: Vec<ZPair>,
}

impl PairDamping for D3ZParameters {
    type Kernel = ZKernel;

    fn kernel(self, model: &D3Model) -> ZKernel {
        let ns = model.nspecies;
        ZKernel {
            s6: self.s6,
            active: self.s6.abs() >= Real::EPSILON || self.s8.abs() >= Real::EPSILON,
            table: species_table(model, |k| {
                let ratio = model.species_r4r2_ratio[k];
                // One-based species ids, as in `D3Model::species_id`.
                let species_sum = ((k / ns + 1) + (k % ns + 1)) as Real;
                ZPair {
                    damping: self.a1 / species_sum,
                    ratio,
                    s8_ratio: self.s8 * ratio,
                }
            }),
        }
    }
}

impl PairKernel for ZKernel {
    #[inline(always)]
    fn active(&self) -> bool {
        self.active
    }

    #[inline(always)]
    fn terms(&self, pair: usize, r2: Real, c6: Real) -> PairTerms {
        let p = &self.table[pair];
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let shift = p.damping * c6;
        let d6 = r6 + shift;
        let d8 = r4 * r4 + shift * p.ratio;
        let inverse_product = 1.0 / (d6 * d8);
        let inverse_6 = d8 * inverse_product;
        let inverse_8 = d6 * inverse_product;
        let quadratic_6 = self.s6 * (inverse_6 * inverse_6);
        let quadratic_8 = p.s8_ratio * (inverse_8 * inverse_8);
        PairTerms {
            energy_factor: self.s6 * inverse_6 + p.s8_ratio * inverse_8,
            gradient_factor: -r4 * (6.0 * quadratic_6 + (8.0 * r2) * quadratic_8),
            c6_derivative: -r6 * (quadratic_6 + r2 * quadratic_8),
        }
    }
}

// ---------------------------------------------------------------- drivers

macro_rules! dispatch {
    ($damping:expr, $model:expr, |$kernel:ident| $body:expr) => {
        match $damping {
            D3DampingParameters::Bj(p) | D3DampingParameters::ModifiedBj(p) => {
                let $kernel = p.kernel($model);
                $body
            }
            D3DampingParameters::Zero(p) => {
                let $kernel = p.kernel($model);
                $body
            }
            D3DampingParameters::ModifiedZero(p) => {
                let $kernel = p.kernel($model);
                $body
            }
            D3DampingParameters::OptimizedPower(p) => {
                let $kernel = p.kernel($model);
                $body
            }
            D3DampingParameters::Cso(p) => {
                let $kernel = p.kernel($model);
                $body
            }
            D3DampingParameters::Z(p) => {
                let $kernel = p.kernel($model);
                $body
            }
        }
    };
}

#[inline]
fn use_serial(structure: &Structure) -> bool {
    structure.periodic == PeriodicBoundary::None && structure.natoms < PARALLEL_MIN_ATOMS
}

fn add_two_body_energy_range<K: PairKernel>(
    atoms: std::ops::Range<usize>,
    kernel: &K,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
    energies: &mut [Real],
) {
    let natoms = structure.natoms;
    let nspecies = model.nspecies;
    let cutoff_squared = cutoff * cutoff;
    for atom_i in atoms {
        let position_i = structure.positions[atom_i];
        let pair_row = model.species_index[atom_i] * nspecies;
        // C6 is symmetric, so the contiguous row `i` replaces the strided column.
        let c6_row = &c6[atom_i * natoms..(atom_i + 1) * natoms];
        let mut energy_i = 0.0;
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6_row[atom_j];
            let pair = pair_row + model.species_index[atom_j];
            let delta = [
                position_i.x - position_j.x,
                position_i.y - position_j.y,
                position_i.z - position_j.z,
            ];
            let mut energy_factor = 0.0;
            let mut hit = false;
            for translation in translations {
                let vector = [
                    delta[0] - translation[0],
                    delta[1] - translation[1],
                    delta[2] - translation[2],
                ];
                let distance_squared =
                    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                if distance_squared > cutoff_squared || distance_squared < Real::EPSILON {
                    continue;
                }
                hit = true;
                energy_factor += kernel.terms(pair, distance_squared, c6_ij).energy_factor;
            }
            if hit {
                let energy = -0.5 * c6_ij * energy_factor;
                energy_i += energy;
                if atom_i != atom_j {
                    energies[atom_j] += energy;
                }
            }
        }
        energies[atom_i] += energy_i;
    }
}

fn energy_serial<K: PairKernel>(
    kernel: &K,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
    energies: &mut [Real],
) {
    if !kernel.active() {
        return;
    }
    add_two_body_energy_range(
        0..structure.natoms,
        kernel,
        structure,
        translations,
        cutoff,
        model,
        c6,
        energies,
    );
}

/// Scalar reference traversal (serial, single row range).
#[allow(dead_code)]
pub(super) fn add_two_body_energy(
    damping: D3DampingParameters,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
    energies: &mut [Real],
) {
    dispatch!(damping, model, |kernel| energy_serial(
        &kernel,
        structure,
        translations,
        cutoff,
        model,
        c6,
        energies
    ))
}

#[allow(clippy::too_many_arguments)]
fn energy_parallel<K: PairKernel>(
    kernel: &K,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
    energies: &mut [Real],
    execution: &super::execution::Execution,
) -> super::Result<()> {
    if !kernel.active() {
        return Ok(());
    }
    if use_serial(structure) {
        energy_serial(kernel, structure, translations, cutoff, model, c6, energies);
        return Ok(());
    }
    let n = structure.natoms;
    let ranges = super::execution::pair_row_ranges(n);
    let stride = n.div_ceil(16) * 16 + 16;
    let mut scratch = vec![0.0; ranges.len() * stride];
    execution.for_each_chunk_mut(&mut scratch, stride, |i, data| {
        add_two_body_energy_range(
            ranges[i].clone(),
            kernel,
            structure,
            translations,
            cutoff,
            model,
            c6,
            &mut data[..n],
        );
    })?;
    // Ordered reduction; a range only touches atoms `< range.end`.
    for (range, part) in ranges.iter().zip(scratch.chunks(stride)) {
        for (a, b) in energies.iter_mut().zip(&part[..range.end]) {
            *a += b;
        }
    }
    Ok(())
}

pub(super) fn add_two_body_energy_parallel(
    damping: D3DampingParameters,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
    energies: &mut [Real],
    execution: &super::execution::Execution,
) -> super::Result<()> {
    dispatch!(damping, model, |kernel| energy_parallel(
        &kernel,
        structure,
        translations,
        cutoff,
        model,
        c6,
        energies,
        execution
    ))
}

/// Pair energies, CN derivatives and gradient for rows `atoms`.
///
/// `gradient` is flat `(natoms, 3)`. With `SIGMA` the periodic virial is accumulated into
/// `sigma` (flat 3x3); molecular callers use `SIGMA = false` and obtain the virial in O(N)
/// from the gradient (`sigma = sum_a grad_a (x) r_a`, verified with SymPy).
#[allow(clippy::too_many_arguments)]
fn add_two_body_derivatives_range<K: PairKernel, const SIGMA: bool>(
    atoms: std::ops::Range<usize>,
    kernel: &K,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &AtomicC6,
    energies: &mut [Real],
    energy_derivative_cn: &mut [Real],
    gradient: &mut [Real],
    sigma: &mut [Real],
) {
    let natoms = structure.natoms;
    let nspecies = model.nspecies;
    let cutoff_squared = cutoff * cutoff;
    // Unique entries xx, xy, xz, yy, yz, zz.
    let mut virial = [0.0; 6];
    for atom_i in atoms {
        let position_i = structure.positions[atom_i];
        let pair_row = model.species_index[atom_i] * nspecies;
        let row = atom_i * natoms..(atom_i + 1) * natoms;
        let values_row = &c6.values[row.clone()];
        let derivatives_row = &c6.derivatives[row];
        let mut energy_i = 0.0;
        let mut derivative_i = 0.0;
        let mut gradient_i = [0.0; 3];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = values_row[atom_j];
            let pair = pair_row + model.species_index[atom_j];
            let delta = [
                position_i.x - position_j.x,
                position_i.y - position_j.y,
                position_i.z - position_j.z,
            ];
            let mut energy_factor = 0.0;
            let mut c6_derivative = 0.0;
            let mut gradient_sum = [0.0; 3];
            let mut pair_virial = [0.0; 6];
            let mut hit = false;
            for translation in translations {
                let vector = [
                    delta[0] - translation[0],
                    delta[1] - translation[1],
                    delta[2] - translation[2],
                ];
                let distance_squared =
                    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                if distance_squared > cutoff_squared || distance_squared < Real::EPSILON {
                    continue;
                }
                hit = true;
                let terms = kernel.terms(pair, distance_squared, c6_ij);
                energy_factor += terms.energy_factor;
                c6_derivative += terms.c6_derivative;
                let gx = terms.gradient_factor * vector[0];
                let gy = terms.gradient_factor * vector[1];
                let gz = terms.gradient_factor * vector[2];
                gradient_sum[0] += gx;
                gradient_sum[1] += gy;
                gradient_sum[2] += gz;
                if SIGMA {
                    pair_virial[0] += gx * vector[0];
                    pair_virial[1] += gx * vector[1];
                    pair_virial[2] += gx * vector[2];
                    pair_virial[3] += gy * vector[1];
                    pair_virial[4] += gy * vector[2];
                    pair_virial[5] += gz * vector[2];
                }
            }
            if !hit {
                continue;
            }
            let energy = -0.5 * c6_ij * energy_factor;
            energy_i += energy;
            derivative_i += derivatives_row[atom_j] * c6_derivative;
            // Pairs contribute `g (x) v` (two half-terms), self images `g (x) v / 2`.
            let virial_weight = if atom_i != atom_j {
                energies[atom_j] += energy;
                energy_derivative_cn[atom_j] +=
                    c6.derivatives[atom_j * natoms + atom_i] * c6_derivative;
                let g = [
                    -c6_ij * gradient_sum[0],
                    -c6_ij * gradient_sum[1],
                    -c6_ij * gradient_sum[2],
                ];
                gradient_i[0] += g[0];
                gradient_i[1] += g[1];
                gradient_i[2] += g[2];
                let target = &mut gradient[3 * atom_j..3 * atom_j + 3];
                target[0] -= g[0];
                target[1] -= g[1];
                target[2] -= g[2];
                1.0
            } else {
                0.5
            };
            if SIGMA {
                let factor = -c6_ij * virial_weight;
                for (v, p) in virial.iter_mut().zip(&pair_virial) {
                    *v += factor * p;
                }
            }
        }
        energies[atom_i] += energy_i;
        energy_derivative_cn[atom_i] += derivative_i;
        let target = &mut gradient[3 * atom_i..3 * atom_i + 3];
        target[0] += gradient_i[0];
        target[1] += gradient_i[1];
        target[2] += gradient_i[2];
    }
    if SIGMA {
        sigma[0] += virial[0];
        sigma[1] += virial[1];
        sigma[2] += virial[2];
        sigma[3] += virial[1];
        sigma[4] += virial[3];
        sigma[5] += virial[4];
        sigma[6] += virial[2];
        sigma[7] += virial[4];
        sigma[8] += virial[5];
    }
}

#[allow(clippy::too_many_arguments)]
fn derivatives_serial<K: PairKernel>(
    kernel: &K,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &AtomicC6,
    energies: &mut [Real],
    dedcn: &mut [Real],
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) {
    if !kernel.active() {
        return;
    }
    let n = structure.natoms;
    let mut delta = vec![0.0; 3 * n];
    let mut virial = [0.0; 9];
    if structure.periodic == PeriodicBoundary::None {
        add_two_body_derivatives_range::<K, false>(
            0..n,
            kernel,
            structure,
            translations,
            cutoff,
            model,
            c6,
            energies,
            dedcn,
            &mut delta,
            &mut virial,
        );
        add_molecular_sigma(structure, &delta, sigma);
    } else {
        add_two_body_derivatives_range::<K, true>(
            0..n,
            kernel,
            structure,
            translations,
            cutoff,
            model,
            c6,
            energies,
            dedcn,
            &mut delta,
            &mut virial,
        );
        for (a, b) in sigma.iter_mut().zip(&virial) {
            *a += b;
        }
    }
    for (a, b) in gradient.iter_mut().zip(&delta) {
        *a += b;
    }
}

/// Scalar reference traversal (serial, single row range).
#[allow(dead_code)]
pub(super) fn add_two_body_derivatives(
    damping: D3DampingParameters,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &AtomicC6,
    energies: &mut [Real],
    dedcn: &mut [Real],
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) {
    dispatch!(damping, model, |kernel| derivatives_serial(
        &kernel,
        structure,
        translations,
        cutoff,
        model,
        c6,
        energies,
        dedcn,
        gradient,
        sigma
    ))
}

#[allow(clippy::too_many_arguments)]
fn derivatives_parallel<K: PairKernel>(
    kernel: &K,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &AtomicC6,
    energies: &mut [Real],
    dedcn: &mut [Real],
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
    execution: &super::execution::Execution,
) -> super::Result<()> {
    if !kernel.active() {
        return Ok(());
    }
    if use_serial(structure) {
        derivatives_serial(
            kernel,
            structure,
            translations,
            cutoff,
            model,
            c6,
            energies,
            dedcn,
            gradient,
            sigma,
        );
        return Ok(());
    }
    let molecular = structure.periodic == PeriodicBoundary::None;
    let n = structure.natoms;
    let ranges = super::execution::pair_row_ranges(n);
    let stride = (5 * n + 9).div_ceil(16) * 16 + 16;
    let mut scratch = vec![0.0; ranges.len() * stride];
    execution.for_each_chunk_mut(&mut scratch, stride, |i, data| {
        let (e, data) = data.split_at_mut(n);
        let (dc, data) = data.split_at_mut(n);
        let (g, data) = data.split_at_mut(3 * n);
        let s = &mut data[..9];
        if molecular {
            add_two_body_derivatives_range::<K, false>(
                ranges[i].clone(),
                kernel,
                structure,
                translations,
                cutoff,
                model,
                c6,
                e,
                dc,
                g,
                s,
            );
        } else {
            add_two_body_derivatives_range::<K, true>(
                ranges[i].clone(),
                kernel,
                structure,
                translations,
                cutoff,
                model,
                c6,
                e,
                dc,
                g,
                s,
            );
        }
    })?;
    // Ordered reduction; a range only touches atoms `< range.end`.
    let mut delta = vec![0.0; 3 * n];
    for (range, part) in ranges.iter().zip(scratch.chunks(stride)) {
        let end = range.end;
        for (a, b) in energies.iter_mut().zip(&part[..end]) {
            *a += b;
        }
        for (a, b) in dedcn.iter_mut().zip(&part[n..n + end]) {
            *a += b;
        }
        for (a, b) in delta.iter_mut().zip(&part[2 * n..2 * n + 3 * end]) {
            *a += b;
        }
        if !molecular {
            for (a, b) in sigma.iter_mut().zip(&part[5 * n..5 * n + 9]) {
                *a += b;
            }
        }
    }
    if molecular {
        add_molecular_sigma(structure, &delta, sigma);
    }
    for (a, b) in gradient.iter_mut().zip(&delta) {
        *a += b;
    }
    Ok(())
}

pub(super) fn add_two_body_derivatives_parallel(
    damping: D3DampingParameters,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &AtomicC6,
    energies: &mut [Real],
    dedcn: &mut [Real],
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
    execution: &super::execution::Execution,
) -> super::Result<()> {
    dispatch!(damping, model, |kernel| derivatives_parallel(
        &kernel,
        structure,
        translations,
        cutoff,
        model,
        c6,
        energies,
        dedcn,
        gradient,
        sigma,
        execution
    ))
}

fn pairwise_two_body_impl<K: PairKernel>(
    kernel: &K,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
) -> Array2<Real> {
    let natoms = structure.natoms;
    let mut pairwise = Array2::zeros((natoms, natoms));
    if !kernel.active() {
        return pairwise;
    }
    let nspecies = model.nspecies;
    let cutoff_squared = cutoff * cutoff;
    for atom_i in 0..natoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6[atom_i * natoms + atom_j];
            let pair = model.species_index[atom_i] * nspecies + model.species_index[atom_j];
            for translation in translations {
                let vector = [
                    position_i.x - position_j.x - translation[0],
                    position_i.y - position_j.y - translation[1],
                    position_i.z - position_j.z - translation[2],
                ];
                let distance_squared =
                    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                if distance_squared > cutoff_squared || distance_squared < Real::EPSILON {
                    continue;
                }
                let terms = kernel.terms(pair, distance_squared, c6_ij);
                let energy = -0.5 * c6_ij * terms.energy_factor;
                pairwise[[atom_j, atom_i]] += energy;
                if atom_i != atom_j {
                    pairwise[[atom_i, atom_j]] += energy;
                }
            }
        }
    }
    pairwise
}

pub(super) fn pairwise_two_body(
    damping: D3DampingParameters,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
) -> Array2<Real> {
    dispatch!(damping, model, |kernel| pairwise_two_body_impl(
        &kernel,
        structure,
        translations,
        cutoff,
        model,
        c6
    ))
}
