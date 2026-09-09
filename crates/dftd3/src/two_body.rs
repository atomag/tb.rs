// This file is part of ctb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Pair damping formulas translated from simple-dftd3 v1.2.1 for
// rational/zero/mzero/optimized-power and tagged v1.6.0 for CSO/Z.

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, ArrayViewMut2};

use super::damping::{
    D3CsoParameters, D3DampingParameters, D3ModifiedZeroParameters, D3OptimizedPowerParameters,
    D3ZParameters, D3ZeroParameters,
};
use super::model::{AtomicC6, D3Model};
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
    #[inline]
    fn linear(energy_factor: Real, gradient_factor: Real) -> Self {
        Self {
            energy_factor,
            gradient_factor,
            c6_derivative: -energy_factor,
        }
    }
}

trait PairDamping: Copy {
    fn pair_terms(
        self,
        model: &D3Model,
        atom_i: usize,
        atom_j: usize,
        distance_squared: Real,
        c6: Real,
    ) -> PairTerms;

    fn active(self) -> bool;
}

impl PairDamping for D3Parameters {
    #[inline]
    fn pair_terms(
        self,
        model: &D3Model,
        atom_i: usize,
        atom_j: usize,
        distance_squared: Real,
        _c6: Real,
    ) -> PairTerms {
        let ratio = 3.0 * model.r4r2[atom_i] * model.r4r2[atom_j];
        let damping_radius = self.a1 * ratio.sqrt() + self.a2;
        let inverse_6 = 1.0 / (distance_squared.powi(3) + damping_radius.powi(6));
        let inverse_8 = 1.0 / (distance_squared.powi(4) + damping_radius.powi(8));
        let energy_factor = self.s6 * inverse_6 + self.s8 * ratio * inverse_8;
        let derivative_6 = -6.0 * distance_squared.powi(2) * inverse_6 * inverse_6;
        let derivative_8 = -8.0 * distance_squared.powi(3) * inverse_8 * inverse_8;
        PairTerms::linear(
            energy_factor,
            self.s6 * derivative_6 + self.s8 * ratio * derivative_8,
        )
    }

    #[inline]
    fn active(self) -> bool {
        self.s6.abs() >= Real::EPSILON || self.s8.abs() >= Real::EPSILON
    }
}

impl PairDamping for D3ZeroParameters {
    #[inline]
    fn pair_terms(
        self,
        model: &D3Model,
        atom_i: usize,
        atom_j: usize,
        distance_squared: Real,
        _c6: Real,
    ) -> PairTerms {
        let distance = distance_squared.sqrt();
        let distance_6 = distance_squared.powi(3);
        let distance_8 = distance_6 * distance_squared;
        let ratio = 3.0 * model.r4r2[atom_i] * model.r4r2[atom_j];
        let radius = model.vdw_radius(atom_j, atom_i);
        let exponent_6 = self.alp;
        let exponent_8 = self.alp + 2.0;
        let power_6 = (self.rs6 * radius / distance).powf(exponent_6);
        let power_8 = (self.rs8 * radius / distance).powf(exponent_8);
        let damping_6 = 1.0 / (1.0 + 6.0 * power_6);
        let damping_8 = 1.0 / (1.0 + 6.0 * power_8);
        let derivative_6 = -6.0 * damping_6 / distance_squared
            + 6.0 * exponent_6 * power_6 * damping_6 * damping_6 / distance_squared;
        let derivative_8 = -8.0 * damping_8 / distance_squared
            + 6.0 * exponent_8 * power_8 * damping_8 * damping_8 / distance_squared;
        let energy_factor =
            self.s6 * damping_6 / distance_6 + self.s8 * ratio * damping_8 / distance_8;
        PairTerms::linear(
            energy_factor,
            self.s6 * derivative_6 / distance_6 + self.s8 * ratio * derivative_8 / distance_8,
        )
    }

    #[inline]
    fn active(self) -> bool {
        self.s6.abs() >= Real::EPSILON || self.s8.abs() >= Real::EPSILON
    }
}

impl PairDamping for D3ModifiedZeroParameters {
    #[inline]
    fn pair_terms(
        self,
        model: &D3Model,
        atom_i: usize,
        atom_j: usize,
        distance_squared: Real,
        _c6: Real,
    ) -> PairTerms {
        let distance = distance_squared.sqrt();
        let distance_6 = distance_squared.powi(3);
        let distance_8 = distance_6 * distance_squared;
        let ratio = 3.0 * model.r4r2[atom_i] * model.r4r2[atom_j];
        let radius = model.vdw_radius(atom_j, atom_i);
        let exponent_6 = self.alp;
        let exponent_8 = self.alp + 2.0;
        let power_6 = (distance / (self.rs6 * radius) + self.bet * radius).powf(-exponent_6);
        let power_8 = (distance / (self.rs8 * radius) + self.bet * radius).powf(-exponent_8);
        let damping_6 = 1.0 / (1.0 + 6.0 * power_6);
        let damping_8 = 1.0 / (1.0 + 6.0 * power_8);
        let derivative_6 = -6.0 * damping_6 / distance_squared
            + 6.0 * exponent_6 * power_6 * damping_6 * damping_6
                / (distance_squared + self.rs6 * self.bet * radius * radius * distance);
        let derivative_8 = -8.0 * damping_8 / distance_squared
            + 6.0 * exponent_8 * power_8 * damping_8 * damping_8
                / (distance_squared + self.rs8 * self.bet * radius * radius * distance);
        let energy_factor =
            self.s6 * damping_6 / distance_6 + self.s8 * ratio * damping_8 / distance_8;
        PairTerms::linear(
            energy_factor,
            self.s6 * derivative_6 / distance_6 + self.s8 * ratio * derivative_8 / distance_8,
        )
    }

    #[inline]
    fn active(self) -> bool {
        self.s6.abs() >= Real::EPSILON || self.s8.abs() >= Real::EPSILON
    }
}

impl PairDamping for D3OptimizedPowerParameters {
    #[inline]
    fn pair_terms(
        self,
        model: &D3Model,
        atom_i: usize,
        atom_j: usize,
        distance_squared: Real,
        _c6: Real,
    ) -> PairTerms {
        let ratio = 3.0 * model.r4r2[atom_i] * model.r4r2[atom_j];
        let damping_radius = self.a1 * ratio.sqrt() + self.a2;
        let radial_power = distance_squared.powf(0.5 * self.bet);
        let damping_power = damping_radius.powf(self.bet);
        let inverse_6 = radial_power
            / (radial_power * distance_squared.powi(3) + damping_power * damping_radius.powi(6));
        let inverse_8 = radial_power
            / (radial_power * distance_squared.powi(4) + damping_power * damping_radius.powi(8));
        let derivative_6 = -6.0 * distance_squared.powi(2) * inverse_6 * inverse_6
            + self.bet * damping_power * damping_radius.powi(6) * inverse_6 * inverse_6
                / (radial_power * distance_squared);
        let derivative_8 = -8.0 * distance_squared.powi(3) * inverse_8 * inverse_8
            + self.bet * damping_power * damping_radius.powi(8) * inverse_8 * inverse_8
                / (radial_power * distance_squared);
        let energy_factor = self.s6 * inverse_6 + self.s8 * ratio * inverse_8;
        PairTerms::linear(
            energy_factor,
            self.s6 * derivative_6 + self.s8 * ratio * derivative_8,
        )
    }

    #[inline]
    fn active(self) -> bool {
        self.s6.abs() >= Real::EPSILON || self.s8.abs() >= Real::EPSILON
    }
}

#[inline]
fn sigmoid(value: Real) -> Real {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

impl PairDamping for D3CsoParameters {
    #[inline]
    fn pair_terms(
        self,
        model: &D3Model,
        atom_i: usize,
        atom_j: usize,
        distance_squared: Real,
        _c6: Real,
    ) -> PairTerms {
        let distance = distance_squared.sqrt();
        let ratio = 3.0 * model.r4r2[atom_i] * model.r4r2[atom_j];
        let reference_radius = ratio.sqrt();
        let damping_radius = self.a3 * reference_radius + self.a4;
        let damping_6 = 1.0 / (distance_squared.powi(3) + damping_radius.powi(6));
        let scale = sigmoid(self.a2 * reference_radius - distance);
        let sigma = self.s6 + self.a1 * scale;
        let sigma_derivative = -self.a1 * scale * (1.0 - scale) / distance;
        let damping_derivative = -6.0 * distance_squared.powi(2) * damping_6 * damping_6;
        let energy_factor = sigma * damping_6;
        PairTerms::linear(
            energy_factor,
            sigma_derivative * damping_6 + sigma * damping_derivative,
        )
    }

    #[inline]
    fn active(self) -> bool {
        self.s6.abs() >= Real::EPSILON || self.a1.abs() >= Real::EPSILON
    }
}

impl PairDamping for D3ZParameters {
    #[inline]
    fn pair_terms(
        self,
        model: &D3Model,
        atom_i: usize,
        atom_j: usize,
        distance_squared: Real,
        c6: Real,
    ) -> PairTerms {
        let ratio = 3.0 * model.r4r2[atom_i] * model.r4r2[atom_j];
        let species_sum = (model.species_id(atom_i) + model.species_id(atom_j)) as Real;
        let damping = self.a1 / species_sum;
        let distance_6 = distance_squared.powi(3);
        let distance_8 = distance_6 * distance_squared;
        let inverse_6 = 1.0 / (distance_6 + damping * c6);
        let inverse_8 = 1.0 / (distance_8 + damping * c6 * ratio);
        let energy_factor = self.s6 * inverse_6 + self.s8 * ratio * inverse_8;
        let gradient_factor = self.s6 * (-6.0 * distance_squared.powi(2) * inverse_6 * inverse_6)
            + self.s8 * ratio * (-8.0 * distance_6 * inverse_8 * inverse_8);
        let c6_derivative = -(self.s6 * distance_6 * inverse_6 * inverse_6
            + self.s8 * ratio * distance_8 * inverse_8 * inverse_8);
        PairTerms {
            energy_factor,
            gradient_factor,
            c6_derivative,
        }
    }

    #[inline]
    fn active(self) -> bool {
        self.s6.abs() >= Real::EPSILON || self.s8.abs() >= Real::EPSILON
    }
}

fn add_two_body_energy_impl<P: PairDamping>(
    atoms: std::ops::Range<usize>,
    parameters: P,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
    energies: &mut [Real],
) {
    if !parameters.active() {
        return;
    }
    let natoms = structure.natoms;
    let cutoff_squared = cutoff * cutoff;
    for atom_i in atoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6[atom_j * natoms + atom_i];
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
                let terms = parameters.pair_terms(model, atom_i, atom_j, distance_squared, c6_ij);
                let energy = -0.5 * c6_ij * terms.energy_factor;
                energies[atom_i] += energy;
                if atom_i != atom_j {
                    energies[atom_j] += energy;
                }
            }
        }
    }
}

fn add_two_body_energy_range(
    atoms: std::ops::Range<usize>,
    damping: D3DampingParameters,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
    energies: &mut [Real],
) {
    macro_rules! run {
        ($p:expr) => {
            add_two_body_energy_impl(
                atoms,
                $p,
                structure,
                translations,
                cutoff,
                model,
                c6,
                energies,
            )
        };
    }
    match damping {
        D3DampingParameters::Bj(p) | D3DampingParameters::ModifiedBj(p) => run!(p),
        D3DampingParameters::Zero(p) => run!(p),
        D3DampingParameters::ModifiedZero(p) => run!(p),
        D3DampingParameters::OptimizedPower(p) => run!(p),
        D3DampingParameters::Cso(p) => run!(p),
        D3DampingParameters::Z(p) => run!(p),
    }
}

pub(super) fn add_two_body_energy(
    damping: D3DampingParameters,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
    energies: &mut [Real],
) {
    add_two_body_energy_range(
        0..structure.natoms,
        damping,
        structure,
        translations,
        cutoff,
        model,
        c6,
        energies,
    );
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
    if structure.periodic == mctc::io::PeriodicBoundary::None {
        add_two_body_energy(
            damping,
            structure,
            translations,
            cutoff,
            model,
            c6,
            energies,
        );
        return Ok(());
    }
    let n = structure.natoms;
    let ranges = super::execution::pair_row_ranges(n);
    let stride = n.div_ceil(16) * 16 + 16;
    let mut scratch = vec![0.0; ranges.len() * stride];
    execution.for_each_chunk_mut(&mut scratch, stride, |i, data| {
        add_two_body_energy_range(
            ranges[i].clone(),
            damping,
            structure,
            translations,
            cutoff,
            model,
            c6,
            &mut data[..n],
        );
    })?;
    for part in scratch.chunks(stride) {
        for (a, b) in energies.iter_mut().zip(&part[..n]) {
            *a += b;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_two_body_derivatives_impl<P: PairDamping>(
    atoms: std::ops::Range<usize>,
    parameters: P,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &AtomicC6,
    energies: &mut [Real],
    energy_derivative_cn: &mut [Real],
    mut gradient: ArrayViewMut2<'_, Real>,
    mut sigma: ArrayViewMut2<'_, Real>,
) {
    if !parameters.active() {
        return;
    }
    let natoms = structure.natoms;
    let cutoff_squared = cutoff * cutoff;
    for atom_i in atoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6.values[atom_j * natoms + atom_i];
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
                let terms = parameters.pair_terms(model, atom_i, atom_j, distance_squared, c6_ij);
                let atom_energy = -0.5 * c6_ij * terms.energy_factor;
                let pair_gradient = [
                    -c6_ij * terms.gradient_factor * vector[0],
                    -c6_ij * terms.gradient_factor * vector[1],
                    -c6_ij * terms.gradient_factor * vector[2],
                ];

                energies[atom_i] += atom_energy;
                energy_derivative_cn[atom_i] +=
                    c6.derivatives[atom_i * natoms + atom_j] * terms.c6_derivative;
                for row in 0..3 {
                    for column in 0..3 {
                        sigma[[row, column]] += 0.5 * pair_gradient[row] * vector[column];
                    }
                }
                if atom_i != atom_j {
                    energies[atom_j] += atom_energy;
                    energy_derivative_cn[atom_j] +=
                        c6.derivatives[atom_j * natoms + atom_i] * terms.c6_derivative;
                    for cartesian in 0..3 {
                        gradient[[atom_i, cartesian]] += pair_gradient[cartesian];
                        gradient[[atom_j, cartesian]] -= pair_gradient[cartesian];
                    }
                    for row in 0..3 {
                        for column in 0..3 {
                            sigma[[row, column]] += 0.5 * pair_gradient[row] * vector[column];
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_two_body_derivatives_range(
    atoms: std::ops::Range<usize>,
    damping: D3DampingParameters,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &AtomicC6,
    energies: &mut [Real],
    energy_derivative_cn: &mut [Real],
    gradient: ArrayViewMut2<'_, Real>,
    sigma: ArrayViewMut2<'_, Real>,
) {
    macro_rules! run {
        ($p:expr) => {
            add_two_body_derivatives_impl(
                atoms,
                $p,
                structure,
                translations,
                cutoff,
                model,
                c6,
                energies,
                energy_derivative_cn,
                gradient,
                sigma,
            )
        };
    }
    match damping {
        D3DampingParameters::Bj(p) | D3DampingParameters::ModifiedBj(p) => run!(p),
        D3DampingParameters::Zero(p) => run!(p),
        D3DampingParameters::ModifiedZero(p) => run!(p),
        D3DampingParameters::OptimizedPower(p) => run!(p),
        D3DampingParameters::Cso(p) => run!(p),
        D3DampingParameters::Z(p) => run!(p),
    }
}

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
    add_two_body_derivatives_range(
        0..structure.natoms,
        damping,
        structure,
        translations,
        cutoff,
        model,
        c6,
        energies,
        dedcn,
        gradient.view_mut(),
        sigma.view_mut(),
    );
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
    if structure.periodic == mctc::io::PeriodicBoundary::None {
        add_two_body_derivatives(
            damping,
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
    let n = structure.natoms;
    let ranges = super::execution::pair_row_ranges(n);
    let stride = (5 * n + 9).div_ceil(16) * 16 + 16;
    let mut scratch = vec![0.0; ranges.len() * stride];
    execution.for_each_chunk_mut(&mut scratch, stride, |i, data| {
        let (e, data) = data.split_at_mut(n);
        let (dc, data) = data.split_at_mut(n);
        let (g, data) = data.split_at_mut(3 * n);
        let g = ArrayViewMut2::from_shape((n, 3), g).expect("contiguous pair gradients");
        let s = ArrayViewMut2::from_shape((3, 3), &mut data[..9]).expect("pair virial");
        add_two_body_derivatives_range(
            ranges[i].clone(),
            damping,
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
    })?;
    for part in scratch.chunks(stride) {
        for (a, b) in energies.iter_mut().zip(&part[..n]) {
            *a += b;
        }
        for (a, b) in dedcn.iter_mut().zip(&part[n..2 * n]) {
            *a += b;
        }
        for (a, b) in gradient.iter_mut().zip(&part[2 * n..5 * n]) {
            *a += b;
        }
        for (a, b) in sigma.iter_mut().zip(&part[5 * n..5 * n + 9]) {
            *a += b;
        }
    }
    Ok(())
}

fn pairwise_two_body_impl<P: PairDamping>(
    parameters: P,
    structure: &Structure,
    translations: &[[Real; 3]],
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
) -> Array2<Real> {
    let natoms = structure.natoms;
    let mut pairwise = Array2::zeros((natoms, natoms));
    if !parameters.active() {
        return pairwise;
    }
    let cutoff_squared = cutoff * cutoff;
    for atom_i in 0..natoms {
        let position_i = structure.positions[atom_i];
        for atom_j in 0..=atom_i {
            let position_j = structure.positions[atom_j];
            let c6_ij = c6[atom_j * natoms + atom_i];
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
                let terms = parameters.pair_terms(model, atom_i, atom_j, distance_squared, c6_ij);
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
    match damping {
        D3DampingParameters::Bj(p) | D3DampingParameters::ModifiedBj(p) => {
            pairwise_two_body_impl(p, structure, translations, cutoff, model, c6)
        }
        D3DampingParameters::Zero(p) => {
            pairwise_two_body_impl(p, structure, translations, cutoff, model, c6)
        }
        D3DampingParameters::ModifiedZero(p) => {
            pairwise_two_body_impl(p, structure, translations, cutoff, model, c6)
        }
        D3DampingParameters::OptimizedPower(p) => {
            pairwise_two_body_impl(p, structure, translations, cutoff, model, c6)
        }
        D3DampingParameters::Cso(p) => {
            pairwise_two_body_impl(p, structure, translations, cutoff, model, c6)
        }
        D3DampingParameters::Z(p) => {
            pairwise_two_body_impl(p, structure, translations, cutoff, model, c6)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;

    fn model() -> D3Model {
        let structure = Structure::new(
            vec![Element::Carbon, Element::Oxygen],
            vec![Point3::origin(), Point3::new(7.3, 0.0, 0.0)],
        )
        .unwrap();
        D3Model::new(&structure).unwrap()
    }

    fn check_radial_derivative<P: PairDamping>(parameters: P) {
        let model = model();
        let distance = 7.3;
        let step = 1.0e-6;
        let c6 = 37.0;
        let energy = |r: Real| parameters.pair_terms(&model, 0, 1, r * r, c6).energy_factor;
        let numerical = (energy(distance + step) - energy(distance - step)) / (2.0 * step);
        let analytic = parameters
            .pair_terms(&model, 0, 1, distance * distance, c6)
            .gradient_factor
            * distance;
        assert!(
            (analytic - numerical).abs() < 5.0e-12,
            "{analytic:.16e} != {numerical:.16e}"
        );
    }

    #[test]
    fn all_pair_radial_derivatives_match_finite_difference() {
        check_radial_derivative(D3Parameters::PBE_BJ);
        check_radial_derivative(D3ZeroParameters::new(1.0, 0.722, 1.217, 1.0));
        check_radial_derivative(D3ZeroParameters::new(1.0, -1.957, 0.999, 0.697));
        check_radial_derivative(D3ModifiedZeroParameters::new(
            1.0, 0.0, 2.340218, 1.0, 0.129434,
        ));
        check_radial_derivative(D3OptimizedPowerParameters::new(
            0.91826, 0.0, 0.2, 4.75, 6.0,
        ));
        check_radial_derivative(D3OptimizedPowerParameters::new(1.0, 1.44765, 0.6, 2.5, 0.0));
        check_radial_derivative(D3CsoParameters::new(1.0, 0.24, 2.5, 0.0, 6.25));
        check_radial_derivative(D3ZParameters::new(1.0, 1.0, 0.0, 200770.0));
    }

    #[test]
    fn z_c6_derivative_matches_finite_difference() {
        let model = model();
        let parameters = D3ZParameters::new(1.0, 1.0, 0.0, 200770.0);
        let distance_squared = 7.3_f64.powi(2);
        let c6 = 37.0;
        let step = 1.0e-5;
        let energy = |value: Real| {
            let terms = parameters.pair_terms(&model, 0, 1, distance_squared, value);
            -value * terms.energy_factor
        };
        let numerical = (energy(c6 + step) - energy(c6 - step)) / (2.0 * step);
        let analytic = parameters
            .pair_terms(&model, 0, 1, distance_squared, c6)
            .c6_derivative;
        assert!((analytic - numerical).abs() < 2.0e-11);
    }
}
