//! Contracted analytical second nuclear derivatives of one-electron integrals.
//!
//! The implementation applies the Gaussian center-derivative operator twice to
//! the existing value recurrences. It is the second-order counterpart of
//! `grad.rs`; no coordinate displacement or finite-difference stencil is used.

use std::collections::BTreeMap;

use rayon::prelude::*;

use crate::df::unit_s;
use crate::engine::os::{self, Prim, Vec3, MAX_L};
use crate::engine::rys;
use crate::integrals::{check_erf_omega, to_func_eri, EriKernel};
use crate::IntegralError;
pub mod cubic;
mod exchange;
mod nuclear_erfc;
mod ri_force;
use crate::math::am::{cart_components_ref, cart_index, n_cart};
use crate::shell::{Basis, Shell};
use crate::spherical::shell_transform_ref;

/// Largest input-shell angular momentum accepted by the second derivative.
pub const MAX_HESS_L: usize = MAX_L - 2;

/// A density-contracted nuclear Hessian in atom-major order.
///
/// The flat layout is `[atom_a, atom_b, axis_a, axis_b]` with the final axis
/// contiguous. This compact object avoids materializing `natom² * nao²`
/// derivative matrices when only an energy contraction is required.
#[derive(Debug, Clone, PartialEq)]
pub struct HessianContract {
    natom: usize,
    data: Vec<f64>,
}

impl HessianContract {
    pub(crate) fn zeros(natom: usize) -> Self {
        Self {
            natom,
            data: vec![0.0; natom * natom * 9],
        }
    }

    pub fn natom(&self) -> usize {
        self.natom
    }

    pub fn block(&self, atom_a: usize, atom_b: usize) -> [[f64; 3]; 3] {
        let offset = (atom_a * self.natom + atom_b) * 9;
        std::array::from_fn(|axis_a| {
            std::array::from_fn(|axis_b| self.data[offset + axis_a * 3 + axis_b])
        })
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn add_assign(&mut self, other: &Self) {
        assert_eq!(self.natom, other.natom);
        for (left, right) in self.data.iter_mut().zip(&other.data) {
            *left += right;
        }
    }

    pub(crate) fn add(&mut self, atoms: [usize; 2], axes: [usize; 2], value: f64) {
        self.data[((atoms[0] * self.natom + atoms[1]) * 3 + axes[0]) * 3 + axes[1]] += value;
    }
}

impl Basis {
    /// Density contraction of `d²S/dR_A dR_B`.
    pub fn overlap_hess_contract(&self, density: &[f64]) -> Result<HessianContract, IntegralError> {
        self.hess_1e_contract(density, os::overlap_into)
    }

    /// Density contraction of `d²T/dR_A dR_B`.
    pub fn kinetic_hess_contract(&self, density: &[f64]) -> Result<HessianContract, IntegralError> {
        self.hess_1e_contract(density, os::kinetic_into)
    }

    /// Density contraction of the full nuclear-attraction Hessian.
    ///
    /// Charge-center derivatives are placed analytically through translational
    /// invariance of each single-charge integral.
    pub fn nuclear_hess_contract(
        &self,
        charges: &[(Vec3, f64)],
        density: &[f64],
    ) -> Result<HessianContract, IntegralError> {
        self.check_hess_l()?;
        self.validate_hess_density(density)?;
        let atoms = self.atoms();
        let shell_atom = self.shell_atom();
        let offsets = self.offsets();
        let shells = self.shells();
        let mut charge_atom = Vec::with_capacity(charges.len());
        for (center, _) in charges {
            charge_atom.push(
                self.atom_at(*center)
                    .ok_or(IntegralError::ChargeNotOnAtom { center: *center })?,
            );
        }
        let natom = atoms.len();
        let pairs: Vec<(usize, usize)> = (0..shells.len())
            .flat_map(|si| (0..shells.len()).map(move |sj| (si, sj)))
            .collect();
        let out = pairs
            .into_par_iter()
            .fold(
                || HessianContract::zeros(natom),
                |mut local, (si, sj)| {
                    let (sa, sb) = (&shells[si], &shells[sj]);
                    let cart_density =
                        cart_density(density, self.nao(), [offsets[si], offsets[sj]], sa, sb);
                    let centers = [shell_atom[si], shell_atom[sj]];
                    for (charge, &(center, z)) in charges.iter().enumerate() {
                        let operator = charge_atom[charge];
                        if centers[0] == operator && centers[1] == operator {
                            continue;
                        }
                        let one = [(center, z)];
                        let blocks = pair_hess_1e(sa, sb, |a, b, scale, target| {
                            os::nuclear_into(a, b, &one, scale, target)
                        });
                        scatter_pair_hessian(
                            &mut local,
                            &blocks,
                            &cart_density,
                            centers,
                            Some(operator),
                        );
                    }
                    local
                },
            )
            .reduce(
                || HessianContract::zeros(natom),
                |mut left, right| {
                    left.add_assign(&right);
                    left
                },
            );
        Ok(out)
    }

    /// Density contraction of the second nuclear derivative of finite-Gaussian
    /// attraction operators.
    ///
    /// Each charge is `(center, Z, omega)` and represents
    /// `-Z erf(omega |r-center|)/|r-center|`. Applying the operator-center
    /// identity `d_C = -(d_A + d_B)` independently to both derivative indices
    /// places AO-AO, AO-operator, operator-AO, and operator-operator blocks.
    pub fn nuclear_erf_hess_contract(
        &self,
        charges: &[(Vec3, f64, f64)],
        density: &[f64],
    ) -> Result<HessianContract, IntegralError> {
        self.check_hess_l()?;
        self.validate_hess_density(density)?;
        for &(center, charge, omega) in charges {
            assert!(
                center.iter().all(|value| value.is_finite()) && charge.is_finite(),
                "finite nuclear charges require finite centers and charges"
            );
            check_erf_omega(omega);
        }

        let atoms = self.atoms();
        let shell_atom = self.shell_atom();
        let offsets = self.offsets();
        let shells = self.shells();
        let mut charge_atom = Vec::with_capacity(charges.len());
        for &(center, _, _) in charges {
            charge_atom.push(
                self.atom_at(center)
                    .ok_or(IntegralError::ChargeNotOnAtom { center })?,
            );
        }

        let mut out = HessianContract::zeros(atoms.len());
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().enumerate() {
                let cart_density =
                    cart_density(density, self.nao(), [offsets[si], offsets[sj]], sa, sb);
                for (charge_index, &(center, charge, omega)) in charges.iter().enumerate() {
                    let one = [(center, charge, omega)];
                    let blocks = pair_hess_1e(sa, sb, |a, b, scale, target| {
                        os::nuclear_erf_into(a, b, &one, scale, target);
                    });
                    scatter_pair_hessian(
                        &mut out,
                        &blocks,
                        &cart_density,
                        [shell_atom[si], shell_atom[sj]],
                        Some(charge_atom[charge_index]),
                    );
                }
            }
        }
        Ok(out)
    }

    /// Density contraction of the second nuclear derivative of
    /// `exp(-gamma |r-center|²) |r-center|^(2 radial_order)`.
    pub fn gaussian_radial_moment_hess_contract(
        &self,
        center: Vec3,
        gamma: f64,
        radial_order: usize,
        density: &[f64],
    ) -> Result<HessianContract, IntegralError> {
        assert!(
            center.iter().all(|value| value.is_finite()) && gamma.is_finite() && gamma >= 0.0,
            "Gaussian radial moments require a finite center and gamma >= 0"
        );
        self.centered_1e_hess_contract(center, density, |a, b, scale, target| {
            os::gaussian_radial_moment_into(a, b, center, gamma, radial_order, scale, target);
        })
    }

    /// Density contraction of the full second derivative of one molecular GTH
    /// local operator.
    ///
    /// The finite-Gaussian attraction and all local polynomial coefficients
    /// are evaluated in the same differentiated shell-pair traversal.
    pub fn gaussian_local_potential_hess_contract(
        &self,
        center: Vec3,
        charge: f64,
        omega: f64,
        gamma: f64,
        coefficients: &[f64],
        density: &[f64],
    ) -> Result<HessianContract, IntegralError> {
        assert!(
            center.iter().all(|value| value.is_finite())
                && charge.is_finite()
                && omega.is_finite()
                && omega > 0.0
                && gamma.is_finite()
                && gamma >= 0.0
                && coefficients.len() <= 4
                && coefficients.iter().all(|value| value.is_finite()),
            "Gaussian local potentials require finite parameters, omega > 0, gamma >= 0, and at most four finite polynomial coefficients"
        );
        let one = [(center, charge, omega)];
        self.centered_1e_hess_contract(center, density, |a, b, scale, target| {
            os::nuclear_erf_into(a, b, &one, scale, target);
            os::gaussian_radial_polynomial_into(a, b, center, gamma, coefficients, scale, target);
        })
    }

    /// Density contraction of the second derivative of the short-range GTH
    /// local correction that accompanies ordinary point-charge attraction.
    pub fn gaussian_local_correction_hess_contract(
        &self,
        center: Vec3,
        charge: f64,
        omega: f64,
        gamma: f64,
        coefficients: &[f64],
        density: &[f64],
    ) -> Result<HessianContract, IntegralError> {
        assert!(
            center.iter().all(|value| value.is_finite())
                && charge.is_finite()
                && omega.is_finite()
                && omega > 0.0
                && gamma.is_finite()
                && gamma >= 0.0
                && coefficients.len() <= 4
                && coefficients.iter().all(|value| value.is_finite()),
            "Gaussian local corrections require finite parameters, omega > 0, gamma >= 0, and at most four finite polynomial coefficients"
        );
        let one = [(center, charge, omega)];
        self.centered_1e_hess_contract(center, density, |a, b, scale, target| {
            os::nuclear_erfc_correction_into(a, b, &one, scale, target);
            os::gaussian_radial_polynomial_into(a, b, center, gamma, coefficients, scale, target);
        })
    }

    /// Weighted second derivative of the rectangular projector-AO radial
    /// moment matrix.
    ///
    /// `self` contains projector shells centered on `center`; `other`
    /// contains the molecular AOs and defines the returned atom ordering. The
    /// projector Gaussian and radial operator move together. Consequently each
    /// explicit AO-center derivative is placed with `+1` on its AO atom and
    /// `-1` on the projector center, for both derivative indices.
    pub fn cross_radial_moment_hess_other_contract(
        &self,
        other: &Basis,
        center: Vec3,
        radial_order: usize,
        weights: &[f64],
    ) -> Result<HessianContract, IntegralError> {
        assert!(
            center.iter().all(|value| value.is_finite()),
            "cross radial moments require a finite center"
        );
        self.check_hess_l()?;
        other.check_hess_l()?;
        let nrow = self.nao();
        let ncol = other.nao();
        if weights.len() != nrow * ncol {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nrow * ncol,
                got: weights.len(),
            });
        }
        if let Some(shell) = self.shells().iter().find(|shell| shell.center() != center) {
            return Err(IntegralError::ChargeNotOnAtom {
                center: shell.center(),
            });
        }
        let center_atom = other
            .atom_at(center)
            .ok_or(IntegralError::ChargeNotOnAtom { center })?;

        let row_offsets = self.offsets();
        let column_offsets = other.offsets();
        let other_shell_atom = other.shell_atom();
        let mut out = HessianContract::zeros(other.atoms().len());
        for (si, projector_shell) in self.shells().iter().enumerate() {
            for (sj, ao_shell) in other.shells().iter().enumerate() {
                let cart_weights = cart_rectangular(
                    weights,
                    ncol,
                    [row_offsets[si], column_offsets[sj]],
                    projector_shell,
                    ao_shell,
                );
                let blocks = pair_hess_1e(projector_shell, ao_shell, |a, b, scale, target| {
                    os::gaussian_radial_moment_into(a, b, center, 0.0, radial_order, scale, target);
                });
                let targets = [(other_shell_atom[sj], 1.0), (center_atom, -1.0)];
                for axis_a in 0..3 {
                    for axis_b in 0..3 {
                        let block = &blocks[((1 * 2 + 1) * 3 + axis_a) * 3 + axis_b];
                        let value = dot(&cart_weights, block);
                        for &(atom_a, scale_a) in &targets {
                            for &(atom_b, scale_b) in &targets {
                                out.add(
                                    [atom_a, atom_b],
                                    [axis_a, axis_b],
                                    scale_a * scale_b * value,
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Density contraction of `d²(T + V_nuc)/dR_A dR_B`.
    pub fn hcore_hess_contract(
        &self,
        charges: &[(Vec3, f64)],
        density: &[f64],
    ) -> Result<HessianContract, IntegralError> {
        let mut value = self.kinetic_hess_contract(density)?;
        value.add_assign(&self.nuclear_hess_contract(charges, density)?);
        Ok(value)
    }

    /// Density contraction of the Coulomb-energy Hessian
    /// `0.5 D_ij D_kl d²(ij|kl)/dR_A dR_B`.
    ///
    /// Shell-quartet derivative blocks are contracted immediately, so the
    /// routine never materializes an `natom² * nao⁴` tensor.
    pub fn coulomb_hess_contract(&self, density: &[f64]) -> Result<HessianContract, IntegralError> {
        self.check_hess_l()?;
        self.validate_hess_density(density)?;
        let shells = self.shells();
        let shell_atom = self.shell_atom();
        let offsets = self.offsets();
        let mut out = HessianContract::zeros(self.atoms().len());
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells[..=si].iter().enumerate() {
                let pair_ij = si * (si + 1) / 2 + sj;
                let cart_ij = cart_density(density, self.nao(), [offsets[si], offsets[sj]], sa, sb);
                for (sk, sc) in shells.iter().enumerate() {
                    for (sl, sd) in shells[..=sk].iter().enumerate() {
                        let pair_kl = sk * (sk + 1) / 2 + sl;
                        if pair_ij < pair_kl {
                            continue;
                        }
                        let symmetry = (if si == sj { 1.0 } else { 2.0 })
                            * (if sk == sl { 1.0 } else { 2.0 })
                            * (if pair_ij == pair_kl { 1.0 } else { 2.0 });
                        let quartet = [sa, sb, sc, sd];
                        let atoms = [
                            shell_atom[si],
                            shell_atom[sj],
                            shell_atom[sk],
                            shell_atom[sl],
                        ];
                        let cart_kl =
                            cart_density(density, self.nao(), [offsets[sk], offsets[sl]], sc, sd);
                        let weights = cart_outer_product(
                            &cart_ij,
                            &cart_kl,
                            [sa.n_cart(), sb.n_cart(), sc.n_cart(), sd.n_cart()],
                            0.5,
                        );
                        let contracted = quartet_hess_contract(quartet, &[0, 1, 2, 3], &weights);
                        for first in 0..4 {
                            for second in 0..4 {
                                for axis_a in 0..3 {
                                    for axis_b in 0..3 {
                                        let value = contracted
                                            [hess_block_index(4, first, second, axis_a, axis_b)];
                                        out.add(
                                            [atoms[first], atoms[second]],
                                            [axis_a, axis_b],
                                            symmetry * value,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// RI-J explicit second derivative at fixed density and auxiliary
    /// coefficients.
    ///
    /// This contracts
    /// `D_μν c_P d²(μν|P) - 0.5 c_P c_Q d²(P|Q)` directly in shell blocks.
    /// It is the fixed-`c` term in the density-fitted Coulomb Hessian; the
    /// metric-solve response is added by the caller from first derivatives.
    pub fn rij_hess_contract(
        &self,
        aux: &Basis,
        density: &[f64],
        coefficients: &[f64],
    ) -> Result<HessianContract, IntegralError> {
        self.check_hess_l()?;
        aux.check_hess_l()?;
        self.validate_hess_density(density)?;
        if coefficients.len() != aux.nao() {
            return Err(IntegralError::GammaLengthMismatch {
                expected: aux.nao(),
                got: coefficients.len(),
            });
        }
        let atoms = self.atoms();
        let shell_atom = self.shell_atom();
        let aux_atom = aux
            .shells()
            .iter()
            .map(|shell| {
                atoms
                    .iter()
                    .position(|center| *center == shell.center())
                    .ok_or(IntegralError::ChargeNotOnAtom {
                        center: shell.center(),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let offsets = self.offsets();
        let aux_offsets = aux.offsets();
        let shells = self.shells();
        let aux_shells = aux.shells();
        let natom = atoms.len();
        let pairs_3c: Vec<(usize, usize)> = (0..shells.len())
            .flat_map(|si| (0..=si).map(move |sj| (si, sj)))
            .collect();
        let mut out = pairs_3c
            .into_par_iter()
            .fold(
                || HessianContract::zeros(natom),
                |mut local, (si, sj)| {
                    let (sa, sb) = (&shells[si], &shells[sj]);
                    let pair_scale = if si == sj { 1.0 } else { 2.0 };
                    let cart_ij =
                        cart_density(density, self.nao(), [offsets[si], offsets[sj]], sa, sb);
                    if cart_ij.iter().all(|&v| v == 0.0) {
                        return local;
                    }
                    for (sp, sc) in aux_shells.iter().enumerate() {
                        let centers = [shell_atom[si], shell_atom[sj], aux_atom[sp]];
                        if centers[0] == centers[1] && centers[1] == centers[2] {
                            continue;
                        }
                        let cart_p = cart_vector(coefficients, aux_offsets[sp], sc);
                        if cart_p.iter().all(|&v| v == 0.0) {
                            continue;
                        }
                        let dummy = unit_s(sc.center());
                        let quartet = [sa, sb, sc, &dummy];
                        let weights = cart_three_center_product(
                            &cart_ij,
                            &cart_p,
                            [sa.n_cart(), sb.n_cart(), sc.n_cart()],
                        );
                        let contracted = quartet_hess_contract(quartet, &[0, 1, 2], &weights);
                        for first in 0..3 {
                            for second in 0..3 {
                                for axis_a in 0..3 {
                                    for axis_b in 0..3 {
                                        let value = contracted
                                            [hess_block_index(3, first, second, axis_a, axis_b)];
                                        local.add(
                                            [centers[first], centers[second]],
                                            [axis_a, axis_b],
                                            pair_scale * value,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    local
                },
            )
            .reduce(
                || HessianContract::zeros(natom),
                |mut left, right| {
                    left.add_assign(&right);
                    left
                },
            );

        let pairs_2c: Vec<(usize, usize)> = (0..aux_shells.len())
            .flat_map(|sp| (0..sp).map(move |sq| (sp, sq)))
            .filter(|&(sp, sq)| aux_atom[sp] != aux_atom[sq])
            .collect();
        let metric_hess = pairs_2c
            .into_par_iter()
            .fold(
                || HessianContract::zeros(natom),
                |mut local, (sp, sq)| {
                    let (sa, sb) = (&aux_shells[sp], &aux_shells[sq]);
                    let cart_p = cart_vector(coefficients, aux_offsets[sp], sa);
                    let cart_q = cart_vector(coefficients, aux_offsets[sq], sb);
                    let weights = cart_two_center_product(&cart_p, &cart_q);
                    if weights.iter().all(|&v| v == 0.0) {
                        return local;
                    }
                    let dummy_a = unit_s(sa.center());
                    let dummy_b = unit_s(sb.center());
                    let quartet = [sa, &dummy_a, sb, &dummy_b];
                    let centers = [aux_atom[sp], aux_atom[sq]];
                    let contracted = quartet_hess_contract(quartet, &[0, 2], &weights);
                    for first in 0..2 {
                        for second in 0..2 {
                            for axis_a in 0..3 {
                                for axis_b in 0..3 {
                                    let value = contracted
                                        [hess_block_index(2, first, second, axis_a, axis_b)];
                                    local.add(
                                        [centers[first], centers[second]],
                                        [axis_a, axis_b],
                                        -value,
                                    );
                                }
                            }
                        }
                    }
                    local
                },
            )
            .reduce(
                || HessianContract::zeros(natom),
                |mut left, right| {
                    left.add_assign(&right);
                    left
                },
            );
        out.add_assign(&metric_hess);
        Ok(out)
    }

    /// General 4-center two-particle density contraction of the ERI Hessian
    /// `sum_{ijkl} gamma_{ijkl} d²(ij|kl)/dR_A dR_B`.
    pub fn eri_2rdm_hess_contract(&self, gamma: &[f64]) -> Result<HessianContract, IntegralError> {
        self.check_hess_l()?;
        let nao = self.nao();
        let expected = nao * nao * nao * nao;
        if gamma.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: gamma.len(),
            });
        }
        let shells = self.shells();
        let shell_atom = self.shell_atom();
        let offsets = self.offsets();
        let mut out = HessianContract::zeros(self.atoms().len());
        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells[..=si].iter().enumerate() {
                let pair_ij = si * (si + 1) / 2 + sj;
                for (sk, sc) in shells.iter().enumerate() {
                    for (sl, sd) in shells[..=sk].iter().enumerate() {
                        let pair_kl = sk * (sk + 1) / 2 + sl;
                        if pair_ij < pair_kl {
                            continue;
                        }
                        let symmetry = (if si == sj { 1.0 } else { 2.0 })
                            * (if sk == sl { 1.0 } else { 2.0 })
                            * (if pair_ij == pair_kl { 1.0 } else { 2.0 });
                        let quartet = [sa, sb, sc, sd];
                        let atoms = [
                            shell_atom[si],
                            shell_atom[sj],
                            shell_atom[sk],
                            shell_atom[sl],
                        ];
                        // Translating all four centers with one atom leaves the ERI unchanged.
                        if atoms.iter().all(|&atom| atom == atoms[0]) {
                            continue;
                        }
                        let weights = cart_quartet_density(
                            gamma,
                            nao,
                            [offsets[si], offsets[sj], offsets[sk], offsets[sl]],
                            quartet,
                        );
                        if weights.iter().all(|&w| w == 0.0) {
                            continue;
                        }
                        let contracted = quartet_hess_contract(quartet, &[0, 1, 2, 3], &weights);
                        for first in 0..4 {
                            for second in 0..4 {
                                for axis_a in 0..3 {
                                    for axis_b in 0..3 {
                                        let value = contracted
                                            [hess_block_index(4, first, second, axis_a, axis_b)];
                                        out.add(
                                            [atoms[first], atoms[second]],
                                            [axis_a, axis_b],
                                            symmetry * value,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// General density-fitted two-particle second-derivative contraction
    /// `sum_{ij,P} gamma_3c[i,j,P] d²(ij|P) + sum_{P,Q} gamma_2c[P,Q] d²(P|Q)`.
    pub fn df_2rdm_hess_contract(
        &self,
        aux: &Basis,
        gamma_3c: &[f64],
        gamma_2c: &[f64],
    ) -> Result<HessianContract, IntegralError> {
        self.check_hess_l()?;
        aux.check_hess_l()?;
        let nao = self.nao();
        let naux = aux.nao();
        let expected_3c = nao * nao * naux;
        if gamma_3c.len() != expected_3c {
            return Err(IntegralError::GammaLengthMismatch {
                expected: expected_3c,
                got: gamma_3c.len(),
            });
        }
        let expected_2c = naux * naux;
        if gamma_2c.len() != expected_2c {
            return Err(IntegralError::GammaLengthMismatch {
                expected: expected_2c,
                got: gamma_2c.len(),
            });
        }
        let atoms = self.atoms();
        let shell_atom = self.shell_atom();
        let aux_atom = aux
            .shells()
            .iter()
            .map(|shell| {
                atoms
                    .iter()
                    .position(|center| *center == shell.center())
                    .ok_or(IntegralError::ChargeNotOnAtom {
                        center: shell.center(),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let offsets = self.offsets();
        let aux_offsets = aux.offsets();
        let shells = self.shells();
        let aux_shells = aux.shells();
        let mut out = HessianContract::zeros(atoms.len());

        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells[..=si].iter().enumerate() {
                let pair_scale = if si == sj { 1.0 } else { 2.0 };
                for (sp, sc) in aux_shells.iter().enumerate() {
                    let weights = cart_3c_density(
                        gamma_3c,
                        nao,
                        naux,
                        [offsets[si], offsets[sj], aux_offsets[sp]],
                        [sa, sb, sc],
                    );
                    if weights.iter().all(|&w| w == 0.0) {
                        continue;
                    }
                    let dummy = unit_s(sc.center());
                    let quartet = [sa, sb, sc, &dummy];
                    let centers = [shell_atom[si], shell_atom[sj], aux_atom[sp]];
                    let contracted = quartet_hess_contract(quartet, &[0, 1, 2], &weights);
                    for first in 0..3 {
                        for second in 0..3 {
                            for axis_a in 0..3 {
                                for axis_b in 0..3 {
                                    let value = contracted
                                        [hess_block_index(3, first, second, axis_a, axis_b)];
                                    out.add(
                                        [centers[first], centers[second]],
                                        [axis_a, axis_b],
                                        pair_scale * value,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        for (sp, sa) in aux_shells.iter().enumerate() {
            for (sq, sb) in aux_shells[..=sp].iter().enumerate() {
                let pair_scale = if sp == sq { 1.0 } else { 2.0 };
                let weights =
                    cart_2c_sym_density(gamma_2c, naux, [aux_offsets[sp], aux_offsets[sq]], sa, sb);
                if weights.iter().all(|&w| w == 0.0) {
                    continue;
                }
                let dummy_a = unit_s(sa.center());
                let dummy_b = unit_s(sb.center());
                let quartet = [sa, &dummy_a, sb, &dummy_b];
                let centers = [aux_atom[sp], aux_atom[sq]];
                let contracted = quartet_hess_contract(quartet, &[0, 2], &weights);
                for first in 0..2 {
                    for second in 0..2 {
                        for axis_a in 0..3 {
                            for axis_b in 0..3 {
                                let value =
                                    contracted[hess_block_index(2, first, second, axis_a, axis_b)];
                                out.add(
                                    [centers[first], centers[second]],
                                    [axis_a, axis_b],
                                    pair_scale * value,
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn hess_1e_contract<F>(
        &self,
        density: &[f64],
        eval: F,
    ) -> Result<HessianContract, IntegralError>
    where
        F: Fn(Prim, Prim, f64, &mut [f64]) + Copy,
    {
        self.check_hess_l()?;
        self.validate_hess_density(density)?;
        let mut out = HessianContract::zeros(self.atoms().len());
        let shell_atom = self.shell_atom();
        let offsets = self.offsets();
        for (si, sa) in self.shells().iter().enumerate() {
            for (sj, sb) in self.shells().iter().enumerate() {
                let cart_density =
                    cart_density(density, self.nao(), [offsets[si], offsets[sj]], sa, sb);
                let blocks = pair_hess_1e(sa, sb, eval);
                scatter_pair_hessian(
                    &mut out,
                    &blocks,
                    &cart_density,
                    [shell_atom[si], shell_atom[sj]],
                    None,
                );
            }
        }
        Ok(out)
    }

    fn centered_1e_hess_contract<F>(
        &self,
        center: Vec3,
        density: &[f64],
        eval: F,
    ) -> Result<HessianContract, IntegralError>
    where
        F: Fn(Prim, Prim, f64, &mut [f64]) + Copy,
    {
        self.check_hess_l()?;
        self.validate_hess_density(density)?;
        let operator_atom = self
            .atom_at(center)
            .ok_or(IntegralError::ChargeNotOnAtom { center })?;
        let mut out = HessianContract::zeros(self.atoms().len());
        let shell_atom = self.shell_atom();
        let offsets = self.offsets();
        for (si, sa) in self.shells().iter().enumerate() {
            for (sj, sb) in self.shells().iter().enumerate() {
                let cart_density =
                    cart_density(density, self.nao(), [offsets[si], offsets[sj]], sa, sb);
                let blocks = pair_hess_1e(sa, sb, eval);
                scatter_pair_hessian(
                    &mut out,
                    &blocks,
                    &cart_density,
                    [shell_atom[si], shell_atom[sj]],
                    Some(operator_atom),
                );
            }
        }
        Ok(out)
    }

    fn check_hess_l(&self) -> Result<(), IntegralError> {
        for shell in self.shells() {
            if shell.l() > MAX_HESS_L {
                return Err(IntegralError::AngularMomentumTooHighForHessian {
                    l: shell.l(),
                    max: MAX_HESS_L,
                });
            }
        }
        Ok(())
    }

    fn validate_hess_density(&self, density: &[f64]) -> Result<(), IntegralError> {
        let expected = self.nao() * self.nao();
        if density.len() != expected {
            Err(IntegralError::GammaLengthMismatch {
                expected,
                got: density.len(),
            })
        } else {
            Ok(())
        }
    }
}

fn cart_outer_product(left: &[f64], right: &[f64], dims: [usize; 4], scale: f64) -> Vec<f64> {
    debug_assert_eq!(left.len(), dims[0] * dims[1]);
    debug_assert_eq!(right.len(), dims[2] * dims[3]);
    let mut out = Vec::with_capacity(dims.iter().product());
    for &ab in left {
        for &cd in right {
            out.push(scale * ab * cd);
        }
    }
    out
}

fn cart_three_center_product(left: &[f64], right: &[f64], dims: [usize; 3]) -> Vec<f64> {
    debug_assert_eq!(left.len(), dims[0] * dims[1]);
    debug_assert_eq!(right.len(), dims[2]);
    let mut out = Vec::with_capacity(dims.iter().product());
    for &ab in left {
        for &p in right {
            out.push(ab * p);
        }
    }
    out
}

fn cart_two_center_product(left: &[f64], right: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(left.len() * right.len());
    for &p in left {
        for &q in right {
            out.push(p * q);
        }
    }
    out
}

fn cart_vector(values: &[f64], offset: usize, shell: &Shell) -> Vec<f64> {
    let ncart = shell.n_cart();
    let mut out = vec![0.0; ncart];
    if let Some(transform) = shell_transform_ref(shell) {
        for function in 0..shell.n_func() {
            let value = values[offset + function];
            for cart in 0..ncart {
                out[cart] += value * transform[function * ncart + cart];
            }
        }
    } else {
        out.copy_from_slice(&values[offset..offset + ncart]);
    }
    out
}

type PairHessian = Vec<Vec<f64>>;
type PairPrimitiveCache = BTreeMap<(usize, usize), Vec<f64>>;

fn pair_hess_1e<F>(sa: &Shell, sb: &Shell, eval: F) -> PairHessian
where
    F: Fn(Prim, Prim, f64, &mut [f64]),
{
    let original = [sa.l(), sb.l()];
    let exponents = [sa.exponents(), sb.exponents()];
    let nblock = sa.n_cart() * sb.n_cart();
    let mut out = vec![vec![0.0; nblock]; 4 * 9];
    for pa in 0..sa.n_prim() {
        for pb in 0..sb.n_prim() {
            let primitive = [exponents[0][pa], exponents[1][pb]];
            let scale = sa.primitive_coeff(pa) * sb.primitive_coeff(pb);
            // All 36 blocks share centers, exponents and the same operator.
            // Each raised/lowered angular integral is therefore evaluated once
            // for this primitive pair, then reused by every Cartesian response.
            let mut cache = PairPrimitiveCache::new();
            for first in 0..2 {
                for second in 0..2 {
                    for axis_a in 0..3 {
                        for axis_b in 0..3 {
                            let block = pair_primitive_hess(
                                [sa.center(), sb.center()],
                                original,
                                primitive,
                                [first, second],
                                [axis_a, axis_b],
                                &eval,
                                &mut cache,
                            );
                            let target = &mut out[((first * 2 + second) * 3 + axis_a) * 3 + axis_b];
                            for (value, contribution) in target.iter_mut().zip(block) {
                                *value += scale * contribution;
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn pair_primitive_hess<F>(
    centers: [Vec3; 2],
    angular: [usize; 2],
    exponents: [f64; 2],
    positions: [usize; 2],
    axes: [usize; 2],
    eval: &F,
    cache: &mut PairPrimitiveCache,
) -> Vec<f64>
where
    F: Fn(Prim, Prim, f64, &mut [f64]),
{
    pair_primitive_derivative_cached(
        centers,
        angular,
        exponents,
        &[(positions[0], axes[0]), (positions[1], axes[1])],
        eval,
        cache,
    )
}

/// Differentiate the original primitive coefficients and angular functions.
/// Screening uses the original operator, before any angular raising.
#[cfg(test)]
pub(crate) fn pair_nuclear_derivative<F>(
    sa: &Shell,
    sb: &Shell,
    coordinates: &[(usize, usize)],
    screening_increment: Option<usize>,
    eval: F,
) -> Vec<f64>
where
    F: Fn(Prim, Prim, f64, &mut [f64]),
{
    let screen = screening_increment.map(|n| crate::integrals::pair_screening_data(sa, sb, n));
    let mut out = vec![0.0; sa.n_cart() * sb.n_cart()];
    for a in 0..sa.n_prim() {
        for b in 0..sb.n_prim() {
            let exponents = [sa.exponents()[a], sb.exponents()[b]];
            let coefficients = [sa.primitive_coeff(a), sb.primitive_coeff(b)];
            if let Some((rr, log_rr)) = screen {
                if !crate::integrals::primitive_pair_is_significant(
                    rr,
                    log_rr,
                    exponents[0],
                    exponents[1],
                    coefficients[0].abs(),
                    coefficients[1].abs(),
                    60.0,
                ) {
                    continue;
                }
            }
            let block = pair_primitive_derivative_cached(
                [sa.center(), sb.center()],
                [sa.l(), sb.l()],
                exponents,
                coordinates,
                &eval,
                &mut PairPrimitiveCache::new(),
            );
            for (to, value) in out.iter_mut().zip(block) {
                *to += coefficients[0] * coefficients[1] * value;
            }
        }
    }
    out
}

/// The caller keeps this cache within one fixed primitive pair and operator.
fn pair_primitive_derivative_cached<F>(
    centers: [Vec3; 2],
    angular: [usize; 2],
    exponents: [f64; 2],
    coordinates: &[(usize, usize)],
    eval: &F,
    cache: &mut PairPrimitiveCache,
) -> Vec<f64>
where
    F: Fn(Prim, Prim, f64, &mut [f64]),
{
    let components = [
        cart_components_ref(angular[0]),
        cart_components_ref(angular[1]),
    ];
    let mut out = vec![0.0; components[0].len() * components[1].len()];
    for (ia, &a) in components[0].iter().enumerate() {
        for (ib, &b) in components[1].iter().enumerate() {
            let mut terms = vec![([a, b], 1.0)];
            for &(side, axis) in coordinates {
                terms = apply_center_derivative(terms, side, axis, exponents[side]);
            }
            let mut value = 0.0;
            for (powers, coefficient) in terms {
                let shifted = [powers[0].iter().sum(), powers[1].iter().sum()];
                let block = cache.entry((shifted[0], shifted[1])).or_insert_with(|| {
                    let mut block = vec![0.0; n_cart(shifted[0]) * n_cart(shifted[1])];
                    eval(
                        Prim::new(exponents[0], centers[0], shifted[0]),
                        Prim::new(exponents[1], centers[1], shifted[1]),
                        1.0,
                        &mut block,
                    );
                    block
                });
                value += coefficient
                    * block[cart_index(powers[0]) * n_cart(shifted[1]) + cart_index(powers[1])];
            }
            out[ia * components[1].len() + ib] = value;
        }
    }
    out
}

fn apply_center_derivative(
    terms: Vec<([[usize; 3]; 2], f64)>,
    position: usize,
    axis: usize,
    exponent: f64,
) -> Vec<([[usize; 3]; 2], f64)> {
    let mut out = Vec::with_capacity(terms.len() * 2);
    for (powers, coefficient) in terms {
        let mut raised = powers;
        raised[position][axis] += 1;
        out.push((raised, coefficient * 2.0 * exponent));
        let power = powers[position][axis];
        if power != 0 {
            let mut lowered = powers;
            lowered[position][axis] -= 1;
            out.push((lowered, -coefficient * power as f64));
        }
    }
    out
}

const FAMILY_SLOTS: usize = 5_usize.pow(4);

struct HessFamily {
    angular: [usize; 4],
    values: Vec<f64>,
}

struct HessFamilies {
    original: [usize; 4],
    index: [usize; FAMILY_SLOTS],
    values: Vec<HessFamily>,
}

impl HessFamilies {
    fn new(original: [usize; 4], positions: &[usize]) -> Self {
        let mut out = Self {
            original,
            index: [usize::MAX; FAMILY_SLOTS],
            values: Vec::new(),
        };
        for (left_index, &left) in positions.iter().enumerate() {
            let mut plus_two = original;
            plus_two[left] += 2;
            out.add(plus_two);
            out.add(original);
            if original[left] >= 2 {
                let mut minus_two = original;
                minus_two[left] -= 2;
                out.add(minus_two);
            }
            for &right in &positions[left_index + 1..] {
                for left_delta in [1_isize, -1] {
                    if left_delta < 0 && original[left] == 0 {
                        continue;
                    }
                    for right_delta in [1_isize, -1] {
                        if right_delta < 0 && original[right] == 0 {
                            continue;
                        }
                        let mut angular = original;
                        angular[left] = angular[left].checked_add_signed(left_delta).unwrap();
                        angular[right] = angular[right].checked_add_signed(right_delta).unwrap();
                        out.add(angular);
                    }
                }
            }
        }
        out
    }

    /// Families needed when the two derivative operators act on distinct
    /// centers. Unlike [`Self::new`], this deliberately does not construct the
    /// unused same-center `l+2` families. The gradient q-condition therefore
    /// accepts the full first-derivative range through `MAX_L - 1`.
    fn new_cross(original: [usize; 4], left: usize, right: usize) -> Self {
        debug_assert_ne!(left, right);
        let mut out = Self {
            original,
            index: [usize::MAX; FAMILY_SLOTS],
            values: Vec::new(),
        };
        for left_delta in [1_isize, -1] {
            if left_delta < 0 && original[left] == 0 {
                continue;
            }
            for right_delta in [1_isize, -1] {
                if right_delta < 0 && original[right] == 0 {
                    continue;
                }
                let mut angular = original;
                angular[left] = angular[left].checked_add_signed(left_delta).unwrap();
                angular[right] = angular[right].checked_add_signed(right_delta).unwrap();
                out.add(angular);
            }
        }
        out
    }

    fn add(&mut self, angular: [usize; 4]) {
        let slot = family_slot(self.original, angular);
        if self.index[slot] != usize::MAX {
            return;
        }
        self.index[slot] = self.values.len();
        let len = angular.map(n_cart).iter().product();
        self.values.push(HessFamily {
            angular,
            values: vec![0.0; len],
        });
    }

    fn fill(&mut self, shells: [&Shell; 4], exponents: [f64; 4], scale: f64) {
        self.fill_kernel(shells, exponents, scale, EriKernel::Coulomb);
    }

    fn fill_kernel(
        &mut self,
        shells: [&Shell; 4],
        exponents: [f64; 4],
        scale: f64,
        kernel: EriKernel,
    ) {
        for family in &mut self.values {
            family.values.fill(0.0);
            let prim = |center: usize| {
                Prim::new(
                    exponents[center],
                    shells[center].center(),
                    family.angular[center],
                )
            };
            match kernel {
                EriKernel::Coulomb => rys::coulomb_into(
                    prim(0),
                    prim(1),
                    prim(2),
                    prim(3),
                    scale,
                    &mut family.values,
                ),
                EriKernel::Erf { omega } => rys::erf_coulomb_into(
                    prim(0),
                    prim(1),
                    prim(2),
                    prim(3),
                    omega,
                    scale,
                    &mut family.values,
                ),
                EriKernel::Erfc { omega } => crate::engine::os_eri::erfc_prim_into(
                    prim(0),
                    prim(1),
                    prim(2),
                    prim(3),
                    omega,
                    scale,
                    &mut family.values,
                ),
            }
        }
    }

    fn term_value(&self, term: DerivativeTerm) -> f64 {
        let angular = term.powers.map(|powers| powers.iter().sum());
        let family = &self.values[self.index[family_slot(self.original, angular)]];
        let dims = family.angular.map(n_cart);
        let index = ((cart_index(term.powers[0]) * dims[1] + cart_index(term.powers[1])) * dims[2]
            + cart_index(term.powers[2]))
            * dims[3]
            + cart_index(term.powers[3]);
        term.coefficient * family.values[index]
    }
}

struct ContractedErfcHessFamilies {
    original: [usize; 4],
    index: [usize; FAMILY_SLOTS],
    original_center: [usize; 4],
    values: Vec<HessFamily>,
}

impl ContractedErfcHessFamilies {
    fn evaluate(
        shells: [&Shell; 4],
        positions: &[usize],
        cross_only: Option<(usize, usize)>,
        omega: f64,
    ) -> Self {
        let original = shells.map(Shell::l);
        let c0: [Vec<f64>; 4] = std::array::from_fn(|c| {
            (0..shells[c].n_prim())
                .map(|p| shells[c].primitive_coeff(p))
                .collect()
        });
        let c1: [Vec<f64>; 4] = std::array::from_fn(|c| {
            (0..shells[c].n_prim())
                .map(|p| shells[c].primitive_coeff(p) * 2.0 * shells[c].exponents()[p])
                .collect()
        });
        let c2: [Vec<f64>; 4] = std::array::from_fn(|c| {
            (0..shells[c].n_prim())
                .map(|p| {
                    let two_a = 2.0 * shells[c].exponents()[p];
                    shells[c].primitive_coeff(p) * two_a * two_a
                })
                .collect()
        });
        let mut out = Self {
            original,
            index: [usize::MAX; FAMILY_SLOTS],
            original_center: [usize::MAX; 4],
            values: Vec::new(),
        };
        let mut build = |angular: [usize; 4], pow2a: [usize; 4]| -> usize {
            let len: usize = angular.map(n_cart).iter().product();
            let mut values = vec![0.0; len];
            let make = |c: usize| crate::engine::os_eri::ShellRef {
                center: shells[c].center(),
                l: angular[c],
                exps: shells[c].exponents(),
                coeffs: match pow2a[c] {
                    0 => &c0[c],
                    1 => &c1[c],
                    _ => &c2[c],
                },
            };
            crate::engine::os_eri::erfc_shell_into(
                make(0),
                make(1),
                make(2),
                make(3),
                omega,
                &mut values,
            );
            let id = out.values.len();
            out.values.push(HessFamily { angular, values });
            id
        };

        if let Some((left, right)) = cross_only {
            for ld in [1_isize, -1] {
                if ld < 0 && original[left] == 0 {
                    continue;
                }
                for rd in [1_isize, -1] {
                    if rd < 0 && original[right] == 0 {
                        continue;
                    }
                    let mut angular = original;
                    angular[left] = angular[left].checked_add_signed(ld).unwrap();
                    angular[right] = angular[right].checked_add_signed(rd).unwrap();
                    let slot = family_slot(original, angular);
                    if out.index[slot] == usize::MAX {
                        let mut pow2a = [0; 4];
                        pow2a[left] = usize::from(ld > 0);
                        pow2a[right] = usize::from(rd > 0);
                        out.index[slot] = build(angular, pow2a);
                    }
                }
            }
            return out;
        }

        for (li, &left) in positions.iter().enumerate() {
            let mut plus_two = original;
            plus_two[left] += 2;
            let slot_p2 = family_slot(original, plus_two);
            if out.index[slot_p2] == usize::MAX {
                let mut pow2a = [0; 4];
                pow2a[left] = 2;
                out.index[slot_p2] = build(plus_two, pow2a);
            }
            if out.original_center[left] == usize::MAX {
                let mut pow2a = [0; 4];
                pow2a[left] = 1;
                out.original_center[left] = build(original, pow2a);
            }
            if original[left] >= 2 {
                let mut minus_two = original;
                minus_two[left] -= 2;
                let slot_m2 = family_slot(original, minus_two);
                if out.index[slot_m2] == usize::MAX {
                    out.index[slot_m2] = build(minus_two, [0; 4]);
                }
            }
            for &right in &positions[li + 1..] {
                for ld in [1_isize, -1] {
                    if ld < 0 && original[left] == 0 {
                        continue;
                    }
                    for rd in [1_isize, -1] {
                        if rd < 0 && original[right] == 0 {
                            continue;
                        }
                        let mut angular = original;
                        angular[left] = angular[left].checked_add_signed(ld).unwrap();
                        angular[right] = angular[right].checked_add_signed(rd).unwrap();
                        let slot = family_slot(original, angular);
                        if out.index[slot] == usize::MAX {
                            let mut pow2a = [0; 4];
                            pow2a[left] = usize::from(ld > 0);
                            pow2a[right] = usize::from(rd > 0);
                            out.index[slot] = build(angular, pow2a);
                        }
                    }
                }
            }
        }
        out
    }

    fn term_value(&self, first: usize, second: usize, term: DerivativeTerm) -> f64 {
        let angular = term.powers.map(|powers| powers.iter().sum());
        let family_idx = if angular == self.original {
            debug_assert_eq!(first, second);
            self.original_center[first]
        } else {
            self.index[family_slot(self.original, angular)]
        };
        let family = &self.values[family_idx];
        let dims = family.angular.map(n_cart);
        let index = ((cart_index(term.powers[0]) * dims[1] + cart_index(term.powers[1])) * dims[2]
            + cart_index(term.powers[2]))
            * dims[3]
            + cart_index(term.powers[3]);
        term.coefficient * family.values[index]
    }
}

fn family_slot(original: [usize; 4], angular: [usize; 4]) -> usize {
    let mut slot = 0;
    for center in 0..4 {
        let delta = angular[center] as isize - original[center] as isize;
        debug_assert!((-2..=2).contains(&delta));
        slot = slot * 5 + (delta + 2) as usize;
    }
    slot
}

#[derive(Clone, Copy, Default)]
struct DerivativeTerm {
    powers: [[usize; 3]; 4],
    coefficient: f64,
}

fn second_derivative_terms(
    powers: [[usize; 3]; 4],
    first: usize,
    axis_a: usize,
    second: usize,
    axis_b: usize,
    exponents: [f64; 4],
) -> ([DerivativeTerm; 4], usize) {
    let mut first_terms = [DerivativeTerm::default(); 2];
    let mut first_len = 0;
    let mut raised = powers;
    raised[first][axis_a] += 1;
    first_terms[first_len] = DerivativeTerm {
        powers: raised,
        coefficient: 2.0 * exponents[first],
    };
    first_len += 1;
    if powers[first][axis_a] != 0 {
        let mut lowered = powers;
        lowered[first][axis_a] -= 1;
        first_terms[first_len] = DerivativeTerm {
            powers: lowered,
            coefficient: -(powers[first][axis_a] as f64),
        };
        first_len += 1;
    }

    let mut out = [DerivativeTerm::default(); 4];
    let mut len = 0;
    for term in &first_terms[..first_len] {
        let mut raised = term.powers;
        raised[second][axis_b] += 1;
        out[len] = DerivativeTerm {
            powers: raised,
            coefficient: term.coefficient * 2.0 * exponents[second],
        };
        len += 1;
        let power = term.powers[second][axis_b];
        if power != 0 {
            let mut lowered = term.powers;
            lowered[second][axis_b] -= 1;
            out[len] = DerivativeTerm {
                powers: lowered,
                coefficient: -term.coefficient * power as f64,
            };
            len += 1;
        }
    }
    (out, len)
}

/// Contract every independent center/axis Hessian component in one primitive
/// quartet sweep. The last real center is reconstructed from translational
/// invariance, and the upper triangle is reconstructed from Hessian symmetry.
fn quartet_hess_contract(
    shells: [&Shell; 4],
    real_positions: &[usize],
    cart_weights: &[f64],
) -> Vec<f64> {
    quartet_hess_contract_kernel(shells, real_positions, cart_weights, EriKernel::Coulomb)
}

fn quartet_hess_contract_kernel(
    shells: [&Shell; 4],
    real_positions: &[usize],
    cart_weights: &[f64],
    kernel: EriKernel,
) -> Vec<f64> {
    debug_assert!(real_positions.len() >= 2);
    let components = std::array::from_fn(|center| cart_components_ref(shells[center].l()));
    let dims: [usize; 4] = components.map(<[_]>::len);
    debug_assert_eq!(cart_weights.len(), dims.iter().product());
    let original = std::array::from_fn(|center| shells[center].l());
    let independent_positions = &real_positions[..real_positions.len() - 1];
    let nind_coord = independent_positions.len() * 3;
    let mut independent = vec![0.0; nind_coord * nind_coord];

    if let EriKernel::Erfc { omega } = kernel {
        let families =
            ContractedErfcHessFamilies::evaluate(shells, independent_positions, None, omega);
        let unit_exps = [0.5; 4];
        for ia in 0..dims[0] {
            for ib in 0..dims[1] {
                for ic in 0..dims[2] {
                    for id in 0..dims[3] {
                        let cart_index0 = ((ia * dims[1] + ib) * dims[2] + ic) * dims[3] + id;
                        let weight = cart_weights[cart_index0];
                        if weight == 0.0 {
                            continue;
                        }
                        let powers = [
                            components[0][ia],
                            components[1][ib],
                            components[2][ic],
                            components[3][id],
                        ];
                        for left in 0..nind_coord {
                            let first = independent_positions[left / 3];
                            let axis_a = left % 3;
                            for right in 0..=left {
                                let second = independent_positions[right / 3];
                                let axis_b = right % 3;
                                let (terms, len) = second_derivative_terms(
                                    powers, first, axis_a, second, axis_b, unit_exps,
                                );
                                let derivative = terms[..len]
                                    .iter()
                                    .map(|&term| families.term_value(first, second, term))
                                    .sum::<f64>();
                                independent[left * nind_coord + right] += weight * derivative;
                            }
                        }
                    }
                }
            }
        }
        for left in 0..nind_coord {
            for right in 0..left {
                independent[right * nind_coord + left] = independent[left * nind_coord + right];
            }
        }
        return expand_translational_hessian(&independent, real_positions.len());
    }

    let mut families = HessFamilies::new(original, independent_positions);

    for pa in 0..shells[0].n_prim() {
        for pb in 0..shells[1].n_prim() {
            for pc in 0..shells[2].n_prim() {
                for pd in 0..shells[3].n_prim() {
                    let primitive = [pa, pb, pc, pd];
                    let exponents =
                        std::array::from_fn(|center| shells[center].exponents()[primitive[center]]);
                    let scale = (0..4)
                        .map(|center| shells[center].primitive_coeff(primitive[center]))
                        .product::<f64>();
                    families.fill_kernel(shells, exponents, scale, kernel);

                    for ia in 0..dims[0] {
                        for ib in 0..dims[1] {
                            for ic in 0..dims[2] {
                                for id in 0..dims[3] {
                                    let cart_index0 =
                                        ((ia * dims[1] + ib) * dims[2] + ic) * dims[3] + id;
                                    let weight = cart_weights[cart_index0];
                                    if weight == 0.0 {
                                        continue;
                                    }
                                    let powers = [
                                        components[0][ia],
                                        components[1][ib],
                                        components[2][ic],
                                        components[3][id],
                                    ];
                                    for left in 0..nind_coord {
                                        let first = independent_positions[left / 3];
                                        let axis_a = left % 3;
                                        for right in 0..=left {
                                            let second = independent_positions[right / 3];
                                            let axis_b = right % 3;
                                            let (terms, len) = second_derivative_terms(
                                                powers, first, axis_a, second, axis_b, exponents,
                                            );
                                            let derivative = terms[..len]
                                                .iter()
                                                .map(|&term| families.term_value(term))
                                                .sum::<f64>();
                                            independent[left * nind_coord + right] +=
                                                weight * derivative;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for left in 0..nind_coord {
        for right in 0..left {
            independent[right * nind_coord + left] = independent[left * nind_coord + right];
        }
    }
    expand_translational_hessian(&independent, real_positions.len())
}

/// PySCF `CVHFnr_int2e_pp_q_cond` shell-pair factor for an ordered pair
/// `(i,j)`. It is the square root of the largest absolute diagonal `xx`, `yy`,
/// or `zz` element of `int2e_ip1ip2(i,j,i,j)` in function space.
///
/// This is built only when a screened direct Coulomb gradient plan is created;
/// the `O(n_shell^2)` setup replaces many orders more first-derivative quartet
/// evaluations in the subsequent direct map.
pub(crate) fn eri_ip1ip2_diagonal_bound(sa: &Shell, sb: &Shell) -> f64 {
    let shells = [sa, sb, sa, sb];
    let components = std::array::from_fn(|center| cart_components_ref(shells[center].l()));
    let dims: [usize; 4] = components.map(<[_]>::len);
    let ncart: usize = dims.iter().product();
    let original = std::array::from_fn(|center| shells[center].l());
    let mut cart: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; ncart]);
    let mut families = HessFamilies::new_cross(original, 0, 2);

    for pa in 0..sa.n_prim() {
        for pb in 0..sb.n_prim() {
            for pc in 0..sa.n_prim() {
                for pd in 0..sb.n_prim() {
                    let exponents = [
                        sa.exponents()[pa],
                        sb.exponents()[pb],
                        sa.exponents()[pc],
                        sb.exponents()[pd],
                    ];
                    let scale = sa.primitive_coeff(pa)
                        * sb.primitive_coeff(pb)
                        * sa.primitive_coeff(pc)
                        * sb.primitive_coeff(pd);
                    families.fill(shells, exponents, scale);

                    for ia in 0..dims[0] {
                        for ib in 0..dims[1] {
                            for ic in 0..dims[2] {
                                for id in 0..dims[3] {
                                    let index = ((ia * dims[1] + ib) * dims[2] + ic) * dims[3] + id;
                                    let powers = [
                                        components[0][ia],
                                        components[1][ib],
                                        components[2][ic],
                                        components[3][id],
                                    ];
                                    for axis in 0..3 {
                                        let (terms, len) = second_derivative_terms(
                                            powers, 0, axis, 2, axis, exponents,
                                        );
                                        cart[axis][index] += terms[..len]
                                            .iter()
                                            .map(|&term| families.term_value(term))
                                            .sum::<f64>();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let ni = sa.n_func();
    let nj = sb.n_func();
    let mut maximum = 1.0e-100_f64;
    for block in cart {
        let functions = to_func_eri(block, sa, sb, sa, sb);
        for i in 0..ni {
            for j in 0..nj {
                let diagonal = ((i * nj + j) * ni + i) * nj + j;
                maximum = maximum.max(functions[diagonal].abs());
            }
        }
    }
    maximum.sqrt()
}

fn expand_translational_hessian(independent: &[f64], ncenter: usize) -> Vec<f64> {
    let nind = ncenter - 1;
    let ncoord = nind * 3;
    debug_assert_eq!(independent.len(), ncoord * ncoord);
    let mut out = vec![0.0; ncenter * ncenter * 9];
    for left in 0..nind {
        for right in 0..nind {
            for axis_a in 0..3 {
                for axis_b in 0..3 {
                    out[hess_block_index(ncenter, left, right, axis_a, axis_b)] =
                        independent[(left * 3 + axis_a) * ncoord + right * 3 + axis_b];
                }
            }
        }
    }
    let dependent = ncenter - 1;
    for left in 0..nind {
        for axis_a in 0..3 {
            for axis_b in 0..3 {
                let value = -(0..nind)
                    .map(|right| independent[(left * 3 + axis_a) * ncoord + right * 3 + axis_b])
                    .sum::<f64>();
                out[hess_block_index(ncenter, left, dependent, axis_a, axis_b)] = value;
                out[hess_block_index(ncenter, dependent, left, axis_b, axis_a)] = value;
            }
        }
    }
    for axis_a in 0..3 {
        for axis_b in 0..3 {
            out[hess_block_index(ncenter, dependent, dependent, axis_a, axis_b)] = (0..nind)
                .flat_map(|left| {
                    (0..nind).map(move |right| {
                        independent[(left * 3 + axis_a) * ncoord + right * 3 + axis_b]
                    })
                })
                .sum();
        }
    }
    out
}

#[inline]
fn hess_block_index(
    ncenter: usize,
    first: usize,
    second: usize,
    axis_a: usize,
    axis_b: usize,
) -> usize {
    ((first * ncenter + second) * 3 + axis_a) * 3 + axis_b
}

fn scatter_pair_hessian(
    out: &mut HessianContract,
    blocks: &PairHessian,
    density: &[f64],
    shell_atoms: [usize; 2],
    operator_atom: Option<usize>,
) {
    for first in 0..2 {
        let first_targets = center_targets(shell_atoms[first], operator_atom);
        for second in 0..2 {
            let second_targets = center_targets(shell_atoms[second], operator_atom);
            for axis_a in 0..3 {
                for axis_b in 0..3 {
                    let block = &blocks[((first * 2 + second) * 3 + axis_a) * 3 + axis_b];
                    let value = dot(density, block);
                    for &(atom_a, scale_a) in &first_targets {
                        for &(atom_b, scale_b) in &second_targets {
                            out.add(
                                [atom_a, atom_b],
                                [axis_a, axis_b],
                                scale_a * scale_b * value,
                            );
                        }
                    }
                }
            }
        }
    }
}

fn center_targets(shell_atom: usize, operator_atom: Option<usize>) -> Vec<(usize, f64)> {
    let mut targets = vec![(shell_atom, 1.0)];
    if let Some(operator) = operator_atom {
        targets.push((operator, -1.0));
    }
    targets
}

fn cart_density(
    density: &[f64],
    nao: usize,
    offsets: [usize; 2],
    sa: &Shell,
    sb: &Shell,
) -> Vec<f64> {
    let na = sa.n_cart();
    let nb = sb.n_cart();
    let ta = shell_transform_ref(sa);
    let tb = shell_transform_ref(sb);
    let mut out = vec![0.0; na * nb];
    for a in 0..sa.n_func() {
        for b in 0..sb.n_func() {
            let value = density[(offsets[0] + a) * nao + offsets[1] + b];
            for ac in 0..na {
                let ca = ta.map_or((a == ac) as u8 as f64, |matrix| matrix[a * na + ac]);
                for bc in 0..nb {
                    let cb = tb.map_or((b == bc) as u8 as f64, |matrix| matrix[b * nb + bc]);
                    out[ac * nb + bc] += value * ca * cb;
                }
            }
        }
    }
    out
}

fn cart_rectangular(
    weights: &[f64],
    ncol: usize,
    offsets: [usize; 2],
    row_shell: &Shell,
    column_shell: &Shell,
) -> Vec<f64> {
    let nrow_cart = row_shell.n_cart();
    let ncol_cart = column_shell.n_cart();
    let row_transform = shell_transform_ref(row_shell);
    let column_transform = shell_transform_ref(column_shell);
    let mut out = vec![0.0; nrow_cart * ncol_cart];
    for row in 0..row_shell.n_func() {
        for column in 0..column_shell.n_func() {
            let value = weights[(offsets[0] + row) * ncol + offsets[1] + column];
            for row_cart in 0..nrow_cart {
                let row_coefficient = row_transform
                    .map_or((row == row_cart) as u8 as f64, |matrix| {
                        matrix[row * nrow_cart + row_cart]
                    });
                for column_cart in 0..ncol_cart {
                    let column_coefficient = column_transform
                        .map_or((column == column_cart) as u8 as f64, |matrix| {
                            matrix[column * ncol_cart + column_cart]
                        });
                    out[row_cart * ncol_cart + column_cart] +=
                        value * row_coefficient * column_coefficient;
                }
            }
        }
    }
    out
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn cart_2c_sym_density(
    gamma_2c: &[f64],
    naux: usize,
    offsets: [usize; 2],
    sa: &Shell,
    sb: &Shell,
) -> Vec<f64> {
    let na = sa.n_cart();
    let nb = sb.n_cart();
    let ta = shell_transform_ref(sa);
    let tb = shell_transform_ref(sb);
    let mut out = vec![0.0; na * nb];
    for a in 0..sa.n_func() {
        for b in 0..sb.n_func() {
            let p = offsets[0] + a;
            let q = offsets[1] + b;
            let value = 0.5 * (gamma_2c[p * naux + q] + gamma_2c[q * naux + p]);
            if value == 0.0 {
                continue;
            }
            for ac in 0..na {
                let ca = ta.map_or((a == ac) as u8 as f64, |matrix| matrix[a * na + ac]);
                for bc in 0..nb {
                    let cb = tb.map_or((b == bc) as u8 as f64, |matrix| matrix[b * nb + bc]);
                    out[ac * nb + bc] += value * ca * cb;
                }
            }
        }
    }
    out
}

fn cart_3c_density(
    gamma_3c: &[f64],
    nao: usize,
    naux: usize,
    offsets: [usize; 3],
    shells: [&Shell; 3],
) -> Vec<f64> {
    let [sa, sb, sc] = shells;
    let [na, nb, nc] = [sa.n_cart(), sb.n_cart(), sc.n_cart()];
    let ta = shell_transform_ref(sa);
    let tb = shell_transform_ref(sb);
    let tc = shell_transform_ref(sc);
    let mut out = vec![0.0; na * nb * nc];
    for a in 0..sa.n_func() {
        for b in 0..sb.n_func() {
            let i = offsets[0] + a;
            let j = offsets[1] + b;
            for c in 0..sc.n_func() {
                let p = offsets[2] + c;
                let value =
                    0.5 * (gamma_3c[(i * nao + j) * naux + p] + gamma_3c[(j * nao + i) * naux + p]);
                if value == 0.0 {
                    continue;
                }
                for ac in 0..na {
                    let ca = ta.map_or((a == ac) as u8 as f64, |matrix| matrix[a * na + ac]);
                    for bc in 0..nb {
                        let cb = tb.map_or((b == bc) as u8 as f64, |matrix| matrix[b * nb + bc]);
                        let cab = value * ca * cb;
                        for cc in 0..nc {
                            let cc_val =
                                tc.map_or((c == cc) as u8 as f64, |matrix| matrix[c * nc + cc]);
                            out[(ac * nb + bc) * nc + cc] += cab * cc_val;
                        }
                    }
                }
            }
        }
    }
    out
}

fn cart_quartet_density(
    gamma: &[f64],
    nao: usize,
    offsets: [usize; 4],
    shells: [&Shell; 4],
) -> Vec<f64> {
    let [sa, sb, sc, sd] = shells;
    let [na, nb, nc, nd] = [sa.n_cart(), sb.n_cart(), sc.n_cart(), sd.n_cart()];
    let ta = shell_transform_ref(sa);
    let tb = shell_transform_ref(sb);
    let tc = shell_transform_ref(sc);
    let td = shell_transform_ref(sd);
    let mut out = vec![0.0; na * nb * nc * nd];
    let idx =
        |i: usize, j: usize, k: usize, l: usize| -> usize { ((i * nao + j) * nao + k) * nao + l };
    for a in 0..sa.n_func() {
        let i = offsets[0] + a;
        for b in 0..sb.n_func() {
            let j = offsets[1] + b;
            for c in 0..sc.n_func() {
                let k = offsets[2] + c;
                for d in 0..sd.n_func() {
                    let l = offsets[3] + d;
                    let value = 0.125
                        * (gamma[idx(i, j, k, l)]
                            + gamma[idx(j, i, k, l)]
                            + gamma[idx(i, j, l, k)]
                            + gamma[idx(j, i, l, k)]
                            + gamma[idx(k, l, i, j)]
                            + gamma[idx(l, k, i, j)]
                            + gamma[idx(k, l, j, i)]
                            + gamma[idx(l, k, j, i)]);
                    if value == 0.0 {
                        continue;
                    }
                    for ac in 0..na {
                        let ca = ta.map_or((a == ac) as u8 as f64, |matrix| matrix[a * na + ac]);
                        for bc in 0..nb {
                            let cb =
                                tb.map_or((b == bc) as u8 as f64, |matrix| matrix[b * nb + bc]);
                            let cab = value * ca * cb;
                            for cc in 0..nc {
                                let cc_val =
                                    tc.map_or((c == cc) as u8 as f64, |matrix| matrix[c * nc + cc]);
                                let cabc = cab * cc_val;
                                for dc in 0..nd {
                                    let cd_val = td.map_or((d == dc) as u8 as f64, |matrix| {
                                        matrix[d * nd + dc]
                                    });
                                    out[((ac * nb + bc) * nc + cc) * nd + dc] += cabc * cd_val;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}
