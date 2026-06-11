// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! g-xTB dense exchange helpers.
//!
//! References: g-xTB SI Sec. 1.15, especially Eqs. 150-156.

use crate::error::{Error, Result};
use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
use mctc::env::Real;
use ndarray::{Array2, ArrayView2};

/// Universal interpolation formula from g-xTB SI Eq. 150.
pub fn mfx_average(x: Real, y: Real, xi: Real) -> Real {
    2.0_f64.powf(xi - 1.0) * (x * y).powf(0.5 * xi) / (x + y).powf(xi - 1.0)
}

/// Build the range-separated Mulliken Fock-exchange matrix from SI Eq. 153.
///
/// `gamma` is the AO-resolved `gamma^MFX` kernel after shell/atom parameters
/// have been expanded to AO indices. The direct four-index loop is deliberate:
/// it is the clearest first production form for binary parity probes, and the
/// compact Eq. 153 matrix identity can be introduced later as an optimization
/// after fixtures lock the semantics.
pub fn mfx_fock_matrix(
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    validate_square_same_shape("MFX overlap", overlap, density, gamma)?;
    let nao = overlap.nrows();
    let mut fock = Array2::zeros((nao, nao));
    for mu in 0..nao {
        for nu in 0..nao {
            let mut contracted = 0.0;
            for kappa in 0..nao {
                for lambda in 0..nao {
                    contracted += overlap[[mu, lambda]]
                        * density[[lambda, kappa]]
                        * overlap[[kappa, nu]]
                        * (gamma[[mu, kappa]]
                            + gamma[[mu, nu]]
                            + gamma[[lambda, kappa]]
                            + gamma[[lambda, nu]]);
                }
            }
            fock[[mu, nu]] = -0.25 * contracted;
        }
    }
    Ok(fock)
}

/// Evaluate `1/2 Tr(F_MFX o P)` from SI Eq. 152.
pub fn mfx_energy_from_fock(
    fock: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<Real> {
    if fock.dim() != density.dim() || fock.nrows() != fock.ncols() {
        return Err(Error::InvalidInput(format!(
            "MFX energy needs same square Fock/density shapes, got {:?} and {:?}",
            fock.dim(),
            density.dim()
        )));
    }
    Ok(0.5
        * fock
            .iter()
            .zip(density.iter())
            .map(|(f, p)| f * p)
            .sum::<Real>())
}

/// AO-gamma backed dense MFX contribution for the SCF dense-Fock hook.
///
/// This is the first production boundary for SI Eqs. 151-153. The remaining
/// g-xTB-specific work is to build the AO-expanded `gamma^MFX` matrix from the
/// decompiled shell Hubbard tables, range separation, and averaging rules.
#[derive(Debug, Clone)]
pub struct GxtbMfxDenseFock {
    gamma: Array2<Real>,
}

impl GxtbMfxDenseFock {
    pub fn from_ao_gamma(gamma: Array2<Real>) -> Result<Self> {
        if gamma.nrows() == 0 || gamma.nrows() != gamma.ncols() {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX AO gamma must be non-empty and square, got {:?}",
                gamma.dim()
            )));
        }
        Ok(Self { gamma })
    }

    pub fn gamma(&self) -> ArrayView2<'_, Real> {
        self.gamma.view()
    }

    fn validate_input(&self, input: DenseFockInput<'_>, fock_len: Option<usize>) -> Result<()> {
        let nao = self.gamma.nrows();
        if input.basis.nao() != nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX gamma has {nao} AOs but basis has {}",
                input.basis.nao()
            )));
        }
        if input.structure.natoms != input.basis.nsh_at.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX structure/basis atom count mismatch: {} atoms, {} basis atom shell counts",
                input.structure.natoms,
                input.basis.nsh_at.len()
            )));
        }
        if input.overlap.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX overlap shape {:?} does not match AO gamma shape {:?}",
                input.overlap.dim(),
                self.gamma.dim()
            )));
        }
        if input.nspin > input.density.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX input requests {} spin channels but only {} density matrices are available",
                input.nspin,
                input.density.len()
            )));
        }
        if let Some(fock_len) = fock_len {
            if input.nspin > fock_len {
                return Err(Error::InvalidInput(format!(
                    "g-xTB MFX input requests {} spin channels but only {fock_len} Fock matrices are available",
                    input.nspin
                )));
            }
        }
        for spin in 0..input.nspin {
            if input.density[spin].dim() != (nao, nao) {
                return Err(Error::InvalidInput(format!(
                    "g-xTB MFX density channel {spin} shape {:?} does not match AO gamma shape {:?}",
                    input.density[spin].dim(),
                    self.gamma.dim()
                )));
            }
        }
        Ok(())
    }
}

impl DenseFockContribution for GxtbMfxDenseFock {
    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()> {
        self.validate_input(input, Some(fock.len()))?;
        for spin in 0..input.nspin {
            if fock[spin].dim() != self.gamma.dim() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB MFX Fock channel {spin} shape {:?} does not match AO gamma shape {:?}",
                    fock[spin].dim(),
                    self.gamma.dim()
                )));
            }
            let delta = mfx_fock_matrix(
                input.overlap.view(),
                input.density[spin].view(),
                self.gamma.view(),
            )?;
            fock[spin] += &delta;
        }
        Ok(())
    }

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real> {
        self.validate_input(input, None)?;
        let mut energy = 0.0;
        for spin in 0..input.nspin {
            let fock = mfx_fock_matrix(
                input.overlap.view(),
                input.density[spin].view(),
                self.gamma.view(),
            )?;
            energy += mfx_energy_from_fock(fock.view(), input.density[spin].view())?;
        }
        Ok(energy)
    }
}

fn validate_square_same_shape(
    label: &str,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
) -> Result<()> {
    let shape = overlap.dim();
    if shape.0 != shape.1 || density.dim() != shape || gamma.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "{label} needs square overlap/density/gamma matrices with same shape, got {:?}, {:?}, {:?}",
            overlap.dim(),
            density.dim(),
            gamma.dim()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::r#type::Cgto;
    use crate::basis::BasisSet;
    use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;
    use ndarray::array;

    fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "{label}: got {actual:.16e}, expected {expected:.16e}, diff {diff:.3e}, tol {tol:.3e}"
        );
    }

    #[test]
    fn mfx_average_matches_si_eq_150() {
        let actual = mfx_average(4.0, 9.0, 2.0);
        let expected = 72.0 / 13.0;
        assert_close("SI Eq. 150 f_avg", actual, expected, 1.0e-15);
    }

    #[test]
    fn mfx_fock_matches_si_eq_153_for_two_ao_case() {
        let overlap = array![[1.0, 0.2], [0.2, 1.0]];
        let density = array![[0.8, 0.1], [0.1, 0.4]];
        let gamma = array![[0.7, 0.3], [0.3, 0.6]];

        let fock = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();

        assert_close("MFX F(0,0)", fock[[0, 0]], -0.5876, 1.0e-13);
        assert_close("MFX F(0,1)", fock[[0, 1]], -0.1479, 1.0e-13);
        assert_close("MFX F(1,0)", fock[[1, 0]], -0.1479, 1.0e-13);
        assert_close("MFX F(1,1)", fock[[1, 1]], -0.2732, 1.0e-13);

        let energy = mfx_energy_from_fock(fock.view(), density.view()).unwrap();
        assert_close(
            "SI Eq. 152 MFX energy",
            energy,
            -0.3044700000000001,
            1.0e-13,
        );
    }

    #[test]
    fn mfx_dense_fock_contribution_adds_eq_153_matrix_and_energy() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.1],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![0.9],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
            ],
        )
        .unwrap();
        let overlap = array![[1.0, 0.2], [0.2, 1.0]];
        let density = array![[0.8, 0.1], [0.1, 0.4]];
        let gamma = array![[0.7, 0.3], [0.3, 0.6]];
        let densities = vec![density.clone()];
        let mut fock = vec![array![[0.05, 0.01], [0.01, -0.02]]];

        let mut contribution = GxtbMfxDenseFock::from_ao_gamma(gamma.clone()).unwrap();
        let expected_delta = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();
        contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 1,
                },
                &mut fock,
            )
            .unwrap();

        for ((actual, base), delta) in fock[0]
            .iter()
            .zip([0.05, 0.01, 0.01, -0.02])
            .zip(expected_delta.iter())
        {
            assert_close(
                "MFX dense Fock contribution",
                actual - base,
                *delta,
                1.0e-13,
            );
        }

        let energy = contribution
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &overlap,
                density: &densities,
                nspin: 1,
            })
            .unwrap();
        assert_close(
            "MFX dense contribution energy",
            energy,
            mfx_energy_from_fock(expected_delta.view(), density.view()).unwrap(),
            1.0e-13,
        );
    }
}
