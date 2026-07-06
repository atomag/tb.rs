//! Mulliken population analysis
//!
//! Reference: tblite/src/tblite/wavefunction/mulliken.f90

use crate::basis::BasisSet;
use crate::wavefunction::spin::{updown_to_magnet_2, updown_to_magnet_3};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

/// Compute shell-resolved Mulliken charges.
///
/// `smat` is the overlap matrix [nao, nao], `pmat` is the density matrix [nao, nao, nspin].
/// `n0sh` is the reference shell occupation `[nsh]`.
/// Output `qsh` has shape [nsh, nspin] (converted to [charge, magnet] representation).
pub fn get_mulliken_shell_charges(
    basis: &BasisSet,
    smat: &Array2<Real>,
    pmat: &Array3<Real>,
    n0sh: &Array1<Real>,
) -> Array2<Real> {
    let nsh = basis.nsh();
    let nao = basis.nao();
    let nspin = pmat.shape()[2];
    let mut qsh = Array2::<Real>::zeros((nsh, nspin));

    if nao == 0 || nsh == 0 {
        return qsh;
    }

    for spin in 0..nspin {
        for iao in 0..nao {
            let mut pao = 0.0;
            for jao in 0..nao {
                pao += pmat[[jao, iao, spin]] * smat[[jao, iao]];
            }
            let ish = basis.ao2sh[iao];
            qsh[[ish, spin]] -= pao;
        }
    }

    // Convert from [up, down] to [charge, magnet] representation
    updown_to_magnet_2(&mut qsh);
    // Add reference shell occupations to charge component
    for ish in 0..nsh.min(n0sh.len()) {
        qsh[[ish, 0]] += n0sh[ish];
    }

    qsh
}

/// Compute atomic multipoles (dipole, quadrupole, etc.) from density matrix.
///
/// `mpmat` has shape [n_cart, nao, nao] containing multipole integrals:
/// - component 0: charge (same as overlap)
/// - components 1-3: dipole (x, y, z)
/// - components 4-9: quadrupole (xx, xy, yy, xz, yz, zz)
///
/// Output `mpat` has shape [n_cart, nat, nspin] (converted to [charge, magnet] representation).
pub fn get_mulliken_atomic_multipoles(
    basis: &BasisSet,
    mpmat: &Array3<Real>,
    pmat: &Array3<Real>,
) -> Array3<Real> {
    let nat = basis.sh2at.len();
    let nao = basis.nao();
    let nspin = pmat.shape()[2];
    let n_cart = mpmat.shape()[0];
    let mut mpat = Array3::<Real>::zeros((n_cart, nat, nspin));

    if nao == 0 || nat == 0 || n_cart == 0 {
        return mpat;
    }

    for spin in 0..nspin {
        for iao in 0..nao {
            let mut pao = vec![0.0; n_cart];
            for jao in 0..nao {
                let p_jao_iao = pmat[[jao, iao, spin]];
                for k in 0..n_cart {
                    pao[k] += p_jao_iao * mpmat[[k, jao, iao]];
                }
            }
            let iat = basis.ao2at[iao];
            for k in 0..n_cart {
                mpat[[k, iat, spin]] -= pao[k];
            }
        }
    }

    // Convert from [up, down] to [charge, magnet] representation
    updown_to_magnet_3(&mut mpat);

    mpat
}

/// Compute atomic charges from shell-resolved charges.
///
/// Reference: tblite/src/tblite/scf/iterator.f90::get_qat_from_qsh
///
/// `qsh` has shape [nsh, nspin] (in charge,magnet representation).
/// Output `qat` has shape [nat, nspin].
/// The conversion sums shell charges to get atomic charges:
///   qat(iat, ispin) = sum_{ish where sh2at(ish) = iat} qsh(ish, ispin)
pub fn get_qat_from_qsh(basis: &BasisSet, qsh: &Array2<Real>) -> Array1<Real> {
    let nat = basis.sh2at.iter().copied().max().unwrap_or(0) + 1;
    let nsh = basis.nsh();
    let nspin = qsh.ncols();

    let mut qat = Array2::zeros((nat, nspin));

    // Accumulate shell charges to atoms
    for ish in 0..nsh {
        let iat = basis.sh2at[ish];
        for ispin in 0..nspin {
            qat[[iat, ispin]] += qsh[[ish, ispin]];
        }
    }

    // Return atomic charges for spin channel 0 (charge only)
    // For the CEH model, we use the charge component (first column)
    qat.column(0).to_owned()
}

/// Compute shell-resolved multipoles from density matrix.
///
/// Same as `get_mulliken_atomic_multipoles` but accumulates by shell instead of atom.
/// Output `mpat` has shape [n_cart, nsh, nspin].
pub fn get_mulliken_shell_multipoles(
    basis: &BasisSet,
    mpmat: &Array3<Real>,
    pmat: &Array3<Real>,
) -> Array3<Real> {
    let nsh = basis.nsh();
    let nao = basis.nao();
    let nspin = pmat.shape()[2];
    let n_cart = mpmat.shape()[0];
    let mut mpat = Array3::<Real>::zeros((n_cart, nsh, nspin));

    if nao == 0 || nsh == 0 || n_cart == 0 {
        return mpat;
    }

    for spin in 0..nspin {
        for iao in 0..nao {
            let mut pao = vec![0.0; n_cart];
            for jao in 0..nao {
                let p_jao_iao = pmat[[jao, iao, spin]];
                for k in 0..n_cart {
                    pao[k] += p_jao_iao * mpmat[[k, jao, iao]];
                }
            }
            let ish = basis.ao2sh[iao];
            for k in 0..n_cart {
                mpat[[k, ish, spin]] -= pao[k];
            }
        }
    }

    // Convert from [up, down] to [charge, magnet] representation
    updown_to_magnet_3(&mut mpat);

    mpat
}

/// Compute molecular dipole moment from atomic charges and dipoles.
///
/// `qat` has shape `[nat]`, `dpat` has shape `[3, nat]`.
/// Returns dipole moment `[3]` in Cartesian coordinates.
pub fn get_molecular_dipole_moment(
    mol: &Structure,
    qat: &Array1<Real>,
    dpat: &Array2<Real>,
) -> [Real; 3] {
    let nat = mol.natoms;
    let mut dpmom = [0.0; 3];

    for iat in 0..nat {
        let pos = &mol.positions[iat];
        dpmom[0] += pos.x * qat[iat] + dpat[[0, iat]];
        dpmom[1] += pos.y * qat[iat] + dpat[[1, iat]];
        dpmom[2] += pos.z * qat[iat] + dpat[[2, iat]];
    }

    dpmom
}

/// Compute molecular quadrupole moment from atomic charges, dipoles, and quadrupoles.
///
/// Uses the traceless Cartesian quadrupole convention.
/// `qat` shape `[nat]`, `dpat` shape `[3, nat]`, `qpat` shape `[6, nat]` (xx, xy, yy, xz, yz, zz).
/// Returns quadrupole moment `[6]` in Cartesian order (xx, xy, xz, yy, yz, zz).
pub fn get_molecular_quadrupole_moment(
    mol: &Structure,
    qat: &Array1<Real>,
    dpat: &Array2<Real>,
    qpat: &Array2<Real>,
) -> [Real; 6] {
    let nat = mol.natoms;
    let mut qpmom = [0.0; 6];

    for iat in 0..nat {
        let pos = &mol.positions[iat];
        let x = pos.x;
        let y = pos.y;
        let z = pos.z;

        // vec = r * q (position times charge)
        let vec0 = x * qat[iat];
        let vec1 = y * qat[iat];
        let vec2 = z * qat[iat];

        // dpat components
        let dx = dpat[[0, iat]];
        let dy = dpat[[1, iat]];
        let dz = dpat[[2, iat]];

        // Build Cartesian quadrupole before traceless conversion
        // cart indices: [0]=xx, [1]=xy, [2]=yy, [3]=xz, [4]=yz, [5]=zz
        let mut cart = [0.0; 6];

        // diagonal terms involve vec + 2*dpat
        cart[0] = x * (vec0 + 2.0 * dx); // xx
        cart[2] = y * (vec1 + 2.0 * dy); // yy
        cart[5] = z * (vec2 + 2.0 * dz); // zz

        // off-diagonal terms
        cart[1] = x * (vec1 + dy) + dx * y; // xy = x*(y*q + dy) + dx*y
        cart[3] = x * (vec2 + dz) + dx * z; // xz
        cart[4] = y * (vec2 + dz) + dy * z; // yz

        // Convert to traceless quadrupole
        let tr = 0.5 * (cart[0] + cart[2] + cart[5]);
        cart[0] = 1.5 * cart[0] - tr; // xx
        cart[1] = 3.0 * cart[1]; // xy
        cart[2] = 1.5 * cart[2] - tr; // yy
        cart[3] = 3.0 * cart[3]; // xz
        cart[4] = 3.0 * cart[4]; // yz
        cart[5] = 1.5 * cart[5] - tr; // zz

        // Add atomic quadrupole contributions
        for k in 0..6 {
            qpmom[k] += qpat[[k, iat]] + cart[k];
        }
    }

    qpmom
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Structure;
    use nalgebra::Point3;
    use ndarray::Array3;

    #[test]
    fn test_mulliken_shell_charges_zeros() {
        // Minimal test with empty basis
        let basis = BasisSet::default();
        let smat = Array2::zeros((0, 0));
        let pmat = Array3::zeros((0, 0, 1));
        let n0sh = Array1::zeros(0);

        let qsh = get_mulliken_shell_charges(&basis, &smat, &pmat, &n0sh);
        assert_eq!(qsh.shape(), &[0, 1]);
    }

    #[test]
    fn test_molecular_dipole_zero() {
        // Test that zero charges and dipoles give zero dipole
        let structure =
            Structure::new(vec![mctc::io::Element::H], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let qat = Array1::zeros(1);
        let dpat = Array2::zeros((3, 1));

        let dpmom = get_molecular_dipole_moment(&structure, &qat, &dpat);
        assert!((dpmom[0].abs() + dpmom[1].abs() + dpmom[2].abs()) < 1e-10);
    }

    #[test]
    fn test_molecular_quadrupole_zero() {
        // Test that zero multipoles give zero quadrupole
        let structure =
            Structure::new(vec![mctc::io::Element::H], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let qat = Array1::zeros(1);
        let dpat = Array2::zeros((3, 1));
        let qpat = Array2::zeros((6, 1));

        let qpmom = get_molecular_quadrupole_moment(&structure, &qat, &dpat, &qpat);
        for &val in &qpmom {
            assert!(val.abs() < 1e-10);
        }
    }
}
