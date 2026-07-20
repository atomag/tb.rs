//! Source-ordered Cartesian AO and Lowdin coefficient boundary used by std2.

use algebra::lapack::eigenvalues_eigenvectors;
use mctc::env::Real;
use mctc::io::{Lattice, PeriodicBoundary, Structure};
use ndarray::Array2;

use tb::cutoff::lattice_translations_for_cutoff;
use tb::error::{Error, Result};
use tb::integral::overlap::{overlap_cgto_cartesian, Basis as OverlapBasis, MLAO, MSAO};
use tb::integral::overlap::{LMAP, LX};

use super::basis::StdaBasis;

#[derive(Debug)]
pub(crate) struct CartesianAoBasis {
    pub(crate) shell_offsets: Vec<usize>,
    pub(crate) ao_atom: Vec<usize>,
    pub(crate) nao: usize,
}

#[derive(Debug)]
pub(crate) struct SourceCartesianContext {
    pub(crate) cart_basis: CartesianAoBasis,
    pub(crate) lowdin: Array2<Real>,
    pub(crate) natoms: usize,
}

impl SourceCartesianContext {
    pub(crate) fn basis(&self) -> &CartesianAoBasis {
        &self.cart_basis
    }

    pub(crate) fn sqrt_overlap(&self) -> &Array2<Real> {
        &self.lowdin
    }

    pub(crate) fn lowdin_coefficients(
        &self,
        basis: &StdaBasis,
        coefficients: &Array2<Real>,
    ) -> Result<Array2<Real>> {
        let cartesian =
            source_cartesian_coefficients(basis, &self.cart_basis, coefficients)?;
        Ok(self.lowdin.dot(&cartesian))
    }
}

pub(crate) fn source_cartesian_context(
    basis: &StdaBasis,
    structure: &Structure,
) -> Result<SourceCartesianContext> {
    let cart_basis = cartesian_ao_basis(basis)?;
    let lattice = source_lattice(structure)?;
    let cart_overlap = cartesian_overlap_matrix(basis, structure, lattice, &cart_basis)?;
    let lowdin = lowdin_factor(&cart_overlap)?;
    Ok(SourceCartesianContext {
        cart_basis,
        lowdin,
        natoms: structure.natoms,
    })
}

pub(crate) fn source_cartesian_coefficients(
    basis: &StdaBasis,
    cart_basis: &CartesianAoBasis,
    coefficients: &Array2<Real>,
) -> Result<Array2<Real>> {
    cartesian_coefficients_from_spherical(basis, cart_basis, coefficients)
}

fn lowdin_factor(overlap: &Array2<Real>) -> Result<Array2<Real>> {
    let (values, vectors) = eigenvalues_eigenvectors(overlap)
        .map_err(|err| Error::Linalg(format!("sTDA overlap diagonalization failed: {err}")))?;
    let n = values.len();
    let mut sqrt_overlap = Array2::zeros((n, n));
    for k in 0..n {
        if values[k] <= 1.0e-10 {
            return Err(Error::Numerical(format!(
                "sTDA overlap has non-positive eigenvalue {}",
                values[k]
            )));
        }
        let root = values[k].sqrt();
        for i in 0..n {
            for j in 0..n {
                sqrt_overlap[[i, j]] += vectors[[i, k]] * root * vectors[[j, k]];
            }
        }
    }
    Ok(sqrt_overlap)
}

fn source_lattice(structure: &Structure) -> Result<Option<&Lattice>> {
    if structure.periodic == PeriodicBoundary::None {
        return Ok(None);
    }

    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("sTDA-xTB PBC requires a lattice".to_string()))?;
    if !lattice.volume.is_finite() || lattice.volume <= 0.0 {
        return Err(Error::InvalidInput(
            "sTDA-xTB PBC requires a finite non-singular lattice".to_string(),
        ));
    }
    Ok(Some(lattice))
}

pub(crate) fn cartesian_ao_basis(basis: &StdaBasis) -> Result<CartesianAoBasis> {
    let mut shell_offsets = Vec::with_capacity(basis.shells().len());
    let mut ao_atom = Vec::new();
    let mut nao = 0;
    for shell in basis.shells() {
        if shell.angular > 3 {
            return Err(Error::UnsupportedProperty(format!(
                "STDA g-xTB Cartesian Lowdin charges support up to f shells, got l={}",
                shell.angular
            )));
        }
        shell_offsets.push(nao);
        let ncart = MLAO[shell.angular];
        ao_atom.extend(std::iter::repeat_n(shell.atom, ncart));
        nao += ncart;
    }
    Ok(CartesianAoBasis {
        shell_offsets,
        ao_atom,
        nao,
    })
}

fn cartesian_overlap_matrix(
    basis: &StdaBasis,
    structure: &Structure,
    lattice: Option<&Lattice>,
    cart_basis: &CartesianAoBasis,
) -> Result<Array2<Real>> {
    let mut overlap = Array2::zeros((cart_basis.nao, cart_basis.nao));
    let cutoff = <StdaBasis as OverlapBasis>::cutoff(basis);
    let translations = if lattice.is_some() {
        lattice_translations_for_cutoff(structure, cutoff)?
    } else {
        vec![[0.0, 0.0, 0.0]]
    };
    let cutoff2 = cutoff * cutoff;
    let intcut = <StdaBasis as OverlapBasis>::intcut(basis);

    for (ish, shell_i) in basis.shells().iter().enumerate() {
        let pos_i = &structure.positions[shell_i.atom];
        let ii = cart_basis.shell_offsets[ish];
        for (jsh, shell_j) in basis.shells().iter().enumerate() {
            let pos_j = &structure.positions[shell_j.atom];
            let jj = cart_basis.shell_offsets[jsh];
            for trans in &translations {
                let vec = [
                    pos_i[0] - pos_j[0] - trans[0],
                    pos_i[1] - pos_j[1] - trans[1],
                    pos_i[2] - pos_j[2] - trans[2],
                ];
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
                if r2 > cutoff2 {
                    continue;
                }

                let block =
                    overlap_cgto_cartesian(&shell_j.cgto, &shell_i.cgto, r2, &vec, intcut);
                let ncart_i = MLAO[shell_i.angular];
                let ncart_j = MLAO[shell_j.angular];
                for iao_std2 in 0..ncart_i {
                    let iao_rust = std2_to_rust_cartesian_local(shell_i.angular, iao_std2);
                    for jao_std2 in 0..ncart_j {
                        let jao_rust =
                            std2_to_rust_cartesian_local(shell_j.angular, jao_std2);
                        overlap[[jj + jao_std2, ii + iao_std2]] +=
                            block[[jao_rust, iao_rust]];
                    }
                }
            }
        }
    }

    Ok(overlap)
}

pub(crate) fn std2_to_rust_cartesian_local(angular: usize, local: usize) -> usize {
    match angular {
        1 => [2, 0, 1][local],
        _ => local,
    }
}

pub(crate) fn std2_cartesian_exponents(angular: usize, local: usize) -> [usize; 3] {
    let rust_local = std2_to_rust_cartesian_local(angular, local);
    let offset = LMAP[angular] + rust_local;
    [LX[0][offset], LX[1][offset], LX[2][offset]]
}

pub(crate) fn cartesian_coefficients_from_spherical(
    basis: &StdaBasis,
    cart_basis: &CartesianAoBasis,
    coeff: &Array2<Real>,
) -> Result<Array2<Real>> {
    let mut cart = Array2::zeros((cart_basis.nao, coeff.ncols()));

    for (ish, shell) in basis.shells().iter().enumerate() {
        let sph_start = <StdaBasis as OverlapBasis>::iao_sh(basis, ish);
        let cart_start = cart_basis.shell_offsets[ish];
        if shell.angular > 3 {
            return Err(Error::UnsupportedProperty(format!(
                "STDA g-xTB Cartesian coefficient transform supports up to f shells, got l={}",
                shell.angular
            )));
        }
        let nspherical = MSAO[shell.angular];
        let ncartesian = MLAO[shell.angular];
        let mut spherical = vec![0.0; nspherical];
        let mut rust_cartesian = vec![0.0; ncartesian];
        for mo in 0..coeff.ncols() {
            for local in 0..nspherical {
                spherical[local] = coeff[[sph_start + local, mo]];
            }
            // Source-exact transpose of D_TRAFO/F_TRAFO from
            // ref/tblite/src/tblite/integral/trafo.f90. The separate local
            // permutation preserves std2's x,y,z Cartesian ordering for p.
            tb::integral::overlap::spherical_coefficients_to_cartesian(
                shell.angular,
                &spherical,
                &mut rust_cartesian,
            )
            .map_err(|err| Error::Integral(err.to_string()))?;
            for std2_local in 0..ncartesian {
                let rust_local = std2_to_rust_cartesian_local(shell.angular, std2_local);
                cart[[cart_start + std2_local, mo]] = rust_cartesian[rust_local];
            }
        }
    }

    Ok(cart)
}
