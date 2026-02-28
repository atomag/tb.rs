//! Multipole integrals
//!
//! Reference: tblite/src/tblite/integral/multipole.f90

use mctc::env::{Error as MctcError, Real};
use mctc::io::{Lattice, Structure};
use ndarray::Array2;

use crate::basis::r#type::BasisSet;
use crate::basis::r#type::Cgto;
use crate::integral::dipole::{self, Basis as DipoleBasis, DipoleIntegrals};
use crate::integral::overlap::{self, Basis as OverlapBasis};
use crate::integral::quadrupole::QuadrupoleIntegrals;

/// Multipole integrals container
pub struct MultipoleIntegrals {
    /// Monopole (overlap) integrals
    pub overlap: Array2<Real>,
    /// Dipole integrals [x, y, z]
    pub dipole: DipoleIntegrals,
    /// Quadrupole integrals [xx, xy, xz, yy, yz, zz]
    pub quadrupole: QuadrupoleIntegrals,
}

struct BasisAdapter<'a> {
    basis: &'a BasisSet,
    ntypes: usize,
}

impl<'a> BasisAdapter<'a> {
    fn new(basis: &'a BasisSet) -> Self {
        let ntypes = basis.nsh_id.len();
        Self { basis, ntypes }
    }

    fn validate_for_structure(basis: &BasisSet, structure: &Structure) -> mctc::env::Result<()> {
        if basis.nsh_id.is_empty() {
            return Err(MctcError::InvalidInput(
                "basis.nsh_id is empty; cannot map shell types to species".to_string(),
            ));
        }

        for iat in 0..structure.natoms {
            let nsh_at = *basis.nsh_at.get(iat).ok_or_else(|| {
                MctcError::InvalidInput(format!(
                    "missing nsh_at mapping for atom {} (natoms={})",
                    iat, structure.natoms
                ))
            })?;
            let ish_at = *basis.ish_at.get(iat).ok_or_else(|| {
                MctcError::InvalidInput(format!(
                    "missing ish_at mapping for atom {} (natoms={})",
                    iat, structure.natoms
                ))
            })?;

            for local_ish in 0..nsh_at {
                let ish = ish_at + local_ish;
                let ityp = *basis.sh2type.get(ish).ok_or_else(|| {
                    MctcError::InvalidInput(format!(
                        "missing sh2type mapping for global shell {}",
                        ish
                    ))
                })?;
                if ityp >= basis.nsh_id.len() {
                    return Err(MctcError::InvalidInput(format!(
                        "invalid shell type index {} for shell {} (nsh_id len {})",
                        ityp,
                        ish,
                        basis.nsh_id.len()
                    )));
                }

                let nsh_for_type = basis.nsh_id[ityp];
                if local_ish >= nsh_for_type {
                    return Err(MctcError::InvalidInput(format!(
                        "local shell {} out of range for type {} (nsh_id={})",
                        local_ish, ityp, nsh_for_type
                    )));
                }

                let idx = local_ish
                    .checked_mul(basis.nsh_id.len())
                    .and_then(|v| v.checked_add(ityp))
                    .ok_or_else(|| {
                        MctcError::InvalidInput(format!(
                            "cgto index overflow for local shell {} type {}",
                            local_ish, ityp
                        ))
                    })?;
                let shells = basis.cgtos.get(idx).ok_or_else(|| {
                    MctcError::InvalidInput(format!(
                        "missing cgtos entry for local shell {} type {} (flat index {})",
                        local_ish, ityp, idx
                    ))
                })?;
                if shells.is_empty() {
                    return Err(MctcError::InvalidInput(format!(
                        "missing CGTO mapping for local shell {} type {}",
                        local_ish, ityp
                    )));
                }
            }
        }

        Ok(())
    }

    fn cgto_for_shell(&self, ish: usize, ityp: usize) -> &Cgto {
        let idx = ish
            .checked_mul(self.ntypes)
            .and_then(|v| v.checked_add(ityp))
            .expect("validated basis: cgto index overflow");
        self.basis
            .cgtos
            .get(idx)
            .and_then(|shells| shells.first())
            .expect("validated basis: missing CGTO mapping")
    }
}

impl<'a> OverlapBasis for BasisAdapter<'a> {
    fn nao(&self) -> usize {
        self.basis.nao()
    }

    fn nsh_id(&self, izp: usize) -> usize {
        *self
            .basis
            .nsh_id
            .get(izp)
            .expect("validated basis: missing nsh_id mapping")
    }

    fn nsh_at(&self, iat: usize) -> usize {
        *self
            .basis
            .nsh_at
            .get(iat)
            .expect("validated basis: missing nsh_at mapping")
    }

    fn ish_at(&self, iat: usize) -> usize {
        *self
            .basis
            .ish_at
            .get(iat)
            .expect("validated basis: missing ish_at mapping")
    }

    fn sh2type(&self, ish: usize) -> usize {
        *self
            .basis
            .sh2type
            .get(ish)
            .expect("validated basis: missing sh2type mapping")
    }

    fn iao_sh(&self, ish: usize) -> usize {
        *self
            .basis
            .iao_sh
            .get(ish)
            .expect("validated basis: missing iao_sh mapping")
    }

    fn cgto(&self, ish: usize, izp: usize) -> &Cgto {
        self.cgto_for_shell(ish, izp)
    }

    fn intcut(&self) -> Real {
        self.basis.intcut
    }

    fn cutoff(&self) -> Real {
        self.basis.realspace_cutoff(None)
    }
}

impl<'a> DipoleBasis for BasisAdapter<'a> {
    fn nao(&self) -> usize {
        self.basis.nao()
    }

    fn nsh_id(&self, izp: usize) -> usize {
        *self
            .basis
            .nsh_id
            .get(izp)
            .expect("validated basis: missing nsh_id mapping")
    }

    fn nsh_at(&self, iat: usize) -> usize {
        *self
            .basis
            .nsh_at
            .get(iat)
            .expect("validated basis: missing nsh_at mapping")
    }

    fn ish_at(&self, iat: usize) -> usize {
        *self
            .basis
            .ish_at
            .get(iat)
            .expect("validated basis: missing ish_at mapping")
    }

    fn sh2type(&self, ish: usize) -> usize {
        *self
            .basis
            .sh2type
            .get(ish)
            .expect("validated basis: missing sh2type mapping")
    }

    fn iao_sh(&self, ish: usize) -> usize {
        *self
            .basis
            .iao_sh
            .get(ish)
            .expect("validated basis: missing iao_sh mapping")
    }

    fn cgto(&self, ish: usize, izp: usize) -> &Cgto {
        self.cgto_for_shell(ish, izp)
    }

    fn intcut(&self) -> Real {
        self.basis.intcut
    }

    fn cutoff(&self) -> Real {
        self.basis.realspace_cutoff(None)
    }
}

/// Compute all multipole integrals
pub fn compute_multipole(
    basis: &BasisSet,
    structure: &Structure,
    lattice: Option<&Lattice>,
) -> mctc::env::Result<MultipoleIntegrals> {
    BasisAdapter::validate_for_structure(basis, structure)?;
    let adapter = BasisAdapter::new(basis);
    let overlap = overlap::compute_overlap(&adapter, structure, lattice)?;
    let dipole = dipole::compute_dipole(&adapter, structure, lattice)?;
    let quadrupole = crate::integral::quadrupole::compute_quadrupole(basis, structure, lattice)?;

    Ok(MultipoleIntegrals {
        overlap,
        dipole,
        quadrupole,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_multipole_fails_on_missing_cgto_mapping() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut broken_basis = basis.clone();
        let ish = broken_basis.ish_at[0];
        let ityp = broken_basis.sh2type[ish];
        let idx = ityp;
        broken_basis.cgtos[idx].clear();

        let result = compute_multipole(&broken_basis, &structure, None);
        assert!(
            result.is_err(),
            "missing shell/type mapping must fail explicitly"
        );
        let err = result.err().unwrap();
        match err {
            MctcError::InvalidInput(msg) => assert!(msg.contains("missing CGTO mapping")),
            other => panic!("expected InvalidInput error, got {:?}", other),
        }
    }
}
