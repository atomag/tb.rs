use mctc::io::Structure;

use crate::error::Result;

use super::d4::D4Dispersion;
use dftd3::{D3DampingScheme, D3Dispersion};

/// Physical family of an installed dispersion correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DispersionKind {
    /// No dispersion correction.
    None,
    /// Charge-independent DFT-D3.
    D3,
    /// Charge-dependent DFT-D4 family.
    D4,
}

/// Closed owner for every dispersion correction supported by maintained xTB calculators.
///
/// Concrete backends remain boxed so the owner has a compact two-word representation. Every
/// operation dispatches through one exhaustive enum match and then calls a concrete backend.
#[derive(Debug)]
pub enum DispersionCorrection {
    /// No dispersion correction.
    None,
    /// Charge-independent DFT-D3 correction, evaluated entirely outside SCF.
    D3(Box<D3Dispersion>),
    /// Charge-dependent DFT-D4-family correction.
    D4(Box<D4Dispersion>),
}

impl Default for DispersionCorrection {
    fn default() -> Self {
        Self::None
    }
}

impl From<D3Dispersion> for DispersionCorrection {
    fn from(value: D3Dispersion) -> Self {
        Self::D3(Box::new(value))
    }
}

impl From<D4Dispersion> for DispersionCorrection {
    fn from(value: D4Dispersion) -> Self {
        Self::D4(Box::new(value))
    }
}

impl DispersionCorrection {
    /// Return the selected physical family.
    #[inline]
    pub const fn kind(&self) -> DispersionKind {
        match self {
            Self::None => DispersionKind::None,
            Self::D3(_) => DispersionKind::D3,
            Self::D4(_) => DispersionKind::D4,
        }
    }

    /// Return the stable user-facing model name.
    #[inline]
    pub const fn model_name(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::D3(model) => match model.damping_parameters().scheme() {
                D3DampingScheme::Bj => "DFT-D3(BJ)",
                D3DampingScheme::Zero => "DFT-D3(0)",
                D3DampingScheme::ModifiedBj => "DFT-D3(BJM)",
                D3DampingScheme::ModifiedZero => "DFT-D3(0M)",
                D3DampingScheme::OptimizedPower => "DFT-D3(OP)",
                D3DampingScheme::Cso => "DFT-D3(CSO)",
                D3DampingScheme::Z => "DFT-D3(Z)",
            },
            Self::D4(_) => "DFT-D4",
        }
    }

    /// Borrow the concrete D4 backend admitted to the electronic SCF path.
    #[inline]
    pub fn scf_d4(&self) -> Option<&D4Dispersion> {
        match self {
            Self::D4(model) => Some(model.as_ref()),
            Self::None | Self::D3(_) => None,
        }
    }

    /// Reconstruct the selected backend for a same-topology geometry.
    pub fn rebuilt_for_geometry(&self, structure: &Structure) -> Result<Self> {
        match self {
            Self::None => Ok(Self::None),
            Self::D3(model) => Ok(Self::from(
                D3Dispersion::new_with_damping(model.damping_parameters(), structure)?
                    .with_cutoff(model.cutoff())?,
            )),
            Self::D4(model) => Ok(Self::from(model.rebuilt_for_geometry(structure)?)),
        }
    }
}

mod runtime;

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    fn hydrogen_dimer() -> Structure {
        Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap()
    }

    #[test]
    fn closed_owner_has_compact_two_word_layout() {
        assert_eq!(
            std::mem::size_of::<DispersionCorrection>(),
            2 * std::mem::size_of::<usize>()
        );
    }

    #[test]
    fn d3_damping_family_survives_geometry_rebuild() {
        let structure = hydrogen_dimer();
        for (scheme, label) in [
            (D3DampingScheme::Bj, "DFT-D3(BJ)"),
            (D3DampingScheme::Zero, "DFT-D3(0)"),
            (D3DampingScheme::ModifiedBj, "DFT-D3(BJM)"),
            (D3DampingScheme::ModifiedZero, "DFT-D3(0M)"),
            (D3DampingScheme::OptimizedPower, "DFT-D3(OP)"),
            (D3DampingScheme::Cso, "DFT-D3(CSO)"),
        ] {
            let correction = DispersionCorrection::from(
                D3Dispersion::for_method_with_damping("PBE", scheme, &structure).unwrap(),
            );
            assert_eq!(correction.model_name(), label);
            let rebuilt = correction.rebuilt_for_geometry(&structure).unwrap();
            assert_eq!(rebuilt.model_name(), label);
        }

        let z = DispersionCorrection::from(
            D3Dispersion::new_with_damping(
                dftd3::D3DampingParameters::Z(dftd3::D3ZParameters::new(1.0, 1.0, 0.0, 200770.0)),
                &structure,
            )
            .unwrap(),
        );
        assert_eq!(z.model_name(), "DFT-D3(Z)");
        assert_eq!(
            z.rebuilt_for_geometry(&structure).unwrap().model_name(),
            "DFT-D3(Z)"
        );
    }

    #[test]
    fn only_d4_is_exposed_to_electronic_scf() {
        let structure = hydrogen_dimer();
        let none = DispersionCorrection::None;
        let d3 = DispersionCorrection::from(D3Dispersion::pbe_bj(&structure).unwrap());
        let d4 = DispersionCorrection::from(D4Dispersion::from_gfn2(&structure));

        assert_eq!(none.kind(), DispersionKind::None);
        assert_eq!(d3.kind(), DispersionKind::D3);
        assert_eq!(d4.kind(), DispersionKind::D4);
        assert!(none.scf_d4().is_none());
        assert!(d3.scf_d4().is_none());
        assert!(d4.scf_d4().is_some());
    }
}
