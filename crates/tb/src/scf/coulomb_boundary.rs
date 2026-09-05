//! Method-specific ownership of SCC Coulomb-like shell terms.
//!
//! g-xTB wires first- through fourth-order shell-TB terms through its own
//! `add_coulomb` construction. In particular, the released g-xTB executable
//! constructs a dedicated effective Coulomb/TB2 object before the TB3/TB4 and
//! multipole pieces. Once that route is present, the generic legacy xTB
//! shell-Coulomb fallback is a duplicate live source for g-xTB and is therefore
//! unconditionally disabled.

use crate::xtb::h0::CoreHamiltonian;
use mctc::io::Structure;

#[inline]
pub(crate) fn uses_prepared_shell_coulomb_cache(hamiltonian: &CoreHamiltonian) -> bool {
    hamiltonian.is_gfn2()
}

#[inline]
pub(crate) fn uses_legacy_shell_coulomb_fallback(hamiltonian: &CoreHamiltonian) -> bool {
    !hamiltonian.is_gxtb()
}

/// Structure-aware legacy shell-Coulomb gate.
///
/// Non-g-xTB methods keep the historical generic fallback. g-xTB never enters
/// it because its E(1)-E(4) shell-TB sources are owned by the recovered path.
#[inline]
pub(crate) fn uses_legacy_shell_coulomb_for_structure(
    hamiltonian: &CoreHamiltonian,
    structure: &Structure,
) -> bool {
    let _ = structure;
    uses_legacy_shell_coulomb_fallback(hamiltonian)
}

#[inline]
pub(crate) fn uses_legacy_third_order_fallback(hamiltonian: &CoreHamiltonian) -> bool {
    !hamiltonian.is_gxtb()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::common::PreparedXtbSystem;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;

    fn h_atom_structure() -> Structure {
        Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)])
            .expect("valid H fixture")
    }

    fn h2_structure() -> Structure {
        Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .expect("valid H2 fixture")
    }

    #[test]
    fn gxtb_disables_legacy_shell_coulomb_by_default_after_shell_tb_recovery() {
        let structure = h2_structure();
        let calc = crate::xtb::gxtb::GxtbSystem::new(
            &structure,
            crate::xtb::gxtb::ResponseLevel::Gradient,
        )
        .expect("g-xTB calculator");

        assert!(!uses_prepared_shell_coulomb_cache(&calc.h0));
        assert!(!uses_legacy_shell_coulomb_fallback(&calc.h0));
        assert!(!uses_legacy_shell_coulomb_for_structure(
            &calc.h0, &structure
        ));
        assert!(!uses_legacy_third_order_fallback(&calc.h0));
    }

    #[test]
    fn gxtb_skips_duplicate_legacy_shell_coulomb_for_one_center_systems() {
        let structure = h_atom_structure();
        let calc = crate::xtb::gxtb::GxtbSystem::new(
            &structure,
            crate::xtb::gxtb::ResponseLevel::Gradient,
        )
        .expect("g-xTB calculator");

        assert!(!uses_legacy_shell_coulomb_fallback(&calc.h0));
        assert!(!uses_legacy_shell_coulomb_for_structure(
            &calc.h0, &structure
        ));
        assert!(!uses_legacy_third_order_fallback(&calc.h0));
    }

    #[test]
    fn gfn2_keeps_prepared_shell_coulomb_and_legacy_third_order_contracts() {
        let structure = h2_structure();
        let calc = crate::xtb::gfn2::Gfn2System::new(&structure).expect("GFN2 calculator");

        assert!(uses_prepared_shell_coulomb_cache(&calc.h0));
        assert!(uses_legacy_shell_coulomb_fallback(&calc.h0));
        assert!(uses_legacy_shell_coulomb_for_structure(
            &calc.h0, &structure
        ));
        assert!(uses_legacy_third_order_fallback(&calc.h0));
    }
}
