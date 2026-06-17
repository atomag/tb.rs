//! Method-specific ownership of SCC Coulomb-like shell terms.
//!
//! g-xTB wires first- through fourth-order shell-TB terms through its own
//! `add_coulomb` construction. In particular, the released g-xTB executable
//! constructs a dedicated effective Coulomb/TB2 object before the TB3/TB4 and
//! multipole pieces. The current Rust TB2 path is still under parity recovery,
//! so strict binary ownership is exposed as an opt-in diagnostic gate rather
//! than a default that destabilizes missing-TB2 molecular cases. For one-center
//! g-xTB systems, however, the released binary has no interatomic legacy term
//! to stabilize, so the duplicate generic onsite shell Coulomb path is skipped.

use crate::xtb::h0::CoreHamiltonian;
use mctc::io::Structure;

const STRICT_GXTB_COULOMB_BOUNDARY_ENV: &str = "TB_GXTB_STRICT_COULOMB_BOUNDARY";

#[inline]
pub(crate) fn uses_prepared_shell_coulomb_cache(hamiltonian: &CoreHamiltonian) -> bool {
    hamiltonian.is_gfn2()
}

#[inline]
pub(crate) fn uses_legacy_shell_coulomb_fallback(hamiltonian: &CoreHamiltonian) -> bool {
    !hamiltonian.is_gxtb() || !strict_gxtb_coulomb_boundary_enabled()
}

/// Structure-aware legacy shell-Coulomb gate.
///
/// Molecular g-xTB still keeps the legacy stabilizer until the recovered TB2
/// matrix/writeback path is parity-clean. One-center g-xTB systems have no
/// interatomic stabilization target; retaining the generic onsite legacy block
/// duplicates the binary-owned TB2 one-center response and damages H+/H-/Cl-
/// parity.
#[inline]
pub(crate) fn uses_legacy_shell_coulomb_for_structure(
    hamiltonian: &CoreHamiltonian,
    structure: &Structure,
) -> bool {
    uses_legacy_shell_coulomb_fallback(hamiltonian)
        && !(hamiltonian.is_gxtb() && structure.natoms <= 1)
}

#[inline]
pub(crate) fn strict_gxtb_coulomb_boundary_enabled() -> bool {
    std::env::var_os(STRICT_GXTB_COULOMB_BOUNDARY_ENV).is_some()
}

#[cfg(test)]
#[inline]
pub(crate) fn strict_gxtb_coulomb_boundary_env() -> &'static str {
    STRICT_GXTB_COULOMB_BOUNDARY_ENV
}

#[inline]
pub(crate) fn uses_legacy_third_order_fallback(hamiltonian: &CoreHamiltonian) -> bool {
    !hamiltonian.is_gxtb()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::calculator::XtbCalculator;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;
    use std::sync::{Mutex, MutexGuard};

    static STRICT_ENV_LOCK: Mutex<()> = Mutex::new(());

    fn strict_env_guard() -> MutexGuard<'static, ()> {
        let guard = STRICT_ENV_LOCK.lock().expect("strict env mutex poisoned");
        std::env::remove_var(strict_gxtb_coulomb_boundary_env());
        guard
    }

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
    fn gxtb_keeps_legacy_shell_coulomb_by_default_until_tb2_potential_parity_is_recovered() {
        let _guard = strict_env_guard();
        let structure = h2_structure();
        let calc = XtbCalculator::gxtb(&structure).expect("g-xTB calculator");

        assert!(!uses_prepared_shell_coulomb_cache(&calc.h0));
        assert!(uses_legacy_shell_coulomb_fallback(&calc.h0));
        assert!(uses_legacy_shell_coulomb_for_structure(
            &calc.h0, &structure
        ));
        assert!(!uses_legacy_third_order_fallback(&calc.h0));
    }

    #[test]
    fn gxtb_skips_duplicate_legacy_shell_coulomb_for_one_center_systems() {
        let _guard = strict_env_guard();
        let structure = h_atom_structure();
        let calc = XtbCalculator::gxtb(&structure).expect("g-xTB calculator");

        assert!(uses_legacy_shell_coulomb_fallback(&calc.h0));
        assert!(!uses_legacy_shell_coulomb_for_structure(
            &calc.h0, &structure
        ));
        assert!(!uses_legacy_third_order_fallback(&calc.h0));
    }

    #[test]
    fn gxtb_strict_binary_coulomb_boundary_disables_legacy_fallback() {
        let _guard = strict_env_guard();
        std::env::set_var(strict_gxtb_coulomb_boundary_env(), "1");
        let structure = h2_structure();
        let calc = XtbCalculator::gxtb(&structure).expect("g-xTB calculator");

        assert!(!uses_legacy_shell_coulomb_fallback(&calc.h0));
        assert!(!uses_legacy_shell_coulomb_for_structure(
            &calc.h0, &structure
        ));
        std::env::remove_var(strict_gxtb_coulomb_boundary_env());
    }

    #[test]
    fn gfn2_keeps_prepared_shell_coulomb_and_legacy_third_order_contracts() {
        let _guard = strict_env_guard();
        let structure = h2_structure();
        let calc = XtbCalculator::new_gfn2(&structure).expect("GFN2 calculator");

        assert!(uses_prepared_shell_coulomb_cache(&calc.h0));
        assert!(uses_legacy_shell_coulomb_fallback(&calc.h0));
        assert!(uses_legacy_shell_coulomb_for_structure(
            &calc.h0, &structure
        ));
        assert!(uses_legacy_third_order_fallback(&calc.h0));
    }
}
