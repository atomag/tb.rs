//! Method-specific ownership of SCC Coulomb-like shell terms.
//!
//! g-xTB wires first- through fourth-order shell-TB terms through its own
//! `add_coulomb` construction. In particular, the released g-xTB executable
//! constructs a dedicated effective Coulomb/TB2 object before the TB3/TB4 and
//! multipole pieces. Once that route is present, the generic legacy xTB
//! shell-Coulomb fallback is a duplicate live source for g-xTB and is therefore
//! disabled by default.  It remains opt-in for old replay experiments through
//! `TB_GXTB_LEGACY_COULOMB_FALLBACK=1`; the strict boundary flag still overrides
//! that audit escape hatch.

use crate::xtb::h0::CoreHamiltonian;
use mctc::io::Structure;

const STRICT_GXTB_COULOMB_BOUNDARY_ENV: &str = "TB_GXTB_STRICT_COULOMB_BOUNDARY";
const LEGACY_GXTB_COULOMB_FALLBACK_ENV: &str = "TB_GXTB_LEGACY_COULOMB_FALLBACK";

#[inline]
pub(crate) fn uses_prepared_shell_coulomb_cache(hamiltonian: &CoreHamiltonian) -> bool {
    hamiltonian.is_gfn2()
}

#[inline]
pub(crate) fn uses_legacy_shell_coulomb_fallback(hamiltonian: &CoreHamiltonian) -> bool {
    if !hamiltonian.is_gxtb() {
        return true;
    }
    if strict_gxtb_coulomb_boundary_enabled() {
        return false;
    }
    legacy_gxtb_coulomb_fallback_enabled()
}

/// Structure-aware legacy shell-Coulomb gate.
///
/// Non-g-xTB methods keep the historical generic fallback.  g-xTB keeps the
/// fallback only for explicit audit runs, never by default, because its E(1)-E(4)
/// shell-TB sources are already owned by the recovered g-xTB path.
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

#[inline]
pub(crate) fn legacy_gxtb_coulomb_fallback_enabled() -> bool {
    std::env::var_os(LEGACY_GXTB_COULOMB_FALLBACK_ENV).is_some()
}

#[cfg(test)]
#[inline]
pub(crate) fn strict_gxtb_coulomb_boundary_env() -> &'static str {
    STRICT_GXTB_COULOMB_BOUNDARY_ENV
}

#[cfg(test)]
#[inline]
pub(crate) fn legacy_gxtb_coulomb_fallback_env() -> &'static str {
    LEGACY_GXTB_COULOMB_FALLBACK_ENV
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
    use std::sync::MutexGuard;

    fn strict_env_guard() -> MutexGuard<'static, ()> {
        let guard = crate::scf::test_env::gxtb_env_guard();
        std::env::remove_var(strict_gxtb_coulomb_boundary_env());
        std::env::remove_var(legacy_gxtb_coulomb_fallback_env());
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
    fn gxtb_disables_legacy_shell_coulomb_by_default_after_shell_tb_recovery() {
        let _guard = strict_env_guard();
        let structure = h2_structure();
        let calc = XtbCalculator::gxtb(&structure).expect("g-xTB calculator");

        assert!(!uses_prepared_shell_coulomb_cache(&calc.h0));
        assert!(!uses_legacy_shell_coulomb_fallback(&calc.h0));
        assert!(!uses_legacy_shell_coulomb_for_structure(
            &calc.h0, &structure
        ));
        assert!(!uses_legacy_third_order_fallback(&calc.h0));
    }

    #[test]
    fn gxtb_skips_duplicate_legacy_shell_coulomb_for_one_center_systems() {
        let _guard = strict_env_guard();
        let structure = h_atom_structure();
        let calc = XtbCalculator::gxtb(&structure).expect("g-xTB calculator");

        assert!(!uses_legacy_shell_coulomb_fallback(&calc.h0));
        assert!(!uses_legacy_shell_coulomb_for_structure(
            &calc.h0, &structure
        ));
        assert!(!uses_legacy_third_order_fallback(&calc.h0));
    }

    #[test]
    fn gxtb_legacy_shell_coulomb_fallback_is_explicit_audit_opt_in() {
        let _guard = strict_env_guard();
        std::env::set_var(legacy_gxtb_coulomb_fallback_env(), "1");
        let structure = h2_structure();
        let calc = XtbCalculator::gxtb(&structure).expect("g-xTB calculator");

        assert!(uses_legacy_shell_coulomb_fallback(&calc.h0));
        assert!(uses_legacy_shell_coulomb_for_structure(
            &calc.h0, &structure
        ));
        std::env::remove_var(legacy_gxtb_coulomb_fallback_env());
    }

    #[test]
    fn gxtb_strict_binary_coulomb_boundary_disables_legacy_fallback() {
        let _guard = strict_env_guard();
        std::env::set_var(strict_gxtb_coulomb_boundary_env(), "1");
        std::env::set_var(legacy_gxtb_coulomb_fallback_env(), "1");
        let structure = h2_structure();
        let calc = XtbCalculator::gxtb(&structure).expect("g-xTB calculator");

        assert!(!uses_legacy_shell_coulomb_fallback(&calc.h0));
        assert!(!uses_legacy_shell_coulomb_for_structure(
            &calc.h0, &structure
        ));
        std::env::remove_var(strict_gxtb_coulomb_boundary_env());
        std::env::remove_var(legacy_gxtb_coulomb_fallback_env());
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
