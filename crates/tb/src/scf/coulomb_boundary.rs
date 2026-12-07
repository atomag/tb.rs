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
pub(crate) fn uses_generic_shell_coulomb_fallback(hamiltonian: &CoreHamiltonian) -> bool {
    !hamiltonian.is_gxtb()
}

/// Structure-aware legacy shell-Coulomb gate.
///
/// Non-g-xTB methods keep the historical generic fallback. g-xTB never enters
/// it because its E(1)-E(4) shell-TB sources are owned by the recovered path.
#[inline]
pub(crate) fn uses_generic_shell_coulomb_for_structure(
    hamiltonian: &CoreHamiltonian,
    structure: &Structure,
) -> bool {
    let _ = structure;
    uses_generic_shell_coulomb_fallback(hamiltonian)
}

#[inline]
pub(crate) fn uses_generic_third_order_fallback(hamiltonian: &CoreHamiltonian) -> bool {
    !hamiltonian.is_gxtb()
}
