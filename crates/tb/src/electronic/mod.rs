//! Electronic state, population analysis, and prepared Hamiltonian contracts.
//!
//! This module owns the accepted electronic state and the operations that act
//! directly on it. Method preparation and SCF workspaces remain with their
//! respective method and solver owners.

pub mod bondorder;
pub mod charge;
pub mod density;
pub mod fermi;
pub mod fermi_conserving;
pub mod guess;
mod hdf5;
pub mod integrals;
pub mod moment;
pub mod mulliken;
pub mod occupation;
pub mod restart;
pub mod spin;
mod state;
#[cfg(test)]
mod tests;

pub use crate::scf::potential::{FinalizedScfPotential, Potential, ScfPotentialScratch};
pub use bondorder::{
    get_mayer_bond_order_channels_gxtb_ordered, get_mayer_bond_orders,
    get_mayer_bond_orders_by_spin, get_mayer_bond_orders_uhf,
};
pub use charge::{compute_charges, AtomicCharges, ShellCharges};
pub use density::{compute_density, DensityMatrix};
pub use fermi::{apply_fermi_occupation, fermi_dirac, get_aufbau_filling, get_fermi_filling};
pub use guess::{
    eeq_guess_atomic_charges, eeq_guess_shell_charges, sad_guess_atomic_charges, shell_partition,
};
pub use integrals::{
    AoShellBlockSpan, HamiltonianIntegrals, MultipoleFockRef, ShellColumnIndex,
    SparseMultipoleBlock,
};
pub use moment::{
    compute_dipoles, compute_quadrupoles, compute_shell_multipoles, get_molecular_dipole_moment,
    get_molecular_quadrupole_moment,
};
pub use occupation::{get_nbasis, get_occupation, get_reference_occupation};
pub use restart::{
    build_restart_data, load_restart_data, load_wavefunction, save_wavefunction,
    wavefunction_from_bytes,
    wavefunction_to_bytes, wavefunction_with_info, RestartData, WavefunctionArchiveInfo,
};
pub use spin::{
    magnet_to_updown_1, magnet_to_updown_2, magnet_to_updown_3, magnet_to_updown_4,
    updown_to_magnet_1, updown_to_magnet_2, updown_to_magnet_3, updown_to_magnet_4,
    yamaguchi_exchange_coupling, yamaguchi_projected_energy, SpinContamination,
};
pub use state::ElectronicState;
pub(crate) use state::OCC_TAIL_CUTOFF;
