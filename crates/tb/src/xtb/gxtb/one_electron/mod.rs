//! One-electron EHT, neutral H1 correction, and ACP contributions.

pub use super::model::{Hamiltonian, OneElectronEnergy as Energy};

/// Extended-Hückel one-electron contribution.
pub mod eht {
    pub use super::{Energy, Hamiltonian};
}

/// Atom-centered potential correction contribution.
pub mod acp {
    pub use super::{Energy, Hamiltonian};
}
