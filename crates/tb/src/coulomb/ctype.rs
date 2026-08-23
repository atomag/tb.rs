/// Type of Coulomb interaction
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoulombType {
    /// Legacy charge-only reference interaction.
    Charge,
    /// Charge-charge and charge-dipole interactions (GFN2-xTB)
    Multipole,
    /// Full multipole expansion including dipole-dipole
    FullMultipole,
    /// Effective Coulomb operator with third-order corrections
    Effective,
}

impl Default for CoulombType {
    fn default() -> Self {
        Self::Effective
    }
}
