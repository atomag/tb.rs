/// Information about required potential data
#[derive(Debug, Clone)]
pub struct ScfInfo {
    /// Whether charge is atom-resolved or shell-resolved
    pub charge_resolution: ChargeResolution,
}

/// Charge resolution type for SCF information
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChargeResolution {
    /// Atom-resolved charges
    AtomResolved,
    /// Shell-resolved charges
    ShellResolved,
}

impl ScfInfo {
    /// Create new SCF info with atom-resolved charge
    pub fn atom_resolved() -> Self {
        Self {
            charge_resolution: ChargeResolution::AtomResolved,
        }
    }

    /// Create new SCF info with shell-resolved charge
    pub fn shell_resolved() -> Self {
        Self {
            charge_resolution: ChargeResolution::ShellResolved,
        }
    }
}
