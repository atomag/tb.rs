//! Static identities and capabilities of the maintained xTB theories.
//!
//! This module is deliberately free of numerical kernels. It gives common
//! orchestration code one canonical method tag while keeping GFN2-xTB and
//! g-xTB formulas, parameter tables, and backend lowering in their respective
//! theory modules.

use mctc::env::Real;

/// Ordinary GFN2-xTB Fermi-smearing temperature in Hartree (300 K).
pub const GFN2_DEFAULT_ELECTRONIC_TEMPERATURE_AU: Real = 300.0 * 3.166_808_578_545_117e-6;

/// Released g-xTB occupation temperature in Hartree.
pub const GXTB_DEFAULT_ELECTRONIC_TEMPERATURE_AU: Real = 0.0;

/// Maintained xTB Hamiltonian theories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum XtbTheory {
    /// GFN2-xTB.
    Gfn2,
    /// General-purpose g-xTB.
    Gxtb,
}

/// Theory-level choices needed by shared calculator and SCF orchestration.
///
/// These flags describe ownership boundaries. They do not select a concrete
/// CPU or WebGPU kernel and therefore add no dispatch to numerical hot loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XtbTheoryCapabilities {
    /// Geometry-dependent integral/H0 state is prepared as one owned graph.
    pub prepared_component_graph: bool,
    /// Periodic coordinates are canonicalized before theory preparation.
    pub canonical_periodic_geometry: bool,
    /// Atom-resolved initial magnetic moments are accepted.
    pub atom_resolved_initial_moments: bool,
    /// A maintained WebGPU execution backend exists.
    pub webgpu_execution: bool,
    /// The generic GFN shell-Coulomb cache owns the second-order term.
    pub generic_shell_coulomb: bool,
    /// The generic GFN third-order interaction owns the third-order term.
    pub generic_third_order: bool,
}

impl XtbTheory {
    /// Stable user-facing method label.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gfn2 => "GFN2-xTB",
            Self::Gxtb => "g-xTB",
        }
    }

    pub const fn is_gfn2(self) -> bool {
        matches!(self, Self::Gfn2)
    }

    pub const fn is_gxtb(self) -> bool {
        matches!(self, Self::Gxtb)
    }

    /// Static ownership capabilities for shared orchestration.
    pub const fn capabilities(self) -> XtbTheoryCapabilities {
        match self {
            Self::Gfn2 => XtbTheoryCapabilities {
                prepared_component_graph: false,
                canonical_periodic_geometry: false,
                atom_resolved_initial_moments: false,
                webgpu_execution: false,
                generic_shell_coulomb: true,
                generic_third_order: true,
            },
            Self::Gxtb => XtbTheoryCapabilities {
                prepared_component_graph: true,
                canonical_periodic_geometry: true,
                atom_resolved_initial_moments: true,
                webgpu_execution: true,
                generic_shell_coulomb: false,
                generic_third_order: false,
            },
        }
    }

    /// Method-default electronic temperature in Hartree.
    pub const fn default_electronic_temperature_au(self) -> Real {
        match self {
            Self::Gfn2 => GFN2_DEFAULT_ELECTRONIC_TEMPERATURE_AU,
            Self::Gxtb => GXTB_DEFAULT_ELECTRONIC_TEMPERATURE_AU,
        }
    }
}

impl std::fmt::Display for XtbTheory {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capabilities_encode_theory_ownership_without_backend_dispatch() {
        let gfn2 = XtbTheory::Gfn2.capabilities();
        assert!(gfn2.generic_shell_coulomb);
        assert!(gfn2.generic_third_order);
        assert!(!gfn2.prepared_component_graph);
        assert!(!gfn2.webgpu_execution);

        let gxtb = XtbTheory::Gxtb.capabilities();
        assert!(gxtb.prepared_component_graph);
        assert!(gxtb.canonical_periodic_geometry);
        assert!(gxtb.atom_resolved_initial_moments);
        assert!(gxtb.webgpu_execution);
        assert!(!gxtb.generic_shell_coulomb);
        assert!(!gxtb.generic_third_order);
    }

    #[test]
    fn method_defaults_preserve_released_temperature_policy() {
        assert_eq!(
            XtbTheory::Gfn2.default_electronic_temperature_au(),
            GFN2_DEFAULT_ELECTRONIC_TEMPERATURE_AU
        );
        assert_eq!(
            XtbTheory::Gxtb.default_electronic_temperature_au(),
            GXTB_DEFAULT_ELECTRONIC_TEMPERATURE_AU
        );
    }
}
