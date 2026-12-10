//! Canonical D4 GPU equations, shared by independent evaluation and TB integration.
//! Legacy entry-point names are retained to preserve the resident TB pipeline ABI.

/// Reference interpolation, charge scaling, C6 coefficients, and their derivatives.
pub const REFERENCE: &str = concat!(
    include_str!("shaders/precision.wgsl"),
    "\n",
    include_str!("shaders/gxtb_response_d4_factors.wgsl")
);
/// Pair/ATM energies, radial derivatives, CN/charge adjoints, and virials.
pub const GEOMETRY: &str = concat!(
    include_str!("shaders/precision.wgsl"),
    "\n",
    include_str!("shaders/gxtb_response_d4_geometry.wgsl")
);
/// Specialized geometry-factorized revD4 SCF energy and charge potential.
pub const RESIDENT: &str = include_str!("shaders/gxtb_resident_d4_main.wgsl");
/// Standalone coordination-number, chain-derivative, and terminal reduction passes.
pub const STANDALONE: &str = concat!(
    include_str!("shaders/precision.wgsl"),
    "\n",
    include_str!("shaders/standalone.wgsl")
);
/// Periodic EEQ2019 charge solve and adjoint response (compiled from Slang).
pub const EEQ_BULK: &str = include_str!("shaders/eeq_bulk.wgsl");
/// Fast periodic CN, ATM neighbor-list, pair/ATM, and CN-chain passes (compiled from Slang).
pub const PERIODIC_FAST: &str = include_str!("shaders/d4_periodic_fast.wgsl");
