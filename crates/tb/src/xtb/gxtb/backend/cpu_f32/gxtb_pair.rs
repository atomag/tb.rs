/// Atom-local inputs of the g-xTB charge-dependent repulsion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbRepulsionAtomF32 {
    pub zeff0: f32,
    pub charge_scale: f32,
    pub charge_quadratic: f32,
    pub charge: f32,
    pub alpha0: f32,
    pub coordination_scale: f32,
    pub coordination_number: f32,
}

/// Pair-local parameters of the maintained two-exponential g-xTB repulsion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbRepulsionPairParametersF32 {
    pub first_order: f32,
    pub inverse_scale: f32,
    pub second_order: f32,
    pub third_order: f32,
    pub fourth_order: f32,
    pub distance_offset: f32,
    pub primary_exponent: f32,
    pub secondary_exponent: f32,
    pub secondary_alpha_scale: f32,
    pub secondary_weight: f32,
}

/// One atom's charge, dipole, quadrupole, and dipole-response scale for AES.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbAesAtomF32 {
    pub charge: f32,
    pub dipole: [f32; 3],
    /// Cartesian order `[xx, xy, yy, xz, yz, zz]`.
    pub quadrupole: [f32; 6],
    pub dipole_response: f32,
}

/// Damping amplitudes and slopes for the inverse powers 3, 5, 7, and 9.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbAesDampingF32 {
    pub amplitudes: [f32; 4],
    pub slopes: [f32; 4],
}

/// Production weights of the five g-xTB AES rank owners.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbAesWeightsF32 {
    pub charge_dipole: f32,
    pub dipole_dipole: f32,
    pub charge_quadrupole: f32,
    pub dipole_quadrupole: f32,
    pub quadrupole_quadrupole: f32,
}
