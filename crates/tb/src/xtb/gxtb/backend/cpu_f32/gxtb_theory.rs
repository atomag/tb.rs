/// One scalar g-xTB contribution represented by deterministic per-site energy
/// partials and its first derivative with respect to the corresponding state.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbEnergyPotentialF32 {
    pub energy: f32,
    pub energy_partials: Vec<f32>,
    pub potential: Vec<f32>,
}
