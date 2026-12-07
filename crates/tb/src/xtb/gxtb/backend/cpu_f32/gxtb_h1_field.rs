/// One signed contribution in the released g-xTB static-H1 atom field.
///
/// The host owns element-table lookup, lattice-image enumeration, cutoff
/// filtering, and per-atom stable ordering. The shader owns the recovered
/// damping law and deterministic reduction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbH1FieldTermF32 {
    pub displacement: [f32; 3],
    pub pair_scale: f32,
    pub reference_distance: f32,
    /// `-1` for the recovered `iat` destination and `+1` for `jat`.
    pub sign: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "webgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub(crate) struct GxtbH1FieldPairF32 {
    pub atoms: [u32; 2],
    pub scale_reference: [f32; 2],
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbH1FieldInputF32 {
    pub atom_count: u32,
    /// CSR-style term offsets with length `atom_count + 1`.
    pub offsets: Vec<u32>,
    pub terms: Vec<GxtbH1FieldTermF32>,
    pub steepness: f32,
}
