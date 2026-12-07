/// Finite g-xTB AES potential in SCF storage order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbAesPotentialF32 {
    pub(crate) atom_scalar: Vec<f32>,
    pub(crate) atom_dipole: Vec<[f32; 3]>,
    /// Internal integral order `[xx, xy, xz, yy, yz, zz]`.
    pub(crate) atom_quadrupole: Vec<[f32; 6]>,
}

/// Borrowed geometry-static inputs for resident AO-density Mulliken projection.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GxtbMullikenInputF32<'a> {
    pub(crate) overlap: &'a [f32],
    pub(crate) dipole_integrals: &'a [f32],
    /// Already-traceless native integrals `[xx, xy, xz, yy, yz, zz]`.
    pub(crate) quadrupole_integrals: &'a [f32],
    pub(crate) ao_to_shell: &'a [u32],
    pub(crate) ao_to_atom: &'a [u32],
    pub(crate) reference_shell: &'a [f32],
    pub(crate) reference_atom: &'a [f32],
}

/// AO ownership and neutral populations; integral buffers have a separate owner.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GxtbMullikenReferenceF32<'a> {
    pub(crate) ao_to_shell: &'a [u32],
    pub(crate) ao_to_atom: &'a [u32],
    pub(crate) reference_shell: &'a [f32],
    pub(crate) reference_atom: &'a [f32],
}

impl<'a> GxtbMullikenInputF32<'a> {
    pub(crate) fn reference(self) -> GxtbMullikenReferenceF32<'a> {
        GxtbMullikenReferenceF32 {
            ao_to_shell: self.ao_to_shell,
            ao_to_atom: self.ao_to_atom,
            reference_shell: self.reference_shell,
            reference_atom: self.reference_atom,
        }
    }
}

/// Compact charge/magnetization and atomic multipole state projected from AO densities.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbMullikenStateF32 {
    pub(crate) shell: Vec<[f32; 2]>,
    pub(crate) atom: Vec<[f32; 2]>,
    pub(crate) dipole: Vec<[[f32; 3]; 2]>,
    /// Fortran atomic-state order `[xx, xy, yy, xz, yz, zz]`.
    pub(crate) quadrupole: Vec<[[f32; 6]; 2]>,
}

/// Exact dense shell/multipole Fock output in the exposed solver convention.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbScfFockOutputF32 {
    pub(crate) alpha: Vec<f32>,
    pub(crate) beta: Option<Vec<f32>>,
}
