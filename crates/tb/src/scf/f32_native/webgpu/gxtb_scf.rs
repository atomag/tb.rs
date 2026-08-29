use super::super::{
    GxtbAesAtomF32, GxtbAesDampingF32, GxtbAesPotentialF32, GxtbAesWeightsF32, GxtbScfFockOutputF32,
};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AesParamsGpu {
    atom_count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
    amplitudes: [f32; 4],
    slopes: [f32; 4],
    weights0: [f32; 4],
    weights1: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AesAtomGpu {
    charge_response: [f32; 4],
    dipole: [f32; 4],
    quadrupole0: [f32; 4],
    quadrupole1: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FockParamsGpu {
    n: u32,
    nspin: u32,
    reserved0: u32,
    reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DirectedIntegralGpu {
    overlap_and_pad: [f32; 4],
    dipole: [f32; 4],
    quadrupole0: [f32; 4],
    quadrupole1: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AoOwnerGpu {
    atom: u32,
    shell: u32,
    reserved0: u32,
    reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AtomPotentialGpu {
    dipole_charge: [f32; 4],
    dipole_magnet: [f32; 4],
    quadrupole_charge0: [f32; 4],
    quadrupole_charge1: [f32; 4],
    quadrupole_magnet0: [f32; 4],
    quadrupole_magnet1: [f32; 4],
}

fn all_finite(values: impl IntoIterator<Item = f32>) -> bool {
    values.into_iter().all(f32::is_finite)
}

impl WebGpuContext {
    /// Evaluate the finite SI Eq. 116/117 AES potential without atomics.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_aes_atom_potential_f32(
        &self,
        positions: &[[f32; 3]],
        atoms: &[GxtbAesAtomF32],
        reference_distances: &[f32],
        damping: GxtbAesDampingF32,
        weights: GxtbAesWeightsF32,
    ) -> Result<GxtbAesPotentialF32> {
        let nat = positions.len();
        if nat == 0
            || atoms.len() != nat
            || reference_distances.len() != nat * nat
            || !positions.iter().flatten().all(|value| value.is_finite())
            || !reference_distances.iter().all(|value| value.is_finite())
            || !all_finite(damping.amplitudes.into_iter().chain(damping.slopes).chain([
                weights.charge_dipole,
                weights.dipole_dipole,
                weights.charge_quadrupole,
                weights.dipole_quadrupole,
                weights.quadrupole_quadrupole,
            ]))
        {
            return Err(Error::InvalidInput(
                "WebGPU AES potential requires equal nonempty finite atom arrays and parameters"
                    .to_string(),
            ));
        }
        if !atoms.iter().all(|atom| {
            atom.charge.is_finite()
                && atom.dipole_response.is_finite()
                && atom
                    .dipole
                    .iter()
                    .chain(&atom.quadrupole)
                    .all(|value| value.is_finite())
        }) {
            return Err(Error::InvalidInput(
                "WebGPU AES potential atom data contains a non-finite value".to_string(),
            ));
        }

        let params = AesParamsGpu {
            atom_count: to_u32(nat, "AES atom count")?,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
            amplitudes: damping.amplitudes,
            slopes: damping.slopes,
            weights0: [
                weights.charge_dipole,
                weights.dipole_dipole,
                weights.charge_quadrupole,
                weights.dipole_quadrupole,
            ],
            weights1: [weights.quadrupole_quadrupole, 0.0, 0.0, 0.0],
        };
        let packed_positions = positions
            .iter()
            .map(|value| [value[0], value[1], value[2], 0.0])
            .collect::<Vec<_>>();
        let packed_atoms = atoms
            .iter()
            .map(|atom| AesAtomGpu {
                charge_response: [atom.charge, atom.dipole_response, 0.0, 0.0],
                dipole: [atom.dipole[0], atom.dipole[1], atom.dipole[2], 0.0],
                quadrupole0: [
                    atom.quadrupole[0],
                    atom.quadrupole[1],
                    atom.quadrupole[2],
                    atom.quadrupole[3],
                ],
                quadrupole1: [atom.quadrupole[4], atom.quadrupole[5], 0.0, 0.0],
            })
            .collect::<Vec<_>>();
        let params_buffer = self.create_uniform("g-xTB AES potential params", &params);
        let positions_buffer =
            self.create_storage("g-xTB AES potential positions", &packed_positions)?;
        let atoms_buffer = self.create_storage("g-xTB AES potential atoms", &packed_atoms)?;
        let reference_buffer = self.create_storage(
            "g-xTB AES potential reference distances",
            reference_distances,
        )?;
        let scalar_output = self.create_output::<f32>("g-xTB AES scalar potential", nat)?;
        let dipole_output = self.create_output::<[f32; 4]>("g-xTB AES dipole potential", nat)?;
        let quadrupole0_output =
            self.create_output::<[f32; 4]>("g-xTB AES quadrupole0 potential", nat)?;
        let quadrupole1_output =
            self.create_output::<[f32; 4]>("g-xTB AES quadrupole1 potential", nat)?;
        self.dispatch(
            find_kernel("gxtb_aes_atom_potential_main")?,
            &[
                (0, &params_buffer),
                (1, &positions_buffer),
                (2, &atoms_buffer),
                (3, &reference_buffer),
                (4, &scalar_output),
                (5, &dipole_output),
                (6, &quadrupole0_output),
                (7, &quadrupole1_output),
            ],
            [div_ceil(params.atom_count, 64), 1, 1],
        );
        let scalar = self.readback::<f32>(&scalar_output, nat, "g-xTB AES scalar potential")?;
        let dipole =
            self.readback::<[f32; 4]>(&dipole_output, nat, "g-xTB AES dipole potential")?;
        let quadrupole0 =
            self.readback::<[f32; 4]>(&quadrupole0_output, nat, "g-xTB AES quadrupole0 potential")?;
        let quadrupole1 =
            self.readback::<[f32; 4]>(&quadrupole1_output, nat, "g-xTB AES quadrupole1 potential")?;
        Ok(GxtbAesPotentialF32 {
            atom_scalar: scalar,
            atom_dipole: dipole
                .iter()
                .map(|value| [value[0], value[1], value[2]])
                .collect(),
            atom_quadrupole: quadrupole0
                .iter()
                .zip(quadrupole1)
                .map(|(first, second)| {
                    [first[0], first[1], first[2], first[3], second[0], second[1]]
                })
                .collect(),
        })
    }

    /// Lower the exact production shell and directed multipole potential to AO Fock channels.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gxtb_scf_fock_f32(
        &self,
        h0: &[f32],
        overlap: &[f32],
        dipole_integrals: &[f32],
        quadrupole_integrals: &[f32],
        ao_to_atom: &[u32],
        ao_to_shell: &[u32],
        shell_potential: &[[f32; 2]],
        atom_dipole_potential: &[[[f32; 3]; 2]],
        atom_quadrupole_potential: &[[[f32; 6]; 2]],
        nspin: usize,
        n: usize,
    ) -> Result<GxtbScfFockOutputF32> {
        let square = n
            .checked_mul(n)
            .ok_or_else(|| Error::InvalidInput("WebGPU SCF Fock extent overflows".to_string()))?;
        if n == 0
            || !(1..=2).contains(&nspin)
            || h0.len() != square
            || overlap.len() != square
            || dipole_integrals.len() != 3 * square
            || quadrupole_integrals.len() != 6 * square
            || ao_to_atom.len() != n
            || ao_to_shell.len() != n
            || shell_potential.is_empty()
            || atom_dipole_potential.len() != atom_quadrupole_potential.len()
            || atom_dipole_potential.is_empty()
            || !h0
                .iter()
                .chain(overlap)
                .chain(dipole_integrals)
                .chain(quadrupole_integrals)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU SCF Fock input shapes or values are invalid".to_string(),
            ));
        }
        for ao in 0..n {
            if ao_to_atom[ao] as usize >= atom_dipole_potential.len()
                || ao_to_shell[ao] as usize >= shell_potential.len()
            {
                return Err(Error::InvalidInput(format!(
                    "WebGPU SCF Fock AO {ao} owner is out of bounds"
                )));
            }
        }

        let packed_integrals = (0..square)
            .map(|index| DirectedIntegralGpu {
                overlap_and_pad: [overlap[index], 0.0, 0.0, 0.0],
                dipole: [
                    dipole_integrals[index],
                    dipole_integrals[square + index],
                    dipole_integrals[2 * square + index],
                    0.0,
                ],
                quadrupole0: [
                    quadrupole_integrals[index],
                    quadrupole_integrals[square + index],
                    quadrupole_integrals[2 * square + index],
                    quadrupole_integrals[3 * square + index],
                ],
                quadrupole1: [
                    quadrupole_integrals[4 * square + index],
                    quadrupole_integrals[5 * square + index],
                    0.0,
                    0.0,
                ],
            })
            .collect::<Vec<_>>();
        let owners = ao_to_atom
            .iter()
            .zip(ao_to_shell)
            .map(|(&atom, &shell)| AoOwnerGpu {
                atom,
                shell,
                reserved0: 0,
                reserved1: 0,
            })
            .collect::<Vec<_>>();
        let shell_potential = shell_potential
            .iter()
            .map(|value| [value[0], value[1], 0.0, 0.0])
            .collect::<Vec<_>>();
        let atom_potential = atom_dipole_potential
            .iter()
            .zip(atom_quadrupole_potential)
            .map(|(dipole, quadrupole)| AtomPotentialGpu {
                dipole_charge: [dipole[0][0], dipole[0][1], dipole[0][2], 0.0],
                dipole_magnet: [dipole[1][0], dipole[1][1], dipole[1][2], 0.0],
                quadrupole_charge0: [
                    quadrupole[0][0],
                    quadrupole[0][1],
                    quadrupole[0][2],
                    quadrupole[0][3],
                ],
                quadrupole_charge1: [quadrupole[0][4], quadrupole[0][5], 0.0, 0.0],
                quadrupole_magnet0: [
                    quadrupole[1][0],
                    quadrupole[1][1],
                    quadrupole[1][2],
                    quadrupole[1][3],
                ],
                quadrupole_magnet1: [quadrupole[1][4], quadrupole[1][5], 0.0, 0.0],
            })
            .collect::<Vec<_>>();
        let params = FockParamsGpu {
            n: to_u32(n, "SCF Fock AO dimension")?,
            nspin: to_u32(nspin, "SCF Fock spin count")?,
            reserved0: 0,
            reserved1: 0,
        };
        let params_buffer = self.create_uniform("g-xTB SCF Fock params", &params);
        let h0_buffer = self.create_storage("g-xTB SCF Fock H0", h0)?;
        let integral_buffer = self.create_storage("g-xTB SCF Fock integrals", &packed_integrals)?;
        let owner_buffer = self.create_storage("g-xTB SCF Fock AO owners", &owners)?;
        let shell_buffer =
            self.create_storage("g-xTB SCF Fock shell potential", &shell_potential)?;
        let atom_buffer = self.create_storage("g-xTB SCF Fock atom potential", &atom_potential)?;
        let alpha_output = self.create_output::<f32>("g-xTB SCF alpha Fock", square)?;
        let beta_output = self.create_output::<f32>("g-xTB SCF beta Fock", square)?;
        self.dispatch(
            find_kernel("gxtb_scf_fock_main")?,
            &[
                (0, &params_buffer),
                (1, &h0_buffer),
                (2, &integral_buffer),
                (3, &owner_buffer),
                (4, &shell_buffer),
                (5, &atom_buffer),
                (6, &alpha_output),
                (7, &beta_output),
            ],
            [div_ceil(params.n, 8), div_ceil(params.n, 8), 1],
        );
        let alpha = self.readback::<f32>(&alpha_output, square, "g-xTB SCF alpha Fock")?;
        let beta = if nspin == 2 {
            Some(self.readback::<f32>(&beta_output, square, "g-xTB SCF beta Fock")?)
        } else {
            None
        };
        Ok(GxtbScfFockOutputF32 { alpha, beta })
    }
}
