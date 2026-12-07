use super::super::{GxtbMullikenInputF32, GxtbMullikenReferenceF32, GxtbMullikenStateF32};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MullikenParamsGpu {
    n: u32,
    shell_count: u32,
    atom_count: u32,
    nspin: u32,
    rounding: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AoIntegralGpu {
    overlap: f32,
    dipole: [f32; 3],
    quadrupole0: [f32; 4],
    quadrupole1: [f32; 2],
}
const _: () = assert!(size_of::<AoIntegralGpu>() == 40);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(super) struct AtomMullikenStateGpu {
    charge_magnet: [f32; 4],
    dipole_charge: [f32; 4],
    dipole_magnet: [f32; 4],
    quadrupole_charge0: [f32; 4],
    quadrupole_charge1: [f32; 4],
    quadrupole_magnet0: [f32; 4],
    quadrupole_magnet1: [f32; 4],
}

pub(super) struct GxtbMullikenGraph {
    pub(super) params: wgpu::Buffer,
    pub(super) integrals: wgpu::Buffer,
    pub(super) owners: wgpu::Buffer,
    pub(super) reference_shell: wgpu::Buffer,
    pub(super) reference_atom: wgpu::Buffer,
    pub(super) shell_output: wgpu::Buffer,
    pub(super) atom_output: wgpu::Buffer,
    pub(super) shell_count: usize,
    pub(super) atom_count: usize,
    pub(super) dispatch: [u32; 3],
}

impl GxtbMullikenGraph {
    pub(super) fn write_state(
        &self,
        context: &WebGpuContext,
        state: &GxtbMullikenStateF32,
    ) -> Result<()> {
        if state.shell.len() != self.shell_count
            || state.atom.len() != self.atom_count
            || state.dipole.len() != self.atom_count
            || state.quadrupole.len() != self.atom_count
            || !state
                .shell
                .iter()
                .chain(&state.atom)
                .flatten()
                .chain(state.dipole.iter().flatten().flatten())
                .chain(state.quadrupole.iter().flatten().flatten())
                .all(|x| x.is_finite())
        {
            return Err(Error::InvalidInput(
                "resident initial populations have inconsistent extents or non-finite values"
                    .into(),
            ));
        }
        let shell = state
            .shell
            .iter()
            .map(|q| [q[0], q[1], 0.0, 0.0])
            .collect::<Vec<_>>();
        let atom = state
            .atom
            .iter()
            .zip(&state.dipole)
            .zip(&state.quadrupole)
            .map(|((q, d), t)| AtomMullikenStateGpu {
                charge_magnet: [q[0], q[1], 0.0, 0.0],
                dipole_charge: [d[0][0], d[0][1], d[0][2], 0.0],
                dipole_magnet: [d[1][0], d[1][1], d[1][2], 0.0],
                quadrupole_charge0: [t[0][0], t[0][1], t[0][2], t[0][3]],
                quadrupole_charge1: [t[0][4], t[0][5], 0.0, 0.0],
                quadrupole_magnet0: [t[1][0], t[1][1], t[1][2], t[1][3]],
                quadrupole_magnet1: [t[1][4], t[1][5], 0.0, 0.0],
            })
            .collect::<Vec<_>>();
        context.write_buffer(&self.shell_output, 0, bytemuck::cast_slice(&shell));
        context.write_buffer(&self.atom_output, 0, bytemuck::cast_slice(&atom));
        Ok(())
    }

    pub(super) fn shell_state(&self) -> &wgpu::Buffer {
        &self.shell_output
    }

    pub(super) fn atom_state(&self) -> &wgpu::Buffer {
        &self.atom_output
    }

    pub(super) fn encode(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        density0: &wgpu::Buffer,
        density1: &wgpu::Buffer,
    ) -> Result<()> {
        context.encode_dispatch(
            encoder,
            find_kernel("gxtb_resident_mulliken_main")?,
            &[
                (0, &self.params),
                (1, density0),
                (2, density1),
                (3, &self.integrals),
                (4, &self.owners),
                (5, &self.reference_shell),
                (6, &self.reference_atom),
                (7, &self.shell_output),
                (8, &self.atom_output),
            ],
            self.dispatch,
        );
        Ok(())
    }
}

fn packed_integrals(
    overlap: &[f32],
    dipole: &[f32],
    quadrupole: &[f32],
    square: usize,
) -> Vec<AoIntegralGpu> {
    (0..square)
        .map(|index| AoIntegralGpu {
            overlap: overlap[index],
            dipole: [
                dipole[index],
                dipole[square + index],
                dipole[2 * square + index],
            ],
            quadrupole0: [
                quadrupole[index],
                quadrupole[square + index],
                quadrupole[2 * square + index],
                quadrupole[3 * square + index],
            ],
            quadrupole1: [
                quadrupole[4 * square + index],
                quadrupole[5 * square + index],
            ],
        })
        .collect()
}

pub(super) fn decode_mulliken_state(
    shell_bytes: &[u8],
    atom_bytes: &[u8],
    shell_count: usize,
    atom_count: usize,
) -> Result<GxtbMullikenStateF32> {
    let shell_packed =
        pod_vec_from_bytes::<[f32; 4]>(shell_bytes, shell_count, "g-xTB Mulliken shell state")?;
    let atom_packed = pod_vec_from_bytes::<AtomMullikenStateGpu>(
        atom_bytes,
        atom_count,
        "g-xTB Mulliken atom state",
    )?;
    Ok(GxtbMullikenStateF32 {
        shell: shell_packed
            .into_iter()
            .map(|value| [value[0], value[1]])
            .collect(),
        atom: atom_packed
            .iter()
            .map(|value| [value.charge_magnet[0], value.charge_magnet[1]])
            .collect(),
        dipole: atom_packed
            .iter()
            .map(|value| {
                [
                    [
                        value.dipole_charge[0],
                        value.dipole_charge[1],
                        value.dipole_charge[2],
                    ],
                    [
                        value.dipole_magnet[0],
                        value.dipole_magnet[1],
                        value.dipole_magnet[2],
                    ],
                ]
            })
            .collect(),
        quadrupole: atom_packed
            .iter()
            .map(|value| {
                [
                    [
                        value.quadrupole_charge0[0],
                        value.quadrupole_charge0[1],
                        value.quadrupole_charge0[2],
                        value.quadrupole_charge0[3],
                        value.quadrupole_charge1[0],
                        value.quadrupole_charge1[1],
                    ],
                    [
                        value.quadrupole_magnet0[0],
                        value.quadrupole_magnet0[1],
                        value.quadrupole_magnet0[2],
                        value.quadrupole_magnet0[3],
                        value.quadrupole_magnet1[0],
                        value.quadrupole_magnet1[1],
                    ],
                ]
            })
            .collect(),
    })
}

impl WebGpuContext {
    pub(super) fn prepare_gxtb_mulliken_graph(
        &self,
        input: GxtbMullikenInputF32<'_>,
        nspin: usize,
        n: usize,
    ) -> Result<GxtbMullikenGraph> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU g-xTB Mulliken extent overflows usize".to_string())
        })?;
        if n == 0
            || !(1..=2).contains(&nspin)
            || input.overlap.len() != square
            || input.dipole_integrals.len() != 3 * square
            || input.quadrupole_integrals.len() != 6 * square
            || input.ao_to_shell.len() != n
            || input.ao_to_atom.len() != n
            || input.reference_shell.is_empty()
            || input.reference_atom.is_empty()
            || !input
                .overlap
                .iter()
                .chain(input.dipole_integrals)
                .chain(input.quadrupole_integrals)
                .chain(input.reference_shell)
                .chain(input.reference_atom)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU g-xTB Mulliken static inputs have inconsistent shape or non-finite values"
                    .to_string(),
            ));
        }
        for ao in 0..n {
            if input.ao_to_shell[ao] as usize >= input.reference_shell.len()
                || input.ao_to_atom[ao] as usize >= input.reference_atom.len()
            {
                return Err(Error::InvalidInput(format!(
                    "WebGPU g-xTB Mulliken AO {ao} owner is out of range"
                )));
            }
        }
        let packed = packed_integrals(
            input.overlap,
            input.dipole_integrals,
            input.quadrupole_integrals,
            square,
        );
        let integrals = self.create_storage("g-xTB Mulliken integrals", &packed)?;
        self.prepare_gxtb_mulliken_graph_from_buffer(input.reference(), nspin, n, integrals, square)
    }

    pub(super) fn prepare_gxtb_mulliken_graph_from_buffer(
        &self,
        input: GxtbMullikenReferenceF32<'_>,
        nspin: usize,
        n: usize,
        integrals: wgpu::Buffer,
        record_count: usize,
    ) -> Result<GxtbMullikenGraph> {
        let expected = record_count.checked_mul(size_of::<AoIntegralGpu>())
            .ok_or_else(|| {
                Error::InvalidInput("resident Mulliken integral extent overflows".into())
            })?;
        if n == 0
            || !(1..=2).contains(&nspin)
            || integrals.size() != expected as u64
            || input.ao_to_shell.len() != n
            || input.ao_to_atom.len() != n
            || input.reference_shell.is_empty()
            || input.reference_atom.is_empty()
            || input
                .ao_to_shell
                .iter()
                .any(|&shell| shell as usize >= input.reference_shell.len())
            || input
                .ao_to_atom
                .iter()
                .any(|&atom| atom as usize >= input.reference_atom.len())
            || !input
                .reference_shell
                .iter()
                .chain(input.reference_atom)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "resident Mulliken buffers and reference populations are inconsistent".into(),
            ));
        }
        let params_value = MullikenParamsGpu {
            n: to_u32(n, "g-xTB Mulliken AO count")?,
            shell_count: to_u32(input.reference_shell.len(), "g-xTB Mulliken shell count")?,
            atom_count: to_u32(input.reference_atom.len(), "g-xTB Mulliken atom count")?,
            nspin: to_u32(nspin, "g-xTB Mulliken spin count")?,
            rounding: [0; 4],
        };
        let owners = input
            .ao_to_shell
            .iter()
            .zip(input.ao_to_atom)
            .map(|(&shell, &atom)| [shell, atom])
            .collect::<Vec<_>>();
        Ok(GxtbMullikenGraph {
            params: self.create_uniform("g-xTB Mulliken params", &params_value),
            integrals,
            owners: self.create_storage("g-xTB Mulliken AO owners", &owners)?,
            reference_shell: self
                .create_storage("g-xTB Mulliken shell reference", input.reference_shell)?,
            reference_atom: self
                .create_storage("g-xTB Mulliken atom reference", input.reference_atom)?,
            shell_output: self.create_output::<[f32; 4]>(
                "g-xTB Mulliken shell state",
                input.reference_shell.len(),
            )?,
            atom_output: self.create_output::<AtomMullikenStateGpu>(
                "g-xTB Mulliken atom state",
                input.reference_atom.len(),
            )?,
            shell_count: input.reference_shell.len(),
            atom_count: input.reference_atom.len(),
            dispatch: [params_value.shell_count.max(params_value.atom_count), 1, 1],
        })
    }

    pub(super) fn encode_gxtb_mulliken_graph(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        graph: &GxtbMullikenGraph,
        density0: &wgpu::Buffer,
        density1: &wgpu::Buffer,
    ) -> Result<()> {
        graph.encode(self, encoder, density0, density1)
    }

}

