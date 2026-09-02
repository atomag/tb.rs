use super::super::{GxtbMullikenInputF32, GxtbMullikenStateF32};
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
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AoIntegralGpu {
    overlap_and_pad: [f32; 4],
    dipole: [f32; 4],
    quadrupole0: [f32; 4],
    quadrupole1: [f32; 4],
}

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
            overlap_and_pad: [overlap[index], 0.0, 0.0, 0.0],
            dipole: [
                dipole[index],
                dipole[square + index],
                dipole[2 * square + index],
                0.0,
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
                0.0,
                0.0,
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
        let params_value = MullikenParamsGpu {
            n: to_u32(n, "g-xTB Mulliken AO count")?,
            shell_count: to_u32(input.reference_shell.len(), "g-xTB Mulliken shell count")?,
            atom_count: to_u32(input.reference_atom.len(), "g-xTB Mulliken atom count")?,
            nspin: to_u32(nspin, "g-xTB Mulliken spin count")?,
        };
        let packed = packed_integrals(
            input.overlap,
            input.dipole_integrals,
            input.quadrupole_integrals,
            square,
        );
        let owners = input
            .ao_to_shell
            .iter()
            .zip(input.ao_to_atom)
            .map(|(&shell, &atom)| [shell, atom])
            .collect::<Vec<_>>();
        Ok(GxtbMullikenGraph {
            params: self.create_uniform("g-xTB Mulliken params", &params_value),
            integrals: self.create_storage("g-xTB Mulliken integrals", &packed)?,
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
            dispatch: [
                div_ceil(params_value.shell_count.max(params_value.atom_count), 64),
                1,
                1,
            ],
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

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gxtb_mulliken_state_f32(
        &self,
        density0: &[f32],
        density1: Option<&[f32]>,
        overlap: &[f32],
        dipole_integrals: &[f32],
        quadrupole_integrals: &[f32],
        ao_to_shell: &[u32],
        ao_to_atom: &[u32],
        reference_shell: &[f32],
        reference_atom: &[f32],
        n: usize,
    ) -> Result<GxtbMullikenStateF32> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU g-xTB Mulliken extent overflows usize".to_string())
        })?;
        let nspin = if density1.is_some() { 2 } else { 1 };
        let density1_values = density1.unwrap_or(density0);
        if density0.len() != square
            || density1_values.len() != square
            || !density0
                .iter()
                .chain(density1_values)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU g-xTB Mulliken density inputs are invalid".to_string(),
            ));
        }
        let graph = self.prepare_gxtb_mulliken_graph(
            GxtbMullikenInputF32 {
                overlap,
                dipole_integrals,
                quadrupole_integrals,
                ao_to_shell,
                ao_to_atom,
                reference_shell,
                reference_atom,
            },
            nspin,
            n,
        )?;
        let density0_buffer = self.create_storage("g-xTB Mulliken density 0", density0)?;
        let density1_buffer = self.create_storage("g-xTB Mulliken density 1", density1_values)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("g-xTB Mulliken compact graph"),
            });
        self.encode_gxtb_mulliken_graph(&mut encoder, &graph, &density0_buffer, &density1_buffer)?;
        self.submit(encoder.finish());
        self.readback_many(
            &[
                (
                    &graph.shell_output,
                    graph.shell_count * size_of::<[f32; 4]>(),
                ),
                (
                    &graph.atom_output,
                    graph.atom_count * size_of::<AtomMullikenStateGpu>(),
                ),
            ],
            "g-xTB Mulliken compact state",
            |slices| {
                decode_mulliken_state(slices[0], slices[1], graph.shell_count, graph.atom_count)
            },
        )
    }
}
