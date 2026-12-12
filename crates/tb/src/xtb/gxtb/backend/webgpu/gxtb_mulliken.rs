#[cfg(test)]
use super::super::GxtbMullikenInputF32;
use super::super::{GxtbMullikenReferenceF32, GxtbMullikenStateF32};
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

    #[cfg(test)]
    pub(super) fn encode(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        density0: &wgpu::Buffer,
        density1: &wgpu::Buffer,
    ) -> Result<()> {
        context.encode_dispatch(
            encoder,
            find_kernel("gxtb_resident_mulliken_indexed_main")?,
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

#[cfg(test)]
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

// Binding 4 packs shell and atom lists in the two columns of a uint2 array.
// The first max(shells, atoms) + 1 rows hold absolute offsets into the array.
fn mulliken_owners(input: GxtbMullikenReferenceF32<'_>) -> Result<Vec<[u32; 2]>> {
    let n = input.ao_to_shell.len();
    let groups = input.reference_shell.len().max(input.reference_atom.len());
    let rows = n
        .checked_add(groups)
        .and_then(|count| count.checked_add(1))
        .ok_or_else(|| Error::InvalidInput("Mulliken ownership extent overflows usize".into()))?;
    to_u32(rows, "Mulliken ownership extent")?;
    let first_ao = groups + 1;
    let mut table = vec![[0u32; 2]; rows];
    for (column, mapping) in [input.ao_to_shell, input.ao_to_atom].into_iter().enumerate() {
        for &owner in mapping {
            table[owner as usize][column] += 1;
        }
        let mut end = first_ao as u32;
        for row in &mut table[..first_ao] {
            end += row[column];
            row[column] = end;
        }
        // Fill each list backwards from its exclusive end. This leaves its
        // start in the offset table and preserves increasing AO order.
        for (mu, &owner) in mapping.iter().enumerate().rev() {
            let cursor = &mut table[owner as usize][column];
            *cursor -= 1;
            let slot = *cursor as usize;
            table[slot][column] = mu as u32;
        }
    }
    Ok(table)
}

#[test]
fn mulliken_lists_preserve_interleaved_ao_order_and_empty_owners() {
    let input = GxtbMullikenReferenceF32 {
        ao_to_shell: &[2, 0, 2, 3, 0, 2],
        ao_to_atom: &[1, 2, 1, 0, 2, 1],
        reference_shell: &[0.0; 4],
        reference_atom: &[0.0; 3],
    };
    let table = mulliken_owners(input).unwrap();
    let n = input.ao_to_shell.len();
    let groups = input.reference_shell.len().max(input.reference_atom.len());
    assert_eq!(table.len(), groups + 1 + n);
    assert_eq!(table[0], [(groups + 1) as u32; 2]);
    assert_eq!(table[groups], [table.len() as u32; 2]);
    // Compare each shader range with the original ascending AO scan.
    for (column, mapping) in [input.ao_to_shell, input.ao_to_atom].into_iter().enumerate() {
        for owner in 0..groups {
            let begin = table[owner][column] as usize;
            let end = table[owner + 1][column] as usize;
            let indices = table[begin..end].iter().map(|row| row[column] as usize);
            assert!(indices.eq((0..n).filter(|&mu| mapping[mu] as usize == owner)));
        }
    }
}

impl WebGpuContext {
    #[cfg(test)]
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
        let owners = mulliken_owners(input)?;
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

    #[cfg(test)]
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

