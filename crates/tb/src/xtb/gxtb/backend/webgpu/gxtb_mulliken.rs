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
        let packed = packed_integrals(
            input.overlap,
            input.dipole_integrals,
            input.quadrupole_integrals,
            square,
        );
        let integrals = self.create_storage("g-xTB Mulliken integrals", &packed)?;
        self.prepare_gxtb_mulliken_graph_from_buffer(input.reference(), nspin, n, integrals)
    }

    pub(super) fn prepare_gxtb_mulliken_graph_from_buffer(
        &self,
        input: GxtbMullikenReferenceF32<'_>,
        nspin: usize,
        n: usize,
        integrals: wgpu::Buffer,
    ) -> Result<GxtbMullikenGraph> {
        let expected = n
            .checked_mul(n)
            .and_then(|square| square.checked_mul(size_of::<AoIntegralGpu>()))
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::electronic::ElectronicState;
    use crate::scf::geometry::build_scf_geometry_cache;
    use crate::xtb::h0::CoreHamiltonian;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;

    #[test]
    fn resident_mulliken_parallel_tails_and_noncontiguous_owners_match_f64() {
        let context = WebGpuContext::request_blocking().expect("native GPU required");
        for n in [65, 97] {
            let square = n * n;
            let density: Vec<f32> = (0..square)
                .map(|i| ((i * 17 + 3) % 23) as f32 * 0.007 - 0.08)
                .collect();
            let beta: Vec<f32> = density.iter().map(|x| 0.37 * x).collect();
            let overlap: Vec<f32> = (0..square)
                .map(|i| ((i * 11 + 7) % 29) as f32 * 0.009 - 0.1)
                .collect();
            let dipole: Vec<f32> = (0..3 * square)
                .map(|i| ((i * 13 + 5) % 31) as f32 * 0.003 - 0.04)
                .collect();
            let quad: Vec<f32> = (0..6 * square)
                .map(|i| ((i * 19 + 2) % 37) as f32 * 0.002 - 0.03)
                .collect();
            let shells: Vec<u32> = (0..n).map(|i| (i % 7) as u32).collect();
            let atoms: Vec<u32> = (0..n).map(|i| ((i / 3) % 5) as u32).collect();
            for spin in [1, 2] {
                let actual = context
                    .gxtb_mulliken_state_f32(
                        &density,
                        (spin == 2).then_some(beta.as_slice()),
                        &overlap,
                        &dipole,
                        &quad,
                        &shells,
                        &atoms,
                        &[8.0; 8],
                        &[10.0; 6],
                        n,
                    )
                    .unwrap();
                let mut shell = [[0.0_f64; 2]; 8];
                let mut atom = [[[0.0_f64; 10]; 2]; 6];
                for mu in 0..n {
                    for nu in 0..n {
                        let integral = nu * n + mu;
                        for s in 0..spin {
                            let p = f64::from(if s == 0 {
                                density[mu * n + nu]
                            } else {
                                beta[mu * n + nu]
                            });
                            shell[shells[mu] as usize][s] += p * f64::from(overlap[integral]);
                            atom[atoms[mu] as usize][s][0] += p * f64::from(overlap[integral]);
                            for c in 0..3 {
                                atom[atoms[mu] as usize][s][1 + c] -=
                                    p * f64::from(dipole[c * square + integral]);
                            }
                            for c in 0..6 {
                                atom[atoms[mu] as usize][s][4 + c] -=
                                    p * f64::from(quad[c * square + integral]);
                            }
                        }
                    }
                }
                let close = |a: f32, b: f64| {
                    assert!(
                        (f64::from(a) - b).abs() < 2e-6,
                        "n={n} spin={spin}: {a:e}/{b:e}"
                    )
                };
                for a in 0..8 {
                    close(actual.shell[a][0], 8.0 - shell[a][0] - shell[a][1]);
                    close(
                        actual.shell[a][1],
                        if spin == 2 {
                            -shell[a][0] + shell[a][1]
                        } else {
                            0.0
                        },
                    );
                }
                for a in 0..6 {
                    close(actual.atom[a][0], 10.0 - atom[a][0][0] - atom[a][1][0]);
                    close(
                        actual.atom[a][1],
                        if spin == 2 {
                            -atom[a][0][0] + atom[a][1][0]
                        } else {
                            0.0
                        },
                    );
                    for c in 0..9 {
                        let index = if c < 3 {
                            1 + c
                        } else {
                            4 + [0, 1, 3, 2, 4, 5][c - 3]
                        };
                        let sum = atom[a][0][index] + atom[a][1][index];
                        let difference = if spin == 2 {
                            atom[a][0][index] - atom[a][1][index]
                        } else {
                            0.0
                        };
                        if c < 3 {
                            close(actual.dipole[a][0][c], sum);
                            close(actual.dipole[a][1][c], difference);
                        } else {
                            close(actual.quadrupole[a][0][c - 3], sum);
                            close(actual.quadrupole[a][1][c - 3], difference);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn resident_mulliken_preserves_small_charge_contributions() {
        // mulliken.f90::get_mulliken_shell_charges: q = n0 - sum(P * S).
        // Every off-diagonal product is exact and smaller than half an ULP at 1.
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        let n = 33usize;
        let mut density = vec![0.25_f32; n * n];
        let mut overlap = vec![2.0_f32.powi(-24); n * n];
        for i in 0..n {
            density[i * n + i] = 1.0;
            overlap[i * n + i] = 1.0;
        }
        let beta: Vec<f32> = density.iter().map(|&p| 0.5 * p).collect();
        let owners: Vec<u32> = (0..n as u32).collect();
        let dipole = vec![0.0_f32; 3 * n * n];
        let quadrupole = vec![0.0_f32; 6 * n * n];
        for nspin in [1, 2] {
            let scale = if nspin == 1 { 1.0_f32 } else { 1.5 };
            let reference = vec![scale; n];
            let actual = context
                .gxtb_mulliken_state_f32(
                    &density,
                    (nspin == 2).then_some(beta.as_slice()),
                    &overlap,
                    &dipole,
                    &quadrupole,
                    &owners,
                    &owners,
                    &reference,
                    &reference,
                    n,
                )
                .unwrap();
            let expected = -scale * (n - 1) as f32 * 2.0_f32.powi(-26);
            assert_ne!(expected, 0.0);
            for owner in 0..n {
                assert_eq!(
                    actual.shell[owner][0], expected,
                    "shell {owner}, nspin={nspin}"
                );
                assert_eq!(
                    actual.atom[owner][0], expected,
                    "atom {owner}, nspin={nspin}"
                );
            }
        }
    }

    #[test]
    fn resident_mulliken_matches_native_directed_traceless_integrals() {
        // ref/tblite/src/tblite/wavefunction/mulliken.f90:
        // get_mulliken_atomic_multipoles contracts the prepared integral directly.
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.2, -0.3, 0.1),
                Point3::new(1.6, 0.8, -0.2),
                Point3::new(-0.8, 1.1, 0.7),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let prepared = build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).unwrap();
        let geometry = prepared.as_problem();
        let n = basis.nao();
        let overlap: Vec<f32> = geometry
            .integrals
            .overlap
            .iter()
            .map(|&x| x as f32)
            .collect();
        let dipole: Vec<f32> = geometry
            .integrals
            .materialize_dipole_dense(n)
            .iter()
            .flat_map(|m| m.iter().map(|&x| x as f32))
            .collect();
        let quadrupole: Vec<f32> = geometry
            .integrals
            .materialize_quadrupole_dense(n)
            .iter()
            .flat_map(|m| m.iter().map(|&x| x as f32))
            .collect();
        let ao_shell: Vec<u32> = basis
            .layout()
            .ao_to_shell
            .iter()
            .map(|&x| x as u32)
            .collect();
        let ao_atom: Vec<u32> = basis
            .layout()
            .ao_to_atom
            .iter()
            .map(|&x| x as u32)
            .collect();
        let context = WebGpuContext::request_blocking().unwrap();
        for nspin in [1, 2] {
            let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
            wfn.initialize_occupation(8, nspin);
            for spin in 0..nspin {
                for row in 0..n {
                    for col in 0..n {
                        let value = ((row.min(col) * 17 + row.max(col) * 7 + 3) % 19) as f32
                            * 0.013
                            + if row == col { 0.7 } else { 0.0 };
                        wfn.density[spin][[row, col]] =
                            f64::from(value * (1.0 - spin as f32 * 0.37));
                    }
                }
            }
            wfn.refresh_mulliken_channels_from_integrals_precomputed(
                &geometry.integrals,
                &geometry.sparse_kernel_cache,
                &geometry.mulliken_projection_cache,
            );
            let density0: Vec<f32> = wfn.density[0].iter().map(|&x| x as f32).collect();
            let density1: Vec<f32> = if nspin == 2 {
                wfn.density[1].iter().map(|&x| x as f32).collect()
            } else {
                Vec::new()
            };
            let ref_shell: Vec<f32> = wfn.n0sh.iter().map(|&x| x as f32).collect();
            let ref_atom: Vec<f32> = wfn.n0at.iter().map(|&x| x as f32).collect();
            let actual = context
                .gxtb_mulliken_state_f32(
                    &density0,
                    (nspin == 2).then_some(density1.as_slice()),
                    &overlap,
                    &dipole,
                    &quadrupole,
                    &ao_shell,
                    &ao_atom,
                    &ref_shell,
                    &ref_atom,
                    n,
                )
                .unwrap();
            let mut largest = [0.0_f64; 4];
            for spin in 0..nspin {
                for shell in 0..basis.nsh {
                    largest[0] = largest[0]
                        .max((f64::from(actual.shell[shell][spin]) - wfn.qsh[spin][shell]).abs());
                }
                for atom in 0..structure.natoms {
                    largest[1] = largest[1]
                        .max((f64::from(actual.atom[atom][spin]) - wfn.qat[spin][atom]).abs());
                    for k in 0..3 {
                        largest[2] = largest[2].max(
                            (f64::from(actual.dipole[atom][spin][k]) - wfn.dpat[spin][[k, atom]])
                                .abs(),
                        );
                    }
                    for k in 0..6 {
                        largest[3] = largest[3].max(
                            (f64::from(actual.quadrupole[atom][spin][k])
                                - wfn.qpat[spin][[k, atom]])
                            .abs(),
                        );
                    }
                }
            }
            assert!(
                wfn.qpat[0].iter().any(|x| x.abs() > 0.1),
                "non-vacuous quadrupole fixture"
            );
            assert!(
                largest.iter().all(|&x| x <= 2.0e-6),
                "nspin={nspin}, shell/atom/dipole/quadrupole errors={largest:?}"
            );
        }
    }
}
