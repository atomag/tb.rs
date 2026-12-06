use super::super::{GxtbAesAtomF32, GxtbScfFockOutputF32};
use super::gxtb_kfock::{
    GxtbKfockCoefficientResident, GxtbKfockDynamicInputF32, GxtbKfockResident,
    GxtbKfockResidentCoefficientInputF32, GxtbKfockShellMetaF32,
};
use super::gxtb_potential::{GxtbPotentialResident, PotentialAesAtomGpu};
use super::gxtb_scf::{AtomPotentialGpu, GxtbScfFockResident, GxtbScfFockTicket};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

const COMPACT_FUSED_MAX_NAO: usize = 32_768;

#[derive(Debug, Clone, PartialEq, Eq)]
struct CompactDynamicLayout {
    shell_state: std::ops::Range<usize>,
    atomic_charge: std::ops::Range<usize>,
    aes_atoms: std::ops::Range<usize>,
    cpu_shell: std::ops::Range<usize>,
    cpu_atom: std::ops::Range<usize>,
    total_bytes: usize,
}

fn compact_dynamic_range(
    cursor: &mut usize,
    bytes: usize,
    alignment: usize,
    label: &str,
) -> Result<std::ops::Range<usize>> {
    let start = align_up(*cursor, alignment).ok_or_else(|| {
        Error::InvalidInput(format!("compact dynamic {label} offset overflows usize"))
    })?;
    let end = start.checked_add(bytes).ok_or_else(|| {
        Error::InvalidInput(format!("compact dynamic {label} extent overflows usize"))
    })?;
    *cursor = end;
    Ok(start..end)
}

fn compact_dynamic_layout(
    shell_count: usize,
    atom_count: usize,
    alignment: usize,
) -> Result<CompactDynamicLayout> {
    if shell_count == 0 || atom_count == 0 || alignment == 0 {
        return Err(Error::InvalidInput(
            "compact dynamic layout requires nonzero shell, atom, and alignment extents"
                .to_string(),
        ));
    }
    let shell_state_bytes = shell_count
        .checked_mul(std::mem::size_of::<[f32; 4]>())
        .ok_or_else(|| {
            Error::InvalidInput("compact shell-state extent overflows usize".to_string())
        })?;
    let atomic_charge_bytes = atom_count
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| {
            Error::InvalidInput("compact atom-charge extent overflows usize".to_string())
        })?;
    let aes_atom_bytes = atom_count
        .checked_mul(std::mem::size_of::<PotentialAesAtomGpu>())
        .ok_or_else(|| {
            Error::InvalidInput("compact AES-atom extent overflows usize".to_string())
        })?;
    let cpu_shell_bytes = shell_count
        .checked_mul(std::mem::size_of::<[f32; 4]>())
        .ok_or_else(|| {
            Error::InvalidInput("compact CPU-shell extent overflows usize".to_string())
        })?;
    let cpu_atom_bytes = atom_count
        .checked_mul(std::mem::size_of::<AtomPotentialGpu>())
        .ok_or_else(|| {
            Error::InvalidInput("compact CPU-atom extent overflows usize".to_string())
        })?;

    let mut cursor = 0usize;
    let shell_state =
        compact_dynamic_range(&mut cursor, shell_state_bytes, alignment, "shell state")?;
    let atomic_charge =
        compact_dynamic_range(&mut cursor, atomic_charge_bytes, alignment, "atomic charge")?;
    let aes_atoms = compact_dynamic_range(&mut cursor, aes_atom_bytes, alignment, "AES atoms")?;
    let cpu_shell = compact_dynamic_range(&mut cursor, cpu_shell_bytes, alignment, "CPU shell")?;
    let cpu_atom = compact_dynamic_range(&mut cursor, cpu_atom_bytes, alignment, "CPU atom")?;
    let total_bytes = align_up(cursor, std::mem::size_of::<u32>()).ok_or_else(|| {
        Error::InvalidInput("compact dynamic arena size overflows usize".to_string())
    })?;

    Ok(CompactDynamicLayout {
        shell_state,
        atomic_charge,
        aes_atoms,
        cpu_shell,
        cpu_atom,
        total_bytes,
    })
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PackParamsGpu {
    shell_count: u32,
    atom_count: u32,
    third_active: u32,
    spin_active: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CompactShellParamsGpu {
    counts: [u32; 4],
    offsets0: [u32; 4],
    offsets1: [u32; 4],
    switch_values: [f32; 4],
}

struct CompactFusedPotentialFockResident {
    _shell_params: wgpu::Buffer,
    shell_state: wgpu::Buffer,
    atom_pipeline: wgpu::ComputePipeline,
    atom_bind_group: wgpu::BindGroup,
    shell_pipeline: wgpu::ComputePipeline,
    shell_bind_group: wgpu::BindGroup,
}

pub(super) struct GxtbFusedPotentialFockResident {
    potential_signature: u64,
    fock_signature: u64,
    n: usize,
    nspin: usize,
    shell_count: usize,
    atom_count: usize,
    has_third: bool,
    has_spin: bool,
    _params: wgpu::Buffer,
    cpu_shell: wgpu::Buffer,
    cpu_atom: wgpu::Buffer,
    _method_shell: wgpu::Buffer,
    method_pack_pipeline: wgpu::ComputePipeline,
    method_pack_bind_group: wgpu::BindGroup,
    shell_combine_pipeline: wgpu::ComputePipeline,
    shell_combine_bind_group: wgpu::BindGroup,
    atom_combine_pipeline: wgpu::ComputePipeline,
    atom_combine_bind_group: wgpu::BindGroup,
    compact: Option<CompactFusedPotentialFockResident>,
    generation_kfock: Option<GxtbKfockResident>,
    generation_kfock_coefficients: Option<GxtbKfockCoefficientResident>,
    host_shell_state: Box<[[f32; 4]]>,
    host_aes_atoms: Box<[PotentialAesAtomGpu]>,
    host_cpu_shell: Box<[[f32; 4]]>,
    host_cpu_atom: Box<[AtomPotentialGpu]>,
}

impl GxtbFusedPotentialFockResident {
    fn matches(&self, potential: &GxtbPotentialResident, fock: &GxtbScfFockResident) -> bool {
        self.potential_signature == potential.signature
            && self.fock_signature == fock.signature
            && self.n == fock.n
            && self.nspin == fock.nspin
            && self.shell_count == potential.shell_count
            && self.shell_count == fock.shell_count
            && self.atom_count == potential.atom_count
            && self.atom_count == fock.atom_count
            && self.has_third == potential.has_third
            && self.has_spin == potential.has_spin
    }
}

fn create_bind_group(
    context: &WebGpuContext,
    label: &'static str,
    pipeline: &wgpu::ComputePipeline,
    bindings: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let layout = pipeline.get_bind_group_layout(0);
    let entries = bindings
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect::<Vec<_>>();
    context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &layout,
            entries: &entries,
        })
}

fn pack_aes_atoms_into(atoms: &[GxtbAesAtomF32], output: &mut [PotentialAesAtomGpu]) {
    debug_assert_eq!(atoms.len(), output.len());
    for (atom, packed) in atoms.iter().zip(output) {
        *packed = PotentialAesAtomGpu {
            charge_response: [atom.charge, atom.dipole_response, 0.0, 0.0],
            dipole: [atom.dipole[0], atom.dipole[1], atom.dipole[2], 0.0],
            quadrupole0: [
                atom.quadrupole[0],
                atom.quadrupole[1],
                atom.quadrupole[2],
                atom.quadrupole[3],
            ],
            quadrupole1: [atom.quadrupole[4], atom.quadrupole[5], 0.0, 0.0],
        };
    }
}

fn pack_cpu_residual_into(
    shell_potential: &[[f32; 2]],
    atom_dipole_potential: &[[[f32; 3]; 2]],
    atom_quadrupole_potential: &[[[f32; 6]; 2]],
    shell_output: &mut [[f32; 4]],
    atom_output: &mut [AtomPotentialGpu],
) {
    debug_assert_eq!(shell_potential.len(), shell_output.len());
    debug_assert_eq!(atom_dipole_potential.len(), atom_output.len());
    debug_assert_eq!(atom_quadrupole_potential.len(), atom_output.len());
    for (value, packed) in shell_potential.iter().zip(shell_output) {
        *packed = [value[0], value[1], 0.0, 0.0];
    }
    for ((dipole, quadrupole), packed) in atom_dipole_potential
        .iter()
        .zip(atom_quadrupole_potential)
        .zip(atom_output)
    {
        *packed = AtomPotentialGpu {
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
        };
    }
}

impl WebGpuContext {
    pub(crate) fn clear_gxtb_fused_potential_fock_resident(&self) {
        *self
            .gxtb_fused_potential_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    pub(crate) fn prepare_gxtb_fused_potential_fock_resident(&self) -> Result<()> {
        let potential_guard = self
            .gxtb_potential
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let potential = potential_guard.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "fused g-xTB graph requires resident potential resources".to_string(),
            )
        })?;
        let fock_guard = self
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fock = fock_guard.as_ref().ok_or_else(|| {
            Error::InvalidInput("fused g-xTB graph requires resident Fock resources".to_string())
        })?;
        if potential.shell_count != fock.shell_count || potential.atom_count != fock.atom_count {
            return Err(Error::InvalidInput(
                "fused g-xTB potential and Fock resource extents disagree".to_string(),
            ));
        }
        {
            let current = self
                .gxtb_fused_potential_fock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if current
                .as_ref()
                .map(|resident| resident.matches(potential, fock))
                .unwrap_or(false)
            {
                return Ok(());
            }
        }

        let params = PackParamsGpu {
            shell_count: to_u32(potential.shell_count, "fused shell count")?,
            atom_count: to_u32(potential.atom_count, "fused atom count")?,
            third_active: u32::from(potential.has_third),
            spin_active: u32::from(potential.has_spin),
        };
        let params_buffer = self.create_uniform("g-xTB fused potential-Fock params", &params);
        let cpu_shell = self.create_storage_mutable(
            "g-xTB fused CPU residual shell potential",
            &vec![[0.0_f32; 4]; potential.shell_count],
        )?;
        let cpu_atom = self.create_storage_mutable(
            "g-xTB fused CPU residual atom potential",
            &vec![AtomPotentialGpu::zeroed(); potential.atom_count],
        )?;
        let method_shell = self.create_storage_mutable(
            "g-xTB fused method shell potential",
            &vec![[0.0_f32; 4]; potential.shell_count],
        )?;
        let host_shell_state = vec![[0.0_f32; 4]; potential.shell_count].into_boxed_slice();
        let host_aes_atoms =
            vec![PotentialAesAtomGpu::zeroed(); potential.atom_count].into_boxed_slice();
        let host_cpu_shell = vec![[0.0_f32; 4]; potential.shell_count].into_boxed_slice();
        let host_cpu_atom =
            vec![AtomPotentialGpu::zeroed(); potential.atom_count].into_boxed_slice();
        let compact = if fock.n <= COMPACT_FUSED_MAX_NAO {
            let shell_params = CompactShellParamsGpu {
                counts: [
                    params.shell_count,
                    params.atom_count,
                    params.third_active,
                    params.spin_active,
                ],
                offsets0: potential.fused_shell_offsets0,
                offsets1: potential.fused_shell_offsets1,
                switch_values: potential.first_order_switch,
            };
            let shell_params_buffer =
                self.create_uniform("g-xTB compact fused shell params", &shell_params);
            let shell_state = self.create_storage_mutable(
                "g-xTB compact fused shell state",
                &vec![[0.0_f32; 4]; potential.shell_count],
            )?;
            let atom_pipeline = self.pipeline(find_kernel("gxtb_scf_atom_potential_fused_main")?);
            let atom_bind_group = create_bind_group(
                self,
                "g-xTB compact fused atom potential",
                &atom_pipeline,
                &[
                    (0, &potential.aes_params),
                    (1, &potential.positions),
                    (2, &potential.aes_atoms),
                    (3, &potential.reference_distances),
                    (4, &cpu_atom),
                    (5, &potential.aes_scalar_output),
                    (6, &fock.atom_buffer),
                ],
            );
            let shell_pipeline = self.pipeline(find_kernel("gxtb_scf_shell_potential_fused_main")?);
            let shell_bind_group = create_bind_group(
                self,
                "g-xTB compact fused shell potential",
                &shell_pipeline,
                &[
                    (0, &shell_params_buffer),
                    (1, &shell_state),
                    (2, &potential.atomic_charge),
                    (3, &potential.shell_to_atom),
                    (4, &potential.fused_shell_static),
                    (5, &cpu_shell),
                    (6, &potential.aes_scalar_output),
                    (7, &fock.shell_buffer),
                ],
            );
            Some(CompactFusedPotentialFockResident {
                _shell_params: shell_params_buffer,
                shell_state,
                atom_pipeline,
                atom_bind_group,
                shell_pipeline,
                shell_bind_group,
            })
        } else {
            None
        };

        let tb3 = potential
            .tb3_output
            .as_ref()
            .unwrap_or(&potential.tb4_output);
        let spin = potential
            .spin_output
            .as_ref()
            .unwrap_or(&potential.tb4_output);

        let method_pack_pipeline = self.pipeline(find_kernel("gxtb_scf_method_shell_pack_main")?);
        let method_pack_bind_group = create_bind_group(
            self,
            "g-xTB fused method shell pack",
            &method_pack_pipeline,
            &[
                (0, &params_buffer),
                (1, &potential.shell_to_atom),
                (2, &potential.tb1_shell_output),
                (3, &potential.tb1_atom_output),
                (4, &potential.tb2_output),
                (5, tb3),
                (6, &potential.tb4_output),
                (7, spin),
                (8, &method_shell),
            ],
        );
        let shell_combine_pipeline = self.pipeline(find_kernel("gxtb_scf_shell_combine_main")?);
        let shell_combine_bind_group = create_bind_group(
            self,
            "g-xTB fused shell combine",
            &shell_combine_pipeline,
            &[
                (0, &params_buffer),
                (1, &potential.shell_to_atom),
                (2, &cpu_shell),
                (3, &method_shell),
                (4, &potential.aes_scalar_output),
                (5, &fock.shell_buffer),
            ],
        );
        let atom_combine_pipeline = self.pipeline(find_kernel("gxtb_scf_atom_combine_main")?);
        let atom_combine_bind_group = create_bind_group(
            self,
            "g-xTB fused atom combine",
            &atom_combine_pipeline,
            &[
                (0, &params_buffer),
                (1, &cpu_atom),
                (2, &potential.aes_dipole_output),
                (3, &potential.aes_quadrupole0_output),
                (4, &potential.aes_quadrupole1_output),
                (5, &fock.atom_buffer),
            ],
        );

        *self
            .gxtb_fused_potential_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            Some(GxtbFusedPotentialFockResident {
                potential_signature: potential.signature,
                fock_signature: fock.signature,
                n: fock.n,
                nspin: fock.nspin,
                shell_count: potential.shell_count,
                atom_count: potential.atom_count,
                has_third: potential.has_third,
                has_spin: potential.has_spin,
                _params: params_buffer,
                cpu_shell,
                cpu_atom,
                _method_shell: method_shell,
                method_pack_pipeline,
                method_pack_bind_group,
                shell_combine_pipeline,
                shell_combine_bind_group,
                atom_combine_pipeline,
                atom_combine_bind_group,
                compact,
                generation_kfock: None,
                generation_kfock_coefficients: None,
                host_shell_state,
                host_aes_atoms,
                host_cpu_shell,
                host_cpu_atom,
            });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_gxtb_fused_generation_kfock_resident_f32(
        &self,
        overlap: &[f32],
        shell_meta: &[GxtbKfockShellMetaF32],
        ao_to_shell: &[u32],
        coefficients: GxtbKfockResidentCoefficientInputF32<'_>,
        atom_count: usize,
        max_local_shells: usize,
        n: usize,
    ) -> Result<()> {
        let fock_guard = self
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fock = fock_guard.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "resident generation KFOCK requires prepared SCF Fock resources".to_string(),
            )
        })?;
        let mut fused_guard = self
            .gxtb_fused_potential_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fused = fused_guard.as_mut().ok_or_else(|| {
            Error::InvalidInput(
                "resident generation KFOCK requires prepared fused resources".to_string(),
            )
        })?;
        if fock.n != n
            || fock.nspin != 1
            || fused.n != n
            || fused.nspin != 1
            || fused.shell_count != shell_meta.len()
            || fused.atom_count != atom_count
            || fused.compact.is_none()
        {
            return Err(Error::InvalidInput(
                "resident generation KFOCK supports matching restricted compact Fock graphs only"
                    .to_string(),
            ));
        }
        let kfock_matches = fused.generation_kfock.as_ref().is_some_and(|resident| {
            resident.matches(n, shell_meta.len(), atom_count, max_local_shells)
        });
        if !kfock_matches {
            let kfock = if overlap.is_empty() {
                let square = n.checked_mul(n).ok_or_else(|| {
                    Error::InvalidInput(
                        "resident KFOCK AO-square extent overflows usize".to_string(),
                    )
                })?;
                let density = self.create_output::<f32>("resident KFOCK density", square)?;
                GxtbKfockResident::new_with_spin_buffers(
                    self,
                    &fock.alpha_output,
                    None,
                    &density,
                    None,
                    &fock.overlap_buffer,
                    shell_meta,
                    ao_to_shell,
                    atom_count,
                    max_local_shells,
                    n,
                    Some(coefficients.pair_prefactor),
                    fock.kfock_overlap_tiles.clone(),
                )?
            } else {
                GxtbKfockResident::new(
                    self,
                    &fock.alpha_output,
                    overlap,
                    shell_meta,
                    ao_to_shell,
                    atom_count,
                    max_local_shells,
                    n,
                    Some(coefficients.pair_prefactor),
                )?
            };
            fused.generation_kfock = Some(kfock);
            fused.generation_kfock_coefficients = None;
        }
        if fused.generation_kfock_coefficients.is_none() {
            let shell_state = fused
                .compact
                .as_ref()
                .expect("compact generation KFOCK was validated above")
                .shell_state
                .clone();
            let graph = fused
                .generation_kfock
                .as_ref()
                .expect("generation KFOCK was initialized above")
                .prepare_resident_coefficients(self, &shell_state, coefficients)?;
            fused.generation_kfock_coefficients = Some(graph);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_gxtb_fused_potential_fock_resident_f32(
        &self,
        shell_charge: &[f32],
        atomic_charge: &[f32],
        magnetization: Option<&[f32]>,
        aes_atoms: &[GxtbAesAtomF32],
        cpu_shell_potential: &[[f32; 2]],
        cpu_atom_dipole_potential: &[[[f32; 3]; 2]],
        cpu_atom_quadrupole_potential: &[[[f32; 6]; 2]],
    ) -> Result<GxtbScfFockTicket> {
        self.begin_gxtb_fused_potential_fock_resident_impl(
            shell_charge,
            atomic_charge,
            magnetization,
            aes_atoms,
            cpu_shell_potential,
            cpu_atom_dipole_potential,
            cpu_atom_quadrupole_potential,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_gxtb_fused_generation_fock_resident_f32(
        &self,
        shell_charge: &[f32],
        atomic_charge: &[f32],
        aes_atoms: &[GxtbAesAtomF32],
        cpu_shell_potential: &[[f32; 2]],
        cpu_atom_dipole_potential: &[[[f32; 3]; 2]],
        cpu_atom_quadrupole_potential: &[[[f32; 6]; 2]],
        kfock_input: GxtbKfockDynamicInputF32<'_>,
    ) -> Result<GxtbScfFockTicket> {
        self.begin_gxtb_fused_potential_fock_resident_impl(
            shell_charge,
            atomic_charge,
            None,
            aes_atoms,
            cpu_shell_potential,
            cpu_atom_dipole_potential,
            cpu_atom_quadrupole_potential,
            Some(kfock_input),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_gxtb_fused_potential_fock_resident_impl(
        &self,
        shell_charge: &[f32],
        atomic_charge: &[f32],
        magnetization: Option<&[f32]>,
        aes_atoms: &[GxtbAesAtomF32],
        cpu_shell_potential: &[[f32; 2]],
        cpu_atom_dipole_potential: &[[[f32; 3]; 2]],
        cpu_atom_quadrupole_potential: &[[[f32; 6]; 2]],
        kfock_input: Option<GxtbKfockDynamicInputF32<'_>>,
    ) -> Result<GxtbScfFockTicket> {
        if shell_charge.is_empty()
            || atomic_charge.is_empty()
            || aes_atoms.len() != atomic_charge.len()
            || cpu_shell_potential.len() != shell_charge.len()
            || cpu_atom_dipole_potential.len() != atomic_charge.len()
            || cpu_atom_quadrupole_potential.len() != atomic_charge.len()
            || !shell_charge.iter().all(|value| value.is_finite())
            || !atomic_charge.iter().all(|value| value.is_finite())
            || !magnetization
                .into_iter()
                .flatten()
                .all(|value| value.is_finite())
            || !cpu_shell_potential
                .iter()
                .flatten()
                .all(|value| value.is_finite())
            || !cpu_atom_dipole_potential
                .iter()
                .flatten()
                .flatten()
                .chain(cpu_atom_quadrupole_potential.iter().flatten().flatten())
                .all(|value| value.is_finite())
            || !aes_atoms.iter().all(|atom| {
                atom.charge.is_finite()
                    && atom.dipole_response.is_finite()
                    && atom
                        .dipole
                        .iter()
                        .chain(&atom.quadrupole)
                        .all(|value| value.is_finite())
            })
        {
            return Err(Error::InvalidInput(
                "fused g-xTB dynamic inputs are inconsistent or non-finite".to_string(),
            ));
        }
        let potential_guard = self
            .gxtb_potential
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let potential = potential_guard.as_ref().ok_or_else(|| {
            Error::InvalidInput("fused g-xTB potential graph is not prepared".to_string())
        })?;
        let fock_guard = self
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fock = fock_guard.as_ref().ok_or_else(|| {
            Error::InvalidInput("fused g-xTB Fock graph is not prepared".to_string())
        })?;
        let mut fused_guard = self
            .gxtb_fused_potential_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fused = fused_guard.as_mut().ok_or_else(|| {
            Error::InvalidInput("fused g-xTB combine graph is not prepared".to_string())
        })?;
        if !fused.matches(potential, fock)
            || shell_charge.len() != potential.shell_count
            || atomic_charge.len() != potential.atom_count
            || potential.has_spin != magnetization.is_some()
            || magnetization
                .map(|values| values.len() != potential.shell_count)
                .unwrap_or(false)
            || (kfock_input.is_some()
                && (fock.nspin != 1
                    || fused.compact.is_none()
                    || fused.generation_kfock.is_none()
                    || fused.generation_kfock_coefficients.is_none()))
        {
            return Err(Error::InvalidInput(
                "fused g-xTB dynamic extents changed after preparation".to_string(),
            ));
        }

        pack_aes_atoms_into(aes_atoms, &mut fused.host_aes_atoms);
        pack_cpu_residual_into(
            cpu_shell_potential,
            cpu_atom_dipole_potential,
            cpu_atom_quadrupole_potential,
            &mut fused.host_cpu_shell,
            &mut fused.host_cpu_atom,
        );

        if fused.compact.is_some() {
            for (shell, (&charge, packed)) in shell_charge
                .iter()
                .zip(fused.host_shell_state.iter_mut())
                .enumerate()
            {
                *packed = [
                    charge,
                    magnetization.map(|values| values[shell]).unwrap_or(0.0),
                    0.0,
                    0.0,
                ];
            }
            let compact = fused
                .compact
                .as_ref()
                .expect("compact fused graph was checked above");
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("g-xTB compact fused potential-Fock graph"),
                });
            {
                let mut belt = self
                    .upload_belt
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                self.encode_upload(
                    &mut belt,
                    &mut encoder,
                    &compact.shell_state,
                    0,
                    bytemuck::cast_slice(&fused.host_shell_state),
                )?;
                self.encode_upload(
                    &mut belt,
                    &mut encoder,
                    &potential.atomic_charge,
                    0,
                    bytemuck::cast_slice(atomic_charge),
                )?;
                self.encode_upload(
                    &mut belt,
                    &mut encoder,
                    &potential.aes_atoms,
                    0,
                    bytemuck::cast_slice(&fused.host_aes_atoms),
                )?;
                self.encode_upload(
                    &mut belt,
                    &mut encoder,
                    &fused.cpu_shell,
                    0,
                    bytemuck::cast_slice(&fused.host_cpu_shell),
                )?;
                self.encode_upload(
                    &mut belt,
                    &mut encoder,
                    &fused.cpu_atom,
                    0,
                    bytemuck::cast_slice(&fused.host_cpu_atom),
                )?;
                if let Some(input) = kfock_input {
                    fused
                        .generation_kfock
                        .as_ref()
                        .expect("generation KFOCK was validated above")
                        .encode_uploads(self, &mut belt, &mut encoder, input)?;
                }
                belt.finish_and_recall_on_submit(&encoder);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("g-xTB compact fused potential-Fock graph"),
                    ..Default::default()
                });
                pass.set_pipeline(&compact.atom_pipeline);
                pass.set_bind_group(0, &compact.atom_bind_group, &[]);
                pass.dispatch_workgroups(
                    div_ceil(to_u32(fused.atom_count, "compact fused atom count")?, 64),
                    1,
                    1,
                );
                self.telemetry.record_dispatch();
                pass.set_pipeline(&compact.shell_pipeline);
                pass.set_bind_group(0, &compact.shell_bind_group, &[]);
                pass.dispatch_workgroups(
                    div_ceil(to_u32(fused.shell_count, "compact fused shell count")?, 64),
                    1,
                    1,
                );
                self.telemetry.record_dispatch();
                pass.set_pipeline(&fock.pipeline);
                pass.set_bind_group(0, &fock.bind_group, &[]);
                pass.dispatch_workgroups(
                    div_ceil(to_u32(fock.n, "compact fused Fock AO dimension")?, 8),
                    div_ceil(to_u32(fock.n, "compact fused Fock AO dimension")?, 8),
                    1,
                );
                self.telemetry.record_dispatch();
                if kfock_input.is_some() {
                    fused
                        .generation_kfock_coefficients
                        .as_ref()
                        .expect("generation KFOCK coefficient graph was validated above")
                        .encode_in_pass(self, &mut pass);
                    fused
                        .generation_kfock
                        .as_ref()
                        .expect("generation KFOCK was validated above")
                        .encode_passes(self, &mut pass);
                }
            }
            let square = fock.n * fock.n;
            if kfock_input.is_some() {
                let generation = fused
                    .generation_kfock
                    .as_ref()
                    .expect("generation KFOCK was validated above");
                let sources = [
                    (&generation.combined_fock, square * size_of::<f32>()),
                    (
                        &generation.scalar_response,
                        generation.shell_count * size_of::<f32>(),
                    ),
                    (&generation.energy, 2 * size_of::<f32>()),
                ];
                let readback = self.begin_readback_many_static(
                    encoder,
                    &sources,
                    "g-xTB compact fused generation outputs",
                )?;
                let shell_count = generation.shell_count;
                drop(fused_guard);
                drop(potential_guard);
                return Ok(GxtbScfFockTicket::new_restricted_generation(
                    readback,
                    square,
                    shell_count,
                ));
            }
            drop(fused_guard);
            drop(potential_guard);

            let nspin = fock.nspin;
            let sources = [
                (&fock.alpha_output, square * size_of::<f32>()),
                (&fock.beta_output, square * size_of::<f32>()),
            ];
            let readback = self.begin_readback_many_static(
                encoder,
                &sources[..nspin],
                "g-xTB compact fused SCF Fock outputs",
            )?;
            return Ok(GxtbScfFockTicket::new(readback, square, nspin));
        }

        if kfock_input.is_some() {
            return Err(Error::InvalidInput(
                "resident generation KFOCK is unavailable outside the compact fused path"
                    .to_string(),
            ));
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("g-xTB fused potential-Fock graph"),
            });
        {
            let mut belt = self
                .upload_belt
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.encode_upload(
                &mut belt,
                &mut encoder,
                &potential.shell_charge,
                0,
                bytemuck::cast_slice(shell_charge),
            )?;
            self.encode_upload(
                &mut belt,
                &mut encoder,
                &potential.atomic_charge,
                0,
                bytemuck::cast_slice(atomic_charge),
            )?;
            if let (Some(buffer), Some(values)) = (potential.magnetization.as_ref(), magnetization)
            {
                self.encode_upload(
                    &mut belt,
                    &mut encoder,
                    buffer,
                    0,
                    bytemuck::cast_slice(values),
                )?;
            }
            self.encode_upload(
                &mut belt,
                &mut encoder,
                &potential.aes_atoms,
                0,
                bytemuck::cast_slice(&fused.host_aes_atoms),
            )?;
            self.encode_upload(
                &mut belt,
                &mut encoder,
                &fused.cpu_shell,
                0,
                bytemuck::cast_slice(&fused.host_cpu_shell),
            )?;
            self.encode_upload(
                &mut belt,
                &mut encoder,
                &fused.cpu_atom,
                0,
                bytemuck::cast_slice(&fused.host_cpu_atom),
            )?;
            belt.finish_and_recall_on_submit(&encoder);
        }
        for resident_pass in &potential.passes {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(resident_pass.label),
                ..Default::default()
            });
            pass.set_pipeline(&resident_pass.pipeline);
            pass.set_bind_group(0, &resident_pass.bind_group, &[]);
            pass.dispatch_workgroups(
                resident_pass.workgroups[0],
                resident_pass.workgroups[1],
                resident_pass.workgroups[2],
            );
            self.telemetry.record_dispatch();
        }
        for (label, pipeline, bind_group, workgroups) in [
            (
                "g-xTB fused method shell pack",
                &fused.method_pack_pipeline,
                &fused.method_pack_bind_group,
                [
                    div_ceil(to_u32(fused.shell_count, "fused shell count")?, 64),
                    1,
                    1,
                ],
            ),
            (
                "g-xTB fused shell combine",
                &fused.shell_combine_pipeline,
                &fused.shell_combine_bind_group,
                [
                    div_ceil(to_u32(fused.shell_count, "fused shell count")?, 64),
                    1,
                    1,
                ],
            ),
            (
                "g-xTB fused atom combine",
                &fused.atom_combine_pipeline,
                &fused.atom_combine_bind_group,
                [
                    div_ceil(to_u32(fused.atom_count, "fused atom count")?, 64),
                    1,
                    1,
                ],
            ),
        ] {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
            self.telemetry.record_dispatch();
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("g-xTB fused SCF Fock"),
                ..Default::default()
            });
            pass.set_pipeline(&fock.pipeline);
            pass.set_bind_group(0, &fock.bind_group, &[]);
            pass.dispatch_workgroups(
                div_ceil(to_u32(fock.n, "fused Fock AO dimension")?, 8),
                div_ceil(to_u32(fock.n, "fused Fock AO dimension")?, 8),
                1,
            );
            self.telemetry.record_dispatch();
        }
        drop(fused_guard);
        drop(potential_guard);

        let square = fock.n * fock.n;
        let nspin = fock.nspin;
        let sources = [
            (&fock.alpha_output, square * size_of::<f32>()),
            (&fock.beta_output, square * size_of::<f32>()),
        ];
        let readback =
            self.begin_readback_many(encoder, &sources[..nspin], "g-xTB fused SCF Fock outputs")?;
        Ok(GxtbScfFockTicket::new(readback, square, nspin))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gxtb_fused_potential_fock_resident_f32(
        &self,
        shell_charge: &[f32],
        atomic_charge: &[f32],
        magnetization: Option<&[f32]>,
        aes_atoms: &[GxtbAesAtomF32],
        cpu_shell_potential: &[[f32; 2]],
        cpu_atom_dipole_potential: &[[[f32; 3]; 2]],
        cpu_atom_quadrupole_potential: &[[[f32; 6]; 2]],
    ) -> Result<GxtbScfFockOutputF32> {
        self.begin_gxtb_fused_potential_fock_resident_f32(
            shell_charge,
            atomic_charge,
            magnetization,
            aes_atoms,
            cpu_shell_potential,
            cpu_atom_dipole_potential,
            cpu_atom_quadrupole_potential,
        )?
        .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_dynamic_layout_is_aligned_and_nonoverlapping() {
        let shell_count = 47usize;
        let atom_count = 24usize;
        let alignment = 256usize;
        let layout = compact_dynamic_layout(shell_count, atom_count, alignment)
            .expect("construct compact dynamic layout");
        let ranges = [
            &layout.shell_state,
            &layout.atomic_charge,
            &layout.aes_atoms,
            &layout.cpu_shell,
            &layout.cpu_atom,
        ];
        for range in ranges {
            assert_eq!(range.start % alignment, 0, "binding start alignment");
            assert!(range.start < range.end, "nonempty dynamic binding");
        }
        assert_eq!(
            layout.shell_state.len(),
            shell_count * size_of::<[f32; 4]>()
        );
        assert_eq!(layout.atomic_charge.len(), atom_count * size_of::<f32>());
        assert_eq!(
            layout.aes_atoms.len(),
            atom_count * size_of::<PotentialAesAtomGpu>()
        );
        assert_eq!(layout.cpu_shell.len(), shell_count * size_of::<[f32; 4]>());
        assert_eq!(
            layout.cpu_atom.len(),
            atom_count * size_of::<AtomPotentialGpu>()
        );
        assert!(layout.shell_state.end <= layout.atomic_charge.start);
        assert!(layout.atomic_charge.end <= layout.aes_atoms.start);
        assert!(layout.aes_atoms.end <= layout.cpu_shell.start);
        assert!(layout.cpu_shell.end <= layout.cpu_atom.start);
        assert!(layout.cpu_atom.end <= layout.total_bytes);
        assert_eq!(layout.total_bytes % size_of::<u32>(), 0);
    }
}
