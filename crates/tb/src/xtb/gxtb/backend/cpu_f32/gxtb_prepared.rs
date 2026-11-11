use super::{
    gxtb_acp_from_qvszp_f32, gxtb_one_electron_hamiltonian_f32,
    gxtb_qvszp_effective_charge_source_f32, gxtb_qvszp_h0_atom_pairs_f32, GxtbAcpProjectorF32,
    GxtbAcpQvszpOutputF32, GxtbAcpWeightInputF32, GxtbEhtShellF32, GxtbH1FieldInputF32,
    GxtbH1FieldPairF32, GxtbH1FieldTermF32, GxtbOneElectronInputF32, GxtbQvszpAtomF32,
    GxtbQvszpH0AtomPairF32, GxtbQvszpH0AtomPairOutputF32, GxtbQvszpPrimitiveF32,
    GxtbQvszpShellInputF32,
};
use crate::basis::BasisSet;
use crate::error::{Error, Result};
use crate::periodic_pair::PeriodicPairList;
use crate::xtb::acp::AcpParameters;
use crate::xtb::gxtb::PreparedSystem;
use crate::xtb::h0::{
    gxtb_h0_anisotropy_pair_scale, gxtb_h0_anisotropy_reference_distance, CoreHamiltonian,
    GXTB_H0_ANISOTROPY_CUTOFF, GXTB_H0_ANISOTROPY_STEEPNESS,
};
use crate::xtb::qvszp::{
    gxtb_h0_qvszp_effective_charge_parameters, gxtb_qvszp_basis_table,
    gxtb_qvszp_effective_charge_parameters, QvszpEffectiveChargeParameters, QvszpShellDescriptor,
};
use mctc::io::{PeriodicBoundary, Structure};

const DESCRIPTOR_RELATIVE_GATE_F32: f32 = 2.0e-4;

/// Finite production-state lowering for the resident native-f32 one-electron route.
///
/// Element tables, descriptor channels, image selection, and global AO placement
/// remain host-owned. All calculation-heavy q-vSZP roots, overlap recurrences,
/// diatomic scaling, EHT shell factors, and ACP contractions are represented by
/// the resident kernels consumed by this plan.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "webgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub(crate) struct GxtbH0OnsiteF32 {
    pub coefficients: [f32; 6],
    pub ao_range: [u32; 2],
}

#[derive(Debug, Clone)]
pub(crate) struct GxtbPreparedOneElectronPlanF32 {
    pub nao: usize,
    pub h0_atoms: Vec<GxtbQvszpAtomF32>,
    pub h0_shells: Vec<GxtbQvszpShellInputF32>,
    pub eht_shells: Vec<GxtbEhtShellF32>,
    pub h0_pairs: Vec<GxtbQvszpH0AtomPairF32>,
    pub h0_pair_ao_offsets: Vec<[usize; 2]>,
    pub h0_onsite: Vec<GxtbH0OnsiteF32>,
    pub acp_atoms: Vec<GxtbQvszpAtomF32>,
    pub positions: Vec<[f32; 3]>,
    pub acp_shells: Vec<GxtbQvszpShellInputF32>,
    pub acp_shell_ao_offsets: Vec<usize>,
    pub acp_shell_ao_counts: Vec<usize>,
    pub ao_atoms: Vec<u32>,
    pub h1_field: GxtbH1FieldInputF32,
    pub h1_field_pair_indices: Vec<u32>,
    pub h1_field_pairs: Vec<GxtbH1FieldPairF32>,
    pub h1_field_pair_displacements: Vec<[f32; 4]>,
    pub component_planes_available: bool,
    pub projectors: Vec<GxtbAcpProjectorF32>,
    pub acp_intcut: f32,
    pub h_h1_anisotropy: Vec<f32>,
}

/// Full finite one-electron result produced from a maintained `PreparedSystem`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbPreparedOneElectronOutputF32 {
    pub nao: u32,
    pub h_eht: Vec<f32>,
    pub h_h1_anisotropy: Vec<f32>,
    pub h_acp: Vec<f32>,
    pub hamiltonian: Vec<f32>,
}

/// Final-only output of the fully resident finite WebGPU one-electron route.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbPreparedOneElectronHamiltonianF32 {
    pub nao: u32,
    pub hamiltonian: Vec<f32>,
}

impl GxtbPreparedOneElectronPlanF32 {
    pub(crate) fn assemble_h_eht(
        &self,
        blocks: &[GxtbQvszpH0AtomPairOutputF32],
    ) -> Result<Vec<f32>> {
        if blocks.len() != self.h0_pairs.len()
            || self.h0_pair_ao_offsets.len() != self.h0_pairs.len()
        {
            return Err(Error::InvalidInput(format!(
                "prepared native-f32 H0 needs {} atom-pair blocks and offsets, got {} and {}",
                self.h0_pairs.len(),
                blocks.len(),
                self.h0_pair_ao_offsets.len()
            )));
        }
        let matrix_len = self.nao.checked_mul(self.nao).ok_or_else(|| {
            Error::InvalidInput("prepared native-f32 H0 matrix extent overflows usize".to_string())
        })?;
        let mut h_eht = vec![0.0_f32; matrix_len];
        let mut next_ao = 0_usize;
        for shell in &self.h0_onsite {
            let start = shell.ao_range[0] as usize;
            let end = start
                .checked_add(shell.ao_range[1] as usize)
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "prepared native-f32 H0 onsite AO range overflows usize".into(),
                    )
                })?;
            if start != next_ao || end <= start || end > self.nao {
                return Err(Error::InvalidInput(
                    "prepared native-f32 H0 onsite AO coverage is inconsistent".into(),
                ));
            }
            let c = shell.coefficients;
            let level = f64::from(c[0]) + f64::from(c[1]);
            let coefficient = f64::from(c[2]) + f64::from(c[3]);
            let coordination = f64::from(c[4]) + f64::from(c[5]);
            let value = (level - coefficient * coordination) as f32;
            for ao in start..end {
                h_eht[ao * self.nao + ao] = value;
            }
            next_ao = end;
        }
        if next_ao != self.nao {
            return Err(Error::InvalidInput(
                "prepared native-f32 H0 onsite shells do not cover the AO space".into(),
            ));
        }
        for (block_index, ((request, block), offsets)) in self
            .h0_pairs
            .iter()
            .zip(blocks)
            .zip(&self.h0_pair_ao_offsets)
            .enumerate()
        {
            if block.row_atom != request.row_atom || block.col_atom != request.col_atom {
                return Err(Error::InvalidInput(format!(
                    "prepared native-f32 H0 block {block_index} atom identity changed from ({},{}) to ({},{})",
                    request.row_atom, request.col_atom, block.row_atom, block.col_atom
                )));
            }
            let row_dimension = (block.row_shell_count as usize)
                .checked_mul(block.row_shell_count as usize)
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "prepared native-f32 H0 row dimension overflows usize".to_string(),
                    )
                })?;
            let col_dimension = (block.col_shell_count as usize)
                .checked_mul(block.col_shell_count as usize)
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "prepared native-f32 H0 column dimension overflows usize".to_string(),
                    )
                })?;
            let expected = row_dimension.checked_mul(col_dimension).ok_or_else(|| {
                Error::InvalidInput(
                    "prepared native-f32 H0 atom-block extent overflows usize".to_string(),
                )
            })?;
            if block.hamiltonian.len() != expected
                || offsets[0] + row_dimension > self.nao
                || offsets[1] + col_dimension > self.nao
            {
                return Err(Error::InvalidInput(format!(
                    "prepared native-f32 H0 block {block_index} has incompatible extent or AO placement"
                )));
            }

            for row in 0..row_dimension {
                let global_row = offsets[0] + row;
                for col in 0..col_dimension {
                    let global_col = offsets[1] + col;
                    let value = block.hamiltonian[row * col_dimension + col];
                    h_eht[global_row * self.nao + global_col] += value;
                    h_eht[global_col * self.nao + global_row] += value;
                }
            }
        }
        if !h_eht.iter().all(|value| value.is_finite()) {
            return Err(Error::Numerical(
                "prepared native-f32 H0 assembly produced a non-finite value".to_string(),
            ));
        }
        Ok(h_eht)
    }

    pub(crate) fn one_electron_input(
        &self,
        h_eht: Vec<f32>,
        h_acp: Vec<f32>,
    ) -> Result<GxtbOneElectronInputF32> {
        if !self.component_planes_available {
            return Err(Error::InvalidInput(
                "prepared native-f32 component replay requires retained one-electron component planes"
                    .to_string(),
            ));
        }
        let matrix_len = self.nao.checked_mul(self.nao).ok_or_else(|| {
            Error::InvalidInput(
                "prepared native-f32 one-electron extent overflows usize".to_string(),
            )
        })?;
        if h_eht.len() != matrix_len
            || h_acp.len() != matrix_len
            || self.h_h1_anisotropy.len() != matrix_len
        {
            return Err(Error::InvalidInput(format!(
                "prepared native-f32 one-electron planes need {matrix_len} values, got {}, {}, and {}",
                h_eht.len(),
                self.h_h1_anisotropy.len(),
                h_acp.len()
            )));
        }
        Ok(GxtbOneElectronInputF32 {
            nao: u32::try_from(self.nao).map_err(|_| {
                Error::InvalidInput("prepared native-f32 AO count exceeds u32".to_string())
            })?,
            h_eht,
            h_h1_anisotropy: self.h_h1_anisotropy.clone(),
            h_acp,
        })
    }
}

#[inline]
fn descriptor_parameters_f32(parameters: QvszpEffectiveChargeParameters) -> [f32; 4] {
    [
        parameters.k0 as f32,
        parameters.k1 as f32,
        parameters.k2 as f32,
        parameters.k3 as f32,
    ]
}

fn shell_input_f32(
    atom: usize,
    descriptor: &QvszpShellDescriptor,
) -> Result<GxtbQvszpShellInputF32> {
    Ok(GxtbQvszpShellInputF32 {
        angular: u32::try_from(descriptor.angular).map_err(|_| {
            Error::InvalidInput(format!(
                "prepared native-f32 q-vSZP angular momentum {} exceeds u32",
                descriptor.angular
            ))
        })?,
        atom: u32::try_from(atom).map_err(|_| {
            Error::InvalidInput("prepared native-f32 atom index exceeds u32".to_string())
        })?,
        primitives: descriptor
            .primitives
            .iter()
            .map(|primitive| GxtbQvszpPrimitiveF32 {
                exponent: primitive.exponent as f32,
                base_coefficient: primitive.base_coefficient as f32,
                charge_coefficient: primitive.charge_coefficient as f32,
            })
            .collect(),
    })
}

fn ao_atom_map(basis: &BasisSet, natoms: usize) -> Result<Vec<u32>> {
    let mut owners = vec![u32::MAX; basis.nao()];
    for atom in 0..natoms {
        let owner = u32::try_from(atom).map_err(|_| {
            Error::InvalidInput("prepared native-f32 AO atom owner exceeds u32".to_string())
        })?;
        let shell_start = *basis.ish_at.get(atom).ok_or_else(|| {
            Error::InvalidInput(format!(
                "prepared native-f32 basis is missing shell start for atom {atom}"
            ))
        })?;
        let shell_count = *basis.nsh_at.get(atom).ok_or_else(|| {
            Error::InvalidInput(format!(
                "prepared native-f32 basis is missing shell count for atom {atom}"
            ))
        })?;
        for shell in shell_start..shell_start + shell_count {
            let ao_start = basis.iao_sh[shell];
            let ao_count = basis.nao_sh[shell];
            for ao in ao_start..ao_start + ao_count {
                let target = owners.get_mut(ao).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "prepared native-f32 basis AO {ao} exceeds {} AOs",
                        basis.nao()
                    ))
                })?;
                if *target != u32::MAX {
                    return Err(Error::InvalidInput(format!(
                        "prepared native-f32 basis AO {ao} has multiple atom owners"
                    )));
                }
                *target = owner;
            }
        }
    }
    if let Some((ao, _)) = owners
        .iter()
        .enumerate()
        .find(|(_, owner)| **owner == u32::MAX)
    {
        return Err(Error::InvalidInput(format!(
            "prepared native-f32 basis AO {ao} has no atom owner"
        )));
    }
    Ok(owners)
}

fn finite_h1_field_input(
    structure: &Structure,
) -> Result<(
    GxtbH1FieldInputF32,
    Vec<u32>,
    Vec<GxtbH1FieldPairF32>,
    Vec<[f32; 4]>,
)> {
    let mut per_atom = vec![Vec::new(); structure.natoms];
    let mut per_atom_pair_indices = vec![Vec::new(); structure.natoms];
    let mut pairs = Vec::new();
    let mut pair_displacements = Vec::new();
    let cutoff2 = GXTB_H0_ANISOTROPY_CUTOFF * GXTB_H0_ANISOTROPY_CUTOFF;
    let pair_list = PeriodicPairList::new(structure, GXTB_H0_ANISOTROPY_CUTOFF)?;
    let mut canonical_pairs = Vec::new();
    for pair in pair_list.pairs() {
        if pair.is_central_self() || pair.iat <= pair.jat {
            continue;
        }
        canonical_pairs.push((pair.iat, pair.jat));
    }
    canonical_pairs.sort_unstable();
    canonical_pairs.dedup();
    for (iat, jat) in canonical_pairs {
        let displacement = [
            structure.positions[iat].x - structure.positions[jat].x,
            structure.positions[iat].y - structure.positions[jat].y,
            structure.positions[iat].z - structure.positions[jat].z,
        ];
        let r2 = displacement.iter().map(|value| value * value).sum::<f64>();
        if r2 <= f64::EPSILON || r2 > cutoff2 {
            continue;
        }
        let atomic_number_i = structure.elements[iat].atomic_number() as usize;
        let atomic_number_j = structure.elements[jat].atomic_number() as usize;
        let pair_scale =
            gxtb_h0_anisotropy_pair_scale(atomic_number_i, atomic_number_j)? as f32;
        let reference_distance =
            gxtb_h0_anisotropy_reference_distance(atomic_number_i, atomic_number_j)? as f32;
        let displacement = [
            displacement[0] as f32,
            displacement[1] as f32,
            displacement[2] as f32,
        ];
        let pair_index = u32::try_from(pair_displacements.len()).map_err(|_| {
            Error::InvalidInput("prepared native-f32 H1 pair count exceeds u32".to_string())
        })?;
        pairs.push(GxtbH1FieldPairF32 {
            atoms: [iat as u32, jat as u32],
            scale_reference: [pair_scale, reference_distance],
        });
        pair_displacements.push([displacement[0], displacement[1], displacement[2], 0.0]);
        per_atom[iat].push(GxtbH1FieldTermF32 {
            displacement,
            pair_scale,
            reference_distance,
            sign: -1.0,
        });
        per_atom_pair_indices[iat].push(pair_index);
        per_atom[jat].push(GxtbH1FieldTermF32 {
            displacement,
            pair_scale,
            reference_distance,
            sign: 1.0,
        });
        per_atom_pair_indices[jat].push(pair_index);
    }

    let mut offsets = Vec::with_capacity(structure.natoms + 1);
    let mut terms = Vec::new();
    let mut pair_indices = Vec::new();
    offsets.push(0);
    for (atom_terms, atom_pair_indices) in per_atom.into_iter().zip(per_atom_pair_indices) {
        debug_assert_eq!(atom_terms.len(), atom_pair_indices.len());
        terms.extend(atom_terms);
        pair_indices.extend(atom_pair_indices);
        offsets.push(u32::try_from(terms.len()).map_err(|_| {
            Error::InvalidInput("prepared native-f32 H1 field term count exceeds u32".to_string())
        })?);
    }
    Ok((
        GxtbH1FieldInputF32 {
            atom_count: u32::try_from(structure.natoms).map_err(|_| {
                Error::InvalidInput("prepared native-f32 H1 atom count exceeds u32".to_string())
            })?,
            offsets,
            terms,
            steepness: GXTB_H0_ANISOTROPY_STEEPNESS as f32,
        },
        pair_indices,
        pairs,
        pair_displacements,
    ))
}

fn atom_ao_start(basis: &BasisSet, atom: usize) -> Result<usize> {
    let shell = *basis.ish_at.get(atom).ok_or_else(|| {
        Error::InvalidInput(format!(
            "prepared native-f32 basis is missing shell start for atom {atom}"
        ))
    })?;
    basis.iao_sh.get(shell).copied().ok_or_else(|| {
        Error::InvalidInput(format!(
            "prepared native-f32 basis is missing AO start for atom {atom}"
        ))
    })
}

fn validate_descriptor_source(
    label: &str,
    atom: usize,
    input: GxtbQvszpAtomF32,
    expected: f64,
) -> Result<()> {
    let actual = gxtb_qvszp_effective_charge_source_f32(input);
    let expected = expected as f32;
    let tolerance = DESCRIPTOR_RELATIVE_GATE_F32 * expected.abs().max(1.0);
    if !actual.is_finite() || (actual - expected).abs() > tolerance {
        return Err(Error::Numerical(format!(
            "prepared native-f32 {label} descriptor atom {atom} differs from the maintained state: actual={actual:.9e}, expected={expected:.9e}, tolerance={tolerance:.3e}"
        )));
    }
    Ok(())
}

/// Lower a maintained finite g-xTB pre-SCF graph into resident native-f32 inputs.
pub(crate) fn gxtb_prepared_one_electron_plan_f32(
    structure: &Structure,
    state: &crate::xtb::gxtb::environment::AtomicEnvironment,
    h0_basis: &BasisSet,
    acp_basis: &BasisSet,
    h1_reference: Option<&ndarray::Array2<mctc::env::Real>>,
) -> Result<GxtbPreparedOneElectronPlanF32> {
    if structure.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "prepared native-f32 one-electron lowering currently supports finite structures"
                .to_string(),
        ));
    }
    if structure.natoms == 0
        || structure.natoms != structure.elements.len()
        || structure.natoms != structure.positions.len()
        || state.atomic_numbers().len() != structure.natoms
    {
        return Err(Error::InvalidInput(
            "prepared native-f32 one-electron lowering received inconsistent atom arrays"
                .to_string(),
        ));
    }
    for (atom, element) in structure.elements.iter().enumerate() {
        let actual = usize::from(element.atomic_number());
        if state.atomic_numbers()[atom] != actual {
            return Err(Error::InvalidInput(format!(
                "prepared native-f32 atom {atom} has state Z={} and structure Z={actual}",
                state.atomic_numbers()[atom]
            )));
        }
    }

    let nao = h0_basis.nao();
    if nao == 0
        || acp_basis.nao() != nao
        || h1_reference.is_some_and(|matrix| matrix.dim() != (nao, nao))
    {
        return Err(Error::InvalidInput(format!(
            "prepared native-f32 one-electron dimensions are inconsistent: H0 basis={nao}, SCF basis={}, H1 reference={:?}",
            acp_basis.nao(), h1_reference.map(|matrix| matrix.dim())
        )));
    }
    let component_planes_available = h1_reference.is_some();
    let qvszp_cn = state.coordination_numbers().qvszp();
    let internal_cn = state.coordination_numbers().internal();
    let qvszp_charges = state.qvszp_charges();
    let eeqbc_charges = state.eeqbc_charges();
    let base_parameters = gxtb_qvszp_effective_charge_parameters();
    let basis_table = gxtb_qvszp_basis_table();
    let h0 = CoreHamiltonian::new_gxtb(structure, h0_basis)?;

    let mut h0_atoms = Vec::with_capacity(structure.natoms);
    let mut h0_shells = Vec::with_capacity(h0_basis.nsh);
    let mut eht_shells = Vec::with_capacity(h0_basis.nsh);
    let mut h0_onsite = Vec::with_capacity(h0_basis.nsh);

    for atom in 0..structure.natoms {
        let atomic_number = state.atomic_numbers()[atom];
        let base = *base_parameters.get(atomic_number - 1).ok_or_else(|| {
            Error::InvalidInput(format!(
                "prepared native-f32 q-vSZP parameters do not cover Z={atomic_number}"
            ))
        })?;
        let parameters = gxtb_h0_qvszp_effective_charge_parameters(atomic_number, base)?;
        let atom_input = GxtbQvszpAtomF32 {
            charge: qvszp_charges[atom] as f32,
            coordination_number: qvszp_cn[atom] as f32,
            eeqbc_charge: eeqbc_charges[atom] as f32,
            parameters: descriptor_parameters_f32(parameters),
        };
        validate_descriptor_source(
            "H0 q-vSZP",
            atom,
            atom_input,
            state.h0_qvszp_effective_charges()[atom],
        )?;
        h0_atoms.push(atom_input);

        let descriptors = basis_table.gxtb_h0_element_shell_descriptors(atomic_number)?;
        let expected_shells = h0_basis.nsh_at[atom];
        if descriptors.len() != expected_shells {
            return Err(Error::InvalidInput(format!(
                "prepared native-f32 H0 atom {atom} needs {expected_shells} descriptors, got {}",
                descriptors.len()
            )));
        }
        let type_index = h0_basis.atom_types[atom];
        let shell_start = h0_basis.ish_at[atom];
        for (local_shell, descriptor) in descriptors.iter().enumerate() {
            h0_shells.push(shell_input_f32(atom, descriptor)?);
            let global_shell = shell_start + local_shell;
            let base_level = h0.selfenergy[[local_shell, type_index]];
            let cn_coefficient = h0.kcn[[local_shell, type_index]];
            let mut coefficients = [0.0_f32; 6];
            for (index, value) in [base_level, cn_coefficient, internal_cn[atom]]
                .into_iter()
                .enumerate()
            {
                let high = value as f32;
                coefficients[index * 2] = high;
                coefficients[index * 2 + 1] = (value - f64::from(high)) as f32;
            }
            h0_onsite.push(GxtbH0OnsiteF32 {
                coefficients,
                ao_range: [
                    u32::try_from(h0_basis.iao_sh[global_shell]).map_err(|_| {
                        Error::InvalidInput("prepared native-f32 H0 AO offset exceeds u32".into())
                    })?,
                    u32::try_from(h0_basis.nao_sh[global_shell]).map_err(|_| {
                        Error::InvalidInput(
                            "prepared native-f32 H0 shell AO count exceeds u32".into(),
                        )
                    })?,
                ],
            });
            eht_shells.push(GxtbEhtShellF32 {
                base_level: base_level as f32,
                cn_coefficient: cn_coefficient as f32,
                coordination_number: internal_cn[atom] as f32,
                radius: h0.rad[type_index] as f32,
                shell_polynomial: [
                    h0.shpoly[[local_shell, type_index]] as f32,
                    h0.shpoly2[[local_shell, type_index]] as f32,
                    h0.shpoly4[[local_shell, type_index]] as f32,
                ],
            });
        }
    }

    let pair_list = PeriodicPairList::new(structure, h0_basis.realspace_cutoff(None))?;
    let mut h0_pairs = Vec::new();
    let mut h0_pair_ao_offsets = Vec::new();
    for pair in pair_list.pairs() {
        if pair.is_central_self() {
            continue;
        }
        if pair.is_same_atom() {
            return Err(Error::InvalidInput(
                "finite prepared native-f32 H0 encountered a translated self pair".to_string(),
            ));
        }
        let iat = pair.iat;
        let jat = pair.jat;
        let type_i = h0_basis.atom_types[iat];
        let type_j = h0_basis.atom_types[jat];
        let row_shell_count = h0_basis.nsh_at[jat];
        let col_shell_count = h0_basis.nsh_at[iat];
        let mut hscale = Vec::with_capacity(row_shell_count * col_shell_count);
        for local_row in 0..row_shell_count {
            for local_col in 0..col_shell_count {
                hscale.push(h0.hscale[[local_row, local_col, type_j, type_i]] as f32);
            }
        }
        let displacement = pair.displacement(structure);
        h0_pairs.push(GxtbQvszpH0AtomPairF32 {
            row_atom: u32::try_from(jat).map_err(|_| {
                Error::InvalidInput("prepared native-f32 H0 row atom exceeds u32".to_string())
            })?,
            col_atom: u32::try_from(iat).map_err(|_| {
                Error::InvalidInput("prepared native-f32 H0 column atom exceeds u32".to_string())
            })?,
            displacement: [
                displacement[0] as f32,
                displacement[1] as f32,
                displacement[2] as f32,
            ],
            diatomic_scales: [
                h0.ksig[[type_j, type_i]] as f32,
                h0.kpi[[type_j, type_i]] as f32,
                h0.kdel[[type_j, type_i]] as f32,
            ],
            hscale,
            intcut: h0_basis.intcut as f32,
        });
        h0_pair_ao_offsets.push([atom_ao_start(h0_basis, jat)?, atom_ao_start(h0_basis, iat)?]);
    }

    let (acp_atoms, acp_shells, projectors) = gxtb_acp_prepared_inputs_f32(structure,state,acp_basis)?;

    let positions = structure
        .positions
        .iter()
        .map(|position| [position.x as f32, position.y as f32, position.z as f32])
        .collect::<Vec<_>>();
    let h_h1_anisotropy = h1_reference.map_or_else(
        Vec::new,
        |matrix| matrix.iter().map(|value| *value as f32).collect(),
    );
    let acp_shell_ao_offsets = acp_basis.iao_sh.clone();
    let acp_shell_ao_counts = acp_basis.nao_sh.clone();
    if acp_shell_ao_offsets.len() != acp_shells.len()
        || acp_shell_ao_counts.len() != acp_shells.len()
    {
        return Err(Error::InvalidInput(format!(
            "prepared native-f32 normal basis has {} q-vSZP shells, {} AO offsets, and {} AO counts",
            acp_shells.len(),
            acp_shell_ao_offsets.len(),
            acp_shell_ao_counts.len()
        )));
    }
    let ao_atoms = ao_atom_map(acp_basis, structure.natoms)?;
    let (h1_field, h1_field_pair_indices, h1_field_pairs, h1_field_pair_displacements) =
        finite_h1_field_input(structure)?;

    Ok(GxtbPreparedOneElectronPlanF32 {
        nao,
        h0_atoms,
        h0_shells,
        eht_shells,
        h0_pairs,
        h0_pair_ao_offsets,
        h0_onsite,
        acp_atoms,
        positions,
        acp_shells,
        acp_shell_ao_offsets,
        acp_shell_ao_counts,
        ao_atoms,
        h1_field,
        h1_field_pair_indices,
        h1_field_pairs,
        h1_field_pair_displacements,
        projectors,
        acp_intcut: acp_basis.intcut as f32,
        h_h1_anisotropy,
        component_planes_available,
    })
}

pub(crate) fn gxtb_acp_prepared_inputs_f32(
    structure:&Structure,state:&crate::xtb::gxtb::environment::AtomicEnvironment,acp_basis:&BasisSet,
)->Result<(Vec<GxtbQvszpAtomF32>,Vec<GxtbQvszpShellInputF32>,Vec<GxtbAcpProjectorF32>)> {
    let qvszp_cn=state.coordination_numbers().qvszp();
    let internal_cn=state.coordination_numbers().internal();
    let qvszp_charges=state.qvszp_charges();
    let eeqbc_charges=state.eeqbc_charges();
    let base_parameters=gxtb_qvszp_effective_charge_parameters();
    let basis_table=gxtb_qvszp_basis_table();
    let mut acp_atoms = Vec::with_capacity(structure.natoms);
    let mut acp_shells = Vec::with_capacity(acp_basis.nsh);
    for atom in 0..structure.natoms {
        let atomic_number = state.atomic_numbers()[atom];
        let parameters = *base_parameters.get(atomic_number - 1).ok_or_else(|| {
            Error::InvalidInput(format!(
                "prepared native-f32 normal q-vSZP parameters do not cover Z={atomic_number}"
            ))
        })?;
        let atom_input = GxtbQvszpAtomF32 {
            charge: qvszp_charges[atom] as f32,
            coordination_number: qvszp_cn[atom] as f32,
            eeqbc_charge: eeqbc_charges[atom] as f32,
            parameters: descriptor_parameters_f32(parameters),
        };
        validate_descriptor_source(
            "normal q-vSZP",
            atom,
            atom_input,
            state.qvszp_effective_charges()[atom],
        )?;
        acp_atoms.push(atom_input);
        let descriptors = basis_table.gxtb_element_shell_descriptors(atomic_number)?;
        let expected_shells = acp_basis.nsh_at[atom];
        if descriptors.len() != expected_shells {
            return Err(Error::InvalidInput(format!(
                "prepared native-f32 ACP atom {atom} needs {expected_shells} descriptors, got {}",
                descriptors.len()
            )));
        }
        for descriptor in &descriptors {
            acp_shells.push(shell_input_f32(atom, descriptor)?);
        }
    }

    let acp_parameters = AcpParameters::from_gxtb_tables();
    let mut projectors = Vec::new();
    for atom in 0..structure.natoms {
        let atomic_number = state.atomic_numbers()[atom];
        let element = acp_parameters
            .elements
            .iter()
            .find(|element| element.atomic_number == atomic_number)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "prepared native-f32 ACP table does not cover Z={atomic_number}"
                ))
            })?;
        for channel in &element.channels {
            projectors.push(GxtbAcpProjectorF32 {
                atom: u32::try_from(atom).map_err(|_| {
                    Error::InvalidInput("prepared native-f32 ACP atom exceeds u32".to_string())
                })?,
                angular: u32::try_from(channel.angular).map_err(|_| {
                    Error::InvalidInput(
                        "prepared native-f32 ACP angular momentum exceeds u32".to_string(),
                    )
                })?,
                exponent: channel.exponent as f32,
                weight: GxtbAcpWeightInputF32 {
                    base_coefficient: channel.coefficient as f32,
                    coordination_number: internal_cn[atom] as f32,
                    average_coordination_number: element.average_coordination_number as f32,
                    coefficient_cn_scale: acp_parameters.global.coefficient_cn_scale as f32,
                },
            });
        }
    }

    Ok((acp_atoms,acp_shells,projectors))
}

pub(crate) fn finish_prepared_one_electron_f32(
    plan: &GxtbPreparedOneElectronPlanF32,
    h0_blocks: &[GxtbQvszpH0AtomPairOutputF32],
    h_acp: Vec<f32>,
) -> Result<GxtbPreparedOneElectronOutputF32> {
    let h_eht = plan.assemble_h_eht(h0_blocks)?;
    let input = plan.one_electron_input(h_eht, h_acp)?;
    let hamiltonian = gxtb_one_electron_hamiltonian_f32(&input)?;
    Ok(GxtbPreparedOneElectronOutputF32 {
        nao: input.nao,
        h_eht: input.h_eht,
        h_h1_anisotropy: input.h_h1_anisotropy,
        h_acp: input.h_acp,
        hamiltonian,
    })
}

/// Execute the complete finite maintained-state H0/ACP route with native-f32 oracles.
pub(crate) fn gxtb_prepared_one_electron_f32(
    structure: &Structure,
    prepared: &PreparedSystem,
) -> Result<GxtbPreparedOneElectronOutputF32> {
    let plan = gxtb_prepared_one_electron_plan_f32(
        structure,
        &prepared.state,
        &prepared.h0_basis,
        &prepared.acp_basis,
        (!prepared.one_electron.h_h1_anisotropy.is_empty())
            .then_some(&prepared.one_electron.h_h1_anisotropy),
    )?;
    let h0_blocks = gxtb_qvszp_h0_atom_pairs_f32(
        &plan.h0_atoms,
        &plan.h0_shells,
        &plan.eht_shells,
        &plan.h0_pairs,
    )?;
    let acp = gxtb_acp_from_qvszp_f32(
        &plan.acp_atoms,
        &plan.positions,
        &plan.acp_shells,
        &plan.projectors,
        plan.acp_intcut,
    )?;
    if acp.nao as usize != plan.nao {
        return Err(Error::InvalidInput(format!(
            "prepared native-f32 ACP returned {} AOs for an H0 plan with {} AOs",
            acp.nao, plan.nao
        )));
    }
    finish_prepared_one_electron_f32(&plan, &h0_blocks, acp.hamiltonian)
}
