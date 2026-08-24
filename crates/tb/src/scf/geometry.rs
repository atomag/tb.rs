use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::coulomb::{Multipole, ThirdOrderInteraction};
use crate::electronic::integrals::{
    HamiltonianIntegrals, MullikenProjectionCache, SparseIntegralKernelCache,
};
use crate::error::{Error, Result};
use crate::integral::multipole::{
    compute_multipole_fused, compute_multipole_fused_with_local_centered_vector_field_and_workers,
};
use crate::scf::runtime::{
    PreparedGfn2ScfRuntime, ScfGeometryCache, ScfH0Storage, ScfIntegralStorage,
};
use crate::wavefunction::Wavefunction;
use crate::xtb::gfn2_coulomb_data::{GFN2_HUBBARD_DERIVS, GFN2_SHELL_HUBBARD_DERIVS};
use crate::xtb::h0::{CoreHamiltonian, H0PreparedMetadata};
use mctc::env::Real;
use mctc::io::Structure;
use nalgebra::Vector3;
use ndarray::{Array2, ArrayView2};
use std::sync::Arc;

/// Local adapter to expose `BasisSet` through the integral traits.
struct IntegralBasisAdapter<'a> {
    basis: &'a BasisSet,
    ntypes: usize,
}

impl<'a> IntegralBasisAdapter<'a> {
    fn validate_for_structure(basis: &BasisSet, structure: &Structure) -> Result<()> {
        if basis.nsh_id.is_empty() {
            return Err(Error::Basis(
                "basis.nsh_id is empty; cannot map shell types to species".to_string(),
            ));
        }

        for iat in 0..structure.natoms {
            let nsh_at = *basis.nsh_at.get(iat).ok_or_else(|| {
                Error::Basis(format!(
                    "missing nsh_at mapping for atom {} (natoms={})",
                    iat, structure.natoms
                ))
            })?;
            let ish_at = *basis.ish_at.get(iat).ok_or_else(|| {
                Error::Basis(format!(
                    "missing ish_at mapping for atom {} (natoms={})",
                    iat, structure.natoms
                ))
            })?;

            for local_ish in 0..nsh_at {
                let ish = ish_at + local_ish;
                let ityp = *basis.sh2type.get(ish).ok_or_else(|| {
                    Error::Basis(format!("missing sh2type mapping for global shell {}", ish))
                })?;
                if ityp >= basis.nsh_id.len() {
                    return Err(Error::Basis(format!(
                        "invalid shell type index {} for shell {} (nsh_id len {})",
                        ityp,
                        ish,
                        basis.nsh_id.len()
                    )));
                }

                let nsh_for_type = basis.nsh_id[ityp];
                if local_ish >= nsh_for_type {
                    return Err(Error::Basis(format!(
                        "local shell {} out of range for type {} (nsh_id={})",
                        local_ish, ityp, nsh_for_type
                    )));
                }

                let idx = local_ish
                    .checked_mul(basis.nsh_id.len())
                    .and_then(|v| v.checked_add(ityp))
                    .ok_or_else(|| {
                        Error::Basis(format!(
                            "cgto index overflow for local shell {} type {}",
                            local_ish, ityp
                        ))
                    })?;
                let shells = basis.cgtos.get(idx).ok_or_else(|| {
                    Error::Basis(format!(
                        "missing cgtos entry for local shell {} type {} (flat index {})",
                        local_ish, ityp, idx
                    ))
                })?;
                if shells.is_empty() {
                    return Err(Error::Basis(format!(
                        "missing CGTO mapping for local shell {} type {}",
                        local_ish, ityp
                    )));
                }
            }
        }

        Ok(())
    }
}

macro_rules! impl_integral_basis {
    ($trait:path) => {
        impl<'a> $trait for IntegralBasisAdapter<'a> {
            fn nao(&self) -> usize {
                self.basis.nao()
            }

            fn nsh_id(&self, izp: usize) -> usize {
                *self
                    .basis
                    .nsh_id
                    .get(izp)
                    .expect("validated basis: missing nsh_id mapping")
            }

            fn nsh_at(&self, iat: usize) -> usize {
                *self
                    .basis
                    .nsh_at
                    .get(iat)
                    .expect("validated basis: missing nsh_at mapping")
            }

            fn ish_at(&self, iat: usize) -> usize {
                *self
                    .basis
                    .ish_at
                    .get(iat)
                    .expect("validated basis: missing ish_at mapping")
            }

            fn sh2type(&self, ish: usize) -> usize {
                *self
                    .basis
                    .sh2type
                    .get(ish)
                    .expect("validated basis: missing sh2type mapping")
            }

            fn iao_sh(&self, ish: usize) -> usize {
                *self
                    .basis
                    .iao_sh
                    .get(ish)
                    .expect("validated basis: missing iao_sh mapping")
            }

            fn cgto(&self, ish: usize, izp: usize) -> &Cgto {
                let idx = ish
                    .checked_mul(self.ntypes)
                    .and_then(|v| v.checked_add(izp))
                    .expect("validated basis: cgto index overflow");
                self.basis
                    .cgtos
                    .get(idx)
                    .and_then(|shells| shells.first())
                    .expect("validated basis: missing CGTO mapping")
            }

            fn intcut(&self) -> mctc::env::Real {
                self.basis.intcut
            }

            fn cutoff(&self) -> mctc::env::Real {
                self.basis.realspace_cutoff(None)
            }
        }
    };
}

impl_integral_basis!(crate::integral::overlap::Basis);
impl_integral_basis!(crate::integral::kinetic::Basis);
impl_integral_basis!(crate::integral::dipole::Basis);

pub(crate) fn compute_wavefunction_dipole(
    wfn: &Wavefunction,
    integrals: &HamiltonianIntegrals,
) -> Vector3<f64> {
    let mut total = [0.0; 3];
    for density in &wfn.density {
        for block in &integrals.multipole_blocks {
            for row_offset in 0..block.span.nrows {
                let row = block.span.row_start + row_offset;
                for col_offset in 0..block.span.ncols {
                    let col = block.span.col_start + col_offset;
                    let density_value = density[[row, col]];
                    for (ic, total_component) in total.iter_mut().enumerate() {
                        *total_component += density_value
                            * integrals.dipole_value(block, ic, row_offset, col_offset);
                    }
                }
            }
        }
    }
    Vector3::new(total[0], total[1], total[2])
}

pub fn build_integral_bundle_for_structure(
    basis: &BasisSet,
    structure: &Structure,
) -> Result<HamiltonianIntegrals> {
    let multipole = compute_multipole_fused(basis, structure, structure.lattice.as_ref())?;
    Ok(HamiltonianIntegrals::from_dense(
        basis,
        multipole.overlap,
        multipole.dipole,
        multipole.quadrupole,
    ))
}

pub(crate) fn build_integral_bundle_and_local_centered_vector_matrix_for_structure(
    basis: &BasisSet,
    structure: &Structure,
    field: ArrayView2<'_, Real>,
) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
    build_integral_bundle_and_local_centered_vector_matrix_for_structure_with_workers(
        basis, structure, field, 1,
    )
}

pub(crate) fn build_integral_bundle_and_local_centered_vector_matrix_for_structure_with_workers(
    basis: &BasisSet,
    structure: &Structure,
    field: ArrayView2<'_, Real>,
    workers: usize,
) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
    let (multipole, matrix) = compute_multipole_fused_with_local_centered_vector_field_and_workers(
        basis,
        structure,
        structure.lattice.as_ref(),
        field,
        workers,
    )?;
    Ok((
        HamiltonianIntegrals::from_dense(
            basis,
            multipole.overlap,
            multipole.dipole,
            multipole.quadrupole,
        ),
        matrix,
    ))
}

pub(crate) fn build_scf_geometry_cache(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    cn: Option<&[f64]>,
    shell_selfenergy: Option<&[f64]>,
    h0_metadata: Option<&mut H0PreparedMetadata>,
) -> Result<ScfGeometryCache> {
    IntegralBasisAdapter::validate_for_structure(basis, structure)?;
    let owned_shell_selfenergy;
    let shell_selfenergy = if let Some(precomputed) = shell_selfenergy {
        Some(precomputed)
    } else if let Some(cn_vals) = cn {
        owned_shell_selfenergy =
            compute_shell_selfenergy_from_cn(hamiltonian, basis, structure, cn_vals)?;
        Some(owned_shell_selfenergy.as_slice())
    } else {
        None
    };
    let (integrals, h0_matrix) = hamiltonian
        .build_integrals_and_hamiltonian_fused_with_metadata_cache(
            structure,
            basis,
            shell_selfenergy,
            h0_metadata,
        )?;
    debug_print_h0_integrals_if_requested(
        &integrals,
        &h0_matrix,
        basis.nao(),
        cn,
        shell_selfenergy,
    );
    integrals.debug_sparse_summary_if_requested("prepared");
    let sparse_kernel_cache = SparseIntegralKernelCache::from_integrals(&integrals);
    let mulliken_projection_cache =
        MullikenProjectionCache::from_basis(basis, basis.nsh(), structure.natoms);
    Ok(ScfGeometryCache {
        integrals: ScfIntegralStorage::Owned(Arc::new(integrals)),
        sparse_kernel_cache,
        mulliken_projection_cache,
        h0_matrix: ScfH0Storage::Owned(Arc::new(h0_matrix)),
    })
}

fn debug_print_h0_integrals_if_requested(
    integrals: &HamiltonianIntegrals,
    h0_matrix: &ndarray::Array2<f64>,
    nao: usize,
    cn: Option<&[f64]>,
    shell_selfenergy: Option<&[f64]>,
) {
    if diagnostic_env_var_os!("TB_DEBUG_H0INTS").is_none() {
        return;
    }

    let dipole = integrals.materialize_dipole_dense(nao);
    let quadrupole = integrals.materialize_quadrupole_dense(nao);
    let overlap_norm = integrals
        .overlap
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let dipole_norm = dipole
        .iter()
        .flat_map(|matrix| matrix.iter())
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let quadrupole_norm = quadrupole
        .iter()
        .flat_map(|matrix| matrix.iter())
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let h0_norm = h0_matrix
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();

    eprintln!(
        "DBG_H0INTS_NORMS {:24.12e} {:24.12e} {:24.12e} {:24.12e}",
        overlap_norm, dipole_norm, quadrupole_norm, h0_norm
    );

    if nao >= 1 {
        eprintln!(
            "DBG_H0INTS_11 {:24.12e} {:24.12e} {:24.12e} {:24.12e}",
            integrals.overlap[[0, 0]],
            dipole[0][[0, 0]],
            quadrupole[0][[0, 0]],
            h0_matrix[[0, 0]]
        );
    }
    if nao >= 2 {
        eprintln!(
            "DBG_H0INTS_21 {:24.12e} {:24.12e} {:24.12e} {:24.12e}",
            integrals.overlap[[1, 0]],
            dipole[0][[1, 0]],
            quadrupole[0][[1, 0]],
            h0_matrix[[1, 0]]
        );
    }
    if let Some(cn) = cn {
        eprintln!("DBG_H0_CN {}", format_debug_slice(cn));
    }
    if let Some(shell_selfenergy) = shell_selfenergy {
        eprintln!("DBG_H0_SELFENERGY {}", format_debug_slice(shell_selfenergy));
    }
    eprintln!(
        "DBG_H0_DIAG {}",
        format_debug_iter((0..nao).map(|idx| h0_matrix[[idx, idx]]))
    );
}

fn format_debug_slice(values: &[f64]) -> String {
    format_debug_iter(values.iter().copied())
}

fn format_debug_iter(values: impl IntoIterator<Item = f64>) -> String {
    let mut out = String::new();
    for (idx, value) in values.into_iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(&format!("{value:24.16e}"));
    }
    out
}

pub(crate) fn compute_shell_selfenergy_from_cn(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    cn: &[f64],
) -> Result<Vec<f64>> {
    if cn.len() < structure.natoms {
        return Err(Error::InvalidInput(format!(
            "coordination-number vector too short: cn={} natoms={}",
            cn.len(),
            structure.natoms
        )));
    }

    let mut elements = Vec::with_capacity(basis.nsh);
    let mut shells = Vec::with_capacity(basis.nsh);
    let mut cn_shell = Vec::with_capacity(basis.nsh);
    let mut shell_indices = Vec::with_capacity(basis.nsh);

    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        let cn_i = cn[iat];
        for local_shell in 0..nsh {
            let ish = is + local_shell;
            elements.push(element);
            shells.push(local_shell);
            cn_shell.push(cn_i);
            shell_indices.push(ish);
        }
    }

    let values = hamiltonian.get_selfenergy_batch(
        &elements,
        &shells,
        Some(&cn_shell),
        None,
        None,
        None,
        None,
    );
    if values.len() != shell_indices.len() {
        return Err(Error::InvalidInput(format!(
            "self-energy batch returned {} values for {} shells",
            values.len(),
            shell_indices.len()
        )));
    }
    let mut per_shell = vec![0.0; basis.nsh];
    for (idx, &ish) in shell_indices.iter().enumerate() {
        per_shell[ish] = values[idx];
    }

    Ok(per_shell)
}

pub(crate) fn gfn2_shell_hubbard_derivs(
    structure: &Structure,
    basis: &BasisSet,
    mshell: usize,
) -> Result<(Vec<Vec<f64>>, Vec<usize>)> {
    let max_z = structure
        .elements
        .iter()
        .map(|e| e.atomic_number() as usize)
        .max()
        .ok_or_else(|| Error::InvalidInput("GFN2 needs a non-empty structure".to_string()))?;
    if mshell == 0 {
        return Err(Error::InvalidInput(
            "GFN2 needs at least one shell slot".to_string(),
        ));
    }
    if basis.ish_at.len() != structure.natoms
        || basis.nsh_at.len() != structure.natoms
        || basis.sh2type.len() != basis.nsh
    {
        return Err(Error::InvalidInput(
            "GFN2 basis atom and shell maps are inconsistent".to_string(),
        ));
    }

    let mut hubbard_derivs = vec![vec![0.0_f64; mshell]; max_z];
    let mut nshell_by_z = vec![0usize; max_z];
    let ntypes = basis.nsh_id.len();

    for iat in 0..structure.natoms {
        let z = structure.elements[iat].atomic_number() as usize;
        let base = *GFN2_HUBBARD_DERIVS.get(z).ok_or_else(|| {
            Error::InvalidInput(format!(
                "GFN2 has no Hubbard derivative for atomic number {z}"
            ))
        })?;
        let is = basis.ish_at[iat];
        let nsh_local = basis.nsh_at[iat];
        if nsh_local == 0 || nsh_local > mshell || is + nsh_local > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "GFN2 basis has invalid shell range for atom {iat}: offset {is}, count {nsh_local}, \
                 basis shells {}, parameter slots {mshell}",
                basis.nsh
            )));
        }
        if nsh_local > 0 {
            let species_shells = &mut nshell_by_z[z - 1];
            if *species_shells != 0 && *species_shells != nsh_local {
                return Err(Error::InvalidInput(format!(
                    "GFN2 species {z} has inconsistent shell counts {} and {nsh_local}",
                    *species_shells
                )));
            }
            *species_shells = nsh_local;
        }

        for local_ish in 0..nsh_local {
            let ish = is + local_ish;
            let shell_type = basis.sh2type[ish];
            let idx = local_ish
                .checked_mul(ntypes)
                .and_then(|v| v.checked_add(shell_type))
                .ok_or_else(|| {
                    Error::InvalidInput("GFN2 shell basis index overflow".to_string())
                })?;
            let l = basis
                .cgtos
                .get(idx)
                .and_then(|shells| shells.first())
                .map(|cgto| cgto.angular)
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "GFN2 basis has no contracted shell for atom {iat}, local shell {local_ish}"
                    ))
                })?;
            let shell_factor = *GFN2_SHELL_HUBBARD_DERIVS.get(l).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "GFN2 has no shell Hubbard derivative for angular momentum {l}"
                ))
            })?;
            hubbard_derivs[z - 1][local_ish] = base * shell_factor;
        }
    }

    Ok((hubbard_derivs, nshell_by_z))
}

pub(crate) fn build_gfn2_third_order_interaction(
    structure: &Structure,
    basis: &BasisSet,
    mshell: usize,
) -> Result<ThirdOrderInteraction> {
    let (hubbard_derivs, nshell_by_z) = gfn2_shell_hubbard_derivs(structure, basis, mshell)?;
    let nshell_opt = if nshell_by_z.iter().any(|&n| n > 0) {
        Some(nshell_by_z.as_slice())
    } else {
        None
    };
    Ok(ThirdOrderInteraction::new(
        structure,
        hubbard_derivs,
        nshell_opt,
    ))
}

pub(crate) fn prepare_gfn2_scf_runtime(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    cn: Option<&[f64]>,
) -> Result<PreparedGfn2ScfRuntime> {
    debug_assert!(hamiltonian.is_gfn2());
    Ok(PreparedGfn2ScfRuntime {
        geometry: build_scf_geometry_cache(hamiltonian, basis, structure, cn, None, None)?,
        multipole: Multipole::from_gfn2(structure, cn)?,
        third_order: build_gfn2_third_order_interaction(structure, basis, hamiltonian.mshell)?,
    })
}

#[cfg(test)]
pub(crate) fn build_core_hamiltonian(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    integrals: &HamiltonianIntegrals,
    cn: Option<&[f64]>,
    shell_selfenergy: Option<&[f64]>,
) -> Result<Array2<f64>> {
    let owned_shell_selfenergy;
    let shell_selfenergy = if let Some(precomputed) = shell_selfenergy {
        Some(precomputed)
    } else if let Some(cn_vals) = cn {
        owned_shell_selfenergy =
            compute_shell_selfenergy_from_cn(hamiltonian, basis, structure, cn_vals)?;
        Some(owned_shell_selfenergy.as_slice())
    } else {
        None
    };
    let assembled = hamiltonian.assemble_hamiltonian_with_shell_selfenergy_ref(
        None,
        integrals,
        structure,
        basis,
        shell_selfenergy,
    )?;
    Ok(assembled.hamiltonian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_build_core_hamiltonian_uses_assembled_shell_terms() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        h0.selfenergy[[0, 0]] = 0.75;
        h0.kcn[[0, 0]] = 0.35;
        h0.hscale[[0, 0, 0, 0]] = 1.4;
        h0.shpoly[[0, 0]] = 0.25;

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let cn = vec![0.2, 0.6];
        let shell_selfenergy =
            compute_shell_selfenergy_from_cn(&h0, &basis, &structure, &cn).unwrap();

        let assembled_from_cn =
            build_core_hamiltonian(&h0, &basis, &structure, &integrals, Some(&cn), None).unwrap();
        let assembled_from_shells = build_core_hamiltonian(
            &h0,
            &basis,
            &structure,
            &integrals,
            None,
            Some(&shell_selfenergy),
        )
        .unwrap();
        let assembled_without_cn =
            build_core_hamiltonian(&h0, &basis, &structure, &integrals, None, None).unwrap();

        let max_delta = assembled_from_cn
            .iter()
            .zip(assembled_from_shells.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_delta < 1e-12,
            "cached shell terms changed H0 assembly: {max_delta:e}"
        );

        let cn_effect = assembled_from_cn
            .iter()
            .zip(assembled_without_cn.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            cn_effect > 1e-8,
            "CN-dependent shell terms did not affect H0 assembly"
        );
    }
}
