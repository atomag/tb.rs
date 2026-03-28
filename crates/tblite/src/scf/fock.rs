use crate::basis::BasisSet;
use crate::error::{Error, Result};
use crate::scf::potential::{Potential, ScfPotentialScratch};
use crate::scf::scc_potential::build_scc_potential;
use crate::wavefunction::Wavefunction;
use crate::xtb::h0::{CoreHamiltonian, HamiltonianIntegrals};
use mctc::io::Structure;
use ndarray::Array2;

#[cfg(test)]
pub(crate) fn build_fock_matrix(
    hamiltonian: &CoreHamiltonian,
    h0: &Array2<f64>,
    wfn: &Wavefunction,
    overlap: &Array2<f64>,
    structure: &Structure,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
) -> Result<Array2<f64>> {
    let mut fock = Array2::zeros(h0.dim());
    build_fock_matrix_into(
        &mut fock,
        hamiltonian,
        h0,
        wfn,
        overlap,
        structure,
        basis,
        integrals,
    )?;
    Ok(fock)
}

pub(crate) fn build_fock_matrix_into(
    fock: &mut Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    h0: &Array2<f64>,
    wfn: &Wavefunction,
    overlap: &Array2<f64>,
    structure: &Structure,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
) -> Result<()> {
    if fock.dim() != h0.dim() {
        return Err(Error::InvalidInput(format!(
            "Fock buffer shape mismatch: got {:?}, expected {:?}",
            fock.dim(),
            h0.dim()
        )));
    }

    // 1. Start with preassembled core Hamiltonian.
    fock.assign(h0);

    // 2. Add density-dependent potential shifts in Fortran add_pot_to_h1 form.
    let potential = build_scc_potential(hamiltonian, wfn, structure, basis, None);
    apply_prepared_density_dependent_potential_from_integrals(
        fock, overlap, &potential, basis, 0, 1.0, integrals,
    );

    Ok(())
}

/// Kept for isolated tests/backward-compatibility; runtime Fock assembly uses
/// `CoreHamiltonian::assemble_hamiltonian` instead.
#[allow(dead_code)]
pub(crate) fn apply_shell_scaling(
    fock: &mut Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) {
    let nat = structure.natoms;

    for i in 0..nat {
        let element_i = structure.elements[i];
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element_i)
            .unwrap_or(0);
        let is = basis.ish_at[i];
        let nsh_i = basis.nsh_at[i];

        for j in (i + 1)..nat {
            let element_j = structure.elements[j];
            let type_j = hamiltonian
                .element_map
                .iter()
                .position(|&e| e == element_j)
                .unwrap_or(0);
            let js = basis.ish_at[j];
            let nsh_j = basis.nsh_at[j];

            for ish in 0..nsh_i {
                let shell_i = is + ish;
                let iao_i = basis.iao_sh[shell_i];
                let nao_i = basis.nao_sh[shell_i];

                for jsh in 0..nsh_j {
                    let shell_j = js + jsh;
                    let iao_j = basis.iao_sh[shell_j];
                    let nao_j = basis.nao_sh[shell_j];
                    let hscale = hamiltonian.get_hscale(type_i, type_j, ish, jsh);

                    for bf_i in 0..nao_i {
                        for bf_j in 0..nao_j {
                            let idx_i = iao_i + bf_i;
                            let idx_j = iao_j + bf_j;
                            fock[[idx_i, idx_j]] *= hscale;
                            fock[[idx_j, idx_i]] *= hscale;
                        }
                    }
                }
            }
        }
    }
}

/// Apply Coulomb potential from atomic charges
#[allow(dead_code)]
pub(crate) fn apply_density_dependent_potential(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &mut Potential,
    basis: &BasisSet,
    structure: &Structure,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    prepare_potential_for_fock(potential, basis, structure);
    apply_prepared_density_dependent_potential(
        fock,
        overlap,
        potential,
        basis,
        0,
        1.0,
        dipole_integrals,
        quadrupole_integrals,
    );
}

pub(crate) fn prepare_shell_potential_for_fock(
    potential: &mut ScfPotentialScratch,
    basis: &BasisSet,
    structure: &Structure,
) {
    if potential.nspin == 0 {
        return;
    }
    let nspin_vsh = potential
        .nspin
        .min(potential.vat.ncols())
        .min(potential.vsh.ncols());
    let shell_rows = basis.nsh.min(potential.vsh.nrows());
    let nat = structure.natoms.min(potential.vat.nrows());
    for spin in 0..nspin_vsh {
        for ish in 0..shell_rows {
            let iat = basis.sh2at[ish];
            if iat < nat {
                potential.vsh[[ish, spin]] += potential.vat[[iat, spin]];
            }
        }
    }
}

pub(crate) fn prepare_potential_for_fock(
    potential: &mut Potential,
    basis: &BasisSet,
    structure: &Structure,
) {
    if potential.nspin == 0 {
        return;
    }
    let nspin_vsh = potential
        .nspin
        .min(potential.vat.ncols())
        .min(potential.vsh.ncols());
    let shell_rows = basis.nsh.min(potential.vsh.nrows());
    let nat = structure.natoms.min(potential.vat.nrows());
    let nspin_vao = nspin_vsh.min(potential.vao.ncols());

    for spin in 0..nspin_vao {
        for ish in 0..shell_rows {
            let iat = basis.sh2at[ish];
            let phi = if iat < nat {
                potential.vat[[iat, spin]]
            } else {
                0.0
            };
            let v_shell = potential.vsh[[ish, spin]] + phi;
            potential.vsh[[ish, spin]] = v_shell;

            let iao = basis.iao_sh[ish];
            let nbf = basis.nao_sh[ish];
            for iao_local in 0..nbf {
                potential.vao[[iao + iao_local, spin]] += v_shell;
            }
        }
    }

    for spin in nspin_vao..nspin_vsh {
        for ish in 0..shell_rows {
            let iat = basis.sh2at[ish];
            if iat < nat {
                potential.vsh[[ish, spin]] += potential.vat[[iat, spin]];
            }
        }
    }
}

/// Shared kernel for applying density-dependent potential to Fock matrix.
/// Uses a single AOxAO traversal while preserving the per-entry subtraction
/// order of overlap, then dipole, then quadrupole shifts.
pub fn apply_prepared_density_dependent_potential_kernel(
    mut fock_a: Option<&mut Array2<f64>>,
    scale_a: f64,
    mut fock_b: Option<&mut Array2<f64>>,
    scale_b: f64,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    let nao = basis.nao();

    match (dipole_integrals, quadrupole_integrals) {
        (Some(dip), Some(quad)) => {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                let vao_mu = potential.vao[[mu, ispin]];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * base;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * base;
                    }

                    let mut dip_shift = 0.0;
                    for ic in 0..3 {
                        dip_shift += 0.5 * dip[ic][[mu, nu]] * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * dip[ic][[nu, mu]] * potential.vdp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * dip_shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * dip_shift;
                    }

                    let mut quad_shift = 0.0;
                    for ic in 0..6 {
                        quad_shift += 0.5 * quad[ic][[mu, nu]] * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * quad[ic][[nu, mu]] * potential.vqp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * quad_shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * quad_shift;
                    }
                }
            }
        }
        (Some(dip), None) => {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                let vao_mu = potential.vao[[mu, ispin]];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * base;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * base;
                    }

                    let mut dip_shift = 0.0;
                    for ic in 0..3 {
                        dip_shift += 0.5 * dip[ic][[mu, nu]] * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * dip[ic][[nu, mu]] * potential.vdp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * dip_shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * dip_shift;
                    }
                }
            }
        }
        (None, Some(quad)) => {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                let vao_mu = potential.vao[[mu, ispin]];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * base;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * base;
                    }

                    let mut quad_shift = 0.0;
                    for ic in 0..6 {
                        quad_shift += 0.5 * quad[ic][[mu, nu]] * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * quad[ic][[nu, mu]] * potential.vqp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * quad_shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * quad_shift;
                    }
                }
            }
        }
        (None, None) => {
            for mu in 0..nao {
                let vao_mu = potential.vao[[mu, ispin]];
                for nu in 0..nao {
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * base;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * base;
                    }
                }
            }
        }
    }
}

/// Apply density-dependent potential to a single Fock matrix.
pub fn apply_prepared_density_dependent_potential(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    scale: f64,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    apply_prepared_density_dependent_potential_kernel(
        Some(fock),
        scale,
        None::<&mut Array2<f64>>,
        0.0,
        overlap,
        potential,
        basis,
        ispin,
        dipole_integrals,
        quadrupole_integrals,
    );
}

/// Apply density-dependent potential to two Fock matrices with different scales.
/// Avoids recomputing shifts when both matrices need the same potential.
pub fn apply_prepared_density_dependent_potential_pair(
    fock_a: &mut Array2<f64>,
    scale_a: f64,
    fock_b: &mut Array2<f64>,
    scale_b: f64,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    apply_prepared_density_dependent_potential_kernel(
        Some(fock_a),
        scale_a,
        Some(fock_b),
        scale_b,
        overlap,
        potential,
        basis,
        ispin,
        dipole_integrals,
        quadrupole_integrals,
    );
}

pub(crate) fn apply_prepared_density_dependent_potential_from_integrals(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    scale: f64,
    integrals: &HamiltonianIntegrals,
) {
    for col_shell in 0..integrals.overlap_shells.len() {
        for span in integrals.overlap_blocks(col_shell) {
            for col_offset in 0..span.ncols {
                let mu = span.col_start + col_offset;
                let vao_mu = potential.vao[[mu, ispin]];
                for row_offset in 0..span.nrows {
                    let nu = span.row_start + row_offset;
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    fock[[mu, nu]] -= scale * base;
                }
            }
        }
    }

    for col_shell in 0..integrals.multipole_fock_shells.len() {
        for fock_ref in integrals.multipole_fock_refs(col_shell) {
            let block = &integrals.multipole_blocks[fock_ref.block_idx];
            let reverse = block.reverse(integrals);
            let (col_len, row_len, col_start, row_start) = if fock_ref.transposed {
                (
                    block.span.nrows,
                    block.span.ncols,
                    block.span.row_start,
                    block.span.col_start,
                )
            } else {
                (
                    block.span.ncols,
                    block.span.nrows,
                    block.span.col_start,
                    block.span.row_start,
                )
            };
            for col_offset in 0..col_len {
                let mu = col_start + col_offset;
                let mu_at = basis.ao2at[mu];
                for row_offset in 0..row_len {
                    let nu = row_start + row_offset;
                    let nu_at = basis.ao2at[nu];
                    let (src_row_offset, src_col_offset) = if fock_ref.transposed {
                        (col_offset, row_offset)
                    } else {
                        (row_offset, col_offset)
                    };

                    let mut dip_shift = 0.0;
                    for ic in 0..3 {
                        let stored = block.dipole_value(ic, src_row_offset, src_col_offset);
                        let reverse_value = reverse
                            .map(|reverse_block| {
                                reverse_block.dipole_value(ic, col_offset, row_offset)
                            })
                            .unwrap_or(0.0);
                        let (d_nu_mu, d_mu_nu) = if fock_ref.transposed {
                            (reverse_value, stored)
                        } else {
                            (stored, reverse_value)
                        };
                        dip_shift += 0.5 * d_mu_nu * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * d_nu_mu * potential.vdp[[ic, mu_at, ispin]];
                    }
                    fock[[mu, nu]] -= scale * dip_shift;

                    let mut quad_shift = 0.0;
                    for ic in 0..6 {
                        let stored = block.quadrupole_value(ic, src_row_offset, src_col_offset);
                        let reverse_value = reverse
                            .map(|reverse_block| {
                                reverse_block.quadrupole_value(ic, col_offset, row_offset)
                            })
                            .unwrap_or(0.0);
                        let (q_nu_mu, q_mu_nu) = if fock_ref.transposed {
                            (reverse_value, stored)
                        } else {
                            (stored, reverse_value)
                        };
                        quad_shift += 0.5 * q_mu_nu * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * q_nu_mu * potential.vqp[[ic, mu_at, ispin]];
                    }
                    fock[[mu, nu]] -= scale * quad_shift;
                }
            }
        }
    }
}

pub(crate) fn apply_prepared_density_dependent_potential_from_scratch_integrals(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &ScfPotentialScratch,
    basis: &BasisSet,
    ispin: usize,
    scale: f64,
    integrals: &HamiltonianIntegrals,
) {
    for col_shell in 0..integrals.overlap_shells.len() {
        let vsh_col = potential.vsh[[col_shell, ispin]];
        for span in integrals.overlap_blocks(col_shell) {
            let vsh_row = potential.vsh[[span.row_shell, ispin]];
            let shell_scale = 0.5 * (vsh_col + vsh_row);
            for col_offset in 0..span.ncols {
                let mu = span.col_start + col_offset;
                for row_offset in 0..span.nrows {
                    let nu = span.row_start + row_offset;
                    let base = overlap[[mu, nu]] * shell_scale;
                    fock[[mu, nu]] -= scale * base;
                }
            }
        }
    }

    for col_shell in 0..integrals.multipole_fock_shells.len() {
        for fock_ref in integrals.multipole_fock_refs(col_shell) {
            let block = &integrals.multipole_blocks[fock_ref.block_idx];
            let reverse = block.reverse(integrals);
            let (col_len, row_len, col_start, row_start) = if fock_ref.transposed {
                (
                    block.span.nrows,
                    block.span.ncols,
                    block.span.row_start,
                    block.span.col_start,
                )
            } else {
                (
                    block.span.ncols,
                    block.span.nrows,
                    block.span.col_start,
                    block.span.row_start,
                )
            };
            for col_offset in 0..col_len {
                let mu = col_start + col_offset;
                let mu_at = basis.ao2at[mu];
                for row_offset in 0..row_len {
                    let nu = row_start + row_offset;
                    let nu_at = basis.ao2at[nu];
                    let (src_row_offset, src_col_offset) = if fock_ref.transposed {
                        (col_offset, row_offset)
                    } else {
                        (row_offset, col_offset)
                    };

                    let mut dip_shift = 0.0;
                    for ic in 0..3 {
                        let stored = block.dipole_value(ic, src_row_offset, src_col_offset);
                        let reverse_value = reverse
                            .map(|reverse_block| {
                                reverse_block.dipole_value(ic, col_offset, row_offset)
                            })
                            .unwrap_or(0.0);
                        let (d_nu_mu, d_mu_nu) = if fock_ref.transposed {
                            (reverse_value, stored)
                        } else {
                            (stored, reverse_value)
                        };
                        dip_shift += 0.5 * d_mu_nu * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * d_nu_mu * potential.vdp[[ic, mu_at, ispin]];
                    }
                    fock[[mu, nu]] -= scale * dip_shift;

                    let mut quad_shift = 0.0;
                    for ic in 0..6 {
                        let stored = block.quadrupole_value(ic, src_row_offset, src_col_offset);
                        let reverse_value = reverse
                            .map(|reverse_block| {
                                reverse_block.quadrupole_value(ic, col_offset, row_offset)
                            })
                            .unwrap_or(0.0);
                        let (q_nu_mu, q_mu_nu) = if fock_ref.transposed {
                            (reverse_value, stored)
                        } else {
                            (stored, reverse_value)
                        };
                        quad_shift += 0.5 * q_mu_nu * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * q_nu_mu * potential.vqp[[ic, mu_at, ispin]];
                    }
                    fock[[mu, nu]] -= scale * quad_shift;
                }
            }
        }
    }
}

pub(crate) fn apply_prepared_density_dependent_potential_pair_from_scratch_integrals(
    fock_a: &mut Array2<f64>,
    scale_a: f64,
    fock_b: &mut Array2<f64>,
    scale_b: f64,
    overlap: &Array2<f64>,
    potential: &ScfPotentialScratch,
    basis: &BasisSet,
    ispin: usize,
    integrals: &HamiltonianIntegrals,
) {
    for col_shell in 0..integrals.overlap_shells.len() {
        let vsh_col = potential.vsh[[col_shell, ispin]];
        for span in integrals.overlap_blocks(col_shell) {
            let vsh_row = potential.vsh[[span.row_shell, ispin]];
            let shell_scale = 0.5 * (vsh_col + vsh_row);
            for col_offset in 0..span.ncols {
                let mu = span.col_start + col_offset;
                for row_offset in 0..span.nrows {
                    let nu = span.row_start + row_offset;
                    let base = overlap[[mu, nu]] * shell_scale;
                    fock_a[[mu, nu]] -= scale_a * base;
                    fock_b[[mu, nu]] -= scale_b * base;
                }
            }
        }
    }

    for col_shell in 0..integrals.multipole_fock_shells.len() {
        for fock_ref in integrals.multipole_fock_refs(col_shell) {
            let block = &integrals.multipole_blocks[fock_ref.block_idx];
            let reverse = block.reverse(integrals);
            let (col_len, row_len, col_start, row_start) = if fock_ref.transposed {
                (
                    block.span.nrows,
                    block.span.ncols,
                    block.span.row_start,
                    block.span.col_start,
                )
            } else {
                (
                    block.span.ncols,
                    block.span.nrows,
                    block.span.col_start,
                    block.span.row_start,
                )
            };
            for col_offset in 0..col_len {
                let mu = col_start + col_offset;
                let mu_at = basis.ao2at[mu];
                for row_offset in 0..row_len {
                    let nu = row_start + row_offset;
                    let nu_at = basis.ao2at[nu];
                    let (src_row_offset, src_col_offset) = if fock_ref.transposed {
                        (col_offset, row_offset)
                    } else {
                        (row_offset, col_offset)
                    };

                    let mut dip_shift = 0.0;
                    for ic in 0..3 {
                        let stored = block.dipole_value(ic, src_row_offset, src_col_offset);
                        let reverse_value = reverse
                            .map(|reverse_block| {
                                reverse_block.dipole_value(ic, col_offset, row_offset)
                            })
                            .unwrap_or(0.0);
                        let (d_nu_mu, d_mu_nu) = if fock_ref.transposed {
                            (reverse_value, stored)
                        } else {
                            (stored, reverse_value)
                        };
                        dip_shift += 0.5 * d_mu_nu * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * d_nu_mu * potential.vdp[[ic, mu_at, ispin]];
                    }
                    fock_a[[mu, nu]] -= scale_a * dip_shift;
                    fock_b[[mu, nu]] -= scale_b * dip_shift;

                    let mut quad_shift = 0.0;
                    for ic in 0..6 {
                        let stored = block.quadrupole_value(ic, src_row_offset, src_col_offset);
                        let reverse_value = reverse
                            .map(|reverse_block| {
                                reverse_block.quadrupole_value(ic, col_offset, row_offset)
                            })
                            .unwrap_or(0.0);
                        let (q_nu_mu, q_mu_nu) = if fock_ref.transposed {
                            (reverse_value, stored)
                        } else {
                            (stored, reverse_value)
                        };
                        quad_shift += 0.5 * q_mu_nu * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * q_nu_mu * potential.vqp[[ic, mu_at, ispin]];
                    }
                    fock_a[[mu, nu]] -= scale_a * quad_shift;
                    fock_b[[mu, nu]] -= scale_b * quad_shift;
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn apply_coulomb_potential(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &[f64],
    basis: &BasisSet,
    structure: &Structure,
) {
    let mut pot = Potential::new(structure, basis, 1, false);
    for (iat, val) in potential.iter().enumerate().take(structure.natoms) {
        pot.vat[[iat, 0]] = *val;
    }
    apply_density_dependent_potential(fock, overlap, &mut pot, basis, structure, None, None);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::scf::geometry::{
        build_core_hamiltonian, build_integral_bundle_for_structure, build_scf_geometry_cache,
        prepare_gfn2_scf_runtime,
    };
    use crate::scf::guess::{initial_guess_sad, reference_electron_count};
    use crate::scf::potential::materialize_ao_overlap_potential;
    use crate::scf::runtime::ScfScratch;
    use crate::scf::scc_potential::update_scc_potential_for_fock;
    use crate::scf::spin::validate_spin_occupation_model;
    use crate::wavefunction::Wavefunction;
    use crate::xtb::h0::{CoreHamiltonian, HamiltonianIntegrals};
    use mctc::io::{read_structure, CoordinateUnit, Element, Structure};
    use nalgebra::Point3;
    use ndarray::Array2;
    use std::path::PathBuf;

    #[test]
    fn test_sparse_fock_matches_dense_with_asymmetric_reverse_only_multipoles() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.25, 0.25, 1.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![0.0, 1.5, 0.0, 0.0]).unwrap(),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![0.0, -2.0, 0.0, 0.0]).unwrap(),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole_integrals.clone(),
            quadrupole_integrals.clone(),
        );

        let mut potential = Potential::new(&structure, &basis, 1, false);
        potential.vao[[0, 0]] = 0.4;
        potential.vao[[1, 0]] = -0.3;
        potential.vdp[[0, 0, 0]] = 0.7;
        potential.vdp[[0, 1, 0]] = -0.2;
        potential.vqp[[0, 0, 0]] = -0.5;
        potential.vqp[[0, 1, 0]] = 0.25;

        let mut dense_fock = Array2::zeros((2, 2));
        let mut sparse_fock = Array2::zeros((2, 2));
        apply_prepared_density_dependent_potential(
            &mut dense_fock,
            &overlap,
            &potential,
            &basis,
            0,
            1.0,
            Some(&dipole_integrals),
            Some(&quadrupole_integrals),
        );
        apply_prepared_density_dependent_potential_from_integrals(
            &mut sparse_fock,
            &overlap,
            &potential,
            &basis,
            0,
            1.0,
            &integrals,
        );

        for (lhs, rhs) in dense_fock.iter().zip(sparse_fock.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_sparse_fock_matches_dense_with_asymmetric_forward_only_multipoles() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.25, 0.25, 1.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![0.0, 0.0, 1.5, 0.0]).unwrap(),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![0.0, 0.0, -2.0, 0.0]).unwrap(),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole_integrals.clone(),
            quadrupole_integrals.clone(),
        );

        let mut potential = Potential::new(&structure, &basis, 1, false);
        potential.vao[[0, 0]] = 0.4;
        potential.vao[[1, 0]] = -0.3;
        potential.vdp[[0, 0, 0]] = 0.7;
        potential.vdp[[0, 1, 0]] = -0.2;
        potential.vqp[[0, 0, 0]] = -0.5;
        potential.vqp[[0, 1, 0]] = 0.25;

        let mut dense_fock = Array2::zeros((2, 2));
        let mut sparse_fock = Array2::zeros((2, 2));
        apply_prepared_density_dependent_potential(
            &mut dense_fock,
            &overlap,
            &potential,
            &basis,
            0,
            1.0,
            Some(&dipole_integrals),
            Some(&quadrupole_integrals),
        );
        apply_prepared_density_dependent_potential_from_integrals(
            &mut sparse_fock,
            &overlap,
            &potential,
            &basis,
            0,
            1.0,
            &integrals,
        );

        for (lhs, rhs) in dense_fock.iter().zip(sparse_fock.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_tio2_first_step_prepared_fock_matches_legacy_builder() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let legacy = build_fock_matrix(
            &h0,
            &geometry.h0_matrix,
            &wfn,
            &geometry.integrals.overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();

        let prepared_runtime = prepare_gfn2_scf_runtime(&structure, &basis, &h0, None).unwrap();
        let mut scratch = ScfScratch::new(&structure, &basis, basis.nao(), wfn.nspin);
        update_scc_potential_for_fock(
            &h0,
            &wfn,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            Some(prepared_runtime.third_order()),
            Some(prepared_runtime.multipole()),
            None,
            None,
            None,
            None,
            &mut scratch,
        )
        .unwrap();
        let mut prepared = geometry.h0_matrix.clone();
        apply_prepared_density_dependent_potential_from_scratch_integrals(
            &mut prepared,
            &geometry.integrals.overlap,
            &scratch.scc_potential,
            &basis,
            0,
            1.0,
            &geometry.integrals,
        );

        for (lhs, rhs) in prepared.iter().zip(legacy.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_tio2_fock_builder_into_matches_allocating_builder() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let expected = build_fock_matrix(
            &h0,
            &geometry.h0_matrix,
            &wfn,
            &geometry.integrals.overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();

        let mut actual = Array2::zeros(geometry.h0_matrix.dim());
        build_fock_matrix_into(
            &mut actual,
            &h0,
            &geometry.h0_matrix,
            &wfn,
            &geometry.integrals.overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();

        for (lhs, rhs) in actual.iter().zip(expected.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_apply_coulomb_potential_matches_overlap_weighted_form() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let nao = basis.nao();
        let mut fock = Array2::zeros((nao, nao));
        let mut overlap = Array2::zeros((nao, nao));

        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");

        overlap[[ao0, ao0]] = 1.0;
        overlap[[ao1, ao1]] = 1.0;
        overlap[[ao0, ao1]] = 0.2;
        overlap[[ao1, ao0]] = 0.2;

        let potential = vec![1.2, -0.3];
        apply_coulomb_potential(&mut fock, &overlap, &potential, &basis, &structure);

        let expected_00 = -1.2;
        let expected_11 = 0.3;
        let expected_01 = -0.5 * (1.2 - 0.3) * 0.2;

        assert!((fock[[ao0, ao0]] - expected_00).abs() < 1e-12);
        assert!((fock[[ao1, ao1]] - expected_11).abs() < 1e-12);
        assert!((fock[[ao0, ao1]] - expected_01).abs() < 1e-12);
        assert!((fock[[ao1, ao0]] - expected_01).abs() < 1e-12);
    }

    #[test]
    fn test_apply_density_dependent_potential_applies_all_channels() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();
        let mut fock = Array2::zeros((nao, nao));
        let mut overlap = Array2::zeros((nao, nao));
        let mut pot = Potential::new(&structure, &basis, 1, false);

        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");
        let ish0 = basis.ish_at[0];

        pot.vat[[0, 0]] = 1.0;
        pot.vat[[1, 0]] = -2.0;
        pot.vsh[[ish0, 0]] = 0.5;
        pot.vao[[ao0, 0]] = 0.25;
        pot.vdp[[0, 0, 0]] = 0.3;
        pot.vqp[[0, 0, 0]] = 0.4;

        overlap[[ao0, ao0]] = 1.0;
        overlap[[ao1, ao1]] = 1.0;
        overlap[[ao0, ao1]] = 0.2;
        overlap[[ao1, ao0]] = 0.2;

        let mut dip = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        dip[0][[ao0, ao0]] = 1.0;
        dip[0][[ao1, ao1]] = 1.5;
        dip[0][[ao0, ao1]] = 0.2;
        dip[0][[ao1, ao0]] = 0.2;

        let mut quad = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        quad[0][[ao0, ao0]] = 0.7;
        quad[0][[ao1, ao1]] = 0.9;
        quad[0][[ao0, ao1]] = 0.1;
        quad[0][[ao1, ao0]] = 0.1;

        apply_density_dependent_potential(
            &mut fock,
            &overlap,
            &mut pot,
            &basis,
            &structure,
            Some(&dip),
            Some(&quad),
        );

        let vao0 = 1.0 + 0.5 + 0.25;
        let vao1 = -2.0;
        let expected_00 = -1.0 * vao0 - 1.0 * 0.3 - 0.7 * 0.4;
        let expected_11 = -1.0 * vao1;
        let expected_01 = -0.2 * 0.5 * (vao0 + vao1) - 0.2 * 0.5 * 0.3 - 0.1 * 0.5 * 0.4;

        assert!((fock[[ao0, ao0]] - expected_00).abs() < 1e-12);
        assert!((fock[[ao1, ao1]] - expected_11).abs() < 1e-12);
        assert!((fock[[ao0, ao1]] - expected_01).abs() < 1e-12);
        assert!((fock[[ao1, ao0]] - expected_01).abs() < 1e-12);
    }

    #[test]
    fn test_prepare_shell_potential_for_fock_accumulates_shell_channel_only() {
        let elements = vec![Element::Oxygen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut pot = ScfPotentialScratch::new(&structure, &basis, 2);

        for iat in 0..structure.natoms {
            pot.vat[[iat, 0]] = 0.3 * (iat as f64 + 1.0);
            pot.vat[[iat, 1]] = -0.2 * (iat as f64 + 1.0);
        }
        for ish in 0..basis.nsh {
            pot.vsh[[ish, 0]] = 0.05 * (ish as f64 + 1.0);
            pot.vsh[[ish, 1]] = -0.04 * (ish as f64 + 1.0);
        }
        let mut expected_vsh = pot.vsh.clone();
        for spin in 0..pot.nspin {
            for ish in 0..basis.nsh {
                let shell_value = expected_vsh[[ish, spin]] + pot.vat[[basis.sh2at[ish], spin]];
                expected_vsh[[ish, spin]] = shell_value;
            }
        }

        prepare_shell_potential_for_fock(&mut pot, &basis, &structure);
        assert_eq!(pot.vsh, expected_vsh);
    }

    #[test]
    fn test_materialize_ao_overlap_potential_matches_legacy_preparation_without_ao_local_term() {
        let elements = vec![Element::Oxygen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut scratch = ScfPotentialScratch::new(&structure, &basis, 2);
        let mut legacy = Potential::new(&structure, &basis, 2, false);

        for iat in 0..structure.natoms {
            let up = 0.3 * (iat as f64 + 1.0);
            let down = -0.2 * (iat as f64 + 1.0);
            scratch.vat[[iat, 0]] = up;
            scratch.vat[[iat, 1]] = down;
            legacy.vat[[iat, 0]] = up;
            legacy.vat[[iat, 1]] = down;
        }
        for ish in 0..basis.nsh {
            let up = 0.05 * (ish as f64 + 1.0);
            let down = -0.04 * (ish as f64 + 1.0);
            scratch.vsh[[ish, 0]] = up;
            scratch.vsh[[ish, 1]] = down;
            legacy.vsh[[ish, 0]] = up;
            legacy.vsh[[ish, 1]] = down;
        }

        prepare_shell_potential_for_fock(&mut scratch, &basis, &structure);
        prepare_potential_for_fock(&mut legacy, &basis, &structure);
        let materialized = materialize_ao_overlap_potential(&scratch, &structure, &basis);

        assert_eq!(materialized.vat, legacy.vat);
        assert_eq!(materialized.vsh, legacy.vsh);
        assert_eq!(materialized.vao, legacy.vao);
    }

    #[test]
    fn test_apply_prepared_density_dependent_potential_pair_matches_separate_calls() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();

        let mut overlap = Array2::zeros((nao, nao));
        overlap.diag_mut().fill(1.0);
        if nao > 1 {
            overlap[[0, 1]] = 0.2;
            overlap[[1, 0]] = 0.2;
        }

        let mut pot = Potential::new(&structure, &basis, 2, false);
        pot.vao[[0, 0]] = 0.7;
        pot.vao[[0, 1]] = -0.3;
        if nao > 1 {
            pot.vao[[1, 0]] = 0.4;
            pot.vao[[1, 1]] = -0.2;
        }
        pot.vdp[[0, 0, 0]] = 0.1;
        pot.vdp[[1, 1.min(structure.natoms - 1), 1]] = -0.2;
        pot.vqp[[0, 0, 0]] = 0.3;
        pot.vqp[[1, 1.min(structure.natoms - 1), 1]] = -0.1;

        let mut dip = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        dip[0].diag_mut().fill(1.0);
        let mut quad = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        quad[0].diag_mut().fill(0.5);

        let h0 = Array2::eye(nao);
        let mut up_ref = h0.clone();
        let mut dn_ref = h0.clone();
        apply_prepared_density_dependent_potential(
            &mut up_ref,
            &overlap,
            &pot,
            &basis,
            0,
            1.0,
            Some(&dip),
            Some(&quad),
        );
        apply_prepared_density_dependent_potential(
            &mut dn_ref,
            &overlap,
            &pot,
            &basis,
            0,
            1.0,
            Some(&dip),
            Some(&quad),
        );
        apply_prepared_density_dependent_potential(
            &mut up_ref,
            &overlap,
            &pot,
            &basis,
            1,
            1.0,
            Some(&dip),
            Some(&quad),
        );
        apply_prepared_density_dependent_potential(
            &mut dn_ref,
            &overlap,
            &pot,
            &basis,
            1,
            -1.0,
            Some(&dip),
            Some(&quad),
        );

        let mut up_fused = h0.clone();
        let mut dn_fused = h0.clone();
        apply_prepared_density_dependent_potential_pair(
            &mut up_fused,
            1.0,
            &mut dn_fused,
            1.0,
            &overlap,
            &pot,
            &basis,
            0,
            Some(&dip),
            Some(&quad),
        );
        apply_prepared_density_dependent_potential_pair(
            &mut up_fused,
            1.0,
            &mut dn_fused,
            -1.0,
            &overlap,
            &pot,
            &basis,
            1,
            Some(&dip),
            Some(&quad),
        );

        let max_up = up_ref
            .iter()
            .zip(up_fused.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_dn = dn_ref
            .iter()
            .zip(dn_fused.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_up < 1.0e-12, "up-channel mismatch: {max_up:e}");
        assert!(max_dn < 1.0e-12, "down-channel mismatch: {max_dn:e}");
    }

    fn apply_prepared_density_dependent_potential_kernel_legacy_reference(
        mut fock_a: Option<&mut Array2<f64>>,
        scale_a: f64,
        mut fock_b: Option<&mut Array2<f64>>,
        scale_b: f64,
        overlap: &Array2<f64>,
        potential: &Potential,
        basis: &BasisSet,
        ispin: usize,
        dipole_integrals: Option<&[Array2<f64>; 3]>,
        quadrupole_integrals: Option<&[Array2<f64>; 6]>,
    ) {
        let nao = basis.nao();
        for mu in 0..nao {
            for nu in 0..nao {
                let base = overlap[[mu, nu]]
                    * 0.5
                    * (potential.vao[[mu, ispin]] + potential.vao[[nu, ispin]]);
                if let Some(fock) = fock_a.as_mut() {
                    fock[[mu, nu]] -= scale_a * base;
                }
                if let Some(fock) = fock_b.as_mut() {
                    fock[[mu, nu]] -= scale_b * base;
                }
            }
        }
        if let Some(dip) = dipole_integrals {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let mut shift = 0.0;
                    for ic in 0..3 {
                        shift += 0.5 * dip[ic][[mu, nu]] * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * dip[ic][[nu, mu]] * potential.vdp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * shift;
                    }
                }
            }
        }
        if let Some(quad) = quadrupole_integrals {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let mut shift = 0.0;
                    for ic in 0..6 {
                        shift += 0.5 * quad[ic][[mu, nu]] * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * quad[ic][[nu, mu]] * potential.vqp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * shift;
                    }
                }
            }
        }
    }

    #[test]
    fn test_apply_prepared_density_dependent_potential_kernel_matches_legacy_three_pass() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();

        let mut overlap = Array2::zeros((nao, nao));
        for mu in 0..nao {
            overlap[[mu, mu]] = 1.0 + 0.1 * mu as f64;
            for nu in 0..mu {
                let val = 0.05 * (1.0 + (mu + nu) as f64);
                overlap[[mu, nu]] = val;
                overlap[[nu, mu]] = val;
            }
        }

        let mut pot = Potential::new(&structure, &basis, 2, false);
        for mu in 0..nao {
            pot.vao[[mu, 0]] = 0.2 * (mu as f64 + 1.0);
            pot.vao[[mu, 1]] = -0.15 * (mu as f64 + 1.0);
        }
        for ic in 0..3 {
            for iat in 0..structure.natoms {
                pot.vdp[[ic, iat, 0]] = 0.03 * (ic as f64 + iat as f64 + 1.0);
                pot.vdp[[ic, iat, 1]] = -0.02 * (ic as f64 + iat as f64 + 1.0);
            }
        }
        for ic in 0..6 {
            for iat in 0..structure.natoms {
                pot.vqp[[ic, iat, 0]] = 0.01 * (ic as f64 + 2.0 * iat as f64 + 1.0);
                pot.vqp[[ic, iat, 1]] = -0.015 * (ic as f64 + 2.0 * iat as f64 + 1.0);
            }
        }

        let mut dip = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        for ic in 0..3 {
            for mu in 0..nao {
                for nu in 0..nao {
                    dip[ic][[mu, nu]] = 0.02 * (ic as f64 + 1.0) * (1.0 + mu as f64 + nu as f64);
                }
            }
        }

        let mut quad = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        for ic in 0..6 {
            for mu in 0..nao {
                for nu in 0..nao {
                    quad[ic][[mu, nu]] =
                        0.005 * (ic as f64 + 1.0) * (1.0 + 2.0 * mu as f64 + nu as f64);
                }
            }
        }

        for ispin in 0..2 {
            for use_dipole in [false, true] {
                for use_quadrupole in [false, true] {
                    let dip_opt = use_dipole.then_some(&dip);
                    let quad_opt = use_quadrupole.then_some(&quad);

                    let mut single_ref = Array2::eye(nao);
                    let mut single_actual = Array2::eye(nao);
                    apply_prepared_density_dependent_potential_kernel_legacy_reference(
                        Some(&mut single_ref),
                        1.25,
                        None::<&mut Array2<f64>>,
                        0.0,
                        &overlap,
                        &pot,
                        &basis,
                        ispin,
                        dip_opt,
                        quad_opt,
                    );
                    apply_prepared_density_dependent_potential_kernel(
                        Some(&mut single_actual),
                        1.25,
                        None::<&mut Array2<f64>>,
                        0.0,
                        &overlap,
                        &pot,
                        &basis,
                        ispin,
                        dip_opt,
                        quad_opt,
                    );
                    let single_max = single_ref
                        .iter()
                        .zip(single_actual.iter())
                        .map(|(lhs, rhs)| (lhs - rhs).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(
                        single_max < 1.0e-12,
                        "single mismatch spin={ispin} dip={use_dipole} quad={use_quadrupole}: {single_max:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_build_fock_matrix_matches_core_when_dynamic_terms_disabled() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.kcn.fill(0.0);
        h0.kcn_en.fill(0.0);
        h0.kq1.fill(0.0);
        h0.kq2.fill(0.0);

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.density[0].fill(0.0);
        wfn.qat[0].fill(0.0);
        wfn.dpat[0].fill(0.0);
        wfn.qpat[0].fill(0.0);

        let core = build_core_hamiltonian(&h0, &basis, &structure, &integrals, None, None).unwrap();
        let fock = build_fock_matrix(
            &h0,
            &core,
            &wfn,
            &integrals.overlap,
            &structure,
            &basis,
            &integrals,
        )
        .unwrap();

        for i in 0..basis.nao() {
            for j in 0..basis.nao() {
                assert!((fock[[i, j]] - core[[i, j]]).abs() < 1e-8);
            }
        }
    }
}
